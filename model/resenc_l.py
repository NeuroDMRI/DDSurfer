"""ResEnc-L 3D backbone and physics-aware multi-channel dMRI stem normalizer for DDSurfer++."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.utils.checkpoint as cp


class DMRIPhysicsStemNorm(nn.Module):
    """Physics-aware stem normalizer and zero-initialized cross-channel mixer for 6-channel dMRI.

    Channel order: [FA, s_mid, L2, L3, L1, MD].
    - Preserves normal parenchymal z-scores within [-soft_linear_bound, +soft_linear_bound].
    - Smoothly damps extreme CSF/susceptibility spikes via C1-continuous asinh tail compression.
    - Enforces zero background outside brain support so air padding never shifts InstanceNorm3d.
    """

    def __init__(
        self,
        in_channels: int = 6,
        soft_linear_bound: float = 4.5,
        tail_scale: float = 1.5,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.soft_linear_bound = float(soft_linear_bound)
        self.tail_scale = float(tail_scale)
        self.eps = float(eps)

        self.channel_scale = nn.Parameter(torch.ones(1, self.in_channels, 1, 1, 1))
        self.channel_bias = nn.Parameter(torch.zeros(1, self.in_channels, 1, 1, 1))
        self.channel_mixer = nn.Conv3d(self.in_channels, self.in_channels, kernel_size=1, bias=False)
        nn.init.zeros_(self.channel_mixer.weight)

    def _c1_soft_clamp(self, x: torch.Tensor) -> torch.Tensor:
        b = self.soft_linear_bound
        s = self.tail_scale
        abs_x = x.abs()
        tail = b + s * torch.asinh((abs_x - b).clamp_min(0.0) / s)
        return torch.where(abs_x <= b, x, torch.sign(x) * tail)

    def forward(
        self,
        x: torch.Tensor,
        fg_mask: Optional[torch.Tensor] = None,
        standardize_if_raw: bool = True,
    ) -> torch.Tensor:
        if x.ndim != 5 or x.shape[1] != self.in_channels:
            raise ValueError(f"Expected 5D dMRI input [B, {self.in_channels}, D, H, W], got {tuple(x.shape)}")

        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
            if fg_mask is None:
                support = (xf.abs().amax(dim=1, keepdim=True) > 1e-5).float()
            else:
                m = fg_mask.to(device=xf.device, dtype=torch.float32)
                support = (m.unsqueeze(1) if m.ndim == 4 else m).clamp(0.0, 1.0)

            if standardize_if_raw:
                sup_sum = support.sum(dim=(2, 3, 4), keepdim=True).clamp_min(1.0)
                fg_mean = (xf * support).sum(dim=(2, 3, 4), keepdim=True) / sup_sum
                fg_var = (((xf - fg_mean) * support).pow(2).sum(dim=(2, 3, 4), keepdim=True) / sup_sum).clamp_min(1e-10)
                fg_std = torch.sqrt(fg_var)
                needs_znorm = (fg_std < 0.05) | (fg_std > 6.0) | (fg_mean.abs() > 4.0)
                xf_z = (xf - fg_mean) / fg_std.clamp_min(self.eps)
                xf = torch.where(needs_znorm, xf_z, xf)

            damped = self._c1_soft_clamp(xf) * support
            aff = (damped * self.channel_scale.float() + self.channel_bias.float()) * support
            mixed = aff + self.channel_mixer(aff) * support
            return mixed.to(x.dtype)


class ConvDropoutNormReLU(nn.Module):
    """3D Conv + InstanceNorm3d + optional LeakyReLU block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        conv_bias: bool = True,
        use_nonlin: bool = True,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=conv_bias,
        )
        self.norm = nn.InstanceNorm3d(out_channels, eps=1e-5, affine=True)
        self.nonlin: Optional[nn.Module] = nn.LeakyReLU(negative_slope=0.01, inplace=True) if use_nonlin else None
        modules: List[nn.Module] = [self.conv, self.norm]
        if self.nonlin is not None:
            modules.append(self.nonlin)
        self.all_modules = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.all_modules(x)


class BasicBlockD(nn.Module):
    """3D residual block with AvgPool + 1x1x1 skip projection."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = ConvDropoutNormReLU(
            in_channels, out_channels, kernel_size=3, stride=stride, conv_bias=True, use_nonlin=True
        )
        self.conv2 = ConvDropoutNormReLU(
            out_channels, out_channels, kernel_size=3, stride=1, conv_bias=True, use_nonlin=False
        )
        self.nonlin2 = nn.LeakyReLU(negative_slope=0.01, inplace=True)

        has_stride = stride != 1
        ch_change = in_channels != out_channels
        if has_stride or ch_change:
            skip_ops: List[nn.Module] = []
            if has_stride:
                skip_ops.append(
                    nn.AvgPool3d(kernel_size=stride, stride=stride, ceil_mode=True, count_include_pad=False)
                )
            if ch_change:
                skip_ops.append(
                    ConvDropoutNormReLU(
                        in_channels, out_channels, kernel_size=1, stride=1, conv_bias=False, use_nonlin=False
                    )
                )
            self.skip: Optional[nn.Module] = nn.Sequential(*skip_ops) if len(skip_ops) > 1 else skip_ops[0]
        else:
            self.skip = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x if self.skip is None else self.skip(x)
        out = self.conv2(self.conv1(x))
        if residual.shape[2:] != out.shape[2:]:
            residual = nn.functional.interpolate(residual, size=out.shape[2:], mode="trilinear", align_corners=False)
        return self.nonlin2(out + residual)


class StackedResidualBlocks(nn.Module):
    def __init__(self, n_blocks: int, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        blocks = [BasicBlockD(in_channels, out_channels, stride=stride)]
        for _ in range(1, n_blocks):
            blocks.append(BasicBlockD(out_channels, out_channels, stride=1))
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class StackedConvBlocks(nn.Module):
    def __init__(self, n_convs: int, in_channels: int, out_channels: int) -> None:
        super().__init__()
        convs = [ConvDropoutNormReLU(in_channels, out_channels, kernel_size=3, stride=1, conv_bias=True, use_nonlin=True)]
        for _ in range(1, n_convs):
            convs.append(
                ConvDropoutNormReLU(out_channels, out_channels, kernel_size=3, stride=1, conv_bias=True, use_nonlin=True)
            )
        self.convs = nn.Sequential(*convs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convs(x)


class ResidualEncoder(nn.Module):
    """6-stage 3D ResidualEncoder (32, 64, 128, 256, 320, 320)."""

    def __init__(
        self,
        in_channels: int = 6,
        features_per_stage: Sequence[int] = (32, 64, 128, 256, 320, 320),
        n_blocks_per_stage: Sequence[int] = (1, 3, 4, 6, 6, 6),
        strides: Sequence[int] = (1, 2, 2, 2, 2, 2),
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.features_per_stage = tuple(features_per_stage)
        self.n_blocks_per_stage = tuple(n_blocks_per_stage)
        self.strides = tuple(strides)
        self.grad_checkpointing = bool(grad_checkpointing)

        self.stem = StackedConvBlocks(1, self.in_channels, features_per_stage[0])
        stages: List[nn.Module] = []
        in_ch = features_per_stage[0]
        for out_ch, n_blk, st in zip(features_per_stage, n_blocks_per_stage, strides):
            stages.append(StackedResidualBlocks(n_blk, in_ch, out_ch, stride=st))
            in_ch = out_ch
        self.stages = nn.Sequential(*stages)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        x = self.stem(x)
        skips: List[torch.Tensor] = []
        for stage in self.stages:
            if self.grad_checkpointing and self.training and x.requires_grad:
                x = cp.checkpoint(stage, x, use_reentrant=False)
            else:
                x = stage(x)
            skips.append(x)
        return skips


class UNetDecoder(nn.Module):
    """5-stage shared 3D UNetDecoder."""

    def __init__(
        self,
        encoder: ResidualEncoder,
        n_conv_per_stage: Sequence[int] = (1, 1, 1, 1, 1),
        num_seg_classes: int = 1,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        feats = encoder.features_per_stage
        n_stages = len(feats)
        stages: List[nn.Module] = []
        transpconvs: List[nn.Module] = []
        seg_layers: List[nn.Module] = []
        for s in range(1, n_stages):
            in_ch_below = feats[-s]
            in_ch_skip = feats[-(s + 1)]
            transpconvs.append(nn.ConvTranspose3d(in_ch_below, in_ch_skip, kernel_size=2, stride=2, bias=True))
            stages.append(StackedConvBlocks(n_conv_per_stage[s - 1], 2 * in_ch_skip, in_ch_skip))
            seg_layers.append(nn.Conv3d(in_ch_skip, num_seg_classes, kernel_size=1, stride=1, bias=True))
        self.stages = nn.ModuleList(stages)
        self.transpconvs = nn.ModuleList(transpconvs)
        self.seg_layers = nn.ModuleList(seg_layers)

    def forward_features(self, skips: List[torch.Tensor]) -> List[torch.Tensor]:
        lres = skips[-1]
        dec_feats: List[torch.Tensor] = []
        for s in range(len(self.stages)):
            x = self.transpconvs[s](lres)
            skip = skips[-(s + 2)]
            if x.shape[2:] != skip.shape[2:]:
                x = nn.functional.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
            x = torch.cat((x, skip), dim=1)
            x = self.stages[s](x)
            dec_feats.append(x)
            lres = x
        return dec_feats


class ResEncLUNet(nn.Module):
    """Complete ResEnc-L 3D encoder-decoder backbone for 6-channel dMRI."""

    def __init__(
        self,
        in_channels: int = 6,
        features_per_stage: Sequence[int] = (32, 64, 128, 256, 320, 320),
        n_blocks_per_stage: Sequence[int] = (1, 3, 4, 6, 6, 6),
        strides: Sequence[int] = (1, 2, 2, 2, 2, 2),
        n_conv_per_stage_decoder: Sequence[int] = (1, 1, 1, 1, 1),
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.encoder = ResidualEncoder(
            in_channels=self.in_channels,
            features_per_stage=features_per_stage,
            n_blocks_per_stage=n_blocks_per_stage,
            strides=strides,
            grad_checkpointing=grad_checkpointing,
        )
        self.decoder = UNetDecoder(
            self.encoder,
            n_conv_per_stage=n_conv_per_stage_decoder,
            num_seg_classes=1,
        )
        self.encoder_channels = tuple(features_per_stage)
        self.decoder_channels = tuple(features_per_stage[:-1])
        self.bottleneck_channels = features_per_stage[-1]

    def forward(self, x: torch.Tensor) -> Dict[str, Union[torch.Tensor, List[torch.Tensor]]]:
        skips = self.encoder(x)
        dec_coarse_to_fine = self.decoder.forward_features(skips)
        dec_fine_to_coarse = list(reversed(dec_coarse_to_fine))
        return {
            "encoder_features": skips,
            "decoder_features": dec_fine_to_coarse,
            "full_res_feature": dec_fine_to_coarse[0],
            "bottleneck": skips[-1],
        }

    def unique_parameter_count(self) -> int:
        seen = set()
        total = 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        return total


def adapt_stem_weights_to_dmri(
    sd: Dict[str, torch.Tensor],
    target_in_channels: int = 6,
    stem_mode: str = "fa_anchor_zero_extra",
    stem_suffixes: Tuple[str, ...] = ("stem.convs.0.conv.weight", "stem.convs.0.all_modules.0.weight"),
) -> Tuple[Dict[str, torch.Tensor], List[str]]:
    """Adapt single- or multi-channel stem convolution weights to `target_in_channels`."""
    if stem_mode not in ("skip_stem", "fa_anchor_zero_extra", "energy_distributed"):
        raise ValueError(f"Unsupported stem_mode='{stem_mode}'")

    out_sd: Dict[str, torch.Tensor] = {}
    adapted_keys: List[str] = []
    for k, w in sd.items():
        is_stem_w = any(k.endswith(suf) for suf in stem_suffixes) and w.ndim == 5
        if not is_stem_w or w.shape[1] == target_in_channels:
            out_sd[k] = w
            continue

        adapted_keys.append(k)
        if stem_mode == "skip_stem":
            continue
        if stem_mode == "energy_distributed":
            base = w[:, 0:1] / float(target_in_channels)
            out_sd[k] = base.repeat(1, target_in_channels, 1, 1, 1).contiguous()
        else:
            w_new = torch.zeros((w.shape[0], target_in_channels, *w.shape[2:]), dtype=w.dtype)
            w_new[:, 0:1] = w[:, 0:1]
            if w.shape[1] >= 2 and target_in_channels >= 2:
                w_new[:, 1:2] = w[:, 1:2]
            out_sd[k] = w_new
    return out_sd, adapted_keys


def load_nnfoundation_cnn_dmri(
    checkpoint_path: Union[str, Path],
    in_channels: int = 6,
    load_decoder: bool = True,
    grad_checkpointing: bool = False,
    stem_mode: str = "fa_anchor_zero_extra",
) -> Tuple[ResEncLUNet, Dict[str, object]]:
    """Instantiate ResEncLUNet and optionally initialize from an external pretrained backbone checkpoint."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Pretrained checkpoint not found: {ckpt_path}")

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = ckpt["network_weights"] if isinstance(ckpt, dict) and "network_weights" in ckpt else ckpt
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
        sd = sd["model"]

    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if not torch.is_tensor(v):
            continue
        nk = k.replace("_orig_mod.", "").replace("module.", "")
        if nk.startswith("backbone."):
            nk = nk[len("backbone.") :]
        cleaned[nk] = v

    adapted, adapted_stem_keys = adapt_stem_weights_to_dmri(
        cleaned, target_in_channels=int(in_channels), stem_mode=stem_mode
    )
    model = ResEncLUNet(in_channels=int(in_channels), grad_checkpointing=grad_checkpointing)
    model_sd = model.state_dict()

    if load_decoder:
        filt = {k: v for k, v in adapted.items() if k in model_sd and model_sd[k].shape == v.shape}
        res = model.load_state_dict(filt, strict=False)
        target_total = len(model_sd)
    else:
        enc_sd = model.encoder.state_dict()
        filt = {
            k[len("encoder.") :]: v
            for k, v in adapted.items()
            if k.startswith("encoder.")
            and k[len("encoder.") :] in enc_sd
            and enc_sd[k[len("encoder.") :]].shape == v.shape
        }
        res = model.encoder.load_state_dict(filt, strict=False)
        target_total = len(enc_sd)

    report: Dict[str, object] = {
        "checkpoint": str(ckpt_path),
        "in_channels": int(in_channels),
        "stem_mode": stem_mode,
        "adapted_stem_keys": adapted_stem_keys,
        "load_decoder": bool(load_decoder),
        "model_tensors": target_total,
        "matched_tensors": len(filt),
        "missing_keys": list(res.missing_keys),
        "unexpected_keys": list(res.unexpected_keys),
        "unique_params": int(model.unique_parameter_count()),
    }
    return model, report
