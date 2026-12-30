"""Unified lifespan 6-channel dMRI cortical surface reconstruction network for DDSurfer++."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Union

import torch
import torch.nn as nn

from .factory import build_omni_backbone
from .multitask_heads import GlobalDMRIConditioner, MultitaskVolumeHeads
from .resenc_l import DMRIPhysicsStemNorm
from .three_stage_flow import ThreeStageRibbonFlowDecoder


class DDSurferOmniCortiUNet(nn.Module):
    """Unified ResEnc-L 3D backbone + developmental/protocol conditioner + 3-stage physical-mm surface decoder."""

    def __init__(
        self,
        backbone_name: str = "B1_nnfoundation_cnn",
        pretrained_path: Optional[Union[str, Path]] = None,
        load_decoder: bool = True,
        in_channels: int = 6,
        use_physics_stem_norm: bool = True,
        stem_mode: str = "fa_anchor_zero_extra",
        allow_missing_pretrained: bool = True,
        num_seg_classes: int = 8,
        num_parcel_classes: int = 0,
        use_sdf_head: bool = False,
        use_hemi_head: bool = True,
        surf_hidden_dim: int = 160,
        cond_dim: int = 64,
        n_sample_scales: int = 4,
        n_white_stages: int = 4,
        n_pial_stages: int = 2,
        n_joint_stages: int = 2,
        n_graph_blocks: int = 2,
        decoder_mode: str = "three_stage_joint",
        physical_mm: bool = True,
        grad_checkpointing: bool = False,
        surf_grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        if decoder_mode not in ("two_stage", "three_stage_joint"):
            raise ValueError(f"Unsupported decoder_mode='{decoder_mode}'. Expected 'three_stage_joint' or 'two_stage'.")

        self.in_channels = int(in_channels)
        self.decoder_mode = str(decoder_mode)
        self.physical_mm = bool(physical_mm or self.decoder_mode in ("two_stage", "three_stage_joint"))
        self.use_physics_stem_norm = bool(use_physics_stem_norm)

        self.stem_norm: Optional[DMRIPhysicsStemNorm] = (
            DMRIPhysicsStemNorm(in_channels=self.in_channels) if self.use_physics_stem_norm else None
        )
        self.backbone, self.backbone_meta = build_omni_backbone(
            name=backbone_name,
            in_channels=self.in_channels,
            pretrained_path=pretrained_path,
            load_decoder=load_decoder,
            grad_checkpointing=grad_checkpointing,
            stem_mode=stem_mode,
            allow_missing_pretrained=allow_missing_pretrained,
        )

        dec_chs = self.backbone.decoder_channels
        k_scales = min(int(n_sample_scales), len(dec_chs))
        sample_chs = dec_chs[:k_scales]

        self.conditioner = GlobalDMRIConditioner(self.backbone.bottleneck_channels, cond_dim=cond_dim)
        self.vol_heads = MultitaskVolumeHeads(
            in_channels=dec_chs[0],
            head_channels=64,
            num_seg_classes=num_seg_classes,
            num_parcel_classes=num_parcel_classes,
            use_sdf_head=use_sdf_head,
            use_hemi_head=use_hemi_head,
        )
        self.surf_decoder = ThreeStageRibbonFlowDecoder(
            sample_channels=sample_chs,
            hidden_dim=surf_hidden_dim,
            cond_dim=cond_dim,
            n_white_stages=n_white_stages,
            n_pial_stages=n_pial_stages,
            n_joint_stages=n_joint_stages,
            n_graph_blocks=n_graph_blocks,
            enable_joint_refine=(self.decoder_mode == "three_stage_joint"),
            grad_checkpointing=bool(surf_grad_checkpointing or grad_checkpointing),
        )

    @staticmethod
    def _count_unique_params(module: Optional[nn.Module]) -> int:
        if module is None:
            return 0
        seen = set()
        total = 0
        for p in module.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        return total

    def unique_parameter_count(self) -> int:
        return self._count_unique_params(self)

    def parameter_breakdown(self) -> Dict[str, int]:
        return {
            "stem_norm": self._count_unique_params(self.stem_norm),
            "backbone": self._count_unique_params(self.backbone),
            "conditioner": self._count_unique_params(self.conditioner),
            "vol_heads": self._count_unique_params(self.vol_heads),
            "surf_decoder": self._count_unique_params(self.surf_decoder),
            "total_unique": self.unique_parameter_count(),
        }

    def forward(
        self,
        dmri: torch.Tensor,
        template_verts: torch.Tensor,
        template_faces: torch.Tensor,
        adj: Optional[torch.Tensor] = None,
        grid_to_mm: Optional[torch.Tensor] = None,
        protocol_vec: Optional[torch.Tensor] = None,
        fg_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        if dmri.ndim != 5 or dmri.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected dMRI input [B, {self.in_channels}, D, H, W], got shape {tuple(dmri.shape)}"
            )
        x_in = self.stem_norm(dmri, fg_mask=fg_mask) if self.stem_norm is not None else dmri
        bb = self.backbone(x_in)
        cond_out = self.conditioner(x_in, bb["bottleneck"], protocol_vec=protocol_vec)
        vol_out = self.vol_heads(bb["full_res_feature"])
        surf_out = self.surf_decoder(
            vol_features=bb["decoder_features"],
            template_verts=template_verts,
            template_faces=template_faces,
            cond=cond_out["cond"],
            adj=adj,
            grid_to_mm=grid_to_mm if self.physical_mm else None,
        )
        return {
            **vol_out,
            **surf_out,
            "stem_normalized": x_in,
            "cond": cond_out["cond"],
            "phys_pred": cond_out["phys_pred"],
            "dmri_stats": cond_out["dmri_stats"],
            "backbone_features": bb,
        }
