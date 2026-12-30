"""Volumetric tissue heads and developmental/protocol dMRI conditioner for DDSurfer++."""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn


class GlobalDMRIConditioner(nn.Module):
    """Developmental and acquisition-protocol conditioner (`cond_dim=64`).

    Extracts a 6-D continuous diffusion maturity fingerprint from the 6-channel dMRI crop
    `[FA, s_mid, L2, L3, L1, MD]` and fuses an optional 4-D acquisition protocol descriptor
    `[mean_vox_mm, voxel_aniso, log_dom_bval, is_multishell]`.
    """

    def __init__(self, bottleneck_channels: int = 320, cond_dim: int = 64, protocol_dim: int = 4) -> None:
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.protocol_dim = int(protocol_dim)
        self.mlp = nn.Sequential(
            nn.Linear(2 * bottleneck_channels + 6, cond_dim * 2),
            nn.LayerNorm(cond_dim * 2),
            nn.GELU(),
            nn.Linear(cond_dim * 2, cond_dim),
            nn.LayerNorm(cond_dim),
            nn.GELU(),
        )
        self.phys_head = nn.Linear(cond_dim, 4)
        self.protocol_proj = nn.Linear(self.protocol_dim, cond_dim)
        nn.init.zeros_(self.protocol_proj.weight)
        nn.init.zeros_(self.protocol_proj.bias)

    @staticmethod
    def extract_dmri_stats(vol: torch.Tensor) -> torch.Tensor:
        """Extract 6-D continuous dMRI quantiles `[B, 6]` from foreground voxels."""
        b, c = vol.shape[0], vol.shape[1]
        flat = vol.reshape(b, c, -1).float()
        fg = flat.abs().amax(dim=1) > 1e-5
        q_grid = torch.tensor([0.25, 0.50, 0.75, 0.90], device=vol.device, dtype=torch.float32)

        stats = []
        for i in range(b):
            fgi = fg[i]
            fg_frac = fgi.float().mean()
            sub = flat[i][:, fgi] if int(fgi.sum().item()) >= 32 else flat[i]
            if sub.shape[1] > 16384:
                step = max(sub.shape[1] // 16384, 1)
                sub = sub[:, ::step]

            fa_q = torch.quantile(sub[0], q_grid)
            fa_p90 = fa_q[3]
            fa_iqr = fa_q[2] - fa_q[0]

            if c >= 6:
                smid_q = torch.quantile(sub[1], q_grid)
                md_med = torch.median(sub[5])
                smid_iqr = smid_q[2] - smid_q[0]
                ax_rad = torch.median(sub[4] - 0.5 * (sub[2] + sub[3]))
            elif c >= 2:
                ch_last_q = torch.quantile(sub[-1], q_grid)
                md_med = ch_last_q[1]
                smid_iqr = ch_last_q[2] - ch_last_q[0]
                ax_rad = fa_q[1]
            else:
                md_med = fa_q[1]
                smid_iqr = fa_iqr
                ax_rad = fa_q[3] - fa_q[1]

            stats.append(torch.stack([fg_frac, fa_p90, fa_iqr, md_med, smid_iqr, ax_rad]))
        return torch.stack(stats, dim=0).to(vol.dtype)

    def forward(
        self,
        vol: torch.Tensor,
        bottleneck: torch.Tensor,
        protocol_vec: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        g_avg = bottleneck.mean(dim=(2, 3, 4))
        g_max = bottleneck.amax(dim=(2, 3, 4))
        dmri_stats = self.extract_dmri_stats(vol)
        z = self.mlp(torch.cat([g_avg, g_max, dmri_stats], dim=-1))
        if protocol_vec is not None:
            pv = protocol_vec.to(device=z.device, dtype=z.dtype)
            if pv.ndim == 1:
                pv = pv.unsqueeze(0).expand(z.shape[0], -1)
            z = z + self.protocol_proj(pv)
        return {"cond": z, "dmri_stats": dmri_stats, "phys_pred": self.phys_head(z)}


class ResConv3dBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(channels, affine=True),
            nn.GELU(),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(channels, affine=True),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class MultitaskVolumeHeads(nn.Module):
    """64-channel residual volumetric decoder heads (8-class tissue + 3-class hemisphere ownership)."""

    def __init__(
        self,
        in_channels: int = 32,
        head_channels: int = 64,
        num_seg_classes: int = 8,
        num_parcel_classes: int = 0,
        use_sdf_head: bool = False,
        use_hemi_head: bool = True,
    ) -> None:
        super().__init__()
        self.num_seg_classes = int(num_seg_classes)
        self.num_parcel_classes = int(num_parcel_classes)
        self.use_sdf_head = bool(use_sdf_head)
        self.use_hemi_head = bool(use_hemi_head)

        self.trunk = nn.Sequential(
            nn.Conv3d(in_channels, head_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(head_channels, affine=True),
            nn.GELU(),
            ResConv3dBlock(head_channels),
        )
        self.seg_head = nn.Conv3d(head_channels, self.num_seg_classes, kernel_size=1)
        self.parcel_head = (
            nn.Conv3d(head_channels, self.num_parcel_classes, kernel_size=1) if self.num_parcel_classes > 0 else None
        )
        self.hemi_head = nn.Conv3d(head_channels, 3, kernel_size=1) if self.use_hemi_head else None
        self.sdf_head = (
            nn.Sequential(
                nn.Conv3d(head_channels, head_channels // 2, kernel_size=3, padding=1, bias=False),
                nn.InstanceNorm3d(head_channels // 2, affine=True),
                nn.GELU(),
                nn.Conv3d(head_channels // 2, 2, kernel_size=1),
            )
            if self.use_sdf_head
            else None
        )

    def forward(self, full_res_feat: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.trunk(full_res_feat)
        out: Dict[str, torch.Tensor] = {"seg_logits": self.seg_head(h)}
        if self.parcel_head is not None:
            out["parcel_logits"] = self.parcel_head(h)
        if self.hemi_head is not None:
            out["hemi_logits"] = self.hemi_head(h)
        if self.sdf_head is not None:
            out["sdf"] = self.sdf_head(h)
        return out
