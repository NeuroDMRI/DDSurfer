"""Three-stage physical-mm direct cortical surface deformation decoder for DDSurfer++.

Stages:
  1. WhiteFlowStage x 4: deforms canonical 164k hemisphere template to the white surface in FP32 mm.
  2. PialExpandStage x 2: expands white -> pial along outward physical unit normals with positive separation.
  3. JointRibbonRefineStage x 2: coupled ribbon refinement gated by per-vertex thickness observability.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn

from .graph_ops import (
    SparseGraphResBlock,
    build_normalized_adjacency,
    compute_vertex_normals,
    grid_to_mm_coords,
    mm_to_grid_coords,
    orient_faces_for_jacobian,
    sample_multiscale_3d_features,
)


def _laplacian_curv_fp32(verts: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
    with torch.autocast(device_type=verts.device.type, enabled=False):
        vf = verts.float()
        nbr = torch.stack([torch.sparse.mm(adj, vf[i]) for i in range(vf.shape[0])], dim=0)
        return vf - nbr


class WhiteFlowStage(nn.Module):
    """Stage-1 block: deforms template/white vertices directly in FP32 physical mm."""

    def __init__(
        self,
        feat_dim: int,
        hidden_dim: int,
        cond_dim: int,
        n_graph_blocks: int = 2,
        max_step_mm: float = 12.0,
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.feat_proj = nn.Sequential(
            nn.Linear(feat_dim + 9, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [
                SparseGraphResBlock(hidden_dim, cond_dim=cond_dim, grad_checkpointing=grad_checkpointing)
                for _ in range(n_graph_blocks)
            ]
        )
        self.norm_out = nn.LayerNorm(hidden_dim)
        self.head_dw = nn.Linear(hidden_dim, 3)
        nn.init.zeros_(self.head_dw.weight)
        nn.init.zeros_(self.head_dw.bias)
        self.max_step_mm = float(max_step_mm)

    def forward(
        self,
        white_mm: torch.Tensor,
        faces_mm: torch.Tensor,
        adj: torch.Tensor,
        vol_features: Sequence[torch.Tensor],
        prev_h: Optional[torch.Tensor],
        cond: torch.Tensor,
        inv_j: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        with torch.autocast(device_type=white_mm.device.type, enabled=False):
            wf = white_mm.float()
            n_w = compute_vertex_normals(wf, faces_mm)
            curv_w = _laplacian_curv_fp32(wf, adj)
            w_grid = mm_to_grid_coords(wf, inv_j).clamp(-1.0, 1.0)
            geom = torch.cat([wf / 60.0, n_w, curv_w / 5.0], dim=-1)

        f_w = sample_multiscale_3d_features(vol_features, w_grid)
        h = self.feat_proj(torch.cat([f_w, geom.to(f_w.dtype)], dim=-1))
        if prev_h is not None:
            h = h + prev_h
        for blk in self.blocks:
            h = blk(h, adj, cond=cond)
        h_out = self.norm_out(h)

        with torch.autocast(device_type=white_mm.device.type, enabled=False):
            dw = self.max_step_mm * torch.tanh(self.head_dw(h_out).float())
            new_w_mm = wf + dw
            new_w_grid = mm_to_grid_coords(new_w_mm, inv_j).clamp(-0.99, 0.99)
            new_nw = compute_vertex_normals(new_w_mm, faces_mm)

        return {
            "white_mm": new_w_mm,
            "white": new_w_grid,
            "normals_mm": new_nw,
            "normals": new_nw,
            "hidden": h_out,
            "stage_role": "white",
        }


class PialExpandStage(nn.Module):
    """Stage-2 block: expands white -> pial along outward physical normals in FP32 mm."""

    def __init__(
        self,
        feat_dim: int,
        hidden_dim: int,
        cond_dim: int,
        n_graph_blocks: int = 2,
        max_dt_mm: float = 2.5,
        max_dp_mm: float = 2.0,
        emit_obs: bool = False,
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.feat_proj = nn.Sequential(
            nn.Linear(2 * feat_dim + 13, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [
                SparseGraphResBlock(hidden_dim, cond_dim=cond_dim, grad_checkpointing=grad_checkpointing)
                for _ in range(n_graph_blocks)
            ]
        )
        self.norm_out = nn.LayerNorm(hidden_dim)
        self.head_dt = nn.Linear(hidden_dim, 1)
        self.head_dp = nn.Linear(hidden_dim, 3)
        nn.init.zeros_(self.head_dt.weight)
        nn.init.zeros_(self.head_dt.bias)
        nn.init.zeros_(self.head_dp.weight)
        nn.init.zeros_(self.head_dp.bias)
        self.max_dt_mm = float(max_dt_mm)
        self.max_dp_mm = float(max_dp_mm)
        self.head_obs = nn.Linear(hidden_dim, 4) if emit_obs else None

    def forward(
        self,
        white_mm: torch.Tensor,
        pial_mm: torch.Tensor,
        n_w_mm: torch.Tensor,
        faces_mm: torch.Tensor,
        adj: torch.Tensor,
        vol_features: Sequence[torch.Tensor],
        prev_h: Optional[torch.Tensor],
        cond: torch.Tensor,
        inv_j: torch.Tensor,
        t_min_mm: float,
        t_max_mm: float,
    ) -> Dict[str, torch.Tensor]:
        with torch.autocast(device_type=white_mm.device.type, enabled=False):
            wf = white_mm.float()
            pf = pial_mm.float()
            nwf = n_w_mm.float()
            npf = compute_vertex_normals(pf, faces_mm)
            curv_p = _laplacian_curv_fp32(pf, adj)
            t_cur = (pf - wf).norm(dim=-1, keepdim=True)
            w_grid = mm_to_grid_coords(wf, inv_j).clamp(-1.0, 1.0)
            p_grid = mm_to_grid_coords(pf, inv_j).clamp(-1.0, 1.0)
            geom = torch.cat([pf / 60.0, nwf, npf, curv_p / 5.0, t_cur / 4.0], dim=-1)

        f_w = sample_multiscale_3d_features(vol_features, w_grid)
        f_p = sample_multiscale_3d_features(vol_features, p_grid)
        h = self.feat_proj(torch.cat([f_w, f_p, geom.to(f_p.dtype)], dim=-1))
        if prev_h is not None:
            h = h + prev_h
        for blk in self.blocks:
            h = blk(h, adj, cond=cond)
        h_out = self.norm_out(h)

        with torch.autocast(device_type=white_mm.device.type, enabled=False):
            dt = self.max_dt_mm * torch.tanh(self.head_dt(h_out).float())
            dp_res = self.max_dp_mm * torch.tanh(self.head_dp(h_out).float())
            new_p_mm = pf + dt * nwf + dp_res
            proj_sep = ((new_p_mm - wf) * nwf).sum(dim=-1, keepdim=True)
            push_out = torch.relu(t_min_mm - proj_sep) * nwf
            pull_in = torch.relu(proj_sep - t_max_mm) * nwf
            new_p_mm = new_p_mm + push_out - pull_in
            new_mid_mm = 0.5 * (wf + new_p_mm)
            new_t_mm = (new_p_mm - wf).norm(dim=-1, keepdim=True).clamp(t_min_mm, t_max_mm)
            new_w_grid = mm_to_grid_coords(wf, inv_j).clamp(-0.99, 0.99)
            new_p_grid = mm_to_grid_coords(new_p_mm, inv_j).clamp(-0.99, 0.99)
            new_n_mid = compute_vertex_normals(new_mid_mm, faces_mm)

            out: Dict[str, torch.Tensor] = {
                "white_mm": wf,
                "pial_mm": new_p_mm,
                "midthickness_mm": new_mid_mm,
                "white": new_w_grid,
                "pial": new_p_grid,
                "midthickness": 0.5 * (new_w_grid + new_p_grid),
                "thickness": new_t_mm,
                "thickness_mm": new_t_mm,
                "normals": new_n_mid,
                "normals_mm": new_n_mid,
                "hidden": h_out,
                "stage_role": "pial",
            }
            if self.head_obs is not None:
                obs_logits = self.head_obs(h_out).float()
                out["obs_logits"] = obs_logits
                out["obs_probs"] = torch.sigmoid(obs_logits)
            return out


class JointRibbonRefineStage(nn.Module):
    """Stage-3 joint coupled (dC, dD) refinement + calibrated 4-ch observability."""

    def __init__(
        self,
        feat_dim: int,
        hidden_dim: int,
        cond_dim: int,
        n_graph_blocks: int = 2,
        max_dc_mm: float = 2.0,
        max_dt_mm: float = 1.5,
        max_dr_mm: float = 1.0,
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.feat_proj = nn.Sequential(
            nn.Linear(3 * feat_dim + 10, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [
                SparseGraphResBlock(hidden_dim, cond_dim=cond_dim, grad_checkpointing=grad_checkpointing)
                for _ in range(n_graph_blocks)
            ]
        )
        self.norm_out = nn.LayerNorm(hidden_dim)
        self.head_dc = nn.Linear(hidden_dim, 3)
        self.head_dt = nn.Linear(hidden_dim, 1)
        self.head_dr = nn.Linear(hidden_dim, 3)
        self.head_obs = nn.Linear(hidden_dim, 4)
        for head in (self.head_dc, self.head_dt, self.head_dr):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.max_dc_mm = float(max_dc_mm)
        self.max_dt_mm = float(max_dt_mm)
        self.max_dr_mm = float(max_dr_mm)

    def forward(
        self,
        white_mm: torch.Tensor,
        pial_mm: torch.Tensor,
        faces_mm: torch.Tensor,
        adj: torch.Tensor,
        vol_features: Sequence[torch.Tensor],
        prev_h: Optional[torch.Tensor],
        cond: torch.Tensor,
        inv_j: torch.Tensor,
        t_min_mm: float,
        t_max_mm: float,
    ) -> Dict[str, torch.Tensor]:
        with torch.autocast(device_type=white_mm.device.type, enabled=False):
            wf = white_mm.float()
            pf = pial_mm.float()
            cf = 0.5 * (wf + pf)
            n_c = compute_vertex_normals(cf, faces_mm)
            curv_c = _laplacian_curv_fp32(cf, adj)
            t_cur = (pf - wf).norm(dim=-1, keepdim=True)
            w_grid = mm_to_grid_coords(wf, inv_j).clamp(-1.0, 1.0)
            c_grid = mm_to_grid_coords(cf, inv_j).clamp(-1.0, 1.0)
            p_grid = mm_to_grid_coords(pf, inv_j).clamp(-1.0, 1.0)
            geom = torch.cat([cf / 60.0, n_c, curv_c / 5.0, t_cur / 4.0], dim=-1)

        f_w = sample_multiscale_3d_features(vol_features, w_grid)
        f_c = sample_multiscale_3d_features(vol_features, c_grid)
        f_p = sample_multiscale_3d_features(vol_features, p_grid)
        h = self.feat_proj(torch.cat([f_w, f_c, f_p, geom.to(f_c.dtype)], dim=-1))
        if prev_h is not None:
            h = h + prev_h
        for blk in self.blocks:
            h = blk(h, adj, cond=cond)
        h_out = self.norm_out(h)

        with torch.autocast(device_type=white_mm.device.type, enabled=False):
            obs_logits = self.head_obs(h_out).float()
            obs_probs = torch.sigmoid(obs_logits)
            thick_gate = obs_probs[..., 3:4]

            dc = self.max_dc_mm * torch.tanh(self.head_dc(h_out).float())
            dt = self.max_dt_mm * torch.tanh(self.head_dt(h_out).float())
            dr = self.max_dr_mm * torch.tanh(self.head_dr(h_out).float())
            dd = thick_gate * (dt * n_c + dr)

            new_w_mm = wf + dc - 0.5 * dd
            new_p_mm = pf + dc + 0.5 * dd

            new_mid = 0.5 * (new_w_mm + new_p_mm)
            new_n = compute_vertex_normals(new_mid, faces_mm)
            proj_sep = ((new_p_mm - new_w_mm) * new_n).sum(dim=-1, keepdim=True)
            push = 0.5 * torch.relu(t_min_mm - proj_sep) * new_n
            pull = 0.5 * torch.relu(proj_sep - t_max_mm) * new_n
            new_w_mm = new_w_mm - push + pull
            new_p_mm = new_p_mm + push - pull

            new_mid = 0.5 * (new_w_mm + new_p_mm)
            new_t = (new_p_mm - new_w_mm).norm(dim=-1, keepdim=True).clamp(t_min_mm, t_max_mm)
            new_w_grid = mm_to_grid_coords(new_w_mm, inv_j).clamp(-0.99, 0.99)
            new_p_grid = mm_to_grid_coords(new_p_mm, inv_j).clamp(-0.99, 0.99)

            return {
                "white_mm": new_w_mm,
                "pial_mm": new_p_mm,
                "midthickness_mm": new_mid,
                "white": new_w_grid,
                "pial": new_p_grid,
                "midthickness": 0.5 * (new_w_grid + new_p_grid),
                "thickness": new_t,
                "thickness_mm": new_t,
                "normals": new_n,
                "normals_mm": new_n,
                "delta_c": dc,
                "delta_d": dd,
                "obs_logits": obs_logits,
                "obs_probs": obs_probs,
                "hidden": h_out,
                "stage_role": "joint",
            }


class ThreeStageRibbonFlowDecoder(nn.Module):
    """Unified staged physical-mm direct decoder supporting 'two_stage' and 'three_stage_joint'."""

    def __init__(
        self,
        sample_channels: Sequence[int] = (32, 64, 128, 256),
        hidden_dim: int = 160,
        cond_dim: int = 64,
        n_white_stages: int = 4,
        n_pial_stages: int = 2,
        n_joint_stages: int = 2,
        n_graph_blocks: int = 2,
        enable_joint_refine: bool = True,
        init_pial_offset_mm: float = 2.0,
        t_min_mm: float = 0.4,
        t_max_mm: float = 8.0,
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.sample_channels = tuple(sample_channels)
        self.feat_dim = sum(sample_channels)
        self.enable_joint_refine = bool(enable_joint_refine)
        self.init_pial_offset_mm = float(init_pial_offset_mm)
        self.t_min_mm = float(t_min_mm)
        self.t_max_mm = float(t_max_mm)
        self.physical_mm = True

        w_steps = [14.0, 9.0, 6.0, 4.0, 3.0, 2.0][:n_white_stages]
        self.white_stages = nn.ModuleList(
            [
                WhiteFlowStage(
                    feat_dim=self.feat_dim,
                    hidden_dim=hidden_dim,
                    cond_dim=cond_dim,
                    n_graph_blocks=n_graph_blocks,
                    max_step_mm=ms,
                    grad_checkpointing=grad_checkpointing,
                )
                for ms in w_steps
            ]
        )

        self.pial_stages = nn.ModuleList(
            [
                PialExpandStage(
                    feat_dim=self.feat_dim,
                    hidden_dim=hidden_dim,
                    cond_dim=cond_dim,
                    n_graph_blocks=n_graph_blocks,
                    max_dt_mm=2.8 / (1.3 ** s),
                    max_dp_mm=2.2 / (1.3 ** s),
                    emit_obs=(not self.enable_joint_refine and s == n_pial_stages - 1),
                    grad_checkpointing=grad_checkpointing,
                )
                for s in range(n_pial_stages)
            ]
        )

        self.joint_stages = (
            nn.ModuleList(
                [
                    JointRibbonRefineStage(
                        feat_dim=self.feat_dim,
                        hidden_dim=hidden_dim,
                        cond_dim=cond_dim,
                        n_graph_blocks=n_graph_blocks,
                        max_dc_mm=2.0 / (1.3 ** s),
                        max_dt_mm=1.5 / (1.3 ** s),
                        max_dr_mm=1.0 / (1.3 ** s),
                        grad_checkpointing=grad_checkpointing,
                    )
                    for s in range(n_joint_stages)
                ]
            )
            if self.enable_joint_refine
            else nn.ModuleList()
        )

    def forward(
        self,
        vol_features: Sequence[torch.Tensor],
        template_verts: torch.Tensor,
        template_faces: torch.Tensor,
        cond: torch.Tensor,
        adj: Optional[torch.Tensor] = None,
        grid_to_mm: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        b = vol_features[0].shape[0]
        device = vol_features[0].device
        if template_verts.ndim == 2:
            tpl_grid = template_verts.unsqueeze(0).expand(b, -1, -1).to(device=device, dtype=torch.float32)
        else:
            tpl_grid = template_verts.to(device=device, dtype=torch.float32)
        faces_grid = template_faces.to(device=device)
        adj = build_normalized_adjacency(tpl_grid.shape[1], faces_grid, device=device) if adj is None else adj.to(device=device)

        with torch.autocast(device_type=device.type, enabled=False):
            if grid_to_mm is None:
                j = torch.tensor(
                    [[0.0, 0.0, 55.5], [0.0, 111.5, 0.0], [87.5, 0.0, 0.0]],
                    device=device,
                    dtype=torch.float32,
                ).unsqueeze(0).expand(b, -1, -1)
            else:
                j = grid_to_mm.to(device=device, dtype=torch.float32)
                if j.ndim == 2:
                    j = j.unsqueeze(0).expand(b, -1, -1)
            inv_j = torch.linalg.inv(j)
            white_mm = grid_to_mm_coords(tpl_grid, j)
            faces_mm = orient_faces_for_jacobian(faces_grid, j)

        selected_feats = list(vol_features[: len(self.sample_channels)])
        stage_outputs = []

        prev_h = None
        for st in self.white_stages:
            out_w = st(white_mm, faces_mm, adj, selected_feats, prev_h, cond, inv_j)
            white_mm = out_w["white_mm"]
            prev_h = out_w["hidden"]
            stage_outputs.append(out_w)

        with torch.autocast(device_type=device.type, enabled=False):
            n_w_mm = compute_vertex_normals(white_mm, faces_mm)
            pial_mm = white_mm + self.init_pial_offset_mm * n_w_mm

        prev_h_p = None
        for st in self.pial_stages:
            out_p = st(
                white_mm, pial_mm, n_w_mm, faces_mm, adj, selected_feats,
                prev_h_p, cond, inv_j, self.t_min_mm, self.t_max_mm,
            )
            pial_mm = out_p["pial_mm"]
            prev_h_p = out_p["hidden"]
            stage_outputs.append(out_p)

        if self.enable_joint_refine and len(self.joint_stages) > 0:
            prev_h_j = None
            for st in self.joint_stages:
                out_j = st(
                    white_mm, pial_mm, faces_mm, adj, selected_feats,
                    prev_h_j, cond, inv_j, self.t_min_mm, self.t_max_mm,
                )
                white_mm = out_j["white_mm"]
                pial_mm = out_j["pial_mm"]
                prev_h_j = out_j["hidden"]
                stage_outputs.append(out_j)

        final = stage_outputs[-1]
        return {
            "white": final["white"],
            "pial": final["pial"],
            "midthickness": final["midthickness"],
            "white_mm": final["white_mm"],
            "pial_mm": final["pial_mm"],
            "midthickness_mm": final["midthickness_mm"],
            "thickness": final["thickness"],
            "thickness_mm": final["thickness_mm"],
            "normals": final["normals"],
            "normals_mm": final["normals_mm"],
            "obs_logits": final["obs_logits"],
            "obs_probs": final["obs_probs"],
            "stage_outputs": stage_outputs,
            "faces_mm": faces_mm,
            "physical_mm": True,
        }
