"""Pure-PyTorch 3D mesh graph ops, physical-mm transforms, volumetric sampling, and canonical template loader."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_ckpt

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEMPLATE_DIR = REPO_ROOT / "template"


def signed_mesh_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def ensure_outward_winding(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    f = np.asarray(faces, dtype=np.int64)
    if len(f) > 0 and signed_mesh_volume(verts, f) < 0.0:
        return f[:, [0, 2, 1]].copy()
    return f.copy()


def make_icosphere_template(subdivisions: int = 3, radius: float = 0.55) -> Tuple[np.ndarray, np.ndarray]:
    t = (1.0 + np.sqrt(5.0)) / 2.0
    verts = np.array(
        [
            [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
            [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
            [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
        ],
        dtype=np.float32,
    )
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = np.array(
        [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ],
        dtype=np.int64,
    )
    for _ in range(subdivisions):
        edge_mid = {}
        v_list = verts.tolist()

        def mid(i: int, j: int) -> int:
            key = (i, j) if i < j else (j, i)
            if key not in edge_mid:
                p = 0.5 * (np.array(v_list[i]) + np.array(v_list[j]))
                p /= max(np.linalg.norm(p), 1e-12)
                edge_mid[key] = len(v_list)
                v_list.append(p.tolist())
            return edge_mid[key]

        new_faces = []
        for a, b, c in faces:
            ab, bc, ca = mid(int(a), int(b)), mid(int(b), int(c)), mid(int(c), int(a))
            new_faces.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
        verts = np.asarray(v_list, dtype=np.float32)
        faces = np.asarray(new_faces, dtype=np.int64)
    v_grid = (verts * float(radius)).astype(np.float32)
    return v_grid, ensure_outward_winding(v_grid, faces)


def load_omni_canonical_template(
    name: str = "anat_ddsurfer_164k",
    radius: float = 0.55,
    template_dir: Union[str, Path] = DEFAULT_TEMPLATE_DIR,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load canonical hemisphere mesh template in normalized [-1, 1]^3 (W, H, D) grid coordinates."""
    raw = str(name).strip()
    key = raw.lower()
    p_direct = Path(raw)
    if p_direct.suffix == ".npz" and p_direct.exists():
        z = np.load(str(p_direct))
        v_grid = np.asarray(z["verts"], dtype=np.float32)
        f = ensure_outward_winding(v_grid, np.asarray(z["faces"], dtype=np.int64))
        return v_grid, f

    if key in ("anat_ddsurfer_164k", "anat_ico6", "anat_164k"):
        npz_p = Path(template_dir) / f"{key}.npz"
        if not npz_p.exists():
            raise FileNotFoundError(f"Canonical template '{key}' not found at {npz_p}")
        z = np.load(str(npz_p))
        v_grid = np.asarray(z["verts"], dtype=np.float32)
        f = ensure_outward_winding(v_grid, np.asarray(z["faces"], dtype=np.int64))
        return v_grid, f

    if key.startswith("ico"):
        subdiv = int(key.replace("ico", ""))
        return make_icosphere_template(subdivisions=subdiv, radius=radius)

    raise ValueError(f"Unknown template '{name}'. Expected 'anat_ddsurfer_164k', 'anat_ico6', 'ico3'..'ico7', or .npz")


def grid_to_mm_coords(verts_grid: torch.Tensor, grid_to_mm: torch.Tensor) -> torch.Tensor:
    with torch.autocast(device_type=verts_grid.device.type, enabled=False):
        j = grid_to_mm.to(device=verts_grid.device, dtype=torch.float32)
        if j.ndim == 2:
            j = j.unsqueeze(0).expand(verts_grid.shape[0], -1, -1)
        return torch.bmm(verts_grid.float(), j.transpose(1, 2))


def mm_to_grid_coords(verts_mm: torch.Tensor, mm_to_grid: torch.Tensor) -> torch.Tensor:
    with torch.autocast(device_type=verts_mm.device.type, enabled=False):
        inv_j = mm_to_grid.to(device=verts_mm.device, dtype=torch.float32)
        if inv_j.ndim == 2:
            inv_j = inv_j.unsqueeze(0).expand(verts_mm.shape[0], -1, -1)
        return torch.bmm(verts_mm.float(), inv_j.transpose(1, 2))


def orient_faces_for_jacobian(faces: torch.Tensor, grid_to_mm: torch.Tensor) -> torch.Tensor:
    with torch.autocast(device_type=faces.device.type, enabled=False):
        j0 = grid_to_mm[0].float() if grid_to_mm.ndim == 3 else grid_to_mm.float()
        det = float(torch.linalg.det(j0).item())
    if det < 0.0:
        return faces[:, [0, 2, 1]].contiguous()
    return faces


def build_mesh_edges(faces: torch.Tensor) -> torch.Tensor:
    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
    edges = torch.cat([e01, e12, e20], dim=0)
    edges = torch.sort(edges, dim=1).values
    return torch.unique(edges, dim=0)


def compute_face_normals_and_areas(
    verts: torch.Tensor,
    faces: torch.Tensor,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    with torch.autocast(device_type=verts.device.type, enabled=False):
        v_f = verts.float()
        v0 = v_f[:, faces[:, 0]]
        v1 = v_f[:, faces[:, 1]]
        v2 = v_f[:, faces[:, 2]]
        cross = torch.cross(v1 - v0, v2 - v0, dim=-1)
        norm = cross.norm(dim=-1)
        unit_n = cross / norm.unsqueeze(-1).clamp_min(eps)
        areas = 0.5 * norm
        return unit_n, areas


def build_normalized_adjacency(num_verts: int, faces: torch.Tensor, device: torch.device) -> torch.Tensor:
    edges = build_mesh_edges(faces.to(device))
    src = torch.cat([edges[:, 0], edges[:, 1]], dim=0)
    dst = torch.cat([edges[:, 1], edges[:, 0]], dim=0)
    deg = torch.zeros(num_verts, device=device, dtype=torch.float32)
    deg.scatter_add_(0, src, torch.ones_like(src, dtype=torch.float32))
    vals = 1.0 / deg[src].clamp_min(1.0)
    idx = torch.stack([src, dst], dim=0)
    return torch.sparse_coo_tensor(idx, vals, size=(num_verts, num_verts), device=device).coalesce()


def compute_vertex_normals(verts: torch.Tensor, faces: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    with torch.autocast(device_type=verts.device.type, enabled=False):
        v_f = verts.float()
        b = v_f.shape[0]
        v0 = v_f[:, faces[:, 0]]
        v1 = v_f[:, faces[:, 1]]
        v2 = v_f[:, faces[:, 2]]
        fn = torch.cross(v1 - v0, v2 - v0, dim=-1)
        vn = torch.zeros_like(v_f)
        for k in range(3):
            idx = faces[:, k].view(1, -1, 1).expand(b, -1, 3)
            vn.scatter_add_(1, idx, fn)
        return vn / vn.norm(dim=-1, keepdim=True).clamp_min(eps)


def sample_multiscale_3d_features(
    feature_maps: Sequence[torch.Tensor],
    coords_norm: torch.Tensor,
) -> torch.Tensor:
    b, v_num, _ = coords_norm.shape
    grid = coords_norm.view(b, v_num, 1, 1, 3)
    sampled: List[torch.Tensor] = []
    for fm in feature_maps:
        s = F.grid_sample(fm, grid.to(fm.dtype), mode="bilinear", padding_mode="border", align_corners=True)
        sampled.append(s.squeeze(-1).squeeze(-1).transpose(1, 2))
    return torch.cat(sampled, dim=-1)


class SparseGraphResBlock(nn.Module):
    """Residual GraphConv block (self + neighbor aggregation) with LayerNorm + GELU + FiLM modulation."""

    def __init__(self, hidden_dim: int, cond_dim: int = 0, grad_checkpointing: bool = False) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.lin_self1 = nn.Linear(hidden_dim, hidden_dim)
        self.lin_nbr1 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.lin_self2 = nn.Linear(hidden_dim, hidden_dim)
        self.lin_nbr2 = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.GELU()
        self.film = nn.Linear(cond_dim, 2 * hidden_dim) if cond_dim > 0 else None
        self.grad_checkpointing = bool(grad_checkpointing)

    @staticmethod
    def _agg(adj: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            outs = [torch.sparse.mm(adj, x[i].float()).to(x.dtype) for i in range(x.shape[0])]
        return torch.stack(outs, dim=0)

    def _body(self, x: torch.Tensor, adj: torch.Tensor, cond: Optional[torch.Tensor]) -> torch.Tensor:
        h = self.norm1(x)
        if self.film is not None and cond is not None:
            gamma, beta = self.film(cond).chunk(2, dim=-1)
            h = h * (1.0 + 0.5 * torch.tanh(gamma[:, None, :])) + 0.5 * torch.tanh(beta[:, None, :])
        h = self.act(self.lin_self1(h) + self.lin_nbr1(self._agg(adj, h)))
        h = self.norm2(h)
        h = self.lin_self2(h) + self.lin_nbr2(self._agg(adj, h))
        return x + h

    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.grad_checkpointing and self.training and x.requires_grad:
            if cond is not None:
                return _grad_ckpt(lambda xi, ci: self._body(xi, adj, ci), x, cond, use_reentrant=False)
            return _grad_ckpt(lambda xi: self._body(xi, adj, None), x, use_reentrant=False)
        return self._body(x, adj, cond)
