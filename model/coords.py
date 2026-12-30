"""Pure-NumPy hemisphere crop coordinate transforms and protocol descriptors for DDSurfer++."""
from __future__ import annotations

import math
from typing import Any, Dict, Sequence, Tuple

import numpy as np

DMRI_6CH_NAMES: Tuple[str, ...] = ("FA", "s_mid", "L2", "L3", "L1", "MD")
CROP_SHAPE: Tuple[int, int, int] = (112, 224, 176)
VOL_SHAPE: Tuple[int, int, int, int] = (6, 112, 224, 176)


def crop_ijk_to_grid(
    verts_ijk: np.ndarray,
    crop_shape: Sequence[int] = CROP_SHAPE,
    mirrored_x: bool = False,
) -> np.ndarray:
    """Convert crop voxel indices [V, 3] (i, j, k) -> F.grid_sample [-1, 1]^3 (W, H, D)."""
    v = np.asarray(verts_ijk, dtype=np.float64).copy()
    cshape = np.asarray(crop_shape, dtype=np.float64)
    if mirrored_x:
        v[:, 0] = (cshape[0] - 1.0) - v[:, 0]
    span = np.maximum(cshape - 1.0, 1.0)
    norm_dhw = 2.0 * (v / span[None, :]) - 1.0
    return norm_dhw[:, [2, 1, 0]].astype(np.float32)


def grid_to_crop_ijk(
    verts_grid: np.ndarray,
    crop_shape: Sequence[int] = CROP_SHAPE,
    mirrored_x: bool = False,
) -> np.ndarray:
    """Convert F.grid_sample [-1, 1]^3 (W, H, D) -> crop voxel indices [V, 3] (i, j, k)."""
    g = np.asarray(verts_grid, dtype=np.float64)
    cshape = np.asarray(crop_shape, dtype=np.float64)
    span = np.maximum(cshape - 1.0, 1.0)
    ijk = 0.5 * (g[:, [2, 1, 0]] + 1.0) * span[None, :]
    if mirrored_x:
        ijk[:, 0] = (cshape[0] - 1.0) - ijk[:, 0]
    return ijk


def compute_crop_grid_to_mm(
    crop_affine_ras: np.ndarray,
    crop_shape: Sequence[int] = CROP_SHAPE,
    mirrored_x: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact linear Jacobian J [3, 3] mapping grid_sample [-1, 1]^3 (W, H, D) -> centered canonical LH mm."""
    cshape = np.asarray(crop_shape, dtype=np.float64)
    aff3 = np.asarray(crop_affine_ras, dtype=np.float64)[:3, :3]
    half = 0.5 * np.maximum(cshape - 1.0, 1.0)
    m_g2ijk = np.array(
        [
            [0.0, 0.0, -half[0] if mirrored_x else half[0]],
            [0.0, half[1], 0.0],
            [half[2], 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    sx = np.diag([-1.0, 1.0, 1.0]) if mirrored_x else np.eye(3, dtype=np.float64)
    j_mat = sx @ aff3 @ m_g2ijk
    native_vox_mm = np.linalg.norm(aff3, axis=0)
    crop_span_mm = np.maximum(cshape - 1.0, 1.0) * native_vox_mm
    return j_mat.astype(np.float32), native_vox_mm.astype(np.float32), crop_span_mm.astype(np.float32)


def predicted_mm_to_scanner_ras(
    verts_mm: np.ndarray,
    grid_to_mm: np.ndarray,
    crop_affine_ras: np.ndarray,
    crop_shape: Sequence[int] = CROP_SHAPE,
    mirrored_x: bool = False,
) -> np.ndarray:
    """Invert centered canonical physical-mm vertices [V, 3] back to native scanner RAS mm [V, 3]."""
    inv_j = np.linalg.inv(np.asarray(grid_to_mm, dtype=np.float64))
    g = np.asarray(verts_mm, dtype=np.float64) @ inv_j.T
    ijk = grid_to_crop_ijk(g, crop_shape=crop_shape, mirrored_x=mirrored_x)
    aff = np.asarray(crop_affine_ras, dtype=np.float64)
    return (ijk @ aff[:3, :3].T + aff[:3, 3]).astype(np.float32)


def extract_protocol_vector(entry: Dict[str, Any]) -> np.ndarray:
    """4-D continuous acquisition protocol descriptor [mean_vox_mm, voxel_aniso, log_dom_bval, is_multishell]."""
    proto = entry.get("protocol") or {}
    vox = proto.get("voxel_size_mm") or [1.5, 1.5, 1.5]
    mean_vox = float(np.mean(vox))
    aniso = float(proto.get("voxel_anisotropy") or (max(vox) / max(min(vox), 1e-4)))
    max_b = float(proto.get("max_bval") or 1000.0)
    b_shells = proto.get("b_shells") or [int(round(max_b))]
    dom_b = float(min((b for b in b_shells if 350 <= b <= 1700), default=max_b))
    is_ms = 1.0 if proto.get("is_multishell", False) else 0.0
    return np.array(
        [mean_vox, aniso, math.log(max(dom_b, 100.0) / 1000.0), is_ms],
        dtype=np.float32,
    )
