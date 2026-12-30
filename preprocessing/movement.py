"""Head movement from the b0 volumes of a diffusion scan: rigid fit, movement of every volume, rotation of b-vectors.

A movement is a 4x4 matrix in scanner RAS (mm). It maps a point in the reference volume to the same point in the moved volume.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

B0_MAX = 100.0         # s/mm^2; volumes below this value are b0 volumes
B0_NEEDED = 6          # tested scans had 6 b0 volumes in 102 volumes
B0_LARGEST_GAP = 25    # volumes; largest gap of the tested scans
_LPS = np.diag([-1.0, -1.0, 1.0, 1.0])


def b0_volumes(bvals: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.asarray(bvals) < B0_MAX)


def spacing_problem(bvals: np.ndarray) -> Optional[str]:
    """Return the reason why b0 volumes cannot estimate movement for this scan, or None."""
    i = b0_volumes(bvals)
    if len(i) < B0_NEEDED:
        return f"the scan has {len(i)} b0 volumes (b < {B0_MAX:g}); at least {B0_NEEDED} are needed"
    gaps = np.diff(np.r_[0, i, len(bvals) - 1])
    if gaps.max() > B0_LARGEST_GAP:
        k = int(gaps.argmax())
        where = (
            "before the first b0"
            if k == 0
            else "after the last b0"
            if k == len(gaps) - 1
            else f"between the b0 volumes {i[k - 1]} and {i[k]} (counted from 0)"
        )
        return f"there are {gaps.max()} volumes {where}; at most {B0_LARGEST_GAP} are allowed"
    return None


def _sitk_image(volume: np.ndarray, affine: np.ndarray):
    import SimpleITK as sitk

    A = _LPS @ affine
    zooms = np.linalg.norm(A[:3, :3], axis=0)
    img = sitk.GetImageFromArray(np.ascontiguousarray(volume.astype(np.float32).transpose(2, 1, 0)))
    img.SetSpacing(zooms.tolist())
    img.SetDirection((A[:3, :3] / zooms).ravel().tolist())
    img.SetOrigin(A[:3, 3].tolist())
    return img


def rigid(fixed: np.ndarray, moving: np.ndarray, affine: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Rigid movement from `fixed` to `moving` (same grid) by mutual information.

    Uses one thread and a fixed sampling seed for deterministic results.
    """
    import SimpleITK as sitk

    threads = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    try:
        f, m = _sitk_image(fixed, affine), _sitk_image(moving, affine)
        r = sitk.ImageRegistrationMethod()
        r.SetMetricAsMattesMutualInformation(48)
        r.SetMetricSamplingStrategy(r.REGULAR)
        r.SetMetricSamplingPercentage(0.25, 42)
        r.SetMetricFixedMask(sitk.Cast(_sitk_image(mask, affine) > 0.5, sitk.sitkUInt8))
        r.SetInterpolator(sitk.sitkLinear)
        r.SetOptimizerAsRegularStepGradientDescent(1.0, 1e-4, 200)
        r.SetOptimizerScalesFromPhysicalShift()
        r.SetShrinkFactorsPerLevel((2, 1))
        r.SetSmoothingSigmasPerLevel((1, 0))
        r.SetInitialTransform(sitk.Euler3DTransform(), False)
        t = r.Execute(f, m)
    finally:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(threads)
    M = np.eye(4)
    M[:3, 3] = t.TransformPoint((0.0, 0.0, 0.0))
    M[:3, :3] = np.stack([np.array(t.TransformPoint(tuple(e))) - M[:3, 3] for e in np.eye(3)], axis=1)
    return _LPS @ M @ _LPS


def apply(M: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ M[:3, :3].T + M[:3, 3]


def mask_points(mask: np.ndarray, affine: np.ndarray, step: int = 50) -> np.ndarray:
    return apply(affine, np.argwhere(mask)[::step].astype(float))


def shift_mm(M: np.ndarray, points: np.ndarray) -> float:
    """Mean displacement of the masked brain points in mm."""
    return float(np.linalg.norm(apply(M, points) - points, axis=1).mean())


def movement_from_b0(
    b0: Sequence[np.ndarray],
    index: Sequence[int],
    count: int,
    affine: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Interpolate rigid movement [count, 4, 4] relative to the first b0 volume."""
    from scipy.spatial.transform import Rotation

    centre = mask_points(mask, affine, 1).mean(axis=0)
    par = [np.zeros(6)]
    for v in b0[1:]:
        M = rigid(b0[0], v, affine, mask)
        par.append(np.r_[apply(M, centre) - centre, Rotation.from_matrix(M[:3, :3]).as_rotvec()])
    p = np.stack([np.interp(np.arange(count), index, np.array(par)[:, j]) for j in range(6)], axis=1)
    out = np.tile(np.eye(4), (count, 1, 1))
    out[:, :3, :3] = Rotation.from_rotvec(p[:, 3:]).as_matrix()
    out[:, :3, 3] = centre + p[:, :3] - out[:, :3, :3] @ centre
    return out


def rotate_bvecs(bvecs: np.ndarray, movement: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Rotate FSL b-vectors [3, N] for the volumes after head motion is removed."""
    A = affine[:3, :3] / np.linalg.norm(affine[:3, :3], axis=0)
    if np.linalg.det(A) > 0:
        A = A @ np.diag([-1.0, 1.0, 1.0])
    g = np.linalg.solve(A, np.einsum("nji,jn->in", movement[:, :3, :3], A @ bvecs))
    length = np.linalg.norm(g, axis=0)
    return np.where(length > 1e-6, g / np.maximum(length, 1e-6) * np.linalg.norm(bvecs, axis=0), 0.0)


def resample(
    volume: np.ndarray,
    movement: np.ndarray,
    affine: np.ndarray,
    shift: Optional[np.ndarray] = None,
    axis: int = 0,
) -> np.ndarray:
    """Single cubic resampling to the reference head with optional susceptibility distortion shift."""
    from scipy.ndimage import map_coordinates

    x = np.stack(np.meshgrid(*[np.arange(s, dtype=np.float64) for s in volume.shape], indexing="ij"))
    gain = 1.0
    if shift is not None:
        x[axis] += shift
        gain = np.clip(1.0 + np.gradient(shift, axis=axis), 0.2, 5.0)
    K = np.linalg.inv(affine) @ movement @ affine
    x = np.einsum("ij,j...->i...", K[:3, :3], x) + K[:3, 3][:, None, None, None]
    return (np.maximum(map_coordinates(volume.astype(np.float32), x, order=3, mode="nearest"), 0.0) * gain).astype(
        np.float32
    )


def coarse(volume: np.ndarray, affine: np.ndarray, target_mm: float = 2.5) -> Tuple[np.ndarray, np.ndarray]:
    """Block-average volume to approximately `target_mm` isotropic voxels."""
    n = np.maximum(np.round(target_mm / np.linalg.norm(affine[:3, :3], axis=0)), 1).astype(int)
    size = np.array(volume.shape) // n
    v = volume[tuple(slice(0, s * k) for s, k in zip(size, n))].astype(np.float32)
    v = v.reshape(size[0], n[0], size[1], n[1], size[2], n[2]).mean(axis=(1, 3, 5))
    B = np.eye(4)
    B[:3, :3], B[:3, 3] = np.diag(n), (n - 1) / 2
    return v, affine @ B


def b0_movement(b0: Sequence[np.ndarray], affine: np.ndarray, mask: np.ndarray) -> List[float]:
    """Mean brain displacement (mm) of each b0 volume relative to the first b0."""
    small = [coarse(v, affine)[0] for v in b0]
    m, A = coarse(mask, affine)
    points = mask_points(m > 0.5, A, 10)
    return [0.0] + [shift_mm(rigid(small[0], v, A, m > 0.5), points) for v in small[1:]]
