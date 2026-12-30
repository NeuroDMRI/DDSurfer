"""Native WLLS diffusion tensor estimation, FSL FLIRT pose estimation, and 6-channel hemisphere crops for DDSurfer++."""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform, binary_closing, binary_dilation, binary_fill_holes

from model.coords import CROP_SHAPE, extract_protocol_vector
from utils.files import atomic_json, sha256_file

MAX_B = 1650.0  # s/mm^2; tensor fit and mean diffusion-weighted image use no higher b-value
CHANNELS = ("fa", "s_mid", "l2", "l3", "l1", "md")
TEMPLATE_FILES = (
    "anat_ddsurfer_164k.npz",
    "lh_template_crop.npz",
    "rh_template_crop.npz",
    "template_40w_md.nii.gz",
)
NATIVE_DTI_SPECS = (
    ("b0", "b0"),
    ("FA", "fa"),
    ("MD", "md"),
    ("MaxEigenvalue", "l1"),
    ("MidEigenvalue", "l2"),
    ("MinEigenvalue", "l3"),
    ("Trace", "trace"),
    ("s_mid", "s_mid"),
)


class Scan(NamedTuple):
    dwi: np.ndarray        # [X, Y, Z, N]; volumes with b <= MAX_B
    bvals: np.ndarray
    bvecs: np.ndarray      # [3, N]
    affine: np.ndarray     # [4, 4] voxel -> scanner RAS mm
    mask: np.ndarray       # [X, Y, Z] bool
    protocol: np.ndarray   # [4] continuous acquisition descriptor
    header: object = None  # original nibabel header (for faithful native NIfTI export)


def protocol_vector(bvals: np.ndarray, zooms: Sequence[float]) -> np.ndarray:
    """Compute the 4-D continuous protocol conditioning vector from b-values and voxel sizes."""
    shells: List[int] = []
    for b in sorted({int(round(b / 100.0) * 100) for b in bvals[bvals >= 100.0]}):
        if not shells or abs(b - shells[-1]) > 200:
            shells.append(b)
        else:
            shells[-1] = int(round(0.5 * (shells[-1] + b) / 100.0) * 100)
    vox = [round(float(z), 3) for z in zooms]
    return extract_protocol_vector(
        {
            "protocol": {
                "voxel_size_mm": vox,
                "voxel_anisotropy": round(max(vox) / max(min(vox), 1e-6), 3),
                "b_shells": shells,
                "is_multishell": len(shells) >= 2,
                "max_bval": int(round(float(bvals.max()))),
            }
        }
    )


def load_scan(dwi, bval, bvec, mask) -> Scan:
    """Load and validate a corrected 4D DWI, FSL bval/bvec, and native-grid 3D brain mask."""
    for what, p in (("diffusion data", dwi), ("b-values", bval), ("b-vectors", bvec), ("brain mask", mask)):
        if not Path(p).exists():
            raise FileNotFoundError(f"{what}: {p} does not exist")
    img = nib.load(str(dwi))
    b = np.loadtxt(str(bval)).reshape(-1)
    g = np.loadtxt(str(bvec))
    m = nib.load(str(mask))
    if g.ndim == 2 and g.shape[0] != 3 and g.shape[1] == 3:
        g = g.T
    if len(img.shape) != 4 or g.shape != (3, len(b)) or img.shape[3] != len(b):
        raise ValueError(f"Diffusion data {img.shape}, {len(b)} b-values and b-vectors {g.shape} do not fit together")
    if m.shape[:3] != img.shape[:3] or not np.allclose(m.affine, img.affine, atol=1e-2):
        raise ValueError("The brain mask is not on the grid of the diffusion data")
    if not (np.isfinite(b).all() and np.isfinite(g).all()):
        raise ValueError("The b-values or b-vectors have values that are not finite")
    keep = np.where(b <= MAX_B)[0]
    data = np.asarray(img.dataobj)[..., keep].astype(np.float32)
    region = np.asarray(m.dataobj).reshape(img.shape[:3]) > 0.5
    if not np.isfinite(data).all():
        raise ValueError("The diffusion data have values that are not finite")
    if region.sum() < 1000:
        raise ValueError(f"The brain mask has only {int(region.sum())} voxels")
    return Scan(
        data,
        b[keep],
        g[:, keep],
        img.affine.astype(np.float64),
        region,
        protocol_vector(b, img.header.get_zooms()[:3]),
        img.header.copy(),
    )


def select_volumes(dwi: np.ndarray, bvals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Select tensor-fit volumes and mean diffusion-weighted volumes while dropping outlying signals."""
    b0 = np.where(bvals < 100.0)[0]
    high = np.where((bvals >= 400.0) & (bvals <= MAX_B))[0]
    fit = np.where((bvals >= 250.0) & (bvals <= MAX_B))[0] if len(high) < 20 else high
    if len(b0) < 1 or len(high) < 12:
        raise ValueError(
            f"Needed: one volume with b < 100 and 12 with b = 400-1650; found {len(b0)} and {len(high)}"
        )

    def inliers(idx, below, above):
        s = dwi[..., idx].mean(axis=(0, 1, 2))
        mid = float(np.median(s))
        mad = float(np.median(np.abs(s - mid))) * 1.4826 + 1e-6
        return idx[(s > mid - below * mad) & (s < mid + above * mad)]

    r = np.round(bvals[high] / 100.0) * 100.0
    value, count = np.unique(r, return_counts=True)
    mean = high[np.abs(r - value[np.argmax(count)]) <= 150.0]
    if len(mean) >= 12:
        clean = inliers(mean, 4.5, 5.5)
        fit = np.setdiff1d(fit, np.setdiff1d(mean, clean))
        enough = len(clean) >= 12
    else:
        fit = inliers(fit, 5.0, 6.0)
        clean = np.intersect1d(high[(bvals[high] >= 600.0) & (bvals[high] <= 1300.0)], fit)
        enough = len(fit) >= 12 and len(clean) >= 4
    if not enough:
        raise ValueError("Too few diffusion volumes without signal outliers")
    return np.sort(np.concatenate([b0, fit])), clean


def fit_tensor(
    dwi: np.ndarray,
    bvals: np.ndarray,
    bvecs: np.ndarray,
    affine: np.ndarray,
    mask: np.ndarray,
    chunk: int = 8192,
) -> Dict[str, np.ndarray]:
    """Two-step weighted least-squares tensor fit; eigenvalues in um^2/ms, clamped to [0.05, 5.0]."""
    b = bvals.astype(np.float64) / 1000.0
    norm = np.linalg.norm(bvecs, axis=0)
    g = np.where(norm > 1e-6, bvecs / np.maximum(norm, 1e-6), 0.0)
    if np.linalg.det(affine[:3, :3]) > 0:  # FSL convention
        g = g * np.array([[-1.0], [1.0], [1.0]])
    g = affine[:3, :3] / np.linalg.norm(affine[:3, :3], axis=0) @ g
    norm = np.linalg.norm(g, axis=0)
    x, y, z = np.where(norm > 1e-6, g / np.maximum(norm, 1e-6), 0.0)
    X = np.column_stack(
        [np.ones_like(b), -b * x * x, -b * y * y, -b * z * z, -2 * b * x * y, -2 * b * x * z, -2 * b * y * z]
    )
    if np.linalg.matrix_rank(X) < 7:
        raise ValueError("The gradient directions do not determine a diffusion tensor")
    Y = np.log(np.clip(dwi[mask].astype(np.float64), 1e-3, None))
    first = Y @ np.linalg.pinv(X).T
    ev = np.empty((len(Y), 3))
    for i in range(0, len(Y), chunk):
        s = np.clip(np.exp(np.clip(first[i : i + chunk] @ X.T, -10.0, 15.0)), 1e-3, 1e6)
        Xw = X[None] * (s * s)[:, :, None]
        A = np.einsum("cki,kj->cij", Xw, X)
        A[:, np.arange(7), np.arange(7)] += 1e-8
        d = np.linalg.solve(A, np.einsum("cki,ck->ci", Xw, Y[i : i + chunk])[..., None])[..., 0]
        ev[i : i + chunk] = np.linalg.eigvalsh(d[:, [1, 4, 5, 4, 2, 6, 5, 6, 3]].reshape(-1, 3, 3))
    l3, l2, l1 = np.clip(ev, 0.05, 5.0).T
    fa = np.clip(
        np.sqrt(0.5 * ((l1 - l2) ** 2 + (l2 - l3) ** 2 + (l3 - l1) ** 2))
        / (np.sqrt(l1**2 + l2**2 + l3**2) + 1e-12),
        0.0,
        1.0,
    )
    out = {}
    for name, v in dict(fa=fa, l1=l1, l2=l2, l3=l3, md=(l1 + l2 + l3) / 3.0, trace=l1 + l2 + l3).items():
        out[name] = np.zeros(mask.shape, np.float32)
        out[name][mask] = v
    return out


def _fsl_scale(img) -> np.ndarray:
    z = [float(x) for x in img.header.get_zooms()[:3]]
    F = np.diag([*z, 1.0])
    if np.linalg.det(img.affine[:3, :3]) > 0:
        F[0, 0], F[0, 3] = -z[0], (img.shape[0] - 1) * z[0]
    return F


def find_flirt(flirt: Optional[str] = None) -> str:
    """Resolve FSL FLIRT executable from --flirt, $FSLDIR/bin, or PATH."""
    if flirt:
        if not Path(flirt).is_file():
            raise FileNotFoundError(f"FSL FLIRT: {flirt} does not exist")
        return str(flirt)
    local = Path(os.environ.get("FSLDIR", "")) / "bin" / "flirt"
    path = str(local) if os.environ.get("FSLDIR") and local.is_file() else shutil.which("flirt")
    if not path:
        raise FileNotFoundError("FSL FLIRT is not found: set FSLDIR, or give --flirt, or give the pose with --pose")
    return path


def find_pose(md: np.ndarray, mask: np.ndarray, affine: np.ndarray, template_md, flirt: str) -> np.ndarray:
    """Estimate affine transform (scanner RAS -> template RAS) via FSL FLIRT on MD (9 DOF, fallback 7 DOF)."""
    with tempfile.TemporaryDirectory(prefix="ddsurfer_pose_") as td:
        src = nib.as_closest_canonical(nib.Nifti1Image(np.where(mask, md, 0.0).astype(np.float32), affine))
        ref = nib.as_closest_canonical(nib.load(str(template_md)))
        nib.save(src, f"{td}/md.nii.gz")
        nib.save(ref, f"{td}/template.nii.gz")
        env = {**os.environ, "FSLOUTPUTTYPE": "NIFTI_GZ"}
        tried = []
        for dof, cost in (("9", "normmi"), ("7", "corratio")):
            cmd = [
                flirt,
                "-in",
                f"{td}/md.nii.gz",
                "-ref",
                f"{td}/template.nii.gz",
                "-omat",
                f"{td}/{dof}.mat",
                "-dof",
                dof,
                "-cost",
                cost,
            ]
            for ax in "xyz":
                cmd += [f"-searchr{ax}", "-25", "25"]
            r = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if r.returncode or not Path(f"{td}/{dof}.mat").exists():
                raise RuntimeError(f"FSL FLIRT failed: {(r.stderr or r.stdout).strip()[-300:]}")
            T = (
                ref.affine
                @ np.linalg.inv(_fsl_scale(ref))
                @ np.loadtxt(f"{td}/{dof}.mat")
                @ _fsl_scale(src)
                @ np.linalg.inv(src.affine)
            )
            U, sv, Vt = np.linalg.svd(T[:3, :3])
            R = U @ Vt
            angle = math.degrees(math.acos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))
            scale = float(np.cbrt(sv.prod()))
            if (
                np.linalg.det(T[:3, :3]) > 0
                and angle <= 45.0
                and np.diag(R).min() >= 0.5
                and sv[0] / max(sv[-1], 1e-6) <= 1.25
                and 0.45 <= scale <= 1.25
            ):
                return T
            tried.append(
                f"{dof} dof: rotation {angle:.0f} degrees, scale {scale:.2f}, stretch {sv[0] / max(sv[-1], 1e-6):.2f}"
            )
    raise ValueError(
        f"No plausible pose in the template ({'; '.join(tried)}); "
        "check the brain mask and image orientation, or pass --pose"
    )


def hemisphere_shift(T: np.ndarray, tpl_aff: np.ndarray, mask: np.ndarray, affine: np.ndarray, hemi: str) -> np.ndarray:
    """Shift the hemisphere crop window so the hemisphere brain mask stays inside the crop."""
    q = np.argwhere(mask)
    if len(q) > 50000:
        q = q[:: max(len(q) // 25000, 1)]
    x = nib.affines.apply_affine(affine, q)
    mid = float(np.median(x[:, 0]))
    part = x[x[:, 0] <= mid + 4.0] if hemi == "lh" else x[x[:, 0] >= mid - 4.0]
    c = nib.affines.apply_affine(np.linalg.inv(tpl_aff) @ T, part if len(part) >= 100 else x)
    size, lo, hi = np.array(CROP_SHAPE, float), np.percentile(c, 0.5, axis=0), np.percentile(c, 99.5, axis=0)
    S = np.eye(4)
    for a in range(3):
        if lo[a] < 3.0 and hi[a] + (3.0 - lo[a]) < size[a] - 3.0:
            S[a, 3] = 3.0 - lo[a]
        elif hi[a] > size[a] - 3.0 and lo[a] - (hi[a] - (size[a] - 3.0)) > 3.0:
            S[a, 3] = (size[a] - 3.0) - hi[a]
    return tpl_aff @ S @ np.linalg.inv(tpl_aff) @ T


def _normalise(a: np.ndarray, mask: np.ndarray) -> np.ndarray:
    v = a[mask]
    v = np.clip(v, *np.percentile(v, [0.5, 99.5]))
    out = np.zeros(a.shape, np.float32)
    out[mask] = (v - float(v.mean())) / (float(v.std()) + 1e-8)
    return out


def crop(maps: Dict[str, np.ndarray], mask: np.ndarray, affine: np.ndarray, crop_affine: np.ndarray) -> np.ndarray:
    """Extract [6, 112, 224, 176] normalized channels on the grid of `crop_affine` (voxel -> scanner RAS)."""
    M = np.linalg.inv(affine) @ crop_affine

    def warp(a):
        return affine_transform(
            a.astype(np.float32), M[:3, :3], offset=M[:3, 3], output_shape=CROP_SHAPE, order=1, mode="constant", cval=0.0
        )

    inside = warp(mask) > 0.5
    return np.stack([np.where(inside, warp(_normalise(maps[c], mask)), 0.0).astype(np.float16) for c in CHANNELS]).astype(
        np.float32
    )


def prepare_with_maps(
    scan: Scan,
    template_dir,
    *,
    flirt: Optional[str] = None,
    pose: Optional[np.ndarray] = None,
    dilate: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray, Dict[str, np.ndarray]]:
    """Compute native DTI maps, pose transform, and normalized 6-channel hemisphere crops."""
    tight = binary_fill_holes(binary_closing(scan.mask, iterations=1))
    mask = binary_dilation(tight, iterations=1) if dilate else tight
    fit, mean = select_volumes(scan.dwi, scan.bvals)
    maps = fit_tensor(scan.dwi[..., fit], scan.bvals[fit], scan.bvecs[:, fit], scan.affine, mask)
    maps["s_mid"] = scan.dwi[..., mean].mean(axis=3).astype(np.float32)
    b0_idx = np.where(scan.bvals < 100.0)[0]
    maps["b0"] = scan.dwi[..., b0_idx].mean(axis=3).astype(np.float32)
    tpl = Path(template_dir)
    T = (
        find_pose(maps["md"], tight, scan.affine, tpl / "template_40w_md.nii.gz", find_flirt(flirt))
        if pose is None
        else np.asarray(pose, float)
    )
    crops, affines = {}, {}
    for h in ("lh", "rh"):
        tpl_aff = np.load(tpl / f"{h}_template_crop.npz")["tpl_aff"].astype(np.float64)
        affines[h] = np.linalg.inv(hemisphere_shift(T, tpl_aff, tight, scan.affine, h)) @ tpl_aff
        crops[h] = crop(maps, mask, scan.affine, affines[h])
    return crops, affines, T, maps


def prepare(
    scan: Scan,
    template_dir,
    *,
    flirt: Optional[str] = None,
    pose: Optional[np.ndarray] = None,
    dilate: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray]:
    """Return hemisphere crops, crop affines (voxel -> scanner RAS), and scanner->template pose."""
    crops, affines, T, _ = prepare_with_maps(scan, template_dir, flirt=flirt, pose=pose, dilate=dilate)
    return crops, affines, T


def _save_native_nifti(data: np.ndarray, scan: Scan, destination: Path) -> None:
    header = scan.header.copy() if scan.header is not None else nib.Nifti1Header()
    img = nib.Nifti1Image(np.asarray(data, dtype=np.float32), scan.affine, header)
    img.set_data_dtype(np.float32)
    img.header.set_slope_inter(1.0, 0.0)
    if scan.header is not None:
        img.set_qform(scan.header.get_qform(), int(scan.header["qform_code"]))
        img.set_sform(scan.header.get_sform(), int(scan.header["sform_code"]))
    tmp = destination.with_name(f".{destination.name}.{os.getpid()}.tmp.nii.gz")
    try:
        nib.save(img, str(tmp))
        os.replace(tmp, destination)
    finally:
        if tmp.exists():
            tmp.unlink()


def export_native_dti(
    subject: str,
    scan: Scan,
    maps: Dict[str, np.ndarray],
    output_dir: Path,
    log_path: Path,
) -> Dict[str, Dict[str, object]]:
    """Save native-grid scalar DTI maps and mean b0 under `output_dir`, writing a verified JSON summary."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scalar_maps: Dict[str, Dict[str, object]] = {}
    for label, key in NATIVE_DTI_SPECS:
        arr = maps[key]
        out_path = output_dir / f"{subject}-{label}.nii.gz"
        _save_native_nifti(arr, scan, out_path)
        scalar_maps[label] = {
            "file": f"dti/{out_path.name}",
            "sha256": sha256_file(out_path),
            "shape": list(arr.shape),
        }
    atomic_json(
        log_path,
        {
            "subject": subject,
            "method": "two_step_wlls_dti",
            "max_bval_s_per_mm2": MAX_B,
            "diffusivity_units": "um^2/ms",
            "coordinate_space": "native_dwi_grid",
            "affine": scan.affine.tolist(),
            "protocol_vector": [round(float(x), 6) for x in scan.protocol],
            "scalar_maps": scalar_maps,
        },
    )
    return scalar_maps
