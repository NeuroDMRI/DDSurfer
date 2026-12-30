"""Optional raw diffusion MRI preprocessing: FSL topup, eddy (or b0 motion), and SynthStrip brain mask.

Input: one run of raw DWI and one opposite phase-encoding b0 volume. Requires FSL and FreeSurfer mri_synthstrip.
Nothing is replaced silently: missing tools, directions, or readout times fail before expensive steps start.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np

from . import movement as MV

DIRECTIONS = {"i": (1, 0, 0), "i-": (-1, 0, 0), "j": (0, 1, 0), "j-": (0, -1, 0)}  # BIDS voxel axes
RECORD = "correction.json"
CREATOR = "ddsurfer.raw_input"
KNOWN_CREATORS = (CREATOR, "ddsurfer_omni.raw_input")
FOLDER = "dwi"
B0_WARNING = (
    "single volumes can differ from eddy by up to about 2 mm. Region volumes can differ from the eddy route by "
    "more than 10 % in small regions. Use one route for a whole study."
)
NOT_CORRECTED = "non-linearity of the gradient coil is not corrected"
FILES = ("data.nii.gz", "bvals", "bvecs", "mask.nii.gz", RECORD, "topup.log", "eddy.log")
EDDY_NAMES = ("eddy", "eddy_cuda*", "eddy_cpu", "eddy_openmp")
SHELL_VOLUMES = 6


class CorrectionError(ValueError):
    """Raw data cannot be corrected; message is user-facing."""


class Plan(NamedTuple):
    dwi: Path
    bvals: np.ndarray
    bvecs: np.ndarray
    opposite: Path
    motion: str                      # "eddy" or "b0"
    direction: Tuple[str, str]       # raw data and opposite b0
    readout: Tuple[float, float]     # seconds
    topup: str
    config: str
    eddy: Optional[str]
    synthstrip: str
    notes: List[str]


class Corrected(NamedTuple):
    dwi: Path
    bval: Path
    bvec: Path
    mask: Path
    notes: List[str]


def sidecar(path) -> Dict[str, object]:
    """Read matching BIDS .json sidecar if present; empty dict otherwise."""
    p = Path(path)
    p = p.with_name(re.sub(r"\.nii(\.gz)?$", "", p.name) + ".json")
    if not p.is_file():
        return {}
    try:
        d = json.loads(p.read_text())
    except (ValueError, UnicodeDecodeError) as e:
        raise CorrectionError(f"{p} is not a valid JSON file: {e}") from e
    return d if isinstance(d, dict) else {}


def find_program(
    names: Sequence[str],
    what: str,
    option: str = "",
    given: Optional[str] = None,
    home: str = "FSLDIR",
    home_override: Optional[Path] = None,
) -> str:
    """Resolve executable from explicit path, $home/bin, or PATH; returns an absolute path without following links."""
    if given:
        path = shutil.which(given)
        if path is None:
            raise CorrectionError(
                f"{what}: {given} is not a program"
                + ("" if os.path.dirname(given) else " on PATH; for a file in this folder give ./" + given)
            )
        return os.path.abspath(path)
    folders: List[Path] = []
    if home_override is not None:
        folders.append(Path(home_override).expanduser() / "bin")
    elif os.environ.get(home):
        folders.append(Path(os.environ[home]) / "bin")
    folders += [Path(p) for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    for folder in folders:
        for name in names:
            hits = sorted(p for p in folder.glob(name) if p.is_file() and os.access(p, os.X_OK)) if folder.is_dir() else []
            if hits:
                return os.path.abspath(hits[-1])
    raise CorrectionError(
        f"{what} is not found: install it and set {home}, or put it on PATH" + (f", or give {option}" if option else "")
    )


def topup_config(topup: str) -> str:
    folders = ([Path(os.environ["FSLDIR"])] if os.environ.get("FSLDIR") else []) + [Path(topup).resolve().parent.parent]
    for f in folders:
        if (f / "etc/flirtsch/b02b0.cnf").is_file():
            return os.path.abspath(f / "etc/flirtsch/b02b0.cnf")
    raise CorrectionError(
        f"The settings file etc/flirtsch/b02b0.cnf of topup is not found in {' or '.join(str(f) for f in folders)}: "
        "set FSLDIR to the FSL folder"
    )


def _directions(dwi, opposite, pe_dir, opposite_pe_dir, readout, opposite_readout):
    a, b, notes = sidecar(dwi), sidecar(opposite), []
    d1 = pe_dir or a.get("PhaseEncodingDirection")
    if d1 not in DIRECTIONS:
        raise CorrectionError(
            "The phase-encoding direction of the raw data is not known: give --pe-dir i, i-, j or j- (voxel axis), "
            f"or a BIDS .json file with PhaseEncodingDirection (found: {d1})"
        )
    opposite_of_d1 = d1[0] if d1.endswith("-") else d1 + "-"
    d2 = opposite_pe_dir or b.get("PhaseEncodingDirection")
    if d2 is None:
        d2 = opposite_of_d1
        notes.append(f"no file gives the direction of the opposite b0; it is taken as {d2}")
    if d2 != opposite_of_d1:
        raise CorrectionError(
            f"The two images do not have opposite phase-encoding directions: {d1} and {d2}. "
            f"If the .json file is wrong, give --opposite-pe-dir {opposite_of_d1}"
        )
    t1 = readout if readout is not None else a.get("TotalReadoutTime")
    if t1 is None:
        raise CorrectionError("The readout time is not known: give --readout SECONDS, or a BIDS .json file with TotalReadoutTime")
    t2 = opposite_readout if opposite_readout is not None else b.get("TotalReadoutTime")
    if t2 is None:
        t2 = t1
        notes.append("no file gives the readout time of the opposite b0; the time of the raw data is used")
    try:
        t1, t2 = float(t1), float(t2)
    except (TypeError, ValueError) as e:
        raise CorrectionError(f"The readout times {t1} and {t2} are not numbers") from e
    if not (0.001 < t1 < 1.0 and 0.001 < t2 < 1.0):
        raise CorrectionError(f"The readout times {t1:g} and {t2:g} are not plausible; the unit is seconds")
    return (d1, d2), (t1, t2), notes


def _check_shells(bvals: np.ndarray) -> None:
    left = np.sort(bvals[bvals >= MV.B0_MAX])
    while len(left):
        shell = left[left <= left[0] + 200.0]
        if len(shell) < SHELL_VOLUMES:
            raise CorrectionError(
                f"The scan has only {len(shell)} volumes near b = {shell.mean():.0f}; for eddy each shell needs "
                f"{SHELL_VOLUMES}. Correct the data with your own steps and run without --raw"
            )
        left = left[len(shell) :]


def make_plan(
    dwi,
    bval,
    bvec,
    opposite,
    *,
    motion: str = "eddy",
    pe_dir: Optional[str] = None,
    opposite_pe_dir: Optional[str] = None,
    readout: Optional[float] = None,
    opposite_readout: Optional[float] = None,
    eddy: Optional[str] = None,
    freesurfer_home: Optional[Path] = None,
) -> Plan:
    """Validate all inputs, metadata, and external programs before launching topup/eddy."""
    for what, p in (("raw diffusion data", dwi), ("b-values", bval), ("b-vectors", bvec), ("opposite b0", opposite)):
        if not Path(p).is_file():
            raise FileNotFoundError(f"{what}: {p} does not exist")
    img = nib.load(str(dwi))
    opp = nib.load(str(opposite))
    b = np.loadtxt(str(bval)).reshape(-1)
    g = np.loadtxt(str(bvec))
    if g.ndim == 2 and g.shape[0] != 3 and g.shape[1] == 3:
        g = g.T
    if len(img.shape) != 4 or g.shape != (3, len(b)) or img.shape[3] != len(b):
        raise CorrectionError(f"Raw data {img.shape}, {len(b)} b-values and b-vectors {g.shape} do not fit together")
    if not (np.isfinite(b).all() and np.isfinite(g).all()):
        raise CorrectionError("The b-values or b-vectors have values that are not finite")
    if len(MV.b0_volumes(b)) == 0:
        raise CorrectionError(f"The raw data have no b0 volume (b < {MV.B0_MAX:g})")
    if opp.shape[:3] != img.shape[:3] or not np.allclose(opp.affine[:3, :3], img.affine[:3, :3], atol=0.05):
        raise CorrectionError(
            f"The opposite b0 {opp.shape[:3]} is not on the same grid as the raw data {img.shape[:3]} "
            "(size, voxel size and orientation)"
        )
    direction, times, notes = _directions(dwi, opposite, pe_dir, opposite_pe_dir, readout, opposite_readout)
    if len(opp.shape) == 4 and opp.shape[3] > 1:
        notes.append(f"the opposite file has {opp.shape[3]} volumes; the first one is used as the b0")
    problem = MV.spacing_problem(b)
    if motion == "b0":
        if problem:
            raise CorrectionError(f"--motion b0 is not possible for this scan: {problem}. Use eddy (--motion eddy)")
        program = None
    elif motion == "eddy":
        try:
            program = find_program(EDDY_NAMES, "FSL eddy", "--eddy", eddy)
        except CorrectionError as e:
            raise CorrectionError(
                f"{e}. The fast option --motion b0 "
                + (f"is not possible for this scan: {problem}" if problem else f"is possible for this scan ({B0_WARNING})")
            ) from e
        _check_shells(b)
    else:
        raise CorrectionError(f"--motion {motion}: the choices are eddy and b0")
    topup = find_program(("topup",), "FSL topup")
    synthstrip = find_program(
        ("mri_synthstrip",),
        "SynthStrip (mri_synthstrip of FreeSurfer)",
        home="FREESURFER_HOME",
        home_override=freesurfer_home,
    )
    return Plan(Path(dwi), b, g, Path(opposite), motion, direction, times, topup, topup_config(topup), program, synthstrip, notes)


def _run(cmd: Sequence[str], folder: Path, log: Path, what: str) -> None:
    env = {**os.environ, "FSLOUTPUTTYPE": "NIFTI_GZ"}
    with open(log, "w") as f:
        code = subprocess.run([str(c) for c in cmd], cwd=folder, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    if code:
        text = " ".join(log.read_text(errors="replace")[-400:].split())
        raise CorrectionError(
            f"{what} failed (exit code {code}); there is no second try with another program. Log: {log}. Last lines: {text}"
        )


def _save(data: np.ndarray, like, path: Path, dtype=np.float32) -> None:
    img = nib.Nifti1Image(data.astype(dtype), like.affine, like.header.copy())
    img.set_data_dtype(dtype)
    img.header.set_slope_inter(1.0, 0.0)
    img.header["descrip"] = b""
    nib.save(img, str(path))


def _pad_even(a: np.ndarray) -> np.ndarray:
    """Pad odd spatial dimensions by repeating the last plane for FSL topup."""
    return np.pad(a, [(0, s % 2) if k < 3 else (0, 0) for k, s in enumerate(a.shape)], mode="edge")


def _synthstrip(program: str, volume: np.ndarray, like, work: Path, name: str, log: Path) -> np.ndarray:
    from scipy.ndimage import binary_fill_holes

    _save(volume, like, work / f"{name}.nii.gz")
    _run([program, "-i", work / f"{name}.nii.gz", "-m", work / f"{name}_mask.nii.gz"], work, log, "SynthStrip")
    m = np.asarray(nib.load(str(work / f"{name}_mask.nii.gz")).dataobj).reshape(volume.shape) > 0.5
    if m.sum() < 1000:
        raise CorrectionError(f"SynthStrip found only {int(m.sum())} brain voxels in the {name} image")
    return binary_fill_holes(m)


def _agreement(a: np.ndarray, b: np.ndarray) -> float:
    m = a > 0.25 * np.percentile(a, 98)
    return float(np.corrcoef(a[m], b[m])[0, 1])


def _is_inside(path, folder: Path) -> bool:
    p = Path(os.path.abspath(path))
    return folder.is_dir() and any(q.exists() and q.samefile(folder) for q in (*p.parents, *p.resolve().parents))


def prepare_folder(out, inputs: Sequence) -> Path:
    """Prepare `out/dwi` safely, refusing to overwrite non-DDSurfer files or input files."""
    folder = Path(out) / FOLDER
    for p in inputs:
        if _is_inside(p, folder):
            raise CorrectionError(
                f"The input {p} is in the folder {folder} that --raw writes, and would be deleted. "
                "Give the raw files from another place. To use data that this command corrected before, run without --raw"
            )
    if folder.is_dir() and any(folder.iterdir()) and not (folder / RECORD).exists():
        raise FileExistsError(f"{folder} has files that this command did not write; choose another output folder")
    folder.mkdir(parents=True, exist_ok=True)
    for n in FILES:
        if (folder / n).exists():
            (folder / n).unlink()
    for d in folder.glob("work_*"):
        shutil.rmtree(d)
    return folder


def earlier_notes(dwi) -> List[str]:
    """Return recorded correction notes if `dwi` was produced by an earlier `--raw` run."""
    p = Path(dwi)
    try:
        d = json.loads((p.parent / RECORD).read_text())
        known = p.name == FILES[0] and d.get("creator") in KNOWN_CREATORS and d.get("finished") is True
        return [str(x) for x in d["notes"]] if known else []
    except (OSError, ValueError, AttributeError, KeyError, TypeError):
        return []


def correct(plan: Plan, folder: Path) -> Corrected:
    """Run topup + eddy/b0 motion correction + SynthStrip and write outputs to `folder`."""
    folder = Path(folder).resolve()
    record = {"creator": CREATOR, "finished": False}
    (folder / RECORD).write_text(json.dumps(record) + "\n")
    work = Path(tempfile.mkdtemp(prefix="work_", dir=folder))
    img = nib.load(str(plan.dwi))
    shape, A = img.shape[:3], img.affine.astype(np.float64)
    data = np.asarray(img.dataobj).astype(np.float32)
    opp = np.asarray(nib.load(str(plan.opposite)).dataobj).astype(np.float32).reshape(*shape, -1)[..., 0]
    if not (np.isfinite(data).all() and np.isfinite(opp).all()):
        raise CorrectionError("The raw data have values that are not finite")
    i0, notes = MV.b0_volumes(plan.bvals), list(plan.notes)
    first = data[..., i0[0]]
    if any(s % 2 for s in shape):
        notes.append(f"topup needs even image sizes: the last plane of an odd axis of {shape} was repeated and removed again")

    inside = tuple(slice(0, s) for s in shape)
    pe = [np.array(DIRECTIONS[d], float) for d in plan.direction]
    (work / "acq.txt").write_text("".join(" ".join(f"{x:g}" for x in p) + f" {t:.6f}\n" for p, t in zip(pe, plan.readout)))
    _save(_pad_even(np.stack([first, opp], axis=3)), img, work / "b0.nii.gz")
    _run(
        [plan.topup, "--imain=b0", "--datain=acq.txt", f"--config={plan.config}", "--out=tu", "--fout=field", "--iout=pair"],
        work,
        folder / "topup.log",
        "topup",
    )
    pair = np.asarray(nib.load(str(work / "pair.nii.gz")).dataobj).astype(np.float32)
    field = np.asarray(nib.load(str(work / "field.nii.gz")).dataobj).astype(np.float32)[inside]
    before, after = _agreement(first, opp), _agreement(pair[inside][..., 0], pair[inside][..., 1])
    record.update(b0_correlation_before=round(before, 4), b0_correlation_after=round(after, 4))
    if after <= before:
        notes.append(
            f"warning: topup did not bring the two b0 images closer (correlation {before:.3f} before, {after:.3f} after); "
            "check the opposite b0 and the phase-encoding direction"
        )

    if plan.motion == "eddy":
        brain = _synthstrip(plan.synthstrip, _pad_even(pair[inside].mean(axis=3)), img, work, "topup", work / "synthstrip.log")
        _save(_pad_even(data), img, work / "data.nii.gz")
        _save(brain, img, work / "mask.nii.gz", np.uint8)
        np.savetxt(work / "bvals", plan.bvals[None], fmt="%g")
        np.savetxt(work / "bvecs", plan.bvecs, fmt="%.6f")
        (work / "index.txt").write_text(" ".join(["1"] * len(plan.bvals)) + "\n")
        _run(
            [
                plan.eddy,
                "--imain=data",
                "--mask=mask",
                "--index=index.txt",
                "--acqp=acq.txt",
                "--bvecs=bvecs",
                "--bvals=bvals",
                "--topup=tu",
                "--out=eddy",
                "--data_is_shelled",
                "--initrand=1",
                "-v",
            ],
            work,
            folder / "eddy.log",
            "eddy",
        )
        final = np.asarray(nib.load(str(work / "eddy.nii.gz")).dataobj).astype(np.float32)[inside]
        bvecs = np.loadtxt(work / "eddy.eddy_rotated_bvecs")
        used = f"correction: made by this command from raw data; FSL topup and eddy ({Path(plan.eddy).name}), b-vectors rotated by eddy"
    else:
        axis = int(np.abs(pe[0]).argmax())
        shift = pe[0][axis] * plan.readout[0] * field
        if axis == 0 and np.linalg.det(A[:3, :3]) > 0:
            shift = -shift
        same = _agreement(pair[inside][..., 0], MV.resample(first, np.eye(4), A, shift, axis))
        record["b0_correlation_own_and_topup"] = round(same, 4)
        if same < 0.98:
            raise CorrectionError(
                f"The distortion field does not give the corrected b0 of topup (correlation {same:.3f}); "
                "the sign or the axis of the shift is not clear for this file. Use --motion eddy"
            )
        brain = _synthstrip(plan.synthstrip, first, img, work, "first_b0", work / "synthstrip.log")
        move = MV.movement_from_b0([data[..., i] for i in i0], i0, len(plan.bvals), A, brain)
        points = MV.mask_points(brain, A)
        mm = [MV.shift_mm(M, points) for M in move]
        record.update(movement_mm_mean=round(float(np.mean(mm)), 3), movement_mm_max=round(max(mm), 3))
        final = np.stack([MV.resample(data[..., v], M, A, shift, axis) for v, M in enumerate(move)], axis=3)
        bvecs = MV.rotate_bvecs(plan.bvecs, move, A)
        used = (
            f"correction: made by this command from raw data; FSL topup, and head movement from {len(i0)} b0 volumes "
            f"(fast option, not eddy); eddy currents are not corrected; {B0_WARNING}"
        )
        notes.append(f"head movement between the volumes: mean {np.mean(mm):.2f} mm, largest {max(mm):.2f} mm")
    if final.shape != data.shape or bvecs.shape != plan.bvecs.shape or not (np.isfinite(final).all() and np.isfinite(bvecs).all()):
        raise CorrectionError(f"The corrected data are not complete; see the logs in {folder}")
    mask = _synthstrip(plan.synthstrip, final[..., i0].mean(axis=3), img, work, "corrected", work / "synthstrip.log")

    paths = [folder / n for n in FILES[:4]]
    _save(final, img, paths[0])
    np.savetxt(paths[1], plan.bvals[None], fmt="%g")
    np.savetxt(paths[2], bvecs, fmt="%.6f")
    _save(mask, img, paths[3], np.uint8)
    notes = [used, NOT_CORRECTED] + notes
    record.update(
        finished=True,
        motion=plan.motion,
        directions=plan.direction,
        readout_s=plan.readout,
        topup=plan.topup,
        eddy=plan.eddy,
        notes=notes,
    )
    (folder / RECORD).write_text(json.dumps(record, indent=1) + "\n")
    shutil.rmtree(work)
    return Corrected(*paths, notes)
