"""Raw DWI preprocessing tests: b0 spacing rule, rigid motion estimation, bvec rotation, refusals, and correction check."""
import json
import os
import shutil
import sys

import nibabel as nib
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from preprocessing import correction_check as CC
from preprocessing import diffusion_input as DI
from preprocessing import movement as MV
from preprocessing import raw_input as RI

SHAPE = (44, 48, 40)


def oblique(sx=-2.5):
    A = np.eye(4)
    A[:3, :3] = Rotation.from_euler("xyz", [7, -5, 9], degrees=True).as_matrix() @ np.diag([sx, 2.5, 2.5])
    A[:3, 3] = -A[:3, :3] @ (np.array(SHAPE) - 1) / 2 + [3, -8, 11]
    return A


def bvals_with(b0, n):
    b = np.full(n, 1000.0)
    b[list(b0)] = 0
    return b


@pytest.mark.parametrize(
    "b0, n, ok",
    [
        ((0, 25, 50, 75, 90, 101), 102, True),
        ((0, 26, 50, 75, 90, 101), 102, False),
        ((0, 25, 50, 75, 100), 102, False),
        ((25, 30, 50, 60, 70, 80), 106, True),
        ((26, 30, 50, 60, 70, 80), 106, False),
        ((25, 30, 50, 60, 70, 80), 107, False),
        ((0, 1, 2, 3, 4, 5), 60, False),
    ],
)
def test_b0_rule(b0, n, ok):
    assert (MV.spacing_problem(bvals_with(b0, n)) is None) == ok


def test_b0_rule_counts_high_b_volumes():
    b = bvals_with((0, 20, 40, 60, 80, 100), 101)
    assert MV.spacing_problem(b) is None
    b = np.insert(b, 21, np.full(10, 3000.0))
    assert "between the b0 volumes 20 and 50" in MV.spacing_problem(b)


def head(points):
    def inside(c, r, soft=0.08):
        return 1 / (1 + np.exp((np.linalg.norm((points - c) / r, axis=-1) - 1) / soft))

    centre = np.array([3.0, -8, 11])
    brain = inside(centre, [38, 46, 36])
    core = inside(centre + [6, 10, -4], [18, 24, 14])
    dark = inside(centre + [-14, -12, 8], [9, 14, 10])
    folds = (
        np.sin(points[..., 0] / 3.7 + np.sin(points[..., 1] / 7))
        * np.sin(points[..., 1] / 4.3 + 1)
        * np.sin(points[..., 2] / 4 + np.sin(points[..., 0] / 8))
    )
    s0 = 1000 * brain * (1 + 0.7 * dark - 0.35 * core + 0.4 * folds)
    q1 = Rotation.from_euler("xyz", [20, 35, 50], degrees=True).as_matrix()
    q2 = Rotation.from_euler("xyz", [-60, 10, 80], degrees=True).as_matrix()
    return s0, core, brain, q1 @ np.diag([1.7, 0.4, 0.3]) @ q1.T, q2 @ np.diag([1.3, 0.5, 0.4]) @ q2.T


def moving_scan(A, bvals, bvecs, movement):
    grid = nib.affines.apply_affine(A, np.stack(np.meshgrid(*map(np.arange, SHAPE), indexing="ij"), -1))
    axes = A[:3, :3] / np.linalg.norm(A[:3, :3], axis=0)
    g = axes @ (bvecs * ([[-1], [1], [1]] if np.linalg.det(A[:3, :3]) > 0 else 1))
    out = []
    for v, M in enumerate(movement):
        s0, w, _, D1, D2 = head(nib.affines.apply_affine(np.linalg.inv(M), grid))
        d = M[:3, :3].T @ g[:, v]
        out.append(s0 * (w * np.exp(-bvals[v] / 1000 * d @ D1 @ d) + (1 - w) * np.exp(-bvals[v] / 1000 * d @ D2 @ d)))
    return np.stack(out, 3).astype(np.float32), grid


def known(n=36, step=7):
    b = bvals_with(range(0, n, step), n)
    i = np.arange(n) + 0.5
    z, phi = 1 - i / n, np.pi * (1 + 5**0.5) * i
    g = np.stack([np.cos(phi) * np.sqrt(1 - z**2), np.sin(phi) * np.sqrt(1 - z**2), z]) * (b > 0)
    centre, t = np.array([3.0, -8, 11]), np.arange(n) / (n - 1)
    M = np.tile(np.eye(4), (n, 1, 1))
    M[:, :3, :3] = Rotation.from_rotvec(np.radians(np.outer(t, [6.0, -5, 8]))).as_matrix()
    M[:, :3, 3] = centre + np.outer(t, [3.0, -4, 3]) - M[:, :3, :3] @ centre
    return b, g, M


def test_rotation_by_hand():
    M = np.eye(4)
    M[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    y = np.array([[0.0], [1], [0]])
    assert np.allclose(MV.rotate_bvecs(y, M[None], np.diag([-2.0, 2, 2, 1]))[:, 0], [-1, 0, 0])
    assert np.allclose(MV.rotate_bvecs(y, M[None], np.diag([2.0, 2, 2, 1]))[:, 0], [-1, 0, 0])


def test_resample_removes_known_distortion():
    y = np.arange(60.0)
    shift = np.broadcast_to((2.0 * np.sin(y / 9))[None, :, None], (6, 60, 6)).copy()
    true = np.exp(-(((y - 30) / 8) ** 2))
    seen = np.interp(y, y + shift[0, :, 0], true / (1 + np.gradient(shift[0, :, 0])))
    out = MV.resample(np.broadcast_to(seen[None, :, None], shift.shape), np.eye(4), np.diag([2.0, 2, 2, 1]), shift, 1)
    assert np.abs(out[3, 5:-5, 3] - true[5:-5]).max() < 0.02


def test_folder_of_others_is_kept(tmp_path):
    (tmp_path / "dwi").mkdir()
    (tmp_path / "dwi/data.nii.gz").write_text("x")
    with pytest.raises(FileExistsError):
        RI.prepare_folder(tmp_path, [])


def corrected_scan(tmp_path, moved=False, descrip=b""):
    kb, g, M = known(15, 4)
    A = oblique()
    x, grid = moving_scan(A, kb, g, M if moved else np.tile(np.eye(4), (15, 1, 1)))
    img = nib.Nifti1Image(x, A)
    img.header["descrip"] = descrip
    nib.save(img, tmp_path / "dwi.nii.gz")
    return DI.Scan(x, kb, g, A, head(grid)[2] > 0.5, None), tmp_path / "dwi.nii.gz"


def test_correction_check_and_table_notes(tmp_path):
    scan, f = corrected_scan(tmp_path)
    judge = lambda stated=False, ask=None: CC.judge_correction(scan, f, stated, ask)
    out = judge()
    assert len(out) == 2 and out[1].startswith("warning: it is not clear")
    assert len(judge(stated=True)) == 1 and "stated by the user" in judge(stated=True)[0]
    asked = []
    assert len(judge(ask=lambda q: asked.append(q) or "y")) == 1 and len(asked) == 1
    with pytest.raises(ValueError, match="use --raw"):
        judge(ask=lambda q: "n")
    (tmp_path / "x.eddy_rotated_bvecs").write_text("")
    never = lambda q: pytest.fail("no question if there is a clear sign")
    assert len(judge(ask=never)) == 1

    (tmp_path / "stats").mkdir()
    (tmp_path / "stats/a.stats").write_text("# Table of x\n# ColHeaders A\n1\n")
    CC.mark_tables(tmp_path, ["warning: a,\n b"])
    assert (tmp_path / "stats/a.stats").read_text() == "# Table of x\n# Note warning: a, b\n# ColHeaders A\n1\n"


FAKE_BIN = """#!{python}
import sys, os, shutil, numpy as np, nibabel as nib
LOG = {log!r}
name = os.path.basename(sys.argv[0])
a = dict(x[2:].split("=", 1) for x in sys.argv[1:] if x.startswith("--") and "=" in x)
open(os.path.join(LOG, name), "a").write(" ".join(sys.argv[1:]) + "\\n")
if name == "topup":
    i = nib.load(a["imain"] + ".nii.gz"); x = i.get_fdata(dtype="f4"); assert not any(s % 2 for s in x.shape[:3])
    nib.save(nib.Nifti1Image(np.stack([x[..., 0], x[..., 0]], 3), i.affine), a["iout"] + ".nii.gz")
    nib.save(nib.Nifti1Image(x[..., 0] * 0, i.affine), a["fout"] + ".nii.gz")
elif name.startswith("eddy"):
    if os.environ.get("FAKE_EDDY_FAILS"): print("no memory"); sys.exit(3)
    i = nib.load("data.nii.gz"); nib.save(i, "eddy.nii.gz")
    np.savetxt("eddy.eddy_rotated_bvecs", np.loadtxt("bvecs")[[1, 0, 2]])
else:
    i = nib.load(sys.argv[2]); x = i.get_fdata(dtype="f4")
    nib.save(nib.Nifti1Image((x > 0.3 * x.max()).astype("u1"), i.affine), sys.argv[4])
"""


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX executable shims")
def test_raw_eddy_fast_and_no_silent_replacement(tmp_path, monkeypatch):
    for f in ("fsl/bin", "fsl/etc/flirtsch", "fs/bin", "log", "in"):
        (tmp_path / f).mkdir(parents=True)
    (tmp_path / "fsl/etc/flirtsch/b02b0.cnf").write_text("")
    for p in ("fsl/bin/topup", "fsl/bin/eddy_cpu", "fs/bin/mri_synthstrip"):
        (tmp_path / p).write_text(FAKE_BIN.format(python=sys.executable, log=str(tmp_path / "log")))
        (tmp_path / p).chmod(0o755)
    monkeypatch.setenv("FSLDIR", str(tmp_path / "fsl"))
    monkeypatch.setenv("FREESURFER_HOME", str(tmp_path / "fs"))
    monkeypatch.setenv("PATH", "/nowhere")

    b, g, M = known(36, 5)
    A = oblique()
    x, _ = moving_scan(A, b, g, M)
    x = x[:, :, :39]
    d = tmp_path / "in"
    nib.save(nib.Nifti1Image(x, A), d / "dwi.nii.gz")
    nib.save(nib.Nifti1Image(x[..., 0], A), d / "opp.nii.gz")
    np.savetxt(d / "dwi.bval", b[None])
    np.savetxt(d / "dwi.bvec", g)
    (d / "dwi.json").write_text(json.dumps({"PhaseEncodingDirection": "j-", "TotalReadoutTime": 0.05}))
    (d / "opp.json").write_text(json.dumps({"PhaseEncodingDirection": "j", "TotalReadoutTime": 0.05}))
    files = [d / "dwi.nii.gz", d / "dwi.bval", d / "dwi.bvec", d / "opp.nii.gz"]

    plan = RI.make_plan(*files)
    assert plan.motion == "eddy" and plan.direction == ("j-", "j")
    res = RI.correct(plan, RI.prepare_folder(tmp_path / "out_eddy", files))
    assert "topup and eddy (eddy_cpu)" in res.notes[0]
    assert json.loads((tmp_path / "out_eddy/dwi/correction.json").read_text())["finished"]

    res_b0 = RI.correct(RI.make_plan(*files, motion="b0"), RI.prepare_folder(tmp_path / "out_b0", files))
    assert "not eddy" in res_b0.notes[0] and nib.load(res_b0.dwi).shape == (44, 48, 39, 36)

    monkeypatch.setenv("FAKE_EDDY_FAILS", "1")
    with pytest.raises(RI.CorrectionError, match="eddy failed"):
        RI.correct(RI.make_plan(*files), RI.prepare_folder(tmp_path / "out_fail", files))

