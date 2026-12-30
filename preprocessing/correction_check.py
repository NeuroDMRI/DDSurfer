"""Non-blocking check of whether diffusion MRI inputs appear motion/distortion corrected."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, List, NamedTuple, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np

from . import movement as MV
from . import raw_input as RI

LIMIT_MM = 0.5          # adults
LIMIT_NEWBORN_MM = 1.5  # newborns keep slightly more residual movement
NEWBORN_ML = 700.0      # brain mask volume threshold for newborn limit
MOST_B0 = 12
NAME_SIGNS = ("desc-preproc", "desc-eddy")
FILE_SIGNS = ("*eddy_rotated_bvecs", "*eddy_parameters", "*eddy_movement_rms", "*eddy_command_txt", "eddylogs")


class Check(NamedTuple):
    state: str                    # "corrected", "unclear", or "warning"
    movement_mm: Optional[float]
    text: str


def signs(dwi) -> Tuple[List[str], List[str]]:
    """Detect signs of prior preprocessing or unchanged raw dcm2niix headers."""
    p = Path(dwi)
    done, raw = [], []
    done += [f"name '{s}'" for s in NAME_SIGNS if s in p.name]
    done += [f"file '{h.name}' beside the data" for s in FILE_SIGNS for h in sorted(p.absolute().parent.glob(s))[:1]]
    record = p.absolute().parent / RI.RECORD
    if record.is_file() and p.name == "data.nii.gz":
        try:
            d = json.loads(record.read_text())
            if d.get("creator") in RI.KNOWN_CREATORS and d.get("finished"):
                done.append("corrected before with --raw")
        except (ValueError, AttributeError):
            pass
    text = nib.load(str(p)).header.get("descrip", b"")
    text = bytes(np.asarray(text).item()).decode(errors="replace") if np.asarray(text).size else ""
    if re.search(r"\bTE=.*\b(Time|phase|dwell)=", text):
        raw.append("the header text of dcm2niix is unchanged")
    return done, raw


def check(dwi, volumes: np.ndarray, bvals: np.ndarray, affine: np.ndarray, mask: np.ndarray) -> Check:
    """Assess residual b0 movement and filename/header signs."""
    done, raw = signs(dwi)
    ml = float(mask.sum() * abs(np.linalg.det(affine[:3, :3])) / 1000)
    limit = LIMIT_NEWBORN_MM if ml < NEWBORN_ML else LIMIT_MM
    i = MV.b0_volumes(bvals)
    if len(i) > MOST_B0:
        i = i[np.round(np.linspace(0, len(i) - 1, MOST_B0)).astype(int)]
    mm, moved = None, "the scan has one b0 volume, so movement cannot be judged"
    if len(i) > 1:
        try:
            mm = max(MV.b0_movement([volumes[..., k] for k in i], affine, mask))
            moved = (
                f"movement left between {len(i)} b0 volumes: {mm:.2f} mm at most "
                f"(limit {limit:g} mm{' for a brain of newborn size' if ml < NEWBORN_ML else ''})"
            )
        except (RuntimeError, ImportError) as e:
            moved = f"movement between the b0 volumes cannot be measured ({str(e).splitlines()[-1].strip()})"
    text = f"{moved}; signs of a correction: {', '.join(done) or 'none'}; signs of raw data: {', '.join(raw) or 'none'}"
    if mm is not None and mm > limit:
        return Check("warning", mm, "the head movement between the b0 volumes is large; were the data corrected? " + text)
    if raw and not done:
        return Check("warning", mm, "the data look like raw data. " + text)
    return Check("corrected" if done and not raw else "unclear", mm, text)


def judge_correction(scan, dwi, stated: bool, ask: Optional[Callable[[str], str]]) -> List[str]:
    """Return audit notes (and warnings if applicable) for inputs provided without `--raw`."""
    c = check(dwi, scan.dwi, scan.bvals, scan.affine, scan.mask)
    earlier = RI.earlier_notes(dwi)
    if earlier:
        return earlier + [
            f"warning: {c.text}"
            if c.state == "warning"
            else f"the correction above was made by an earlier run, see {RI.RECORD} beside the data; {c.text}"
        ]
    how = "correction: not made by this command, the data are taken as corrected"
    if c.state == "warning":
        return [f"{how}; {c.text}", f"warning: {c.text}"]
    if c.state == "corrected" or stated:
        return [f"{how}{' (stated by the user)' if stated else ''}; {c.text}"]
    if ask is not None:
        answer = ask(
            f"It is not clear that these data were corrected for distortion and head movement ({c.text}). "
            "Were they corrected? [y/n, Enter = not known] "
        ).strip().lower()
        if answer in ("y", "yes"):
            return [f"{how} (stated by the user); {c.text}"]
        if answer in ("n", "no"):
            raise ValueError(
                "The data are not corrected: use --raw with --opposite-b0, or correct them first (docs/raw_input.md)"
            )
    return [f"{how}; {c.text}", f"warning: it is not clear that the data were corrected for distortion and head movement; {c.text}"]


def lines_for_tables(correction: Sequence[str]) -> List[str]:
    """Filter correction notes that should be echoed as `# Note` headers in stats tables."""
    return [
        x
        for k, x in enumerate(correction)
        if x.startswith("warning:") or (k == 0 and x.startswith("correction: made by this command"))
    ]


def mark_tables(out, lines: Sequence[str]) -> None:
    """Insert `# Note` lines below the first header line of every `stats/*.stats` table."""
    stats_dir = Path(out) / "stats"
    if not stats_dir.is_dir() or not lines:
        return
    for p in sorted(stats_dir.glob("*.stats")):
        first, _, rest = p.read_text().partition("\n")
        p.write_text("\n".join([first] + [f"# Note {' '.join(x.split())}" for x in lines]) + "\n" + rest)
