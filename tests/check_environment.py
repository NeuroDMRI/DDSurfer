"""Check DDSurfer++ installation prerequisites without processing data or loading models."""
from __future__ import annotations

import argparse
from collections import Counter
import importlib
import os
from pathlib import Path
import re
import shlex
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FSL_INSTALL = (
    "Install FSL (https://fsl.fmrib.ox.ac.uk/fsl/docs/#/install/index) so `flirt` is available.",
    'export FSLDIR="/path/to/fsl"',
    'export PATH="$FSLDIR/bin:$PATH"',
    "Or pass an explicit scanner->template pose via --pose when running the pipeline.",
)
FS_INSTALL = (
    "Install FreeSurfer: https://surfer.nmr.mgh.harvard.edu/fswiki/DownloadAndInstall",
    'export FREESURFER_HOME="/path/to/freesurfer"',
)
FS_LICENSE = (
    "Request a license: https://surfer.nmr.mgh.harvard.edu/registration.html",
    'export FS_LICENSE="/path/to/license.txt"',
)
POSTPROCESS_INSTALL = (
    "Compile the native components locally: python -m postprocessing.core.build --jobs 4",
    "Or select an existing installation with --postprocess-backend freesurfer --freesurfer-home /path/to/freesurfer",
    'Set FS_LICENSE="/path/to/license.txt"; see postprocessing/README.md.',
)


class Report:
    def __init__(self, stream=None):
        self.stream = stream if stream is not None else sys.stdout
        self.counts = Counter()
        self.hints = []

    def add(self, status, name, detail, hints=()):
        self.counts[status] += 1
        detail = str(detail).replace("\n", " ")
        print(f"[{status}] {name}: {detail}", file=self.stream)
        for hint in hints:
            if hint not in self.hints:
                self.hints.append(hint)

    def finish(self):
        if self.hints:
            print("\nSuggested fixes (not executed):", file=self.stream)
            for hint in self.hints:
                print(f"  {hint}", file=self.stream)
        print(
            "\nSummary: " + ", ".join(f"{self.counts[s]} {s}" for s in ("OK", "WARN", "FAIL", "SKIP")),
            file=self.stream,
        )
        print(
            "No data processing, model inference or installation was performed. "
            "Processing commands, license validity and workload memory are not tested.",
            file=self.stream,
        )
        return 1 if self.counts["FAIL"] else 0


def pip_command(*arguments):
    return " ".join(shlex.quote(value) for value in (sys.executable, "-m", "pip", "install") + arguments)


def check_packages(report):
    install = pip_command("-r", str(ROOT / "requirements.txt"))
    if sys.version_info < (3, 9):
        report.add(
            "FAIL",
            "Python",
            "Python 3.9 or newer is required for DDSurfer++",
            ("From the repository root: conda env create -f environment.yml", "conda activate ddsurfer"),
        )
        return {}
    report.add("OK", "Python", f"{sys.version.split()[0]} ({sys.executable})")
    from importlib import metadata

    loaded = {}
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        package = re.split(r"[<>=!~]+", line, maxsplit=1)[0].strip()
        try:
            module = importlib.import_module(package)
        except Exception as error:
            report.add("FAIL", package, f"Import failed: {type(error).__name__}: {error}", [install])
            continue
        loaded[package] = module
        try:
            version = metadata.version(package)
            report.add("OK", package, f"{version}; import successful")
        except metadata.PackageNotFoundError:
            ver = getattr(module, "__version__", None)
            if ver:
                report.add("OK", package, f"{ver}; import successful")
            else:
                report.add("WARN", package, "Import works, but package version metadata is missing", (install,))
    return loaded


def check_device(report, torch, device, precision):
    if device == "cpu":
        if precision == "bf16":
            report.add("FAIL", "Precision", "BF16 requires a supported CUDA GPU", ("Use --device cpu --precision fp32.",))
        else:
            report.add("OK", "Inference device", "CPU / FP32 selected")
        report.add("SKIP", "CUDA", "Not required for CPU; use --device cuda:0 to check a GPU")
        return
    match = re.fullmatch(r"cuda(?::(\d+))?", device)
    if not match:
        report.add("FAIL", "Inference device", f"Unsupported device: {device}", ("Use --device cpu or --device cuda:0.",))
        return
    if torch is None:
        report.add("SKIP", "CUDA", "Install/fix PyTorch first")
        return
    fixes = (
        "Check the NVIDIA driver and visible GPUs: nvidia-smi",
        "For CPU inference, use --device cpu --precision fp32.",
    )
    try:
        if not torch.cuda.is_available():
            report.add("FAIL", "CUDA", "CUDA is unavailable in this Python environment", fixes)
            return
        count = torch.cuda.device_count()
        index = int(match.group(1)) if match.group(1) is not None else torch.cuda.current_device()
        if index >= count:
            report.add("FAIL", "CUDA device", f"{device} requested, but only {count} device(s) are visible")
            return
        props = torch.cuda.get_device_properties(index)
        report.add(
            "OK",
            "CUDA",
            f"cuda:{index}, {props.name}, {props.total_memory / 1024**3:.1f} GiB total; PyTorch CUDA {torch.version.cuda}",
        )
        if precision == "bf16":
            with torch.cuda.device(index):
                supported = torch.cuda.is_bf16_supported()
            report.add(
                "OK" if supported else "FAIL",
                "BF16",
                "Supported on the selected GPU" if supported else "Not supported on the selected GPU",
                () if supported else ("Use --precision fp32 or select a BF16-capable GPU.",),
            )
        else:
            report.add("OK", "Precision", f"{precision.upper()} selected")
    except Exception as error:
        report.add("FAIL", "CUDA", f"{type(error).__name__}: {error}", fixes)


def check_templates_and_checkpoint(report, args):
    from preprocessing.diffusion_input import TEMPLATE_FILES

    for name in TEMPLATE_FILES:
        path = args.template_dir / name
        if path.is_file() and path.stat().st_size > 0:
            report.add("OK", f"Template ({name})", str(path))
        else:
            report.add("FAIL", f"Template ({name})", f"Missing or empty: {path}")

    ckpt = args.checkpoint or (Path(os.environ["DDSURFER_CHECKPOINT"]) if os.environ.get("DDSURFER_CHECKPOINT") else ROOT / "weights/ddsurfer_plus.pt")
    if Path(ckpt).is_file() and Path(ckpt).stat().st_size > 0:
        report.add("OK", "Checkpoint", str(Path(ckpt).resolve()))
    else:
        report.add(
            "WARN",
            "Checkpoint",
            f"Not yet cached at {ckpt}; run_ddsurfer_pipeline.py will auto-download it from GitHub Releases on first run",
            (
                "Or download manually from https://github.com/NeuroDMRI/DDSurfer/releases/download/v2.0-preview/ddsurfer_plus.pt",
                "See weights/README.md for SHA-256 checksum and offline options.",
            ),
        )


def check_fsl(report, args):
    from preprocessing import diffusion_input as DI
    from preprocessing import raw_input as RI

    try:
        flirt = DI.find_flirt(args.flirt)
        report.add("OK", "FSL FLIRT", flirt)
    except FileNotFoundError as error:
        report.add("FAIL", "FSL FLIRT", str(error), FSL_INSTALL)

    if not args.raw:
        report.add("SKIP", "FSL topup/eddy", "Optional; check with --raw")
        return
    try:
        topup = RI.find_program(("topup",), "FSL topup")
        report.add("OK", "FSL topup", topup)
        report.add("OK", "FSL topup config", RI.topup_config(topup))
    except RI.CorrectionError as error:
        report.add("FAIL", "FSL topup", str(error), FSL_INSTALL)
    try:
        eddy = RI.find_program(RI.EDDY_NAMES, "FSL eddy")
        report.add("OK", "FSL eddy", eddy)
    except RI.CorrectionError as error:
        report.add("WARN", "FSL eddy", str(error), ("Install FSL eddy, or use --raw --motion b0 where eligible.",))


def check_freesurfer(report, args):
    home = Path(args.freesurfer_home).expanduser().resolve() if args.freesurfer_home else None
    if args.auto_mask or args.raw:
        synth = (home / "bin/mri_synthstrip") if home is not None else (Path(shutil.which("mri_synthstrip")) if shutil.which("mri_synthstrip") else None)
        if synth is not None and synth.is_file() and os.access(synth, os.X_OK):
            report.add("OK", "SynthStrip", str(synth))
        else:
            report.add("FAIL", "SynthStrip", "mri_synthstrip not found; required for --auto-mask and --raw", FS_INSTALL)
    else:
        report.add("SKIP", "SynthStrip", "Optional; check with --auto-mask or --raw")

    if not args.post_process:
        report.add("SKIP", "FreeSurfer postprocessing", "Optional; check with --post-process")
        return
    from postprocessing.environment import check_environment, configured_home

    try:
        environment = check_environment(
            configured_home(args),
            args.postprocess_hemi,
            args.postprocess_atlases,
            backend=args.postprocess_backend,
        )
    except (OSError, ValueError, RuntimeError) as error:
        message = str(error)
        hints = POSTPROCESS_INSTALL if args.postprocess_runtime is not None or home is None else FS_INSTALL
        if "license" in message.lower():
            hints = FS_LICENSE
        report.add("FAIL", "FreeSurfer postprocessing", message, hints)
    else:
        report.add(
            "OK",
            "FreeSurfer postprocessing",
            f"{environment['home']}; "
            + ("local source build verified; no full installation needed" if environment["minimal_runtime"] else "required tools and atlas files found"),
        )
        report.add("OK", "FreeSurfer license file", f"{environment['license_file']} (present and nonempty; validity not tested)")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu (default), cuda or cuda:<index>")
    parser.add_argument("--precision", choices=("auto", "fp32", "bf16"), default="auto")
    parser.add_argument("--checkpoint", type=Path, help="Optional checkpoint path to verify.")
    parser.add_argument("--template-dir", type=Path, default=ROOT / "template")
    parser.add_argument("--flirt", help="Explicit path to FSL FLIRT.")
    parser.add_argument("--skip-fsl", action="store_true", help="Skip FSL FLIRT check (e.g., if passing --pose).")
    parser.add_argument("--raw", action="store_true", help="Also check FSL topup/eddy and SynthStrip for --raw.")
    parser.add_argument("--auto-mask", action="store_true", help="Also check FreeSurfer SynthStrip.")
    parser.add_argument("--post-process", action="store_true", help="Also check surface postprocessing.")
    parser.add_argument("--freesurfer-home", type=Path, default=os.environ.get("FREESURFER_HOME"))
    parser.add_argument("--postprocess-runtime", type=Path)
    parser.add_argument("--postprocess-backend", choices=("auto", "native", "freesurfer"), default="auto")
    parser.add_argument("--postprocess-hemi", choices=("left", "right", "both"), default="both")
    parser.add_argument("--postprocess-atlases", default="aparc,aparc.a2009s")
    return parser.parse_args(argv)


def main(argv=None, stream=None):
    args = parse_args(argv)
    report = Report(stream)
    print("DDSurfer++ environment check\n", file=report.stream)
    loaded = check_packages(report)
    check_device(report, loaded.get("torch"), args.device, args.precision)
    check_templates_and_checkpoint(report, args)
    if args.skip_fsl:
        report.add("SKIP", "FSL", "--skip-fsl selected")
    else:
        check_fsl(report, args)
    check_freesurfer(report, args)
    return report.finish()


if __name__ == "__main__":
    sys.exit(main())
