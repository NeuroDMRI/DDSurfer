"""Run DDSurfer++ diffusion preprocessing, native-RAS cortical surface prediction, and optional postprocessing."""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
from threading import current_thread, main_thread
from time import perf_counter
from typing import Iterable, List, Sequence

# Prevent OpenBLAS / MKL / OpenMP from spawning 64-128 threads on busy servers during DTI fitting.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import numpy as np
import torch

from inference.predict import configure_device_runtime, load_predictor
from preprocessing import correction_check as CC
from preprocessing import diffusion_input as DI
from preprocessing import raw_input as RI
from preprocessing.inputs import INPUT_NAMES, fingerprint, resolve_inputs
from utils.files import atomic_json, sha256_file
from utils.preflight import check_runtime, inspect_run
from utils.results import result_receipt, reusable_result
from utils.stages import subject_lock

PROJECT_ROOT = Path(__file__).resolve().parent


@contextmanager
def interruptible_run():
    def stop(signum, frame):
        raise KeyboardInterrupt("Pipeline terminated")

    previous = signal.signal(signal.SIGTERM, stop) if current_thread() is main_thread() else None
    try:
        yield
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)


def wait_command(command, **kwargs):
    process = subprocess.Popen(command, start_new_session=True, **kwargs)
    try:
        status = process.wait()
    except BaseException:
        with interruptible_cleanup():
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except (ProcessLookupError, AttributeError):
                process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, AttributeError):
                process.kill()
            process.wait()
        raise
    return status


@contextmanager
def interruptible_cleanup():
    handlers = {}
    if current_thread() is main_thread():
        for signum in (signal.SIGINT, signal.SIGTERM):
            handlers[signum] = signal.signal(signum, signal.SIG_IGN)
    try:
        yield
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)


def run_command(
    command: Sequence[str],
    *,
    cwd: Path | None = None,
    env: dict | None = None,
    log_path: Path | None = None,
) -> None:
    """Run an external stage with concise terminal logs and full file logging."""
    script = Path(command[1] if len(command) > 1 else command[0])
    try:
        name = str(script.relative_to(PROJECT_ROOT))
    except ValueError:
        name = script.name
    logging.info("Running %s", name)
    logging.debug("Executing: %s", " ".join(shlex.quote(str(part)) for part in command))
    started = perf_counter()
    if log_path is None:
        status = wait_command(command, cwd=cwd, env=env)
        if status:
            raise subprocess.CalledProcessError(status, command)
    else:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w") as stream:
            stream.write("$ " + " ".join(shlex.quote(str(part)) for part in command) + "\n")
            stream.flush()
            status = wait_command(command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if status:
            with log_path.open(errors="replace") as stream:
                tail = "".join(deque(stream, maxlen=15)).rstrip()
            logging.error("%s failed; detailed log: %s\n%s", name, log_path, tail)
            raise subprocess.CalledProcessError(status, command)
    logging.info("Completed %s (%.1fs)", name, perf_counter() - started)


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the DDSurfer++ lifespan cortical reconstruction pipeline.")
    parser.add_argument("--subject", required=True, help="Subject identifier, matching directory names in the input tree.")
    parser.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="Torch device for inference (e.g. cuda:0 or cpu).",
    )
    parser.add_argument(
        "--raw-input-root",
        type=Path,
        default=PROJECT_ROOT / "inputs",
        help="Default input root containing <subject>/ diffusion files.",
    )
    for name in INPUT_NAMES:
        parser.add_argument(
            f"--{name}",
            type=Path,
            help=f"Input {name} file; supply all four together, or omit --mask with --auto-mask or --raw.",
        )
    parser.add_argument(
        "--auto-mask",
        action="store_true",
        help="Generate a missing brain mask from mean b0 using FreeSurfer SynthStrip (default: off).",
    )
    parser.add_argument("--mask-threads", type=int, default=4, help="CPU threads for optional SynthStrip masking.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "outputs",
        help="Final native surfaces, DTI maps, and optional postprocessing outputs under <subject>/.",
    )
    parser.add_argument(
        "--predict-mode",
        choices=("wm", "all"),
        default="all",
        help="Export white surfaces only (wm), or both white and pial surfaces (all).",
    )
    parser.add_argument(
        "--precision",
        choices=("auto", "bf16", "fp32"),
        default="auto",
        help="Default: auto (bf16 on BF16-capable CUDA GPUs, fp32 on CPU); explicitly select fp32 or bf16 to override.",
    )
    parser.add_argument("--cpu-threads", type=int, default=4, help="CPU thread budget for inference (default: 4).")
    parser.add_argument("--max-gpu-gib", type=float, default=24.0, help="GPU allocation budget in GiB (default: 24).")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Path to the DDSurfer++ checkpoint (default: $DDSURFER_CHECKPOINT or auto-downloaded weights/ddsurfer_plus.pt).",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Disable automatic download of weights/ddsurfer_plus.pt from GitHub Releases if missing.",
    )
    parser.add_argument("--checkpoint-root", type=Path, default=PROJECT_ROOT / "weights")
    parser.add_argument("--template-dir", type=Path, default=PROJECT_ROOT / "template")
    parser.add_argument("--flirt", help="Path to FSL FLIRT binary (default: $FSLDIR/bin/flirt or PATH).")
    parser.add_argument("--pose", type=Path, help="Optional 4x4 scanner->template pose text file (skips FLIRT).")
    parser.add_argument(
        "--dilate-mask",
        action="store_true",
        help="Grow the brain mask by one voxel for DTI fitting (recommended for tight BET-style masks).",
    )
    parser.add_argument(
        "--corrected",
        action="store_true",
        help="State that the input DWI is already distortion/motion corrected (suppresses unclear-correction prompt).",
    )
    parser.add_argument(
        "--skip-correction-check",
        action="store_true",
        help="Skip the non-blocking b0 movement / header check on pre-corrected inputs.",
    )
    parser.add_argument("--save-debug", action="store_true", help="Save auxiliary observability/thickness arrays in cache.")

    raw_group = parser.add_argument_group(
        "optional raw DWI correction",
        "Run FSL topup + eddy (or fast b0 motion) + SynthStrip before DDSurfer++; see docs/raw_input.md.",
    )
    raw_group.add_argument("--raw", action="store_true", help="Inputs are raw scanner DWI (requires --opposite-b0; omit --mask).")
    raw_group.add_argument("--opposite-b0", type=Path, help="Opposite phase-encoding b0 NIfTI (required with --raw).")
    raw_group.add_argument(
        "--motion",
        choices=("eddy", "b0"),
        help="Motion correction for --raw: eddy (default) or fast b0 (" + RI.B0_WARNING.replace("%", "%%") + ")",
    )
    raw_group.add_argument("--pe-dir", choices=tuple(RI.DIRECTIONS), help="Raw DWI phase-encoding voxel axis (default: BIDS .json).")
    raw_group.add_argument("--opposite-pe-dir", choices=tuple(RI.DIRECTIONS), help="Opposite b0 phase-encoding voxel axis.")
    raw_group.add_argument("--readout", type=float, help="Total readout time in seconds (default: BIDS .json).")
    raw_group.add_argument("--opposite-readout", type=float, help="Opposite b0 total readout time in seconds.")
    raw_group.add_argument("--eddy", help="Path or executable name of FSL eddy (default: $FSLDIR/bin or PATH).")

    parser.add_argument(
        "--post-process",
        "--freesurfer",
        dest="freesurfer",
        action="store_true",
        help="Enable surface postprocessing using the local C++ build or FreeSurfer (default: off).",
    )
    parser.add_argument("--keep-cache", action="store_true", help="Retain intermediate cache directory after success.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed results only when inputs, model, settings, and output checksums match.",
    )
    parser.add_argument("--freesurfer-home", type=Path, default=os.environ.get("FREESURFER_HOME"))
    parser.add_argument("--postprocess-runtime", type=Path, help="Use a locally compiled surface runtime.")
    parser.add_argument(
        "--postprocess-backend",
        choices=("auto", "native", "freesurfer"),
        default="auto",
        help="Auto uses a configured FreeSurfer installation, otherwise the local source build.",
    )
    parser.add_argument("--postprocess-sphere-seed", type=int, help="Optional positive seed for sphere reproducibility.")
    parser.add_argument("--postprocess-hemi", choices=("left", "right", "both"), default="both")
    parser.add_argument("--postprocess-atlases", default="aparc,aparc.a2009s")
    parser.add_argument("--brain-source", type=Path, help="Native-space MRI for postprocessing (default: native mean b0).")
    parser.add_argument("--postprocess-threads", type=int, default=4)
    parser.add_argument("--postprocess-serial", action="store_true", help="Process hemispheres sequentially.")
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return parser.parse_args(list(argv) if argv is not None else None)


def subject_directory(args) -> Path:
    return args.output_root.resolve() / args.subject


def cache_directory(args) -> Path:
    return subject_directory(args) / ".cache"


def build_mask_command(args, files) -> List[str]:
    command = [
        sys.executable,
        str(PROJECT_ROOT / "preprocessing/brain_mask.py"),
        "--output",
        str(subject_directory(args) / "dti" / f"{args.subject}-brainmask.nii.gz"),
        "--work-dir",
        str(cache_directory(args) / "mask"),
        "--record",
        str(subject_directory(args) / "logs/mask.json"),
        "--threads",
        str(args.mask_threads),
    ]
    for name in ("dwi", "bval", "bvec"):
        command += [f"--{name}", str(files[name])]
    if args.freesurfer_home is not None:
        command += ["--freesurfer-home", str(args.freesurfer_home)]
    return command


def native_reference(args: argparse.Namespace) -> Path:
    if args.brain_source is not None:
        return args.brain_source
    path = subject_directory(args) / "dti" / f"{args.subject}-b0.nii.gz"
    if path.is_file():
        return path
    raise FileNotFoundError("No native b0 reference found; pass --brain-source with a native-space MRI")


def build_freesurfer_command(args: argparse.Namespace) -> List[str]:
    command = [
        sys.executable,
        str(PROJECT_ROOT / "postprocessing/pipeline.py"),
        "--subject",
        args.subject,
        "--brain-source",
        str(native_reference(args)),
        "--output-root",
        str(args.output_root),
        "--hemi",
        args.postprocess_hemi,
        "--atlases",
        args.postprocess_atlases,
        "--threads",
        str(args.postprocess_threads),
        "--backend",
        args.postprocess_backend,
    ]
    for hemi in ("lh", "rh"):
        for kind in ("white", "pial"):
            command += [f"--{hemi}-{kind}", str(subject_directory(args) / "ddsurfer" / f"{hemi}.{kind}.obj")]
    if args.freesurfer_home is not None:
        command += ["--freesurfer-home", str(args.freesurfer_home)]
    if args.postprocess_runtime is not None:
        command += ["--runtime", str(args.postprocess_runtime)]
    if args.postprocess_sphere_seed is not None:
        command += ["--sphere-seed", str(args.postprocess_sphere_seed)]
    if args.postprocess_serial:
        command += ["--serial"]
    return command


def clean_cache(args) -> None:
    cache = cache_directory(args)
    if cache.is_symlink():
        raise ValueError("Refusing to remove a symlinked cache directory")
    if cache.exists():
        shutil.rmtree(cache)
        logging.info("Removed intermediate cache: %s", cache)


def _validate_cli_combinations(args: argparse.Namespace) -> None:
    if Path(args.subject).name != args.subject or args.subject in ("", ".", "..", "fsaverage"):
        raise ValueError("Invalid subject identifier")
    for name in ("mask_threads", "cpu_threads", "postprocess_threads"):
        if getattr(args, name) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if not (0 < args.max_gpu_gib < float("inf")):
        raise ValueError("--max-gpu-gib must be finite and positive")

    raw_opts = (args.opposite_b0, args.motion, args.pe_dir, args.opposite_pe_dir, args.readout, args.opposite_readout, args.eddy)
    if args.raw:
        if args.opposite_b0 is None:
            raise ValueError("--raw requires --opposite-b0")
        if args.mask is not None or args.auto_mask:
            raise ValueError("Do not combine --raw with --mask or --auto-mask; --raw generates the brain mask automatically")
        if args.corrected:
            raise ValueError("Do not combine --raw with --corrected")
    elif any(v is not None for v in raw_opts):
        raise ValueError("Raw correction options (--opposite-b0, --motion, --pe-dir, --readout, --eddy) require --raw")

    if subject_directory(args).is_symlink() or cache_directory(args).is_symlink():
        raise ValueError("Refusing to write through a symlinked subject or cache directory")
    for path in (subject_directory(args) / ".pipeline.lock", subject_directory(args) / "logs"):
        if path.is_symlink():
            raise ValueError("Refusing to use a symlinked lock or log directory")

    if args.freesurfer:
        if args.predict_mode != "all":
            raise ValueError("Postprocessing requires both white and pial surfaces (--predict-mode all)")
        if args.postprocess_sphere_seed is not None and not 0 < args.postprocess_sphere_seed < 2**31:
            raise ValueError("--postprocess-sphere-seed must be a positive 32-bit integer")
        if args.postprocess_runtime is not None and not (args.postprocess_runtime / "runtime.json").is_file():
            raise ValueError("--postprocess-runtime requires a local build with a runtime.json manifest")


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    _validate_cli_combinations(args)

    files = resolve_inputs(
        args.subject,
        args.raw_input_root,
        allow_missing_mask=bool(args.auto_mask or args.raw),
        **{name: getattr(args, name) for name in INPUT_NAMES},
    )
    if args.raw and "mask" in files:
        files.pop("mask")
    for path in files.values():
        try:
            path.relative_to(cache_directory(args))
        except ValueError:
            continue
        raise ValueError("Source inputs must not be stored inside the disposable cache")

    with subject_lock(subject_directory(args) / ".pipeline.lock"), interruptible_run():
        run_subject(args, files)


def run_dti_and_inference(
    args: argparse.Namespace,
    working_files: dict[str, Path],
    inspection: dict,
    precision: str,
    timings: dict[str, float],
) -> tuple[dict, List[str]]:
    """Load scan, run optional correction check, fit native DTI + FLIRT pose, and export bilateral surfaces."""
    sub_dir = subject_directory(args)
    logs = sub_dir / "logs"

    t0 = perf_counter()
    scan = DI.load_scan(working_files["dwi"], working_files["bval"], working_files["bvec"], working_files["mask"])
    timings["load_scan_s"] = round(perf_counter() - t0, 2)

    correction_notes: List[str] = []
    if not args.raw and not args.skip_correction_check:
        t0 = perf_counter()
        ask_fn = input if sys.stdin.isatty() and sys.stdout.isatty() else None
        correction_notes = CC.judge_correction(scan, working_files["dwi"], args.corrected, ask_fn)
        timings["correction_check_s"] = round(perf_counter() - t0, 2)
    for note in CC.lines_for_tables(correction_notes):
        logging.warning("%s", note)

    t0 = perf_counter()
    logging.info("Fitting WLLS DTI and preparing bilateral 6-channel crops.")
    crops, crop_affines, pose_mat, maps = DI.prepare_with_maps(
        scan,
        args.template_dir,
        flirt=inspection["flirt"],
        pose=inspection["pose"],
        dilate=args.dilate_mask,
    )
    DI.export_native_dti(args.subject, scan, maps, sub_dir / "dti", logs / "dti.json")
    np.savetxt(logs / "pose_scanner_to_template.txt", pose_mat, fmt="%.8f")
    timings["dti_and_pose_s"] = round(perf_counter() - t0, 2)

    t0 = perf_counter()
    device = torch.device(args.device)
    configure_device_runtime(device, cpu_threads=args.cpu_threads, max_gpu_gib=args.max_gpu_gib)
    logging.info("Loading DDSurfer++ checkpoint: %s", inspection["checkpoint"])
    predictor = load_predictor(
        inspection["checkpoint"],
        args.template_dir,
        device=device,
        manifest=inspection["config"],
    )
    surfaces = predictor.predict_and_export(
        crops,
        crop_affines,
        scan.protocol,
        sub_dir / "ddsurfer",
        hemis=("lh", "rh"),
        predict_mode=args.predict_mode,
        precision=precision,
        checkpoint_path=inspection["checkpoint"],
        checkpoint_sha256=inspection["checkpoint_sha256"],
        save_debug_dir=(cache_directory(args) / "debug") if args.save_debug else None,
    )
    del predictor
    if device.type == "cuda":
        torch.cuda.empty_cache()
    timings["inference_s"] = round(perf_counter() - t0, 2)
    atomic_json(
        logs / "prediction.json",
        {
            "subject": args.subject,
            "coordinate_space": "native_scanner_RAS_mm",
            "device": args.device,
            "precision": precision,
            "checkpoint": str(inspection["checkpoint"]),
            "checkpoint_sha256": inspection["checkpoint_sha256"],
            "surfaces": surfaces,
        },
    )
    return surfaces, correction_notes


def finalize_outputs(args, surfaces, correction_notes, timings, signature=None) -> None:
    logs = subject_directory(args) / "logs"
    summary = {
        "subject": args.subject,
        "version": "ddsurfer++-preview",
        "coordinate_space": "native_scanner_RAS_mm",
        "postprocess": bool(args.freesurfer),
        "completed": True,
        "surfaces": surfaces,
        "correction_notes": correction_notes,
        "timings_s": timings,
    }
    if signature is not None:
        summary["result"] = dict(signature=signature, **result_receipt(args))
    atomic_json(logs / "pipeline.json", summary)


def run_subject(args: argparse.Namespace, files: dict[str, Path]) -> None:
    sub_dir = subject_directory(args)
    logs = sub_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    file_log = logging.FileHandler(logs / "pipeline.log")
    file_log.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S"))
    logging.basicConfig(level=getattr(logging, args.log_level), format="[%(levelname)s] %(message)s")
    logging.getLogger().addHandler(file_log)
    try:
        source_files = dict(files)
        logging.info("Checking inputs, templates, checkpoint, and run settings.")
        inspection = inspect_run(args, source_files)
        if args.resume and reusable_result(args, inspection["signature"]):
            logging.info("Reusing verified completed outputs: %s", sub_dir)
            return
        if args.resume:
            logging.info("No matching completed result; running DDSurfer++.")
        precision = check_runtime(args, source_files, inspection)
        logging.info("Preflight passed (device=%s, precision=%s); starting subject %s.", args.device, precision, args.subject)
        atomic_json(logs / "pipeline.json", dict(subject=args.subject, version="ddsurfer++-preview", completed=False))

        working_files = dict(files)
        correction_notes: List[str] = []
        timings: dict[str, float] = {}

        if args.raw:
            t0 = perf_counter()
            plan = inspection["raw_plan"]
            done = CC.signs(working_files["dwi"])[0]
            if done:
                plan = plan._replace(
                    notes=plan.notes
                    + [f"warning: --raw was used, but the data have signs of an earlier correction: {', '.join(done)}"]
                )
            folder = RI.prepare_folder(sub_dir, (working_files["dwi"], working_files["bval"], working_files["bvec"], args.opposite_b0))
            logging.info("Running raw diffusion correction (--motion %s).", plan.motion)
            corrected = RI.correct(plan, folder)
            working_files = dict(dwi=corrected.dwi, bval=corrected.bval, bvec=corrected.bvec, mask=corrected.mask)
            correction_notes = list(corrected.notes)
            timings["raw_correction_s"] = round(perf_counter() - t0, 2)
        else:
            if "mask" not in working_files:
                t0 = perf_counter()
                logging.info("Generating a missing brain mask with FreeSurfer SynthStrip.")
                run_command(build_mask_command(args, working_files), log_path=cache_directory(args) / "logs/mask.log")
                working_files["mask"] = sub_dir / "dti" / f"{args.subject}-brainmask.nii.gz"
                timings["auto_mask_s"] = round(perf_counter() - t0, 2)
            elif args.auto_mask:
                logging.info("Using the supplied brain mask; automatic masking is not needed.")

        source_fp = inspection.get("source_inputs") or {name: fingerprint(path) for name, path in source_files.items()}
        active_fp = {
            name: (source_fp[name] if name in source_fp and Path(source_fp[name]["path"]) == path.resolve() else fingerprint(path))
            for name, path in working_files.items()
        }
        atomic_json(
            logs / "raw_inputs.json",
            {
                "subject": args.subject,
                "raw_mode": bool(args.raw),
                "source_inputs": source_fp,
                "active_inputs": active_fp,
            },
        )

        surfaces, check_notes = run_dti_and_inference(args, working_files, inspection, precision, timings)
        if not args.raw:
            correction_notes = check_notes

        if args.freesurfer:
            t0 = perf_counter()
            run_command(build_freesurfer_command(args), log_path=cache_directory(args) / "logs/postprocessing.log")
            table_notes = CC.lines_for_tables(correction_notes)
            if table_notes:
                CC.mark_tables(sub_dir, table_notes)
            timings["postprocessing_s"] = round(perf_counter() - t0, 2)

        if inspection["signature"] is not None and inspect_run(args, source_files)["signature"] != inspection["signature"]:
            raise RuntimeError("Inputs, model assets or settings changed during the run; results are not reusable")

        finalize_outputs(args, surfaces, correction_notes, timings, inspection["signature"])
        if not args.keep_cache:
            clean_cache(args)
        logging.info("Completed DDSurfer++ native outputs: %s", sub_dir)
    except BaseException:
        logging.exception("Pipeline failed; intermediate cache retained for diagnosis.")
        raise
    finally:
        logging.getLogger().removeHandler(file_log)
        file_log.close()


if __name__ == "__main__":
    main()
