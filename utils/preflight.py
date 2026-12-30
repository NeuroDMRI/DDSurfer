"""Validate a DDSurfer++ pipeline run before starting image processing or inference."""
from __future__ import annotations

import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import shutil

from preprocessing import diffusion_input as DI
from preprocessing import raw_input as RI
from preprocessing.inputs import fingerprint, validate_diffusion_inputs, validate_mask
from utils.files import sha256_file

ROOT = Path(__file__).resolve().parents[1]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


_DIGEST_CACHE = {}


def file_digest(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing or empty file: {path}")
    st = path.stat()
    if not st.st_size:
        raise FileNotFoundError(f"Missing or empty file: {path}")
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    cached = _DIGEST_CACHE.get(key)
    if cached is not None:
        return cached
    value = sha256_file(path)
    if len(_DIGEST_CACHE) > 512:
        _DIGEST_CACHE.clear()
    _DIGEST_CACHE[key] = value
    return value


def asset(folder, name):
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("Model asset names must be plain filenames")
    return Path(folder) / name


def mask_is_ready(args, files):
    root = args.output_root.resolve() / args.subject
    output = root / "dti" / f"{args.subject}-brainmask.nii.gz"
    record = root / "logs/mask.json"
    if not output.exists():
        return False
    expected = dict(
        method="freesurfer_synthstrip",
        b0_threshold=50.0,
        inputs={name: fingerprint(files[name]) for name in ("dwi", "bval", "bvec")},
    )
    if not record.is_file():
        raise ValueError("Existing generated mask has no record; use a new output directory")
    saved = json.loads(record.read_text())
    if saved.get("signature") != expected or saved.get("output") != fingerprint(output):
        raise ValueError("Generated mask or its inputs changed; use a new output directory")
    validate_mask(files["dwi"], output)
    return True


def inspect_run(args, files):
    """Validate and hash inputs, templates, checkpoint, tools, and settings without allocating GPU memory."""
    import numpy as np
    from inference.predict import load_manifest, resolve_checkpoint

    config_path = args.checkpoint_root / "manifest.json"
    config = load_manifest(args.checkpoint_root)
    assets = {"manifest": file_digest(config_path)}

    expected_templates = config.get("templates", {})
    for tpl_name in DI.TEMPLATE_FILES:
        tpl_path = asset(args.template_dir, tpl_name)
        tpl_digest = file_digest(tpl_path)
        expected = expected_templates.get(tpl_name)
        if expected and args.template_dir.resolve() == (ROOT / "template").resolve() and tpl_digest != expected:
            raise ValueError(f"Template checksum mismatch: {tpl_path}")
        assets[f"template:{tpl_name}"] = tpl_digest

    checkpoint_path = resolve_checkpoint(
        getattr(args, "checkpoint", None),
        args.checkpoint_root,
        config,
        auto_download=not getattr(args, "no_download", False),
    )
    checkpoint_sha = file_digest(checkpoint_path)
    assets["checkpoint"] = checkpoint_sha

    pose_matrix = None
    if getattr(args, "pose", None) is not None:
        pose_path = Path(args.pose).expanduser().resolve()
        assets["pose"] = file_digest(pose_path)
        pose_matrix = np.loadtxt(str(pose_path))
        if pose_matrix.shape != (4, 4) or not np.isfinite(pose_matrix).all() or np.linalg.det(pose_matrix[:3, :3]) <= 0:
            raise ValueError("The pose file must contain a finite 4x4 matrix with positive determinant")

    raw_plan = None
    if getattr(args, "raw", False):
        raw_plan = RI.make_plan(
            files["dwi"],
            files["bval"],
            files["bvec"],
            args.opposite_b0,
            motion=args.motion or "eddy",
            pe_dir=args.pe_dir,
            opposite_pe_dir=args.opposite_pe_dir,
            readout=args.readout,
            opposite_readout=args.opposite_readout,
            eddy=args.eddy,
            freesurfer_home=args.freesurfer_home,
        )
        inputs = {name: dict(path=str(path), sha256=file_digest(path)) for name, path in files.items()}
        opp = Path(args.opposite_b0).expanduser().resolve()
        inputs["opposite_b0"] = dict(path=str(opp), sha256=file_digest(opp))
    else:
        validate_diffusion_inputs(files)
        if "mask" in files:
            validate_mask(files["dwi"], files["mask"])
        else:
            mask_is_ready(args, files)
        inputs = {name: dict(path=str(path), sha256=file_digest(path)) for name, path in files.items()}

    tools = []
    flirt_path = None
    if pose_matrix is None:
        flirt_path = DI.find_flirt(getattr(args, "flirt", None))
        tools.append(Path(flirt_path))
    if raw_plan is not None:
        tools.extend([Path(raw_plan.topup), Path(raw_plan.synthstrip)])
        if raw_plan.eddy:
            tools.append(Path(raw_plan.eddy))
    elif "mask" not in files:
        if args.freesurfer_home is not None:
            home = Path(args.freesurfer_home)
            tools += [home / "bin/mri_synthstrip", home / "models/synthstrip.1.pt"]
        elif shutil.which("mri_synthstrip"):
            tools.append(Path(shutil.which("mri_synthstrip")))

    settings = {
        name: getattr(args, name, None)
        for name in (
            "subject",
            "device",
            "precision",
            "predict_mode",
            "cpu_threads",
            "max_gpu_gib",
            "auto_mask",
            "mask_threads",
            "dilate_mask",
            "raw",
            "motion",
            "pe_dir",
            "opposite_pe_dir",
            "readout",
            "opposite_readout",
            "corrected",
            "freesurfer",
        )
    }

    if args.freesurfer:
        from postprocessing.environment import check_environment, configured_home

        environment = check_environment(
            configured_home(args),
            args.postprocess_hemi,
            args.postprocess_atlases,
            backend=args.postprocess_backend,
        )
        tools += environment["files"]
        settings.update(
            {
                name: getattr(args, name)
                for name in (
                    "postprocess_hemi",
                    "postprocess_atlases",
                    "postprocess_threads",
                    "postprocess_serial",
                    "postprocess_sphere_seed",
                    "postprocess_backend",
                )
            }
        )
        if args.brain_source is not None:
            from postprocessing.geometry import volume_files

            inputs["brain_source"] = [
                dict(path=str(path), sha256=file_digest(path)) for path in volume_files(args.brain_source)
            ]

    tool_digests = {str(path.resolve()): file_digest(path) for path in tools if path.is_file()}
    environment = {
        name: value
        for name, value in os.environ.items()
        if name.startswith(("OMP_", "MKL_", "OPENBLAS_", "KMP_", "NUMEXPR_"))
        or name in ("FSLDIR", "FREESURFER_HOME", "FS_LICENSE", "CUDA_VISIBLE_DEVICES", "DDSURFER_CHECKPOINT")
    }
    code = {
        str(path.relative_to(ROOT)): file_digest(path)
        for folder in ("inference", "model", "preprocessing", "postprocessing", "utils")
        for path in (ROOT / folder).rglob("*")
        if path.suffix in (".py", ".sh", ".cpp")
    }
    for name in ("run_ddsurfer_pipeline.py", "DDSurfer_predict.py"):
        code[name] = file_digest(ROOT / name)
    packages = {}
    for pkg in ("torch", "numpy", "nibabel", "scipy", "trimesh", "SimpleITK"):
        try:
            packages[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            packages[pkg] = "missing"
    signature = digest(
        dict(
            inputs=inputs,
            assets=assets,
            settings=settings,
            tools=tool_digests,
            environment=environment,
            code=code,
            packages=packages,
        )
    )
    return dict(
        signature=signature,
        config=config,
        checkpoint=checkpoint_path,
        checkpoint_sha256=checkpoint_sha,
        source_inputs=inputs,
        flirt=flirt_path,
        pose=pose_matrix,
        raw_plan=raw_plan,
    )


def check_device(args, config):
    import torch
    from inference.predict import resolve_precision

    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cpu" and device.index is not None):
        raise ValueError("Use --device cpu or cuda:<index>")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; select --device cpu or install a compatible CUDA runtime")
        index = device.index if device.index is not None else torch.cuda.current_device()
        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index out of range: {index}")
        with torch.cuda.device(index):
            precision = resolve_precision(args.precision, device, config.get("precision", "bf16"))
            free, _ = torch.cuda.mem_get_info(index)
            free_gib = free / (1024**3)
            if min(float(args.max_gpu_gib), free_gib) < 6.0:
                raise RuntimeError(
                    f"Insufficient free GPU memory ({free_gib:.1f} GiB free); "
                    "at least 8 GiB free GPU memory is recommended, or use --device cpu"
                )
            torch.empty(1, device=device)
    else:
        precision = resolve_precision(args.precision, device, config.get("precision", "bf16"))
    return precision


def check_runtime(args, files, inspection):
    precision = check_device(args, inspection["config"])
    if not getattr(args, "raw", False) and "mask" not in files and not mask_is_ready(args, files):
        from preprocessing.brain_mask import synthstrip_environment

        _, env = synthstrip_environment(args.freesurfer_home, args.mask_threads)
        home = env.get("FREESURFER_HOME")
        if home and (Path(home) / "models/synthstrip.1.pt").exists():
            file_digest(Path(home) / "models/synthstrip.1.pt")
    if args.freesurfer:
        from postprocessing.environment import check_environment, configured_home

        check_environment(
            configured_home(args),
            args.postprocess_hemi,
            args.postprocess_atlases,
            backend=args.postprocess_backend,
        )
    return precision
