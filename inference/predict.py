"""DDSurfer++ bilateral native-scanner-RAS cortical surface prediction."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, Optional, Sequence, Tuple, Union
import urllib.request

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import numpy as np
import torch

from model.coords import compute_crop_grid_to_mm, predicted_mm_to_scanner_ras
from model.graph_ops import (
    DEFAULT_TEMPLATE_DIR,
    build_normalized_adjacency,
    ensure_outward_winding,
    load_omni_canonical_template,
)
from model.omni_net import DDSurferOmniCortiUNet
from utils.files import atomic_json, sha256_file
from utils.surface_io import write_obj

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger(__name__)


@dataclass
class OmniCortiUConfig:
    backbone_name: str = "B1_nnfoundation_cnn"
    in_channels: int = 6
    use_physics_stem_norm: bool = True
    stem_mode: str = "fa_anchor_zero_extra"
    pretrained_path: Optional[str] = None
    template_name: str = "anat_ddsurfer_164k"
    template_dir: str = str(DEFAULT_TEMPLATE_DIR)
    decoder_mode: str = "three_stage_joint"
    physical_mm: bool = True
    surf_hidden_dim: int = 160
    cond_dim: int = 64
    n_sample_scales: int = 4
    n_white_stages: int = 4
    n_pial_stages: int = 2
    n_joint_stages: int = 2
    n_graph_blocks: int = 2
    num_seg_classes: int = 8
    num_parcel_classes: int = 0
    use_sdf_head: bool = False
    use_hemi_head: bool = True
    grad_checkpointing: bool = False
    surf_grad_checkpointing: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_manifest(checkpoint_root: Union[str, Path] = ROOT / "weights") -> Dict[str, Any]:
    path = Path(checkpoint_root) / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Model manifest not found: {path}")
    return json.loads(path.read_text())


def download_default_checkpoint(destination: Path, release: Dict[str, Any]) -> Path:
    """Download the official DDSurfer++ checkpoint into `destination` with atomic rename and SHA-256 check."""
    url = release.get("url")
    expected_sha = release.get("sha256")
    if not url:
        raise FileNotFoundError(f"No download URL configured for {destination}")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(f".{destination.name}.{os.getpid()}.download.tmp")
    size_bytes = int(release.get("size_bytes") or 0)
    LOG.info(
        "Downloading DDSurfer++ checkpoint (%s) -> %s",
        f"{size_bytes / (1024**2):.1f} MiB" if size_bytes else "release asset",
        destination,
    )
    digest = hashlib.sha256()
    downloaded = 0
    next_log = 100 * 1024 * 1024
    try:
        req = urllib.request.Request(str(url), headers={"User-Agent": "DDSurfer"})
        with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
            while True:
                chunk = resp.read(4 * 1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                digest.update(chunk)
                downloaded += len(chunk)
                if downloaded >= next_log:
                    LOG.info("Downloaded %.1f MiB...", downloaded / (1024**2))
                    next_log += 100 * 1024 * 1024
        actual_sha = digest.hexdigest()
        if expected_sha and actual_sha != expected_sha.lower():
            raise ValueError(
                f"Downloaded checkpoint SHA-256 mismatch for {url}: expected {expected_sha}, got {actual_sha}"
            )
        if downloaded == 0:
            raise ValueError(f"Downloaded empty checkpoint from {url}")
        os.replace(tmp, destination)
        LOG.info("Verified DDSurfer++ checkpoint (%.1f MiB, sha256=%s).", downloaded / (1024**2), actual_sha[:12])
        return destination
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


def resolve_checkpoint(
    checkpoint: Optional[Union[str, Path]] = None,
    checkpoint_root: Union[str, Path] = ROOT / "weights",
    manifest: Optional[Dict[str, Any]] = None,
    *,
    auto_download: bool = True,
) -> Path:
    """Resolve the DDSurfer++ checkpoint path, downloading the official release asset automatically if missing."""
    explicit = False
    if checkpoint is not None:
        path = Path(checkpoint).expanduser().resolve()
        explicit = True
    elif os.environ.get("DDSURFER_CHECKPOINT"):
        path = Path(os.environ["DDSURFER_CHECKPOINT"]).expanduser().resolve()
        explicit = True
    else:
        default_name = (manifest or {}).get("default_checkpoint", "ddsurfer_plus.pt")
        path = (Path(checkpoint_root).expanduser() / default_name).resolve()

    if not path.is_file() or path.stat().st_size == 0:
        release = (manifest or {}).get("checkpoint_release") if not explicit else None
        if auto_download and isinstance(release, dict) and release.get("url"):
            return download_default_checkpoint(path, release)
        hint = f" Download from {release['url']} or" if isinstance(release, dict) and release.get("url") else ""
        raise FileNotFoundError(
            f"DDSurfer++ checkpoint not found: {path}.{hint} "
            "pass --checkpoint /path/to/ddsurfer_plus.pt, set DDSURFER_CHECKPOINT, "
            "or place the model file at weights/ddsurfer_plus.pt (see weights/README.md)."
        )
    return path


def resolve_precision(requested: str, device: torch.device, default_precision: str = "bf16") -> str:
    """Resolve inference precision without silent downgrade when explicitly requested."""
    precision = requested
    if precision == "auto":
        if device.type == "cuda" and default_precision == "bf16" and torch.cuda.is_bf16_supported():
            precision = "bf16"
        else:
            precision = "fp32"
    if precision == "bf16" and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("BF16 requires a BF16-capable CUDA device; explicitly select --precision fp32 otherwise")
    return precision


def precision_context(precision: str, device: torch.device):
    if precision == "bf16" and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def _extract_model_and_config(
    raw_ckpt: Any,
    checkpoint_path: Path,
    template_dir: Path,
    manifest: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, torch.Tensor], OmniCortiUConfig]:
    if not isinstance(raw_ckpt, dict):
        raise ValueError(f"{checkpoint_path}: expected a checkpoint dictionary")
    if "model" in raw_ckpt and isinstance(raw_ckpt["model"], dict):
        state_dict = raw_ckpt["model"]
        cfg_dict = raw_ckpt.get("config") or (manifest or {}).get("architecture") or {}
    elif any(torch.is_tensor(v) for v in raw_ckpt.values()):
        state_dict = raw_ckpt
        cfg_dict = (manifest or {}).get("architecture") or {}
    else:
        raise ValueError(f"{checkpoint_path}: checkpoint has no model state dictionary")

    cleaned = {
        k.replace("_orig_mod.", "").replace("module.", ""): v
        for k, v in state_dict.items()
        if torch.is_tensor(v)
    }
    valid_fields = OmniCortiUConfig.__dataclass_fields__
    cfg = OmniCortiUConfig(**{k: v for k, v in cfg_dict.items() if k in valid_fields})
    cfg.template_dir = str(template_dir)
    cfg.pretrained_path = None
    cfg.grad_checkpointing = False
    cfg.surf_grad_checkpointing = False
    if cfg.backbone_name in ("B1_nnfoundation_cnn", "B2_ssl3d_resenc_l"):
        cfg.backbone_name = "B0_resenc_l_scratch"  # identical layout; strict load populates all weights
    return cleaned, cfg


def build_model_from_config(
    cfg: OmniCortiUConfig,
    device: Union[str, torch.device] = "cpu",
) -> Tuple[DDSurferOmniCortiUNet, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = torch.device(device)
    model = DDSurferOmniCortiUNet(
        backbone_name=cfg.backbone_name,
        pretrained_path=None,
        in_channels=cfg.in_channels,
        use_physics_stem_norm=cfg.use_physics_stem_norm,
        stem_mode=cfg.stem_mode,
        allow_missing_pretrained=True,
        num_seg_classes=cfg.num_seg_classes,
        num_parcel_classes=cfg.num_parcel_classes,
        use_sdf_head=cfg.use_sdf_head,
        use_hemi_head=cfg.use_hemi_head,
        surf_hidden_dim=cfg.surf_hidden_dim,
        cond_dim=cfg.cond_dim,
        n_sample_scales=cfg.n_sample_scales,
        n_white_stages=cfg.n_white_stages,
        n_pial_stages=cfg.n_pial_stages,
        n_joint_stages=cfg.n_joint_stages,
        n_graph_blocks=cfg.n_graph_blocks,
        decoder_mode=cfg.decoder_mode,
        physical_mm=cfg.physical_mm,
        grad_checkpointing=False,
        surf_grad_checkpointing=False,
    ).to(dev)
    tpl_v_np, tpl_f_np = load_omni_canonical_template(cfg.template_name, template_dir=cfg.template_dir)
    tpl_verts = torch.from_numpy(tpl_v_np).to(device=dev, dtype=torch.float32)
    tpl_faces = torch.from_numpy(tpl_f_np).to(device=dev, dtype=torch.long)
    adj = build_normalized_adjacency(tpl_verts.shape[0], tpl_faces, device=dev)
    return model, tpl_verts, tpl_faces, adj


class DDSurferPredictor:
    """Native scanner-RAS bilateral predictor wrapping `DDSurferOmniCortiUNet`."""

    def __init__(
        self,
        model: DDSurferOmniCortiUNet,
        template_verts: torch.Tensor,
        template_faces: torch.Tensor,
        adj: Optional[torch.Tensor] = None,
        template_dir: Union[str, Path] = DEFAULT_TEMPLATE_DIR,
        device: Union[str, torch.device] = "cpu",
        config: Optional[OmniCortiUConfig] = None,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval().requires_grad_(False)
        self.tpl_verts = template_verts.to(device=self.device, dtype=torch.float32)
        self.tpl_faces = template_faces.to(device=self.device, dtype=torch.long)
        self.adj = (
            build_normalized_adjacency(self.tpl_verts.shape[0], self.tpl_faces, device=self.device)
            if adj is None
            else adj.to(self.device)
        )
        self.template_dir = Path(template_dir)
        self.config = config

    @torch.inference_mode()
    def predict_hemisphere(
        self,
        vol6_crop: np.ndarray,
        crop_affine_ras: np.ndarray,
        hemi: str = "lh",
        protocol_vec: Optional[np.ndarray] = None,
        precision: str = "auto",
    ) -> Dict[str, np.ndarray]:
        h = hemi.lower()
        if h not in ("lh", "rh"):
            raise ValueError(f"Expected hemi in ('lh', 'rh'), got {hemi}")
        resolved_precision = resolve_precision(precision, self.device)
        mirrored_x = h == "rh"
        v_in = np.flip(vol6_crop, axis=1).copy() if mirrored_x else np.asarray(vol6_crop, dtype=np.float32)
        grid_to_mm, _, _ = compute_crop_grid_to_mm(crop_affine_ras, crop_shape=v_in.shape[1:], mirrored_x=mirrored_x)

        dmri_t = torch.from_numpy(v_in).unsqueeze(0).to(device=self.device, dtype=torch.float32)
        j_t = torch.from_numpy(grid_to_mm).unsqueeze(0).to(device=self.device, dtype=torch.float32)
        p_t = (
            torch.from_numpy(np.asarray(protocol_vec, dtype=np.float32)).unsqueeze(0).to(self.device)
            if protocol_vec is not None
            else None
        )

        with precision_context(resolved_precision, self.device):
            out = self.model(
                dmri_t,
                template_verts=self.tpl_verts,
                template_faces=self.tpl_faces,
                adj=self.adj,
                grid_to_mm=j_t,
                protocol_vec=p_t,
            )

        w_mm = out["white_mm"][0].float().cpu().numpy()
        p_mm = out["pial_mm"][0].float().cpu().numpy()
        faces_mm = out["faces_mm"].cpu().numpy()

        w_ras = predicted_mm_to_scanner_ras(
            w_mm, grid_to_mm, crop_affine_ras, crop_shape=v_in.shape[1:], mirrored_x=mirrored_x
        )
        p_ras = predicted_mm_to_scanner_ras(
            p_mm, grid_to_mm, crop_affine_ras, crop_shape=v_in.shape[1:], mirrored_x=mirrored_x
        )
        if not (np.isfinite(w_ras).all() and np.isfinite(p_ras).all()):
            raise FloatingPointError(f"{h}: network predicted nonfinite surface coordinates")
        faces_ras = ensure_outward_winding(w_ras, faces_mm).astype(np.int32)

        seg_probs = torch.softmax(out["seg_logits"][0].float(), dim=0).cpu().numpy()
        if mirrored_x:
            seg_probs = np.flip(seg_probs, axis=1).copy()

        res = {
            "v_wm": w_ras,
            "v_pial": p_ras,
            "faces": faces_ras,
            "obs_probs": out["obs_probs"][0].float().cpu().numpy(),
            "thickness_mm": np.linalg.norm(p_ras - w_ras, axis=1).astype(np.float32),
            "seg8_probs": seg_probs,
        }
        if "hemi_logits" in out and out["hemi_logits"] is not None:
            hp = torch.softmax(out["hemi_logits"][0].float(), dim=0).cpu().numpy()
            res["hemi3_probs"] = np.flip(hp, axis=1).copy() if mirrored_x else hp
        return res

    def predict_and_export(
        self,
        crops: Dict[str, np.ndarray],
        crop_affines: Dict[str, np.ndarray],
        protocol_vec: Optional[np.ndarray],
        output_dir: Union[str, Path],
        *,
        hemis: Sequence[str] = ("lh", "rh"),
        predict_mode: str = "all",
        precision: str = "auto",
        checkpoint_path: Optional[Union[str, Path]] = None,
        checkpoint_sha256: Optional[str] = None,
        save_debug_dir: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Predict requested hemispheres and write verified scanner-RAS `.obj` surfaces."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        resolved_precision = resolve_precision(precision, self.device)
        kinds = ("white", "pial") if predict_mode == "all" else ("white",)
        surfaces_meta: Dict[str, Dict[str, Any]] = {}

        for hemi in hemis:
            t0 = time.perf_counter()
            res = self.predict_hemisphere(
                crops[hemi],
                crop_affines[hemi],
                hemi=hemi,
                protocol_vec=protocol_vec,
                precision=resolved_precision,
            )
            elapsed = round(time.perf_counter() - t0, 2)
            for kind in kinds:
                verts = res["v_wm"] if kind == "white" else res["v_pial"]
                name = f"{hemi}.{kind}"
                obj_path = out_dir / f"{name}.obj"
                export_err = write_obj(obj_path, verts, res["faces"])
                surfaces_meta[name] = {
                    "file": f"ddsurfer/{name}.obj",
                    "sha256": sha256_file(obj_path),
                    "vertices": int(verts.shape[0]),
                    "faces": int(res["faces"].shape[0]),
                    "mean_thickness_mm": round(float(res["thickness_mm"].mean()), 4),
                    "export_max_abs_err_mm": export_err,
                    "precision": resolved_precision,
                    "elapsed_s": elapsed,
                }
                if checkpoint_path is not None:
                    surfaces_meta[name]["checkpoint"] = Path(checkpoint_path).name
                if checkpoint_sha256 is not None:
                    surfaces_meta[name]["checkpoint_sha256"] = checkpoint_sha256
                LOG.info("Saved %s (scanner RAS mm, %d verts)", obj_path, verts.shape[0])
            if save_debug_dir is not None:
                dbg = Path(save_debug_dir)
                dbg.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    dbg / f"{hemi}_aux.npz",
                    obs_probs=res["obs_probs"],
                    thickness_mm=res["thickness_mm"],
                    crop_affine=crop_affines[hemi],
                )
        return surfaces_meta


def configure_device_runtime(device: torch.device, cpu_threads: int = 4, max_gpu_gib: float = 24.0) -> None:
    torch.set_num_threads(int(cpu_threads))
    if device.type == "cuda":
        torch.cuda.set_device(device)
        free, total = torch.cuda.mem_get_info(device)
        free_gib = free / (1024**3)
        cap_gib = min(float(max_gpu_gib), free_gib - 2.0)
        if cap_gib < 6.0:
            raise RuntimeError(
                f"Insufficient free GPU memory ({free_gib:.1f} GiB free); "
                "at least 8 GiB free GPU memory is recommended for CUDA inference, or use --device cpu"
            )
        frac = min(0.95, max(0.1, (cap_gib * (1024**3)) / float(total)))
        torch.cuda.set_per_process_memory_fraction(frac, device)
        torch.backends.cudnn.benchmark = False


def load_predictor(
    checkpoint_path: Union[str, Path],
    template_dir: Union[str, Path] = DEFAULT_TEMPLATE_DIR,
    device: Union[str, torch.device] = "cpu",
    *,
    manifest: Optional[Dict[str, Any]] = None,
) -> DDSurferPredictor:
    """Load a DDSurfer++ checkpoint with strict key/shape verification."""
    ckpt_p = Path(checkpoint_path)
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_p}")
    try:
        raw = torch.load(str(ckpt_p), map_location="cpu", weights_only=True)
    except Exception:
        raw = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    state_dict, cfg = _extract_model_and_config(raw, ckpt_p, Path(template_dir), manifest=manifest)
    model, verts, faces, adj = build_model_from_config(cfg, device="cpu")
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as e:
        raise ValueError(f"{ckpt_p}: weights do not match this DDSurfer++ model architecture. {e}") from e
    del raw, state_dict
    return DDSurferPredictor(
        model=model,
        template_verts=verts,
        template_faces=faces,
        adj=adj,
        template_dir=template_dir,
        device=device,
        config=cfg,
    )


def main(default_hemisphere: str = "both", argv: Optional[Sequence[str]] = None) -> int:
    """Standalone CLI entry point for DDSurfer++ native-space surface prediction."""
    from preprocessing import diffusion_input as DI

    parser = argparse.ArgumentParser(description="DDSurfer++ cortical surface prediction from corrected dMRI.")
    parser.add_argument("--subject", required=True, help="Subject identifier.")
    parser.add_argument("--dwi", required=True, type=Path, help="Corrected 4D DWI NIfTI.")
    parser.add_argument("--bval", required=True, type=Path, help="FSL bval file.")
    parser.add_argument("--bvec", required=True, type=Path, help="FSL bvec file.")
    parser.add_argument("--mask", required=True, type=Path, help="Native-grid 3D brain mask NIfTI.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs", help="Output root directory.")
    parser.add_argument("--checkpoint", type=Path, help="DDSurfer++ checkpoint path (default: $DDSURFER_CHECKPOINT or auto-downloaded weights/ddsurfer_plus.pt).")
    parser.add_argument("--no-download", action="store_true", help="Do not automatically download weights/ddsurfer_plus.pt if missing.")
    parser.add_argument("--checkpoint-root", type=Path, default=ROOT / "weights")
    parser.add_argument("--template-dir", type=Path, default=ROOT / "template")
    parser.add_argument("--surf-hemi", choices=("left", "right", "both"), default=default_hemisphere)
    parser.add_argument("--predict-mode", choices=("wm", "all"), default="all")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp32"), default="auto")
    parser.add_argument("--flirt", help="Path to FSL FLIRT binary.")
    parser.add_argument("--pose", type=Path, help="Optional 4x4 scanner->template pose text file.")
    parser.add_argument("--dilate-mask", action="store_true")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--max-gpu-gib", type=float, default=24.0)
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(level=getattr(logging, args.log_level), format="[%(levelname)s] %(message)s")
    manifest = load_manifest(args.checkpoint_root)
    ckpt = resolve_checkpoint(args.checkpoint, args.checkpoint_root, manifest, auto_download=not args.no_download)
    ckpt_sha = sha256_file(ckpt)
    device = torch.device(args.device)
    configure_device_runtime(device, cpu_threads=args.cpu_threads, max_gpu_gib=args.max_gpu_gib)
    precision = resolve_precision(args.precision, device, manifest.get("precision", "bf16"))

    pose = np.loadtxt(str(args.pose)) if args.pose is not None else None
    scan = DI.load_scan(args.dwi, args.bval, args.bvec, args.mask)
    crops, affines, T, maps = DI.prepare_with_maps(
        scan, args.template_dir, flirt=args.flirt, pose=pose, dilate=args.dilate_mask
    )
    sub_dir = args.output_dir.resolve() / args.subject
    DI.export_native_dti(args.subject, scan, maps, sub_dir / "dti", sub_dir / "logs/dti.json")
    np.savetxt(sub_dir / "logs/pose_scanner_to_template.txt", T, fmt="%.8f")

    hemis = ("lh", "rh") if args.surf_hemi == "both" else (("lh",) if args.surf_hemi == "left" else ("rh",))
    predictor = load_predictor(ckpt, args.template_dir, device=device, manifest=manifest)
    surfaces = predictor.predict_and_export(
        crops,
        affines,
        scan.protocol,
        sub_dir / "ddsurfer",
        hemis=hemis,
        predict_mode=args.predict_mode,
        precision=precision,
        checkpoint_path=ckpt,
        checkpoint_sha256=ckpt_sha,
    )
    atomic_json(sub_dir / "logs/prediction.json", {"subject": args.subject, "surfaces": surfaces})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
