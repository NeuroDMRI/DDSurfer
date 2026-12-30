"""Unit tests for DDSurfer++ model forward pass, coordinate transforms, DTI fitting, and CLI contracts."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import nibabel as nib
import numpy as np
import torch

from inference.predict import DDSurferPredictor, OmniCortiUConfig, download_default_checkpoint, load_manifest, resolve_precision
from model.coords import compute_crop_grid_to_mm, crop_ijk_to_grid, grid_to_crop_ijk, predicted_mm_to_scanner_ras
from model.graph_ops import build_normalized_adjacency, make_icosphere_template
from model.omni_net import DDSurferOmniCortiUNet
from preprocessing import diffusion_input as DI
import run_ddsurfer_pipeline as pipeline
from utils.surface_io import load_mesh


class DDSurferPlusModelTests(unittest.TestCase):
    def test_coordinate_round_trip_both_hemispheres(self):
        crop_shape = (32, 48, 40)
        affine = np.array(
            [
                [1.2, 0.05, -0.02, -45.0],
                [-0.03, 1.1, 0.04, -60.0],
                [0.01, -0.02, 1.3, -30.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        rng = np.random.default_rng(7)
        ijk = rng.uniform([2, 2, 2], [29, 45, 37], size=(64, 3))
        ras_expected = ijk @ affine[:3, :3].T + affine[:3, 3]
        for mirrored in (False, True):
            g = crop_ijk_to_grid(ijk, crop_shape=crop_shape, mirrored_x=mirrored)
            ijk_back = grid_to_crop_ijk(g, crop_shape=crop_shape, mirrored_x=mirrored)
            np.testing.assert_allclose(ijk_back, ijk, atol=1e-4)
            j_mat, _, _ = compute_crop_grid_to_mm(affine, crop_shape=crop_shape, mirrored_x=mirrored)
            v_mm = g @ j_mat.T
            ras_back = predicted_mm_to_scanner_ras(v_mm, j_mat, affine, crop_shape=crop_shape, mirrored_x=mirrored)
            np.testing.assert_allclose(ras_back, ras_expected, atol=1e-3)

    def test_unified_model_and_predictor_export(self):
        torch.manual_seed(0)
        model = DDSurferOmniCortiUNet(
            backbone_name="B0_resenc_l_scratch",
            in_channels=6,
            surf_hidden_dim=32,
            cond_dim=16,
            n_white_stages=1,
            n_pial_stages=1,
            n_joint_stages=1,
            n_graph_blocks=1,
            decoder_mode="three_stage_joint",
        )
        tpl_v_np, tpl_f_np = make_icosphere_template(subdivisions=1, radius=0.4)
        tpl_v = torch.from_numpy(tpl_v_np)
        tpl_f = torch.from_numpy(tpl_f_np)
        adj = build_normalized_adjacency(tpl_v.shape[0], tpl_f, device=torch.device("cpu"))
        predictor = DDSurferPredictor(model, tpl_v, tpl_f, adj, device="cpu", config=OmniCortiUConfig())

        crop_shape = (32, 64, 32)
        rng = np.random.default_rng(1)
        crops = {h: rng.normal(0.0, 1.0, size=(6, *crop_shape)).astype(np.float32) for h in ("lh", "rh")}
        affines = {
            "lh": np.diag([1.0, 1.0, 1.0, 1.0]),
            "rh": np.diag([1.0, 1.0, 1.0, 1.0]),
        }
        affines["lh"][:3, 3] = [-40.0, -20.0, -15.0]
        affines["rh"][:3, 3] = [8.0, -20.0, -15.0]
        proto = np.array([1.25, 1.0, 0.0, 1.0], dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            meta = predictor.predict_and_export(
                crops,
                affines,
                proto,
                Path(tmp) / "ddsurfer",
                precision="fp32",
            )
            self.assertEqual(sorted(meta.keys()), ["lh.pial", "lh.white", "rh.pial", "rh.white"])
            for name in ("lh.white", "lh.pial", "rh.white", "rh.pial"):
                obj = Path(tmp) / "ddsurfer" / f"{name}.obj"
                self.assertTrue(obj.is_file())
                self.assertEqual(obj.read_text().splitlines()[0], "# DDSurfer surface. SPACE=RAS")
                mesh = load_mesh(obj)
                self.assertEqual(len(mesh.vertices), len(tpl_v_np))
                self.assertTrue(np.isfinite(mesh.vertices).all())
                self.assertGreater(meta[name]["mean_thickness_mm"], 0.3)

    def test_wlls_tensor_fit_recovers_analytical_eigenvalues(self):
        n_dir = 18
        bvals = np.array([0.0, 0.0] + [1000.0] * n_dir, dtype=np.float64)
        idx = np.arange(n_dir) + 0.5
        z = 1.0 - 2.0 * idx / n_dir
        phi = np.pi * (1.0 + 5.0**0.5) * idx
        r = np.sqrt(np.maximum(1.0 - z * z, 0.0))
        dirs = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=0)
        bvecs = np.concatenate([np.zeros((3, 2)), dirs], axis=1)

        eig_true = np.array([1.6, 0.6, 0.4])  # um^2/ms
        D = np.diag(eig_true)
        shape = (12, 12, 12)
        mask = np.ones(shape, dtype=bool)
        s0 = 1000.0
        sig = np.array([s0 * np.exp(-(b / 1000.0) * (g @ D @ g)) for b, g in zip(bvals, bvecs.T)], dtype=np.float32)
        dwi = np.broadcast_to(sig[None, None, None, :], (*shape, len(bvals))).copy()
        affine = np.diag([-2.0, 2.0, 2.0, 1.0])

        maps = DI.fit_tensor(dwi, bvals, bvecs, affine, mask)
        np.testing.assert_allclose(maps["l1"][mask], eig_true[0], atol=1e-4)
        np.testing.assert_allclose(maps["l2"][mask], eig_true[1], atol=1e-4)
        np.testing.assert_allclose(maps["l3"][mask], eig_true[2], atol=1e-4)
        np.testing.assert_allclose(maps["md"][mask], eig_true.mean(), atol=1e-4)
        np.testing.assert_allclose(maps["trace"][mask], eig_true.sum(), atol=1e-4)

        scan = DI.Scan(dwi, bvals, bvecs, affine, mask, DI.protocol_vector(bvals, (2.0, 2.0, 2.0)))
        maps["s_mid"] = dwi[..., 2:].mean(axis=3)
        maps["b0"] = dwi[..., :2].mean(axis=3)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            DI.export_native_dti("sub01", scan, maps, root / "dti", root / "logs/dti.json")
            self.assertTrue((root / "dti/sub01-b0.nii.gz").is_file())
            self.assertTrue((root / "dti/sub01-FA.nii.gz").is_file())
            self.assertTrue((root / "dti/sub01-MD.nii.gz").is_file())
            self.assertTrue((root / "logs/dti.json").is_file())
            self.assertEqual(nib.load(str(root / "dti/sub01-MD.nii.gz")).shape, shape)

    def test_precision_and_cli_validation(self):
        self.assertEqual(resolve_precision("auto", torch.device("cpu"), "bf16"), "fp32")
        self.assertEqual(resolve_precision("fp32", torch.device("cpu"), "bf16"), "fp32")
        with self.assertRaises(ValueError):
            resolve_precision("bf16", torch.device("cpu"), "bf16")

        manifest = load_manifest()
        self.assertEqual(manifest["version"], "ddsurfer++-preview")
        self.assertEqual(sorted(manifest["templates"].keys()), sorted(DI.TEMPLATE_FILES))
        self.assertIn("checkpoint_release", manifest)
        self.assertIn("ddsurfer_plus.pt", manifest["checkpoint_release"]["url"])

        with self.assertRaisesRegex(ValueError, "--raw requires --opposite-b0"):
            pipeline._validate_cli_combinations(pipeline.parse_args(["--subject", "s1", "--raw"]))
        with self.assertRaisesRegex(ValueError, "Do not combine --raw with --mask"):
            pipeline._validate_cli_combinations(
                pipeline.parse_args(["--subject", "s1", "--raw", "--opposite-b0", "o.nii.gz", "--mask", "m.nii.gz"])
            )
        with self.assertRaisesRegex(ValueError, "require --raw"):
            pipeline._validate_cli_combinations(pipeline.parse_args(["--subject", "s1", "--motion", "b0"]))

    def test_checkpoint_auto_download_verifies_sha256(self):
        import hashlib

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "remote.pt"
            payload = b"ddsurfer-plus-preview-checkpoint-bytes"
            src.write_bytes(payload)
            sha = hashlib.sha256(payload).hexdigest()

            dst = root / "weights/ddsurfer_plus.pt"
            download_default_checkpoint(dst, {"url": src.as_uri(), "sha256": sha, "size_bytes": len(payload)})
            self.assertEqual(dst.read_bytes(), payload)

            bad_dst = root / "weights/bad.pt"
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                download_default_checkpoint(bad_dst, {"url": src.as_uri(), "sha256": "0" * 64, "size_bytes": len(payload)})
            self.assertFalse(bad_dst.exists())
            self.assertFalse(list((root / "weights").glob("*.tmp")))


if __name__ == "__main__":
    unittest.main()
