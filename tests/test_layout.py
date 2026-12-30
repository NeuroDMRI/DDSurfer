"""Checks for shared dependencies, package boundaries, and public entry points."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from inference.predict import DDSurferOmniCortiUNet as PredictionNetwork
from model.omni_net import DDSurferOmniCortiUNet
import run_ddsurfer_pipeline as pipeline

ROOT = Path(__file__).resolve().parents[1]


class LayoutTests(unittest.TestCase):
    def test_network_entry_uses_shared_model_package(self):
        self.assertIs(PredictionNetwork, DDSurferOmniCortiUNet)
        self.assertEqual(DDSurferOmniCortiUNet.__module__, "model.omni_net")

    def test_processing_packages_use_matching_names(self):
        for name in ("preprocessing", "postprocessing"):
            self.assertTrue((ROOT / name / "__init__.py").is_file())
        self.assertTrue((ROOT / "postprocessing/run.sh").is_file())
        args = pipeline.parse_args(["--subject", "x", "--brain-source", "./native.nii.gz"])
        command = pipeline.build_freesurfer_command(args)
        self.assertEqual(Path(command[1]), ROOT / "postprocessing/pipeline.py")

    def test_dependencies_are_shared_at_repository_root(self):
        for name in ("environment.yml", "requirements.txt"):
            self.assertTrue((ROOT / name).is_file())
        requirements = {
            re.split(r"[<>=!~]+", line.strip(), maxsplit=1)[0].lower()
            for line in (ROOT / "requirements.txt").read_text().splitlines()
            if line.strip() and not line.startswith("#")
        }
        self.assertEqual(requirements, {"torch", "numpy", "scipy", "nibabel", "simpleitk", "trimesh"})
        environment = (ROOT / "environment.yml").read_text()
        self.assertIn("name: ddsurfer", environment)
        self.assertIn("- -r requirements.txt", environment)

    def test_templates_and_manifest_are_present(self):
        for name in ("anat_ddsurfer_164k.npz", "lh_template_crop.npz", "rh_template_crop.npz", "template_40w_md.nii.gz"):
            self.assertTrue((ROOT / "template" / name).is_file())
        self.assertTrue((ROOT / "weights/manifest.json").is_file())
        self.assertTrue((ROOT / "weights/README.md").is_file())

    def test_postprocessing_does_not_import_inference_or_torch(self):
        check = (
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "import postprocessing.pipeline; "
            'assert not any(name == "inference" or name.startswith("inference.") for name in sys.modules); '
            'assert "torch" not in sys.modules'
        )
        with tempfile.TemporaryDirectory() as temp:
            result = subprocess.run(
                [sys.executable, "-I", "-B", "-c", check, str(ROOT)],
                cwd=temp,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        self.assertEqual(result.returncode, 0, result.stdout)

    def test_python_helpers_work_outside_repository(self):
        scripts = (
            "preprocessing/inputs.py",
            "preprocessing/brain_mask.py",
            "tools/obj_to_stl.py",
            "tools/stl_to_obj.py",
            "tools/translate_mesh.py",
        )
        with tempfile.TemporaryDirectory() as temp:
            for script in scripts:
                with self.subTest(script=script):
                    result = subprocess.run(
                        [sys.executable, "-I", "-B", str(ROOT / script), "--help"],
                        cwd=temp,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                    )
                    self.assertEqual(result.returncode, 0, result.stdout)
                    self.assertIn("usage:", result.stdout)


if __name__ == "__main__":
    unittest.main()
