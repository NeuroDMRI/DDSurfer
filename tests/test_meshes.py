"""Indexed mesh topology and OBJ/RAS export regression tests."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import trimesh

from postprocessing.geometry import load_pair
from utils.surface_io import index_triangles, load_mesh, write_obj


class MeshTests(unittest.TestCase):
    def test_indexing_does_not_round_or_merge_distinct_points(self):
        triangles = np.array(
            [
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                [[0.000001, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
            ]
        )
        mesh, _, _ = index_triangles(triangles)
        self.assertEqual(len(mesh.vertices), 4)
        np.testing.assert_array_equal(mesh.vertices[mesh.faces], triangles)

    def test_stl_round_trip_keeps_triangle_order_and_winding(self):
        mesh = trimesh.creation.icosphere(subdivisions=1)
        mesh.vertices += [10.0, -70.0, 25.0]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mesh.stl"
            mesh.export(path)
            stored = load_mesh(path)
            self.assertEqual(len(stored.vertices), len(mesh.vertices))
            self.assertTrue(stored.is_watertight)
            np.testing.assert_array_equal(stored.vertices[stored.faces], mesh.vertices[mesh.faces].astype(np.float32))

    def test_obj_export_preserves_original_indices_and_coordinates(self):
        mesh = trimesh.creation.icosphere(subdivisions=1)
        mesh.vertices += [10.0, -70.0, 25.0]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mesh.obj"
            error = write_obj(path, mesh.vertices, mesh.faces)
            self.assertEqual(path.read_text().splitlines()[0], "# DDSurfer surface. SPACE=RAS")
            stored = load_mesh(path)
            self.assertLess(error, 1e-8)
            np.testing.assert_array_equal(stored.faces, mesh.faces)
            np.testing.assert_allclose(stored.vertices, mesh.vertices, atol=1e-8, rtol=0)

    def test_coordinate_header_does_not_change_obj_geometry_records(self):
        mesh = trimesh.creation.icosphere(subdivisions=1)
        mesh.vertices += [-60.0, -32.0, 8.0]
        original = mesh.export(file_type="obj")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mesh.obj"
            write_obj(path, mesh.vertices, mesh.faces)
            geometry_lines = lambda text: [line for line in text.splitlines() if line and not line.startswith("#")]
            self.assertEqual(geometry_lines(path.read_text()), geometry_lines(original))

    def test_export_rejects_nonfinite_and_non_obj_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "must use .obj"):
                write_obj(Path(tmp) / "mesh.stl", [[0.0, 0.0, 0.0]], [[0, 0, 0]])
            with self.assertRaisesRegex(ValueError, "finite"):
                write_obj(Path(tmp) / "mesh.obj", [[np.nan, 0.0, 0.0]], [[0, 0, 0]])
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_paired_obj_surfaces_load_in_postprocessing_geometry(self):
        mesh = trimesh.creation.icosphere(subdivisions=1, radius=30.0)
        with tempfile.TemporaryDirectory() as tmp:
            w_path = Path(tmp) / "lh.white.obj"
            p_path = Path(tmp) / "lh.pial.obj"
            write_obj(w_path, mesh.vertices, mesh.faces)
            write_obj(p_path, mesh.vertices * 1.08, mesh.faces)
            white, pial = load_pair(w_path, p_path)
            np.testing.assert_array_equal(white.faces, pial.faces)
            np.testing.assert_allclose(pial.vertices, mesh.vertices * 1.08, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
