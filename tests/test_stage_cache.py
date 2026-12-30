"""Failure, corruption, and locking checks for resumable pipeline stages."""
import json
import os
from pathlib import Path
import tempfile
import unittest

from utils.stages import StageCache, subject_lock


class StageCacheTests(unittest.TestCase):
    def test_reuse_corruption_and_changed_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, output = root / "source", root / "result"
            source.write_text("original")
            cache = StageCache(root / "stages.json")
            calls = []

            def action(staged):
                calls.append(True)
                staged[0].write_text(source.read_text())

            self.assertTrue(cache.run("copy", [source], [output], action, settings={"shape": (1, 2)}))
            cache = StageCache(root / "stages.json")
            self.assertFalse(cache.run("copy", [source], [output], action, settings={"shape": (1, 2)}))
            output.write_text("damaged")
            self.assertTrue(cache.run("copy", [source], [output], action, settings={"shape": (1, 2)}))
            source.write_text("new source")
            self.assertTrue(cache.run("copy", [source], [output], action, settings={"shape": (1, 2)}))
            self.assertEqual(output.read_text(), "new source")
            self.assertEqual(len(calls), 3)

    def test_failure_does_not_publish_partial_files_or_leave_a_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, first, second = (root / name for name in ("source", "first", "second"))
            source.write_text("input")
            cache = StageCache(root / "stages.json")

            def complete(staged):
                for path in staged:
                    path.write_text("complete")

            cache.run("pair", [source], [first, second], complete)
            source.write_text("changed")

            def fail(staged):
                staged[0].write_text("partial")
                raise RuntimeError("interrupted")

            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                cache.run("pair", [source], [first, second], fail)
            self.assertEqual(first.read_text(), "complete")
            self.assertEqual(second.read_text(), "complete")
            self.assertNotIn("pair", json.loads(cache.path.read_text()))
            self.assertFalse(list(root.glob(".stage-*")))
            self.assertTrue(cache.run("pair", [source], [first, second], complete))

    def test_empty_output_is_not_published(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "result"
            cache = StageCache(root / "stages.json")
            with self.assertRaisesRegex(ValueError, "empty"):
                cache.run("empty", [], [output], lambda staged: staged[0].touch())
            self.assertFalse(output.exists())
            self.assertNotIn("empty", cache.records)

    def test_subject_cache_cannot_be_used_by_two_writers(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "lock"
            with subject_lock(path):
                with self.assertRaisesRegex(RuntimeError, "Another process"):
                    with subject_lock(path):
                        self.fail("Lock unexpectedly acquired")
            with subject_lock(path):
                pass

    def test_absolute_and_relative_input_paths_reuse_the_same_stage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, output = root / "source", root / "result"
            source.write_text("input")
            cache = StageCache(root / "stages.json")
            action = lambda staged: staged[0].write_text("complete")
            self.assertTrue(cache.run("copy", [source], [output], action))
            relative = Path(os.path.relpath(source))
            self.assertFalse(cache.run("copy", [relative], [output], action))


if __name__ == "__main__":
    unittest.main()
