import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

P = Path(__file__).resolve().parents[1] / "render_roadmap_progress.py"
SPEC = importlib.util.spec_from_file_location("roadmap", P)
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


class RoadmapTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.directory = Path(scratch.name)
        for category in M.CATEGORIES:
            self.write(category, "seed", "planned")

    def write(self, cat, title, state):
        stable_id = f"{cat}-{title}"
        p = self.directory / f"{stable_id}.json"
        p.write_text(json.dumps(dict(id=stable_id, category=cat, label=f"{title} & <tags>",
                                     status=state, evidence="https://github.com/chaeeundad/baandi/issues/103")))
        return p

    def test_two_independent_updates_retained(self):
        self.write("dft", "seed", "done")
        self.write("mixed-basis", "seed", "done")
        self.write("cli", "new", "active")
        records = M.load_records(self.directory)
        summary = M.counts(records)
        self.assertEqual(summary["dft"], (1, 0, 0))
        self.assertEqual(summary["mixed-basis"], (1, 0, 0))
        self.assertEqual(summary["cli"], (0, 1, 1))

    def test_retired_out_of_denominator(self):
        self.write("dft", "old", "retired")
        self.assertEqual(M.counts(M.load_records(self.directory))["dft"], (0, 0, 1))

    def test_removed_id_rejected(self):
        with patch.object(M.subprocess, "check_output", return_value=str(M.RECORDS / "dft-missing.json") + "\n"):
            with self.assertRaisesRegex(ValueError, "retired instead of removing"):
                M.prevent_removal("main", M.load_records(self.directory))

    def test_duplicate_file_or_field_rejected(self):
        p = self.write("dft", "seed", "done")
        another = self.directory / "dft-duplicate.json"
        another.write_bytes(p.read_bytes())
        with self.assertRaisesRegex(ValueError, "stable filename"):
            M.load_records(self.directory)
        another.unlink()
        p.write_text(p.read_text().replace('"status":', '"status": "done", "status":', 1))
        with self.assertRaisesRegex(ValueError, "duplicate JSON field"):
            M.load_records(self.directory)

    def test_svg_and_linked_snapshot(self):
        rec = M.load_records(self.directory)
        dest = self.directory / "generated"
        M.write_outputs(rec, dest, "abcdef0")
        for lang in M.LOCALES:
            ElementTree.parse(dest / f"progress-{lang}.svg")
        md = (dest / "ROADMAP-SNAPSHOT.md").read_text()
        self.assertIn("tree/abcdef0", md)
        self.assertIn("&lt;tags>", md)


if __name__ == "__main__":
    unittest.main()
