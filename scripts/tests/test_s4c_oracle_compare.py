"""Checks of the USPP-S4c oracle comparison validator.

Run: python3 -I scripts/tests/test_s4c_oracle_compare.py

The tests use only the stored summary.json of
tests/reference/uspp-paw/s4c-oracles-2026-12-08 (no SCF run). Each failure
case corrupts one field of a copy and expects validate() to name it and the
command line to exit nonzero.
"""
import copy
import importlib.util
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
RECORD = ROOT / "tests" / "reference" / "uspp-paw" / "s4c-oracles-2026-12-08"
TOOL = RECORD / "tools" / "compare.py"

spec = importlib.util.spec_from_file_location("s4c_compare", TOOL)
CMP = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CMP)

SUMMARY = json.loads((RECORD / "summary.json").read_text())


def run_cli(summary):
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "summary.json"
        p.write_text(json.dumps(summary))
        return subprocess.run([sys.executable, "-I", str(TOOL), "--check", str(p)],
                              capture_output=True, text=True)


def find(summary, case, geom):
    return next(r for r in summary["runs"] if r["case"] == case and r["geom"] == geom)


class StoredSummary(unittest.TestCase):
    def test_stored_summary_passes(self):
        self.assertEqual(CMP.validate(SUMMARY), [])
        self.assertEqual(len(SUMMARY["runs"]), 16)
        res = run_cli(SUMMARY)
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_expected_gates_are_the_preregistered_ones(self):
        self.assertEqual(CMP.GATE_F, 1e-4)
        self.assertEqual(CMP.GATE_S, 1e-5)


class Failures(unittest.TestCase):
    def assert_fails(self, s, needle):
        errs = CMP.validate(s)
        self.assertTrue(any(needle in e for e in errs), errs)
        res = run_cli(s)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn(needle, res.stderr)

    def test_missing_force_row(self):
        s = copy.deepcopy(SUMMARY)
        find(s, "uspp-gan", "ds")["baandi"]["forces_ha_bohr"].pop()
        self.assert_fails(s, "uspp-gan/ds baandi.forces_ha_bohr: expected 4 rows, got 3")

    def test_stress_over_gate(self):
        s = copy.deepcopy(SUMMARY)
        find(s, "paw-mgo", "d")["baandi"]["stress_ha_bohr3"][1][2] += 2e-5
        self.assert_fails(s, "paw-mgo/d: stress difference")

    def test_verification_false(self):
        s = copy.deepcopy(SUMMARY)
        find(s, "uspp-fe", "d")["baandi"]["verification_passed"] = False
        self.assert_fails(s, "uspp-fe/d: BAANDI verification_passed = False")

    def test_grid_mismatch(self):
        s = copy.deepcopy(SUMMARY)
        g = find(s, "paw-si", "ds")["baandi"]["dense_grid"]
        g[0] += 1
        self.assert_fails(s, "paw-si/ds: dense grid mismatch")


if __name__ == "__main__":
    unittest.main(verbosity=2)
