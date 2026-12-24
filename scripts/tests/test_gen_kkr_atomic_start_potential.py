#!/usr/bin/env python3
"""Pure-stdlib unit tests for `scripts/gen_kkr_atomic_start_potential.py`."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "gen_kkr_atomic_start_potential.py"

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import gen_kkr_atomic_start_potential as gen  # noqa: E402


def parse_baandi_hartree_csv(csv_text: str):
    """Mirror BAANDI `CommonMuffinTinPotential::from_csv_str` validation in Python."""
    headers = {}
    cols = None
    rows = []
    for raw in csv_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            if "=" in line[1:]:
                k, v = line[1:].split("=", 1)
                headers[k.strip().lower()] = v.strip()
            continue
        if cols is None:
            cols = [c.strip().lower() for c in line.split(",")]
            continue
        parts = [float(x.strip()) for x in line.split(",")]
        rows.append(parts)
    return headers, cols, rows


class TestGenKkrAtomicStartPotential(unittest.TestCase):
    def test_01_thomas_fermi_neutral_ws_solution_accuracy(self):
        # Verify exact Wigner-Seitz neutrality for light (Al Z=13), 3d (Cu Z=29), and 4d (Pd Z=46, Ag Z=47).
        cases = [
            (13.0, 2.9909205513),
            (29.0, 2.669686),
            (46.0, 2.968762),
            (47.0, 2.968762),
        ]
        for z_atom, r_ws in cases:
            b_scale, c_slope, chi_ws, residual, t_ode, chi_ode = gen.solve_neutral_ws_thomas_fermi(
                z_atom, r_ws
            )
            self.assertGreater(b_scale, 0.0)
            self.assertLess(c_slope, 0.0)
            self.assertGreater(c_slope, -1.588071022611375)
            self.assertGreater(chi_ws, 0.0)
            self.assertLess(chi_ws, 1.0)
            self.assertLess(residual, 1e-11, f"Z={z_atom} TF residual too large: {residual}")
            self.assertEqual(len(t_ode), len(chi_ode))
            self.assertAlmostEqual(chi_ode[0], 1.0, places=15)

    def test_02_ag_pd_fcc_a402_schema_cusp_neutrality_and_determinism(self):
        # fcc Ag50Pd50 at a = 7.5967 Bohr -> R_WS = (3 * (a^3 / 4) / (4*pi))^(1/3)
        a_bohr = 7.5967
        r_ws = ((3.0 * (a_bohr ** 3) / 4.0) / (4.0 * math.pi)) ** (1.0 / 3.0)
        self.assertAlmostEqual(r_ws, 2.968762, places=5)

        for z_atom, sym in [(47.0, "Ag"), (46.0, "Pd")]:
            pot1, core1, rec1 = gen.generate_atomic_start_potential(
                z_atom=z_atom,
                r_ws_bohr=r_ws,
                r_min_bohr=1e-5,
                n_points=501,
                core_electrons=36.0,
            )
            pot2, core2, rec2 = gen.generate_atomic_start_potential(
                z_atom=z_atom,
                r_ws_bohr=r_ws,
                r_min_bohr=1e-5,
                n_points=501,
                core_electrons=36.0,
            )
            # Bit-for-bit deterministic output across repeated calls.
            self.assertEqual(pot1, pot2)
            self.assertEqual(core1, core2)
            self.assertEqual(rec1, rec2)
            self.assertEqual(rec1["provenance_tag"], gen.PROVENANCE_TAG)
            self.assertEqual(rec1["symbol"], sym)
            self.assertTrue(rec1["common_muffin_tin_checks_passed"])
            self.assertLess(rec1["neutrality_error"], 1e-11)
            self.assertLess(rec1["cusp_error_ha_bohr"], 1e-4)
            self.assertAlmostEqual(rec1["core_integrated_electrons"], 36.0, places=10)

            headers, cols, rows = parse_baandi_hartree_csv(pot1)
            self.assertEqual(headers["unit"], "hartree")
            self.assertEqual(headers["provenance"], gen.PROVENANCE_TAG)
            self.assertEqual(float(headers["z_atom"]), z_atom)
            self.assertAlmostEqual(float(headers["r_mt_bohr"]), r_ws, places=12)
            self.assertEqual(float(headers["v_mtz_ha"]), 0.0)
            self.assertEqual(cols, ["r_bohr", "v_total_ha", "r_times_v_ha"])
            self.assertEqual(len(rows), 501)
            self.assertAlmostEqual(rows[0][0], 1e-5, places=15)
            self.assertAlmostEqual(rows[-1][0], r_ws, places=12)
            self.assertEqual(rows[-1][1], 0.0)
            self.assertEqual(rows[-1][2], 0.0)

            # Strictly increasing r_bohr and consistent r * v == rv.
            for idx, (r, v, rv) in enumerate(rows):
                if idx > 0:
                    self.assertGreater(r, rows[idx - 1][0])
                self.assertLess(abs(r * v - rv), 1e-12 * (abs(rv) + 1.0))
                if idx < len(rows) - 1:
                    self.assertLess(v, 0.0, f"{sym} attractive ASA start potential expected < 0 inside R_WS")

            # Core seed CSV aligns identically on r_bohr and stays strictly non-negative.
            assert core1 is not None
            _, core_cols, core_rows = parse_baandi_hartree_csv(core1)
            self.assertEqual(core_cols, ["r_bohr", "n_core"])
            self.assertEqual(len(core_rows), len(rows))
            for (rc, nc), (rp, _, _) in zip(core_rows, rows):
                self.assertAlmostEqual(rc, rp, places=15)
                self.assertGreaterEqual(nc, 0.0)
            self.assertEqual(core_rows[-1][1], 0.0)

    def test_03_cli_end_to_end_and_fail_closed_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            pot_out = td / "ag_start.csv"
            core_out = td / "ag_core.csv"
            rec_out = td / "ag_receipt.json"

            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-I",
                    str(SCRIPT_PATH),
                    "--z-atom",
                    "47",
                    "--fcc-a-bohr",
                    "7.5967",
                    "--n-points",
                    "501",
                    "--core-electrons",
                    "36",
                    "--output-csv",
                    str(pot_out),
                    "--core-density-out",
                    str(core_out),
                    "--receipt-out",
                    str(rec_out),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}")
            self.assertTrue(pot_out.is_file())
            self.assertTrue(core_out.is_file())
            self.assertTrue(rec_out.is_file())

            rec = json.loads(rec_out.read_text(encoding="utf-8"))
            self.assertEqual(rec["fcc_a_bohr"], 7.5967)
            self.assertAlmostEqual(
                rec["r_ws_bohr"], gen.r_ws_from_fcc_a_bohr(7.5967), places=15
            )
            self.assertEqual(
                rec["potential_csv_sha256"],
                hashlib.sha256(pot_out.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                rec["core_density_csv_sha256"],
                hashlib.sha256(core_out.read_bytes()).hexdigest(),
            )
            self.assertEqual(rec["provenance_tag"], gen.PROVENANCE_TAG)

            # Fail closed on non-integer Z, mismatched core flags, or invalid R_WS (writes 0 files).
            bad_out = td / "bad_pot.csv"
            for bad_args in [
                ["--z-atom", "47.5", "--r-ws-bohr", "2.968762", "--output-csv", str(bad_out)],
                ["--z-atom", "47", "--r-ws-bohr", "-1.0", "--output-csv", str(bad_out)],
                [
                    "--z-atom",
                    "47",
                    "--r-ws-bohr",
                    "2.968762",
                    "--core-electrons",
                    "36",
                    "--output-csv",
                    str(bad_out),
                ],
                [
                    "--z-atom",
                    "47",
                    "--r-ws-bohr",
                    "2.968762",
                    "--core-electrons",
                    "60",
                    "--core-density-out",
                    str(td / "bad_core.csv"),
                    "--output-csv",
                    str(bad_out),
                ],
            ]:
                p_bad = subprocess.run(
                    [sys.executable, "-B", "-I", str(SCRIPT_PATH)] + bad_args,
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(p_bad.returncode, 0, f"expected fail-closed for {bad_args}")
                self.assertFalse(bad_out.exists(), f"failed run must not write {bad_out}")


if __name__ == "__main__":
    unittest.main()
