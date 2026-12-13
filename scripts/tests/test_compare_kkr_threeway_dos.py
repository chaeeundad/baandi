#!/usr/bin/env python3
"""Pure-stdlib unit tests for `scripts/compare_kkr_threeway_dos.py`."""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "compare_kkr_threeway_dos.py"
FIXTURES_DIR = REPO_ROOT / "docs" / "validation" / "kkr_cpa_threeway" / "fixtures"

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import compare_kkr_threeway_dos as cmp  # noqa: E402


def _load_fixture_config(name: str) -> dict:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


class TestCompareKkrThreewayDosPositive(unittest.TestCase):
    def test_01_pure_element_matched_h_exact_parity(self) -> None:
        cfg = _load_fixture_config("config_pure_matched_h.json")
        res = cmp.run_comparison(cfg, FIXTURES_DIR)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["comparison_mode"], "matched_h_fixed_zero")
        self.assertEqual(res["energy_shift_ha"], 0.0)
        self.assertTrue(res["fitted_energy_shift_forbidden"])
        pair = res["valence"]["pairwise"]["code_a_vs_code_b"]["total"]
        self.assertEqual(pair["l1_rel"], 0.0)
        self.assertEqual(pair["l2_rel"], 0.0)
        self.assertEqual(pair["linf_rel"], 0.0)
        self.assertAlmostEqual(pair["integrated_states_a"], pair["integrated_states_b"], places=12)
        self.assertGreater(pair["integrated_states_a"], 5.0)

    def test_02_binary_alloy_independent_scf_exact_parity(self) -> None:
        cfg = _load_fixture_config("config_binary_alloy_independent_scf.json")
        res = cmp.run_comparison(cfg, FIXTURES_DIR)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["comparison_mode"], "independent_scf_own_ef")
        self.assertTrue(res["is_cpa_alloy"])
        self.assertEqual(res["required_components"], ["Ni", "Cr"])

        val_pair = res["valence"]["pairwise"]["code_a_vs_code_b"]
        self.assertAlmostEqual(val_pair["total"]["l1_rel"], 0.0, places=14)
        self.assertAlmostEqual(val_pair["total"]["integrated_states_diff"], 0.0, places=12)
        for comp in ("Ni", "Cr"):
            self.assertAlmostEqual(val_pair["components"][comp]["l1_rel"], 0.0, places=14)
            self.assertAlmostEqual(val_pair["components"][comp]["integrated_states_diff"], 0.0, places=12)

        sc_pair = res["semicore_windows"]["cr_3p"]["pairwise"]["code_a_vs_code_b"]
        self.assertAlmostEqual(sc_pair["total"]["l1_rel"], 0.0, places=14)
        self.assertAlmostEqual(sc_pair["components"]["Cr"]["l1_rel"], 0.0, places=14)
        # Verify synthetic Cr 3p peak carries substantial integrated weight in semicore window
        self.assertGreater(sc_pair["components"]["Cr"]["integrated_states_a"], 2.5)

    def test_03_analytic_boxcar_and_lorentzian_closed_form_l1(self) -> None:
        # Boxcar: D_A = 2.0, D_B = 4.0 on [-0.50, +0.50] (width 1.0 Ha)
        # Exact: L1 = |4 - 2| / (0.5 * (2 + 4)) = 2/3, L2 = 2 / sqrt(10), Linf = 1/2
        cfg_box = _load_fixture_config("config_analytic_boxcar.json")
        res_box = cmp.run_comparison(cfg_box, FIXTURES_DIR)
        m_box = res_box["valence"]["pairwise"]["box_2_vs_box_4"]["total"]
        self.assertAlmostEqual(m_box["l1_rel"], 2.0 / 3.0, places=14)
        self.assertAlmostEqual(m_box["l1_pct"], 200.0 / 3.0, places=12)
        self.assertAlmostEqual(m_box["l2_rel"], 2.0 / math.sqrt(10.0), places=14)
        self.assertAlmostEqual(m_box["linf_rel"], 0.5, places=14)
        self.assertAlmostEqual(m_box["integrated_states_a"], 2.0, places=14)
        self.assertAlmostEqual(m_box["integrated_states_b"], 4.0, places=14)
        self.assertAlmostEqual(m_box["integrated_states_diff"], -2.0, places=14)

        # Lorentzian: amp_a = 2.0, amp_b = 3.0, e0 = -0.05, gamma = 0.08 on [-0.50, +0.50]
        # Exact L1 = |3 - 2| / (0.5 * (2 + 3)) = 1 / 2.5 = 0.40
        # Exact integral = (amp / pi) * (atan((0.50 - e0)/g) - atan((-0.50 - e0)/g))
        cfg_lor = _load_fixture_config("config_analytic_lorentzian.json")
        res_lor = cmp.run_comparison(cfg_lor, FIXTURES_DIR)
        m_lor = res_lor["valence"]["pairwise"]["lor_2_vs_lor_3"]["total"]
        self.assertAlmostEqual(m_lor["l1_rel"], 0.4, places=12)
        self.assertAlmostEqual(m_lor["l1_pct"], 40.0, places=10)
        exact_unit_int = (math.atan((0.50 - (-0.05)) / 0.08) - math.atan((-0.50 - (-0.05)) / 0.08)) / math.pi
        self.assertAlmostEqual(m_lor["integrated_states_a"], 2.0 * exact_unit_int, places=4)
        self.assertAlmostEqual(m_lor["integrated_states_b"], 3.0 * exact_unit_int, places=4)

    def test_04_semicore_cr3p_decoupled_from_valence(self) -> None:
        cfg = _load_fixture_config("config_binary_alloy_semicore_decoupled.json")
        res = cmp.run_comparison(cfg, FIXTURES_DIR)
        val_pair = res["valence"]["pairwise"]["code_a_vs_code_b_sc_perturbed"]
        sc_pair = res["semicore_windows"]["cr_3p"]["pairwise"]["code_a_vs_code_b_sc_perturbed"]

        # Perturbing ONLY Cr 3p semicore must leave valence L1 identically 0.0 (to machine precision)
        self.assertAlmostEqual(val_pair["total"]["l1_rel"], 0.0, places=14)
        self.assertAlmostEqual(val_pair["components"]["Ni"]["l1_rel"], 0.0, places=14)
        self.assertAlmostEqual(val_pair["components"]["Cr"]["l1_rel"], 0.0, places=14)

        # Semicore cr_3p window must register a large Cr and total L1 while Ni remains 0.0
        self.assertGreater(sc_pair["components"]["Cr"]["l1_pct"], 40.0)
        self.assertGreater(sc_pair["total"]["l1_pct"], 25.0)
        self.assertAlmostEqual(sc_pair["components"]["Ni"]["l1_rel"], 0.0, places=14)

    def test_05_distinct_modes_matched_h_vs_independent_scf(self) -> None:
        # Pure fixture: identical in absolute energy, distinct E_F (0.25 vs 0.29 Ha)
        cfg_pure_fixed = _load_fixture_config("config_pure_matched_h.json")
        res_fixed = cmp.run_comparison(cfg_pure_fixed, FIXTURES_DIR)
        self.assertEqual(res_fixed["valence"]["pairwise"]["code_a_vs_code_b"]["total"]["l1_rel"], 0.0)

        cfg_pure_ef = copy.deepcopy(cfg_pure_fixed)
        cfg_pure_ef["comparison_mode"] = "independent_scf_own_ef"
        cfg_pure_ef["valence_window_ha"] = [-1.00, 0.10]
        res_ef = cmp.run_comparison(cfg_pure_ef, FIXTURES_DIR)
        self.assertGreater(res_ef["valence"]["pairwise"]["code_a_vs_code_b"]["total"]["l1_pct"], 15.0)

        # Alloy fixture: identical on E - E_F, offset by 0.06 Ha in absolute energy
        cfg_alloy_ef = _load_fixture_config("config_binary_alloy_independent_scf.json")
        res_alloy_ef = cmp.run_comparison(cfg_alloy_ef, FIXTURES_DIR)
        self.assertAlmostEqual(res_alloy_ef["valence"]["pairwise"]["code_a_vs_code_b"]["total"]["l1_rel"], 0.0, places=14)

        cfg_alloy_fixed = copy.deepcopy(cfg_alloy_ef)
        cfg_alloy_fixed["comparison_mode"] = "matched_h_fixed_zero"
        cfg_alloy_fixed["valence_window_ha"] = [-0.60, 0.80]
        cfg_alloy_fixed.pop("semicore_windows_ha", None)
        cfg_alloy_fixed.pop("subwindows_ha", None)
        res_alloy_fixed = cmp.run_comparison(cfg_alloy_fixed, FIXTURES_DIR)
        self.assertGreater(res_alloy_fixed["valence"]["pairwise"]["code_a_vs_code_b"]["total"]["l1_pct"], 20.0)

    def test_06_cli_roundtrip_json_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "out.json"
            out_md = Path(tmp) / "out.md"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(SCRIPT_PATH),
                    "--config",
                    str(FIXTURES_DIR / "config_binary_alloy_semicore_decoupled.json"),
                    "--out-json",
                    str(out_json),
                    "--out-md",
                    str(out_md),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(parsed["status"], "ok")
            self.assertAlmostEqual(
                parsed["valence"]["pairwise"]["code_a_vs_code_b_sc_perturbed"]["total"]["l1_rel"],
                0.0,
                places=14,
            )
            self.assertEqual(parsed["integration_convention"], cmp.INTEGRATION_CONVENTION_SAMPLED)
            self.assertEqual(
                parsed["valence"]["pairwise"]["code_a_vs_code_b_sc_perturbed"]["total"]["integration_convention"],
                cmp.INTEGRATION_CONVENTION_SAMPLED,
            )
            md_text = out_md.read_text(encoding="utf-8")
            self.assertIn("Decoupled Semicore Windows", md_text)
            self.assertIn("sampled_knot_trapezoidal", md_text)
            self.assertIn("cr_3p", md_text)

    def test_07_crossing_segment_sampled_knot_vs_exact_piecewise_linear(self) -> None:
        """Crossing regression: E=[0,1], A=[1,2], B=[2,1] separates sampled-knot trapezoid from exact piecewise-linear."""
        e = [0.0, 1.0]
        a = [1.0, 2.0]
        b = [2.0, 1.0]

        sampled = cmp.compute_curve_metrics(e, a, e, b, 0.0, 1.0)
        self.assertEqual(sampled["integration_convention"], cmp.INTEGRATION_CONVENTION_SAMPLED)
        # Pointwise |A-B|=[1,1], (A-B)^2=[1,1] on [0,1]:
        # L1 = 1 / 1.5 = 2/3 = 66.6667%; L2 = 1 / sqrt(2.5) = sqrt(2/5) = 63.2456%.
        self.assertAlmostEqual(sampled["l1_pct"], 200.0 / 3.0, places=10)
        self.assertAlmostEqual(sampled["l2_pct"], 100.0 * math.sqrt(2.0 / 5.0), places=10)
        self.assertAlmostEqual(sampled["integrated_states_a"], 1.5, places=12)
        self.assertAlmostEqual(sampled["integrated_states_b"], 1.5, places=12)

        exact_pwl = cmp.compute_piecewise_linear_exact_metrics(e, a, e, b, 0.0, 1.0)
        self.assertEqual(exact_pwl["integration_convention"], cmp.INTEGRATION_CONVENTION_EXACT_PWL)
        # Analytical crossing at E=0.5: int |2E-1| dE = 0.5 -> L1 = 0.5 / 1.5 = 1/3 = 33.3333%;
        # int (2E-1)^2 dE = 1/3, int A(E)^2 dE = 7/3 -> L2 = 1/sqrt(7) = 37.7964%.
        self.assertAlmostEqual(exact_pwl["l1_pct"], 100.0 / 3.0, places=10)
        self.assertAlmostEqual(exact_pwl["l2_pct"], 100.0 / math.sqrt(7.0), places=10)
        self.assertAlmostEqual(exact_pwl["integrated_states_a"], 1.5, places=12)
        self.assertAlmostEqual(exact_pwl["integrated_states_b"], 1.5, places=12)


class TestCompareKkrThreewayDosNegativeControls(unittest.TestCase):
    def _assert_fails_closed(self, cfg: dict, expected_code: str, base_dir: Path = FIXTURES_DIR) -> None:
        with self.assertRaises(cmp.ComparatorError) as ctx:
            cmp.run_comparison(cfg, base_dir)
        self.assertEqual(ctx.exception.code, expected_code)

    def test_01_rejects_unconverged_scf(self) -> None:
        cfg = _load_fixture_config("config_binary_alloy_independent_scf.json")
        cfg["datasets"][1]["converged"] = False
        self._assert_fails_closed(cfg, "UNCONVERGED_SCF")

        cfg_missing = _load_fixture_config("config_binary_alloy_independent_scf.json")
        del cfg_missing["datasets"][0]["converged"]
        self._assert_fails_closed(cfg_missing, "UNCONVERGED_SCF")

    def test_02_rejects_cpa_dual_start_check_false(self) -> None:
        cfg = _load_fixture_config("config_binary_alloy_independent_scf.json")
        cfg["datasets"][0]["cpa_dual_start_check"] = False
        self._assert_fails_closed(cfg, "CPA_DUAL_START_CHECK_REQUIRED")

        cfg_missing = _load_fixture_config("config_binary_alloy_independent_scf.json")
        del cfg_missing["datasets"][1]["cpa_dual_start_check"]
        self._assert_fails_closed(cfg_missing, "CPA_DUAL_START_CHECK_REQUIRED")

    def test_03_rejects_mismatched_eta(self) -> None:
        cfg = _load_fixture_config("config_pure_matched_h.json")
        cfg["datasets"][1]["eta_ha"] = 0.010
        self._assert_fails_closed(cfg, "ETA_MISMATCH")

        # Also test header eta mismatch against config eta_ha
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            bad_csv = tdir / "bad_eta.csv"
            bad_csv.write_text(
                "# eta_ha=0.010\n# e_fermi_ha=0.0\nenergy_ha,total_dos_per_ha\n-0.5,1.0\n0.0,1.0\n0.5,1.0\n",
                encoding="utf-8",
            )
            good_csv = tdir / "good_eta.csv"
            good_csv.write_text(
                "# eta_ha=0.005\n# e_fermi_ha=0.0\nenergy_ha,total_dos_per_ha\n-0.5,1.0\n0.0,1.0\n0.5,1.0\n",
                encoding="utf-8",
            )
            cfg_hdr = {
                "comparison_mode": "matched_h_fixed_zero",
                "eta_ha": 0.005,
                "energy_shift_ha": 0.0,
                "is_cpa_alloy": False,
                "datasets": [
                    {"name": "a", "format": "generic_dos_csv", "path": "good_eta.csv", "eta_ha": 0.005, "converged": True},
                    {"name": "b", "format": "generic_dos_csv", "path": "bad_eta.csv", "eta_ha": 0.005, "converged": True},
                ],
            }
            self._assert_fails_closed(cfg_hdr, "HEADER_ETA_MISMATCH", base_dir=tdir)

    def test_04_rejects_nonzero_or_fitted_energy_shift(self) -> None:
        cfg = _load_fixture_config("config_pure_matched_h.json")
        cfg["energy_shift_ha"] = 0.001
        self._assert_fails_closed(cfg, "NONZERO_ENERGY_SHIFT_FORBIDDEN")

        cfg_fit = _load_fixture_config("config_pure_matched_h.json")
        cfg_fit["fit_energy_shift"] = True
        self._assert_fails_closed(cfg_fit, "ENERGY_SHIFT_FITTING_FORBIDDEN")

        # CLI negative controls must exit nonzero with structured JSON error
        for extra_args, exp_code in [
            (["--energy-shift-ha", "0.002"], "NONZERO_ENERGY_SHIFT_FORBIDDEN"),
            (["--fit-shift"], "ENERGY_SHIFT_FITTING_FORBIDDEN"),
        ]:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(SCRIPT_PATH),
                    "--config",
                    str(FIXTURES_DIR / "config_pure_matched_h.json"),
                    *extra_args,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            err_payload = json.loads(proc.stderr)
            self.assertEqual(err_payload["status"], "error")
            self.assertEqual(err_payload["error_code"], exp_code)

    def test_05_rejects_non_finite_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ok = tdir / "ok.csv"
            ok.write_text("# eta_ha=0.005\nenergy_ha,total_dos_per_ha\n-0.5,1.0\n0.0,1.0\n0.5,1.0\n", encoding="utf-8")
            bad = tdir / "nan.csv"
            bad.write_text("# eta_ha=0.005\nenergy_ha,total_dos_per_ha\n-0.5,1.0\n0.0,nan\n0.5,1.0\n", encoding="utf-8")
            cfg = {
                "comparison_mode": "matched_h_fixed_zero",
                "eta_ha": 0.005,
                "energy_shift_ha": 0.0,
                "is_cpa_alloy": False,
                "datasets": [
                    {"name": "a", "format": "generic_dos_csv", "path": "ok.csv", "eta_ha": 0.005, "converged": True},
                    {"name": "b", "format": "generic_dos_csv", "path": "nan.csv", "eta_ha": 0.005, "converged": True},
                ],
            }
            self._assert_fails_closed(cfg, "NON_FINITE_VALUE", base_dir=tdir)

    def test_06_rejects_missing_component_curve(self) -> None:
        cfg = _load_fixture_config("config_binary_alloy_independent_scf.json")
        cfg["required_components"] = ["Ni", "Cr", "Co"]
        self._assert_fails_closed(cfg, "MISSING_COMPONENT_CURVE")

    def test_07_rejects_mixed_or_unrecognized_mode(self) -> None:
        cfg_bad = _load_fixture_config("config_pure_matched_h.json")
        cfg_bad["comparison_mode"] = "fitted_hybrid_mode"
        self._assert_fails_closed(cfg_bad, "INVALID_COMPARISON_MODE")

        cfg_mix = _load_fixture_config("config_pure_matched_h.json")
        cfg_mix["datasets"][1]["mode"] = "independent_scf_own_ef"
        self._assert_fails_closed(cfg_mix, "MIXED_COMPARISON_MODE")

    def test_08_rejects_insufficient_overlap_and_semicore_valence_overlap(self) -> None:
        cfg_narrow = _load_fixture_config("config_pure_matched_h.json")
        cfg_narrow["valence_window_ha"] = [0.39, 0.50]
        self._assert_fails_closed(cfg_narrow, "INSUFFICIENT_OVERLAP")

        cfg_overlap = _load_fixture_config("config_binary_alloy_independent_scf.json")
        cfg_overlap["semicore_windows_ha"] = {"cr_3p": [-1.50, -0.80]}
        self._assert_fails_closed(cfg_overlap, "SEMICORE_VALENCE_OVERLAP")


class TestPublicSafeSharingSanitization(unittest.TestCase):
    def test_no_private_paths_hosts_or_disallowed_tokens(self) -> None:
        # Build token checks dynamically so this test file never stores literal sensitive strings.
        forbidden = [
            "/" + "Users" + "/",
            "/" + "Volumes" + "/",
            "/" + "home" + "/",
            "/" + "private" + "/tmp",
            "3.39." + "0.35",
            "ec2" + "-user",
            "h" + "200",
            "dev" + "08",
            "in" + "718",
            "han" + "yang",
            "kkr" + "_ref",
            ".p" + "em",
            "Senti" + "nel_",
        ]
        targets = [SCRIPT_PATH, Path(__file__).resolve(), *sorted(FIXTURES_DIR.rglob("*"))]
        files_checked = 0
        for p in targets:
            if not p.is_file():
                continue
            files_checked += 1
            text_lower = p.read_text(encoding="utf-8").lower()
            for tok in forbidden:
                self.assertNotIn(
                    tok.lower(),
                    text_lower,
                    msg=f"Disallowed public-sharing token found in {p.relative_to(REPO_ROOT)}",
                )
        self.assertGreaterEqual(files_checked, 16)


if __name__ == "__main__":
    unittest.main()
