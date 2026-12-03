import copy
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("paw_analysis", Path(__file__).with_name("analyze.py"))
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


def pair(cut, error_mev=0):
    base = {"case": "synthetic", "family": "nc", "state": "unpolarized",
            "natoms": 2, "ecutwfc_ry": cut, "exit_code": 0, "converged": True,
            "energy_ry": -2 + error_mev * 2 / (a.RY_EV * 1000), "pressure_kbar": 0,
            "forces_ry_bohr": [[0., 0., 0.], [0., 0., 0.]]}
    return {g: dict(copy.deepcopy(base), geometry_sha256=g) for g in ("equilibrium", "displaced")}


class AnalysisTests(unittest.TestCase):
    def test_nonmonotone_crossing_does_not_qualify(self):
        result = a.select_cutoff([pair(20, .5), pair(30, 2), pair(40, .2)], pair(80), pair(100))
        self.assertEqual(result["ecutwfc_ry"], 40)

    def test_reference_must_be_confirmed(self):
        self.assertEqual(a.select_cutoff([pair(20)], pair(80, 2), pair(100))["status"],
                         "reference_unconverged")

    def test_force_and_pressure_are_required(self):
        for key, value in (("pressure_kbar", 2), ("forces_ry_bohr", [[.001, 0, 0], [0, 0, 0]])):
            point = pair(30)
            point["displaced"][key] = value
            self.assertEqual(a.select_cutoff([point], pair(80), pair(100))["status"],
                             "cutoff_unconverged")

    def test_invalid_results_fail_closed(self):
        for key, value in (("energy_ry", float("nan")),
                           ("forces_ry_bohr", []), ("natoms", 0), ("family", "paw")):
            point = pair(30)
            point["equilibrium"][key] = value
            with self.assertRaises(ValueError):
                a.select_cutoff([point], pair(80), pair(100))

    def test_failed_scf_points_break_only_their_cutoff_tail(self):
        for geometry in ("equilibrium", "displaced"):
            for key, value in (("exit_code", 124), ("converged", False)):
                with self.subTest(geometry=geometry, key=key):
                    low, middle, high = pair(20), pair(60), pair(80)
                    low[geometry][key] = value
                    low[geometry].pop("energy_ry")  # Failed runs may lack observables.
                    result = a.select_cutoff([high, low, middle], pair(120), pair(160))
                    self.assertEqual(result["ecutwfc_ry"], 60)
                    self.assertEqual(result["candidate_pass"], [False, True, True])
                    high[geometry][key] = value
                    result = a.select_cutoff([low, middle, high], pair(120), pair(160))
                    self.assertEqual(result["status"], "cutoff_unconverged")
                    self.assertIsNone(result["ecutwfc_ry"])

    def test_failed_reference_or_confirmation_cannot_qualify(self):
        for index in (0, 1):
            refs = [pair(120), pair(160)]
            refs[index]["displaced"].update(exit_code=1, converged=False)
            self.assertEqual(a.select_cutoff([pair(60), pair(80)], *refs)["status"],
                             "reference_unconverged")

    def test_energy_is_per_atom_and_force_units(self):
        p, ref = pair(30, .5)["equilibrium"], pair(80)["equilibrium"]
        p["forces_ry_bohr"][0][0] = .5 * a.BOHR_ANGSTROM / (a.RY_EV * 1000)
        d = a.differences(p, ref)
        self.assertAlmostEqual(d["energy_mev_atom"], .5)
        self.assertAlmostEqual(d["force_mev_angstrom"], .5)

    def test_pre_registered_flag(self):
        self.assertTrue(a.paw_bound(8, {"nc": 10, "paw": 5, "uspp": 6}))
        self.assertFalse(a.paw_bound(10, {"nc": 10, "paw": 5, "uspp": 6}))
        self.assertFalse(a.paw_bound(4, {"nc": 10, "paw": 5, "uspp": 6}))
        with self.assertRaises(ValueError):
            a.paw_bound(8, {"nc": 10, "paw": 5})

    def test_timing_requires_matching_qualified_samples(self):
        rows = [{"model": "mpi8", "exit_code": 0, "converged": True,
                 "accuracy_qualified": True, "wall_s": x} for x in (9, 10, 30)]
        self.assertEqual(a.timing_median(rows, "mpi8")["median_s"], 10)
        with self.assertRaises(ValueError):
            a.timing_median(rows, "one_core")
        rows[0]["exit_code"] = 124
        with self.assertRaises(ValueError):
            a.timing_median(rows, "mpi8")

    def test_eos_fit_and_family_volume_gate(self):
        from acwf_common import bm_energy
        samples = []
        for scale in (.94, .97, 1, 1.03, 1.06):
            row = pair(80)["equilibrium"]
            row.update(volume_angstrom3=20*scale, energy_ry=bm_energy(20*scale, -2, 20, .1, 4),
                       kgrid=[6, 6, 6], cutoff_qualified=True, displaced=False)
            samples.append(row)
        fit = a.eos_fit(samples)
        self.assertAlmostEqual(fit["V0"], 20, places=8)
        self.assertAlmostEqual(fit["B0"], .1, places=8)
        self.assertFalse(a.eos_family_check({"nc": {"V0": 20}, "paw": {"V0": 20.3}})[0]["within_one_percent"])
        samples[0]["cutoff_qualified"] = False
        with self.assertRaises(ValueError):
            a.eos_fit(samples)


if __name__ == "__main__":
    unittest.main()
