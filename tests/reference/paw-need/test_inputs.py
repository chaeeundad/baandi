import importlib.util
import json
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("paw_inputs", HERE / "make_inputs.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class InputTests(unittest.TestCase):
    def setUp(self):
        self.cases = json.loads((HERE / "cases.json").read_text())["cases"]

    def potentials(self, case):
        return {el: {"path": "/external/" + el + ".upf", "z_valence": 8,
                     "sha256": "synthetic-test-only"} for el, *_ in case["atoms"]}

    def test_all_cells_and_volume_scaling(self):
        for case in self.cases:
            rows, _ = m.geometry(case)
            scaled, _ = m.geometry(case, 1.06)
            self.assertGreater(m.ac.cell_volume(rows), 0)
            self.assertAlmostEqual(m.ac.cell_volume(scaled) / m.ac.cell_volume(rows), 1.06)

    def test_displacement_is_cartesian_and_not_translation(self):
        for case in self.cases:
            rows, base = m.geometry(case)
            _, displaced = m.geometry(case, displaced=True)
            df = [x-y for x, y in zip(displaced[0][1:], base[0][1:])]
            cart = [sum(df[i] * rows[i][j] for i in range(3)) for j in range(3)]
            for actual, expected in zip(cart, [.01, 0, 0]):
                self.assertAlmostEqual(actual, expected)
            self.assertEqual(displaced[1:], base[1:])

    def test_missing_element_is_not_replaced(self):
        with self.assertRaisesRegex(ValueError, "Ce"):
            m.render(self.cases[-1], {"O": {}}, 80, "nc")

    def test_afm_pair_uses_opposite_site_seeds_without_hubbard_u(self):
        case = next(c for c in self.cases if c["id"] == "nio")
        qe, baandi, meta = m.render(case, self.potentials(case), 80, "nc")
        self.assertIn("Ni1", qe)
        self.assertIn("Ni2", qe)
        self.assertIn("starting_magnetization(1)=0.25", qe)
        self.assertIn("starting_magnetization(2)=-0.25", qe)
        self.assertIn('starting_magnetization={Ni1=0.25, Ni2=-0.25, O=0}', baandi)
        self.assertNotIn("initial_moment_seed", baandi)
        for label in ("Ni1", "Ni2"):
            self.assertIn(label + '={path="/external/Ni.upf", element="Ni"}', baandi)
        self.assertIn('Ni1 0 0 0', baandi)
        self.assertIn('Ni2 0.5 0.5 0.5', baandi)
        self.assertIn('functional="pbe"', baandi)
        self.assertNotIn("hubbard", baandi)
        self.assertNotIn("HUBBARD", qe)
        self.assertNotIn("lda_plus_u", qe)
        self.assertIsNone(meta["baandi_unavailable"])
        self.assertIn("#59", meta["baandi_requires"])
        self.assertIn("pending", meta["magnetic_state_qualification"])
        self.assertFalse(meta["timing_eligible"])

    def test_density_cutoff_and_no_paw_baandi(self):
        case = self.cases[0]
        _, baandi, meta = m.render(case, self.potentials(case), 40, "paw")
        self.assertEqual(meta["ecutrho_ry"], 320)
        self.assertIsNone(baandi)
        qe, baandi, meta = m.render(case, self.potentials(case), 40, "nc")
        self.assertEqual(meta["ecutrho_ry"], 160)
        self.assertIn('smearing_ha=0.00225', baandi)
        self.assertIn("degauss=0.0045", qe)
        self.assertFalse(meta["timing_eligible"])

    def test_timing_does_not_charge_qe_only_derivatives(self):
        case = self.cases[0]
        qe, _, meta = m.render(case, self.potentials(case), 40, "nc", timing=True)
        self.assertIn("tprnfor=.false., tstress=.false.", qe)
        self.assertFalse(meta["derivatives_requested"])


if __name__ == "__main__":
    unittest.main()
