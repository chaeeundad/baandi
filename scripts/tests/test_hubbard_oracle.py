"""Self-checks of the DFTU-1 matrix oracle: python3 -I scripts/tests/test_hubbard_oracle.py

- closed forms: a diagonal block diag(0, 0.25, 0.5, 1) has
  E = (U/2)(0.25*0.75 + 0.5*0.5) per spin, the potential is U(1/2 - n_mm) on
  the diagonal, and an integer (projector) occupation has E = 0;
- the exact expansion E(n + D) = E(n) + Tr[V(n) D] + R_U(n, n + D);
- the unpolarized multiplicity (one block counted twice);
- the committed BAANDI fixture agrees with the oracle within 1e-12.
"""
import importlib.util
import json
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]


def load():
    spec = importlib.util.spec_from_file_location("hubbard_matrix", ROOT / "scripts" / "oracles" / "hubbard_matrix.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def diag_block(values):
    d = len(values)
    return [complex(values[i]) if i == j else 0j for i in range(d) for j in range(d)]


class ClosedForms(unittest.TestCase):
    def test_diagonal_energy_and_potential(self):
        h = load()
        sites = [{"l": 0, "u_eff_ha": 0.2}, {"l": 1, "u_eff_ha": 0.1}]
        n = [[diag_block([0.25]), diag_block([0.0, 0.5, 1.0])]]
        e = h.energy(2, sites, n)
        self.assertAlmostEqual(e, 0.1 * 0.25 * 0.75 + 0.05 * 0.25, places=15)
        v = h.potential(sites, n)
        self.assertAlmostEqual(v[0][1][0].real, 0.1 * 0.5, places=15)
        self.assertAlmostEqual(v[0][1][4].real, 0.0, places=15)
        self.assertAlmostEqual(v[0][1][8].real, -0.05, places=15)
        # Unpolarized storage counts the block twice.
        self.assertAlmostEqual(h.energy(1, sites, n), 2 * e, places=15)
        # Integer occupations: E = 0.
        self.assertEqual(h.energy(2, sites, [[diag_block([1.0]), diag_block([0.0, 1.0, 1.0])]]), 0.0)

    def test_exact_expansion(self):
        h = load()
        sites = [{"l": 1, "u_eff_ha": 0.3}]
        n = [[[0.4, 0.1 + 0.2j, 0.05, 0.1 - 0.2j, 0.6, -0.1j, 0.05, 0.1j, 0.2]]]
        dlt = [[[0.01, 0.02 - 0.01j, 0.0, 0.02 + 0.01j, -0.03, 0.015, 0.0, 0.015, 0.02]]]
        moved = [[[a + b for a, b in zip(n[0][0], dlt[0][0])]]]
        v = h.potential(sites, n)
        lhs = h.energy(1, sites, moved)
        rhs = h.energy(1, sites, n) + h.trace_product(1, sites, v, dlt) + h.remainder(1, sites, n, moved)
        self.assertLess(abs(lhs - rhs), 1e-15)


class Fixture(unittest.TestCase):
    def test_baandi_fixture_within_cap(self):
        h = load()
        fixture = json.loads((ROOT / "tests" / "reference" / "hubbard" / "oracle_fixture.json").read_text())
        self.assertGreaterEqual(len(fixture["cases"]), 5)
        worst = h.check(fixture)
        self.assertEqual(
            set(worst),
            {"n_out", "energy_in_ha", "energy_out_ha", "potential_in", "potential_out",
             "trace_v_in_n_out_ha", "remainder_ha", "u_derivative_out"},
        )
        for key, value in worst.items():
            self.assertLessEqual(value, h.CAP, key)


if __name__ == "__main__":
    unittest.main()
