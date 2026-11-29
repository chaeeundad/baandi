"""Self-checks of the R4C level-1 oracle scripts: python3 -I scripts/tests/test_crpa_oracle_scripts.py

- gto_slater: the s-shell F0 equals sqrt(2/pi)/s (1e-12); real Gaunt
  coefficients with Y_00 are delta_ab / sqrt(4 pi); the d tensor has the
  pair-swap and index-exchange symmetries of a real Coulomb tensor; UU = F0.
- single_pole_screening: the Sherman-Morrison closed form equals the dense
  Gauss-Jordan solve (1e-12) and screening lowers U (U < V).
"""
import importlib.util
import math
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "oracles" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class GtoSlater(unittest.TestCase):
    def test_s_shell_closed_form(self):
        g = load("gto_slater")
        for s in (0.4, 0.8, 1.3):
            f = g.slater(0, s, 0)
            exact = math.sqrt(2 / math.pi) / s
            self.assertLess(abs(f[0] - exact), 1e-12 * exact, (s, f[0], exact))

    def test_d_shell_tensor(self):
        g = load("gto_slater")
        f, u, rule, ys = g.tensor(2, 0.65)
        wts = [w for (_, _, w) in rule]
        for a in range(-2, 3):
            for b in range(-2, 3):
                ov = sum(w * x * y for w, x, y in zip(wts, ys[(2, a)], ys[(2, b)]))
                self.assertLess(abs(ov - (1.0 if a == b else 0.0)), 1e-14)
        n = 5
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    for l in range(n):
                        x = u[i][j][k][l]
                        self.assertLess(abs(x - u[k][l][i][j]), 1e-13)
                        self.assertLess(abs(x - u[j][i][k][l]), 1e-13)
        kan = g.kanamori(u)
        self.assertLess(abs(kan["UU"] - f[0]), 1e-13)
        # Full-shell identity of real d harmonics: U - U' = 2 J (Kanamori form).
        self.assertLess(abs(kan["U"] - kan["U_prime"] - 2 * kan["J"]), 1e-13)


class SinglePole(unittest.TestCase):
    def test_closed_form_equals_dense(self):
        m = load("single_pole_screening")
        for q in ([1 / 3, 0.0, -1 / 3], [0.0, 1 / 3, 0.0], [1 / 3, 1 / 3, 1 / 3]):
            r = m.model(7.0, 0.7, -0.6, q, 5.0, True)
            self.assertLess(abs(r["U"] - r["U_dense"]), 1e-12 * r["V"], (q, r))
            self.assertLessEqual(r["U"], r["V"])
            self.assertLess(r["a_xi_xi"], 0.0)


if __name__ == "__main__":
    unittest.main()
