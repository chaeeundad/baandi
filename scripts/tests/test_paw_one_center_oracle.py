"""Self-checks of the USPP-S3 PAW one-centre oracle:
python3 -I scripts/tests/test_paw_one_center_oracle.py

- real harmonics are orthonormal (l <= 4) on a product rule (1e-13);
- Gaunt coefficients obey the selection rules and G(00, lm; LM) =
  delta / sqrt(4 pi) (1e-13);
- PW92 at equal spins equals the unpolarized value, and the spin potentials
  equal central differences of the energy density (1e-8 relative);
- the radial Poisson energy of a Gaussian multipole equals its closed form
  (1e-12);
- the oracle's D_ij equals a central difference of its own one-centre energy
  (coarse grids, 1e-7 relative: both sides of the oracle converge to the same
  continuum derivative).
"""
import importlib.util
import math
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]


def load():
    spec = importlib.util.spec_from_file_location(
        "paw_one_center", ROOT / "scripts" / "oracles" / "paw_one_center.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Harmonics(unittest.TestCase):
    def test_orthonormal(self):
        o = load()
        grid = o.product_grid(10, 20)
        lms = [(l, m) for l in range(5) for m in range(-l, l + 1)]
        ys = [[o.real_ylm(l, m, u) for (l, m) in lms] for u, _ in grid]
        for a in range(len(lms)):
            for b in range(len(lms)):
                s = sum(4 * math.pi * w * y[a] * y[b] for (_, w), y in zip(grid, ys))
                self.assertLess(abs(s - (1.0 if a == b else 0.0)), 1e-13, (lms[a], lms[b]))

    def test_gaunt_rules(self):
        o = load()
        g = o.gaunt_table(2, 4)
        for (l1, m1, l2, m2, big_l, big_m), v in g.items():
            self.assertTrue(abs(l1 - l2) <= big_l <= l1 + l2)
            self.assertEqual((l1 + l2 + big_l) % 2, 0)
            if l1 == 0:
                expect = 1.0 / math.sqrt(4 * math.pi) if (l2, m2) == (big_l, big_m) else 0.0
                self.assertLess(abs(v - expect), 1e-13)


class Xc(unittest.TestCase):
    def test_pw92_spin_consistency(self):
        o = load()
        for n in (1e-3, 0.05, 0.7, 12.0):
            e_u, v_u = o.xc_point("lda_pw", [n])
            e_p, v_p = o.xc_point("lda_pw", [0.5 * n, 0.5 * n])
            self.assertLess(abs(e_u - e_p), 1e-15 * max(1.0, abs(e_u)))
            self.assertLess(abs(v_u[0] - v_p[0]), 1e-13 * max(1.0, abs(v_u[0])))
        for nu, nd in ((0.3, 0.1), (2.0, 0.5), (0.02, 0.019)):
            _, v = o.xc_point("lda_pw", [nu, nd])
            for s in range(2):
                h = 1e-5 * (nu if s == 0 else nd)
                up = [nu, nd]
                dn = [nu, nd]
                up[s] += h
                dn[s] -= h
                fd = (o.xc_point("lda_pw", up)[0] - o.xc_point("lda_pw", dn)[0]) / (2 * h)
                self.assertLess(abs(fd - v[s]), 1e-8 * abs(v[s]), (nu, nd, s, fd, v[s]))

    def test_pz81_potential(self):
        o = load()
        for n in (1e-3, 0.05, 0.7, 12.0):
            _, v = o.xc_point("lda_pz", [n])
            h = 1e-5 * n
            fd = (o.xc_point("lda_pz", [n + h])[0] - o.xc_point("lda_pz", [n - h])[0]) / (2 * h)
            self.assertLess(abs(fd - v[0]), 1e-8 * abs(v[0]))


class OneCentre(unittest.TestCase):
    def test_derivative_matches_own_energy(self):
        o = load()
        oracle = o.Oracle(panels=6, order=8, n_theta=6, n_phi=12)
        nb = oracle.nb
        rho = o.rho_matrix(1), o.rho_matrix(2)
        direction = [
            [0.05 * (math.cos(0.3 + 0.9 * i + 0.4 * j) + math.cos(0.3 + 0.9 * j + 0.4 * i)) for j in range(nb)]
            for i in range(nb)
        ]
        res = oracle.run("lda_pw", list(rho))
        analytic = sum(
            (res["d_hartree"][i * nb + j] + res["d_xc_per_spin"][0][i * nb + j]) * direction[i][j]
            for i in range(nb)
            for j in range(nb)
        )

        def energy(t):
            up = [[rho[0][i][j] + t * direction[i][j] for j in range(nb)] for i in range(nb)]
            return oracle.run("lda_pw", [up, rho[1]])["total_ha"]

        h = 1e-3
        fd = (energy(h) - energy(-h)) / (2 * h)
        self.assertLess(abs(fd - analytic), 1e-7 * abs(analytic), (fd, analytic))


class Poisson(unittest.TestCase):
    def test_gaussian_multipole_energy(self):
        # E_L of n = r^L exp(-a r^2) Y_LM with the oracle's panel scheme and a
        # sphere large enough for the tail to vanish.
        o = load()
        a = 1.5
        gl = o.gauss_legendre(16)
        edges = [12.0 * k / 24 for k in range(25)]
        for big_l in (0, 2, 4):
            fn = lambda t: t ** big_l * math.exp(-a * t * t)
            energy = 0.0
            for p in range(24):
                for r, w in o.panel_rule(edges[p], edges[p + 1], gl):
                    inner = sum(
                        sum(ww * t ** (big_l + 2) * fn(t) for t, ww in o.panel_rule(edges[q], edges[q + 1], gl))
                        for q in range(p)
                    ) + sum(ww * t ** (big_l + 2) * fn(t) for t, ww in o.panel_rule(edges[p], r, gl))
                    energy += w * r ** (1 - big_l) * fn(r) * inner
            energy *= 4 * math.pi / (2 * big_l + 1)
            exact = (
                4 * math.pi / (2 * big_l + 1)
                * math.gamma(big_l + 1.5) / (4 * a * (2 * a) ** (big_l + 1.5))
            )
            self.assertLess(abs(energy - exact), 1e-12, (big_l, energy, exact))


if __name__ == "__main__":
    unittest.main()
