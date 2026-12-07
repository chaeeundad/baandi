"""Self-checks of the USPP-S1 oracles: python3 -I scripts/tests/test_uspp_paw_oracles.py

check_bessel_gaunt.py:
- j_0, j_1, j_2 against their closed forms; small-x leading power;
- Y_lm addition theorem sum_m Y_lm^2 = (2l+1)/(4 pi) and the BAANDI phase
  (Y_11 > 0 along +x, Y_1-1 > 0 along +y);
- Wigner-3j Gaunt coefficients against direct Gauss-Legendre x trapezoid
  quadrature of the oracle's own harmonics, and G(lm, 00; lm) = 1/sqrt(4 pi);
parse_uspp_paw_upf.py:
- a tiny synthetic q_with_l = "F" file (nqf = 2): Ry -> Ha, inner polynomial
  replacement, monopole integral, Simpson rule on a polynomial;
- GIPAW flags ignored and recorded; named rejections (version, has_so, units),
  a truncated UPF v1 header and an invalid class combination.
Synthetic data only.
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


BG = load("check_bessel_gaunt")
UPF = load("parse_uspp_paw_upf")


class Bessel(unittest.TestCase):
    def test_closed_forms(self):
        for x in (0.3, 1.0, 2.5, 7.0, 19.0, 55.5, 150.25):
            s, c = math.sin(x), math.cos(x)
            self.assertLess(abs(BG.bessel(0, x) - s / x), 1e-15)
            self.assertLess(abs(BG.bessel(1, x) - (s / x ** 2 - c / x)), 1e-15)
            self.assertLess(abs(BG.bessel(2, x) - ((3 / x ** 2 - 1) * s / x - 3 * c / x ** 2)), 1e-14)

    def test_small_argument(self):
        for l in range(8):
            x = 1e-6
            lead = x ** l / math.prod(range(1, 2 * l + 2, 2))
            self.assertLess(abs(BG.bessel(l, x) / lead - 1.0), 1e-11)
        self.assertEqual(BG.bessel(0, 0.0), 1.0)
        self.assertEqual(BG.bessel(3, 0.0), 0.0)


class Harmonics(unittest.TestCase):
    def test_addition_theorem_and_phase(self):
        for d in BG.directions()[:20]:
            for l in range(7):
                total = sum(BG.ylm(l, m, d) ** 2 for m in range(-l, l + 1))
                self.assertLess(abs(total - (2 * l + 1) / (4 * math.pi)), 1e-14)
        self.assertGreater(BG.ylm(1, 1, (1.0, 0.0, 0.0)), 0.0)
        self.assertGreater(BG.ylm(1, -1, (0.0, 1.0, 0.0)), 0.0)
        self.assertGreater(BG.ylm(1, 0, (0.0, 0.0, 1.0)), 0.0)


def gauss_legendre(n):
    out = []
    for i in range(n):
        x = math.cos(math.pi * (i + 0.75) / (n + 0.5))
        for _ in range(100):
            p0, p1 = 1.0, x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = n * (x * p1 - p0) / (x * x - 1)
            dx = p1 / dp
            x -= dx
            if abs(dx) < 1e-16:
                break
        out.append((x, 2 / ((1 - x * x) * dp * dp)))
    return out


class Gaunt(unittest.TestCase):
    def test_wigner_route_matches_quadrature(self):
        nodes = gauss_legendre(10)
        nphi = 16
        cases = [(1, 1, 1, 1, 2, 2), (2, -1, 1, 0, 3, -1), (3, 2, 3, -2, 6, -4),
                 (2, 0, 2, 0, 4, 0), (3, -3, 2, 1, 5, -2), (1, -1, 2, -2, 1, 1)]
        for l1, m1, l2, m2, l3, m3 in cases:
            total = 0.0
            for z, w in nodes:
                s = math.sqrt(1 - z * z)
                for k in range(nphi):
                    phi = 2 * math.pi * k / nphi
                    d = (s * math.cos(phi), s * math.sin(phi), z)
                    total += w * 2 * math.pi / nphi * BG.ylm(l1, m1, d) * BG.ylm(l2, m2, d) * BG.ylm(l3, m3, d)
            self.assertLess(abs(total - BG.real_gaunt(l1, m1, l2, m2, l3, m3)), 1e-14, (l1, m1, l2, m2, l3, m3))

    def test_monopole_and_selection(self):
        y00 = 1 / math.sqrt(4 * math.pi)
        for l in range(4):
            for m in range(-l, l + 1):
                self.assertLess(abs(BG.real_gaunt(l, m, 0, 0, l, m) - y00), 1e-15)
        self.assertEqual(BG.real_gaunt(1, 0, 1, 0, 1, 0), 0.0)  # odd l1 + l2 + L
        self.assertEqual(BG.real_gaunt(1, 0, 1, 0, 3, 0), 0.0)  # triangle


def tiny_upf(extra_header="", local_units=""):
    n = 41
    h = 0.05
    r = [i * h for i in range(n)]
    arr = lambda v: " ".join(repr(x) for x in v)
    # Q(r) = r^2 (1 - r^2)^2 for r < 1: monopole 1/3 - 2/5 + 1/7 = 8/105.
    q = [x * x * (1 - x * x) ** 2 if x < 1 else 0.0 for x in r]
    # Inner replacement for L = 0 below r_inner = 0.5 with c = (1, -2, 1) is the
    # same function; nqf = 3.
    coef = [1.0, -2.0, 1.0]
    return f"""<UPF version="2.0.1"><PP_INFO>SYNTHETIC &input <odd text></PP_INFO>
<PP_HEADER element="Xx" pseudo_type="US" relativistic="scalar" is_ultrasoft="T" is_paw="F"
 has_so="F" has_gipaw="F" is_coulomb="F" core_correction="F" functional="SLA PZ" z_valence="1"
 l_max="0" mesh_size="{n}" number_of_wfc="0" number_of_proj="1" {extra_header}/>
<PP_MESH><PP_R>{arr(r)}</PP_R><PP_RAB>{arr([h] * n)}</PP_RAB></PP_MESH>
<PP_LOCAL{local_units}>{arr([-2.0] * n)}</PP_LOCAL>
<PP_NONLOCAL><PP_BETA.1 index="1" angular_momentum="0" cutoff_radius_index="{n}">{arr([0.1] * n)}</PP_BETA.1>
<PP_DIJ>3.0</PP_DIJ>
<PP_AUGMENTATION q_with_l="F" nqf="3" nqlc="1"><PP_Q>{8 / 105!r}</PP_Q>
<PP_QFCOEF>{arr(coef)}</PP_QFCOEF><PP_RINNER>0.5</PP_RINNER>
<PP_QIJ.1.1>{arr(q)}</PP_QIJ.1.1></PP_AUGMENTATION></PP_NONLOCAL></UPF>"""


class Reader(unittest.TestCase):
    def test_tiny_uspp(self):
        out = UPF.read(tiny_upf())
        self.assertEqual(out["class"], "USPP")
        self.assertEqual(out["local_ha"][0], -1.0)
        self.assertEqual(out["dij_ha"], [1.5])
        q = out["qfuncl.0.0.0"]
        r = out["r"]
        for k, x in enumerate(r):
            expected = x * x * (1 - x * x) ** 2 if x < 1 else 0.0
            self.assertLess(abs(q[k] - expected), 1e-15)
        # Simpson on 41 points (n odd) integrates the degree-6 polynomial to O(h^4).
        self.assertLess(out["max_q_integral_defect"], 1e-5)

    def test_gipaw_flags_are_ignored_and_recorded(self):
        out = UPF.read(tiny_upf().replace('has_gipaw="F"', 'has_gipaw="T" paw_as_gipaw="T"'))
        self.assertEqual(out["gipaw_data_ignored"], 1.0)
        self.assertEqual(UPF.read(tiny_upf())["gipaw_data_ignored"], 0.0)

    def test_simpson_is_exact_for_cubics(self):
        for n in (5, 6, 9, 10):
            h = 0.25
            vals = [(i * h) ** 3 for i in range(n)]
            exact = ((n - 1) * h) ** 4 / 4
            self.assertLess(abs(UPF.simpson(vals, [h] * n) - exact), 1e-13)

    def test_rejections(self):
        # UPF v1 is read (2026-12-01); a truncated v1 header is invalid.
        with self.assertRaises(UPF.Invalid):
            UPF.read("<PP_INFO>\nold\n</PP_INFO>\n<PP_HEADER>\n</PP_HEADER>")
        with self.assertRaises(UPF.Rejected) as e:
            UPF.read(tiny_upf().replace('<UPF version="2.0.1">', '<UPF version="3.0">'))
        self.assertEqual(e.exception.code, "upf_version")
        with self.assertRaises(UPF.Rejected) as e:
            UPF.read(tiny_upf().replace('has_so="F"', 'has_so="T"'))
        self.assertEqual(e.exception.code, "spin_orbit")
        with self.assertRaises(UPF.Rejected) as e:
            UPF.read(tiny_upf(local_units=' units="Ha"'))
        self.assertEqual(e.exception.code, "units")
        with self.assertRaises(UPF.Invalid):
            UPF.read(tiny_upf().replace('is_paw="F"', 'is_paw="T"'))


if __name__ == "__main__":
    unittest.main()
