#!/usr/bin/env python3
"""Tests of the ACWF harness: python3 -I tests/reference/acwf/test_acwf.py

Synthetic data only (no network, no BAANDI run): exact Birch-Murnaghan data
must give back V0, B0, B1; the metrics are checked against values worked out
by hand or by an independent quadrature; make_inputs.py and analyze.py run end
to end on a temporary directory.
"""
import contextlib
import csv
import io
import json
import math
import pathlib
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import acwf_common as ac  # noqa: E402
import analyze  # noqa: E402
import make_inputs  # noqa: E402

try:
    import tomllib
except ImportError:  # Python < 3.11
    tomllib = None

SI_XSF = """CRYSTAL
PRIMVEC
 0.00000000000000 2.73510256962861 2.73510256962861
 2.73510256962861 0.00000000000000 2.73510256962861
 2.73510256962861 2.73510256962861 0.00000000000000
PRIMCOORD
 2 1
 14     0.00000000000000     0.00000000000000     0.00000000000000
 14     1.36755128481431     1.36755128481431     1.36755128481431
"""
MGO_XSF = """CRYSTAL
# Primitive lattice vectors in Angstrom
PRIMVEC
 2.60521519705218 0.00000000000000 1.50412169531498
 0.86840506568406 2.45622044304779 1.50412169531498
 0.00000000000000 0.00000000000000 3.00824339062996
# Cartesian coordinates in Angstrom.
PRIMCOORD
 2 1
Mg     0.00000000000000     0.00000000000000     0.00000000000000
O     1.73681013136812     1.22811022152390     3.00824339062996"""
CE_XSF = """CRYSTAL
PRIMVEC
 0.0 2.4 2.4
 2.4 0.0 2.4
 2.4 2.4 0.0
PRIMCOORD
 1 1
 58 0.0 0.0 0.0
"""

A = {"E0": -12.5, "V0": 20.0, "B0": 0.6, "B1": 4.4}


def gauss_legendre_integral(f, a, b, panels=400):
    """Independent quadrature: 5-point Gauss-Legendre on equal panels."""
    nodes = [0.0, -0.5384693101056831, 0.5384693101056831, -0.9061798459386640, 0.9061798459386640]
    weights = [0.5688888888888889, 0.4786286704993665, 0.4786286704993665, 0.2369268850561891, 0.2369268850561891]
    h = (b - a) / panels
    s = 0.0
    for k in range(panels):
        mid = a + (k + 0.5) * h
        s += sum(w * f(mid + 0.5 * h * x) for x, w in zip(nodes, weights))
    return s * h / 2.0


class BirchMurnaghan(unittest.TestCase):
    def test_exact_data_recovers_parameters(self):
        for p in (A, {"E0": 3.0, "V0": 150.0, "B0": 0.05, "B1": 2.7}, {"E0": -4218.25, "V0": 17.99, "B0": 0.553, "B1": 5.70}):
            central = p["V0"] * 1.013  # minimum off the central point, as in real runs
            vols = [s * central for s in ac.VOLUME_SCALES]
            ens = [ac.bm_energy(v, p["E0"], p["V0"], p["B0"], p["B1"]) for v in vols]
            fit = ac.fit_birch_murnaghan(vols, ens)
            for k in ("V0", "B0", "B1"):
                self.assertAlmostEqual(fit[k] / p[k], 1.0, delta=1e-9, msg=k)
            self.assertAlmostEqual(fit["E0"], p["E0"], delta=1e-9 * max(1.0, abs(p["E0"])))
            self.assertLess(fit["residuals"], 1e-18 * max(1.0, p["E0"] ** 2))
            self.assertTrue(fit["in_range"])

    def test_b0_b1_match_finite_differences(self):
        # B0 = V d2E/dV2 and B1 = dB/dP at V0, from the BM function by central differences
        e = lambda v: ac.bm_energy(v, 0.0, A["V0"], A["B0"], A["B1"])  # noqa: E731
        v0, h = A["V0"], 1e-3
        d2 = lambda v: (e(v + h) - 2 * e(v) + e(v - h)) / h ** 2  # noqa: E731
        bulk = lambda v: v * d2(v)  # noqa: E731
        self.assertAlmostEqual(bulk(v0), A["B0"], delta=1e-6)
        dB = (bulk(v0 + 0.05) - bulk(v0 - 0.05)) / 0.1
        dP = -(d2(v0)) * 1.0  # dP/dV = -E''(V)
        self.assertAlmostEqual(dB / dP, A["B1"], delta=2e-3)

    def test_constant_shift_only_moves_e0(self):
        vols = [s * 20.0 for s in ac.VOLUME_SCALES]
        ens = [ac.bm_energy(v, **{"e0": 0.0, "v0": 20.0, "b0": 0.6, "b1": 4.4}) for v in vols]
        f1 = ac.fit_birch_murnaghan(vols, ens)
        f2 = ac.fit_birch_murnaghan(vols, [x + 1234.5 for x in ens])
        for k in ("V0", "B0", "B1"):
            self.assertAlmostEqual(f1[k], f2[k], delta=1e-8 * abs(f1[k]))
        self.assertAlmostEqual(f2["E0"] - f1["E0"], 1234.5, delta=1e-7)

    def test_no_minimum_raises(self):
        vols = [s * 20.0 for s in ac.VOLUME_SCALES]
        with self.assertRaises(ValueError):
            ac.fit_birch_murnaghan(vols, [-0.1 * v for v in vols])  # monotonic, no minimum


class Metrics(unittest.TestCase):
    vmin, vmax = ac.integration_range(20.0)

    def test_identical_curves_are_zero(self):
        self.assertAlmostEqual(ac.epsilon_metric(A, A, self.vmin, self.vmax), 0.0, delta=1e-12)
        self.assertEqual(ac.nu_metric(A, A), 0.0)
        self.assertEqual(ac.delta_metric(A, A, self.vmin, self.vmax), 0.0)
        b = dict(A, E0=+99.0)  # curves are aligned at their minima: E0 does not enter
        self.assertAlmostEqual(ac.epsilon_metric(A, b, self.vmin, self.vmax), 0.0, delta=1e-12)

    def test_nu_hand_values(self):
        b = dict(A, V0=A["V0"] * 1.01)
        # only V0 differs: nu = 100 * |dV| / mean V = 100 * 0.01 / 1.005
        self.assertAlmostEqual(ac.nu_metric(b, A), 100 * 0.01 / 1.005, delta=1e-12)
        c = dict(A, B0=A["B0"] * 1.1)
        self.assertAlmostEqual(ac.nu_metric(c, A), 100 * (1 / 20) * 0.1 / 1.05, delta=1e-12)
        d = dict(A, B1=A["B1"] * 1.2)
        self.assertAlmostEqual(ac.nu_metric(d, A), 100 * (1 / 400) * 0.2 / 1.1, delta=1e-12)
        e = dict(A, V0=A["V0"] * 1.01, B0=A["B0"] * 1.1)
        self.assertAlmostEqual(ac.nu_metric(e, A), 100 * math.hypot(0.01 / 1.005, 0.1 / 1.05 / 20), delta=1e-12)

    def test_scaled_energy_curve(self):
        # b = lambda * a (B0 scaled, V0 and B1 equal): E_a - E_b = (1 - lambda) E_a, so
        # Delta = |1-l| sqrt(<E_a^2>), eps = |1-l| sqrt(<E_a^2> / (l var_a)); moments by Gauss-Legendre.
        lam = 1.07
        b = dict(A, B0=A["B0"] * lam)
        ea = lambda v: ac.bm_energy(v, 0.0, A["V0"], A["B0"], A["B1"])  # noqa: E731
        w = self.vmax - self.vmin
        m1 = gauss_legendre_integral(ea, self.vmin, self.vmax) / w
        m2 = gauss_legendre_integral(lambda v: ea(v) ** 2, self.vmin, self.vmax) / w
        var = m2 - m1 * m1
        self.assertAlmostEqual(ac.delta_metric(A, b, self.vmin, self.vmax), abs(1 - lam) * math.sqrt(m2), delta=1e-10 * math.sqrt(m2))
        self.assertAlmostEqual(ac.epsilon_metric(A, b, self.vmin, self.vmax), abs(1 - lam) * math.sqrt(m2 / (lam * var)), delta=1e-9)
        # per-atom normalisation: Delta scales with 1/N, eps does not change
        self.assertAlmostEqual(ac.delta_metric(A, b, self.vmin, self.vmax, natoms=4), abs(1 - lam) * math.sqrt(m2) / 4, delta=1e-10)
        a4 = dict(A, B0=A["B0"] / 4)
        b4 = dict(b, B0=b["B0"] / 4)
        self.assertAlmostEqual(ac.epsilon_metric(a4, b4, self.vmin, self.vmax), ac.epsilon_metric(A, b, self.vmin, self.vmax), delta=1e-12)

    def test_mean_energy_analytic(self):
        # E(V) - E0 = K[(B1-4) t^3 + 2 t^2], t = (V0/V)^(2/3) - 1: polynomial in V^(-2/3), integrate term by term
        K = 9 * A["V0"] * A["B0"] / 16
        coef_t = {3: K * (A["B1"] - 4), 2: 2 * K}
        total = 0.0
        for n, c in coef_t.items():
            for k in range(n + 1):  # t^n = sum C(n,k) u^k (-1)^(n-k), u = (V0/V)^(2/3)
                ck = c * math.comb(n, k) * (-1) ** (n - k) * A["V0"] ** (2 * k / 3)
                p = 1 - 2 * k / 3
                total += ck * (self.vmax ** p - self.vmin ** p) / p
        numeric = ac._simpson(lambda v: ac.bm_energy(v, 0.0, A["V0"], A["B0"], A["B1"]), self.vmin, self.vmax)
        self.assertAlmostEqual(numeric, total, delta=1e-11 * abs(total))

    def test_classes(self):
        self.assertEqual(ac.classify(0.05, 0.05), ("excellent", "excellent"))
        self.assertEqual(ac.classify(0.06, 0.1), ("excellent", "excellent"))
        self.assertEqual(ac.classify(0.15, 0.3), ("good", "good"))
        self.assertEqual(ac.classify(0.5, 1.0), ("intermediate", "intermediate"))
        self.assertEqual(ac.classify(1.5, 2.0), ("different", "different"))


class Geometry(unittest.TestCase):
    def test_xsf_numbers_and_symbols(self):
        rows, sites = ac.parse_xsf(SI_XSF)
        self.assertEqual([s for s, _ in sites], ["Si", "Si"])
        self.assertAlmostEqual(ac.cartesian_to_fractional(rows, sites[1][1])[0], 0.25, delta=1e-14)
        rows, sites = ac.parse_xsf(MGO_XSF)
        self.assertEqual([s for s, _ in sites], ["Mg", "O"])
        f = ac.cartesian_to_fractional(rows, sites[1][1])
        for x in f:
            self.assertAlmostEqual(x, 0.5, delta=1e-12)
        self.assertAlmostEqual(ac.cell_volume(rows), 3.0082433906299593 ** 3 / math.sqrt(2), delta=1e-9)

    def test_kmesh_rule(self):
        self.assertEqual(ac.kmesh_for_spacing([[5, 0, 0], [0, 5, 0], [0, 0, 5]]), [21, 21, 21])  # 2pi/5/0.06 = 20.94
        a = 2 * math.pi / (20 * 0.06)  # |b| / 0.06 = 20 up to rounding: no extra point
        self.assertEqual(ac.kmesh_for_spacing([[a, 0, 0], [0, a, 0], [0, 0, 2 * a]]), [20, 20, 10])
        # Si fcc primitive, conventional a = 5.47020513925722 A at the 0.94 volume: |b| = 2 pi sqrt(3) / a
        rows, _ = ac.parse_xsf(SI_XSF)
        small = [[0.94 ** (1 / 3) * x for x in r] for r in rows]
        expect = math.ceil(2 * math.pi * math.sqrt(3) / (2 * 2.73510256962861 * 0.94 ** (1 / 3)) / 0.06)
        self.assertEqual(ac.kmesh_for_spacing(small), [expect] * 3)
        self.assertEqual(expect, 34)


@unittest.skipUnless(__import__("os").environ.get("ACWF_REFERENCE_DIR"), "set ACWF_REFERENCE_DIR=DATA/reference to refit published EOS data")
class PublishedFits(unittest.TestCase):
    """Refit every published eos_data set and compare with its own BM_fit_data.

    Independent check of the fitter on real data (720 systems per code); the
    published fits come from the ACWF scripts, which this harness does not use.
    """

    def test_refit(self):
        ref = pathlib.Path(__import__("os").environ["ACWF_REFERENCE_DIR"])
        files = [p for p in sorted(ref.glob("results-*-verification-PBE-v1-*.json")) if "AE-average" not in p.name]
        self.assertTrue(files)
        for path in files:
            data = json.loads(path.read_text())
            for key, pts in data.get("eos_data", {}).items():
                bm = data["BM_fit_data"].get(key)
                if not bm or not pts or len(pts) < 7:
                    continue
                fit = ac.fit_birch_murnaghan([p[0] for p in pts], [p[1] for p in pts])
                pub = ac.acwf_fit_from_json(bm)
                self.assertAlmostEqual(fit["V0"] / pub["V0"], 1.0, delta=1e-8, msg=f"{path.name} {key}")
                self.assertAlmostEqual(fit["B0"] / pub["B0"], 1.0, delta=1e-5, msg=f"{path.name} {key}")
                self.assertAlmostEqual(fit["B1"] / pub["B1"], 1.0, delta=1e-5, msg=f"{path.name} {key}")


class EndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = pathlib.Path(self.tmp.name)
        self.data, self.pseudo, self.run = t / "data", t / "pseudo", t / "run"
        (self.data / "xsf" / "unaries").mkdir(parents=True)
        (self.data / "xsf" / "oxides").mkdir(parents=True)
        (self.data / "reference").mkdir(parents=True)
        (self.data / "xsf" / "unaries" / "Si-Diamond.xsf").write_text(SI_XSF)
        (self.data / "xsf" / "unaries" / "Ce-FCC.xsf").write_text(CE_XSF)
        (self.data / "xsf" / "oxides" / "Mg-XO.xsf").write_text(MGO_XSF)
        self.pseudo.mkdir()
        for el in ("Si", "Mg", "O"):
            (self.pseudo / f"{el}.upf").write_text("placeholder\n")

    def tearDown(self):
        self.tmp.cleanup()

    def quiet(self, fn, argv):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return fn(argv)

    def test_inputs_and_analysis(self):
        rc = self.quiet(make_inputs.main, ["--data", str(self.data), "--pseudo-dir", str(self.pseudo), "--out", str(self.run)])
        self.assertEqual(rc, 0)
        man = json.loads((self.run / "inputs-manifest.json").read_text())
        self.assertEqual([s["system"] for s in man["systems"]], ["Si-Diamond", "Mg-XO"])
        self.assertEqual(man["skipped"][0]["system"], "Ce-FCC")
        jobs = (self.run / "jobs.txt").read_text().split()
        self.assertEqual(len(jobs), 14)
        si, mgo = man["systems"]
        self.assertEqual(si["ecutwfc_ry"], 48.0)   # 2 x Si high hint 24 Ha
        self.assertEqual(mgo["ecutwfc_ry"], 96.0)  # 2 x max(Mg 48, O 48) Ha
        self.assertEqual(si["kgrid"], [34, 34, 34])
        for p in si["points"]:
            self.assertAlmostEqual(p["volume_angstrom3"] / si["central_volume_angstrom3"], p["scale"], delta=1e-12)
        text = (self.run / jobs[0]).read_text()
        self.assertIn('functional = "pbe"', text)
        self.assertIn("smearing_ha = 0.00225", text)
        self.assertIn('mode = "auto"', text)
        if tomllib:
            doc = tomllib.loads(text)
            self.assertEqual(doc["basis"]["kgrid"], [34, 34, 34])
            self.assertEqual(doc["structure"]["coordinates"], "fractional")
            lat = doc["structure"]["lattice"]
            self.assertAlmostEqual(ac.cell_volume(lat), si["points"][0]["volume_angstrom3"], delta=1e-9)
            self.assertEqual(doc["structure"]["atoms"].split(), ["Si", "0.0", "0.0", "0.0", "Si", "0.25", "0.25", "0.25"])

        # fake results: Si-Diamond exact BM equal to the reference; Mg-XO 1 % larger V0
        params = {"Si-Diamond": {"V0": si["central_volume_angstrom3"] * 0.99, "B0": 0.55, "B1": 4.3},
                  "Mg-XO": {"V0": mgo["central_volume_angstrom3"] * 1.01, "B0": 0.95, "B1": 4.1}}
        for sysent in man["systems"]:
            p = params[sysent["system"]]
            for pt in sysent["points"]:
                out = self.run / pathlib.Path(pt["input"]).parent / "out"
                out.mkdir()
                e_ev = ac.bm_energy(pt["volume_angstrom3"], -100.0, p["V0"], p["B0"], p["B1"])
                (out / "rc").write_text("0\n")
                (out / "results.json").write_text(json.dumps({"convergence": {"converged": True},
                                                              "thermodynamics": {"free_energy_ha": e_ev / ac.HARTREE_EV},
                                                              "tool": {"version": "test", "git_commit": "0"}}))
        ref_u = {"BM_fit_data": {"Si-X/Diamond": {"E0": 0, "min_volume": params["Si-Diamond"]["V0"], "bulk_modulus_ev_ang3": 0.55, "bulk_deriv": 4.3, "residuals": 0}},
                 "num_atoms_in_sim_cell": {"Si-X/Diamond": 2}}
        ref_o = {"BM_fit_data": {"Mg-XO": {"E0": 0, "min_volume": mgo["central_volume_angstrom3"], "bulk_modulus_ev_ang3": 0.95, "bulk_deriv": 4.1, "residuals": 0}},
                 "num_atoms_in_sim_cell": {"Mg-XO": 2}}
        (self.data / "reference" / "results-unaries-verification-PBE-v1-AE-average.json").write_text(json.dumps(ref_u))
        (self.data / "reference" / "results-oxides-verification-PBE-v1-AE-average.json").write_text(json.dumps(ref_o))
        (self.data / "reference" / "results-oxides-verification-PBE-v1-othercode.json").write_text(json.dumps(ref_o))
        rc = self.quiet(analyze.main, ["--run", str(self.run), "--reference-dir", str(self.data / "reference")])
        self.assertEqual(rc, 0)
        out = self.run / "analysis"
        summ = json.loads((out / "acwf-summary.json").read_text())
        recs = {s["system"]: s for s in summ["systems"]}
        m = recs["Si-Diamond"]["comparisons"]["BAANDI vs AE-average"]
        self.assertLess(m["epsilon"], 1e-6)
        self.assertLess(m["nu"], 1e-6)
        m = recs["Mg-XO"]["comparisons"]["BAANDI vs AE-average"]
        self.assertAlmostEqual(m["nu"], 100 * 0.01 / 1.005, delta=1e-6)
        self.assertIn("othercode vs AE-average", recs["Mg-XO"]["comparisons"])
        self.assertEqual(recs["Mg-XO"]["comparisons"]["othercode vs AE-average"]["nu"], 0.0)
        acwf = json.loads((out / "results-oxides-verification-PBE-v1-baandi.json").read_text())
        self.assertAlmostEqual(acwf["BM_fit_data"]["Mg-XO"]["min_volume"], params["Mg-XO"]["V0"], delta=1e-8)
        self.assertEqual(len(acwf["eos_data"]["Mg-XO"]), 7)
        rows = list(csv.DictReader(line for line in (out / "acwf-metrics.csv").read_text().splitlines() if not line.startswith("#")))
        self.assertEqual(len(rows), 4)
        ET.fromstring((out / "acwf-summary.svg").read_text())  # well-formed XML

    def test_missing_point_is_not_fitted(self):
        self.quiet(make_inputs.main, ["--data", str(self.data), "--pseudo-dir", str(self.pseudo), "--out", str(self.run), "--set", "unaries"])
        man = json.loads((self.run / "inputs-manifest.json").read_text())
        for pt in man["systems"][0]["points"][:6]:
            out = self.run / pathlib.Path(pt["input"]).parent / "out"
            out.mkdir()
            (out / "rc").write_text("0\n")
            (out / "results.json").write_text(json.dumps({"convergence": {"converged": True}, "thermodynamics": {"free_energy_ha": -1.0}}))
        (self.data / "reference" / "results-unaries-verification-PBE-v1-AE-average.json").write_text(json.dumps({"BM_fit_data": {}, "num_atoms_in_sim_cell": {}}))
        self.quiet(analyze.main, ["--run", str(self.run), "--reference-dir", str(self.data / "reference")])
        summ = json.loads((self.run / "analysis" / "acwf-summary.json").read_text())
        self.assertIsNone(summ["systems"][0]["fit"])
        self.assertIn("6 of 7", summ["systems"][0]["fit_error"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
