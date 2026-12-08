#!/usr/bin/env python3
"""USPP-S4c: compare BAANDI and QE 7.6 forces and stress; write summary.json.

usage: compare.py <runs dir> <plan.json> <out summary.json> [<signcheck runs dir>]
       compare.py --check <summary.json>

Both forms validate the summary with validate() (every expected case, keys,
array shapes and finite values, units and signs, convergence and
verification, FFT grids, electron and band counts, and the gates recomputed
from the raw forces and stress) and exit nonzero if any check fails.

Units and signs (checked here, not assumed; see README):
  QE prints forces in Ry/bohr and stress in Ry/bohr^3 and kbar; its XML data
  file holds forces (Ha/bohr) and stress (Ha/bohr^3). QE's stress is
  sigma_QE = -(1/Omega) dE/d(eps) (compression positive; P = trace/3).
  BAANDI writes Ha/bohr and Ha/bohr^3, tensile positive:
  sigma_B = +(1/Omega) dE/d(eps) (P = -trace/3). So the comparison uses
    F_QE[Ha/bohr]   = F_QE[Ry/bohr] / 2 (same sign: F = -dE/dR in both),
    sigma_QE->B     = -sigma_QE[Ry/bohr^3] / 2 = -sigma_QE,XML[Ha/bohr^3].
  Each step is verified per run: printed Ry values / 2 against the XML Ha
  values, and the kbar column against Ry/bohr^3 * RY_KBAR. The sign of the QE
  quantities is fixed independently by central differences of QE's own
  energies (signcheck runs, optional 4th argument).
"""
import json
import math
import re
import sys
import xml.etree.ElementTree as ET

RY_KBAR = 147105.078  # kbar per Ry/bohr^3: 1 Ha/bohr^3 = 29421.02648 GPa (CODATA 2018), /2, *10
GATE_F = 1e-4  # Ha/bohr
GATE_S = 1e-5  # Ha/bohr^3


def numbers(text):
    return [float(x) for x in text.split()]


def parse_qe(d):
    out = open(f"{d}/qe.out").read()
    r = {"exit_code": int(open(f"{d}/exit_code").read())}
    r["version"] = re.search(r"Program PWSCF (v\.\S+)", out).group(1)
    blk = out.split("Forces acting on atoms (cartesian axes, Ry/au):")[1]
    fr = [[float(x) for x in m] for m in re.findall(r"atom\s+\d+ type\s+\d+\s+force =\s+(\S+)\s+(\S+)\s+(\S+)", blk.split("The non-local")[0])]
    r["forces_printed_ry_bohr"] = fr
    sb = out.split("total   stress  (Ry/bohr**3)")[1].splitlines()[1:4]
    r["stress_printed_ry_bohr3"] = [[float(x) for x in ln.split()[0:3]] for ln in sb]
    r["stress_printed_kbar"] = [[float(x) for x in ln.split()[3:6]] for ln in sb]
    r["dense_grid"] = [int(x) for x in re.search(r"Dense  grid:.*FFT dimensions: \(\s*(\d+),\s*(\d+),\s*(\d+)\)", out).groups()]
    r["smooth_grid"] = [int(x) for x in re.search(r"Smooth grid:.*FFT dimensions: \(\s*(\d+),\s*(\d+),\s*(\d+)\)", out).groups()]
    r["nks"] = int(re.search(r"number of k points=\s*(\d+)", out).group(1))
    x = ET.parse(f"{d}/data-file-schema.xml").getroot()
    o = x.find("output")
    r["converged"] = o.find("convergence_info/scf_conv/convergence_achieved").text.strip() == "true"
    r["scf_steps"] = int(o.find("convergence_info/scf_conv/n_scf_steps").text)
    r["scf_error_ry"] = float(o.find("convergence_info/scf_conv/scf_error").text)
    nat = len(fr)
    f = numbers(o.find("forces").text)
    r["forces_xml_ha_bohr"] = [f[3 * i:3 * i + 3] for i in range(nat)]
    s = numbers(o.find("stress").text)
    r["stress_xml_ha_bohr3"] = [s[3 * i:3 * i + 3] for i in range(3)]
    te = o.find("total_energy")
    r["etot_ha"] = float(te.find("etot").text)
    dm = te.find("demet")
    r["demet_ha"] = float(dm.text) if dm is not None else None
    r["nelec"] = float(o.find("band_structure/nelec").text)
    r["nbnd"] = int(o.find("band_structure/nbnd").text) if o.find("band_structure/nbnd") is not None else int(o.find("band_structure/nbnd_up").text)
    mg = o.find("magnetization")
    if mg is not None and mg.find("lsda").text.strip() == "true":
        r["magnetization_total_mu_b"] = float(mg.find("total").text)
        r["magnetization_absolute_mu_b"] = float(mg.find("absolute").text)
        r["site_moments_mu_b"] = [float(e.text) for e in mg.iter("SiteMagnetization")]
    cell = o.find("atomic_structure/cell")
    a = [numbers(cell.find(t).text) for t in ("a1", "a2", "a3")]
    r["volume_bohr3"] = abs(a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))
    return r


def parse_baandi(d):
    j = json.load(open(f"{d}/out/results.json"))
    r = {"exit_code": int(open(f"{d}/exit_code").read())}
    r["commit"] = j["tool"]["git_commit"]
    r["converged"] = j["convergence"]["converged"]
    r["iterations"] = j["convergence"]["iterations"]
    r["verification_passed"] = j["verification"]["passed"]
    r["forces_ha_bohr"] = j["forces"]["values"]
    r["forces_units"] = j["forces"]["units"]
    r["net_force_ha_bohr"] = j["forces"]["net_force"]
    r["stress_ha_bohr3"] = j["stress"]["values"]
    r["stress_units"] = j["stress"]["units"]
    r["stress_sign_convention"] = j["stress"]["sign_convention"]
    r["stress_per_term"] = j["stress"]["per_term"]
    r["pressure_ha_bohr3"] = j["stress"]["pressure_ha_bohr3"]
    r["total_energy_ha"] = j["energies"]["total"]["ha"]
    # Mermin free energy for Fermi-Dirac runs (QE etot includes demet = -TS); total energy otherwise
    r["free_energy_ha"] = j.get("energy_audit", {}).get("free_energy_direct_ha", r["total_energy_ha"])
    r["dense_grid"] = j["dual_density_grid"]["dense_fft_grid"]
    r["smooth_grid"] = j["dual_density_grid"]["smooth_fft_grid"]
    r["electrons"] = j["preflight"]["electrons"]
    r["nbands"] = j["scf"]["nbands"]
    sp = j.get("spin", {})
    if sp.get("mode") == "collinear":
        r["moment_mu_b"] = sp["moment_mu_b"]
        r["absolute_moment_mu_b"] = sp["absolute_moment_mu_b"]
    return r


def maxabs(a):
    return max(abs(x) for row in a for x in row)


def sub(a, b):
    return [[x - y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def compare(q, b):
    c = {}
    # unit checks inside QE's own output
    c["qe_force_print_vs_xml_ha"] = maxabs(sub([[x / 2 for x in r] for r in q["forces_printed_ry_bohr"]], q["forces_xml_ha_bohr"]))
    c["qe_stress_print_vs_xml_ha"] = maxabs(sub([[x / 2 for x in r] for r in q["stress_printed_ry_bohr3"]], q["stress_xml_ha_bohr3"]))
    c["qe_stress_kbar_vs_ry_kbar"] = maxabs(sub(q["stress_printed_kbar"], [[x * RY_KBAR for x in r] for r in q["stress_printed_ry_bohr3"]]))
    fq = q["forces_xml_ha_bohr"]
    sq = [[-x for x in r] for r in q["stress_xml_ha_bohr3"]]  # QE compression-positive -> tensile-positive
    df = sub(b["forces_ha_bohr"], fq)
    ds = sub(b["stress_ha_bohr3"], sq)
    c["qe_forces_ha_bohr"] = fq
    c["qe_stress_tensile_ha_bohr3"] = sq
    c["force_diff_ha_bohr"] = df
    c["stress_diff_ha_bohr3"] = ds
    c["max_abs_force_diff_ha_bohr"] = maxabs(df)
    c["max_abs_stress_diff_ha_bohr3"] = maxabs(ds)
    c["max_abs_force_ha_bohr"] = maxabs(fq)
    c["max_abs_stress_ha_bohr3"] = maxabs(sq)
    c["pressure_diff_ha_bohr3"] = b["pressure_ha_bohr3"] - (-sum(sq[i][i] for i in range(3)) / 3)
    c["energy_diff_ha"] = b["free_energy_ha"] - q["etot_ha"]
    c["same_grids"] = (list(b["dense_grid"]) == q["dense_grid"] and list(b["smooth_grid"]) == q["smooth_grid"])
    c["same_electrons"] = abs(b["electrons"] - q["nelec"]) < 1e-12
    c["same_bands"] = b["nbands"] == q["nbnd"]
    if "magnetization_total_mu_b" in q:
        c["moment_diff_mu_b"] = b["moment_mu_b"] - q["magnetization_total_mu_b"]
        c["absolute_moment_diff_mu_b"] = b["absolute_moment_mu_b"] - q["magnetization_absolute_mu_b"]
    # Information (not the gate): QE's printed forces sum to zero (checked below), BAANDI reports the
    # raw analytic forces, whose sum is the egg-box net force (USPP-S4a). Removing BAANDI's mean force
    # isolates the part of the difference that is not the net force.
    nat = len(fq)
    c["qe_net_force_ha_bohr"] = [sum(f[a] for f in fq) for a in range(3)]
    c["baandi_net_force_ha_bohr"] = [sum(f[a] for f in b["forces_ha_bohr"]) for a in range(3)]
    mean = [x / nat for x in c["baandi_net_force_ha_bohr"]]
    c["max_abs_force_diff_baandi_mean_removed_ha_bohr"] = maxabs(sub([[f[a] - mean[a] for a in range(3)] for f in b["forces_ha_bohr"]], fq))
    c["force_gate_pass"] = c["max_abs_force_diff_ha_bohr"] <= GATE_F
    c["stress_gate_pass"] = c["max_abs_stress_diff_ha_bohr3"] <= GATE_S
    return c


# ---------------------------------------------------------------------------
# Validation of a summary (no SCF rerun: only the stored raw values are used).

EXPECTED_CASES = ("uspp-si", "uspp-mgo", "uspp-gan", "uspp-fe", "paw-si", "paw-mgo", "paw-gan", "paw-fe")
EXPECTED_GEOMS = ("d", "ds")
EXPECTED_NAT = {"si": 2, "mgo": 2, "gan": 4, "fe": 2}  # the documented cells (inputs/*/qe.in nat)
QE_VERSION = "v.7.6"
# Print-precision bounds of QE's own text output (not physics tolerances):
# forces and stress are printed in Ry with 8 decimals (half unit 5e-9 Ry = 2.5e-9 Ha),
# the kbar column with 2 decimals (half unit 0.005 kbar) plus the Ry rounding times RY_KBAR.
QE_PRINT_HA = 2.5e-9 + 1e-15
QE_PRINT_KBAR = 0.005 + 5e-9 * RY_KBAR + 1e-12
STORED_RECOMPUTE = 1e-15  # stored compare values must equal the recomputation (same float ops)

QE_KEYS = ("exit_code", "version", "forces_printed_ry_bohr", "stress_printed_ry_bohr3", "stress_printed_kbar",
           "dense_grid", "smooth_grid", "converged", "forces_xml_ha_bohr", "stress_xml_ha_bohr3", "nelec", "nbnd")
BAANDI_KEYS = ("exit_code", "converged", "verification_passed", "forces_ha_bohr", "forces_units", "stress_ha_bohr3",
               "stress_units", "stress_sign_convention", "dense_grid", "smooth_grid", "electrons", "nbands")
COMPARE_KEYS = ("max_abs_force_diff_ha_bohr", "max_abs_stress_diff_ha_bohr3", "force_gate_pass", "stress_gate_pass")


def _matrix(errs, tag, a, rows):
    """a must be a rows x 3 list of finite numbers."""
    if not isinstance(a, list) or len(a) != rows:
        errs.append(f"{tag}: expected {rows} rows, got {len(a) if isinstance(a, list) else type(a).__name__}")
        return False
    ok = True
    for i, r in enumerate(a):
        if not isinstance(r, list) or len(r) != 3:
            errs.append(f"{tag}: row {i} is not 3 numbers")
            ok = False
        elif not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in r):
            errs.append(f"{tag}: row {i} has a non-finite or non-numeric value")
            ok = False
    return ok


def _grid(errs, tag, g):
    if not (isinstance(g, list) and len(g) == 3 and all(isinstance(x, int) and x > 0 for x in g)):
        errs.append(f"{tag}: not 3 positive integers: {g!r}")
        return False
    return True


def validate_run(r):
    errs = []
    tag = f"{r.get('case')}/{r.get('geom')}"
    for part in ("plan", "qe", "baandi", "compare"):
        if not isinstance(r.get(part), dict):
            return [f"{tag}: missing section {part}"]
    p, q, b, c = r["plan"], r["qe"], r["baandi"], r["compare"]
    miss = [f"qe.{k}" for k in QE_KEYS if k not in q] + [f"baandi.{k}" for k in BAANDI_KEYS if k not in b] \
        + [f"compare.{k}" for k in COMPARE_KEYS if k not in c] + [f"plan.{k}" for k in ("system", "nelec", "nbnd") if k not in p]
    if miss:
        return [f"{tag}: missing keys {', '.join(miss)}"]
    # convergence and verification
    if q["exit_code"] != 0 or b["exit_code"] != 0:
        errs.append(f"{tag}: nonzero exit code (qe {q['exit_code']}, baandi {b['exit_code']})")
    if q["converged"] is not True:
        errs.append(f"{tag}: QE not converged")
    if b["converged"] is not True:
        errs.append(f"{tag}: BAANDI not converged")
    if b["verification_passed"] is not True:
        errs.append(f"{tag}: BAANDI verification_passed = {b['verification_passed']!r}")
    if q["version"] != QE_VERSION:
        errs.append(f"{tag}: QE version {q['version']!r}, expected {QE_VERSION}")
    # shapes and finite values
    nat = EXPECTED_NAT.get(p["system"])
    if nat is None:
        return errs + [f"{tag}: unknown system {p['system']!r}"]
    shapes = all([_matrix(errs, f"{tag} qe.forces_printed_ry_bohr", q["forces_printed_ry_bohr"], nat),
                  _matrix(errs, f"{tag} qe.forces_xml_ha_bohr", q["forces_xml_ha_bohr"], nat),
                  _matrix(errs, f"{tag} baandi.forces_ha_bohr", b["forces_ha_bohr"], nat),
                  _matrix(errs, f"{tag} qe.stress_printed_ry_bohr3", q["stress_printed_ry_bohr3"], 3),
                  _matrix(errs, f"{tag} qe.stress_printed_kbar", q["stress_printed_kbar"], 3),
                  _matrix(errs, f"{tag} qe.stress_xml_ha_bohr3", q["stress_xml_ha_bohr3"], 3),
                  _matrix(errs, f"{tag} baandi.stress_ha_bohr3", b["stress_ha_bohr3"], 3)])
    # units and signs
    if b["forces_units"] != "Ha/Bohr":
        errs.append(f"{tag}: baandi forces_units {b['forces_units']!r}")
    if b["stress_units"] != "Ha/Bohr^3":
        errs.append(f"{tag}: baandi stress_units {b['stress_units']!r}")
    if b["stress_sign_convention"] != "tensile_positive":
        errs.append(f"{tag}: baandi stress_sign_convention {b['stress_sign_convention']!r}")
    # FFT grids, electrons, bands
    if _grid(errs, f"{tag} qe.dense_grid", q["dense_grid"]) and _grid(errs, f"{tag} baandi.dense_grid", b["dense_grid"]) \
            and list(q["dense_grid"]) != list(b["dense_grid"]):
        errs.append(f"{tag}: dense grid mismatch qe {q['dense_grid']} baandi {b['dense_grid']}")
    if _grid(errs, f"{tag} qe.smooth_grid", q["smooth_grid"]) and _grid(errs, f"{tag} baandi.smooth_grid", b["smooth_grid"]) \
            and list(q["smooth_grid"]) != list(b["smooth_grid"]):
        errs.append(f"{tag}: smooth grid mismatch qe {q['smooth_grid']} baandi {b['smooth_grid']}")
    if not (p["nelec"] == q["nelec"] == b["electrons"]):
        errs.append(f"{tag}: electron count plan {p['nelec']} qe {q['nelec']} baandi {b['electrons']}")
    if not (p["nbnd"] == q["nbnd"] == b["nbands"]):
        errs.append(f"{tag}: band count plan {p['nbnd']} qe {q['nbnd']} baandi {b['nbands']}")
    if not shapes:
        return errs
    # QE unit chain inside its own output, to print precision
    e = maxabs(sub([[x / 2 for x in rr] for rr in q["forces_printed_ry_bohr"]], q["forces_xml_ha_bohr"]))
    if e > QE_PRINT_HA:
        errs.append(f"{tag}: QE printed forces / 2 differ from XML Ha by {e:.3e}")
    e = maxabs(sub([[x / 2 for x in rr] for rr in q["stress_printed_ry_bohr3"]], q["stress_xml_ha_bohr3"]))
    if e > QE_PRINT_HA:
        errs.append(f"{tag}: QE printed stress / 2 differs from XML Ha by {e:.3e}")
    e = maxabs(sub(q["stress_printed_kbar"], [[x * RY_KBAR for x in rr] for rr in q["stress_printed_ry_bohr3"]]))
    if e > QE_PRINT_KBAR:
        errs.append(f"{tag}: QE kbar column differs from Ry/bohr^3 * RY_KBAR by {e:.4f} kbar")
    # gates recomputed from the raw arrays (QE stress is compression positive -> sign flip)
    df = maxabs(sub(b["forces_ha_bohr"], q["forces_xml_ha_bohr"]))
    ds = maxabs(sub(b["stress_ha_bohr3"], [[-x for x in rr] for rr in q["stress_xml_ha_bohr3"]]))
    if not df <= GATE_F:
        errs.append(f"{tag}: force difference {df:.3e} Ha/Bohr exceeds gate {GATE_F:.0e}")
    if not ds <= GATE_S:
        errs.append(f"{tag}: stress difference {ds:.3e} Ha/Bohr^3 exceeds gate {GATE_S:.0e}")
    # the stored comparison must be the recomputation, and its pass flags must agree
    if abs(c["max_abs_force_diff_ha_bohr"] - df) > STORED_RECOMPUTE:
        errs.append(f"{tag}: stored max force difference {c['max_abs_force_diff_ha_bohr']:.3e} != recomputed {df:.3e}")
    if abs(c["max_abs_stress_diff_ha_bohr3"] - ds) > STORED_RECOMPUTE:
        errs.append(f"{tag}: stored max stress difference {c['max_abs_stress_diff_ha_bohr3']:.3e} != recomputed {ds:.3e}")
    if c["force_gate_pass"] is not (df <= GATE_F) or c["stress_gate_pass"] is not (ds <= GATE_S):
        errs.append(f"{tag}: stored gate flags disagree with the recomputed gates")
    return errs


def validate(summary):
    """Return a list of failures of a summary dict; empty means every check passed."""
    errs = []
    if summary.get("schema") != "uspp-s4c-oracles-1":
        errs.append(f"schema {summary.get('schema')!r}")
    g = summary.get("gates", {})
    if g.get("force_ha_bohr") != GATE_F or g.get("stress_ha_bohr3") != GATE_S:
        errs.append(f"stored gates {g} differ from the pre-registered {GATE_F}/{GATE_S}")
    if summary.get("ry_kbar") != RY_KBAR:
        errs.append(f"ry_kbar {summary.get('ry_kbar')} != {RY_KBAR}")
    runs = summary.get("runs")
    if not isinstance(runs, list):
        return errs + ["no runs list"]
    seen = [(r.get("case"), r.get("geom")) for r in runs]
    want = [(c, g) for c in EXPECTED_CASES for g in EXPECTED_GEOMS]
    for k in want:
        n = seen.count(k)
        if n != 1:
            errs.append(f"{k[0]}/{k[1]}: present {n} times, expected once")
    for k in seen:
        if k not in want:
            errs.append(f"{k[0]}/{k[1]}: unexpected run")
    for r in runs:
        errs += validate_run(r)
    sc = summary.get("qe_signcheck_uspp_si_ds")
    if sc is not None:
        if sc.get("conclusion_force") != "F_QE = -dE/dR":
            errs.append(f"QE force sign check: {sc.get('conclusion_force')!r}")
        if sc.get("conclusion_stress") != "sigma_QE = -(1/Omega) dE/deps (compression positive)":
            errs.append(f"QE stress sign check: {sc.get('conclusion_stress')!r}")
    return errs


def report(errs):
    if errs:
        for e in errs:
            print(f"FAIL {e}", file=sys.stderr)
        print(f"VALIDATION FAILED: {len(errs)} problem(s)", file=sys.stderr)
        return 1
    print("VALIDATION PASS: 16 runs, all checks")
    return 0


def signcheck(d, base_q):
    """Central differences of QE's own total energy (Ha) against QE's own printed output."""
    e = {}
    v = {}
    for t in ("y+", "y-", "exy+", "exy-", "exx+", "exx-"):
        x = ET.parse(f"{d}/{t}/data-file-schema.xml").getroot().find("output")
        e[t] = float(x.find("total_energy/etot").text)
        assert x.find("convergence_info/scf_conv/convergence_achieved").text.strip() == "true"
    hp, he = 0.005, 5.0e-4
    om = base_q["volume_bohr3"]
    r = {"h_position_bohr": hp, "h_strain": he, "energies_ha": e}
    r["fd_minus_dE_dy_atom2_ha_bohr"] = -(e["y+"] - e["y-"]) / (2 * hp)
    r["qe_force_y_atom2_ha_bohr"] = base_q["forces_xml_ha_bohr"][1][1]
    r["qe_force_y_atom2_printed_ry_bohr"] = base_q["forces_printed_ry_bohr"][1][1]
    # symmetric shear: dE/dh = Omega (sigma_xy + sigma_yx) d/d... = 2 Omega (1/Omega) dE/deps_xy
    r["fd_dE_deps_xy_over_omega_ha_bohr3"] = (e["exy+"] - e["exy-"]) / (2 * he) / (2 * om)
    r["fd_dE_deps_xx_over_omega_ha_bohr3"] = (e["exx+"] - e["exx-"]) / (2 * he) / om
    r["qe_stress_xml_xy_ha_bohr3"] = base_q["stress_xml_ha_bohr3"][0][1]
    r["qe_stress_xml_xx_ha_bohr3"] = base_q["stress_xml_ha_bohr3"][0][0]
    r["conclusion_force"] = "F_QE = -dE/dR" if (r["fd_minus_dE_dy_atom2_ha_bohr"] * r["qe_force_y_atom2_ha_bohr"] > 0) else "SIGN MISMATCH"
    r["conclusion_stress"] = ("sigma_QE = -(1/Omega) dE/deps (compression positive)"
                              if r["fd_dE_deps_xy_over_omega_ha_bohr3"] * r["qe_stress_xml_xy_ha_bohr3"] < 0 else "SIGN MISMATCH")
    return r


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--check":
        return report(validate(json.load(open(sys.argv[2]))))
    if len(sys.argv) not in (4, 5):
        print(__doc__, file=sys.stderr)
        return 2
    runs, plan_path, out = sys.argv[1:4]
    plan = json.load(open(plan_path))
    res = []
    for p in plan:
        d = f"{runs}/{p['case']}/{p['geom']}"
        q = parse_qe(f"{d}/qe")
        b = parse_baandi(f"{d}/baandi")
        res.append(dict(case=p["case"], geom=p["geom"], plan=p, qe=q, baandi=b, compare=compare(q, b)))
    s = {"schema": "uspp-s4c-oracles-1", "gates": {"force_ha_bohr": GATE_F, "stress_ha_bohr3": GATE_S}, "ry_kbar": RY_KBAR, "runs": res}
    if len(sys.argv) > 4:
        base = next(r for r in res if r["case"] == "uspp-si" and r["geom"] == "ds")["qe"]
        s["qe_signcheck_uspp_si_ds"] = signcheck(sys.argv[4], base)
    json.dump(s, open(out, "w"), indent=1)
    print(f"{'case':10s} {'geom':4s} {'dF max':>9s} {'|F| max':>9s} {'dS max':>9s} {'|S| max':>9s} {'dE':>10s} {'dM':>8s} grid el bands conv")
    for r in res:
        c = r["compare"]
        dm = c.get("moment_diff_mu_b")
        print(f"{r['case']:10s} {r['geom']:4s} {c['max_abs_force_diff_ha_bohr']:9.2e} {c['max_abs_force_ha_bohr']:9.2e} "
              f"{c['max_abs_stress_diff_ha_bohr3']:9.2e} {c['max_abs_stress_ha_bohr3']:9.2e} {c['energy_diff_ha']:10.2e} "
              f"{'' if dm is None else f'{dm:8.4f}':>8s} {c['same_grids']} {c['same_electrons']} {c['same_bands']} "
              f"{r['qe']['converged']}/{r['baandi']['converged']}/{r['baandi']['verification_passed']} "
              f"net B {maxabs([c['baandi_net_force_ha_bohr']]):.1e} Q {maxabs([c['qe_net_force_ha_bohr']]):.1e} dF-mean {c['max_abs_force_diff_baandi_mean_removed_ha_bohr']:.1e} "
              f"units {c['qe_force_print_vs_xml_ha']:.1e} {c['qe_stress_print_vs_xml_ha']:.1e} {c['qe_stress_kbar_vs_ry_kbar']:.2f}")
    if "qe_signcheck_uspp_si_ds" in s:
        print(json.dumps({k: v for k, v in s["qe_signcheck_uspp_si_ds"].items() if k != "energies_ha"}, indent=1))
    return report(validate(s))


if __name__ == "__main__":
    sys.exit(main())
