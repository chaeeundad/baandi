#!/usr/bin/env python3
"""USPP-S4c: compare BAANDI and QE 7.6 forces and stress; write summary.json.

usage: compare.py <runs dir> <plan.json> <out summary.json> [<signcheck runs dir>]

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


if __name__ == "__main__":
    main()
