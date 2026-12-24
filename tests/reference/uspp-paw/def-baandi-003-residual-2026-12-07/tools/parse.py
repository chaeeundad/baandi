#!/usr/bin/env python3
"""Parse BAANDI results.json(.gz) or QE pw.x output into one JSON line.
usage: parse.py RUNDIR [RUNDIR...]"""
import json, sys, os, re, gzip, hashlib
HA_EV = 27.211386245988
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
def baandi(d):
    p = os.path.join(d, "out", "results.json")
    f = gzip.open(p + ".gz") if not os.path.exists(p) else open(p)
    r = json.load(f)
    en = r["energies"]; pa = en.get("paw", {})
    b = r["band_data"]; nb = b["shape"][2]
    occ = r["occupations"]
    ea = r.get("energy_audit", {})
    out = dict(code="baandi", run=os.path.basename(d),
        free_energy_ha=ea.get("free_energy_direct_ha"), internal_energy_ha=en["total"]["ha"],
        minus_ts_ha=ea.get("free_energy_direct_ha") - en["total"]["ha"] if ea.get("free_energy_direct_ha") is not None else None,
        paw_one_centre_total_ha=pa.get("one_center_total_ha"), paw_one_centre_hartree_ha=pa.get("one_center_hartree_ha"),
        paw_one_centre_xc_ha=pa.get("one_center_xc_ha"),
        hartree_ha=en["hartree"]["ha"], xc_ha=en["xc"]["ha"], ewald_ha=en["ewald"]["ha"],
        converged=r["convergence"]["converged"], iterations=r["convergence"]["iterations"],
        verification=r.get("execution", {}).get("verification"),
        mu_ha=occ["chemical_potential"][0]["mu_ha"] if occ.get("chemical_potential") else None,
        gamma_eigs_ev=[round(x * HA_EV, 5) for x in b["eigenvalues_ha"][:nb]] if b["k_points"][0]["fractional"] == [0.0, 0.0, 0.0] else None,
        n_k=len(b["k_points"]), n_bands=nb, spin_channels=b["shape"][0],
        dense_grid=r.get("dual_density_grid", {}).get("dense_fft_grid") or r.get("preflight", {}).get("fft_grid"),
        smooth_grid=r.get("dual_density_grid", {}).get("smooth_fft_grid"),
        volume_bohr3=r["preflight"]["structure"]["review"]["volume_bohr3"],
        input_sha256=sha(os.path.join(d, "input.toml")),
        binary_sha256=open(os.path.join(d, "binary.sha256")).read().split()[0] if os.path.exists(os.path.join(d, "binary.sha256")) else None)
    mag = r.get("magnetization") or r.get("spin")
    if mag is not None:
        out["magnetization"] = mag if not isinstance(mag, dict) else {k: v for k, v in mag.items() if not isinstance(v, list)}
    vr = r.get("verification") or r.get("fixed_point_verification")
    if isinstance(vr, dict):
        out["verification_record"] = {k: v for k, v in vr.items() if not isinstance(v, (list, dict))}
    return out
def qe(d):
    t = open(os.path.join(d, "qe.out"), errors="replace").read()
    g = lambda pat: [float(x) for x in re.findall(pat, t, re.M)]
    F = g(r"^!\s+total energy\s+=\s+(-?\d+\.\d+) Ry")
    ts = g(r"smearing contrib. \(-TS\)\s+=\s+(-?\d+\.\d+) Ry")
    out = dict(code="qe", run=os.path.basename(d), free_energy_ha=F[-1] / 2 if F else None,
               minus_ts_ha=ts[-1] / 2 if ts else None)
    if F and ts: out["internal_energy_ha"] = (F[-1] - ts[-1]) / 2
    for key, pat in [("one_electron", "one-electron contribution"), ("hartree", "hartree contribution"), ("xc", "xc contribution"),
                     ("ewald", "ewald contribution"), ("paw_one_centre_total", "one-center paw contrib."),
                     ("paw_h_ae", "-> PAW hartree energy AE"), ("paw_h_ps", "-> PAW hartree energy PS"),
                     ("paw_xc_ae", "-> PAW xc energy AE"), ("paw_xc_ps", "-> PAW xc energy PS")]:
        v = g(r"%s\s+=\s+(-?\d+\.\d+) Ry" % re.escape(pat))
        if v: out[key + "_ry_printed"] = v[-1]
    if "paw_one_centre_total_ry_printed" in out: out["paw_one_centre_total_ha"] = out["paw_one_centre_total_ry_printed"] / 2
    it = re.findall(r"convergence has been achieved in\s+(\d+) iterations", t)
    out["converged"] = bool(it); out["iterations"] = int(it[-1]) if it else None
    ef = g(r"the Fermi energy is\s+(-?\d+\.\d+) ev")
    out["fermi_ev"] = ef[-1] if ef else None
    p = g(r"total\s+stress\s+\(Ry/bohr\*\*3\)\s+\(kbar\)\s+P=\s*(-?\d+\.\d+)")
    if p: out["pressure_kbar"] = p[-1]
    m = g(r"total magnetization\s+=\s+(-?\d+\.\d+) Bohr mag/cell")
    if m: out["total_magnetization_bohr_mag"] = m[-1]
    ab = g(r"absolute magnetization\s+=\s+(-?\d+\.\d+) Bohr mag/cell")
    if ab: out["absolute_magnetization_bohr_mag"] = ab[-1]
    nr = g(r"negative rho \(up, down\):\s+(\S+)")
    out["last_negative_rho"] = nr[-1] if nr else None
    i = t.rfind("End of self-consistent")
    if i < 0: i = t.rfind("End of band structure")
    mm = re.search(r"k = 0\.0000 0\.0000 0\.0000 \(\s*\d+ PWs\)\s+bands \(ev\):\s+([-\d\.\s]+?)\n\s*\n\s*(occupation|k =|the Fermi)", t[i:]) if i >= 0 else None
    if mm: out["gamma_eigs_ev"] = [float(x) for x in re.findall(r"-?\d+\.\d+", mm.group(1))]
    nk = re.search(r"number of k points=\s+(\d+)", t); out["n_k"] = int(nk.group(1)) if nk else None
    grids = re.findall(r"(Dense|Smooth)\s+grid:.*FFT dimensions: \(\s*(\d+),\s*(\d+),\s*(\d+)\)", t)
    out["grids"] = {k: [int(a), int(b), int(c)] for k, a, b, c in grids}
    vol = g(r"unit-cell volume\s+=\s+(\d+\.\d+) \(a\.u\.\)\^3"); out["volume_bohr3"] = vol[0] if vol else None
    out["input_sha256"] = sha(os.path.join(d, "qe.in"))
    return out
for d in sys.argv[1:]:
    d = d.rstrip("/")
    try:
        rec = qe(d) if os.path.exists(os.path.join(d, "qe.out")) else baandi(d)
    except Exception as e:
        rec = dict(run=os.path.basename(d), error=repr(e))
    print(json.dumps(rec))
