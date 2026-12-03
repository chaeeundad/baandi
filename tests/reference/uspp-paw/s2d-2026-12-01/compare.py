# S2d: compare one BAANDI USPP run with the QE 7.6 record (#132).
# usage: python3 -I compare.py <qe record dir> <runs dir> <case> [run name]  (<runs dir>/<run>/{input.toml,time.txt,output/results.json}) -> one JSON line
# Energies: fixed occupations: BAANDI energies.total vs QE etot; Fermi-Dirac: BAANDI free energy F = E - TS vs QE etot (which includes demet = -TS).
# Eigenvalues aligned to the HOMO (fixed) or Fermi level (FD) of each code; "converged" bands exclude BAANDI buffer bands (k path band_accuracy.buffer).
import json, sys, re
R, RUNS, case = sys.argv[1:4]; run = sys.argv[4] if len(sys.argv) > 4 else case
q = next(r for r in json.load(open(R + "/summary.json"))["runs"] if r["name"] == case)
qe = json.load(open(f"{R}/eigenvalues/{case}.json"))
D = f"{RUNS}/{run}"; b = json.load(open(D + "/output/results.json")); inp = open(D + "/input.toml").read()
lv = json.loads(re.search(r"lattice_vectors = (\[.*\])", inp).group(1)); nat = inp.count("[[system.atoms]]")
alat = qe["alat_bohr"]; wrap = lambda x: round(x % 1.0, 8) % 1.0
qfrac = lambda kc: tuple(wrap(sum(kc[j] * lv[i][j] for j in range(3)) / alat) for i in range(3))
fd = "band_data" in b
if fd:
    nk, nb = b["band_data"]["shape"][1:]; ev = b["band_data"]["eigenvalues_ha"]
    bk = {tuple(wrap(x) for x in k["fractional"]): (ev[i * nb:(i + 1) * nb], [False] * nb) for i, k in enumerate(b["band_data"]["k_points"])}
    e_b = b["thermodynamics"]["free_energy_ha"]; b_ref = b["occupations"]["chemical_potential"][0]["mu_ha"]
    q_ref = q["xml_fermi_energy_ha"]; ref = "Fermi"; charge = b["occupations"]["number_residual"]
    extra = dict(ts_baandi_ha=-b["thermodynamics"]["entropy_term_ha"], ts_qe_demet_ha=q["xml_total_energy_ha"].get("demet"),
                 internal_energy_baandi_ha=b["thermodynamics"]["internal_energy_ha"], edge_max_fraction=b["occupations"]["edge_max_fraction"])
else:
    bk = {tuple(wrap(x) for x in p["fractional"]): (p["eigenvalues"]["ha"], [a["buffer"] for a in p["band_accuracy"]]) for p in b["kpoints"]["points"]}
    e_b = b["energies"]["total"]["ha"]; ref = "HOMO"; q_ref = q["xml_highestOccupiedLevel_ha"]
    b_ref = max(e for p in b["kpoints"]["points"] for e, f in zip(p["eigenvalues"]["ha"], p["occupations"]) if f > 1e-8)
    charge = b["convergence"]["last_iteration"]["relative_charge_error"] * b["electrons"]; extra = {}
raw = al = alc = alocc = 0.0; worst = None; nbuf = 0
for kq in qe["k_points"]:
    eb, buf = bk[qfrac(kq["k_cart_2pi_over_alat"])]; eq = kq["eigenvalues_ha"]
    for i in range(min(len(eb), len(eq))):
        d1 = abs((eb[i] - b_ref) - (eq[i] - q_ref)); raw = max(raw, abs(eb[i] - eq[i])); al = max(al, d1)
        if buf[i]: nbuf += 1; continue
        if d1 > alc: alc = d1; worst = (qfrac(kq["k_cart_2pi_over_alat"]), i)
        if kq["occupations"][i] > 1e-8: alocc = max(alocc, d1)
e_q = q["xml_total_energy_ha"]["etot"]
out = dict(case=case, run=run, converged=b["convergence"]["converged"], iterations=b["convergence"]["iterations"], qe_iterations=q["iterations"],
           energy_kind="free energy F" if fd else "total energy", e_baandi_ha=e_b, e_qe_ha=e_q, de_cell_ha=e_b - e_q, de_per_atom_ha=(e_b - e_q) / nat, nat=nat,
           ref_level=ref, ref_baandi_ha=b_ref, ref_qe_ha=q_ref, dref_ha=b_ref - q_ref,
           eig_max_abs_diff_raw_ha=raw, eig_max_abs_diff_aligned_all_ha=al, eig_max_abs_diff_aligned_nonbuffer_ha=alc,
           eig_max_abs_diff_aligned_occupied_ha=alocc, worst_aligned_nonbuffer=worst, buffer_band_entries=nbuf, nk_matched=len(qe["k_points"]),
           charge_error_e=charge, augmentation_charge_e=b["uspp"]["augmentation_charge_e"], s_defect=b["uspp"]["max_s_orthonormality_defect"],
           upf_sha_match=all(s["sha256"] == q["upf_sha256"].get(s["path"].split("/")[-1]) for s in b["species"]),
           grids_baandi=[b["uspp"]["dense_grid"], b["uspp"]["smooth_grid"]], grids_qe=[q["dense_grid"]["nr"], (q.get("smooth_grid") or q["dense_grid"])["nr"]],
           wall_s=float(open(D + "/time.txt").read().split()[0]), **extra)
print(json.dumps(out))
