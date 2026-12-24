#!/usr/bin/env python3
"""Derive the residual-chase tables (BAANDI - QE free energies, Ha) from runs.json and the
one-centre outputs. usage: derive_residual.py RECORD_DIR  (writes derived.json)"""
import json, os, re, sys
D = sys.argv[1]
r = json.load(open(os.path.join(D, "runs.json")))
F = lambda k: r[k]["free_energy_ha"]
diff = lambda b, q: None if r[q]["free_energy_ha"] is None else F(b) - F(q)
out = {"units": "Ha; BAANDI - QE 7.6 Mermin free energy unless stated"}
out["ni_paw_lda_pz"] = {
    "main_ecw40": diff("bd_ni_main_lda_pz_ecw40", "qe_ni_lda_pz_sym_ecw40"),
    "main_ecw50": diff("bd_ni_main_lda_pz", "qe_ni_lda_pz_sym"),
    "main_ecw60": diff("bd_ni_main_lda_pz_ecw60", "qe_ni_lda_pz_sym_ecw60"),
    "main_ecw50_ecutrho800": diff("bd_ni_main_lda_pz_ecr800", "qe_ni_lda_pz_sym_ecr800"),
    "fix_ecw50": diff("bd_ni_fix_lda_pz", "qe_ni_lda_pz_sym")}
us = {}
for E in (40, 50, 60):
    us["ecw%d" % E] = {
        "main_lda_pz": diff("bd_ni_us_lda_pz_ecw%d" % E, "qe_ni_us_lda_pz_ecw%d" % E),
        "main_lda_pz_q_stored": diff("bd_ni_us_lda_pz_ecw%d_qstored" % E, "qe_ni_us_lda_pz_ecw%d" % E),
        "main_pbe": diff("bd_ni_us_pbe_ecw%d" % E, "qe_ni_us_pbe_ecw%d" % E),
        "main_lda_pz_beta_tail_zeroed_both": diff("bd_ni_uscut_lda_pz_ecw%d" % E, "qe_ni_uscut_lda_pz_ecw%d" % E),
        "qe_tail_zeroed_minus_qe_original": F("qe_ni_uscut_lda_pz_ecw%d" % E) - F("qe_ni_us_lda_pz_ecw%d" % E),
        "fix_lda_pz": diff("bd_ni_usfix_lda_pz_ecw%d" % E, "qe_ni_us_lda_pz_ecw%d" % E)}
for E in (40, 50):
    us["ecw%d" % E]["main_lda_pz_smooth30"] = diff("bd_ni_us_lda_pz_ecw%d_s30" % E, "qe_ni_us_lda_pz_ecw%d_s30" % E)
out["ni_uspp_twin"] = us
out["ni_paw_beta_tail_zeroed_both_main"] = {
    "beyond_cutoff_radius_index_866_lda_pz": diff("bd_ni_pawcut_lda_pz", "qe_ni_pawcut_lda_pz"),
    "beyond_cutoff_radius_index_866_pbe": diff("bd_ni_pawcut_pbe", "qe_ni_pawcut_pbe"),
    "beyond_iraug_874_lda_pz": diff("bd_ni_pawcut874_lda_pz", "qe_ni_pawcut874_lda_pz"),
    "beyond_iraug_874_pbe": diff("bd_ni_pawcut874_pbe", "qe_ni_pawcut874_pbe"),
    "qe_874_zeroed_minus_qe_original_lda_pz": F("qe_ni_pawcut874_lda_pz") - F("qe_ni_lda_pz_sym"),
    "qe_866_zeroed_minus_qe_original_lda_pz": F("qe_ni_pawcut_lda_pz") - F("qe_ni_lda_pz_sym")}
out["gbrv_ni_uspp_control"] = {
    "main_35": diff("bd_Ni-uspp_ecw35", "qe_Ni-uspp_ecw35"), "main_45": diff("bd_Ni-uspp_main", "qe_Ni-uspp_orig"),
    "main_55": diff("bd_Ni-uspp_ecw55", "qe_Ni-uspp_ecw55"), "fix_45": diff("bd_Ni-uspp_fix", "qe_Ni-uspp_orig")}
vol = {}
for s in ("ni", "Mg-FCC", "Si-XO2", "Cu-FCC", "Mg-XO", "Si-Diamond"):
    q = (lambda v: "qe_ni_sym_v%s" % v) if s == "ni" else (lambda v, s=s: "qe_%s_sym" % s if v == "1.00" else "qe_%s_sym_v%s" % (s, v))
    row = {}
    for tag in ("main", "fix"):
        b = lambda v: "bd_%s_%s_v%s" % (s, tag, v)
        raw = [diff(b(v), q(v)) for v in ("0.97", "1.00", "1.03")]
        row[tag] = {"raw_0.97_1.00_1.03": raw, "aligned_to_V0_0.97_1.03": [raw[0] - raw[1], raw[2] - raw[1]]}
    row["fix_minus_main_V0"] = F("bd_%s_fix_v1.00" % s) - F("bd_%s_main_v1.00" % s)
    vol[s] = row
out["three_volumes_symmetric_qe"] = vol
fm = lambda k: r[k].get("magnetization", {}).get("moment_mu_b") if r[k]["code"] == "baandi" else r[k].get("total_magnetization_bohr_mag")
out["ni_fm"] = {"main": diff("bd_ni_main_fm", "qe_ni_fm_sym"), "fix": diff("bd_ni_fix_fm", "qe_ni_fm_sym"),
                "moment_main": fm("bd_ni_main_fm"), "moment_fix": fm("bd_ni_fix_fm"), "moment_qe": fm("qe_ni_fm_sym")}
it = {}
for m in (1, 2, 4):
    it["pbe_x%d" % m] = {"baandi": F("bd_ni_fix_interp_x%d" % m), "qe": r["qe_ni_sym_interp_x%d" % m]["free_energy_ha"],
                        "qe_exit_code": r["qe_ni_sym_interp_x%d" % m]["exit_code"], "diff": diff("bd_ni_fix_interp_x%d" % m, "qe_ni_sym_interp_x%d" % m)}
it["lda_pz_x1"] = diff("bd_ni_fix_lda_pz", "qe_ni_lda_pz_sym")
it["lda_pz_x2"] = diff("bd_ni_fix_lda_pz_interp_x2", "qe_ni_lda_pz_sym_interp_x2")
it["uspp_lda_pz_ecw50_x1"] = diff("bd_ni_usfix_lda_pz_ecw50", "qe_ni_us_lda_pz_ecw50")
it["uspp_lda_pz_ecw50_x2"] = diff("bd_ni_usfix_lda_pz_ecw50_interp_x2", "qe_ni_us_lda_pz_ecw50_interp_x2")
it["shift_x1_to_x2"] = {
    "baandi_pbe": F("bd_ni_fix_interp_x2") - F("bd_ni_fix_interp_x1"), "qe_pbe": F("qe_ni_sym_interp_x2") - F("qe_ni_sym_interp_x1"),
    "baandi_lda_pz": F("bd_ni_fix_lda_pz_interp_x2") - F("bd_ni_fix_lda_pz"), "qe_lda_pz": F("qe_ni_lda_pz_sym_interp_x2") - F("qe_ni_lda_pz_sym"),
    "baandi_uspp": F("bd_ni_usfix_lda_pz_ecw50_interp_x2") - F("bd_ni_usfix_lda_pz_ecw50"), "qe_uspp": F("qe_ni_us_lda_pz_ecw50_interp_x2") - F("qe_ni_us_lda_pz_ecw50")}
out["interpolated_mesh_scf"] = it
oc = {}
for m in (1, 2, 4):
    t = open(os.path.join(D, "one-centre", "baandi_interp_x%d_qe_sym_rhoij_pbe.out" % m)).read()
    o = open(os.path.join(D, "one-centre", "oracle_interp_x%d_qe_sym_rhoij.out" % m)).read()
    oc["x%d" % m] = {"baandi_dXC": float(re.search(r"dXC (\S+)", t).group(1)), "baandi_total": float(re.search(r"total (\S+)", t).group(1)),
                     "oracle_pbe_mod_dXC": float(re.search(r"pbe_mod\s+AE \S+ PS \S+ Delta (\S+)", o).group(1)),
                     "oracle_points": int(re.search(r"points (\d+)", o).group(1))}
out["one_centre_fixed_qe_rhoij_interpolated_mesh"] = oc
fd = {}
for f in ("dij_fd_pbe_qe_sym_rhoij.out", "dij_fd_ldapz_qe_lda_sym_rhoij.out"):
    fd[f] = float(re.search(r"max \|fd - analytic\| (\S+)", open(os.path.join(D, "one-centre", f)).read()).group(1))
out["dij_paw_finite_difference_max_abs_ha"] = fd
json.dump(out, open(os.path.join(D, "derived.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
