#!/usr/bin/env python3
"""Derive the DEF-BAANDI-003 tables from summary-runs.json (and the fixed-density
one-centre evaluations in one-centre.json). usage: analyze.py EVIDENCE_DIR"""
import json, os, sys
D = sys.argv[1]
R = json.load(open(os.path.join(D, "summary-runs.json")))
HA_MEV = 27211.386245988
NAT = {"ni": 1, "Ni-uspp": 1, "Si-Diamond": 2, "Mg-XO": 2, "Cu-FCC": 1, "Mg-FCC": 1, "Si-XO2": 3}
def F(run): return R[run]["free_energy_ha"]
def split3p(run):
    g = R[run].get("gamma_eigs_ev") or []
    return round(max(g[1:4]) - min(g[1:4]), 5) if len(g) > 4 else None
def symmetric(run):
    g = R[run].get("gamma_eigs_ev") or []
    gaps = [b - a for a, b in zip(g, g[1:]) if b - a < 0.1]
    return round(max(gaps or [0.0]), 5)
out = {}
# 1. reproduction and matched state at V0
t = []
for b, q, note in [("bd_ni_orig_frozen", "qe_ni_orig", "original pair (campaign inputs, frozen binary, QE beta 0.7 nosym)"),
                   ("bd_ni_main_v1.00", "qe_ni_b02", "QE beta 0.2 nosym"),
                   ("bd_ni_main_v1.00", "qe_ni_sym", "QE symmetry on, beta 0.7")]:
    t.append(dict(baandi=b, qe=q, note=note, F_baandi_ha=F(b), F_qe_ha=F(q), dF_ha=F(b) - F(q), dF_mev_atom=(F(b) - F(q)) * HA_MEV,
                  minus_ts_baandi_ha=R[b]["minus_ts_ha"], minus_ts_qe_ha=R[q]["minus_ts_ha"],
                  dE_internal_ha=R[b]["internal_energy_ha"] - R[q]["internal_energy_ha"],
                  qe_gamma_max_near_degenerate_split_ev=symmetric(q.replace("qe_ni_orig", "qe_ni_orig_vhigh")),
                  baandi_gamma_max_near_degenerate_split_ev=symmetric(b), qe_last_negative_rho=R[q].get("last_negative_rho"),
                  qe_iterations=R[q]["iterations"]))
out["ni_v0_pairs"] = t
# 2. three volumes
vols = ["0.97", "1.00", "1.03"]
series = {"baandi_main": "bd_ni_main_v%s", "baandi_0c6a_frozen": "bd_ni_0c6a_v%s", "qe_sym": "qe_ni_sym_v%s",
          "qe_nosym_beta0.2": "qe_ni_b02_v%s", "qe_nosym_beta0.7": "qe_ni_origb07_v%s"}
vt = {}
for k, pat in series.items():
    rows = []
    for v in vols:
        r = R.get(pat % v, {})
        rows.append(dict(vscale=float(v), run=pat % v, volume_bohr3=r.get("volume_bohr3"), F_ha=r.get("free_energy_ha"),
                         converged=r.get("converged"), gamma_3p_split_ev=split3p(pat % v) if r else None,
                         qe_pressure_kbar=r.get("pressure_kbar"), minus_ts_ha=r.get("minus_ts_ha")))
    ok = all(x["F_ha"] is not None and x["converged"] and (x["gamma_3p_split_ev"] or 0) < 1e-3 for x in rows)
    rec = dict(points=rows, valid_symmetric_converged_all=ok)
    if all(x["F_ha"] is not None for x in rows):
        f0 = rows[1]["F_ha"]
        rec["F_minus_F0_ha"] = [x["F_ha"] - f0 for x in rows]
        dv = rows[2]["volume_bohr3"] - rows[0]["volume_bohr3"]
        rec["slope_dF_dV_ha_bohr3"] = (rows[2]["F_ha"] - rows[0]["F_ha"]) / dv
        rec["pressure_from_slope_gpa"] = -rec["slope_dF_dV_ha_bohr3"] * 29421.02648438959
        rec["second_difference_ha"] = rows[0]["F_ha"] + rows[2]["F_ha"] - 2 * f0
    vt[k] = rec
out["ni_three_volumes"] = vt
b, q = vt["baandi_main"], vt["qe_sym"]
out["ni_three_volumes_baandi_minus_qe_sym"] = dict(
    raw_dF_ha=[x["F_ha"] - y["F_ha"] for x, y in zip(b["points"], q["points"])],
    aligned_d_F_minus_F0_ha=[x - y for x, y in zip(b["F_minus_F0_ha"], q["F_minus_F0_ha"])],
    aligned_d_F_minus_F0_mev_atom=[(x - y) * HA_MEV for x, y in zip(b["F_minus_F0_ha"], q["F_minus_F0_ha"])],
    slope_ratio=b["slope_dF_dV_ha_bohr3"] / q["slope_dF_dV_ha_bohr3"],
    d_slope_ha_bohr3=b["slope_dF_dV_ha_bohr3"] - q["slope_dF_dV_ha_bohr3"],
    d_pressure_gpa=b["pressure_from_slope_gpa"] - q["pressure_from_slope_gpa"],
    second_difference_ratio=b["second_difference_ha"] / q["second_difference_ha"])
# 3. ecutrho scan (ecutwfc 50)
es = []
for ecr in [200, 300, 400, 600, 800]:
    bb = "bd_ni_main_ecr%d" % ecr if ecr != 400 else "bd_ni_main_v1.00"
    qq = "qe_ni_b02_ecr%d" % ecr if ecr != 400 else "qe_ni_b02"
    es.append(dict(ecutrho_ry=ecr, baandi=bb, qe=qq, F_baandi_ha=F(bb), F_qe_ha=F(qq), dF_ha=F(bb) - F(qq),
                   qe_symmetric=split3p(qq) is not None and split3p(qq) < 1e-3, dense_grid_baandi=R[bb].get("dense_grid"),
                   dense_grid_qe=R[qq].get("grids", {}).get("Dense")))
out["ni_ecutrho_scan_pbe"] = es
# 4. LDA (PZ) override, same UPF
lda = []
for bb, qq, lab in [("bd_ni_main_lda_pz", "qe_ni_lda_pz_sym", "50/400"), ("bd_ni_main_lda_pz_ecw40", "qe_ni_lda_pz_sym_ecw40", "40/400"),
                    ("bd_ni_main_lda_pz_ecw60", "qe_ni_lda_pz_sym_ecw60", "60/400"), ("bd_ni_main_lda_pz_ecr800", "qe_ni_lda_pz_sym_ecr800", "50/800")]:
    if bb in R and qq in R and R[bb].get("free_energy_ha") is not None and R[qq].get("free_energy_ha") is not None:
        lda.append(dict(cutoffs_ry=lab, baandi=bb, qe=qq, F_baandi_ha=F(bb), F_qe_ha=F(qq), dF_ha=F(bb) - F(qq),
                        d_one_centre_ha=R[bb]["paw_one_centre_total_ha"] - R[qq]["paw_one_centre_total_ha"]))
out["ni_lda_pz_override"] = lda
# 5. regenerated datasets (ld1.x 7.6, same generation input, radial mesh dx varied)
rg = []
for dx in ["0.0125", "0.008", "0.00625", "0.005"]:
    bb, qq = "bd_ni_main_regen" + dx, "qe_ni_sym_regen" + dx
    row = dict(dx=float(dx), F_baandi_ha=F(bb), F_qe_ha=F(qq), dF_pbe_ha=F(bb) - F(qq),
               d_one_centre_pbe_ha=R[bb]["paw_one_centre_total_ha"] - R[qq]["paw_one_centre_total_ha"])
    bl, ql = "bd_ni_main_lda_pz_regen" + dx, "qe_ni_lda_pz_sym_regen" + dx
    if bl in R and ql in R:
        row["dF_lda_pz_ha"] = F(bl) - F(ql)
    rg.append(row)
out["ni_regenerated_dataset_mesh"] = rg
# 6. ferromagnetic diagnostic
fm = dict(baandi="bd_ni_main_fm", qe="qe_ni_fm_sym", F_baandi_ha=F("bd_ni_main_fm"), F_qe_ha=F("qe_ni_fm_sym"),
          dF_ha=F("bd_ni_main_fm") - F("qe_ni_fm_sym"), moment_baandi=R["bd_ni_main_fm"]["magnetization"]["moment_mu_b"],
          abs_moment_baandi=R["bd_ni_main_fm"]["magnetization"]["absolute_moment_mu_b"],
          moment_qe_printed=R["qe_ni_fm_sym"].get("total_magnetization_bohr_mag"), abs_moment_qe_printed=R["qe_ni_fm_sym"].get("absolute_magnetization_bohr_mag"),
          minus_ts_baandi_ha=R["bd_ni_main_fm"]["minus_ts_ha"], minus_ts_qe_ha=R["qe_ni_fm_sym"]["minus_ts_ha"],
          fm_minus_nm_baandi_ha=F("bd_ni_main_fm") - F("bd_ni_main_v1.00"), fm_minus_nm_qe_ha=F("qe_ni_fm_sym") - F("qe_ni_sym"),
          qe_nosym_beta02_converged=R["qe_ni_fm_b02"]["converged"])
out["ni_ferromagnetic_diagnostic"] = fm
# 7. six PAW systems + USPP control
sysrows = []
for n in ["Mg-XO", "Mg-FCC", "Si-XO2", "Si-Diamond", "Cu-FCC", "ni"]:
    b0 = "bd_%s_main_v1.00" % n
    qo = "qe_%s_orig_vhigh" % n
    qs = "qe_%s_sym" % n
    na = NAT[n]
    row = dict(system=n if n != "ni" else "Ni-FCC", atoms=na, F_baandi_main_ha=F(b0), F_qe_original_ha=F(qo), F_qe_sym_ha=F(qs),
               dF_vs_qe_original_mev_atom=(F(b0) - F(qo)) * HA_MEV / na, dF_vs_qe_sym_mev_atom=(F(b0) - F(qs)) * HA_MEV / na,
               qe_original_gamma_max_near_degenerate_split_ev=symmetric(qo), baandi_converged=R[b0]["converged"],
               baandi_verification_passed=(R[b0].get("verification_record") or {}).get("passed"),
               baandi_moment_mu_b=(R[b0].get("magnetization") or {}).get("moment_mu_b"), qe_nspin=1,
               baandi_iterations=R[b0]["iterations"], qe_original_iterations=R[qo]["iterations"],
               wall_baandi=R[b0].get("wall_clock"), wall_qe_original=R[qo].get("wall_clock"))
    bs = ["bd_%s_main_v%s" % (n, v) for v in vols]
    if all(x in R and R[x].get("free_energy_ha") is not None for x in bs):
        fb = [F(x) for x in bs]
        row["baandi_F_minus_F0_ha"] = [x - fb[1] for x in fb]
        for qk in ["qe_%s_sym_v%s", "qe_%s_orig_v%s"]:
            qsr = [(qk % (n, v)) if v != "1.00" else (qs if "sym" in qk else qo) for v in vols]
            if all(x in R and R[x].get("free_energy_ha") is not None and R[x].get("converged") for x in qsr):
                fq = [F(x) for x in qsr]
                key = "sym" if "sym" in qk else "original"
                row["qe_%s_F_minus_F0_ha" % key] = [x - fq[1] for x in fq]
                row["aligned_diff_vs_qe_%s_mev_atom" % key] = [((a - fb[1]) - (c - fq[1])) * HA_MEV / na for a, c in zip(fb, fq)]
                row["second_difference_ratio_vs_qe_%s" % key] = (fb[0] + fb[2] - 2 * fb[1]) / (fq[0] + fq[2] - 2 * fq[1])
    sysrows.append(row)
out["six_paw_systems"] = sysrows
out["uspp_ni_control"] = dict(F_baandi_main_ha=F("bd_Ni-uspp_main"), F_qe_ha=F("qe_Ni-uspp_orig"),
                              dF_mev_atom=(F("bd_Ni-uspp_main") - F("qe_Ni-uspp_orig")) * HA_MEV,
                              baandi_verification_passed=(R["bd_Ni-uspp_main"].get("verification_record") or {}).get("passed"),
                              qe_gamma_max_near_degenerate_split_ev=symmetric("qe_Ni-uspp_orig"))
# 8. QE Pulay estimate (ecutwfc 45/50/55 at ecutrho 400, symmetry on)
e = {k: F("qe_ni_sym_ecw%d" % k if k != 50 else "qe_ni_sym_v1.00") for k in (45, 50, 55)}
dEdE = (e[55] - e[45]) / 10.0
out["qe_pulay_estimate"] = dict(F_ha=e, dF_dEcut_ha_per_ry=dEdE,
                                pulay_pressure_estimate_kbar=(2.0 / 3.0) * 50.0 * dEdE / R["qe_ni_sym_v1.00"]["volume_bohr3"] * 294210.2648438959,
                                qe_analytic_pressure_kbar=R["qe_ni_sym_v1.00"].get("pressure_kbar"),
                                note="P_Pulay ~ (2/3)(Ecut/V) dE/dEcut with E in Ha, Ecut in Ry, V in bohr^3, 1 Ha/bohr^3 = 294210.26 kbar; estimate only")
json.dump(out, open(os.path.join(D, "derived.json"), "w"), indent=1)
print(json.dumps(out, indent=1)[:200])
