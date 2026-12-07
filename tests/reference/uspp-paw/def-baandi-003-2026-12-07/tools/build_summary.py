#!/usr/bin/env python3
"""Merge summary-runs.json, derived.json, the fixed-density one-centre evaluations and
provenance into summary.json. usage: build_summary.py EVIDENCE_DIR"""
import json, os, re, sys
D = sys.argv[1]
runs = json.load(open(os.path.join(D, "summary-runs.json")))
derived = json.load(open(os.path.join(D, "derived.json")))
def baandi_eval(fn):
    t = open(os.path.join(D, "one-centre", fn)).read()
    m = re.search(r"E_H AE (\S+) PS (\S+) dH (\S+) \| E_xc AE (\S+) PS (\S+) dXC (\S+) \| total (\S+)", t)
    k = ["E_H_AE", "E_H_PS", "dH", "E_xc_AE", "E_xc_PS", "dXC", "total"]
    return {a + "_ha": float(b) for a, b in zip(k, m.groups())}
def oracle(fn):
    t = open(os.path.join(D, "one-centre", fn)).read(); o = {}
    for key in ("pbe_mod", "pbe_qe", "pbe_radial_only", "lda_pw92_mod"):
        m = re.search(r"%s\s+AE (\S+) PS (\S+) Delta (\S+)" % key, t)
        o[key] = dict(E_xc_AE_ha=float(m.group(1)), E_xc_PS_ha=float(m.group(2)), dXC_ha=float(m.group(3)))
    o["points"] = int(re.search(r"points (\d+)", t).group(1)); o["r_end_bohr"] = float(re.search(r"r_end (\S+)\)", t).group(1))
    return o
def qe_lines(run):
    r = runs[run]
    return dict(dH_ha=(r["paw_h_ae_ry_printed"] + r["paw_h_ps_ry_printed"]) / 2, dXC_ha=(r["paw_xc_ae_ry_printed"] + r["paw_xc_ps_ry_printed"]) / 2,
                E_xc_AE_ha=r["paw_xc_ae_ry_printed"] / 2, E_xc_PS_ha=-r["paw_xc_ps_ry_printed"] / 2,
                total_ha=r["paw_one_centre_total_ry_printed"] / 2,
                check_lines_sum_minus_total_ry=r["paw_h_ae_ry_printed"] + r["paw_h_ps_ry_printed"] + r["paw_xc_ae_ry_printed"] + r["paw_xc_ps_ry_printed"] - r["paw_one_centre_total_ry_printed"])
oc = []
for lab, qrun, rho, bfile, ofile in [
        ("PBE, QE nosym beta 0.2 rho_ij", "qe_ni_b02", "qe_ni_rhoij_baandi_order.txt", "baandi_at_qe_b02_rhoij_pbe.out", "oracle_ni_default.out"),
        ("PBE, QE symmetric rho_ij", "qe_ni_sym", "qe_ni_sym_rhoij_baandi_order.txt", "baandi_at_qe_sym_rhoij_pbe.out", "oracle_ni_sym_rhoij.out"),
        ("LDA-PZ, QE symmetric rho_ij", "qe_ni_lda_pz_sym_keep", "qe_ni_lda_pz_sym_rhoij_baandi_order.txt", "baandi_at_qe_lda_sym_rhoij_ldapz.out", None)]:
    b = baandi_eval(bfile); q = qe_lines(qrun)
    row = dict(case=lab, qe_run=qrun, rho_ij_file="one-centre/" + rho, baandi=b, qe_printed=q,
               baandi_minus_qe_dH_ha=b["dH_ha"] - q["dH_ha"], baandi_minus_qe_dXC_ha=b["dXC_ha"] - q["dXC_ha"],
               baandi_minus_qe_total_ha=b["total_ha"] - q["total_ha"])
    if ofile:
        o = oracle(ofile); row["oracle"] = o
        row["baandi_minus_oracle_pbe_mod_dXC_ha"] = b["dXC_ha"] - o["pbe_mod"]["dXC_ha"]
        row["qe_minus_oracle_pbe_mod_dXC_ha"] = q["dXC_ha"] - o["pbe_mod"]["dXC_ha"]
    oc.append(row)
oc_radius = {f: oracle(f) for f in ("oracle_ni_default.out", "oracle_ni_p950.out", "oracle_ni_p1050.out") if os.path.exists(os.path.join(D, "one-centre", f))}
ld1 = {}
for line in open(os.path.join(D, "ld1", "ae_energies.txt")):
    p = line.split()
    if len(p) == 3: ld1[p[0]] = dict(Etot_ha=float(p[1]), Exc_ha=float(p[2]))
sha = {}
for line in open(os.path.join(D, "sha256.txt")):
    h, p = line.split()
    p = p.replace("/scr/mino/rustdft/qe76-uspp-paw/pseudo-psl", "<PSEUDO_PSL>").replace("/scr/mino/rustdft/qe76-uspp-paw/pseudo-gbrv", "<PSEUDO_GBRV>")
    p = p.replace("pseudo-regen/", "<PSEUDO_REGEN>/")
    sha[p] = h
meta = dict(
    schema="def-baandi-003-record-1", written_by="claude-subagent for claude-main", date="2026-12-07", machine="dev08 (2 x Xeon Gold 6230, Open MPI 5.0.8, MKL 2026.1)",
    commits=dict(frozen_campaign="0c6a720d53381bdc293229de8aeda7c317992b29", main="c812f6a84c98cc89098a324470c6492d549cf650"),
    binaries={"baandi-0c6a720d (campaign frozen, used for bd_ni_orig_frozen and bd_ni_0c6a_v*)": sha.get("/scr/mino/baandi-verification-campaign/bin/baandi-0c6a720d"),
              "baandi 0c6a720d rebuilt here (bd_ni_orig_build0c6a)": sha.get("target-0c6a/release/baandi"),
              "baandi main c812f6a8 (all bd_*_main*)": sha.get("target-main/release/baandi"),
              "paw_xc_at_rhoij example (tools/paw_xc_at_rhoij.rs on c812f6a8)": sha.get("target-main/release/examples/paw_xc_at_rhoij"),
              "QE 7.6 pw.x": sha.get("/scr/mino/oracles/qe-7.6/bin/pw.x"), "QE 7.6 ld1.x": sha.get("/scr/mino/oracles/qe-7.6/atomic/src/ld1.x")},
    build="cargo 1.99.1, cargo build --release -p dft-cli --features mkl,mpi,dftd3 (MPICC = Open MPI mpicc)",
    upf_sha256={k: v for k, v in sha.items() if k.endswith(".UPF")},
    commands=dict(qe="mpirun -np 4 --map-by pe-list=<4 cores>:ordered --bind-to core pw.x -nk 4 -in qe.in (OMP/MKL threads 1)",
                  baandi="mpirun -np 8 --map-by pe-list=<8 cores>:ordered --bind-to core baandi run input.toml --output-dir out --no-progress (threads 1, no BAANDI_* variables)",
                  exact_per_run="runs.<name>.command"),
    units="Ha unless the key says otherwise; F = Mermin free energy (QE '!' total energy; BAANDI energy_audit.free_energy_direct_ha); minus_ts_ha = -TS reported separately; meV/atom = Ha x 27211.386245988 / atoms",
    upf_files_committed=False)
out = dict(meta=meta, derived=derived, one_centre_fixed_density=oc, oracle_integration_radius_check=oc_radius,
           ld1_all_electron_ni=ld1, runs=runs)
json.dump(out, open(os.path.join(D, "summary.json"), "w"), indent=1, sort_keys=False)
print("summary.json written:", len(runs), "runs")
for r in oc:
    print(r["case"], "B-Q dXC %.4e dH %.4e total %.4e" % (r["baandi_minus_qe_dXC_ha"], r["baandi_minus_qe_dH_ha"], r["baandi_minus_qe_total_ha"]),
          "B-O %s Q-O %s" % (r.get("baandi_minus_oracle_pbe_mod_dXC_ha"), r.get("qe_minus_oracle_pbe_mod_dXC_ha")))
