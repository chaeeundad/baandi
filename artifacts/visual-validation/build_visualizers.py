#!/usr/bin/env python3
"""Build the per-item visual validation reports and pages.

Written by: claude-subagent (for claude-main), 2026-11-30.

Every number below is copied from recorded evidence (repository records on
main, PR comments); the source is named next to each block. Repository
records are read directly where they exist. Nothing is computed except
differences, ratios and maxima of recorded numbers.

Usage (from the repository root):
    python3 -I artifacts/visual-validation/build_visualizers.py
Writes artifacts/visual-validation/<slug>.json, <slug>.html and index.html
from artifacts/visual-validation-template.html.
"""
import html
import json
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "artifacts", "visual-validation")
TEMPLATE = os.path.join(ROOT, "artifacts", "visual-validation-template.html")
REPO = "https://github.com/chaeeundad/baandi"
BLOB = REPO + "/blob/main/"
SCHEMA = "baandi-visual-validation-1"
BOHR_PER_ANGSTROM = 1.0 / 0.529177210903


def pr(n, comment=None):
    return f"{REPO}/pull/{n}" + (f"#issuecomment-{comment}" if comment else "")


def load(rel):
    with open(os.path.join(ROOT, rel)) as fh:
        return json.load(fh)


def metric(name, unit, error=None, tolerance=None, evidence=None, status=None, **extra):
    m = {"name": name, "unit": unit}
    if error is not None:
        m["error"] = error
    if tolerance is not None:
        m["tolerance"] = tolerance
    if status:
        m["status"] = status
    elif error is not None and tolerance is not None and error >= 0 and tolerance >= 0:
        m["status"] = "PASS" if error <= tolerance else "FAIL"  # same rule as gates() in the template
    else:
        m["status"] = "NOT RUN"
    if evidence:
        m["evidence"] = evidence
    m.update(extra)
    return m


# ---------------------------------------------------------------- 1. #59 DFTU-1
def dftu():
    ev_readme = BLOB + "tests/reference/hubbard/README.md"
    ev_gate = pr(59, 7271349828)
    ev_final = pr(59, 7278545877)
    M = []
    # Level 1, Mac, synthetic fixtures (tests/reference/hubbard/README.md)
    M += [
        metric("L1 item 1: U = 0 bit-identical to no [hubbard] (differing bits)", "bits", 0, 0, ev_readme),
        metric("L1 item 2: matrix oracle, occupation n (max abs)", "abs", 5.6e-17, 1e-12, ev_readme),
        metric("L1 item 2: matrix oracle, R_U (max abs)", "Ha", 5.6e-17, 1e-12, ev_readme),
        metric("L1 item 3: unitary invariance dE", "Ha", 1.1e-16, 1e-12, ev_readme),
        metric("L1 item 3: unitary covariance dV", "Ha", 1.2e-16, 1e-12, ev_readme),
        metric("L1 item 4: E_U finite difference vs V", "Ha", 3.2e-13, 1e-10, ev_readme),
        metric("L1 item 5: orbital FD, best step (unit-norm direction)", "rel", 9.0e-10, 1e-9, ev_readme),
        metric("L1 item 6: operator block vs band", "rel", 8.9e-16, 1e-13, ev_readme),
        metric("L1 item 6: operator Hermiticity", "rel", 1.8e-15, 1e-13, ev_readme),
        metric("L1 item 6: operator expectation", "rel", 7.3e-16, 1e-13, ev_readme),
        metric("L1 item 7: projector orthonormality", "abs", 2.2e-15, 1e-12, ev_readme),
        metric("L1 item 7: projector eigenvalue excess above 1", "abs", 1.8e-15, 1e-12, ev_readme),
        metric("L1 item 8: gauge", "abs", 8.9e-16, 1e-12, ev_readme),
        metric("L1 item 9: unpolarized = zero-moment collinear, dF", "Ha", 6.5e-13, 1e-10, ev_readme),
        metric("L1 item 9: n_up - n_down", "abs", 0, 1e-12, ev_readme),
        metric("L1 item 10: symmetry cubic 8->4 k, E", "Ha", 4.3e-14, 1e-10, ev_readme),
        metric("L1 item 10: symmetry cubic, n", "abs", 4.9e-11, 1e-9, ev_readme),
        metric("L1 item 10: symmetry cubic, moments", "mu_B", 4.9e-11, 1e-9, ev_readme),
        metric("L1 item 10: symmetry tetragonal 8->6 k, E", "Ha", 7.1e-15, 1e-10, ev_readme),
        metric("L1 item 10: symmetry tetragonal, n", "abs", 2.4e-11, 1e-9, ev_readme),
        metric("L1 item 10: symmetry tetragonal, moments", "mu_B", 1.6e-13, 1e-9, ev_readme),
        metric("L1 item 11: dE/dU_eff, Richardson of the pre-registered central FDs (documented deviation)", "abs", 4.3e-9, 1e-6, ev_readme),
        metric("L1 item 11: dE/dU_eff raw central FD h = 0.005 (informational, h^2 trend)", "abs", 2.5e-6, None, ev_readme, "N/A"),
        metric("L1 item 13: joint vs lagged mixing, dE", "Ha", 0, 1e-9, ev_readme),
        metric("L1 item 13: joint vs lagged mixing, dn", "abs", 6.0e-8, 1e-7, ev_readme),
        metric("L1 item 14: np 2 vs np 1, E", "rel", 8.4e-16, 1e-12, ev_readme),
        metric("L1 item 14: np 3 vs np 1, E", "rel", 5.6e-16, 1e-12, ev_readme),
        metric("L1 item 14: np 2 first-map n", "abs", 8.2e-14, 1e-12, ev_readme),
        metric("L1 item 14: np 3 first-map n", "abs", 6.0e-14, 1e-12, ev_readme),
        metric("L1 item 14: np 3 converged n vs bound = last-map occupation step (revised gate, owner review)", "abs", 1.70e-10, 2.06e-9, ev_readme),
    ]
    # dev08 gates (PR #59 comments)
    M += [
        metric("dev08 080690b2 scripts/check.sh full: failed tests (1275 passed, 249 ignored)", "tests", 0, 0, ev_final),
        metric("dev08 a9747a16 final integration chain (9 phases): non-zero exit codes", "phases", 0, 0, ev_final),
    ]
    # NiO AFM-II, dev08 9f1a240a, bit-identical at 104063de
    fro = [4.774e-7, 7.703e-6, 1.574e-5, 2.479e-7]
    for i, v in enumerate(fro):
        M.append(metric(f"NiO np 4: per-site occupation Frobenius, block {i + 1} (tau_n)", "abs", v, 1e-4, ev_gate))
    M.append(metric("NiO np 4: energy budget (binding per_site, budget_utilization 0.0135572)", "Ha", 3.389e-11, 2.5e-9, ev_gate))
    e4, e1 = -368.50085647539106, -368.50085647540794
    u4, u1 = 0.062196320738617, 0.062196320557375
    M.append(metric("NiO np 4 vs np 1: |dE_total| (no pre-registered NiO gate)", "Ha", abs(e4 - e1), None, ev_gate, "N/A"))
    M.append(metric("NiO np 4 vs np 1: |dE_U| (no pre-registered NiO gate)", "Ha", abs(u4 - u1), None, ev_gate, "N/A"))
    M.append(metric("NiO np 4: |m(Ni1) + m(Ni2)| AFM antisymmetry (no gate)", "mu_B", abs(1.6879045542 - 1.6879018260), None, ev_gate, "N/A"))

    # Atoms: examples/nio_afm_dftu.toml (lattice vectors are rows, Angstrom)
    A = [[2.085, 2.085, 4.170], [2.085, 4.170, 2.085], [4.170, 2.085, 2.085]]
    sites = [("Ni1", [0, 0, 0], "+1.6879045542"), ("Ni2", [0.5, 0.5, 0.5], "-1.6879018260"),
             ("O", [0.25, 0.25, 0.25], None), ("O", [0.75, 0.75, 0.75], None)]
    atoms = []
    for label, f, mom in sites:
        cart = [sum(f[j] * A[j][i] for j in range(3)) * BOHR_PER_ANGSTROM for i in range(3)]
        lab = f"{label} m={mom} muB (np4)" if mom else label
        atoms.append({"label": lab, "region": "QM", "position": [round(x, 10) for x in cart]})
    return {
        "slug": "dftu-1-pr59",
        "title": "[claude-main] #59 DFTU-1: DFT+U (Dudarev) slice 1",
        "scope": ("DFT+U (Dudarev, ortho-atomic projectors) on the reference spin/FD driver. Level 1: synthetic "
                  "Gaussian-ion fixtures on the Mac (tests/reference/hubbard/README.md, pre-registered gates, items 1-14). "
                  "dev08: full gate on 080690b2, final integration a9747a16, and NiO AFM-II PBE+U (U = 6 eV on Ni 3d) "
                  "with real MPI np 4 vs np 1 at 9f1a240a, bit-identical at 104063de."),
        "limits": ("Level-1 numbers come from synthetic fixtures, not a real element and not QE evidence; the QE 7.6 comparison "
                   "is DFTU-2 and not shown. Items 12, 15 and 16 of the level-1 table are qualitative (holds / key named) and are "
                   "not entered as numbers. Item 11 meets its 1e-6 cap only after the Richardson combination of the pre-registered "
                   "central differences (raw h = 0.01: 9.9e-6, h = 0.005: 2.5e-6, both above the cap); item 14 uses the revised "
                   "converged-n bound from the owner review of #59. NiO: no pre-registered np4-vs-np1 tolerance, so those rows are N/A; "
                   "this is a DFT+U regression, not a QE comparison. Ni moments are site moments (mu_B), shown in the atom labels, "
                   "not forces; no forces were recorded. Positions from examples/nio_afm_dftu.toml (primitive AFM-II cell, all four "
                   "sites lie on the cubic [111] diagonal, so the 3D view is a line)."),
        "provenance": {
            "engine_sha": "level 1: orch/dftu-impl (Mac, 2026-11-30); dev08 full gate 080690b2; final a9747a16; NiO 9f1a240a = 104063de bits",
            "author": "claude-main (implementation), Codex (integration), dev08 session (gates)",
            "command": "scripts/check.sh full; cargo test -p dft-engine --test hubbard_scf; mpirun -np 4 baandi run examples/nio_afm_dftu.toml",
            "backend": "dev08 x86_64, release mpi,mkl; UPF PseudoDojo nc-sr-04 PBE standard (Ni f83c9ee8..., O 2a543889..., not committed)",
            "evidence": [ev_readme, ev_gate, ev_final, BLOB + "examples/nio_afm_dftu.toml"],
        },
        "metrics": M,
        "atoms": atoms,
        "energy_terms": [
            {"name": "NiO E_total (reference np 1, candidate np 4)", "reference": e1, "candidate": e4, "unit": "Ha"},
            {"name": "NiO E_U (reference np 1, candidate np 4)", "reference": u1, "candidate": u4, "unit": "Ha"},
        ],
        "views": [
            {"type": "table", "title": "NiO AFM-II, np 4 vs np 1 (dev08, 9f1a240a)",
             "note": "Copied from the GATE PASS comment of #59. Occupation eigenvalues np 4 (np 1 agrees within 1.3e-9).",
             "columns": ["Quantity", "np 4", "np 1"],
             "rows": [
                 ["E_total (Ha)", "-368.50085647539106", "-368.50085647540794"],
                 ["E_U (Ha)", "0.062196320738617", "0.062196320557375"],
                 ["Site moments (mu_B)", "+1.6879045542 / -1.6879018260", "+1.6879045568 / -1.6879018261"],
                 ["Absolute / total moment (mu_B)", "3.6036239 / 0 (fixed)", "3.6036239 / 0"],
                 ["per_site_frobenius (tau_n 1e-4)", "4.774e-7, 7.703e-6, 1.574e-5, 2.479e-7", "4.770e-7, 7.703e-6, 1.573e-5, 2.476e-7"],
                 ["Energy budget (limit 2.5e-9 Ha)", "3.389e-11, binding per_site", "3.384e-11, binding per_site"],
                 ["per_site_utilization / budget_utilization (104063de)", "0.157415 / 0.0135572", "-"],
                 ["Ni1 up eigenvalues", "0.99477570, 0.99477570, 0.99871783, 0.99871951, 0.99871951 (trace 4.98571)", "-"],
                 ["Ni1 down eigenvalues", "0.15314369, 0.15314372, 0.99717164, 0.99717164, 0.99717299 (trace 3.29780)", "-"],
                 ["SCF iterations", "23", "23"],
             ]},
        ],
    }


# ------------------------------------------------------------ 2. #48 solvation
def solvation():
    ev = pr(48, 7269025320)
    cases = [("vaspsol_water", 8.008e-12, 5.860e-11, 400), ("sccs_log", 8.876e-12, 5.656e-11, 400),
             ("sccs_linear", 1.089e-11, 5.452e-11, 400), ("cavitation_only", 1.670e-12, 2.151e-12, 260),
             ("diel_and_es_kappa0", 1.466e-12, 7.898e-12, 140), ("scr_and_es_eps1", 1.665e-12, 2.242e-12, 140)]
    M = [metric(f"{c}: max abs error, variational potential vs central FD", "Ha", e, 1e-10, ev, max_err_est=est, evals=n)
         for c, e, est, n in cases]
    M.append(metric("dev08 scripts/check.sh full: failed tests (1225 passed, 249 ignored)", "tests", 0, 0, ev))
    M.append(metric("solvation_gate2 debug vs release per-case numbers (differing cases)", "cases", 0, 0, ev))
    return {
        "slug": "solvation-fd-pr48",
        "title": "[claude-main] #48 Solvation FD test: split-energy Richardson ladder",
        "scope": ("cargo test -p dft-physics --test solvation_gate2: the variational solvation potential against central "
                  "finite differences of the split energy terms (VASPsol, SCCS log/linear, cavitation only, dielectric and "
                  "screening limits), with total_ha = sum of terms asserted at every sampled perturbation. dev08 x86_64, head 5f4df197."),
        "limits": ("Per-case maximum absolute errors over the sampled points; the per-point gate is 1.0e-10 Ha (1.5e-10 Ha for "
                   "the sccs_log es part at idx 497, where abs_err was 5.354e-12). max_err_est is the test's own error estimate, "
                   "shown for context, not gated. Synthetic test fields; not a reference-code comparison."),
        "provenance": {"engine_sha": "5f4df19714d645cb264afbc263a6919d65138f37", "author": "claude-main; gate by dev08 session",
                       "command": "cargo test -p dft-physics --test solvation_gate2 -- --nocapture (debug and --release)",
                       "backend": "dev08 x86_64, separate clone, socket 1", "evidence": [ev]},
        "metrics": M,
        "views": [{"type": "bars", "title": "Max abs error and the test's own error estimate per case (log scale)",
                   "note": "Dashed line: the 1e-10 Ha per-point gate.", "unit": "Ha", "scale": "log",
                   "threshold": {"value": 1e-10, "label": "gate 1e-10 Ha"}, "series": ["max_abs_err", "max_err_est"],
                   "groups": {"all cases": [b for c, e, est, n in cases for b in
                                            ({"label": c, "value": e, "series": "max_abs_err"},
                                             {"label": c, "value": est, "series": "max_err_est"})]}}],
    }


# --------------------------------------------------------------- 3. #87 k-weights
def kweights():
    ev_gate = pr(87, 7276753143)
    ev_code = BLOB + "crates/dft-physics/src/occupations.rs"
    old = [(12, -4.4e-16), (13, -2.2e-16), (22, -2.0e-15), (24, -3.3e-16), (26, -8.9e-16), (30, -1.3e-15),
           (32, 0.0), (34, -1.68e-14), (36, -5.1e-15), (46, -1.77e-14)]
    new_worst = 2.2e-16
    M = [
        metric("NEW pairwise sum: worst |sum(w) - 1| over n = 34, 36, 46, 52, 55 and 24 summation orders", "abs",
               new_worst, 1e-14, ev_gate),
        metric("Probe Al-FCC 0.94, 34^3 (1059 k), np 1: exit code (before fix: occupations.layout error)", "rc", 0, 0, ev_gate),
        metric("Probe Si-Diamond 0.94, 34^3 (1059 k), np 8: exit code (before fix: same error)", "rc", 0, 0, ev_gate),
        metric("Identity runs si32 / si8 / si64 / GaAs, MPI 8: differing energy or density bits", "cases", 0, 0, ev_gate),
        metric("dev08 scripts/check.sh full: failed tests (1248 passed, 249 ignored)", "tests", 0, 0, ev_gate),
    ]
    rows = []
    for n, e in old:
        verdict = "FAIL" if abs(e) > 1e-14 else "pass"
        rows.append([f"{n}^3", f"{e:.2e}" if e else "0", verdict,
                     "<= 2.2e-16 (worst over 24 orders)" if n in (34, 36, 46) else "not listed separately", "pass" if n in (34, 36, 46) else "-"])
    for n in (52, 55):
        rows.append([f"{n}^3", "not recorded per n", "abs", "<= 2.2e-16 (worst over 24 orders)", "pass"])
    bars_old = [{"label": f"n = {n}", "value": abs(e), "series": "old forward sum |error|"} for n, e in old]
    bars_new = [{"label": f"n = {n}", "value": new_worst, "series": "new pairwise sum, worst bound"} for n in (34, 36, 46, 52, 55)]
    return {
        "slug": "kweight-pr87",
        "title": "[claude-main] #87 Occupations: pairwise sum in the k-weight normalization check",
        "scope": ("The preflight check |sum(w) - 1| <= 1e-14 on the irreducible k weights. The old forward (naive) f64 sum "
                  "rejected exact weights of large reduced meshes (ACWF smoke, 34^3); the fix sums pairwise. Independent dev08 "
                  "script: irreducible weights of Gamma-centred n^3 meshes under the full cubic group plus time reversal."),
        "limits": ("Old-check values are signed forward-sum errors per n (dev08 independent script, relayed by claude-main); the "
                   "new-check value is the worst over n = 34, 36, 46, 52, 55 and 24 summation orders, not a per-n number. The gate "
                   "table holds the NEW check and the post-fix probes only; the old check (FAIL at n = 34, 46) is shown side by side "
                   "below and is not counted in the verdicts. Probe energies have no reference value (the old build stopped before "
                   "the first SCF map)."),
        "provenance": {"engine_sha": "b31603cf04f4d63d0bc46e85dba374dbe6796aac", "author": "claude-main; gate by dev08 session",
                       "command": "cargo test -p dft-physics -- occupations; baandi run (ACWF Al-FCC / Si-Diamond 0.94, kgrid 34^3)",
                       "backend": "dev08 x86_64, release mpi,mkl", "evidence": [ev_gate, ev_code]},
        "metrics": M,
        "views": [
            {"type": "bars", "title": "Old vs new: |sum(w) - 1| per mesh (log scale)",
             "note": "Exact zero (n = 32, old) is printed without a bar. The new value is one worst-case bound for all five meshes.",
             "unit": "abs", "scale": "log", "min": 1e-17, "max": 1e-13,
             "threshold": {"value": 1e-14, "label": "check 1e-14"},
             "series": ["old forward sum |error|", "new pairwise sum, worst bound"],
             "groups": {"old and new": bars_old + bars_new, "old forward sum only": bars_old, "new pairwise only": bars_new}},
            {"type": "table", "title": "Side by side: old forward sum vs new pairwise sum",
             "columns": ["mesh", "old signed error", "old check", "new pairwise", "new check"], "rows": rows},
            {"type": "table", "title": "Probes after the fix (dev08)",
             "columns": ["case", "ranks", "result", "SCF maps", "E (Ha)", "F (Ha)"],
             "rows": [["Al-FCC 0.94, 34^3 (1059 k)", "np 1", "rc 0, verified first attempt", "6",
                       "-2.3169713494172814", "-2.3171513922442317"],
                      ["Si-Diamond 0.94, 34^3 (1059 k)", "np 8", "rc 0, verified first attempt", "7",
                       "-8.461003710297392", "-8.461006241747334"]]},
        ],
    }


# ------------------------------------------------------------- 4. #38 SrVO3 cRPA
def crpa():
    rel = "tests/reference/response/crpa/dev08-2026-11-30/summary.json"
    s = load(rel)
    ev = BLOB + rel
    ev_lit = BLOB + "tests/reference/response/crpa/literature-srvo3.md"
    b = s["baandi"]["np1_threads8"]
    b8 = s["baandi"]["np8"]
    r = s["respack"]["onsite_ev"]
    M = []
    rows = []
    for kind in ("static", "bare"):
        for q, lab in (("U", "U"), ("U_prime", "U'"), ("J", "J")):
            bv, rv = b[kind][q], r[kind][q]
            M.append(metric(f"{kind} {lab}: |BAANDI {bv:.3f} - RESPACK {rv:.3f}| (no pre-registered tolerance)", "eV",
                            abs(bv - rv), None, ev, "N/A", relative=(bv - rv) / rv))
            rows.append([f"{kind} {lab}", f"{bv:.6f}", f"{rv:.5f}", f"{bv - rv:+.4f}", f"{100 * (bv - rv) / rv:+.2f} %"])
    for kind in ("static", "bare"):
        d = max(abs(b8[kind][q] - b[kind][q]) for q in ("U", "U_prime", "J", "hubbard_UU"))
        M.append(metric(f"{kind}: max |np 8 - np 1| over U, U', J, UU (no gate stated)", "eV", d, None, ev, "N/A"))
    conv = [("k mesh 4^3 -> 6^3", "screened U", 0.034), ("k mesh 4^3 -> 6^3", "screened U'", 0.036),
            ("k mesh 4^3 -> 6^3", "screened J", 0.0001), ("k mesh 4^3 -> 6^3", "bare U", -0.040),
            ("ecut_chi 4 -> 6 Ha", "screened U", -0.016), ("ecut_chi 4 -> 6 Ha", "screened U'", 0.026),
            ("ecut_chi 4 -> 6 Ha", "screened J", -0.024)]
    for step, q, d in conv:
        M.append(metric(f"convergence {step}: change of {q} = {d:+.4f} eV (no gate)", "eV", abs(d), None, pr(38), "N/A"))
    lit = [("1 Aryasetiawan 2006 (fig.)", 3.5), ("2 Miyake 2008", 3.0), ("3 Juelich 2011 (fig.)", 3.5),
           ("4 Vaugier 2012", 3.2), ("5 Nomura 2012 TAPP", 3.39), ("5 Nomura 2012 VASP", 3.36),
           ("6 Hirayama 2013", 3.51), ("7 Amadon 2014", 3.4), ("8 Tomczak 2014", 3.5), ("9 Tomczak 2017", 3.38),
           ("10 RESPACK paper 2021", 3.50), ("11 Backes 2023", 3.4), ("12 LaBollita 2026", 3.32)]
    bars = [{"label": "BAANDI np 1 (this record)", "value": b["static"]["U"], "series": "this run"},
            {"label": "RESPACK 20240804 (this record)", "value": r["static"]["U"], "series": "this run"}]
    bars += [{"label": l, "value": v, "series": "literature"} for l, v in lit]
    return {
        "slug": "crpa-srvo3-pr38",
        "title": "[claude-dev08] #38 R4C: SrVO3 t2g cRPA vs RESPACK (dev08 quick records)",
        "scope": ("SrVO3 t2g on-site interactions (Kanamori U, U', J; static and bare) from BAANDI 953c49f3 and RESPACK "
                  "20240804 each on its own ground state (QE 7.6 pw.x for RESPACK, BAANDI SCF for BAANDI) at the quick setting (60 Ry, 4x4x4, 60 bands, response cutoff "
                  "4 Ha), PseudoDojo nc-sr-04 PBE. Workflow check, not a gate."),
        "limits": ("No pre-registered tolerance exists for this comparison: every row is N/A and shows the absolute difference; "
                   "relative differences are in the table. Known convention differences are not matched (RESPACK disentangled t2g "
                   "window vs BAANDI band_range 21-23, tetrahedron vs Fermi-Dirac chi0, q = 0 treatment, bare-interaction cutoff). "
                   "The convergence deltas (k 4^3 -> 6^3, ecut_chi 4 -> 6 Ha) were relayed by claude-main from dev08 runs and are "
                   "not yet in a committed record; the evidence link points to #38. Literature values are a sanity band "
                   "(several read from figures), not an oracle."),
        "provenance": {"engine_sha": s["baandi"]["commit"], "author": "claude-main (cRPA), dev08 session (runs)",
                       "command": "; ".join(s["baandi"]["commands"]) + " | RESPACK: " + "; ".join(s["respack"]["commands"]),
                       "backend": s["machine"] + ", " + s["baandi"]["binary"], "evidence": [ev, ev_lit, pr(38)]},
        "metrics": M,
        "views": [
            {"type": "table", "title": "BAANDI vs RESPACK on-site values (eV)",
             "columns": ["quantity", "BAANDI np 1", "RESPACK", "difference", "relative"], "rows": rows},
            {"type": "bars", "title": "Static t2g U: this record against the published band",
             "note": "Shaded: 3.0 to 3.5 eV, the static t2g U spread in literature-srvo3.md (sanity band, not a gate).",
             "unit": "eV", "scale": "linear", "min": 2.5, "max": 4.0,
             "band": {"lo": 3.0, "hi": 3.5, "label": "literature 3.0-3.5 eV"},
             "series": ["this run", "literature"], "groups": {"static U": bars}},
            {"type": "bars", "title": "Convergence deltas (eV, signed; magnitude drawn)",
             "unit": "eV", "scale": "linear", "min": 0, "max": 0.05, "series": ["k mesh 4^3 -> 6^3", "ecut_chi 4 -> 6 Ha"],
             "groups": {"all": [{"label": f"{q} ({d:+.4f})", "value": abs(d), "series": step} for step, q, d in conv]}},
        ],
    }


# ---------------------------------------------------------------- 5. PRELAX
def prelax():
    base = "tests/reference/relax-precon/dev08-2026-11-29/"
    st = {2: load(base + "stage2.json"), 3: load(base + "stage3.json")}
    prov = load(base + "provenance.json")
    M, groups, rows = [], {}, []
    arms = ["baandi-precon:warm", "baandi-bfgs:warm", "a3-lbfgs:cold"]
    for sn, s in st.items():
        ev = BLOB + base + f"stage{sn}.json"
        for case, c in s["cases"].items():
            med = c["medians"]
            p = med["baandi-precon:warm"]
            M.append(metric(f"stage {sn} {case}: median evaluations to 0.02 eV/A, precon / BFGS = "
                            f"{p['e_0.02']} / {med['baandi-bfgs:warm']['e_0.02']} (ratio)", "ratio",
                            p["ratio_vs_bfgs_warm"], None, ev, "N/A", ratio_vs_a3_lbfgs=p["ratio_vs_a3_lbfgs"]))
            for seed, sd in c["starts"].items():
                for th_i, th in enumerate(("0.1", "0.05", "0.02")):
                    key = f"stage {sn} · {case} · {th} eV/A"
                    groups.setdefault(key, [])
                    for a in arms:
                        v = sd["arms"][a][th_i]
                        if v is not None:
                            groups[key].append({"label": f"start {seed}", "value": v, "series": a})
                rows.append([f"{sn}", case, seed] + [str(sd["arms"][a][2]) for a in arms] +
                            [f"{sd['end_energy_spread_ha']:.2e}"])
            rows.append([f"{sn}", case, "median"] + [str(med[a]["e_0.02"]) for a in arms] + ["-"])
    return {
        "slug": "prelax-precon-lbfgs",
        "title": "[claude-main] PRELAX: preconditioned L-BFGS ionic optimizer (ADR 0058), dev08 stages 2-3",
        "scope": ("Force evaluations needed to reach max atomic force < 0.1 / 0.05 / 0.02 eV/A for the native preconditioned "
                  "L-BFGS (warm), the native BFGS (warm) and the Python A3 L-BFGS harness (cold), per case and start. Stage 2: "
                  "one thread per run (Si8-AlP, MgO8, H2O); stage 3: four threads per run (Si-AlP vacancy cells, G48)."),
        "limits": ("No pre-registered gate: rows are N/A and the Error column holds the median ratio precon / BFGS (lower is "
                   "fewer evaluations). Counts are evaluations, not wall time; walls are in the JSON records only. Stage 3 has "
                   "one or two starts per case (si_alp_vac s1 excluded: near-gap start). For si8_AlP s3 the precon and BFGS arms "
                   "may end in different nearly degenerate minima (dE 4.9e-6 Ha, |dx| 0.15 Bohr, flagged by summarize). "
                   "The A3 arm runs cold, the native arms warm; comparisons of walls are only meaningful within a start class."),
        "provenance": {"engine_sha": prov["baandi_build"], "author": "claude-main (optimizer), dev08 session (runs)",
                       "command": prov["harness"], "backend": "dev08; " + prov["env"],
                       "evidence": [BLOB + base + "stage2.json", BLOB + base + "stage3.json", BLOB + base + "provenance.json",
                                    BLOB + "docs/decisions/0058-precon-lbfgs-ionic-optimizer.md"]},
        "metrics": M,
        "views": [
            {"type": "bars", "title": "Evaluations to the force threshold, per case and start",
             "note": "Choose a stage, case and threshold. A missing bar means the threshold was not reached (null in the record).",
             "unit": "evaluations", "scale": "linear", "min": 0, "series": arms, "groups": groups},
            {"type": "table", "title": "Evaluations to 0.02 eV/A per start and the medians",
             "columns": ["stage", "case", "start"] + arms + ["end energy spread (Ha)"], "rows": rows},
        ],
    }


# ------------------------------------------------------------------ 6. RPA R2/R3
def rpa_r2():
    r27 = "tests/reference/response/r2/dev08-2026-11-27/summary.json"
    r28 = "tests/reference/response/r2/dev08-2026-11-28/summary.json"
    a, b = load(r27), load(r28)
    ev27, ev28, evr = BLOB + r27, BLOB + r28, BLOB + "tests/reference/response/r2/README.md"
    gate = b["gate_rel"]
    M, bars = [], []
    for case, c in b["cases"].items():
        mx = max(abs(c["no_g0_all_vs_yambo"][d][k][2]) for d in "xyz" for k in ("LF", "noLF"))
        M.append(metric(f"11-28 {case}: no-g0-all (Yambo convention) vs Yambo, max rel over x,y,z and LF/noLF",
                        "rel", mx, gate, ev28))
        bars.append({"label": case, "value": mx, "series": "no-g0-all vs Yambo (11-28)"})
        if "no_g0_vs_abinit" in c:
            mx2 = max(abs(c["no_g0_vs_abinit"][k][2]) for k in ("LF", "noLF"))
            M.append(metric(f"11-28 {case}: no-g0 (ABINIT convention) vs ABINIT, max rel LF/noLF", "rel", mx2, gate, ev28))
            bars.append({"label": case, "value": mx2, "series": "no-g0 vs ABINIT (11-28)"})
    for key in ("yambo-si2-444", "yambo-si2-888", "yambo-c2-444", "yambo-lif-444", "yambo-lif-444-nb68", "yambo-aln-444"):
        c = a[key]
        M.append(metric(f"11-27 {key[6:]}: BAANDI default 'full' vs Yambo, max rel (record gate: {c['gate']}; "
                        "convention mismatch at Gamma, see limits)", "rel", c["max_rel"], gate, ev27))
        bars.append({"label": key[6:], "value": c["max_rel"], "series": "full vs Yambo (11-27)"})
    bo = a["baandi_only_si2_444"]
    M.append(metric("11-27 BAANDI only: MPI np 2/4/8 vs np 1, max rel on eps", "rel", max(bo["max_rel_np2_np4_np8"]), 1e-12, ev27))
    M.append(metric("11-27 BAANDI only: np 1 vs threads, differing bits", "bits", 0 if bo["np1_vs_threads_bit_identical"] else 1, 0, ev27))
    M.append(metric("11-27 BAANDI only: Chebyshev vs dense band solver, max rel on eps", "rel", bo["cheb_vs_dense_max_rel"], 1e-8, ev27))
    return {
        "slug": "rpa-r2-dielectric",
        "title": "[claude-main] RPA R2: macroscopic dielectric constant vs Yambo and ABINIT (dev08)",
        "scope": ("eps_inf (RPA, omega = 0) with and without local fields, every diagonal component, for Si2 (4x4x4, 8x8x8), "
                  "C, LiF and AlN against Yambo 5.3.0 (QE 7.6 ground state) and ABINIT 10.8.3. Gate 0.5 % relative "
                  "(gate_rel in the 11-28 record). BAANDI-only rank and band-solver checks with their documented gates."),
        "limits": ("Two comparisons are shown. 11-28: BAANDI run with the oracle's Gamma (k+G = 0) nonlocal-velocity convention "
                   "(no-g0-all for Yambo, no-g0 for ABINIT); this is the matched gate. 11-27: BAANDI default 'full' (exact dH/dk) "
                   "against Yambo; the record marks AlN as FAIL (5.18e-3 > 5e-3) and LiF at 3.2e-3, which the R2 README attributes "
                   "to the oracles' Gamma treatment on coarse meshes, not to a BAANDI error. The FAIL is kept as recorded. Si2 "
                   "4x4x4 cannot be compared with ABINIT (it cannot read Si.pz-vbc.UPF). The 11-27 per-case max_rel is over x, y, z "
                   "and LF/noLF as recorded."),
        "provenance": {"engine_sha": b["baandi"]["tree"] + " (11-28); gen72 fa7fa781 (11-27)", "author": "claude-main; dev08 session (runs)",
                       "command": b["baandi"]["command"], "backend": "dev08; oracles Yambo 5.3.0, ABINIT 10.8.3, QE 7.6 pw.x",
                       "evidence": [ev28, ev27, evr]},
        "metrics": M,
        "views": [{"type": "bars", "title": "Max relative difference to the oracle per case (log scale)",
                   "unit": "rel", "scale": "log", "threshold": {"value": gate, "label": "gate 0.5 %"},
                   "series": ["no-g0-all vs Yambo (11-28)", "no-g0 vs ABINIT (11-28)", "full vs Yambo (11-27)"],
                   "groups": {"all comparisons": bars}}],
    }


def rpa_r3():
    rel = "tests/reference/response/r3/dev08-2026-11-28/summary.json"
    s = load(rel)
    ev, evr = BLOB + rel, BLOB + "tests/reference/response/r3/README.md"
    g = s["gate"]["finite_q_sum_mev_per_atom"]
    M, groups = [], {}
    for case, c in s["cases"].items():
        for cut, pc in c["per_cutoff"].items():
            M.append(metric(f"{case} E_cut^chi {cut} Ha: |finite-q sum diff| vs ABINIT (recorded pass: {pc['finite_q_pass']})",
                            "meV/atom", abs(pc["finite_q_sum_diff_mev_per_atom"]), g, ev,
                            signed=pc["finite_q_sum_diff_mev_per_atom"]))
            groups.setdefault("finite-q sum |diff|", []).append(
                {"label": f"{case} {cut} Ha", "value": abs(pc["finite_q_sum_diff_mev_per_atom"]), "series": case})
            groups.setdefault("q = 0 term |diff| (not gated)", []).append(
                {"label": f"{case} {cut} Ha", "value": abs(pc["q0_diff_mev_per_atom"]), "series": case})
    ro = s["baandi_only_rank_series"]
    M.append(metric("BAANDI only: max |dE_c| np 2/4/8 vs np 1", "Ha", max(ro["max_abs_dEc_vs_np1_ha"].values()), ro["gate_ha"], ev))
    mesh_rows = []
    for row in s["si2_dojo_mesh_6ha"]["rows"]:
        M.append(metric(f"Si2 dojo 6 Ha, mesh {row['mesh']}: total diff incl. q = 0 (not gated, ~1/N_q)", "meV/atom",
                        abs(row["diff_mev_per_atom"]), None, ev, "N/A"))
        mesh_rows.append([row["mesh"], str(row["N_q"]), f"{row['baandi_ha']:.8f}", f"{row['abinit_ha']:.8f}",
                          f"{row['diff_mev_per_atom']:.3f}", f"{row['diff_times_Nq_ha']:.4f}"])
    cases = list(s["cases"])
    return {
        "slug": "rpa-r3-energy",
        "title": "[claude-main] RPA R3: RPA correlation energy (ACFDT) vs ABINIT (dev08)",
        "scope": ("E_c^RPA of Si2 (PseudoDojo), LiF and C (4x4x4) at four matched response cutoffs each, against ABINIT 10.8.3 "
                  "(gwcalctyp 1, nfreqim 32, matched response sphere and q image). Gate: finite-q sum (all q != 0) within "
                  "1 meV/atom at each matched cutoff; BAANDI rank independence within 1e-9 Ha."),
        "limits": ("The q = 0 term is not gated (convention difference: BAANDI direction-averaged k.p head and wings vs ABINIT "
                   "auxiliary function); its difference shrinks as 1/N_q (Si2 mesh table). The extrapolated-cutoff (2 meV/atom) "
                   "and frequency-grid (0.05 meV/atom) gates of plan R3 are not in this record and are not shown. Signed finite-q "
                   "differences are kept in the JSON (field 'signed')."),
        "provenance": {"engine_sha": s["baandi"]["tree"] + "; rank series " + ro["tree"], "author": "claude-main; dev08 session (runs)",
                       "command": s["baandi"]["command"] + " | " + s["oracle"]["command"], "backend": "dev08; ABINIT " + s["oracle"]["version"],
                       "evidence": [ev, evr]},
        "metrics": M,
        "views": [
            {"type": "bars", "title": "Per case and cutoff (log scale)",
             "note": "Dashed line: the 1 meV/atom finite-q gate. The q = 0 group is shown for scale only.",
             "unit": "meV/atom", "scale": "log", "threshold": {"value": g, "label": "gate 1 meV/atom"},
             "series": cases, "groups": groups},
            {"type": "table", "title": "Si2 dojo, 6 Ha: total including q = 0 vs mesh",
             "note": "diff x N_q approaches a constant: the remaining difference is the q = 0 convention.",
             "columns": ["mesh", "N_q", "BAANDI (Ha)", "ABINIT (Ha)", "diff (meV/atom)", "diff x N_q (Ha)"], "rows": mesh_rows},
        ],
    }


# ------------------------------------------------------------------ HTML assembly
EXTRA_CSS = (".bars{display:grid;gap:4px;margin:.5em 0}.bar{display:grid;grid-template-columns:minmax(90px,36%) 1fr minmax(70px,auto);gap:8px;"
             "align-items:center;font-size:.85rem}.bar>span:first-child{overflow-wrap:anywhere;color:var(--muted)}"
             ".track{position:relative;height:18px;background:#e5efed;border-radius:4px}.fill{position:absolute;left:0;top:2px;"
             "bottom:2px;border-radius:3px}.track b{position:absolute;left:4px;top:0;font-weight:500;font-size:.75rem;line-height:18px;"
             "color:#eaf0fd;text-shadow:0 0 3px #000}.mark{position:absolute;top:-2px;bottom:-2px;border-left:2px dashed #914510}"
             ".band{position:absolute;top:0;bottom:0;background:rgba(141,235,192,.22);border:1px solid rgba(141,235,192,.6)}.legend span{display:inline-block;"
             "margin-right:1em;font-size:.8rem}.legend i{display:inline-block;width:.8em;height:.8em;border-radius:2px;"
             "margin-right:.3em;vertical-align:-.05em}")

EXTRA_HTML = ('<section class="panel"><h2>1b · Error relative to its gate</h2><p class="muted" id="ratioNote">'
              'Each evaluated gate as error / tolerance on a log axis; the dashed line is 1 (at the gate).</p>'
              '<div class="bars" id="ratios"></div></section>\n')

VIEWS_HTML = '<div id="views"></div>\n'

EXTRA_JS = r"""
// Added for the per-item visualizers (claude-subagent): ratio chart and optional report "views".
const palette=['#78dbec','#f4be74','#b79cf5','#8debc0','#ff9db0','#c8d36a'];
function barRow(host,label,frac,text,color,marks){
 const r=document.createElement('div');r.className='bar';const l=document.createElement('span');l.textContent=label;
 const t=document.createElement('div');t.className='track';
 if(frac!=null){const f=document.createElement('div');f.className='fill';f.style.width=(100*Math.min(1,Math.max(0,frac))).toFixed(2)+'%';
  f.style.background=color;t.appendChild(f);}
 for(const m of marks??[]){const e=document.createElement('div');e.className=m.cls;e.style.left=(100*m.at).toFixed(2)+'%';
  if(m.to!=null)e.style.width=(100*(m.to-m.at)).toFixed(2)+'%';e.title=m.label??'';t.appendChild(e);}
 const v=document.createElement('em');v.textContent=text;r.append(l,t,v);host.appendChild(r);
}
function scaler(kind,lo,hi){return kind==='log'?(x=>x>0?(Math.log10(x)-Math.log10(lo))/(Math.log10(hi)-Math.log10(lo)):null):(x=>(x-lo)/(hi-lo));}
function renderRatios(d){
 const host=by('ratios');host.replaceChildren();
 const rows=d.metrics.map(m=>({m,s:gates(m)})).filter(x=>x.s==='PASS'||x.s==='FAIL');
 if(!rows.length){note('ratioNote','No evaluated gates in this report (all rows are N/A or not run).');return;}
 const ratios=rows.map(({m})=>m.tolerance===0?(m.error===0?0:Infinity):m.error/m.tolerance);
 const pos=ratios.filter(x=>x>0&&finite(x));const lo=Math.min(1e-6,...pos)/2,hi=Math.max(10,...pos)*2,x=scaler('log',lo,hi);
 rows.forEach(({m,s},i)=>{const q=ratios[i];const txt=s+' · '+(q===0?'0 (exact)':finite(q)?fmt(q):'above zero tolerance');
  barRow(host,m.name,q===0?null:finite(q)?x(q):1,txt,s==='PASS'?'#3f9c7a':'#c4624f',[{cls:'mark',at:x(1),label:'error = tolerance'}]);});
}
function renderViews(d){
 const host=by('views');host.replaceChildren();
 for(const v of Array.isArray(d.views)?d.views:[]){
  const sec=document.createElement('section');sec.className='panel';const h=document.createElement('h2');h.textContent=v.title??'View';sec.appendChild(h);
  if(v.note){const p=document.createElement('p');p.className='muted';p.textContent=v.note;sec.appendChild(p);}
  if(v.type==='table'&&Array.isArray(v.columns)&&Array.isArray(v.rows)){
   const w=document.createElement('div');w.className='scroll';const t=document.createElement('table');const hr=t.createTHead().insertRow();
   for(const c of v.columns){const th=document.createElement('th');th.textContent=c;hr.appendChild(th);}
   const tb=t.createTBody();for(const r of v.rows)put(tb,r.map(String));w.appendChild(t);sec.appendChild(w);
  }else if(v.type==='bars'&&v.groups&&typeof v.groups==='object'){
   const names=Object.keys(v.groups),series=v.series??[],color=s=>palette[Math.max(0,series.indexOf(s))%palette.length];
   const all=names.flatMap(n=>v.groups[n]).map(b=>b.value).filter(finite);
   const log=v.scale==='log',pos=all.filter(x=>x>0);
   const extra=[v.threshold?.value,v.band?.lo,v.band?.hi].filter(finite);
   const lo=finite(v.min)?v.min:log?Math.min(...pos,...extra)/3:Math.min(0,...all);
   const hi=finite(v.max)?v.max:log?Math.max(...pos,...extra)*3:Math.max(...all,...extra)*1.08||1;
   const x=scaler(log?'log':'linear',lo,hi);
   const lg=document.createElement('div');lg.className='legend';
   for(const s of series){const e=document.createElement('span');const i=document.createElement('i');i.style.background=color(s);e.append(i,document.createTextNode(s));lg.appendChild(e);}
   const axis=document.createElement('small');axis.textContent='Axis '+(log?'log':'linear')+' from '+fmt(lo)+' to '+fmt(hi)+' '+(v.unit??'')+
    (v.threshold?' · dashed: '+(v.threshold.label??fmt(v.threshold.value)):'')+(v.band?' · shaded: '+(v.band.label??''):'');
   const box=document.createElement('div');box.className='bars';
   const marks=[];if(v.band)marks.push({cls:'band',at:Math.max(0,x(v.band.lo)),to:Math.min(1,x(v.band.hi)),label:v.band.label});
   if(v.threshold)marks.push({cls:'mark',at:x(v.threshold.value),label:v.threshold.label});
   const draw=n=>{box.replaceChildren();for(const b of v.groups[n]??[]){const f=finite(b.value)?x(b.value):null;
    barRow(box,b.label+(series.length>1&&b.series?' · '+b.series:''),f,finite(b.value)?(b.value===0?'0':fmt(b.value)):'not reached',color(b.series),marks);}};
   if(names.length>1){const lab=document.createElement('label');lab.textContent='Show ';const sel=document.createElement('select');
    for(const n of names){const o=document.createElement('option');o.textContent=n;sel.appendChild(o);}
    sel.addEventListener('change',()=>draw(sel.value));lab.appendChild(sel);sec.appendChild(lab);}
   sec.append(lg,box,axis);draw(names[0]);
  }
  host.appendChild(sec);
 }
}
function renderExtras(d){renderRatios(d);renderViews(d);}
"""

EMBED_LOAD_JS = r"""
try{const e=by('embedded-report');if(e)render(validate(JSON.parse(e.textContent)));}
catch(e){note('status','Embedded report not loaded: '+e.message);}
"""


# Keep the report introductions in sync with the corresponding notebook cards.
STUDY_IDS = {
    "dftu-1-pr59": "dftu",
    "solvation-fd-pr48": "solvfd",
    "kweight-pr87": "kweight",
    "crpa-srvo3-pr38": "crpa",
    "prelax-precon-lbfgs": "relax",
    "rpa-r2-dielectric": "rpa2",
    "rpa-r3-energy": "rpa3",
}


def notebook_study(index, study_id):
    card = re.search(r'<article class="entry" id="' + re.escape(study_id)
                     + r'"[^>]*>(.*?)</article>', index, re.S)
    if not card:
        raise ValueError(f"Missing notebook study: {study_id}")
    card = card[1]
    question = re.search(r'<p class="question">(.*?)</p>', card, re.S)[1]
    fields = dict(re.findall(r"<dt>(.*?)</dt><dd>(.*?)</dd>", card, re.S))
    badge = re.search(r'<span class="badge[^"]*">(.*?)</span>', card, re.S)[1]
    evidence = re.search(r'<a href="([^"]+)" aria-label="View evidence:', card)[1]
    return (badge, question, fields["Result"], fields["Conditions"], fields["Method"],
            fields["What this does not show"], evidence)


def notebook_context(study, links=(), label_id="study-question"):
    label, question, result, conditions, method, limits, evidence = study
    if evidence:
        links = (*links, (evidence, "Source evidence"))
    links_html = "".join(f'<a href="{html.escape(url, quote=True)}">{html.escape(name)}</a>'
                         for url, name in links)
    return f"""<section class="nb-context" id="published-study" aria-labelledby="{label_id}">
<p class="nb-label">{label}</p>
<h2 class="nb-question" id="{label_id}">{question}</h2>
<p class="nb-result">{result}</p>
<details><summary>Conditions, method, and limits</summary>
<dl><div><dt>Conditions</dt><dd>{conditions}</dd></div>
<div><dt>Method</dt><dd>{method}</dd></div>
<div><dt>Limits</dt><dd>{limits}</dd></div></dl></details>
<div class="nb-links">{links_html}</div>
</section>"""


def build_html(template, report, study, slug):
    t = template.replace("</head>", '<link rel="stylesheet" href="../notebook-report.css">\n</head>', 1)
    t = t.replace('href="./">← Verification notebook', 'href="../">← Verification notebook', 1)
    t = t.replace('<details id="loader" open>', '<details id="loader">', 1)
    # The card's evidence URL is relative to artifacts/index.html, not this page.
    *fields, evidence = study
    evidence = html.unescape(evidence)
    if evidence == f"visual-validation/{slug}.json":
        evidence = None  # already shown as the explicit JSON link below
    elif not evidence.startswith(("https://", "http://")):
        evidence = "../" + evidence
    t = t.replace("<!-- Notebook study context -->", notebook_context(
        (*fields, evidence),
        (("#verdicts", "Inspect the gates"), (slug + ".json", "Open evidence JSON"))), 1)
    title = html.escape(report["title"])
    t = t.replace("<title>BAANDI visual validation template</title>", f"<title>{title}</title>", 1)
    t = t.replace("<!-- Template adapted from", "<!-- Written by: claude-subagent (for claude-main), 2026-11-30. Per-item copy of\n"
                  "     artifacts/visual-validation-template.html with this item's report embedded (id embedded-report),\n"
                  "     an error/tolerance chart and optional report \"views\" (table, bars). Loading another JSON still works.\n"
                  "     Generated by artifacts/visual-validation/build_visualizers.py.\n     Template adapted from", 1)
    t = t.replace("</style>", EXTRA_CSS + "\n</style>", 1)
    t = t.replace('<h1 id="title">Visual validation template</h1>', f'<h1 id="title">{title}</h1>', 1)
    t = t.replace("Offline shell based on the QM/MM visual review in PR #96. No calculation data are embedded.",
                  "Loading the embedded report.", 1)
    t = t.replace('<div class="grid">', EXTRA_HTML + '<div class="grid">', 1)
    t = t.replace('<section class="panel" id="provenance-section">', VIEWS_HTML + '<section class="panel" id="provenance-section">', 1)
    t = t.replace("No results are bundled with this template.", "This page embeds one report; it is rendered by JavaScript.", 1)
    payload = json.dumps(report, indent=1, ensure_ascii=False).replace("<", "\\u003c")
    t = t.replace("<script>\n'use strict';", f'<script type="application/json" id="embedded-report">\n{payload}\n</script>\n'
                  "<script>\n'use strict';", 1)
    old = "renderStructure();drawField();\n}"
    assert t.count(old) == 1
    t = t.replace(old, "renderStructure();drawField();renderExtras(d);\n}", 1)
    t = t.replace("</script></body></html>", EXTRA_JS + EMBED_LOAD_JS + "</script></body></html>", 1)
    for marker in ("embedded-report", "renderExtras(d);", 'id="ratios"', 'id="views"', "Written by: claude-subagent"):
        assert marker in t, marker
    return t


def main():
    with open(TEMPLATE) as fh:
        template = fh.read()
    with open(os.path.join(ROOT, "artifacts", "index.html")) as fh:
        notebook = fh.read()
    items = [dftu(), solvation(), kweights(), crpa(), prelax(), rpa_r2(), rpa_r3()]
    studies = {slug: notebook_study(notebook, study_id) for slug, study_id in STUDY_IDS.items()}
    entries = []
    for it in items:
        slug = it.pop("slug")
        report = {"schema": SCHEMA, **it}
        report["provenance"]["written_by"] = "claude-subagent (for claude-main)"
        with open(os.path.join(OUT, slug + ".json"), "w") as fh:
            json.dump(report, fh, indent=1, ensure_ascii=False)
            fh.write("\n")
        with open(os.path.join(OUT, slug + ".html"), "w") as fh:
            fh.write(build_html(template, report, studies[slug], slug))
        entries.append((slug, report))
    lis = "\n".join(
        f'<li><a href="{s}.html">{html.escape(r["title"])}</a> · <a href="{s}.json">JSON</a><br><small>{html.escape(r["scope"][:220])}'
        f'{"..." if len(r["scope"]) > 220 else ""}</small></li>' for s, r in entries)
    index = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light"><title>BAANDI visual validations</title>
<!-- Written by: claude-subagent (for claude-main), 2026-11-30. Generated by build_visualizers.py. -->
<link rel="stylesheet" href="../notebook-report.css">
<style>:root{{font:16px/1.6 system-ui;color:#102c38;background:#f4f9f8}}body{{margin:0}}main{{max-width:1050px;margin:auto;padding:clamp(16px,4vw,44px)}}
a{{color:#075d54;text-underline-offset:.2em}}small{{color:#415965}}h1{{font:500 clamp(2rem,5vw,3.5rem)/1.1 Georgia,serif;margin:.25em 0}}</style></head>
<body><main><div class="nb-context"><a href="../">← Verification notebook</a>
<p class="nb-label">Evidence collection</p><h1>Visual validations</h1>
<p>One page per development item, built from <code>artifacts/visual-validation-template.html</code> (contract
<code>baandi-visual-validation-1</code>) with the item's report embedded. Numbers come only from recorded evidence; each row links its source.
Rows without a pre-registered tolerance are marked N/A.</p></div>
<ul class="nb-index-list">
{lis}
</ul></main></body></html>
"""
    with open(os.path.join(OUT, "index.html"), "w") as fh:
        fh.write(index)
    print("wrote", len(entries), "items")


if __name__ == "__main__":
    main()
