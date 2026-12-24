# Independent Numerical, Mathematical & Code Review: NEGF Phase 3 (Fixed-H Finite-Bias Landauer–Büttiker I–V, Issue `#222`)

- **Reviewer:** `transport-reviewer` (independent cross-lane numerical, mathematical & code reviewer)
- **Worktree / Branch:** `/Volumes/990-2TB/Develop/baandi-negf-p3-iv` (`feat/negf-phase3-finite-bias`, stacked on Stage P2b `16481763`)
- **Date:** 2026-12-12
- **Overall Verdict:** **APPROVED (`[p3-approved]`)**

---

## 1. Executive Summary

Independent Phase A (pre-run design, sign/unit & band-edge audit), Phase B (static code, quadrature, CLI & Lean 4 formal proof audit), and Phase C (EC2 numerical, first-shot holdout & `dev08` formal receipt verification) of Stage P3 found **zero unresolved mathematical, sign, unit, quadrature, guard, or ADR-compliance defects**. Every pre-run Phase A finding (`#164`) and Phase B static defect (`#171`) was fixed cleanly before execution, and **both Frozen Holdouts P3-A and P3-B passed on the very first run with zero amendments**.

| Gate / Audit Area | Verdict | Evidence |
| --- | --- | --- |
| **Phase A Design, Units & Roadmap** (`negf-phase3-design.md`, `negf-phase4-roadmap.md`) | **PASS** | All 3 `#164` pre-run catches resolved before coding: smooth `AGNR W=7` interior `[+0.037425, +0.080442] Ha` for Holdout P3-B, explicit `alpha_V = 1/2` antisymmetry precondition, exact 2019 SI `e^2/h = 3.874045864932e-5 S`; mandatory `model = "fixed_h_landauer_non_self_consistent"` label and honest deferred Phase 4 roadmap |
| **Phase B Pure Numerical Core** (`crates/dft-negf/src/landauer_iv.rs`) | **PASS** | ADR 0017 pure core (zero I/O/serde/logging); Phase 1 `greens.rs`/`two_terminal.rs` untouched; 3-branch `-expm1(-d)` `fermi_diff` exact; QUADPACK embedded `G7-K15` nodes & positive weights independently verified to `1.110e-16` through degree 23 (G7 degree 13); ADR 0072 §3 truncation metadata on both `DeviceAlignmentReport` and `BulkLandauerIvResult` (`#171`, `#173`) |
| **Phase B CLI & SI Conversions** (`crates/dft-cli/src/negf.rs`, `main.rs`) | **PASS** | Exact 2019 SI constants from `dft_units::dynamics` (`ELEMENTARY_CHARGE_C^2 / PLANCK_H_J_S`, `kelvin_to_ha`, `HARTREE_IN_EV`); `negf_iv.json` & `negf_iv.csv` explicitly labeled `fixed_h_landauer_non_self_consistent`; ADR 0072 §3 `truncation` object emitted |
| **Level-1 Lean 4 Formal Verification** (`NegfLandauerIV.lean`, `negf-phase3-formal-map.md`) | **PASS** | `dev08`: `LEAN_CHECK_PASS toolchain=leanprover/lean4:v4.36.0 project=/scr/mino/negf-p3-lean5.nRmgAS/formal/BaandiMath axioms_checked=232 exit_code=0` (23/23 new P3 theorems + 19/19 P2b + 19/19 P2a + all prior modules; `{propext, Classical.choice, Quot.sound}` only; zero `sorry`/`admit`/custom axioms) |
| **Phase C EC2 Verification (`v5`)** (`rustc 1.99.1`, `/tmp/bci-negf-p3-v5.4APjFe/src`) | **PASS** | `SUMMARY_P3_V5: FMT=0 CHK=0 CLP=0 DEV=0 CLI=0 HOLDOUT=0 NODEF=0` (`dft-negf` dev 36/36, `dft-cli` 19/19, Frozen Holdouts P3-A/P3-B 2/2 FIRST-SHOT PASS, `--no-default-features` 45/45) |

---

## 2. Pre-Run Phase A & Static Phase B Findings Resolved

1. **AGNR `W = 7` Van Hove band-edge trap (`#164`, resolved pre-run in `#165`):**
   - Independent exact subband-edge calculation for `fixture_agnr(7, -0.05)` (`VB_1 = -0.026956 Ha`, `CB_1 = +0.019606 Ha`, `CB_2 = +0.037425 Ha`, `CB_3 = +0.080442 Ha`) showed the initial `E_F = +0.02 Ha, T = 300 K, dmu = ±0.04 Ha` window crossed three $\sqrt{|E - E_b|}$ Van Hove kinks on a `140 x 140` matrix.
   - Re-centered Holdout P3-B pre-run into the smooth 2-channel conduction interior `[+0.037425, +0.080442] Ha` at `E_F = +0.058 Ha`, `T = 100 K`, `dmu in {-0.012, 0.0, +0.006, +0.012} Ha` (full 40-$k_B T$ window `[+0.0393, +0.0767] Ha`).
2. **Bias antisymmetry precondition (`#164`, resolved in `#165`):**
   - Explicitly qualified $I(-V) = -I(V)$ with $\alpha_V = 1/2$ in addition to $T_L = T_R$ and fixed $T(E)$ (consistent with `NegfLandauerIV.quadCurrent_bias_antisymm`).
3. **2019 SI $e^2 / h$ printed digit (`#164`, resolved in `#165`):**
   - Corrected `negf-phase3-design.md` §2.2 to exact `3.874_045_864_932e-5 S` (`2e^2/h = 7.748_091_729_864e-5 S`); verified Rust computes `(ELEMENTARY_CHARGE_C * ELEMENTARY_CHARGE_C) / PLANCK_H_J_S` directly.
4. **Holdout P3-B `fixture_agnr` connectivity & `t_long` bug (`#171`, resolved before staging in `#173`):**
   - Caught mismatched `h0`/`h1` indices, `t_long` placed on `R = ±1` + `0.25*t_long` on `R = ±2`, and 2-cell impurity in initial `tests/landauer_iv.rs`. Replaced verbatim with P2a/P2b's exact coordinate-based `fixture_agnr` (`TransportAxis::A0`, `t_long` at `|rx| == 2` only, impurity on `56, 57`) and added ADR 0072 §3 truncation fields to `BulkLandauerIvResult`.

---

## 3. Mathematical, Quadrature & Formal Audit

- **Fermi–Dirac kernels (`landauer_iv.rs` & `NegfLandauerIV.lean` Section L1–L3):**
  - 3-branch `-(-d).exp_m1()` `fermi_diff` (`xmax <= 0`, `xmin >= 0`, `xmin < 0 < xmax`) keeps every exponential argument $\le 0$ (zero overflow at $|x| = 10^3$) and preserves 53-bit precision down to $\Delta\mu = 10^{-14}$ (`dev1: 2.220e-16`), formally proved identical to $f(x_L) - f(x_R)$ in `fermiDiff_expm1_branches` and `fermiDiff_eq_sinh_div_cosh`.
  - Analytic fixed-$H$ differential conductance $\partial \mathcal{J} / \partial(\Delta\mu) = \int T(E)[\alpha_V(-\partial_E f_L) + (1-\alpha_V)(-\partial_E f_R)]\,dE$ (including exact $T = 0$ and mixed $T_L = 0 / T_R > 0$ boundary evaluations) matches Lean's `fermiDiff_hasDerivAt_bias`, `zeroBias_conductance_kernel_indep_alpha`, and `quadCurrent_hasDerivAt_conductance`.
- **QUADPACK embedded `G7-K15` adaptive quadrature (`landauer_iv.rs:391-623`):**
  - Independently verified all 8 abscissae `XGK`, 8 Kronrod weights `WGK`, and 4 Gauss weights `WG`: max polynomial integration error `1.110e-16` through degree 23 (K15) and degree 13 (G7), with every weight strictly positive (satisfying Lean's `quadCurrent_power_nonneg` positivity hypothesis).
  - Max-heap adaptive subdivision fails closed (`LandauerIvError::QuadratureNotConverged`) on either evaluation-budget exhaustion or machine-precision panel collapse.
- **SI conversions (`crates/dft-cli/src/negf.rs:1486-1496`):**
  - `I_SI = (g_s * J_Ha) * (e^2 / h) * HARTREE_IN_EV` [A] and `G_SI = (g_s * dJ/ddmu) * (e^2 / h)` [S], matching exact 2019 SI definitions.
- **Lean 4 (`NegfLandauerIV.lean`, 23 theorems L1–L4):**
  - All 23 theorems inspected directly and confirmed non-vacuous, including `constant_transmission_landauer_limit` (valid even for $k_B T_L \ne k_B T_R$), `fermiDiff_boxcar_integral_exact`, `zeroBias_conductance_kernel_indep_alpha`, `quadCurrent_bias_antisymm` (explicitly at $\alpha = 1/2$), `quadCurrent_power_nonneg`, and `quadCurrent_hasDerivAt_conductance`.
  - Minor non-blocking doc nit: `negf-phase3-formal-map.md:45` mentions `-1e-10` for `TRANSMISSION_NEG_TOL` where `landauer_iv.rs:54` uses `1e-9` (consistent with `negf-phase3-design.md:116`).

---

## 4. Phase C EC2 Numerical & Frozen Holdout Verification (`v5`)

- **Static & Dev Gates (`FMT=0 CHK=0 CLP=0 DEV=0 CLI=0`, `dft-negf` 36/36, `dft-cli` 19/19):**
  - `dev1` constant-$T_0$ Ohmic + unequal-$T$ + mixed $T=0/T>0$ + tiny-bias cancellation: `2.220e-16` ($\le 10^{-12}$).
  - `dev2` Breit–Wigner Lorentzian: $T = 0$ $\arctan$ `5.551e-17`, $T > 0$ 4096-panel Simpson `3.331e-16`, central FD $dI/dV$ `4.420e-11`, $V \to 0$ vs $G(T)$ `4.011e-10`, bias antisymmetry `0.000e0`, $\alpha_V$-independence $\le 10^{-12}$.
  - `dev3` boxcar closed-form $F(b) - F(a)$: finite-bias `1.388e-17`, pure thermoelectric Seebeck ($V = 0, k_B T_L = 0.05 \ne k_B T_R = 0.01$): $\mathcal{J} = 0.015595925$, error `1.735e-18` ($\le 10^{-11}$).
  - `dev4` P2b `U = 2` barrier (`FD = 3.370e-12`, $V \to 0 = 1.267\times 10^{-12}$), P2b asymmetric heterojunction (`FD = 9.108e-12`, $V \to 0 = 8.184\times 10^{-11}$), P2a `bulk_landauer_iv`, and all 10 fail-closed guards (including `QuadratureNotConverged`).
  - CLI `baandi negf-iv` (`2/2`): `U = 2 eV` barrier at `300 K` ($g_s = 2$) matches in-memory `device_landauer_iv` to `max_rel_I = 0.00e0`, `max_rel_G = 0.00e0`, plus 3 fail-closed CLI exits.
- **Frozen Holdouts (2/2 FIRST-SHOT PASS, zero amendments):**
  - **Holdout P3-A** (multi-Lorentzian double barrier, $T_L \ne T_R$, $\alpha_V = 0.35$): worst 8192-panel Simpson error `3.053e-16` ($\le 10^{-10}$), worst central FD error `1.251e-10` ($\le 10^{-8}$), nonzero Seebeck current at $V = 0$ matched to `8.54e-19`.
  - **Holdout P3-B** (verified P2b AGNR $W = 7$ 5-PL `N_sc = 140`, $100\text{ K}$, $E_F = +0.058\text{ Ha}$, $\eta = 10^{-10}\text{ Ha}$, $g_s = 2$): bias antisymmetry `0.000e0` ($\le 10^{-12}$), $V \cdot I(V) \ge 0$ everywhere, central FD $dI/dV$ `1.969e-11` ($\le 10^{-8}$), $V \to 0$ linear-response limit `2.901e-11` ($\le 10^{-8}$).
- **`--no-default-features`:** `dft-negf` **45/45 PASS** (`1` unit + `22` Phase 1 + `10` P2a + `6` P2b + `6` P3).
- **Scientific honesty & hygiene:** Mandatory `model = "fixed_h_landauer_non_self_consistent"` enforced across Rust structs, CLI JSON, CSV header, and validation docs; external binary status (`not_installed`) and Phase 4 deferrals honestly disclosed; zero UPFs or QE source touched.

---

## 5. Sign-Off

**APPROVED (`[p3-approved]`).** Ready for `@coordinator` commit, push, and stacked Draft PR for Stage P3 (`feat/negf-phase3-finite-bias`).
