# Independent Numerical, Mathematical & Code Review: NEGF Stage 4C + 4D-1D (Keldysh Nonequilibrium Density Matrix & 1D Open-Boundary Poisson–NEGF, Issue `#222`)

- **Reviewer:** `transport-reviewer` (independent cross-lane numerical, mathematical & code reviewer)
- **Worktree / Branch:** `/Volumes/990-2TB/Develop/baandi-negf-p4-scf` (`feat/negf-phase4-keldysh-scf`, stacked on Stage P3 `782ac2e6`, Draft PR `#237`)
- **Date:** 2026-12-12
- **Overall Verdict:** **APPROVED (`[p4-approved]`)**

---

## 1. Executive Summary

Independent Phase A (pre-run mathematical, electrostatic sign & contour-convergence audit), Phase B (static code, Thomas Poisson, Anderson mixing & Lean 4 formal proof audit), and Phase C (EC2 numerical, first-shot holdout & `dev08` formal receipt verification) of Stage 4C + 4D-1D found **zero unresolved mathematical, sign, convergence, gauge, or ADR-compliance defects**. Both the critical pre-run `WideBandSystem` Lorentzian-tail catch (`#193`) and the minor SCF residual diagnostic polish (`#199`) were incorporated cleanly, and **both Frozen Holdouts P4-A and P4-B passed on the very first run with zero amendments**.

| Gate / Audit Area | Verdict | Evidence |
| --- | --- | --- |
| **Phase A Design & Sign Contracts** (`negf-phase4-keldysh-scf-design.md`) | **PASS** | `#193` catch resolved pre-run (`WideBandSystem` at $k_B T > 0$ uses cutoff-free shift-invariant real-axis tangent G7-K15; compact `TwoTerminalSystem` keeps Ozaki poles with shift-invariant `E_span`); stabilizing electron-potential-energy Poisson sign $-v_{i-1} + 2v_i - v_{i+1} = +\kappa \delta n_i$, bias-shifted $H_{L,00}/H_{R,00}$, exact `Herm(G^R)` for complex broken-TRS $H$, and Holdout P4-B screening dipole sign $\delta n_1^* < 0 < \delta n_{15}^*$ all independently verified |
| **Phase B Pure Numerical Core** (`crates/dft-negf/src/keldysh_scf.rs`) | **PASS** | ADR 0017 compliant (zero I/O/serde/logging); Phase 1 `greens.rs`/`two_terminal.rs`, `dft-cli`, `Cargo.toml`, `ownership.toml` untouched (`git diff 782ac2e6` empty); `#199` exact `v_star = v_cur` & verbatim `scf_residual` landed; exact linear-ramp superposition + $O(N)$ Thomas solver |
| **Level-1 Lean 4 Formal Verification** (`NegfKeldyshScf.lean`, `negf-phase4-keldysh-scf-formal-map.md`) | **PASS** | `dev08`: `LEAN_CHECK_PASS toolchain=leanprover/lean4:v4.36.0 project=/scr/mino/negf-p4-lean3.NMMQIZ/formal/BaandiMath axioms_checked=256 exit_code=0` (24/24 new Stage 4C + 4D-1D theorems + all prior modules; `{propext, Classical.choice, Quot.sound}` only; zero `sorry`/`admit`/custom axioms) |
| **Phase C EC2 Verification (`v2`)** (`rustc 1.99.1`, `/tmp/bci-negf-p4-v2.gnq21O/src`) | **PASS** | `SUMMARY_P4_V2: FMT=0 CHK=0 CLP=0 DEV=0 HOLDOUT=0 NODEF=0 SCHEMA=0` (41/41 dev, 2/2 FIRST-SHOT Holdouts P4-A/P4-B in 2.38 s, 51/51 `--no-default-features`, 11/11 `schema`) |

---

## 2. Pre-Run Phase A & Static Phase B Findings Resolved

1. **Critical `WideBandSystem` $O(M^{-4})$ Lorentzian-tail catch (`#193`, resolved pre-run in `#195`):**
   - Independently verified via exact digamma reference (`0.227326997316375` on Dev 1a: $E_0 = 0.25, \Gamma = 0.40, \mu = 0.0, k_B T = 0.05$) that Ozaki poles converge super-exponentially (`1e-16` by $M = 16$) on compactly supported tight-binding `TwoTerminalSystem` (even powers $1/y^{2k}$ only), **but** suffer algebraic $O(M^{-4})$ error on `WideBandSystem` (`2.99e-5` at $M=10$, `4.71e-6` at $M=16$, `9.47e-7` at $M=24$, projecting `1.84e-8` at $M=64$ — 184× over the frozen `1e-10` gate!) due to the odd $-\operatorname{Herm}((H_D - \mu I)\Gamma)/y^3$ Lorentzian tail.
   - Resolved pre-run by using the exact cutoff-free, strictly shift-invariant real-axis tangent mapping $E = \mu + y_0 \tan\theta$ ($\theta \in (-\pi/2, \pi/2)$) with G7-K15 for `WideBandSystem` at $k_B T > 0$ — achieving **`6.470e-14`** on Dev 1a and **`2.237e-14`** on Dev 4!
2. **Shift-invariant `TwoTerminalSystem` `E_span` (`#193`, resolved pre-run in `#195`):**
   - Replaced `|mu| + ||H_D||_F + ...` with shift-invariant spectral distance `||H_D - mu*I||_F + ||H_{L,00} - mu*I||_F + 2||H_{L,01}||_F + ||H_{R,00} - mu*I||_F + 2||H_{R,01}||_F + 2.0`, ensuring identical Ozaki pole selection across all bias splits $\alpha_V$ (enabling machine-precision `dI = 1.11e-16..6.66e-16` gauge invariance!).
3. **Verbatim SCF residual reporting (`#199`, resolved in `#203`):**
   - Accepted `v_star = v_cur` upon `res_inf <= tol_scf` and reported `scf_residual: final_scf_residual` verbatim (no `.min(last_residual)` under-reporting).

---

## 3. Mathematical, Physical & Formal Verification Audit

- **Electron potential energy & bias-gauge invariance (`keldysh_scf.rs` & `NegfKeldyshScf.lean` K3–K4):**
  - Consistent electron potential energy convention: $v_L = +\alpha_V V$, $v_R = -(1 - \alpha_V)V$, $\mu_L = E_F + v_L$, $\mu_R = E_F + v_R$, $H_{L,00}(V) = H_{L,00}^{(0)} + v_L I$, $H_{R,00}(V) = H_{R,00}^{(0)} + v_R I$, $H_D[v] = H_D^{(0)} + \operatorname{diag}(v)$, and $-v_{i-1} + 2 v_i - v_{i+1} = +\kappa\,\delta n_i$ ($\kappa \ge 0$, repulsive stabilizing Hartree feedback).
  - Exact linear-ramp superposition $v = v_{\text{hom}} + v_{\text{ramp}}$ + $O(N)$ Thomas elimination achieves `vac = 0.000e0`, `shift = 1.554e-15`, `sine = 1.599e-14`, `res = 7.550e-15`.
  - Anderson/Pulay DIIS normal equations `(dr^T dr + reg I) c = -dr^T r_last` with safe linear fallback verified algebraically and converges in 10–14 iterations across all nonlinear multi-site benchmarks.
- **Dual-anchor Keldysh audit & complex Hermiticity (`NegfKeldyshScf.lean` K1–K2):**
  - All 24 Lean 4 theorems inspected directly and confirmed non-vacuous: `device_ward_spectral_identity`, `keldysh_lesser_dual_anchor_decomp`, `keldysh_anchor_diff_finite_eta` ($2\eta(f_R - f_L) G G^\dagger$), `keldysh_integrand_psd`, `deltaRhoNeq_quad_psd`, `poisson1D_homog_energy_identity`, `poisson1D_unique`, `poisson1D_vacuum_linear_ramp`, `poisson1D_single_site_hartree`, `poisson1D_shift_covariant`, and master `coupled_poisson_negf_gauge_invariance`.
  - Using $\operatorname{Herm}(G^R) = \frac{1}{2}(G^R + (G^R)^\dagger)$ guarantees exact Hermiticity even for complex broken-TRS Hamiltonians.

---

## 4. Phase C EC2 Numerical & Frozen Holdout Verification (`v2`)

- **Dev Gates 1–4 (`FMT=0 CHK=0 CLP=0 DEV=0`, 41/41 PASS, P4 dev gates in 2.16 s):**
  - Dev 1a (`WideBandSystem`): $T = 0$ $\arctan$ `1.110e-16`, finite-$T$ (equal & unequal $T_L \ne T_R$) `6.470e-14`, `anchor_diff = 6.661e-16`.
  - Dev 1b (5-site `TwoTerminalSystem`): `anchor_diff = 7.955e-12`, $\lambda_{\min}(\delta\rho_{\text{neq}}^{(R)}) = +2.214\times 10^{-11}$, $\|\rho - \rho^\dagger\|_F \le 10^{-12}$, $0 \le \lambda(\rho) \le 1$, $|\operatorname{Tr}(\rho) - N_{\text{DOS}}| = 2.674\times 10^{-11}$.
  - Dev 2 (`solve_poisson_1d_dirichlet`, $N \in \{1, 5, 20\}$): `vac = 0.000e0`, `sine = 1.599e-14`, `shift = 1.554e-15`, `res = 7.550e-15`.
  - Dev 3 (**gold-standard bias-gauge invariance**, $\alpha_V \in \{0, 0.3, 0.5, 1\}$): $I_{\text{SCF}} = 1.163581704$ with **`dI = 6.66e-16`, `dn = 2.22e-16`, `dv = 3.33e-16`**, contrasted against Phase 3 fixed-$H$ drift `1.185e-2`!
  - Dev 4 (single-level Hartree charging $U = \kappa/2 = 0.8$ vs scalar bisection + 5 negative controls): `worst_nd = 2.237e-14`, `worst_I = 5.540e-14`, 5/5 fail-closed rejections.
- **Frozen Holdouts (2/2 FIRST-SHOT PASS in 2.38 s, zero amendments):**
  - **Holdout P4-A** (7-site asymmetric double barrier, $\alpha_V = 0.25$ vs $0.75$): $V = 0.4$ (`dI = 1.11e-16, dn = 2.22e-16, dv = 1.67e-16, charging = 2.757e-2, anchor = 1.25e-11`), $V = 0.8$ (`dI = 2.22e-16, dn = 3.33e-16, dv = 2.22e-16, charging = 6.164e-2, anchor = 2.51e-11`).
  - **Holdout P4-B** (15-site metallic screening, $\kappa = 0.8$): `interior_field / bare = 0.1589` (84.1% Thomas–Fermi screening), dipole $\delta n_1^* = -0.017858 < 0 < +0.017858 = \delta n_{15}^*$, spatial antisymmetry `1.44e-11`, `anchor = 2.62e-11`, gauge invariance (`0.5` vs `0.2`) `dI = 1.67e-16, dn = 2.22e-16, dv = 4.44e-16`.
- **`--no-default-features` & schema:** 51/51 (`--skip holdout_p3_b`, all 6/6 `keldysh_scf`) and 11/11 `dft-cli --test schema` PASS.
- **Scientific honesty & hygiene:** Immutable `MODEL_TAG = "tight_binding_poisson_negf_1d_model"` enforced on all outputs; full 3D plane-wave open-boundary DFT, non-orthogonal $S(\mathbf{R}) \ne I$, and spin/SOC honestly marked deferred; zero UPFs or QE source touched.

---

## 5. Sign-Off

**APPROVED (`[p4-approved]`).** Ready for `@coordinator` commit, push, and stacked Draft PR for Stage 4C + 4D-1D (`feat/negf-phase4-keldysh-scf`).
