# Independent Mathematical, Formal & Code Review: NEGF Stage 4A + 4B-1 (Non-Orthogonal Overlap $S(\mathbf{R}) \neq I$ & Collinear Spin-Resolved Transport / TMR, Issue `#222`)

- **Reviewer:** `transport-reviewer` (Independent Cross-Lane Numerical, Mathematical & Code Reviewer)
- **Date:** 2026-12-12
- **Worktree / Branch / Base Commit:** `/Volumes/990-2TB/Develop/baandi-negf-p4ab-nonortho-spin` (`feat/negf-phase4ab-nonortho-spin`, stacked on `39dd1496` Stage 4C + 4D-1D)
- **Files Audited:**
  - Design & formal map: [`docs/research/negf-phase4ab-design.md`](negf-phase4ab-design.md), [`docs/research/negf-phase4ab-formal-map.md`](negf-phase4ab-formal-map.md)
  - Lean 4 proofs: [`formal/BaandiMath/BaandiMath/NegfNonOrthoSpin.lean`](../../formal/BaandiMath/BaandiMath/NegfNonOrthoSpin.lean), [`formal/BaandiMath/BaandiMath.lean`](../../formal/BaandiMath/BaandiMath.lean)
  - Implementation & tests: [`crates/dft-negf/src/nonortho.rs`](../../crates/dft-negf/src/nonortho.rs), [`crates/dft-negf/src/collinear_spin.rs`](../../crates/dft-negf/src/collinear_spin.rs), [`crates/dft-negf/src/lib.rs`](../../crates/dft-negf/src/lib.rs), [`crates/dft-negf/tests/nonortho_spin.rs`](../../crates/dft-negf/tests/nonortho_spin.rs)
  - Validation receipt: [`docs/validation/negf-phase4ab-nonortho-spin.md`](../validation/negf-phase4ab-nonortho-spin.md)
- **Overall Verdict:** **PASS (zero blocking defects; 2/2 frozen holdouts FIRST-SHOT PASS with zero amendments or tolerance relaxations)**

---

## 1. Phase A Audit — Pre-Run Mathematical Conventions, Signs & Holdout Freeze

Audited [`docs/research/negf-phase4ab-design.md`](negf-phase4ab-design.md) before viewing any EC2 implementation runs:

1. **Asymmetric complex-$z$ non-orthogonal operator contract (`K(z) = z S - H`):**
   - Verified that at $z = E + i\eta$ ($\eta > 0$), $K_{10}(z) = z S_{01}^\dagger - H_{01}^\dagger \neq K_{01}(z)^\dagger = \bar{z} S_{01}^\dagger - H_{01}^\dagger$ whenever $S_{01} \neq 0$.
   - Verified that generalized Lopez Sancho–Rubio decimation tracks `alpha = K_out` and `beta = K_in` independently (never `adjoint(alpha)`), with exact sign-preserving updates $\varepsilon_s' = \varepsilon_s - \alpha \varepsilon^{-1} \beta$, $\varepsilon' = \varepsilon - \alpha \varepsilon^{-1} \beta - \beta \varepsilon^{-1} \alpha$, $\alpha' = -\alpha \varepsilon^{-1} \alpha$, $\beta' = -\beta \varepsilon^{-1} \beta$, and that self-energies use $+z$ on both coupling factors: $\Sigma_L = (z S_{LD}^\dagger - V_{LD}^\dagger) g_L (z S_{LD} - V_{LD})$, $\Sigma_R = (z S_{DR} - V_{DR}) g_R (z S_{DR}^\dagger - V_{DR}^\dagger)$.
   - Verified exact generalized Ward identity $A = i(G^R - G^A) = G^R(\Gamma_L + \Gamma_R + 2\eta S_D)G^A$ and exact Caroli transmission $T(E) = \operatorname{Re}\operatorname{Tr}[\Gamma_L G^R \Gamma_R G^A]$ with zero extra $S_D$ factors.
2. **Exact 1D non-orthogonal chain & barrier analytic oracle:**
   - Independently verified $\cos k = (E - \varepsilon_0)/(2(t - Es))$ for $|s| < 1/2$ ($\varepsilon_0 = 0.2, t = -1.0, s = 0.25 \implies E(k) \in [-1.2, +4.4]$) and exact wave-matching barrier transmission $T(E) = \frac{4(t - Es)^2 \sin^2 k}{4(t - Es)^2 \sin^2 k + (U + E(1 - s_D))^2}$.
3. **Pre-run Holdout P4AB-B refinement:**
   - Flagged exact Stoner-split lead band-edge breakpoints `[-2.8, -2.6, -1.4, -1.2, 1.2, 1.4, 2.6, 2.8]` prior to any holdout execution so G7-K15 integrates cleanly across $\sqrt{E - E_b}$ van Hove singularities without wasting subdivisions (`#210`, frozen in `#211`).
   - Independently verified the 4-site asymmetric non-orthogonal barrier Stoner MTJ in pure Python prior to EC2 execution: positive TMR across the bias window (`TMR_opt(E=0.1) = +0.200984` at $T = 0$, consistent with thermally broadened `lin_TMR_opt = +0.178755` at $k_B T = 0.04$).
4. **Scientific honesty & model tags:**
   - `NONORTHO_MODEL_TAG = "nonorthogonal_fixed_h_caroli_negf"` (fixed-$H$ coherent non-orthogonal Caroli transport).
   - `COLLINEAR_SPIN_MODEL_TAG = "collinear_spin_no_soc_no_spin_flip"` (two uncoupled collinear spin channels with strict $g_s = 1$ per channel; non-collinear SOC / spin-flip $2N \times 2N$ spinors cleanly deferred to Stage 4B-2).

---

## 2. Phase B Audit — Static Code, Lean 4 Formalization & Architecture

### 2.1 Level-1 Lean 4 Audit (`NegfNonOrthoSpin.lean`)
- Audited all 20 theorems across Sections `N1`–`N3` in [`formal/BaandiMath/BaandiMath/NegfNonOrthoSpin.lean`](../../formal/BaandiMath/BaandiMath/NegfNonOrthoSpin.lean) and their Rust hypothesis map in [`docs/research/negf-phase4ab-formal-map.md`](negf-phase4ab-formal-map.md):
  - `N1`: `congruence_broadening`, `congruence_resolvent_eq`, `congruence_green_inv`, `congruence_caroli_transmission_invariant`, `lowdin_orthonormal_reduction`, `nonortho_ward_spectral_identity`, `nonortho_ward_lossless` (exact matrix-level identities over $\mathbb{C}^{n \times n}$ proving Caroli trace congruence invariance with no extra $S_D$ factor and exact $+2\eta S_D$ Ward term).
  - `N2`: `blochOverlap1D_hermitian`, `nonortho1D_overlap_pos`, `nonortho1D_dispersion_bounded`, `nonortho1D_generalized_eigen_iff`.
  - `N3`: `nonmagnetic_spin_reduction`, `spin_bias_reversal_parity`, `spinTotal_power_nonneg`, `spinPolarization_abs_le_one_nonneg`, `spinPolarization_abs_le_one_nonpos`, `spinPolarization_halfMetal`, `tmr_nonmagnetic_zero`, `tmr_pess_eq_opt_div`, `tmr_pos_and_bounded`.
- Verified first-shot zero-error `dev08` receipt (`#212`):
  `LEAN_CHECK_PASS toolchain=leanprover/lean4:v4.36.0 project=/scr/mino/negf-p4ab-lean.pH68SO/formal/BaandiMath axioms_checked=276 exit_code=0` (`{propext, Classical.choice, Quot.sound}` only; zero `sorry`/`admit`/custom axioms).

### 2.2 Rust Implementation & Architectural Audit
- **`crates/dft-negf/src/nonortho.rs`:**
  - Verified generalized $2n \times 2n$ companion-matrix Bloch-mode surface Green's function (`nonortho_surface_green_modes`): solves $\begin{pmatrix} 0 & I \\ -K_{\text{out}}^{-1} K_{\text{in}} & -K_{\text{out}}^{-1} K_{00} \end{pmatrix} w = \lambda w$, requires exact $n$-mode decaying split $|\lambda| < 1$, builds $F = U \Lambda U^{-1}$ and $g = (K_{00} + K_{\text{out}} F)^{-1}$, and certifies exact generalized Dyson residual `||(K_00 - K_out g K_in) g - I||_F / sqrt(n) <= dyson_tol` (`1e-8`).
  - Verified `NonOrthoSurfaceMethod::Auto` falls back cleanly to `nonortho_surface_green_decimation` (exact asymmetric complex-$z$ Sancho–Rubio) when $K_{\text{out}}(z)$ is singular (e.g., $n_{\text{PL}} > 1$ sparse blocks) or ill-conditioned, with identical fail-closed Dyson residual certification.
  - Verified `NonOrthoRealSpaceHamiltonian`: single `1/g(R)` applied once in `bloch_pair` and `fold_transverse` (`exp(+i 2 pi k . R)` matching ADR 0059/0060/0072), fail-closed Hermiticity & conjugate partner & degeneracy checks for both $H(\mathbf{R})$ and $S(\mathbf{R})$, union $n_{\text{PL}} = \max(1, \max |R_t|)$, and strict Bloch SPD validation $S(k_t) \succ \tau_S I$ across $k_t \in \{0, \pi\}$ plus `bloch_spd_samples = 64` uniform points.
  - Verified `lowdin_orthogonalize_system` fails closed (`UnsupportedOperation`) whenever inter-block overlap (`s01`, `v_ld_s`, `v_dr_s`) is nonzero.
- **`crates/dft-negf/src/collinear_spin.rs`:**
  - Verified fail-closed `validate_single_spin_config` requiring `config.spin_degeneracy == 1` (`Err(InvalidSpinDegeneracy)` on `g_s != 1`, never silently overwriting or double-counting spin).
  - Verified `spin_polarization` returns `Ok(None)` when $|a + b| \le \tau_{\text{pol}}$ (no `NaN` at $V = 0$ or inside band gaps) and rejects non-finite inputs or negative tolerances.
  - Verified `compute_tmr` fails closed (`ZeroDenominator`) on $|I_{AP}| \le \tau_{\text{tmr}}$ or $|I_P + I_{AP}| \le \tau_{\text{tmr}}$; `mtj_tmr_from_iv` validates bias-grid alignment and pairs finite-bias `Option<TmrValues>` with zero-bias linear-response conductance TMR.
  - Verified atomic-unit conversions `1 (e/h)*Ha = 1/(2 pi) a.u.` and `1 (e^2/h) = 1/(2 pi) a.u.` match `landauer_iv.rs`.
- **ADR 0017 & repo hygiene:**
  - Zero file I/O, zero `serde`, zero logging in `crates/dft-negf/src/`.
  - Zero edits to Phase 1 `greens.rs`/`two_terminal.rs`, root `Cargo.toml`, `ownership.toml`, or `README*.md`; zero UPF files tracked; `git diff --check` clean.

---

## 3. Phase C Audit — EC2 Numerical Verification & One-Shot Frozen Holdouts

Verified [`docs/validation/negf-phase4ab-nonortho-spin.md`](../validation/negf-phase4ab-nonortho-spin.md) against the EC2 `v3` receipt (`SUMMARY_P4AB_V3: FMT=0 CHK=0 CLP=0 DEV=0 HOLDOUT=0 NODEF=0 SCHEMA=0`):

| Gate / Holdout | Key Measured Metrics | Frozen Gate | Verdict |
| --- | --- | --- | :---: |
| **Dev 1** (1D non-ortho chain & barrier) | Pristine in-band `1.601e-10`, out-of-band `7.805e-21`, analytic barrier `1.976e-10`, `Modes` vs `Decimation` `1.665e-15`, Ward `1.292e-16` | $\le 10^{-8}$ / $\le 10^{-9}$ / $\le 10^{-8}$ | **PASS** |
| **Dev 2** (Löwdin & general congruence) | `|T_no - T_Lowdin| = 1.554e-15`, `|T(P) - T(I)| = 1.332e-15`, Ward `4.034e-16` / `5.043e-16`, `s01 != 0` Löwdin `Err` | $\le 10^{-10}$ / $\le 10^{-8}$ | **PASS** |
| **Dev 3** (`(H(R), S(R))` packing & SPD) | Folded bands `3.997e-15`, bulk `T` vs Bloch channels `1.465e-9`, `min_bloch_s_eig = 0.796945`, `3/3` negative controls `Err` | $\le 10^{-10}$ / $\le 10^{-8}$ / `3/3 Err` | **PASS** |
| **Dev 4** (Non-magnetic reduction & guards) | `i_err = g_err = t_err = max_pol = max_tmr = 0.000e0`, `4/4` fail-closed guards `Err` | $\le 10^{-13}$ / `4/4 Err` | **PASS** |
| **Dev 5** (Stoner MTJ & half-metal) | `TMR_opt(0.3) = +0.206061`, `TMR_pess(0.3) = +0.093407`, `lin_TMR_opt = +0.207530`, `anti = id_err = 0.000e0`, half-metal $P_T = \pm 1$ | $\le 10^{-12}$ / $\le 10^{-13}$ / `TMR > 0` | **PASS** |
| **Holdout P4AB-A** (`4x4` $\mathbf{k}_\perp$ 2-orb $S \neq I$, $n_{\text{PL}}=2$) | `min_s_eig = 0.651739`, folded `6.661e-15`, `|T_avg - N_ch_avg| = 7.488e-9`, `max_ward = 2.495e-8` | $\le 10^{-10}$ / $\le 10^{-7}$ | **FIRST-SHOT PASS** |
| **Holdout P4AB-B** (Asymmetric 4-site $S \neq I$ Stoner MTJ) | `lin_TMR_opt = +0.178755`, `TMR_opt(0.2) = +0.166567`, `TMR_opt(0.4) = +0.139024`, `max_anti = id_err = 0.000e0`, `v0_tmr_err = 3.233e-9` | $\le 10^{-12}$ / $\le 10^{-13}$ / $\le 10^{-7}$ | **FIRST-SHOT PASS** |
| **Build / Feature / Schema Gates** | `fmt`, `check`, `clippy -D warnings`, `--no-default-features` (`58/58`), `dft-cli --test schema` (`11/11`) | All exit `0` | **PASS** |

---

## 4. Non-Blocking Observation

1. In `tests/nonortho_spin.rs` (`holdout_p4ab_a_2d_transverse_nonortho_lattice_4x4`, lines 1130–1148), the `lowdin_bloch_err` check computes `S(k)^{-1/2} H(k) S(k)^{-1/2}` directly and compares against `hr.bloch_eigenvalues(...)`, which uses the same Löwdin helper internally (hence `0.000e0`). This is non-blocking because `folded_err` (`6.661e-15`, comparing $4 \times 4$ folded `(H_PL, S_PL)` against $2 \times 2$ unfolded `(H(k), S(k))` at $k_t$ and $k_t + 0.5$) and `t_avg_err` (`7.488e-9`, comparing Caroli NEGF transmission against the independent generalized Bloch channel count across all 16 $\mathbf{k}_\perp$ points) provide genuine independent cross-checks.

---

## 5. Final Sign-Off

Stage 4A (Non-Orthogonal Overlap $S(\mathbf{R}) \neq I$) and Stage 4B-1 (Collinear Spin-Resolved Transport & TMR) pass every Phase A, Phase B, and Phase C criterion with **zero blocking defects**, **276/276** verified Lean 4 theorems on `dev08`, and **2/2 first-shot passes** on Frozen Holdouts P4AB-A and P4AB-B. Approved for commit and stacked Draft PR publication (`[p4ab-approved]`).
