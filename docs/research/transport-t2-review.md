# Independent Numerical, Mathematical & Formal Review: Bulk Transport T2 (Degenerate-Subspace Kernel & Bernstein Formal Proofs)

- **Reviewer:** `transport-reviewer` (independent cross-lane numerical, mathematical & code reviewer)
- **Worktree / Branch:** `/Volumes/990-2TB/Develop/baandi-boltz-t2` (`feat/transport-t2-subspace`, stacked on reconciled `#185` `ac921885`)
- **Date:** 2026-12-12
- **Overall Verdict:** **APPROVED (`[t2-approved]`)**

---

## 1. Executive Summary

Independent audit of the Transport T2 deliverable (`formal/BaandiMath/BaandiMath/Transport.lean`, `crates/dft-response/src/transport.rs`, `crates/dft-response/tests/transport_t2_subspace.rs`, `docs/research/transport-t2-subspace-design.md`, `docs/research/transport-t1-formal-map.md`, and `docs/validation/transport-t1-crta-deferred.md` §4) found **zero unresolved mathematical, numerical, formal, or scope defects**:

1. **Level-1 Lean 4 Formal Proofs (`Transport.lean`, 40 theorems total: 12 preserved T1 + 28 new T2):**
   - Verified on `dev08`: `LEAN_CHECK_PASS toolchain=leanprover/lean4:v4.36.0 project=/scr/mino/boltz-t2-lean3.6EFB40/formal/BaandiMath axioms_checked=211 exit_code=0`.
   - Zero `sorry`, zero `admit`, zero custom `axiom` declarations; all 211 audited declarations (including both `PhononDfpt` and `Transport`) depend strictly on `{propext, Classical.choice, Quot.sound}`.
   - Every new Section 5 (degenerate-subspace unitary invariance, Hermitian reality/symmetry, Frobenius-norm-squared PSD, diagonal reduction, even-moment PSD, Schur-complement Second Law) and Section 6 (1D/3D cubic Bernstein partition of unity, non-negativity, convex-hull enclosure, exact Hermite-to-Bernstein basis conversion, de Casteljau midpoint subdivision reproduction & enclosure soundness) theorem statement was inspected directly and confirmed non-vacuous and algebraically faithful to `crates/dft-response/src/transport.rs`.
2. **Rust Pure Numerical Core (`crates/dft-response/src/transport.rs`, ADR 0017):**
   - Strictly additive diff (`+398 / -0` lines, zero deletions, zero file I/O, zero `serde`, zero logging).
   - **T1 Non-Relaxation Contract (Deferred Item B Entry Gate 2):** Confirmed zero edits to `evaluate_transport_point_au`, `TricubicHermiteGrid::evaluate_point_au`, or any `PointStatus::DegenerateStates` guard.
   - **Defense-in-Depth Hardening (`#67` finding resolved):** `TricubicHermiteGrid::from_uniform_mesh` now fails closed on non-ascending nodal eigenvalues (`e[b] < e[b - 1]`), closing the manual-caller precondition for the IVT all-pair non-crossing guarantee in `certify_band_crossings_with_budget`.
   - **Opt-In Subspace Kernel (`subspace_velocity_trace_tensor_detailed`, `subspace_velocity_trace_tensor`, `accumulate_subspace_onsager`, `solve_subspace_crta`):** Verified fail-closed Hermiticity (`1e-9 * max(1, scale)`), trace imaginary-part & pre-symmetrization asymmetry checks (`1e-9 * max(1, d * scale^2)`), unclamped `symmetric_eigh` PSD audit (`-1e-11 * max(|lambda_max|, 1)`), and exact transpose-order matching (`R_{c,a} = delta_c V_{c,a} - sum_g X_{ga} V_{c,g}`) between `solve_subspace_crta` and Lean's `subspaceSchurComplement_psd`.
3. **EC2 Verification & Deferred Item B Exit Gate 1 (`rustc 1.99.1`, `/tmp/bci-boltz-t2-v3.WDLVBX/src`, `taskset -c 0-1`):**
   - `cargo fmt --all -- --check`: **PASS (`FMT=0`)**
   - `cargo clippy -p dft-response --all-targets -- -D warnings`: **PASS (`CLIPPY=0`)**
   - `cargo test -p dft-response --test transport --test transport_t2_subspace --test hermite_cert_counterexamples --test hermite_top_headroom_counterexamples`: **PASS (`TEST=0`, 39/39 PASS, 0 FAIL)** (`transport` 15/15, `transport_t2_subspace` 7/7, `hermite_cert_counterexamples` 9/9, `hermite_top_headroom_counterexamples` 8/8).

---

## 2. Detailed Audit

### 2.1 Lean 4 Formal Audit (`formal/BaandiMath/BaandiMath/Transport.lean`)

| Section | Theorems Audited | Independent Verification |
| --- | --- | --- |
| **Sections 1–4 (T1, preserved verbatim)** | 12 theorems (`minusDfDe_*`, `moment_*`, `sigma_over_tau_psd`, `schur_complement_*`) | Unchanged from verified `#185` (`ac921885`). |
| **Section 5 (Deferred Item B Entry Gate 1)** | 19 theorems (`rotateSubspace_isHermitian`, `unitary_mul_conjTranspose_of_conjTranspose_mul`, `trace_unitary_mul_invariant`, `trace_hermitian_mul_im_zero`, `trace_hermitian_mul_eq_ofReal`, `trace_hermitian_sq_eq_frobNormSq`, `subspaceVelocityTrace_{unitary_invariant, symm, bilinear, quad_form, quad_form_eq_frobNormSq, psd, diagonal}`, `subspaceMoment_{unitary_invariant, symm, bilinear, even_psd}`, `subspaceSchurComplement_psd`) | Proved over arbitrary finite `m` and arbitrary spatial dimension `dim : N`. `unitary_mul_conjTranspose_of_conjTranspose_mul` cleanly deduces right-unitarity from `U^H U = 1` via nonsingular determinant. `subspaceSchurComplement_psd` proves the exact Hermitian squared-trace identity $u^T (L_2 - L_1 X) u = \frac{2}{\Omega}\sum_c w_c \theta_c \operatorname{Re}\operatorname{Tr}[(\delta_c (u\cdot V_c) - (Xu)\cdot V_c)^2] \ge 0$ without requiring $X$ to be symmetric. |
| **Section 6 (Bernstein Certification Soundness)** | 9 theorems (`bernstein3Basis_{sum_eq_one, nonneg}`, `bernstein3Eval_mem_{bounds, convex_hull}`, `bernstein3DEval_mem_bounds`, `hermiteToBernstein1D_eval_eq`, `deCasteljauMid{Left, Right}_eval_eq`, `deCasteljauMid_enclosure_sound`) | Definitions `bernstein3Basis`, `hermiteEval1D`, `hermiteToBernstein1D` (`[f0, f0 + d0/3, f1 - d1/3, f1]`), and `deCasteljauMid{Left, Right}` match `crates/dft-response/src/transport.rs` (`hermite_basis`, `hermite_to_bernstein_1d`, `de_casteljau_mid_1d`) identically. |

All 28 new theorems carry explicit `#print axioms` statements and passed `scripts/check_lean.sh` on `dev08` (`axioms_checked=211, exit_code=0`).

### 2.2 Rust Implementation Audit (`crates/dft-response/src/transport.rs`)

- **Algebraic & index check on `solve_subspace_crta`:**
  For $L_0 X = L_1$ (where $L_0, L_1$ are symmetric but $X$ is in general non-symmetric), expanding $R_{c,a} = \delta_c V_{c,a} - \sum_g X_{ga} V_{c,g}$ yields:
  $$\frac{2}{\Omega}\sum_c w_c \theta_c \operatorname{Re}\operatorname{Tr}[R_{c,a} R_{c,b}] = L_2[a,b] - (L_1 X)[a,b] - (X^T L_1)[a,b] + (X^T L_0 X)[a,b] = (L_2 - L_1 X)[a,b],$$
  because $X^T L_0 X = X^T L_1$. Lines 4055–4065 compute `val = V_a * delta - sum_g V_g * x_ha[g][a]`, matching the transpose order $X_{ga}$ identically and avoiding $L_2 - L_1 X$ subtraction cancellation.
- **Fail-closed tolerances & unclamped diagnostics:**
  - `subspace_velocity_trace_tensor_detailed` validates `d >= 1`, matching square dimensions, finiteness, Hermiticity (`MAX_SUBSPACE_VELOCITY_HERMITICITY_ERR_AU = 1e-9` scaled by `scale.max(1.0)`), trace imaginary part & pre-symmetrization asymmetry (`MAX_SUBSPACE_TRACE_IMAG_TOL_AU = 1e-9` scaled by `(d * scale^2).max(1.0)`), and unclamped `symmetric_eigh` PSD (`MAX_SUBSPACE_PSD_TOL = 1e-11` scaled by `max_ev.abs().max(1.0)`).
  - `accumulate_subspace_onsager` validates positive finite `prefactor`, finite `delta`, non-negative finite `weight`, and symmetry of each input `w_tensor` (`1e-12 * max_abs.max(1.0)`).
  - `TricubicHermiteGrid::from_uniform_mesh` rejects `e[b] < e[b - 1]` with a clear diagnostic error.
- **T1 isolation & rebase cleanliness:**
  - Zero edits to `docs/validation/transport-t1-crta.md`, `docs/research/transport-185-review.md`, `Cargo.toml`, `README*.md`, or `ownership.toml`.
  - Zero UPF files committed or modified.

### 2.3 Independent Stress Suite Audit (`crates/dft-response/tests/transport_t2_subspace.rs`)

All 7 tests were reviewed and verified passing on EC2 (`v3`):
1. `subspace_velocity_trace_and_crta_are_unitary_invariant_for_d2_d3_d4`: 20 random Haar-like unitaries per $d \in \{2, 3, 4\}$ checking $W, L_0, L_1, L_2, \sigma/\tau, S, \kappa_e/\tau \le 10^{-12}$ relative error, while confirming naive diagonal velocity sum fails with $O(1)$ error.
2. `luttinger_warped_valence_manifold_invariance_and_cubic_isotropy`: 3-band warped Luttinger–Kohn $p$-manifold confirming $\le 10^{-12}$ unitary invariance and exact cubic isotropy, while naive diagonal sum drifts by $2.38\%$ (`> 1e-2`).
3. `subspace_velocity_trace_matches_single_band_diagonal_sum`: `< 1e-15` agreement across $d \in \{1, 2, 3, 4\}$.
4. `subspace_velocity_trace_rejects_non_hermitian_non_finite_and_checks_psd`: fail-closed checks on non-Hermitian, mismatched-shape, zero-dim, NaN/Inf, rank-deficient PSD, and asymmetric tensor inputs.
5. `t1_degenerate_states_default_guard_remains_strictly_active`: confirms both `evaluate_transport_point_au` and `TricubicHermiteGrid::evaluate_point_au` still return `PointStatus::DegenerateStates` on active degenerate clusters.
6. `bernstein_certificate_catches_off_midpoint_off_subgrid_active_crossing_and_headroom_dip`: constructs $p(t) = 0.2(t - 1/12)^2(t+1) - 5\times 10^{-5}$ with matched `band 0` velocities so $e_1(t) - e_0(t) \equiv p(t_x)$ is strictly positive ($> 2.5\times 10^{-4}$) at every discrete `sub = 12` midpoint sample yet crosses zero at $t^* = 1/12$; confirms Bernstein fails closed on both active crossing and top-band headroom dip, fails closed under tight subdivision budget, and keeps deep thermally inactive crossings certified `Ok`.
7. `tricubic_hermite_from_uniform_mesh_rejects_unsorted_nodal_eigenvalues`: confirms fail-closed rejection of non-ascending nodal eigenvalues.

---

## 3. Deferred Item B Gate Honesty Check

Verified that `docs/research/transport-t2-subspace-design.md`, `docs/research/transport-t1-formal-map.md`, and `docs/validation/transport-t1-crta-deferred.md` accurately report:
- **Entry Gate 1 (Lean 4 proofs):** PASSED (`dev08`, `axioms_checked=211, exit_code=0`).
- **Entry Gate 2 (T1 `DegenerateStates` default guard kept active):** ENFORCED.
- **Exit Gate 1 (Synthetic & warped Luttinger invariance $\le 10^{-12}$):** PASSED (EC2 `v3`, 39/39 PASS).
- **Exit Gates 2 & 3 (Real-material p-type MgO near-VBM `O 2p` independent reference & full replay):** OPEN (explicitly deferred to the next T2 stage; T1 guard NOT relaxed).

---

## 4. Sign-Off

**APPROVED (`[t2-approved]`).** Ready for `@coordinator` commit and clean rebase onto reconciled `#185` once live Na/MgO replay lands.
