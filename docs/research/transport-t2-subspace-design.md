# Transport T2 — Basis-Invariant Degenerate-Subspace Kernel & Bernstein Formal Verification Design

- **Branch / Base**: `feat/transport-t2-subspace` (stacked on reconciled `#185` `ac921885`)
- **Scope**: Deferred Item B Entry Gate 1 (Lean 4 formal proofs), Bernstein interval certification Level-1 formal upgrade, standalone opt-in basis-invariant degenerate-subspace kernel in `dft-response`, defense-in-depth ascending nodal eigenvalue guard in `TricubicHermiteGrid`, and Deferred Item B Exit Gate 1 synthetic + Luttinger warped-valence invariance suite.
- **T1 Non-Relaxation Contract (Deferred Item B Entry Gate 2)**: **Zero** relaxation of any existing T1 `PointStatus::DegenerateStates` default guard! Both `evaluate_transport_point_au` and `TricubicHermiteGrid::evaluate_point_au` continue to fail closed on any thermally active degenerate cluster or sub-grid crossing until Deferred Item B Exit Gates 2 and 3 (full plane-wave subspace assembly and independent near-VBM p-type MgO verification) pass.

---

## 1. Level-1 Lean 4 Formal Proofs (`formal/BaandiMath/BaandiMath/Transport.lean`)

All 12 prior T1 theorems (`minusDfDe_*`, `moment_*`, `sigma_over_tau_psd`, `schur_complement_*`) are preserved verbatim. Two new formal sections are added (see [`docs/research/transport-t1-formal-map.md`](transport-t1-formal-map.md) for the complete theorem-to-Rust assumption table):

1. **Section 5 — Deferred Item B Entry Gate 1 (Basis-Invariant Degenerate Subspace Velocity Trace)**:
   - Unitary congruence Hermiticity preservation (`rotateSubspace_isHermitian`), two-sided finite-dimensional unitarity from `U^H U = I` (`unitary_mul_conjTranspose_of_conjTranspose_mul`), and exact unitary invariance `Tr((U^H V_a U)(U^H V_b U)) = Tr(V_a V_b)` (`trace_unitary_mul_invariant`, `subspaceVelocityTrace_unitary_invariant`).
   - Hermitian reality (`trace_hermitian_mul_im_zero`, `trace_hermitian_mul_eq_ofReal`) and symmetry (`subspaceVelocityTrace_symm`).
   - Exact squared Frobenius-norm identity `Tr(H^2) = sum_{i,j} |H_{ij}|^2` (`trace_hermitian_sq_eq_frobNormSq`), quadratic-form identity `u^T W u = Re Tr((sum_a u_a V_a)^2) = sum_{i,j} |(u . V)_{ij}|^2 >= 0` (`subspaceVelocityTrace_bilinear`, `subspaceVelocityTrace_quad_form`, `subspaceVelocityTrace_quad_form_eq_frobNormSq`, `subspaceVelocityTrace_psd`), and exact diagonal reduction `W_{ab} = sum_m v_{m,a} v_{m,b}` (`subspaceVelocityTrace_diagonal`).
   - Full degenerate-subspace Onsager moment invariance under independent per-cluster unitaries `U_c in U(d)` (`subspaceMoment_unitary_invariant`), moment symmetry & even-moment PSD (`subspaceMoment_symm`, `subspaceMoment_bilinear`, `subspaceMoment_even_psd`), and the Second Law of Thermodynamics (`kappa_e / tau >= 0`) for degenerate manifolds via the Hermitian squared-trace Schur complement (`subspaceSchurComplement_psd`).
2. **Section 6 — Continuous Bernstein Interval Certification Soundness (`d54bded8` & `f6284d92`)**:
   - Exact 1D cubic Bernstein partition of unity (`bernstein3Basis_sum_eq_one`), non-negativity on `[0, 1]` (`bernstein3Basis_nonneg`), 1D general & min/max convex-hull enclosure (`bernstein3Eval_mem_bounds`, `bernstein3Eval_mem_convex_hull`), and 3D tensor-product cubic Bernstein convex-hull enclosure on `[0, 1]^3` (`bernstein3DEval_mem_bounds`).
   - Exact Hermite-to-Bernstein basis conversion identity `[f0, f0 + d0/3, f1 - d1/3, f1]` reproducing `h00(t) f0 + h10(t) d0 + h01(t) f1 + h11(t) d1` identically for all `t : R` (`hermiteToBernstein1D_eval_eq`).
   - Exact de Casteljau midpoint subdivision identities on `[0, 1/2]` and `[1/2, 1]` (`deCasteljauMidLeft_eval_eq`, `deCasteljauMidRight_eval_eq`) and recursive range-enclosure soundness (`deCasteljauMid_enclosure_sound`).

---

## 2. Rust API (`crates/dft-response/src/transport.rs`, ADR 0017 Pure Numerical Core)

Zero file I/O, serde, logging, or external dependencies added.

- **`subspace_velocity_trace_tensor_detailed(v_sub: &[ComplexMatrix; 3]) -> Result<SubspaceVelocityTraceDiagnostics, ResponseError>`** and **`subspace_velocity_trace_tensor(v_sub: &[ComplexMatrix; 3]) -> Result<[[f64; 3]; 3], ResponseError>`**:
  - Fail-closed validation of non-empty (`d >= 1`), square matching dimensions, finiteness, and Hermiticity (`max |V_a - V_a^H| <= 1e-9 * max(1, max |V|)`).
  - Computes `Tr[V_a V_b]`, fails closed if `|Im Tr[V_a V_b]|` or pre-symmetrization asymmetry exceeds `1e-9 * max(1, d * max(|V|)^2)`.
  - Audits the real symmetric `3 x 3` tensor `W` via `symmetric_eigh` and rejects negative eigenvalues below `-1e-11 * max(|lambda_max|, 1)` without clamping; returns unclamped `min_eigenvalue_au`, `max_eigenvalue_au`, and all defect metrics in `SubspaceVelocityTraceDiagnostics`.
- **`accumulate_subspace_onsager(terms, prefactor)`** & **`solve_subspace_crta(clusters, volume_bohr3, mu_ha, kbt_ha, singular_rcond)`**:
  - Opt-in T2 building block assembling `L_0, L_1, L_2` from degenerate-subspace clusters, solving `L_0 X = L_1` via Cholesky factorization, and accumulating `K = T * kappa_e / tau` directly via the Lean-verified Hermitian squared-trace identity `K_{ab} = (2/Omega) sum_c w_c (-df/de)_c Re Tr[R_{c,a} R_{c,b}]` with `R_{c,a} = delta_c V_{c,a} - sum_g X_{ga} V_{c,g}` to avoid `L_2 - L_1 X` subtraction cancellation.
- **Defense-in-depth T1 hardening (`TricubicHermiteGrid::from_uniform_mesh`)**:
  - Explicitly rejects non-ascending nodal eigenvalues (`e[b] < e[b - 1]`) so manual `KBandVelocities` callers cannot bypass the IVT all-pair non-crossing invariant assumed by `certify_band_crossings_with_budget`.

---

## 3. Deferred Item B Gate Status

| Gate | Status | Evidence |
| --- | --- | --- |
| **Entry Gate 1** (Lean 4 unitary invariance & PSD proofs in `Transport.lean`) | **PASSED (`exit_code = 0`)** | `dev08` `LEAN_CHECK_PASS toolchain=leanprover/lean4:v4.36.0 project=/scr/mino/boltz-t2-lean3.6EFB40/formal/BaandiMath axioms_checked=211 exit_code=0` (zero `sorry`/`admit`/custom axioms; 12 T1 + 28 T2 theorems in `Transport.lean`) |
| **Entry Gate 2** (Keep T1 fail-closed `DegenerateStates` guard active by default) | **ENFORCED** | Unchanged T1 default paths + EC2 `v3` PASS on `t1_degenerate_states_default_guard_remains_strictly_active` |
| **Exit Gate 1** (Basis-rotation invariance `<= 1e-12` under random `U in U(d)`, `d = 2, 3, 4` + warped Luttinger `p`-manifold) | **PASSED (`exit_code = 0`)** | EC2 `v3` (`rustc 1.99.1`, `/tmp/bci-boltz-t2-v3.WDLVBX/src`, `taskset -c 0-1`): `FMT=0 CLIPPY=0 TEST=0` (`transport` 15/15, `transport_t2_subspace` 7/7, `hermite_cert_counterexamples` 9/9, `hermite_top_headroom_counterexamples` 8/8 = **39/39 PASS, 0 FAIL**) |
| **Exit Gate 2** (Real-material p-type MgO near-VBM `O 2p` independent multi-band reference `<= 3%`, `<= 2 uV/K`) | **OPEN (Next T2 Stage)** | Requires plane-wave subspace velocity assembly + Hamiltonian/Wannier or dense-pocket interpolation across warped crossings |
| **Exit Gate 3** (Zero T1 regressions under independent replay) | **OPEN (Gated with Exit Gate 2)** | T1 `DegenerateStates` default guard remains strictly active until Exit Gates 2 & 3 pass |

---

## 4. Verification Receipts

- **Level-1 Lean 4 (`dev08`, 2026-12-12)**:
  - `LEAN_CHECK_PASS toolchain=leanprover/lean4:v4.36.0 project=/scr/mino/boltz-t2-lean3.6EFB40/formal/BaandiMath axioms_checked=211 exit_code=0`
  - Static scan: `11` `.lean` files, `211` `#print axioms` entries (12 prior T1 theorems + 28 new T2 subspace & Bernstein theorems in `Transport.lean`, plus `PhononDfpt.lean` and all prior modules), `{propext, Classical.choice, Quot.sound}` only, zero `sorry`/`admit`/custom `axiom`.
- **Level-2/3 Rust Verification (EC2, `rustc 1.99.1`, `/tmp/bci-boltz-t2-v3.WDLVBX/src`, `taskset -c 0-1`, 2026-12-12)**:
  - `cargo fmt --all -- --check`: PASS (`FMT=0`)
  - `cargo clippy -p dft-response --all-targets -- -D warnings`: PASS (`CLIPPY=0`, 0 warnings)
  - `cargo test -p dft-response --test transport --test transport_t2_subspace --test hermite_cert_counterexamples --test hermite_top_headroom_counterexamples`: PASS (`TEST=0`, **39/39 passed, 0 failed**: `transport` 15/15, `transport_t2_subspace` 7/7, `hermite_cert_counterexamples` 9/9, `hermite_top_headroom_counterexamples` 8/8).
