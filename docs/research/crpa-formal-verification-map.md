# cRPA formal verification map (R4B-CRPA slice 1)

Lean module: [`formal/BaandiMath/BaandiMath/Crpa.lean`](../../formal/BaandiMath/BaandiMath/Crpa.lean)
(design [`crpa-r4-design.md`](../roadmap/crpa-r4-design.md) section 8 items
1-4; ADR [0062](../decisions/0063-crpa-conventions.md)).

Build status: **not built**. The module was written on the Mac, which has no
Lean toolchain; it must pass `bash scripts/check_lean.sh` on dev08 (Lean
v4.36.0, Mathlib pinned by `formal/BaandiMath/lakefile.toml`) before any
statement here is called verified. Record the exit code and toolchain in
this file when it does. Item 5 (occupation pairing) is slice 2; its numerical
oracle already runs (`fractional_occupations_fold_by_time_reversal`).

| Theorem | Statement (exact reals / complex) | Where the hypothesis holds in Rust | f64 / truncation bridge (numerical gate) |
| --- | --- | --- | --- |
| `weight_nonneg`, `weight_sum` | `p_r = sum_i |U_ri|^2 >= 0`; unit columns give `sum_r p_r = N_orb` | `CorrelatedSubspace::new` checks `U^H U = I` (1e-12 Loewdin, 1e-8 imported) and `|sum_m p_mk - N_orb|` (`dft_response::subspace`) | handoff gates; `crpa::BandFactor.weight` is the stored `p_mk` |
| `unit_interval_of_sq_le` | `p^2 <= p => 0 <= p <= 1` (diagonal of the Hermitian idempotent `U U^H`) | `CorrelatedSubspace::new` rejects weights outside [0, 1] | `constraint` clamps `1 - p_n p_m` to [0, 1] (only roundoff can leave it) |
| `constraint_bounds` | `p_a, p_b in [0, 1] => 1 - p_a p_b in [0, 1]` | `crpa::constraint(Scheme::Weighted, ..)` | column weights non-negative: `Accumulator::add_weighted` rejects negative weights |
| `weight_eq_projector_diag`, `projector_invariant`, `weight_invariant` | `p_r = (U U^H)_rr`; `(UQ)(UQ)^H = U U^H` for `Q Q^H = 1` | gauges of any method (Loewdin, Wannier90) enter cRPA only through `p` and `M^q` | test `constraint_factors_and_guard` (`|p(U) - p(UQ)| < 1e-14`); tensor covariance 1e-10 (`limits_loewner_and_covariance_at_finite_q`) |
| `isolated_weighted_eq_band` | `p in {0, 1} => 1 - p_a p_b` equals the band factor | windows with `|W(k)| = N_orb` give square unitary `U(k)`, `p = 1` up to roundoff | `weighted == band` to 1e-12 relative (engine test `isolated_manifold_schemes_limits_and_order`: 1.5e-19) |
| `screened_le_bare`, `screening_antitone` | eigenvalue form of `(1 - X)^-1 <= 1` for `X <= 0` and of `X_f <= X_r <= 0 => (1 - X_f)^-1 <= (1 - X_r)^-1` (commuting case; i.e. `U_full <= U_r`; the conclusion was reversed before 2026-11-29 and the statement was false) | `chi0_r` is accumulated as `-(Q Q^H)` with non-negative column weights `c (f_n - f_m) s_k`, so `X_r` is Hermitian NSD; `c <= 1` gives `chi0_full <= chi0_r` | Cholesky pivots of `1 - X_r` >= 1 (`ContractionStats.min_pivot`); Loewner margins `V - U_r`, `U_r - U_full` >= -1e-12 of the largest eigenvalue (core and engine tests) |
| `congruence_le` | quadratic-form order is preserved by `S^T (.) S` | the tensor is `S^H W S` with `S = v^1/2 M` (`crpa::contract_finite`, `contract_optical`) | same Loewner gates in pair space |

Boundaries not covered by the proofs (bridged by the numerical gates):
the general non-commuting operator monotonicity of `X -> (1 - X)^-1` is
stated in eigenvalue form only (the numerical Loewner gates check the matrix
statement on every fixture); floating-point roundoff (gates at 1e-12 to
1e-14); plane-wave truncation of the response and bare spheres; the q = 0
head (Madelung, mini-zone or sphere constant) and the O(1/N_q) remainder of
the q = 0 cell, measured by the mesh series of R4C level 1 A/B.
