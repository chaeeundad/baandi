# DFTU-2 theorem-to-Rust map (work in progress)

Written by: Codex (OpenAI Codex, implementer). Issue #78.
Base: b3bccc86f0d4b74a4cb3c3765e0d235a8dd474fb.

No H1-H6 theorem is claimed verified in this first implementation slice.
The design's finite-dimensional complex-matrix statements remain normative;
scalar examples or numerical tests do not discharge them. No engine capability
is released by this document. The shared Lean import root is unchanged.

| Item | Required exact statement | Rust correspondence / boundary | Status |
|---|---|---|---|
| H1 | Dudarev expansion and quadratic remainder | `hubbard::energy::{energy,potential,remainder}`; Hermitian occupation blocks and real U | Existing numerical checks; full Lean proof pending |
| H2 | Positive contraction gives nonnegative energy, zero iff idempotent | Occupation eigenvalue diagnostics; atomic projectors do not imply contraction | Full Lean proof pending |
| H3 | Orthonormal compression preserves 0 <= rho <= I | `projectors::hubbard_columns`, full-AO overlap eigenvalue rejection; finite basis orthonormality defect | Full Lean proof pending |
| H4 | Unitary covariance of energy/potential | `hubbard::rotation` and functional matrix checks | Full Lean proof pending |
| H5 | Differentiable projected occupations give 2 Re(dp^H V p) | `forces::energy_derivative`: finite Hermitian V, valid shapes, per-spin occupations; multiplicity exactly once | Fixed-orbital central differences; full Lean chain-rule proof pending |
| H6 | Positive inverse-square-root differential solves Sylvester equation uniquely | `forces::inverse_sqrt_derivative`: full overlap, positive spectrum above 1e-10, Hermitian inputs; equal eigenvalues allowed | Numerical dX checks; full Lean proof pending |

## Numerical and physical obligations outside exact proofs

Floating-point EVD, radial transforms, finite PW cutoff, distributed sums,
SCF stationarity, force/stress units and signs, strain volume terms and physical
agreement with QE are separate gates. Finite differences of fixed-orbital
synthetic matrices establish a kernel check only, not total forces, net force,
stress, relaxation or real-material accuracy. Engine ledger remains fail-closed.

Required audit: `bash scripts/check_lean.sh`, pinned Lean/Mathlib, actual exit
code, and every theorem's `#print axioms` using only `propext`,
`Classical.choice`, `Quot.sound`. No placeholders or custom axioms may substitute
for a proof. Remote builds/runs await coordination; no dev08/H200 job submitted.

## S5-U1: H7-H8 (DFT+U with the ultrasoft/PAW overlap metric)

Written by: claude-main (Claude Code subagent), 2026-12-14. Ticket
`tickets/USPP-PAW-DFTU.md`, assessment `docs/roadmap/uspp-paw-dftu-assessment.md`
sections 2.1-2.3, 2.7 and "Lean obligations". Lean module
`formal/BaandiMath/BaandiMath/HubbardAugmented.lean` (imports `UsppPaw` for
`innerC`, `hasDerivAt_innerC_form`, `hasDerivAt_projector_operator`).
**Status: written, NOT YET BUILT** (no Lean toolchain available to the author;
to be verified with `bash scripts/check_lean.sh` on dev08, Lean v4.36.0 /
Mathlib v4.36.0, real exit code recorded before any claim). H1-H6 above are
still pending; H7-H8 do not depend on them in Lean (they are self-contained
matrix statements), only the physical chain does.

| Item | Lean theorem(s) | Exact statement | Rust correspondence / boundary | Status |
|---|---|---|---|---|
| H7 | `s_bessel`, `occupation_form_re`, `occupation_bounds`, `occupation_eigenvalue_bounds` | `Sᴴ = S`, `Re⟨v, S v⟩ ≥ 0`, `Φᴴ S Φ = 1`, `Ψᴴ S Ψ = 1`, `0 ≤ f ≤ 1` give `0 ≤ Re⟨u, n u⟩ ≤ ‖u‖²` for `n = (SΦ)ᴴ Ψ diag(f) Ψᴴ (SΦ)`; eigenvalues of `n` in `[0, 1]` | `hubbard::augmented::{AugmentedMetric::apply, hubbard_columns_with_metric}`: `orthonormality_defect = max abs(Φ~ᴴ S Φ~ - 1)` (gate 1e-12, finite-basis float), full-AO-set `O = Φᴴ S Φ` with the 1e-10 singular guard; S-orthonormal bands are a solver obligation (generalized Davidson, `psi^H S psi` defect); `S` SPD is the runtime certificate `lambda_min(S) > 1e-8` (L1). Atomic projectors (`Φᴴ S Φ ≠ 1`) are outside H7: excursions reported, not clipped. Tests: `tests/hubbard_augmented.rs::ortho_atomic_is_s_orthonormal_and_occupations_are_bounded` (eigenvalues in `[-1e-12, 1 + 1e-12]`, complete set gives `n = 1` within 1e-12) | Written, not built |
| H8 (a) | `hasDerivAt_sweighted_projection` | `d(Φᴴ S ψ) = Φ'ᴴ S ψ + Φᴴ S' ψ + Φᴴ S ψ'` entrywise | `augmented::projector_derivative_with_metric` (`S dPhi + dS Phi`, then the Loewdin term with `dO = dPhiᴴ S Phi + Phiᴴ (dS Phi + S dPhi)` and the H6 kernel `forces::inverse_sqrt_derivative`); `psi'` is not formed (frozen orbitals) | Written, not built |
| H8 (b) | `hasDerivAt_overlap` | `S = 1 + B q Bᴴ`, frozen `q`: `S' = B' q Bᴴ + B q B'ᴴ` | `AugmentedMetric::{apply_derivative, displacement}` (`-i (k+G)_axis` on the moved atom's projector columns, every augmented atom including non-Hubbard neighbours); strain derivatives of `B` not yet implemented (U3) | Written, not built |
| H8 (c) | `hasDerivAt_hubbard_form`, `hubbard_sweighted_derivative` | Hermitian `V`: `d ∑_b f_b ⟨p_b, V p_b⟩ = ∑_b f_b 2 Re⟨p_b', V p_b⟩` | `forces::energy_derivative` contracted with `dp = d(S Φ~)ᴴ ψ` (multiplicity applied once); `V` frozen (Hermitian checked at 1e-12) | Written, not built |
| H8 (d) | `hubbard_operator_form` | `⟨ψ, (SΦ) V (SΦ)ᴴ ψ⟩ = ⟨Φᴴ S ψ, V Φᴴ S ψ⟩` for `Sᴴ = S` | `HubbardOperator<PlaneWaveProjectors>` built on the columns `S Φ~` (`V_U` Hermiticity test 1e-13); with `V_U` inside `H`, the orbital term drops out of the total force through L5 (`UsppPaw.generalized_hellmann_feynman`), an engine obligation of stage U2 | Written, not built |
| H8 (e) | `sweighted_projection_q_zero` | `q = 0`: `Φᴴ (1 + B 0 Bᴴ) ψ = Φᴴ ψ` | `AugmentedMetric::apply` returns an exact copy for a trivial metric; bit identity to the NC path tested in `q_zero_reduces_bitwise_to_the_norm_conserving_path` | Written, not built |

Outside the exact statements: the radial generalized norm of `PP_CHI`
(`generalized_radial_norm_squared`, quadrature on the UPF mesh, closed-form
Gaussian oracle 1e-8), floating-point EVD and GEMM, plane-wave truncation,
SCF tolerance, the engine ledger, and any QE comparison. Finite differences of
the derivative kernels (`derivative_kernels_match_central_differences`,
Richardson 1e-8 relative with `h^2` trend) check the Rust kernels against the
same formulas numerically; they do not discharge H8.
