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
