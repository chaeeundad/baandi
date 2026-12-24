# PW+AO staged completion

For merged scope and open qualification work see the [current roadmap](README.md). The dated baseline below records the original plan.

Written by: codex (OpenAI Codex, implementer/reviewer)
Author: Codex

Tracking: #103; original NC implementation: Gemini, PR #60. Coordination: #31.

## Original boundary

At source `b11a6793384925f2b8ba4311488cb2262ff618b7`, the supported path is
spin-unpolarized norm-conserving PW+AO, including fixed occupations and neutral
Fermi–Dirac occupations, Gamma/complex k points and fixed-cell forces.
This is not full feature parity with pure PW. Existing guards remain until their
missing operators, densities and derivatives have independent validation.

## Delivery sequence

| Stage | Work and gate before enabling support |
| --- | --- |
| S0 | Auditable baseline analyzer, existing-path regression evidence and interactive scope report. No measured speedup is established. |
| S1 | Collinear fixed-sector/fixed-total-moment spin: channel Hamiltonians, occupations, densities and Pulay terms; manufactured and independent numerical checks, Lean identities and theorem-to-Rust assumptions before activation. |
| S2 | Free-total-moment PBE and site starts: qualify the actual selected driver and chemical-potential/stopping behavior. The G4D failure cannot be bypassed by deleting a guard. Fixed-M evidence does not qualify free-M. |
| S3 | Hubbard composition: mixed-basis Hubbard operator, occupation matrices and energy consistency. Forces/stress require the derivative work tracked in #78. |
| S4 | Symmetry, restart and postprocessing, each with its own ticket and invariance/round-trip checks. |
| S5 | Cell strain, basis derivatives and Pulay stress; finite-difference stress and variable-cell validation. |

NC extensions do not depend on USPP/PAW implementation. Every activation needs a
scoped ticket and tests of both the new combination and existing single-feature
paths. New physical formulations require the repository's Lean verification
workflow; S0 introduces no physical formulation or numerical-engine change.

## S0 evidence and limits

The dev08 release physics suite passed 4 tests; the MPI/MKL-feature engine and CLI
suites passed 7 and 6 tests respectively. Both command exits and the chain exit
were 0. These are regression tests, not a material timing campaign or a new
multi-rank scaling result. Commands, logs and source/toolchain provenance are in
[the evidence directory](../../tests/reference/pw-ao-baseline/dev08-b11a6793/).

The [analyzer](../../tests/reference/pw-ao-baseline/README.md) requires a separately
qualified reference, matching declared physics/parallel conditions, hash-bound
results, convergence and verification, and at least three samples per arm. It
publishes a median wall ratio only when both arms meet the declared energy and
force gates. Runner declarations remain an explicit trust boundary.

[Interactive S0 report](../../artifacts/visual-validation/pw-ao-baseline.html)
separates completed regression checks from unimplemented extensions.
[Gemini's original field/force visualizer](../../artifacts/mixed-basis-verification-visualizer.html)
remains the original implementation's visual evidence, with its authorship intact.

No new equal-accuracy material timings, spin/Hubbard support, stress support or
formal proof is claimed by S0. Subsequent stages remain open in #103.
