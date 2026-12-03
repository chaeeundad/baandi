# PW+AO fixed-spin: contract and experimental qualification

Written by: codex (OpenAI Codex, implementer/reviewer)
Author: Codex

Issue #103, ticket PWAO-S1. Audited base: `a0788c9a`.
Status: test-only SCF qualification; production activation remains unsupported.
The original spatial mixed-basis implementation is Gemini's PR #60.
S0 tooling remains under review in PR #111 and is not a numerical prerequisite.

## What the code audit found

`mixed_basis::validate_request` rejects both `FixedSpin` and `SpinFermiDirac`.
`build_initial_density`, the map evaluation and the occupation/density delivery
are currently scalar-channel paths. `MixedBasisResult::orbitals_mixed` is indexed
only by k point. By contrast, `electronic::Run` already stores channel-by-k blocks,
channel densities and electron counts. Removing validation alone would violate
this output contract and leave the force path without spin-indexed orbitals.

## First supported subset

Neutral norm-conserving systems, collinear fixed-sector occupations and FD with
an explicit fixed total moment; symmetry off; existing qualified reference
routing and default radial conventions. Fixed-M PBE is distinct from free-M PBE.
The latter remains outside S1, including G4D and site-start qualification.

Use a common spatial mixed-basis embedding at each k point, with independently
solved channel Hamiltonians, occupation capacities and eigenvectors. Hartree
uses the sum of channel densities; spin XC sees both densities. Ionic and
Hartree terms must not be counted twice. NLCC follows the existing spin XC
contract, not a new ad hoc split. Reuse the existing occupation solver and
spin energy audit rather than implementing parallel formula copies.

The initial implementation decision is to keep scalar execution intact and
route supported spin requests to a separately tested channel-aware entry point
inside the opt-in mixed-basis module. Shared setup extraction is allowed only
with unchanged scalar results. Do not refactor pure-PW hot paths for this work.

## Contracts to settle before activation

| Boundary | Requirement | Planned enforcement/evidence |
| --- | --- | --- |
| Channel identity | Explicit up/down ordering, capacity one per spin orbital; identical k ordering | Typed channel storage; manufactured unequal-sector fixture |
| Spatial basis | Same retained space for both channels; no hidden spin-dependent truncation | Frozen-H Hermiticity/isometry test; shared-space identity |
| Electron/moment constraints | Both sector numbers respected; FD uses the existing fixed-moment constraint | Occupation residuals and integration checks in both channels |
| Convergence | Certificate checks both channels and the chosen variational quantity | Failed-one-channel and cancelling up/down density-error tests; no total-density-only certificate |
| Energy | One ionic/Hartree contribution; spin XC and weighted band sums; FD free energy | Existing audit plus frozen-density independent assembly |
| Derivatives | Sum channel-specific Hellmann–Feynman/Pulay terms with actual occupations | Displaced-geometry central differences at fixed constraints |
| Result identity | Native mixed orbitals retain channel/k dimensions through force evaluation | Shape and policy identity checks; reject stale scalar payload |
| MPI | Deterministic channel-then-k collectives and collective errors | Serial versus multi-rank constrained-spin results |

No derivative request may silently use scalar cached orbitals. If derivative
qualification is not ready, spin derivative requests must explicitly fail;
existing unpolarized force support must continue working.

## Formal and numerical qualification plan

Extend the existing exact mixed-basis identities by channel composition, in a
new `MixedBasisSpin.lean` module. The consequential obligations are self-adjoint
channel-block projection on the retained solver space, normalization/occupation
conservation, and the channel sum of the variational force identity. Reuse
existing spatial theorems. No proof count is an acceptance metric.

The theorem-to-Rust mapping must identify where retained-space orthonormality,
Hermiticity, channel ordering, stationary occupations and differentiability are
actually enforced. Exact-real identities do not certify floating-point Gram
truncation, finite FFT grids, or finite SCF/eigensolver residuals. These require
numerical gates. This was the initial proof plan; completed checks are recorded in the S1b section below.

First numerical fixtures: nonmagnetic scalar reduction; unequal fixed sectors;
spin exchange; Gamma and complex k; skewed cell; full-rank and truncated AO
complements; zero-AO limit; FD with separately constrained sector populations.
Use synthetic fixtures for operator/normalization bugs before expensive material
runs. Retain existing energy/force tolerances; register physical cases and their
independent oracle conditions before running them. A converged total moment
alone does not demonstrate an AFM state.

## Work ordering and open implementation questions

1. Resolve mixed-orbital channel storage without breaking the scalar output and
   derivative contract; then map existing spin energy/XC helpers for reuse.
2. Implement and qualify the isolated driver and channel certificate.
3. Implement channel derivative delivery, or explicitly reject it until qualified.
4. Run formal and numerical gates, publish a per-development interactive report,
   then enable matching CLI validate/run and engine policies together.

Free-M, Hubbard, solvation/embedding, charged/GC occupations, stress, symmetry,
restart and post-SCF remain rejected. No new dev08 reservation is taken for this
initial audit. Reserve cores/time in #31 before formal or numerical remote work.

## S1a implementation: channel-safe native orbital delivery

`MixedBasisResult::orbitals_mixed` now uses `MixedBasisOrbitals` instead of a
bare k-point vector. Its private storage distinguishes unpolarized from up/down
channels. Constructors reject empty, inconsistent or nonfinite blocks; spin
channels require matching k/band/retained-space dimensions. Different retained
space sizes at different k points remain valid. Shapes do not prove that two
channels used the same spatial embedding.

The current scalar SCF constructs the unpolarized variant without changing any
coefficient. Scalar forces require an explicit unpolarized view and reject a
collinear payload or a mismatched native k-point count. Regression tests inject
these invalid deliveries into a converged scalar state, then restore its native
orbitals and check force bits. External Rust callers that directly consumed the
old vector must use `unpolarized()` or `channel(MixedBasisChannel::...)`.

This initial implementation is a storage/dispatch precondition, not spin SCF
activation. It introduces no physical formulation and therefore no new Lean
claim. The fixed-spin driver, occupations, energy/certificate, derivative sum
and their formal/numerical qualification remain the next S1 increments.

### Next driver increment: two non-interchangeable constraints

For fixed-sector integer occupations, `SpinSector` fixes both channel counts.
For fixed-total-moment FD, `Constraint::FixedMoment` is authoritative and the
resulting channel populations may be fractional; the initial integer sector is
not a replacement for that constraint. Include a fractional-moment fixture.
A total-density Hartree residual is blind to equal-and-opposite channel errors:
certificate fixtures must perturb the two channels oppositely and verify that
such a state is rejected even when its total density is unchanged.

## S1b experimental SCF and formal assumption map

The test-only `mixed_basis::spin` module implements an actual two-channel SCF
iteration. Public CLI and engine spin dispatch remain rejected during
qualification. It reuses the existing mixed eigensolver, unit-capacity FD solver,
spin XC/NLCC adapter and orbital-density kernels. Hartree and ionic terms use the
sum of spin densities exactly once. The driver checks energy/free-energy audits,
both channel populations, eigen residuals, empty-band coverage for FD, and a
second-map certificate with a non-cancelling channel density residual.

| Lean obligation | Rust enforcement | Floating-point boundary |
| --- | --- | --- |
| `shared_embedding_channel_contract` | `Problem::new` constructs one retained `MixedBasisSpace` per k and clones it for up/down; `MixedBasisHamiltonian` projects the two channel operators | Gram truncation/isometry and Hermitian eigensolver residual tests; shape equality alone is insufficient |
| `channel_residual_zero_iff` | `channel_residual` sums both channel squared errors with positive cell quadrature weight | Finite f64 values, FFT discretization and a nonzero tolerance; a small residual is not exact zero |
| `cancelling_errors_remain_visible` | The cancelling-spin-error Rust fixture has unchanged total density but a nonzero channel residual | Constructed finite-grid example; does not certify arbitrary SCF fixed points |

The statements are in [MixedBasisSpin.lean](../../formal/BaandiMath/BaandiMath/MixedBasisSpin.lean).
Direct elaboration on dev08 with Lean 4.36.0 exited 0, and all printed
axiom dependencies are restricted to propext, Classical.choice and Quot.sound.
The full `scripts/check_lean.sh` gate passed on dev08 (exit 0). These are guarantees on
operator projection and the certificate computation space, not a claim that any
magnetic solution is the ground state. No new analytic force support is exposed.

### S1b qualification defect found before activation

The first dev08 SCF qualification failed with a channel-density residual near
0.07323 while the occupied eigen residuals were below 6e-15. The experimental
implementation concatenated both channel densities and passed the total-density
mean to a scalar charge-projecting Pulay mixer. That projection imposed the wrong
normalization on the doubled grid. The corrected implementation keeps one mixer
per channel, passes each prescribed channel population divided by cell volume,
and handles an exactly empty channel without invoking a positive-charge mixer.
This correction does not relax any convergence or energy-audit threshold.
The corrected release qualification passed all 5 tests on dev08 (exit 0); the failing log is retained in
`tests/reference/pw-ao-fixed-spin/s1b/`.

### Recorded development checks (2026-12-01)

- Release SCF qualification: 5 passed, exit 0. The two exchanged integer sectors
  both produced -0.10803742951266976 Ha in 14 iterations. The zero-AO fixture
  passed its independent pure-PW reference comparison. The PBE fixed-moment FD
  fixture converged in 77 iterations with channel populations 1.1999999999999713
  and 0.8000000000000298 electrons; free energy -0.31656051033356786 Ha.
- Initial `scripts/check.sh dft-engine`: 424 passed, 132 ignored; overall exit 1
  from duplicate test-module loading, a complex type and a range-loop Clippy lint.
  The fixes reuse the existing root test fixture, name the occupation type and
  iterate channels directly. The dev08 engine gate retry exited 0: 424 passed and 132 ignored, including the
  no-default-features production check and Clippy gate.
- These are synthetic Gamma fixtures, not independent material/QE or MPI/force
  qualification. No production spin support has been enabled.
- Interactive report: `artifacts/visual-validation/pw-ao-fixed-spin-scf.html`.
  Source and log provenance accompany the raw evidence under
  `tests/reference/pw-ao-fixed-spin/s1b/`.

### H200 validation portability (owner-directed)

The H200 host has 224 logical CPUs, while this container permits CPUs 48-95.
All H200 work files, toolchains, caches and logs stay below `~/test`.
The initial full gate passed 1294 tests and failed two CLI hash-cache tests
(exit 1; 251 ignored). A direct filesystem probe measured NFS mtime/ctime
72.03728778 seconds behind the host clock. The two tests assumed that both
clocks coincided when testing the two-second cache safety window.

The fixtures now inject the filesystem timestamp into the existing `digest_at`
clock seam, including concurrent publication and deliberate stale-digest
metadata collisions. Assertions and the two-second window are unchanged.
Production `digest()` and SCF code are unchanged; this is test clock alignment,
not a claim that the optional production digest cache supports arbitrary NFS
clock skew. The normal fresh executable hash path remains the default.
The owner requested continued H200 validation; the dev08 full-gate fallback was
cancelled (143), not reported as a passed or failed test suite. The dev08 full
Lean gate already passed (exit 0, Lean 4.36.0).

Final H200 verification: cache fixtures 6 passed, CLI gate 296 passed / 48 ignored,
full workspace gate 1296 passed / 251 ignored; all exit codes 0. Full gate
build, test, fmt, Clippy and production checks passed. These complete the S1b
experimental increment only; public activation and full S1 remain open.
