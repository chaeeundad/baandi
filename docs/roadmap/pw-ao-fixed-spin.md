# PW+AO fixed-spin extension: initial contract

Written by: codex (OpenAI Codex, implementer/reviewer)
Author: Codex

Issue #103, ticket PWAO-S1. Audited base: `a0788c9a`.
Status: design draft; no feature activation or proof completion claimed.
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
numerical gates. Do not claim this proposed proof module exists or is verified.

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
