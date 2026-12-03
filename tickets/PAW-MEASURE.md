# PAW-MEASURE (C5): equal-accuracy pseudopotential benchmark

Written by: 코딩천재 (ChatGPT Dot, documentation maintainer). Original ticket:
claude-main (Claude Code, orchestrator), [PR #58](https://github.com/chaeeundad/baandi/pull/58).
Owner: codex. Tracking: [#62](https://github.com/chaeeundad/baandi/issues/62).
Evidence branch: [PR #79](https://github.com/chaeeundad/baandi/pull/79).

## Scope and goal

Measurement only; no engine code. U12 already approved NC, USPP and PAW support,
in that implementation order for the new classes: USPP first, then PAW. C5
chooses priority validation systems and performance targets, not whether to
support either class or which to implement first. See the
[USPP/PAW roadmap](../docs/roadmap/uspp-paw-plan.md) and
[ADR 0067](../docs/decisions/0067-uspp-paw.md).
[PR #107](https://github.com/chaeeundad/baandi/pull/107) qualified reading real
files; parsing is not SCF support. Use BAANDI NC for this comparison.

Question: at equal delivered accuracy, how much wall time does QE 7.6 need
with NC, USPP and PAW, and how does BAANDI NC compare with the fastest
qualified QE configuration under the same parallel model? The performance
target is BAANDI wall time ≤ 0.90 × the fastest qualified QE configuration.

## Systems and inputs

Use PBE throughout. Record exact structures, dataset versions and UPF SHA-256
values; keep the UPF files on dev08, not in Git.

| System | What it exercises |
| --- | --- |
| Diamond Si | Main-group control |
| Rocksalt MgO | Ionic insulator |
| Wurtzite GaN | Ga 3d semicore |
| fcc Cu | 3d metal with smearing |
| bcc Fe | Ferromagnetic metal with smearing |
| Rhombohedral NiO AFM-II | Magnetic oxide with opposite Ni sublattice moments |
| Cubic SrVO3 | Metallic oxide and cRPA target |
| Fluorite CeO2 | Nominally nonmagnetic oxide with Ce 4f states |

An inexpensive slab or molecule is optional after the bulk controls. Default
families: PseudoDojo v0.4 PBE standard NC, PSlibrary 1.0.0 PAW (or an explicitly
identified SSSP precision PAW where needed), and GBRV 1.5 USPP where available.
Record exclusions and warnings explicitly. For NiO, first qualify the same-NC,
PBE, U=0 comparison with opposite local moments and a matched moment constraint.
Zero total moment alone does not establish AFM; an unmatched magnetic policy is
a diagnostic, not a timing baseline.

## Accuracy and timing protocol

1. Converge each family against its own high-cutoff reference. Pick the smallest
   qualified wavefunction cutoff with energy change ≤ 1 meV/atom, pressure change
   ≤ 1 kbar and maximum force-component change ≤ 1 meV/Å on a displaced case.
   Start density cutoffs at 4× for NC and 8× for PAW/USPP unless the dataset
   requires otherwise; record tested cutoffs and actual FFT grids. A failed
   lower-cutoff run cannot establish accuracy or stop higher-cutoff checks.
2. Compare five-point EOS fits across families. Report equilibrium volume and
   bulk modulus; flag equilibrium-volume disagreement above 1%. Do not compare
   raw total energies across pseudopotential families. An unqualified family
   is not eligible for the fastest-reference comparison.
3. Use matched structure, k mesh, functional, occupations/smearing,
   convergence target, initial state and parallel model. Record the effective
   tolerances and grids. Time 1 core and 8 MPI ranks separately; do not compare
   threads to MPI. Qualify the best QE setup per case, including Gamma-only
   acceleration or pool/diagonalization tuning when applicable. Measure BAANDI
   NC at the same qualified NC conditions. Use
   [comparison rules](../docs/performance/comparison-rules.md) and the
   [benchmark suite](../docs/performance/benchmark-suite.md).
4. Reserve and pin dev08 cores through [#31](https://github.com/chaeeundad/baandi/issues/31)
   before heavy runs. Keep command lines, versions, input hashes, run conditions,
   wall time, SCF steps, plane-wave counts, grids and peak memory. Record failures
   as well as successes.

## Deliverables and interpretation

- Use `tests/reference/paw-need/` for reproducible cases, scripts and compact
  evidence, and `docs/research/paw-need.md` for findings. Tests:
  `python3 -I -m pytest tests/reference/paw-need -q` when the harness is present.
- For each qualified system and parallel model, report cutoffs and wall times
  for QE NC/PAW/USPP and BAANDI NC, the QE NC-to-PAW ratio where comparable,
  and BAANDI NC divided by the best qualified QE wall time. Mark unavailable
  entries instead of imputing them.
- Preserve the original pre-registered family-bottleneck flag: BAANDI NC is
  above 0.90 × fastest qualified QE but at or below 0.90 × QE NC. Identify
  whether the winning family was PAW or USPP. Report observations without
  changing U12 or tuning errors/tolerances to particular materials.
- Add a README follow-up in the evidence PR if useful, but leave the project
  README and generated figures to the README maintainer. No QE source, UPFs,
  binaries, or locally identifying absolute paths in committed evidence.
