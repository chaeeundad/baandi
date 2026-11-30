# C5 pseudopotential-family comparison: preparation status

2026-11-30, issue #62, branch `codex/paw-need`, base `e115dd76`.

There is no measured NC/PAW/USPP speed result yet. The owner already approved
USPP/PAW support; this measurement will inform implementation priorities and
targets, not revoke or grant scope approval.

The [measurement harness](../../tests/reference/paw-need/README.md) defines
eight ideal prototype cases, within-family cutoff convergence, five-point EOS
checks, provenance and the unchanged PAW-bound predicate. No engine source,
production tolerance or default is changed.

## Availability established on dev08

The [potential manifest](../../tests/reference/paw-need/dev08-2026-11-30/potentials.json)
records provider URLs, file SHA-256, UPF headers and valence counts. All ten
available NC elements match the pinned PseudoDojo 0.4 PBE standard archive
byte for byte. Eleven scalar-relativistic PBE PAW files came from the official
QE PSlibrary table. The GBRV 1.5 archive supplies ten requested elements;
individual files retain their published version numbers.

| Case | NC | PAW | GBRV USPP | BAANDI NC input validation |
| --- | --- | --- | --- | --- |
| Si | available | available | available | exit 0 |
| MgO | available | available | available | exit 0 |
| GaN | available | available | available | exit 0 |
| Cu | available | available | available | exit 0 |
| Fe | available | available | available | exit 0 |
| NiO AFM-II | available | available | available | waiting for per-site moments in PR #59 |
| SrVO3 | available | available | available | exit 0 |
| CeO2 | Ce absent | available | Ce absent | unavailable under the specified NC family |

Validation used 80 Ry on the six supported inputs. It establishes input
acceptance only, not SCF convergence, delivered accuracy, equilibrium volume
or physical validation of these potentials. Ga has 13 valence electrons in
the selected NC/PAW files and 19 in GBRV; report this model difference when
interpreting the eventual family comparison.

## Pending measurement gates

1. Obtain an uncontended dev08 window. Issue #31 contains the requested
   socket-0 cores 0-7 and initial 4-8 hour estimate; refine that estimate from
   a pilot. Do not infer availability from stale idle markers.
2. Run the equilibrium/displaced cutoff ladders, confirm each high-cutoff
   reference, inspect magnetic branches, then qualify the smallest cutoff
   whose higher tested points also pass all three tolerances.
   The generator emits a paired, PBE-only NiO AFM input with opposite Ni
   seeds using #59's interface. After that dependency merges, run the
   [magnetic-state pilot](../../tests/reference/paw-need/README.md#nio-pilot-before-a-bulk-campaign)
   before a NiO bulk campaign; it has not been executed yet.
3. Run five-point EOS at qualified cutoffs; flag V0 disagreements above 1%.
4. Match actual NC FFT grids and band counts across engines, scan valid QE
   pool/diagonalization configurations, and verify delivered accuracy against
   tight references. Time one-core and MPI-eight models separately, with both
   BAANDI verification modes, three or more samples per condition.
5. Record every failed attempt, raw output and provenance; compute medians,
   spread and the pre-registered flag only for qualified results. No result
   for missing Ce families may be estimated or silently substituted.

The complete task remains open; preparation tests are not a completed
performance campaign. Only the owner merges the eventual PR.
