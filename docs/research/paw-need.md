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
| NiO AFM-II | available | available | available | validate exit 0; free-M SCF rejected (G4D); fixed-M diagnostic converged |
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
   before a NiO bulk campaign. The first attempt and owner-corrected diagnostics are recorded below; same-constraint qualification remains blocked.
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

## NiO pilot and fixed-total-moment diagnostic (2026-11-30)

Pilot baseline `24dd1516`: free-M PBE FD selects strict-oracle and rejects per-site seeds before SCF, despite successful validate. QE free-M converges. Owner-corrected BAANDI fixed-M=0 diagnostic selects reference and converges; QE nowf and pp.x preserve/export spin density. Common periodic Ni-sphere integration at 1.5 Bohr gives approximately +/-1.317195 mu_B (BAANDI fixed-M) and +/-1.317198 mu_B (QE free-M). These are different constraints, not a matched benchmark; bulk NiO remains blocked. [Raw evidence and definitions](../../tests/reference/paw-need/dev08-2026-11-30/nio-afm-pilot/README.md) · [Interactive visual aid](../../artifacts/visual-validation/C5-NiO.html).

## PR #79 review follow-up (2026-12-03)

Integrated current main `e34a2b56` without rewriting the published branch.
Removed unrelated C1–C4 and DFT+U report additions; the shared template and
existing index entries follow main. This PR remains a draft evidence/harness
increment, not a completed family benchmark.

Explicit exclusions from qualification:

- **NiO free-moment paired pilot: unsupported at the recorded `24dd1516`
  baseline.** BAANDI rejected the per-site seeds before SCF. Input validation
  alone is insufficient. No claim about current-main free-moment support is
  inferred from this historical rejection.
- **NiO fixed-M BAANDI / free-M QE pair: ineligible.** Different magnetic
  constraints; do not use its energies or timings to qualify either engine.
  No matched-constraint pair has been executed in this PR.
- **CeO2 NC/GBRV: unavailable in the specified dataset families.** No substituted
  pseudopotential or imputed timing is admitted.
- **All eight systems: equal-accuracy timing unqualified.** Cutoff/reference,
  force/pressure and EOS gates remain incomplete; the draft carries no speed
  ratio or fastest-family result.

The next NiO qualification must use the same moment constraint on both
engines and verify opposite nonzero local moments with the same integration
convention. The existing successful diagnostics are retained unchanged.
