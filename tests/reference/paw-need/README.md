# C5: equal-accuracy pseudopotential-family measurement

Status: preparation, no measured performance claim. Branch base: `e115dd76`.
Task: #62, `PAW-MEASURE` on `origin/orch/codex-handoff-c4` (PR #58).
The owner has approved USPP/PAW support; this work measures priorities and
targets, not whether support is permitted.

## Pre-registered acceptance

For each system and family, select the lowest tested wavefunction cutoff
whose energy differs from the high-cutoff reference by at most 1 meV/atom,
pressure by at most 1 kbar, and every force component on a displaced copy by
at most 1 meV/Angstrom. Higher tested cutoffs must also pass; a single crossing
does not establish convergence. The reference itself requires a higher-cutoff
confirmation. Missing, unconverged or timed-out runs cannot pass.
An explicitly failed SCF point fails only that point and every lower
candidate's required tail. For example, failed 20 Ry followed by passing
60 and 80 Ry selects 60 Ry (with separately confirmed 120/160 Ry references);
failed 80 Ry disqualifies 60 Ry as well. Malformed successful records still
raise an error instead of being silently accepted.

NC uses density cutoff 4 times wavefunction cutoff; PAW/USPP use 8 times,
unless provider documentation requires more. Record the actual FFT grids.
Use five EOS volume factors (0.94, 0.97, 1, 1.03, 1.06), holding the k mesh
fixed. Fit the existing ACWF Birch-Murnaghan implementation; reject an
out-of-range minimum. Report V0 and B0 and flag cross-family V0 differences
above 1%. Absolute energies from different pseudopotentials are not compared.

Timing compares one core with one core, and MPI eight ranks with eight ranks,
one thread per rank. Use three or more repetitions and the median for both
engines, recording all failures and spread. Scan valid QE pool/diagonalization
settings before timing. BAANDI NC and QE NC use identical potential bytes,
structures, bands, k mesh and matched FFT grids. Across families the cutoff
and valence electron count may differ: this is explicitly an equal-delivered-
accuracy comparison, not an identical-Hamiltonian comparison.

Report BAANDI verification-off and verification-on walls separately under the
current comparison rules. The target uses verification-off wall; verification
on remains required evidence. Tight-reference energy checks qualify both.
No tolerance is changed to pass a comparison.

The pre-registered PAW-bound flag is exactly:

`t(BAANDI NC) > 0.90 * min_family(t(QE))` and
`t(BAANDI NC) <= 0.90 * t(QE NC)`.

Do not evaluate this flag without eligible timing and accuracy records. A
missing family is disclosed and cannot support a claim about all families.

## Known availability and dependency limits

- PseudoDojo NC-SR 0.4 PBE standard has no Ce (see the adjacent ACWF README
  and its pinned 72-element manifest). CeO2 NC and BAANDI NC comparisons are
  unavailable under the named family. No replacement is silently selected.
- The downloaded GBRV 1.5 collection also lacks Ce. CeO2 currently has only
  the specified PAW arm, so its complete three-family flag is unavailable.
- BAANDI NiO AFM-II requires the per-site starting moments of PR #59, currently
  unmerged. The generator now emits the input using that branch's interface;
  generation does not assert the installed executable supports it. A zero
  total moment alone does not initialize AFM order.
- The requested socket-0 cores 0-7 are occupied by another live calculation.
  Coordination was posted on issue #31 before any heavy run. Stale `.idle`
  signals are not evidence that the cores are free.

## Provenance and data policy

Every real run must retain its complete input/output, command and exit code,
host, binary SHA-256, QE version, input and UPF SHA-256, environment, core
binding, elapsed wall and peak memory. Potential files remain on dev08 and
are never committed. No QE source is read or copied.

Provider entry points:

- NC: the pinned archive in `../acwf/sources.json` (PseudoDojo 0.4 standard).
- PAW: https://pseudopotentials.quantum-espresso.org/legacy_tables/ps-library
  (scalar-relativistic PBE PSlibrary 1.0.0).
- USPP: https://www.physics.rutgers.edu/gbrv/ (GBRV 1.5 collection; individual
  elements retain their own published file version).

## Verification

The ticket requires `python3 -I -m pytest tests/reference/paw-need -q` and
`scripts/check.sh`. The default Mac and dev08 Python environments do not have
pytest; the Mac command exited 1 (`No module named pytest`). The same test
modules support standard-library unittest: 17 tests passed on Mac and dev08
with exit 0. This is not reported as a successful pytest invocation.

Six NC inputs (Si, MgO, GaN, Cu, Fe, SrVO3) passed `baandi validate` on dev08
at 80 Ry, each with exit 0. This checks inputs, not SCF convergence or accuracy.
NiO is held for #59; CeO2 NC cannot be generated from the specified family.
The pre-review dev08 `scripts/check.sh full` snapshot passed: **exit 0**,
155 binaries, 1230 passed, 0 failed, 249 ignored; all six gates PASS, 2469 s.
It predates the Python review fixes and is not their verification.

The owner-reported cutoff failure and AFM generator regressions have separate
synthetic tests: the updated standard-library suite passes **19 tests, exit 0**.
Independent Python 3.12 TOML parsing/seed/species assertions passed (exit 0).
After the fixes, Mac `scripts/check.sh fast` passed: **exit 0**, 93 binaries,
684 passed, 0 failed, 178 ignored; all six gates PASS, 177 s. The first local
run exited 1 because cache fixtures require scratch outside the checkout;
the rerun used the designated external scratch path without source/tolerance
changes. Requested pytest still exits 1 because it is unavailable.
No real DFT run has been performed for these fixes.

## NiO pilot before a bulk campaign

After #59 merges, validate the generated NC input with a binary containing
that merge. `Ni1` and `Ni2` use the same Ni UPF, explicitly mapped to element
Ni, and opposite starting magnetizations `+2/Zval` and `-2/Zval`; oxygen is
unpolarized. QE receives the same labels, files and fractional polarization.
Keep PBE, Fermi-Dirac width 0.00225 Ha (0.0045 Ry), and no Hubbard block/U.
These are starting seeds, not a fixed-total-moment constraint.

Run one paired equilibrium NC pilot first, with common structure, cutoff,
bands, mesh and actual FFT grid, retaining both convergence certificates,
raw logs and spin densities. Confirm opposite nonzero Ni sublattice moments
and the same AFM-II spatial pattern (allow a simultaneous global spin flip).
Compare total and absolute magnetization and site moments evaluated with the
same spatial integration definition; unlike atomic population projections
must not be equated. Zero net moment alone also describes a nonmagnetic
solution. If either arm loses AFM order or settles on a different branch,
record it and hold the NiO campaign; do not add U or tune tolerances to rescue
the comparison. Record the observation and provenance before changing the
pending magnetic-state qualification. Every subsequent cutoff still needs
its own state check. Input metadata remains `timing_eligible=false`.

## Tools and limitations

- `cases.json`: eight ideal prototype cells, with explicit nominal lattice
  parameters and k meshes. These are reproducible benchmark definitions,
  not fitted or measured equilibrium geometries. K-mesh convergence remains
  separate from this cutoff experiment.
- `inventory.py`, `prepare_potentials.py`: headers, hashes and provider
  downloads in a dev08 scratch directory. NC files are reused, never changed.
- `make_inputs.py`: QE inputs for available families and BAANDI NC inputs;
  equilibrium and a 0.01 Angstrom Cartesian displacement of one atom. Cu/Fe
  use multi-atom conventional cells so this is not a rigid translation.
  `--eos` emits five volume points; `--timing` emits separate SCF-only inputs
  with QE forces/stress disabled, matching the BAANDI workload. Do not time
  derivative-enabled cutoff inputs against a BAANDI SCF-only run.
- `run_qe.py`: one explicitly bound, bounded job per new attempt directory.
  Requires an issue #31 coordination URL. Preserves errors and timeouts; it
  does not reserve cores or automatically qualify results for timing. MPI
  launcher binding still requires verification. GNU-time RSS is not total
  MPI memory.
  `--nk` and `--nd` select the QE pool/diagonalization scan configuration.
- `parse_qe.py`: final energy (finite-temperature free energy), forces,
  pressure, iteration count, grid and moments; rejects failed/incomplete runs.
  Magnetic branch consistency requires inspection before comparison. A
  matching input spin label alone does not establish the same final state.
- `analyze.py`: within-family energy/pressure/force gates, reference
  confirmation, monotone-tail cutoff selection, median and PAW-bound predicate.
  EOS measurement, best-QE configuration scan, BAANDI timing and the final
  cross-family report are still pending.

No optimization, physics implementation, new default or speed claim is made.

## Executed NiO pilot and constraint correction

See [2026-11-30 evidence](dev08-2026-11-30/nio-afm-pilot/README.md) and the [interactive diagnostic](../../../artifacts/visual-validation/C5-NiO.html). Free-M BAANDI on main 24dd1516 rejects per-site seeds via G4D. A separate owner-requested fixed-M=0 diagnostic converges, as does free-M QE with nowf; common periodic sphere integration shows opposite nonzero Ni moments. These constraints differ: no matched benchmark or bulk qualification. All 21 Python tests, including independent periodic-sphere checks, pass (exit 0).
