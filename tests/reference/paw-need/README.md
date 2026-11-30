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
  unmerged. A zero total moment alone does not initialize AFM order.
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
The full `scripts/check.sh full` gate is in progress; no result yet.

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
