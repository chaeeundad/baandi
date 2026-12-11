# Start completeness (issue #227, ticket START-COMPLETENESS-227)

## Problem

**How the complex k start is built.**
- It takes the atomic columns, adding the lowest-kinetic plane waves when there are fewer columns than bands.
- It orthonormalizes them twice, does Rayleigh-Ritz with the start Hamiltonian, and keeps the lowest `bands` Ritz vectors.

**How a state gets lost.**
- The kept block can have exactly zero weight on a whole symmetry sector.
- An exactly symmetric Hamiltonian keeps that weight at zero in every Davidson step.
- A state of that sector is never found, even when it is (partly) occupied. The residual and coverage checks judge only the states that were found, so the SCF converges to the wrong state.
- Causality: spec `docs/roadmap/uspp-paw-symmetry-spec.md` 10.6 and 10.7.

## Change (switch `BAANDI_REFSCF_START_RANDOM`, default off)

After Rayleigh-Ritz and the truncation, the highest kept column gets `amplitude * r` (amplitude from `BAANDI_REFSCF_START_RANDOM_AMPLITUDE`, default 0.05) and is re-orthonormalized against the other columns:
- `r` has unit expected norm over the whole k basis.
- Its entries are weighted by 1 / (1 + |k+G|^2), a smooth spectrum (version 4).
- Each entry is a splitmix64 function of the k point's bits, the global basis index and the column. The start is therefore independent of ranks, threads and pools.
- It applies only when the top band is empty in the lowest filling: (bands - 1) times the band capacity holds every electron.
- When the start H X is kept, it is recomputed by one block H application.

## Design history (EC2, base 667bb358)

1. **Every candidate column perturbed before the orthonormalization.**
   - It removed all three known misses.
   - With the default flipped to on, the full suite showed mixer failures ("singular history A") on some cells. The perturbation also moves the start density.
2. **Only the top kept column perturbed.** It removed the misses. With the default flipped, 10 tests failed.
3. **The top column only when it is empty (current version).**
   - Same 10 tests fail with the default flipped.
   - With the default off, everything passes: fmt, clippy, the whole dft-engine suite and the scan.

## Evidence

**Amplitude scan** (`start_random_scan`, version 3). References: switch off, with more bands.

| case | switch off | on 1e-3 | on 1e-2 | on 5e-2 | on 1e-1 |
|---|---|---|---|---|---|
| P4 USPP 12 bands, sym off: \|dF\| Ha (maps) | **5.09e-5** (12) | 3.1e-15 (12) | 7.7e-13 (13) | 6.6e-13 (12) | 7.7e-13 (12) |
| P4 USPP 12 bands, sym on | 4.7e-13 (19) | 4.6e-13 (12) | 2.7e-13 (13) | 2.2e-13 (12) | 4.9e-13 (12) |
| fcc USPP 10 bands, full mesh | 4.5e-13 (25) | 1.3e-13 (12) | 3.8e-14 (12) | 4.3e-13 (12) | 2.3e-13 (11) |
| fcc USPP 10 bands, crystal group | **1.15e-2** (12) | 9.0e-13 (11) | 6.3e-13 (12) | 2.7e-13 (14) | 1.6e-13 (12) |
| fcc PAW 10 bands, full mesh | 2.5e-13 (21) | 3.9e-13 (12) | 7.9e-13 (13) | 9.8e-15 (13) | 1.3e-13 (13) |
| fcc PAW 10 bands, crystal group | **9.40e-3** (10) | 8.8e-11 (16) | 6.3e-13 (16) | 1.2e-13 (18) | 8.0e-13 (18) |

- The fcc crystal-group miss (about 1e-2 Ha) happens on main, in the production symmetry path, with a small band count.

**With the default flipped to on** (measurement tree only), 10 tests fail:

| test | failure |
|---|---|
| `uspp_scf_converges_conserves_charge_on_several_cells` | slab Gamma: maximum iterations reached |
| `paw_scf_converges_and_conserves_charge_on_several_cells` | XC: negative total density beyond the screened-charge budget |
| `q_zero_dataset_reproduces_the_norm_conserving_scf` | XC negative density (passes at amplitude 1e-6) |
| `norm_conserving_forces_carry_no_augmentation_term` | XC negative density |
| `fd_buffer_bands_match_large_band_tight_run` | \|dmu\| 13 against 24 bands 3.2e-8 Ha > 1e-8 (switch off 9.5e-10); \|dF\| 9e-15 in both |
| `g4e_vacuum` | \|E - oracle\| 1.08e-8 > 5e-9 at threshold 1e-8 (passes at amplitude 1e-6) |
| `l3_8_crystal_symmetry_invariance` (solvation) | symmetry dF 3.0e-8 Ha/Bohr > 1e-8 |
| `l3_7_collinear_spin_dynamic_band_growth_and_mpi_parity` | band growth \|dN_e\| 1.1e-8 e > 1e-9 |
| `seeded_symmetry_tests::symmetric_start_filters_density_sphere` | cold run not converged |
| `hubbard thread_and_rank_independence` | stop map 45 against 46 between rank counts; \|dn\| 5.6e-9 > 2.8e-9 (switch-on run of the first version) |

**Isolation.**
- In the measurement tree, amplitude 0 (the same code path without the random part) passes the slab, PAW and FD tests.
- Amplitude 1e-6 still fails them.
- So any symmetry-breaking component changes these outcomes. The size of the perturbation is not the cause.

**Not yet decided** (none of this is a conclusion yet; each needs its own trace):
- Do the perturbed runs find states that the symmetric starts had missed? That would be the same defect, hidden in these fixtures.
- Or do they lose the exact symmetry these tests rely on (the symmetry-invariance and band-growth gates)?
- Or do they make the slab Gamma and XC-negative-density paths harder to converge?
- `fd_buffer` keeps F to 9e-15 but moves mu by 3e-8 Ha. That points to the eigenvalue of a less converged buffer band, not to a missed state.

## Trace 1: the several-cell USPP and PAW runs (EC2, `start_random_trace_several_cells`)

**Setup.** Every cell (fcc, skewed, slab) at Gamma and on the k list, at the test's 6 bands and at 12 bands, with the switch off and on.

**fcc, skewed and slab k list (all bands, both switches).**
- On and off agree to the standard class (at most 1.3e-9 Ha).
- The Gamma eigenvalues agree to 1e-5 Ha or better.
- No missed state.

**Slab at Gamma: the passing result on main is not the ground state.**

| case | switch off, 6 bands | switch off, 12 bands | switch on |
|---|---|---|---|
| USPP | converges to -3.637115 Ha | does not converge in 80 maps; reaches -4.0484 Ha, with a different spectrum (lowest level +0.0089 against -0.0559) | 12 bands: also does not converge, reaching -4.0503 Ha |
| PAW | converges to -4.694016 Ha | fails with XC negative density | 12 bands: reaches -5.1920 Ha in 220 maps, then a singular mixing history |

- With 12 bands, switch off already leaves the 6-band result. So the 6-band slab-Gamma state on main is a symmetry-restricted wrong state, 0.4 to 0.5 Ha above what more bands reach. It is the same defect as #227, inside an existing fixture.
- The switch exposes it at 6 bands.
- This synthetic slab with fixed occupations at Gamma has no well-converging solution at these settings. The test's own comment notes its fragility.
- The switch is therefore not the cause of this failure. A test that passes only by missing states would need a changed fixture, which is a separate decision. No gate is relaxed.

## Trace 2: the Q = 0 and NC runs, and the smooth spectrum (version 4)

**Version 3 (white spectrum).** Skewed k list, 6 bands:
- Switch off converges to -4.142208936802 Ha, and so does 12 bands.
- Switch on stops with XC negative density.
- So no state was missing: this was a side effect of the white-spectrum component. It passes at amplitude 1e-6.

**Version 4: entries weighted by 1 / (1 + |k+G|^2).**
- Every Q = 0 and NC arm converges to the switch-off energy, equal in all printed digits.
- `start_random_scan` still removes all three known misses at every amplitude (|dF| <= 8.9e-11 Ha).

**Default-on suite with version 4:** 6 tests change outcome, down from 10.

| test | classification |
|---|---|
| `uspp_scf_converges_conserves_charge_on_several_cells`, `paw_scf_converges_and_conserves_charge_on_several_cells` | slab Gamma: the main result misses states (trace 1) |
| `g4e_vacuum` | at threshold 1e-8 Ry the energy is 1.14e-8 Ha from the legacy oracle (gate 5e-9; switch off 4.9e-10). The tight-threshold arms are not reached because the loose arm fails first. Open: is this only a later stop at a loose threshold? |
| `symmetric_start_filters_density_sphere` | one atom, 2 bands, Gamma, symmetry on: the cold run does not converge in 100 maps. Open |
| `l3_8_crystal_symmetry_invariance` (solvation) | sym against nosym force difference 3.0e-8 Ha/Bohr (gate 1e-8) |
| `l3_7_collinear_spin_dynamic_band_growth_and_mpi_parity` | \|dN_e\| 1.1e-8 (gate 1e-9) between two band schedules |

- The last two compare two SCF runs at the standard stopping rule with gates tighter than that rule's accuracy. They pass on main because both arms follow nearly the same trajectory.
- Making them start-independent would mean a tighter SCF threshold inside those tests. That changes the tests, not the gates, and is a user decision.

## Open before any default change (generality rule)

- Trace each of the 10 outcomes above. Never relax a gate.
- Real systems from the benchmark set: NC and USPP/PAW, Gamma and k, small and large gaps.
- The Gamma real start.
- An MPI rank- and pool-layout identity check.

The default flips only by a user decision on those numbers.
