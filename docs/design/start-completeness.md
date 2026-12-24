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

## Trace 3: the four remaining default-on outcomes (EC2, version 4, base 667bb358 + diff sha 5ccf1f56)

The diagnostics are `start_random_trace_g4e` (`tests/refscf.rs`), `seeded_symmetry_tests::start_random_trace_two_band_symmetric_start` (`src/refscf/api.rs`), `start_random_trace_l3_8` (`tests/solvation_scf.rs`) and `start_random_trace_l3_7_band_growth` (`tests/gc_dft_scf.rs`). All are `#[ignore]`.
- They change no test and no gate.
- The tighter SCF thresholds exist only inside these diagnostics.

### `g4e_vacuum`: missed empty states, plus the loose stop

Switch off misses empty states that switch on finds:

| channel | lowest four levels, switch off (Ha) | lowest four levels, switch on (Ha) |
|---|---|---|
| up | -0.11313, 0.11896, 0.13205, 0.13205 | -0.11313, **0.07291**, 0.11905, 0.13205 |
| down | -0.06957, 0.19155, 0.19155, 0.19155 | -0.06956, **0.12012**, 0.12012, 0.17655 |

The occupied level agrees.

|E - legacy oracle| by threshold:

| threshold (Ry) | switch off (Ha) | switch on (Ha) |
|---|---|---|
| 1e-8 | 4.9e-10 | 1.14e-8 |
| 1e-10 | 1.9e-11 | 9.7e-12 |
| 1e-12 | 1.7e-13 | 9.0e-14 |

- The converged states are the same: switch on agrees with the oracle to 9e-14 Ha at 1e-12 Ry.
- The test's failing arm is the loose 1e-8 Ry stop. There the switch-on run stops after 6 maps with a delivered error of 1.14e-8 Ha, 2.3 times its 5e-9 Ha gate.
- **Classification:** revealed missed empty states (main), plus a loose-threshold stop whose delivered error exceeds the threshold on this start. The second part is a stopping-estimator question, open.

### `symmetric_start_filters_density_sphere`: missed empty states, plus a breakdown on the symmetric path

One atom at Gamma. Missed empty states:
- With symmetry off and the switch off, the run misses the empty 0.584544 Ha triplet at 2, 3 and 4 bands; its second level is 0.967668.
- Every switch-on run finds the triplet.
- The occupied 0.050181 Ha and the energy agree in every converging arm. The largest gap is 1.6e-9 Ha, inside the standard class.

Breakdown with symmetry on:

| bands | switch on, amplitudes 1e-6, 0.05, 0.1 |
|---|---|
| 2 | "singular history A" at maps 7 to 8 (condition 1e16 to 1e19), for every amplitude |
| 3 | fails at 0.1 only |
| 4 | converges at every amplitude |

- The failing cases are those where the last band cuts through the degenerate triplet and the top column is not symmetric.
- **Classification:** revealed missed empty states (symmetry off on main), plus a real side effect of the switch on the symmetric path when the band boundary splits a degenerate multiplet. It is independent of the amplitude. Root cause open. It must be resolved before any default change.

### `l3_8_crystal_symmetry_invariance`: SCF convergence of the forces

Independent control with the switch off: changing only the band count (4 to 8) moves the force by 5.0e-8 Ha/Bohr at the test's 5e-13 Ha threshold. The energies agree to 4e-13 Ha.

| threshold | case | max force difference to the 4-band switch-off reference (Ha/Bohr) |
|---|---|---|
| 5e-13 Ha (test) | switch on | up to 1.7e-7 |
| 5e-16 Ha (isolated) | switch off, 8 bands | 4.4e-11 |
| 5e-16 Ha (isolated) | switch on | 2.6e-9 to 5.7e-9 |
| 5e-16 Ha (isolated) | switch on, sym against nosym | 1.6e-9 (4 bands), 4.7e-9 (8 bands) |

- At 5e-16 Ha the sym/nosym force differences in the last row are below the 1e-8 gate.
- On main, the test's 2.7e-15 sym/nosym agreement comes from identical trajectories, not from converged forces.
- **Classification:** the SCF at the test threshold is not converged in the forces to 1e-8. It is not a missed state.

### `l3_7` part (b): automatic band growth against fixed bands

|N_e(auto) - N_e(fixed)| at threshold 5e-17 Ha:

| switch | \|dN_e\| | gate |
|---|---|---|
| off | 5.6e-10 | 1e-9 |
| on | 1.03e-9 | 1e-9 |

- Omega agrees to 4.2e-12 Ha in all four arms.
- The arm that moves is automatic growth: 9.4e-10 from the switch-off fixed-cap arm. The fixed-cap arm moves by only 8.5e-11.
- The threshold cannot usefully be tightened further.
- **Classification:** the gate sits at the floor of this two-run comparison. The switch-off pair already uses about half of it. It is not a missed state.

## Classification of the default-on outcomes (version 4)

| test | cause |
|---|---|
| uspp/paw several cells (slab Gamma) | main misses states (trace 1) |
| `g4e_vacuum` | main misses empty states; the stop accepts a map whose residual is below its ethr (trace 4; closed by `SCF_ETHR_GUARD` redo/both) |
| `symmetric_start_filters_density_sphere` | main misses empty states (nosym); map eigen accuracy below the SCF residual makes the symmetric Broyden history singular (trace 4; closed by ethr 1e-13 in an isolated tree; the k and scalar drivers have no guard: blocking) |
| `l3_8_crystal_symmetry_invariance` | forces not converged to 1e-8 at the test threshold (control: band count alone moves them 5e-8) |
| `l3_7` band growth | gate at the noise floor of the two-run comparison (control: switch off already 5.6e-10 of 1e-9) |

## Trace 4: root cause of the two open outcomes (EC2, base 667bb358 + diff sha 190cb939)

**Diagnostics.** `start_random_trace_two_band_single_factor` (`src/refscf/api.rs`) and `start_random_trace_g4e` with `TRACE_G4E_GUARD` (`tests/refscf.rs`). Both are `#[ignore]`.

**Isolated measurement tree on EC2 (not committed).** It adds one environment hook, `SC227_DIAG_TIGHT_ETHR`, that fixes the eigensolver tolerance at 1e-13 Ry on every map:
- in `refscf/driver.rs`, `refscf/k_driver.rs` and `refscf/electronic.rs`;
- patch scripts sha 9262985b (driver, electronic) and 931a010d (k driver), kept in the session scratchpad.

Acceptance and test thresholds are unchanged.

### Two-band symmetric start: one factor at a time

Failing arm: 2 bands, symmetry on, switch on at 0.05. It goes through `k_driver.rs`.

| factor changed | result |
|---|---|
| none (baseline) | singular history A at map 7; dr stalls at 7e-3 from map 3 |
| boundary: 4 bands (whole triplet) | converges |
| boundary: 5 bands (cuts the 1.2285 doublet) | converges, so splitting a multiplet alone is not the cause |
| eigen: `ScfOptions` eigen tolerances 1e-11 | bit-identical to the baseline (these options are inert on this path) |
| eigen: `SCF_ETHR_GUARD` redo / both | bit-identical (the guard is read only by `electronic.rs`) |
| **eigen: ethr fixed at 1e-13 (isolated tree)** | **converges, and dr and E match the switch-off control at every map to the printed digits (5.23e-1, 1.55e-1, 9.90e-3, 1.74e-2, 3.08e-4, 1.68e-3, 5.57e-6; E -0.910259278448 Ha)** |
| mixer: history 1 | converges (8 maps, E within 5e-11 Ha of control) |
| mixer: history 3, or beta 0.3 | XC negative density |
| control: switch off, ethr 1e-13 | unchanged; the occupied band was already solved to 1e-14 |

The occupation is fixed: one doubly occupied band, and the perturbed column is the only empty band.

**Cause.**
- Under the standard ethr schedule, each map's eigen solve stops at the loose ethr.
- With the perturbed start, the stopped occupied orbital still carries a start-dependent error at about the level of the SCF residual. The map F(x) is then inconsistent at that level.
- The Broyden history on the small symmetric residual space becomes linearly dependent (singular). Simple mixing tolerates the noise.
- With the switch off, the occupied band happened to be solved to 1e-14 at every map, so the defect stayed hidden.
- This is a map-accuracy defect that the switch exposes. It is not caused by the boundary, the occupation or the mixer as such.

### `g4e_vacuum`: first early-stop divergence

Switch on, 1e-8 Ry, default guard:
- Maps 1 to 5 follow the switch-off error curve to within a factor of 4.
- Map 6 is the first divergence. dr2 drops to 7.8e-10 Ry while that map's ethr is 3.9e-8 Ry, so the residual is 50 times below the map's own diagonalization accuracy.
- The stop rule accepts the map. True error 1.14e-8 Ha; guard estimate 7.3e-9 Ha.
- The default `SCF_ETHR_GUARD = off` redoes such a map only at map 1.

| `SCF_ETHR_GUARD` | switch on: \|E - oracle\| | switch off: \|E - oracle\| |
|---|---|---|
| off | 1.14e-8 Ha (6 maps) | 4.9e-10 Ha (14 maps) |
| redo | 2.0e-10 Ha (6 maps) | 3.2e-10 Ha (7 maps) |
| both | 9.9e-11 Ha (6 maps) | 3.0e-11 Ha (7 maps) |

All are within the test's 5e-9 Ha gate.

With ethr at 1e-13 in the isolated tree, the switch-off run itself finds the up 0.07291 Ha state that the default run misses. That confirms the missed empty state on main.

### Shared root cause and consequence

Both open outcomes come from one property of the standard path: a map's eigen solve is accepted at an ethr looser than the SCF residual.
- The switch removes the accidental near-exactness of the symmetric start, which made this property visible.
- An existing guard (`SCF_ETHR_GUARD`, GM1) closes it on the electronic path. The scalar and k drivers have no such guard.
- Before any default-on change, a map-accuracy guard for the scalar and k drivers is needed: redo a map when dr2 < ethr * N, as the first-map rule already does.
- That is an SCF stopping-rule change outside this ticket's owned files. It needs its own ticket, multi-system evidence and a user decision. Nothing is changed here.

## Open before any default change (generality rule)

- Trace each of the 10 outcomes above. Never relax a gate.
- Real systems from the benchmark set: NC and USPP/PAW, Gamma and k, small and large gaps.
- The Gamma real start.
- An MPI rank- and pool-layout identity check.

The default flips only by a user decision on those numbers.
