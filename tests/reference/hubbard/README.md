# DFT+U level-1 evidence (DFTU-1, ADR 0066, design 11.1)

Synthetic data and synthetic in-memory datasets only (Gaussian ions with
normalized s/p/d atomic orbitals; never a real element, never QE evidence).
Measured on the Mac, 2026-11-30, branch `orch/dftu-impl` (dev profile).
The QE 7.6 level-2 comparison is DFTU-2 (dev08).

| Item | Gate (pre-registered) | Measured | Test |
| --- | --- | --- | --- |
| 1 U = 0 | bit-identical to no `[hubbard]` | bit-identical (density, eigenvalues, E, band form, HF, 18 maps); operator path with U = 0 adds exact zeros | `hubbard_scf::u_zero_is_bit_identical_to_no_model`, physics `operator_hermitian_block_band_and_expectation_agree` |
| 2 matrix oracle | <= 1e-12 | max 5.6e-17 (n), 0 (E), 5.6e-17 Ha (R_U) | `python3 -I scripts/oracles/hubbard_matrix.py` on `oracle_fixture.json` |
| 3 invariance | <= 1e-12 Ha | dE 1.1e-16 Ha, dV 1.2e-16 Ha; D^l orthogonality 8.9e-16, homomorphism 6.1e-16 | physics `unitary_invariance_and_covariance`, `real_harmonic_rotations_*` |
| 4 E_U FD vs V | <= 1e-10 Ha | 3.2e-13 Ha; exact expansion 3.6e-15 Ha | physics `energy_potential_exact_derivative_and_remainder` |
| 5 orbital FD | h^2 trend, best <= 1e-9 rel. | 1.45e-8, 3.63e-9, 9.0e-10 (unit-norm direction) | physics `orbital_derivative_matches_operator` |
| 6 operator | <= 1e-13 rel. | block vs band 8.9e-16, Hermiticity 1.8e-15, expectation 7.3e-16 | physics `operator_hermitian_*` |
| 7 projectors | orthonormality <= 1e-12; eig in [-1e-12, 1+1e-12]; builder bit-equal | 2.2e-15; [0.469, 1 + 1.8e-15]; bit-equal to `build_trial_matrix_at_k` | physics `ortho_atomic_*`, engine `ao_columns_match_trial_orbital_builder_bitwise` |
| 8 gauge | <= 1e-12 | 8.9e-16 | physics `ortho_atomic_*` |
| 9 spin consistency | E <= 1e-10 Ha, n_up = n_down <= 1e-12 | dF 6.5e-13 Ha, 0 | `unpolarized_equals_zero_moment_collinear` |
| 10 symmetry | E <= 1e-10 Ha, n <= 1e-9, moments <= 1e-9 | cubic 8->4 k: 4.3e-14 Ha, 4.9e-11, 4.9e-11; tetragonal 8->6 k: 7.1e-15 Ha, 2.4e-11, 1.6e-13 | `full_mesh_equals_reduced_mesh_with_symmetrization` |
| 11 dE/dU_eff | <= 1e-6 | central FD 9.9e-6 (h 0.01), 2.5e-6 (h 0.005), ratio 4.01 (h^2); Richardson of the same energies 4.3e-9 | `energy_derivative_in_u_matches_finite_differences` |
| 12 audit | R_U <= 1e-14 rel.; HF within bound | holds | `afm_scf_with_u_converges_*` |
| 13 mixing | same state E <= 1e-9 Ha, n <= 1e-7 | joint 30 maps, lagged 381 maps (1e-16 Ry stop); dE 0, dn 6.0e-8 | `joint_and_lagged_mixing_agree` |
| 14 determinism | threads bit-identical; np 1 = serial; np 2, 3 <= 1e-12 | threads 1/2 and np 1 bit-identical; np 2/3: E 8.4e-16 / 5.6e-16 rel., first-map n 8.2e-14 / 6.0e-14; converged n 6.6e-14 / 1.7e-10 against the last-map occupation step 2.06e-9 (SCF-residual limited at a 1e-17 Ry stop; bound = that step) | `thread_and_rank_independence` |
| 15 start | absent = bit-identical; AFM total 0, moments opposite | holds; moments +2.077 / -2.084 mu_B, total 7e-15 | `afm_scf_with_u_converges_*` |
| 16 rejections | key named | 13 CLI cases + ledger + drivers | `dft-cli --test hubbard`, engine `derivative_ledger_*`, `drivers_without_hubbard_term_reject` |
| owner review 6.4 | per-site check fails although budget passes | per-site [1e-7, 1e-3] vs tau_n 1e-4 fails; budget 5e-11 <= 2.5e-9 passes | `per_site_tolerance_is_independent_of_the_energy_budget` |

Deviations recorded for review: item 11 meets the cap only after the
Richardson combination of the pre-registered central differences (raw
differences carry the h^2 term of this fixture); item 14 compares n across
rank counts at the first map (accumulation, 1e-12) and at convergence
bounded by the last-map occupation step of the runs (replacing the earlier
fixed 1e-9 cap, owner review of #59), because n is first order in the SCF
residual: at dr2 6e-18 Ry that step is 2.06e-9 and np 3 differs by 1.70e-10; items 13 and 14 tighten
the stop to 1e-16/1e-17 Ry for the n comparisons.

## Main integration after PW+AO (#60)

The #59 integration combines head `6eb88235` with main `9f871fb7`.
Five conflicted configuration/result/checkpoint files preserve both model
fields. The mixed-basis energy and electronic delivery explicitly carry no
Hubbard contribution. CLI validation and the public engine API reject an
input containing both models, including a zero-U model; no solver silently
omits the other operator. The oracle runtime policy payload is boxed to keep
its enum bounded after the shared options grow; numerical arithmetic is unchanged.

`neutral_fd_model_composition_validate_and_run` and
`neutral_fd_model_composition_engine_api` use a smooth synthetic Gaussian ion
with two valence electrons, one normalized s atomic orbital, a nonzero
U = 0.05 Ha, theta = 0.01 Ha, eight bands, Ecutpw = 5 Ha and Ecutaug = 6 Ha.
There is one unpolarized spin channel and no imposed charge or chemical potential.
The combined request must fail with a message naming both models at
`baandi validate`, `baandi run`, and `refscf::api::solve`. With either model
alone, validate and SCF must succeed; outputs must contain the selected model,
one electron channel integrating to 2 electrons within 1e-10, and zero moment.
These are capability regressions, not QE evidence or a performance comparison.

Targeted command (Mac, exit 0; CLI 0.89 s, engine 0.65 s):

```sh
cargo test -p dft-cli -p dft-engine --test hubbard --test hubbard_scf neutral_fd_model_composition -- --nocapture
```

Initial draft fixtures were rejected by the existing XC density-screening and
FD empty-state coverage guards. The final smooth synthetic fixture has sufficient
empty bands; no production switch, safety threshold or numerical tolerance was
relaxed. The earlier hard d-shell AFM accuracy fixtures remain unchanged.
The full integration gate and its limits are recorded in `main-integration-2026-11-30.json`.
