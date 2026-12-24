# USPP-S4b analytic stress: evidence (2026-12-07)

Branch `claude-main/uspp-paw-s4b-stress`, stacked on S4a (PR #201).
- The engine and physics source is identical from 497ed6b0 to beeb9bd0.
- 87fd3d7c changes only the ledger flags and their text; 7ff06f93 changes only clippy loop forms.

So all stress numbers below come from the same kernel arithmetic. Ticket: `tickets/USPP-S4.md`. ADR: 0067, S4b amendment. Summary: `docs/validation/stress.md`, section "USPP and PAW stress (USPP-S4b)".

No pseudopotential files are stored here. Inputs use the placeholders `<PSEUDO_GBRV>`, `<PSEUDO_PSL>` and `<PSEUDO_DOJO>`, and the SHA-256 of every file used is in `*/upf.sha256`. Machine paths are written as `<DEV08_WORK>` and `<H200_WORK>`. QE and ABINIT were not run; that is stage S4c.

Convention: frozen-Miller strain A(eta) = (I + eta) A at fixed fractional positions and fixed Miller sets (`ScfOptions::strain_reference`, frozen smooth and dense FFT grids). sigma = (1/Omega) dE/deta, in Ha/Bohr^3, tensile positive. For Fermi-Dirac runs E is the Mermin free energy. The FD derivative uses symmetric strains: diagonal eta_aa = ±h, and shear eta_ab = eta_ba = ±h, for which dE/dh = 2 Omega sigma_ab.

## 1. Term-isolated frozen-orbital strain FD (Mac, debug)

`cargo test -p dft-physics --test uspp_paw_derivatives -- --nocapture` (exit 0). Setup:
- General non-symmetric strains of a skewed 2-atom cell, so all 9 components are tested.
- Central FD at h = 1e-3, 5e-4 and 2.5e-4. Orbitals and potential are frozen.

Results:
- h^2 error ratio about 4.00 for every component.
- sigma^nl+S (Gamma and k = (0.21, -0.13, 0.37)): Richardson relative error at most 1.33e-10.
- sigma^aug: Richardson relative error at most 3.64e-11.
- Gate 1e-8, judged on the Richardson value (owner decision 2026-12-07).

## 2. Synthetic full-SCF strain FD and MPI-DERIV parity (H200, release)

`cargo test --release -p dft-engine --test uspp_paw_derivatives -- --ignored --nocapture` (6 passed, 366.87 s). Log: `h200-tests/synthetic-scf-fd-and-mpi-parity.log`. Setup:
- Skewed 2-atom cell, 2 k points, ecutrho = 8 ecutwfc, dual grid.
- h = 5e-4 on the six symmetric strains, plus 1e-3 for the Richardson value.

| case | max abs(sigma - sigma_fd), Ha/Bohr^3 | raw antisymmetric norm |
|---|---|---|
| USPP LDA | 6.61e-9 | 1.0e-19 |
| USPP PBE | 7.00e-9 | 3.2e-19 |
| USPP LDA Fermi-Dirac (free energy) | 7.77e-9 | 1.8e-19 |
| PAW LDA + NLCC | 2.54e-8 | 4.5e-14 |
| PAW PBE collinear Fermi-Dirac (fixed moment 2) | 8.97e-9 | 1.6e-19 |

- Gate: 1e-7 Ha/Bohr^3, with the antisymmetric norm at most 1e-10. All pass. The Richardson difference is at most 5.5e-10 on every printed component except PAW LDA + NLCC, where it is 1.2e-8 to 1.95e-8 on the diagonal. There it does not shrink like h^2, so it is not FD truncation; the source was not isolated. It is a factor 5 below the gate.
- MPI-DERIV parity of the stress pass at P = 1, 2, 3, 4 (USPP PBE k; PAW PBE collinear FD): every simulated rank evaluates on its own copy of the delivered state. Max abs(sigma_P - sigma_replicated) = 0 exactly (gate 1e-12 relative).

## 3. Real datasets on dev08 (`dev08-real/`)

- Datasets: GBRV USPP and PSlibrary 1.0.0 PAW, all PBE.
- Systems: the 12 S4a cases, with one atom displaced off its lattice site:
  - Si and a skewed Si cell;
  - MgO;
  - GaN (wurtzite);
  - Fe (bcc as a 2-atom cubic cell, collinear, Fermi-Dirac 0.005 Ha);
  - Cu (2-atom tetragonal cell, Fermi-Dirac 0.005 Ha).
- Symmetry off. Standard threshold 1e-11 Ha, fixed-point verification.
- ecutrho = 8 ecutwfc, except MgO (10x) and Cu (12x).
- Test: `real_dataset_stress_matches_strain_differences` (engine test, release, built at beeb9bd0, binary sha256 in `binary.sha256`).
  - Run by `campaign.sh`: one process per case, 4 threads, pinned with `taskset`.
  - Central FD with h = 5e-4 on the six symmetric strains, plus 2h on xx for the h^2 estimate and the Richardson value.
  - All 12 runs exited 0.

| case | ecutwfc/ecutrho (Ry) | k | max abs(sigma - sigma_fd) | h^2 estimate (xx) | xx: abs(sigma - sigma_Richardson) | antisymmetric | pressure | wall, s |
|---|---|---|---|---|---|---|---|---|
| uspp-si | 40/320 | 2x2x2 | 2.48e-9 | 1.46e-9 | 1.36e-9 | 3.0e-19 | +3.359e-4 | 438 |
| uspp-si-skew | 40/320 | 2x2x2 | 1.45e-9 | 1.89e-9 | 3.38e-10 | 1.5e-18 | +6.255e-4 | 232 |
| uspp-mgo | 40/400 | 2x2x2 | 1.12e-8 | 1.49e-8 | 6.13e-9 | 6.6e-18 | +3.283e-4 | 232 |
| uspp-gan | 40/320 | 2x2x2 | 3.38e-8 | 1.38e-8 | 2.77e-8 | 3.5e-18 | +2.228e-4 | 217 |
| uspp-fe | 40/320 | 3x3x3 | 7.07e-9 | 1.68e-8 | 1.44e-9 | 1.9e-18 | +4.756e-5 | 397 |
| uspp-cu | 40/480 | 3x3x2 | 1.57e-7 | 8.50e-9 | 1.59e-7 | 2.5e-17 | -4.157e-6 | 347 |
| paw-si | 45/360 | 2x2x2 | 4.64e-10 | 1.49e-9 | 3.25e-11 | 8.4e-17 | +3.400e-4 | 1992 |
| paw-si-skew | 45/360 | 2x2x2 | 7.55e-10 | 1.93e-9 | 4.92e-11 | 5.6e-14 | +6.318e-4 | 2458 |
| paw-mgo | 60/600 | 2x2x2 | 4.91e-9 | 1.58e-8 | 7.56e-10 | 5.2e-17 | +2.932e-4 | 2799 |
| paw-gan | 50/400 | 2x2x2 | 4.50e-9 | 9.98e-9 | 4.54e-10 | 2.0e-16 | +2.722e-4 | 5329 |
| paw-fe | 60/480 | 3x3x3 | 1.99e-9 | 9.04e-9 | 1.04e-9 | 3.9e-18 | -3.012e-5 | 2632 |
| paw-cu | 50/600 | 3x3x2 | 1.63e-8 | 3.16e-8 | 3.65e-9 | 2.8e-17 | -2.267e-3 | 1138 |

- All stress values are in Ha/Bohr^3. The gate is 1e-5 and all 12 cases pass; the largest error is 1.57e-7 (USPP Cu).
- The h^2 truncation estimate is at most 3.2e-8, far below the uncertainty cap of 1e-5/3.
- USPP Cu is the only case where the error is clearly larger than the h^2 estimate. Its xx error does not fall under Richardson extrapolation (1.59e-7), so it is not truncation. It is probably the SCF threshold acting on the small FD energy differences of a metal; this is an inference and was not measured separately. Its off-diagonal components agree to 6e-11.
- `augmentation trace/3` in each log is the isotropic part of the augmentation term, between -1.6e-1 and +8e-4 Ha/Bohr^3. So the term is active and large in every case.

## 4. H200: NC bit identity (`h200-nc-identity/`)

- Base binary: origin/main 2455efc1, the same base as S4a, `--features dft-cli/mpi`.
- Branch binary: 87fd3d7c, same features.
- sha256 of both binaries in `binaries.sha256`. Inputs in `inputs/`, run by `run_nc.sh` (one core per run, `taskset`), compared by `compare_nc.py` (`compare.json`, `compare.log`).
- Seven NC cases with PseudoDojo files:
  - Si with symmetry and stress;
  - skewed Si with a k mesh and stress;
  - GaN with NLCC and stress;
  - Fe collinear Fermi-Dirac with stress;
  - GaN dual grid with forces;
  - Si fixed-cell relaxation;
  - Si variable-cell relaxation.
- Result: every numerical block of `results.json` is bit-identical between base and branch, and the branch emits no `augmentation` term. The blocks are the energy, the forces with every term, the stress tensor with every term, the pressure, the antisymmetric part, and every relaxation frame (energy, forces, stress, positions, cell).
- Both relaxation inputs set `max_steps = 2` and stop there (exit 3) on both binaries. This is deliberate: the frames are compared, not convergence.

## 4b. H200: `scripts/check.sh full` (`h200-tests/check-full-summary.log`)

`bash scripts/check.sh full` at 7ff06f93: every gate PASS (build, test, fmt, clippy, production-check, production-clippy); 192 test binaries, 1528 passed, 0 failed, 279 ignored; wall 732 s. Later commits change only docs and evidence.

An earlier run at 58d4b34d failed two gates, which 7ff06f93 fixes:
- one stale `uspp_cli` scope case (NC dual-grid stress is now rejected at preflight, not at config parse);
- two clippy `needless_range_loop` lints.

## 5. CLI smoke (Mac, debug, `crates/dft-cli/tests/uspp_paw_derivatives_cli.rs`)

- Dual-grid USPP stress writes the `augmentation` term in `results.json`.
- Fixed-cell relaxation lowers the energy from -4.3669 to -4.5955 Ha in 3 steps.
- Variable-cell relaxation (`mode = "ions_cell"`) lowers it from -4.3669 to -4.7493 Ha.
- Both stop at `max_steps`, which the tests accept; they check the energy descent and the frames.

## Not covered by S4b

- QE 7.6 and ABINIT stress comparison (S4c).
- Lean L5.
- Crystal symmetry, which stays rejected for USPP/PAW, so no full-mesh against reduced-mesh gate.
- Warm-start relaxation for augmented runs (each step is a fresh SCF).
- Spin or Fermi-Dirac relaxation; the engine stress supports these models, relaxation does not, as for NC.
- The README validation block.
