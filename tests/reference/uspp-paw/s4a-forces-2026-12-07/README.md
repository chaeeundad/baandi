# USPP-S4a analytic forces: evidence (2026-12-07)

Branch `claude-main/uspp-paw-s4a-forces`. The engine force code is identical in all runs below: commits aa21253b, b26f86a8, 1054e957 and bb38c1ea change only tests and docs after aa21253b. Ticket `tickets/USPP-S4.md`, ADR 0067 S4a amendment, summary in `docs/validation/forces.md` ("USPP and PAW forces (USPP-S4a)").

No pseudopotential files are stored here. Inputs use the placeholders `<PSEUDO_GBRV>`, `<PSEUDO_PSL>` and `<PSEUDO_DOJO>`, and the SHA-256 of every file used is in `*/upf.sha256`. Machine paths are written as `<DEV08_WORK>`, `<DEV08_DEF003>`, `<DEV08_RUSTDFT>` and `<H200_WORK>`. QE and ABINIT were not run; that is stage S4c.

## 1. Term-isolated frozen-orbital FD (Mac, debug)

`cargo test -p dft-physics --test uspp_paw_derivatives -- --nocapture` (exit 0):

- Central FD at h = 1e-3, 5e-4 and 2.5e-4. The error ratio is 4.00 for every component (h^2 convergence).
- Richardson-extrapolated relative error:
  - F^nl+S: 3.6e-13 to 9.2e-12 (Gamma and k = (0.21, -0.13, 0.37));
  - F^aug: 3.2e-13 to 3.6e-12;
  - gate 1e-8.
- The plain smallest-h error is about 4e-8 relative (pure h^2 truncation), so the gate is applied to the Richardson value. Accepted by the owner (2026-12-07).
- Record occupancy against `accumulate_becsum`: 8.9e-16.

## 2. Synthetic full-SCF FD and net force (H200, release)

`cargo test --release -p dft-engine --test uspp_paw_derivatives -- --ignored --nocapture` (exit 0). Logs are in `h200-tests/`.

- `synthetic-scf-fd.log`, max abs(F - F_fd) in Ha/Bohr (gate 1e-6), h = 1e-3 Bohr, skewed 2-atom cell, 2 k points, ecutrho = 8 ecutwfc:

  | case | max abs(F - F_fd) |
  |---|---|
  | USPP LDA | 7.4e-8 |
  | USPP PBE | 8.9e-8 |
  | USPP Fermi-Dirac | 6.8e-8 |
  | PAW LDA + NLCC | 1.4e-7 |
  | PAW PBE collinear Fermi-Dirac (fixed moment) | 1.5e-8 |

- `net-force-translation.log`: the analytic net force equals minus the derivative of the energy under a rigid translation of all atoms:
  - PAW: 8.6168e-5 vs 8.6166e-5 (difference 2e-9);
  - USPP: 7.85e-6 vs 7.92e-6 (difference 7e-8).

  It falls as ecutrho rises at fixed ecutwfc: PAW 3.9e-4, 1.8e-4, 6.8e-6; USPP 1.8e-5, 4.8e-6, 1.6e-7 at ecutrho 12, 24, 48 Ha. A nonzero net force is therefore the grid's translation dependence of the discrete energy (egg-box), not a missing term.
- `mpi-deriv-parity.log`: MPI-DERIV parity of the force pass, with each simulated rank re-solving and evaluating on its own bit-identical copy of the state, with P = 1, 2, 3, 4 ranks (USPP PBE k; PAW PBE collinear FD). Max abs(F_P - F_replicated) = 0 exactly, for the total and every term (gate 1e-12 relative).

## 3. Real datasets on dev08: FD gate (`dev08-fd/`)

- Datasets: GBRV USPP and PSlibrary 1.0.0 PAW, all PBE.
- Systems:
  - Si (diamond) and a skewed Si cell;
  - MgO (rocksalt);
  - GaN (wurtzite);
  - Fe (bcc, conventional 2-atom cell, collinear, Fermi-Dirac 0.005 Ha);
  - Cu (fcc as a 2-atom tetragonal cell, Fermi-Dirac).
- One atom displaced off its lattice site. Symmetry off, standard threshold 1e-11 Ha, fixed-point verification.
- Central FD with h = 0.01 Bohr on x, y, z, plus x at 2h for the Richardson value.
- The energy is the total energy for fixed occupations and the Mermin free energy for Fermi-Dirac.
- ecutrho = 8 ecutwfc, except MgO (10x) and Cu (12x).
- Binary: built from b26f86a8 with `--features mkl,mpi`, sha256 in `dev08-fd/binary.sha256`. Each run uses 6 MPI ranks pinned to cores of node 1.
- Tools: `tools/mkfd.py` writes the inputs and `plan.json`. `tools/run_fd.sh` runs them (lanes in `dev08-fd/campaign.sh`). `tools/collect.py` writes `dev08-fd/summary.json` and `dev08-fd/fd-table.md`. All 108 runs exited 0.

| case | ecutwfc/ecutrho (Ry) | max abs(F - F_fd) | x: F - F_Richardson | max abs(net) |
|---|---|---|---|---|
| uspp-si | 40/320 | 4.1e-7 | 3.8e-9 | 5.3e-8 |
| uspp-si-skew | 40/320 | 4.6e-7 | -8.7e-8 | 6.5e-8 |
| uspp-mgo | 40/400 | 7.0e-7 | -1.1e-8 | 1.1e-6 |
| uspp-gan | 40/320 | 6.1e-6 | 1.3e-8 | 6.0e-6 |
| uspp-fe | 40/320 | 1.7e-6 | -5.9e-8 | 3.6e-6 |
| uspp-cu | 40/480 | 1.3e-7 | 1.3e-8 | 1.6e-6 |
| paw-si | 45/360 | 1.7e-7 | 1.7e-9 | 2.4e-6 |
| paw-si-skew | 45/360 | 6.5e-7 | 1.8e-8 | 4.4e-6 |
| paw-mgo | 60/600 | 6.6e-7 | -1.3e-8 | 1.3e-7 |
| paw-gan | 50/400 | 6.0e-6 | -6.4e-8 | 3.5e-6 |
| paw-fe | 60/480 | 3.1e-6 | -1.8e-7 | 4.4e-5 |
| paw-cu | 50/600 | 1.3e-7 | 1.1e-10 | 2.9e-7 |

All values are in Ha/Bohr; the gate is 1e-4 Ha/Bohr and all 12 cases pass. The h^2 truncation estimate abs(F_h - F_2h) is at most 8.9e-6 (Fe), below the uncertainty cap of 1e-4/3.

## 4. Real datasets on dev08: net force against cutoff (`dev08-netforce/`)

Gate (owner decision 2026-12-07, option A): the analytic net force must equal -dE/d(rigid translation of all atoms) within the FD error. The absolute net force below is information, not a gate: its size is the egg-box (grid-discretization) effect, not a force error.

Base geometry only, 6 ranks (`netscan.sh`; scans 2 and 3 use the same script with other lane lists, see `netscan2.log` and `netscan3.log`):

| case | ecutwfc/ecutrho (Ry) | max abs(net) |
|---|---|---|
| uspp-gan | 40/320, 40/480, 40/640 | 6.0e-6, 5.1e-7, 1.1e-6 |
| paw-gan | 50/400, 50/600 | 3.5e-6, 3.8e-7 |
| uspp-fe | 40/320, 40/480, 60/480 | 3.6e-6, 5.5e-6, 5.6e-6 |
| paw-fe | 60/480, 60/720, 60/960, 90/720 | 4.4e-5, 3.1e-5, 1.2e-5, 3.1e-5 |

- GaN reaches the 1e-6 level at 12x.
- Fe does not depend on ecutwfc and falls only slowly with ecutrho. For PAW Fe at 60/480, a rigid y-translation of both atoms by ±0.01 Bohr gives -dF/dy = 4.25e-5 against the analytic net_y 4.41e-5. The difference of 1.6e-6 lies within the FD truncation of this case. So the Fe net force is also the egg-box translation dependence of the discrete energy, and the rigid-translation gate passes. Likely source: the hard Fe semicore augmentation and core charges on the dense grid; this is an inference, not separately measured.

## 5. H200: NC bit identity and end-to-end MPI runs (`h200-parity/`)

- Builds:
  - Branch: 1054e957, `--features dft-cli/mpi`.
  - Base: origin/main 2455efc1, same features.
  - Binary sha256 in `binaries.sha256`.
- Open MPI 4.1, ranks pinned with `taskset` (`tools/run_par.sh`); comparison by `tools/compare_par.py` (`summary.json`, `compare.log`).
- NC bit identity: three cases with PseudoDojo NC files:
  - Si skewed cell, k mesh;
  - GaN dual grid with NLCC;
  - Fe collinear Fermi-Dirac.

  Every force array (total, each term, net force, maximum) and the total energy are bit-identical between base and branch, and the branch emits no `augmentation` term.
- End-to-end CLI runs at P = 1, 2 and 4 (USPP Si skewed, USPP GaN, PAW Si skewed, PAW Fe):
  - The force difference to P = 1 is 7.6e-14 to 1.3e-11 relative for Si, 1.2e-6 for GaN and 2.3e-5 for Fe.
  - The total energies also differ, by up to 1.2e-10 Ha for Fe, because the distributed SCF stops at a slightly different state for each rank count, within its threshold.
  - The 1e-12 relative gate is the MPI-DERIV gate of the force pass on one state; it is met exactly (section 2). End-to-end runs measure SCF reproducibility, so `compare.log` reports `all_pass False` for them. This is recorded and not hidden.

## Not covered by S4a

- Stress and relaxation (S4b); the QE 7.6 and ABINIT force comparisons (S4c).
- Crystal symmetry, which is rejected for USPP and PAW, so no symmetry gate was run.
- Lean L5.
- The README validation block.
