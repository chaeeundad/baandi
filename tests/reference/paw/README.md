# PAW SCF real-dataset runs (USPP-S3): dev08 request list

Written by claude-subagent (USPP-S3, branch `orch/paw-s3-scf`). This directory
holds real-run records only (no datasets, no UPF files). Nothing below has
been run yet: the PAW SCF was built and tested on synthetic datasets on the
H200 server; the real PSlibrary 1.0.0 PAW files and QE 7.6 live on dev08.

Oracle: `tests/reference/uspp-paw/qe76-2026-12-01/` (PR #132): QE 7.6 `pw.x`,
`nosym`/`noinv`, full unshifted MP meshes, `conv_thr = 1e-12` Ry, QE's own
dense/smooth grids fixed explicitly, PSlibrary 1.0.0 PAW files identified by
sha256 in `summary.json`. Every BAANDI run below must use the identical cell,
positions, `ecutwfc`/`ecutrho`, dense and smooth FFT grids
(`[basis] fft_grid`, `[basis] smooth_fft_grid`), UPF files (same sha256),
band count, smearing and k mesh, `symmetry.mode = "off"` and the default
standard stop (1e-8 Ry equivalent) plus a tight run (`threshold` 1e-12 Ry).

## Runs (BAANDI `run`, reference driver)

| # | system / input | settings | compare against QE record |
|---|---|---|---|
| 1 | `paw-si-gamma` (Si diamond, PSL Si n) | 45 / 360 Ry, grids 45^3 / 32^3, Gamma (complex k path), fixed occupations | total energy, eigenvalues |
| 2 | `paw-si-k444` | as 1, k 4^3 full mesh | total energy, eigenvalues at every k |
| 3 | `paw-mgo-gamma` (rocksalt MgO, PSL Mg spnl, O n) | 60 / 480 Ry, grids 40^3 / 27^3, fixed occupations | total energy, eigenvalues |
| 4 | `paw-mgo-k444` | as 3, k 4^3 | total energy, eigenvalues |
| 5 | `paw-fe-gamma` (bcc Fe, PSL Fe spn) | 75 / 600 Ry, grids 40^3 / 25^3, collinear spin, Fermi-Dirac 0.01 Ry (= 0.005 Ha), species starting magnetization 0.4, bands as QE | total (free) energy, moment, eigenvalues |
| 6 | `paw-fe-k888` | as 5, k 8^3 | total (free) energy, moment (QE 2.12 mu_B per cell), eigenvalues |
| 7 | repeat 2 and 6 with `BAANDI_PAW_MIX_MODE=lagged` | A/B of the occupancy mixing | joint vs lagged `|dE| <= 1e-9 Ha` |
| 8 | repeat 2 with `BAANDI_PAW_LEBEDEV=194` and `=110` | one-centre angular convergence on real data | report `|E(302) - E(194)|`, `|E(302) - E(110)|` |
| 9 | repeat 2 at MPI ranks 1, 2, 4 and k pools on | rank / pool independence | `<= 1e-12` relative |

Also on dev08: `bash scripts/check_lean.sh formal/BaandiMath` (Lean L1-L4,
`formal/BaandiMath/BaandiMath/UsppPaw.lean`; L4 written in this slice and never
built), and `cargo test -p dft-physics --test paw_one_center -- --ignored`
(`real_upf_lebedev_convergence`, `real_upf_one_center_derivative`) on the
same PSL files.

## What to record per run

`results.json` `energies.total`, `energies.paw` (one-centre Hartree, XC,
total, `core_energy_ha`, `total_with_core_energy_ha`, remainder), `uspp.paw`
(mixing, Lebedev points, curvature, history, verification delta),
eigenvalues per k, moment, iteration count, the command, BAANDI commit, UPF
sha256 values.

## Pre-registered gates (design 11.3, unchanged)

- total energy vs QE 7.6: `<= 1e-5 Ha/atom`;
- aligned eigenvalues: `<= 1e-5 Ha`;
- Fe magnetic moment: `<= 1e-3 mu_B`;
- joint vs lagged: `<= 1e-9 Ha`; ranks/pools `<= 1e-12` relative.

## Conventions to check first (design 12, failure-tracing order)

1. `core_energy`: BAANDI's `energies.total` EXCLUDES the dataset
   `core_energy` (reported separately; `total_with_core_energy_ha` includes
   it). Compare `energies.total` with QE's `!    total energy`; if they differ
   by exactly `sum core_energy`, the convention is the other one.
2. `PP_DIJ` is taken as the bare `D^0` (the static AE-PS one-centre
   nucleus/core terms are in it); the one-centre Hartree acts on the valence
   densities only, XC on valence plus `n_c` / `n~_c`.
3. Sphere radius: `PawSphere::from_upf` ends at the largest of `iraug`,
   `q_support_index`, `ae_ps_support_index`.
4. Starting occupancy `rho_ij` = `PP_OCCUPATIONS / (2l + 1)` on the diagonal
   (split evenly between spins); only the path, not the fixed point, depends
   on it.

Not covered by this slice (fail closed): crystal symmetry, forces, stress,
relaxation, DFT+U, solvation, checkpoints, NSCF/bands/DOS.
