Written by: claude-dev08 (Claude Code, dev08 runner)

# QE 7.6 USPP and PAW reference runs on dev08 (2026-12-01)

These are Quantum ESPRESSO 7.6 `pw.x` SCF runs with GBRV ultrasoft and PSlibrary 1.0.0 PAW pseudopotentials. They are oracle data for the USPP/PAW work (S2 onwards). Every number in `summary.json` comes from one of these runs. No UPF file is committed: each pseudopotential is identified by its public file name and sha256.

## Files

- `summary.json`: one entry per run. Each entry has:
  - the system, cutoffs, k mesh, nbnd and nspin;
  - the dense and smooth FFT grids and G-vector counts;
  - the iteration count and convergence flag;
  - the full-precision total energy and its terms from the QE XML data file (`xml_total_energy_ha`, Hartree);
  - every `... = ... Ry` line of the final printed energy block (`printed_energy_terms_ry`, 1e-8 Ry precision);
  - Fermi energy or HOMO/LUMO (Hartree) and magnetization;
  - the UPF and input sha256;
  - the command.

  The `excluded` list documents the PAW Ni attempts that did not converge (below).
- `inputs/<name>.in`: the exact inputs, with `<outdir>` and `<pseudo-dir>` in place of local paths. `input_sha256` is the sha256 of these files.
- `eigenvalues/<name>.json`: k points (Cartesian, 2π/alat), weights, eigenvalues (Hartree) and occupations at every k point, from the XML data file. For spin-polarized runs each k point lists all up bands and then all down bands.
- `gen_inputs.py`: the input generator. It holds the lattices, positions, cutoffs and settings.

## Program and command

- QE 7.6 `pw.x`, built on dev08 with Open MPI 5.0.8, ScaLAPACK and MKL 2026.1. The version string is `v.7.6` in every output.
- `mpirun -np 8 --map-by pe-list=<8 cores>:ordered --bind-to core pw.x -in <name>.in`, with `OMP_NUM_THREADS=1`.
- Two passes per run:
  1. QE chooses the dense and smooth FFT grids automatically. That run is stopped once both grids are printed.
  2. The full SCF runs with those grids set explicitly (`nr1..3`, and `nr1s..3s` when `ecutrho > 4 ecutwfc`). This lets another code use the identical grids.
- The wall times in `summary.json` are not measurements: other jobs shared the machine.

## Common settings

| setting | value |
|---|---|
| symmetry | `nosym`, `noinv`: full k mesh (Monkhorst-Pack, unshifted) |
| SCF | `conv_thr = 1e-12` Ry, Davidson, `verbosity = 'high'` |
| bands | insulators: ne/2 + 4; metals: ceil(1.2 ne/2) + 4 |
| smearing (metals) | Fermi-Dirac, `degauss = 0.01` Ry |
| mixing | insulators: plain, β = 0.5; non-magnetic metals: plain, β = 0.3; spin-polarized metals (Fe, Ni): local-TF, β = 0.3, `mixing_ndim = 12`, up to 600 steps |
| spin | Fe and Ni: `nspin = 2`, `starting_magnetization = 0.4` |
| units | lattices are in bohr (1 Å = 1/0.529177210903 bohr) |

Each system is run at Γ only (`K_POINTS automatic 1 1 1`) and on the k mesh shown below.

## Runs

| run | pseudopotentials | ecutwfc / ecutrho (Ry) | dense / smooth grid | iterations (Γ, k mesh) |
|---|---|---|---|---|
| uspp-si (Si diamond, a = 10.2612 bohr), k 4³ | GBRV si v1 | 40 / 320 | 45³ / 30³ | 12, 9 |
| uspp-si-4x (same), k 4³ | GBRV si v1 | 40 / 160 | 30³ (single grid) | 12, 9 |
| uspp-si-skew (skewed 2-atom Si cell), k 3³ | GBRV si v1 | 40 / 320 | 45³ / 30³ | 12, 10 |
| uspp-si-slab (Si(001) 1×1, 8 layers + 8 vacuum, FD), k 4×4×1 | GBRV si v1 | 40 / 320 | 45×45×240 / 30×30×180 | 22, 20 |
| uspp-mgo (rocksalt, a = 4.212 Å), k 4³ | GBRV mg v1.4, o v1.2 | 40 / 320 | 36³ / 24³ | 10, 10 |
| uspp-gan (wurtzite, a = 3.189, c = 5.185 Å, u = 0.377), k 4×4×3 | GBRV ga v1.4, n v1.2 | 40 / 320 | 36×36×60 / 25×25×40 | 16, 14 |
| uspp-al (fcc, a = 4.04 Å, FD), k 8³ | GBRV al v1 | 40 / 320 | 32³ / 24³ | 25, 8 |
| uspp-cu (fcc, a = 3.61 Å, FD), k 8³ | GBRV cu v1.2 | 40 / 320 | 27³ / 20³ | 15, 18 |
| uspp-ni (fcc, a = 3.52 Å, FD, spin), k 8³ | GBRV ni v1.4 | 40 / 320 | 27³ / 20³ | 17, 19 |
| paw-si (as uspp-si), k 4³ | PSL Si n | 45 / 360 | 45³ / 32³ | 12, 9 |
| paw-mgo (as uspp-mgo), k 4³ | PSL Mg spnl, O n | 60 / 480 | 40³ / 27³ | 27, 22 |
| paw-fe (bcc, a = 2.83 Å, FD, spin), k 8³ | PSL Fe spn | 75 / 600 | 40³ / 25³ | 116, 19 |

All 24 runs converged. The magnetization is 4.00 / 2.12 μB per cell for Fe (Γ / k 8³) and 2.00 / 0.68 μB for Ni (GBRV).

## Datasets

- GBRV: files from the complete GBRV `all_pbe_UPF_v1.5.tar.gz` (tar sha256 `4ebfeaa4c9d916c1ac2da6e89ec888fdffce096714f1956db01fea5ec9c9e4f0`), UPF v1.
- PSlibrary 1.0.0 PAW: the 11-file set used for the PR #107 sweep. The per-file sha256 values are in `summary.json`.
- PSlibrary 1.0.0 USPP files are not available on dev08, so the USPP runs use GBRV only.

## Excluded: PSlibrary 1.0.0 Ni PAW

`Ni.pbe-spn-kjpaw_psl.1.0.0.UPF` (fcc Ni, 75 Ry wfc) did not reach `conv_thr = 1e-12` Ry in any of these settings:

- Γ and k 8³, spin, 600 Ry, with plain β 0.3, plain β 0.1, and local-TF β 0.3 (300 to 600 steps);
- k 8³ spin at 900 Ry (12×), with FD 0.01 and 0.02 Ry;
- k 8³ non-spin at 600 Ry.

The valence density had negative regions of 1e-2 to 7e-2 throughout, including the non-spin case.

The dataset's suggested minimum cutoffs are 75 / 476 Ry. Its valence is 3s² 3p⁶ 3d⁸ 4s² (z = 18) with a nonlinear core correction.

GBRV Ni with the same spin and mixing settings converges in 19 iterations, so PAW Ni is left out and GBRV Ni is included. The `excluded` list in `summary.json` gives the last and smallest SCF accuracy of each attempt.
