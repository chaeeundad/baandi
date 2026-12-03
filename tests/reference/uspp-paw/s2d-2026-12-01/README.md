Written by: claude-dev08 (Claude Code, dev08 runner)

# BAANDI USPP SCF vs QE 7.6 on GBRV ultrasoft files (S2d, dev08, 2026-12-01)

These are BAANDI runs of PR #133 (USPP-S2c, commit `dfd9465c`) on the GBRV ultrasoft cases of the QE 7.6 record in `../qe76-2026-12-01` (PR #132). Each BAANDI input matches its QE input: the same cell and positions, the same UPF (sha256 checked against the QE record), ecutwfc and ecutrho, the QE dense and smooth FFT grids, the full unshifted k mesh with symmetry off, and the QE band count. Every number in `summary.json` comes from these runs. No UPF file is committed.

Ni is not included: it needs collinear spin, which USPP-S2 does not support (stage S3/S5).

## Files

- `summary.json`: the BAANDI commit, binary sha256, build, command, and one entry per case (`runs`), plus two extra runs with more bands (`supplementary`).
- `inputs/<case>.toml`: the exact BAANDI inputs, with `<pseudo-dir>` in place of the local UPF directory.
- `gen_baandi.py`: writes a BAANDI input from a QE input of the #132 record.
- `compare.py`: computes one `summary.json` entry from a BAANDI run directory and the QE record.

## Program and settings

- BAANDI `dfd9465c`, `cargo build --release -p dft-cli --features mpi,mkl` (rustc 1.99.1, Open MPI 5.0.8, MKL 2026.1).
- `mpirun -np 8 --map-by pe-list=<8 cores>:ordered --bind-to core baandi run input.toml`, one thread per rank, no `BAANDI_*` environment.
- PBE, `symmetry.mode = "off"`, explicit k list: the QE unshifted mesh, all points, weight 1/N.
- Insulators: fixed occupations. Metals (Al, Cu, Si slab): Fermi-Dirac with kT = QE `degauss` = 0.01 Ry = 0.005 Ha.
- Stop: `scf.standard_threshold_ha = 1e-11` with the default fixed-point verification. The strict oracle driver rejects USPP inputs, so a tight threshold on the reference driver is used instead.
- The wall times are from one run each. Other work ran on the machine at the same time.

## Compared quantities

- Energy: fixed occupations compare the total energy with the QE `etot`. Fermi-Dirac compares the free energy F = E − TS with the QE `etot`, which includes `demet` = −TS. The −TS terms of both codes are in `summary.json`; they agree to 3e-10 Ha (Al and Cu k 8³), 5.5e-9 Ha (Cu Γ) and 2.4e-7 Ha (Si slab k 4×4×1).
- Eigenvalues: at every k, each code's eigenvalues are taken relative to its own HOMO (fixed occupations) or Fermi level (Fermi-Dirac). The record gives the maximum difference over occupied bands, over non-buffer bands and over all bands.
  - BAANDI marks its unconverged extra bands as `buffer` on the fixed-occupation path.
  - QE converges empty bands with a looser threshold by default.
  - The large all-band differences are therefore at the top of the band window: MgO 0.17 Ha (third member of a triply degenerate empty level), GaN Γ 2e-2 Ha, Al k 8³ 4.8e-2 Ha (QE and BAANDI split a near-degenerate pair of empty levels at Γ differently), Cu 9e-5 Ha. All of these bands have occupation below 1e-40.
- Charge: the electron-count error of the delivered density.

## Results

ΔE = E_BAANDI − E_QE. "Eig." is the maximum aligned difference over occupied bands.

| case | k | iterations (BAANDI / QE) | ΔE (Ha/atom) | eig. occupied (Ha) | Δ HOMO or E_F (Ha) | charge error (e) |
|---|---|---|---|---|---|---|
| Si | Γ | 9 / 12 | 7.1e-7 | 4.0e-8 | 2.7e-7 | 2.6e-13 |
| Si | 4³ | 7 / 9 | 7.0e-7 | 1.3e-7 | 2.6e-7 | 8.5e-14 |
| Si, ecutrho = 4 ecutwfc | Γ | 9 / 12 | 7.2e-7 | 2.0e-8 | 2.4e-7 | 1.4e-14 |
| Si, ecutrho = 4 ecutwfc | 4³ | 7 / 9 | 7.1e-7 | 1.3e-7 | 2.6e-7 | 7.1e-14 |
| Si skewed | Γ | 10 / 12 | 7.2e-7 | 8.6e-8 | 2.3e-7 | 1.4e-14 |
| Si skewed | 3³ | 7 / 10 | 7.1e-7 | 1.5e-7 | 1.4e-8 | 7.1e-14 |
| Si(001) slab, FD | Γ | rejected at nbnd 24 (see below) | | | | |
| Si(001) slab, FD | 4×4×1 | 18 / 20 | −9.1e-7 | 4.1e-6 | 9.4e-6 | 1.9e-12 |
| MgO | Γ | 9 / 10 | 1.8e-7 | 7.6e-7 | −1.1e-7 | 6.8e-13 |
| MgO | 4³ | 9 / 10 | 1.5e-7 | 4.4e-7 | −1.8e-7 | 5.7e-14 |
| GaN | Γ | 14 / 16 | 3.5e-6 | 2.4e-7 | 1.6e-7 | 4.1e-12 |
| GaN | 4×4×3 | 12 / 14 | 3.5e-6 | 1.2e-7 | 3.6e-7 | 4.1e-12 |
| Al, FD | Γ | rejected at nbnd 6 (see below) | | | | |
| Al, FD | 8³ | 6 / 8 | 6.7e-7 | 9.4e-8 | 2.3e-7 | 2.4e-13 |
| Cu, FD | Γ | 16 / 15 | 5.3e-6 | 3.2e-7 | 4.3e-7 | 1.3e-13 |
| Cu, FD | 8³ | 19 / 18 | 5.3e-6 | 2.4e-8 | 1.4e-7 | 1.1e-12 |

Every completed run converged and passed the fixed-point verification. `max|X^H S X − I|` is at most 1.7e-14. In each case the energy difference is the same at Γ and on the k mesh: Si +1.4e-6 Ha per cell, GaN +1.40e-5 Ha per cell, Cu +5.3e-6 Ha per cell.

Against the USPP-S2 ticket gates (`|E_B − E_Q| <= 1e-6 Ha/atom`, aligned eigenvalues `<= 1e-5 Ha`, `|N_e − Q_ion| <= 1e-11 e`):

- Si (all variants), MgO and Al pass all three.
- GaN (3.5e-6 Ha/atom) and Cu (5.3e-6 Ha/atom) miss the energy gate. Their eigenvalues and charge pass.
- The Si slab passes energy and charge. Its occupied eigenvalues are within 4.1e-6 Ha and its Fermi level within 9.4e-6 Ha.

## Rejected at the QE band count

- Al Γ (nbnd 6) and the Si slab Γ (nbnd 24) stop with `occupations.bands: insufficient empty-state coverage at explicit cap`. The top band's occupation fraction is 5.3e-6 (Al) and 1.05e-8 (slab), against BAANDI's limit of 1e-8.
- The same inputs with more bands converge (`supplementary`):
  - Al Γ, 10 bands: 6.2e-7 Ha/atom against QE's 6-band run, eigenvalues 2.7e-7 Ha.
  - Si slab Γ, 32 bands: −6.3e-7 Ha/atom, eigenvalues 1.8e-6 Ha, Fermi level 1.2e-5 Ha.

## README result supported

This record supports the README Physics row "Nonlinear core correction and PseudoDojo NC file support" (its "ultrasoft and PAW unavailable" and "comparison with QE pending" parts). The README itself is not changed.
