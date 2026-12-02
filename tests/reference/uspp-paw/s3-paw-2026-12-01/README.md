Written by: claude-dev08 (Claude Code, dev08 runner)

# BAANDI PAW SCF vs QE 7.6 on PSlibrary 1.0.0 PAW files (S3, dev08, 2026-12-01)

These are BAANDI runs of PR #136 (USPP-S3 PAW SCF, commit `6dfc12dd`) on the PAW cases of the QE 7.6 record in `../qe76-2026-12-01` (PR #132). Each BAANDI input matches its QE input:

- the same cell and positions;
- the same UPF (sha256 checked against the QE record);
- the same ecutwfc and ecutrho, and the QE dense and smooth FFT grids;
- the full unshifted k mesh with symmetry off;
- the QE band count, occupations and spin settings.

Every number in `summary.json` comes from these runs. No UPF file is committed.

## Files

- `summary.json`: the BAANDI commit, binary sha256, build and command. It has three lists:
  - `runs`: Si and MgO vs QE. Includes the BAANDI PAW energy blocks, QE's printed one-centre lines and the energy with core energy included.
  - `fe_runs`: the Fe inputs, which were rejected.
  - `a_b_runs_si_k444`: ranks, k pools, joint vs lagged mixing, default stop, and Lebedev 194/110.
- `inputs/<run>.toml` (and `<run>.env` for runs with an environment switch): the exact inputs, with `<pseudo-dir>` in place of the local UPF directory.
- `gen_baandi.py` and `compare.py`: the generator and comparison script, as in `../s2d-2026-12-01`. The generator now also writes collinear spin and starting magnetization.

## Program and settings

- BAANDI `6dfc12dd`, `cargo build --release -p dft-cli --features mpi,mkl` (rustc 1.99.1, Open MPI 5.0.8, MKL 2026.1).
- `[env <switch>] mpirun -np <np> --map-by pe-list=<cores>:ordered --bind-to core baandi run input.toml`, one thread per rank. No other `BAANDI_*` environment.
- PBE, `symmetry.mode = "off"`, fixed occupations for Si and MgO.
- Stop: `scf.standard_threshold_ha = 1e-11` with the default fixed-point verification. `paw-si-k444-defstop` uses the default threshold.
- Lebedev order 302 (the default) unless the run sets `BAANDI_PAW_LEBEDEV`.
- The wall times are from one run each. Other work ran on the machine at the same time.

## Results vs QE 7.6

ΔE = E_BAANDI − E_QE, with `energies.total` compared against QE `etot`. Eigenvalues are aligned to each code's HOMO; "eig." is the maximum difference over BAANDI's non-buffer bands.

| case | iterations (BAANDI / QE) | ΔE (Ha/cell) | ΔE (Ha/atom) | eig. (Ha) | Δ HOMO (Ha) | charge error (e) |
|---|---|---|---|---|---|---|
| Si Γ | 22 / 12 | +1.280e-3 | 6.40e-4 | 8.5e-7 | −6.8e-6 | 2.3e-13 |
| Si k 4³ | 25 / 9 | +1.286e-3 | 6.43e-4 | 1.6e-6 | −6.9e-6 | 1.1e-13 |
| MgO Γ | 84 / 27 | +5.633e-4 | 2.82e-4 | 6.4e-6 | −2.4e-6 | 4.5e-13 |
| MgO k 4³ | 52 / 22 | +5.665e-4 | 2.83e-4 | 6.3e-6 | −2.7e-6 | 2.6e-13 |

- **Energy gate (1e-5 Ha/atom): fails** for Si and MgO.
- **Eigenvalue gate (1e-5 Ha): passes.**
- All four runs converged and passed the fixed-point verification.
- **Core-energy convention:** BAANDI `total_with_core_energy_ha` and QE's "total all-electron energy" (converted to Ha) differ by the same amount as the totals without core energy: +1.280e-3, +1.286e-3, +5.633e-4 and +5.665e-4 Ha. Σ core_energy is −533.35 Ha (Si) and −184.06 Ha (MgO), so the offset is not a core-energy convention.
- **Si one-centre split:** QE prints `-> PAW hartree/xc energy AE/PS` lines labelled Ry. For Si, these lines read as Hartree, summed and doubled, reproduce QE's "one-center paw contrib." in Ry to within 2e-7 Ry (`consistency_check_ry`). Under that reading:
  - one-centre XC (AE − PS): BAANDI − QE = +1.219e-3 Ha (Γ) and +1.234e-3 Ha (k 4³);
  - one-centre Hartree: +1.8e-5 and +1.5e-5 Ha;
  - everything else: +4.3e-5 and +3.6e-5 Ha.

  So about 96 % of the Si offset is in the one-centre XC energy.
- **MgO one-centre split:** the same reading is off by 5.4 Ry, so the per-term split is not meaningful for MgO. It is recorded, but only the totals compare.
- QE's printed one-centre lines for all four cases are in `qe_printed_one_centre_lines`.

## Fe (collinear, Fermi-Dirac): not run

`paw-fe-gamma`, `paw-fe-k888` and `paw-fe-k888-lagged` (free moment, starting magnetization 0.4, FD kT = 0.005 Ha, ecutrho = 8 ecutwfc) stop before the SCF with:

`basis.ecutrho_ry: a dual density grid (ecutrho_ry > 4 * ecutwfc_ry or smooth_fft_grid) runs on the production reference SCF path only in USPP-S2a; unset BAANDI_REFERENCE_STRICT`

No `BAANDI_*` variable was set. Free-moment collinear Fermi-Dirac PBE runs are sent to the strict oracle (the G4D fallback, recorded in `fe_runs`), and the strict oracle rejects dual grids. The Fe moment gate (QE 2.12 μB per cell on k 8³) therefore cannot be evaluated at this commit.

### Fe on head fd5abac0 (`fe-fd5abac0.json`)

Head `fd5abac0` routes free-moment collinear FD PAW runs to the reference spin/FD driver. The same `paw-fe-gamma` and `paw-fe-k888` inputs now start the SCF, but neither converges. Both stop with `InvalidInput("spin mixing has no feasible common step")`:

| case | maps | dr2 constant from map | last dr2 (Ry) | last E (Ha) | QE etot (Ha) | QE moment (μB) |
|---|---|---|---|---|---|---|
| Fe Γ | 323 | 26 (dr2 2.096 Ry; flat from map 5 to 7 digits) | 2.096 | −164.918390 | −164.930359 | 4.00 |
| Fe k 8³ | 335 | 70 | 2.094e−2 | −164.629414 | −164.633834 | 2.12 |

The energy and residual stop changing after these maps: the mixer takes no further step. No results.json is written, so the moment gate cannot be evaluated.

## LDA Si PAW and an ABINIT attempt (`lda-si-and-abinit.json`)

**Dataset.** The QE pseudopotential site has no PSlibrary 1.0.0 LDA (pz) PAW file for Si, only pbe and pbesol. The PSlibrary suggested list says the Si `n` dataset does not work with pz. The only pz Si PAW file on the site is PSlibrary 0.1 `Si.pz-n-kjpaw_psl.0.1.UPF` (sha256 `8a366663a1325295beeba7fbbfb258f1c807de85f066fb2ce6e8333a92427659`; UPF 2.0.1, 4 projectors s, s, p, p, NLCC). It is used here and labelled 0.1; it is not committed.

**Conditions.** As `paw-si-gamma` and `paw-si-k444`: same cell and positions, 45 / 360 Ry, grids 45³ / 32³, 8 bands, full mesh, symmetry off. QE 7.6 uses `conv_thr` 1e-12 Ry; BAANDI `fd5abac0` uses `lda-pz` with threshold 1e-11 Ha.

| case | iterations (QE / BAANDI) | ΔE (Ha/atom) | Δ with core (Ha/cell) | one-centre ΔXC / ΔH (Ha) | eig. occupied (Ha) | Δ HOMO (Ha) |
|---|---|---|---|---|---|---|
| LDA Si Γ | 11 / 14 | +1.36e−6 | +2.68e−6 | −1.2e−6 / +2.4e−7 | 1.1e−6 | −7.6e−8 |
| LDA Si k 4³ | 10 / 10 | +1.23e−6 | +2.30e−6 | −9.1e−7 / +1.4e−7 | 1.0e−6 | +4.4e−8 |

- With LDA, BAANDI agrees with QE within the 1e−5 Ha/atom gate. The one-centre XC energies agree within about 1e−6 Ha.
- QE's one-centre lines are self-consistent in both LDA runs (2 × (XC + H) − one-centre total ≤ 1.4e−7 Ry).
- So the 1.2e−3 Ha one-centre XC difference of the PBE Si runs appears only with the GGA functional.
- The QE ρ_ij of both LDA runs are in `qe76-lda-paw-si-{gamma,k444}-rhoij.json`. They use the same layout as the PBE file, with 8 channels; the halved off-diagonals satisfy Cauchy–Schwarz (largest ratio 1.000 at Γ and 0.838 at k 4³).

**ABINIT.** ABINIT 10.8.3 on dev08 cannot read the PSlibrary PAW UPF. Both inputs (`inputs/abinit-si-gamma-pawxcdev{1,0}.abi`) use the same cell, cutoffs (22.5 / 180 Ha), grids, 8 bands and Γ, and both stop at the pseudopotential read with "Only NC pseudos in UPF2 format are supported while type is: PAW". No other dataset was substituted, so there is no ABINIT number for this file.

## QE ld1.x atomic runs for Si PBE (`ld1-si/`)

QE 7.6 `ld1.x` was built in the same user-space QE tree (`make ld1`, with user approval 2026-12-02) and run serially as an external program. The inputs come from the Si PSlibrary 1.0.0 UPF's `PP_INPUTFILE`: Z = 14, scalar-relativistic, PBE, reference configuration [Ne] 3s² 3p². No UPF is committed.

| run | what | Etot (Ha) | Exc (Ha) |
|---|---|---|---|
| `ae` | all-electron, ld1 default radial mesh (1907 points, dx 0.008) | −289.837129 | −20.648959 |
| `ae-upfmesh` | all-electron on the UPF mesh (1141 points, xmin −7, dx 0.0125) | −289.837435 | −20.649362 |
| `test-upf` | `iswitch=2` test of the UPF itself: AE part | −289.837435 | −20.649362 |
| `test-upf` | the same test, PAW part: Etotps −23.164503 Ha (equal to the UPF total_psenergy); PAW Ecxc −20.649361 Ha (PS + one-centre XC, includes NLCC); Ehrt 2.943011; Ekin 5.173456; Encl −10.631609; Ecc −1.731354 | | |
| `gen` | regeneration from `PP_INPUTFILE` with ld1 7.6: AE and PS energies equal to the `test-upf` values | | |

- The two AE meshes differ by 4.0e−4 Ha in Exc and 3.1e−4 Ha in Etot. The UPF-mesh values are the ones that match the dataset.
- On the UPF mesh, ld1's PAW atom reproduces the all-electron XC energy to 1e−6 Ha (−20.649361 vs −20.649362).
- `si_ae.charge` and `si_ae_upfmesh.charge` contain r (bohr) and 4πr²ρ(r) for the total (core + valence) spherical all-electron density. On the UPF mesh it integrates to 14.0004 by the trapezoidal rule.
- `ld1-si.json` holds every printed energy and mesh, the ld1.x sha256 and the sha256 of the regenerated UPF.

## Si k 4³ A/B runs (gate: ranks and pools ≤ 1e-12 relative, joint vs lagged ≤ 1e-9 Ha)

The difference is to the 8-rank run (joint mixing, Lebedev 302, auto k pools = 8 pools).

| run | ranks | k pools | ΔE (Ha) | relative | iterations |
|---|---|---|---|---|---|
| np1 | 1 | – | −1.4e-14 | 3.0e-16 | 25 |
| np2 | 2 | 2 (auto) | −2.1e-14 | 4.6e-16 | 25 |
| np4 | 4 | 4 (auto) | −1.4e-14 | 3.0e-16 | 25 |
| np4, `BAANDI_REFSCF_K_POOLS=off` | 4 | 1 (distributed) | −7.1e-15 | 1.5e-16 | 25 |
| np4, `BAANDI_REFSCF_K_POOLS=on` | 4 | 4 | −1.4e-14 | 3.0e-16 | 25 |
| `BAANDI_PAW_MIX_MODE=lagged` | 8 | 8 | −2.1e-14 | 4.6e-16 | 20 |
| default stop (5e-9 Ha) | 8 | 8 | +3.8e-12 | 8.2e-14 | 22 |
| `BAANDI_PAW_LEBEDEV=194` | 8 | 8 | +2.2e-12 | 4.7e-14 | 25 |
| `BAANDI_PAW_LEBEDEV=110` | 8 | 8 | +1.4e-10 | 3.0e-12 | 25 |

The rank, pool and mixing gates pass. BAANDI's one-centre angular quadrature is converged on the real Si file, so its Lebedev order does not explain the 1.2e-3 Ha offset to QE.

## QE PAW occupancies ρ_ij for Si Γ (`qe76-paw-si-gamma-rhoij.json`)

`paw-si-gamma` was rerun with QE 7.6 using the same input as `../qe76-2026-12-01/inputs/paw-si-gamma.in`, keeping the output directory this time. The total energy is the same, −92.20095518 Ry. QE writes the PAW occupancies to `<outdir>/paw-si-gamma.save/paw.txt` (sha256 `2875be4b…`). `qe_paw_rhoij_json.py` converts that file to JSON. The layout below is inferred from the data, not from QE source.

- **Size:** 342 numbers, two atoms × 171. With nspin = 1 that is the packed upper triangle (i ≤ j, row by row) of an 18 × 18 matrix per atom.
- **Channel order:** projector by projector (3S, 3S, 3P, 3P, 3D, 3D), with m innermost.
- **m order:** the real harmonics as documented for QE's projwfc.x (l = 1: pz, px, py; l = 2: dz2, dxz, dyz, dx2−y2, dxy). The data agree: at the Td sites the d diagonals with m = 1 and 4 (E) are about 1e−12, and those with m = 2, 3 and 5 (T2) are about 2.04.
- **Off-diagonals:** the written off-diagonal entries are 2 ρ_ij.
  - As written, the p–d entry (3.5202) is twice the Cauchy–Schwarz bound √(ρ_pp ρ_dd) = 1.7601.
  - Halved, the largest ρ_ij² / (ρ_ii ρ_jj) is exactly 1.000000 on both atoms, and a Cholesky factorization has no negative pivot.
  - `rho_ij` is therefore the halved, symmetric matrix. `packed_as_written` keeps the raw values.
- **Per-atom one-centre energies:** QE 7.6 prints only the cell totals of the one-centre terms, even with `verbosity = 'high'`, and no documented input variable prints them per atom. The two Si atoms have nearly equal ρ_ij (largest diagonal difference about 1e−4), so each carries about half of the printed totals.

## README result supported

This record supports the README Physics row "Nonlinear core correction and PseudoDojo NC file support" (its "ultrasoft and PAW unavailable" and "comparison with QE pending" parts). The README itself is not changed.
