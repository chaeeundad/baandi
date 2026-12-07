Written by: claude-subagent for claude-main

# DEF-BAANDI-003: Ni-FCC PAW against QE 7.6, reproduction and diagnosis (dev08, 2026-12-07)

This record checks the PAW discrepancy of the verification campaign `BAANDI-VERIF-20261203-0c6a720d` (reproducer `defects/reproducers/DEF-BAANDI-003/` on dev08, GitHub issue #187) with new runs, following the owner's protocol: same spin state checked, same free-energy definition, entropy term separately, three volumes, one variable at a time. No BAANDI code, integral or tolerance was changed. No UPF file is committed.

All numbers are in `summary.json` (`runs` = every run with its command, input sha256, binary sha256 and parsed output; `derived` = the tables below; `one_centre_fixed_density`; `ld1_all_electron_ni`; `meta` = binaries, UPF sha256, units). Inputs are in `inputs/` (machine paths replaced by `<PSEUDO_PSL>`, `<PSEUDO_GBRV>`, `<PSEUDO_REGEN>`). Energies are in Ha; F is the Mermin free energy (QE `!` line; BAANDI `energy_audit.free_energy_direct_ha`); the `-TS` term is listed separately; meV/atom = Ha × 27211.386 / atoms.

## Short answer

1. **Ni reproduced: yes.** The frozen campaign binary (sha256 `4cae89a8…`) and a fresh build of `0c6a720d` give F = −214.553561103 Ha, bit-identical to the campaign; QE 7.6 with the campaign input gives −214.506641395 Ha, also identical. ΔF = −1276.75 meV/atom. Latest main `c812f6a8` gives the same BAANDI energy to the last digit at all three volumes.
2. **Spin state: both runs are non-magnetic (nspin = 1, moment 0, 9 + 9 electrons), but the original QE state is not the same state.** QE with `mixing_beta = 0.7` and `nosym` converged to a state that breaks the cubic symmetry: at Γ the three 3p levels are −45.4210, −45.4152, −45.3483 eV (spread 73 meV) and the e_g pair is split by 20 meV; negative ρ 0.1004. BAANDI's levels are exactly degenerate. The cubic QE state (β = 0.2 with `nosym`, or symmetry on) is 48.2 mHa (1.31 eV) lower: F = −214.554836615 Ha in both. Against it BAANDI is **+1.27551e-3 Ha = +34.71 meV/atom** higher (not "matching", as issue #187 says).
3. **Three volumes (V/V0 = 0.97, 1.00, 1.03, QE with symmetry on):** the raw difference is +1.27470e-3, +1.27551e-3, +1.27554e-3 Ha. After aligning each code to its own V0, the differences are −0.022 and +0.001 meV/atom. The slopes dF/dV are −1.7561e-5 and −1.7752e-5 Ha/bohr³ (pressure 0.517 vs 0.522 GPa, 1.1 % apart). The curvature ratio is 0.9994. The physics agrees; the difference is an almost constant offset.
4. **Suspected path:** the PBE one-centre XC energy. At QE's own ρ_ij, BAANDI's one-centre XC is 1.2990e-3 Ha above QE's printed value, while an independent Python PBE one-centre oracle agrees with BAANDI to 1.4e-7 Ha. The one-centre Hartree agrees to 1.2e-6 Ha. With LDA on the same file the one-centre energies agree to 1.1e-6 Ha. When the same dataset is regenerated with QE's ld1.x on finer radial meshes, the offset falls roughly as dx²: +1.2755e-3 (dx 0.0125, the PSL mesh), +4.97e-4 (0.008), +2.93e-4 (0.00625), +1.83e-4 Ha (0.005), and extrapolates to between −3e-5 and +2e-5 Ha. ld1.x's own all-electron PBE XC of the Ni atom moves by 1.24e-3 Ha between dx 0.0125 and 0.00625 (LDA: 1e-6 Ha). This points to a mesh-discretization error in QE's GGA one-centre term. It remains an inference: QE's source was not read, and nothing shows directly which code is mesh-converged. A separate residual of about −4.3e-5 Ha (−1.2 meV/atom, BAANDI lower) is not explained (see "Remaining").

No engine defect was proven, so there is no engine-fix PR.

## Classification (owner decision 2026-12-07, relayed by claude-main)

- The −1276.75 meV/atom Ni-FCC difference is a reference-oracle problem: QE 7.6 with β 0.7 and `nosym` converged to a state that breaks the cubic symmetry (DEF-ORACLE-001).
- The PBE one-centre offset (+34.7 meV/atom for Ni, +7.6 to +36.9 meV/atom for the other systems) cancels in relative energies. It falls roughly as dx² when the dataset mesh is refined (see below).
- The residual of about −4.3e-5 Ha (−1.2 meV/atom, BAANDI lower, depends on ecutwfc) stays **OPEN as a BAANDI-side item**. It is tracked in its own GitHub issue.

## Condition cross-check (Ni-FCC, V0)

| item | BAANDI | QE 7.6 |
|---|---|---|
| cell | fcc, a/2 = 1.756490748494 Å rows, V = 73.14155628 bohr³ | same rows, V = 73.1416 bohr³ (printed) |
| atom | Ni at (0,0,0) | same |
| k points | 6×6×6 unshifted; 112 points after k ≈ −k (weights sum 1) | 6×6×6 unshifted, `noinv`: 216 points; with symmetry: 16 |
| cutoffs, grids | 50 / 400 Ry; dense 30³, smooth 24³; 411 PW at Γ | same; same grids; 411 PW at Γ |
| functional | PBE + NLCC; QE conventions on (`pw92_prefactor = original`, `negative_density = abs`, `local_mesh = qe_like`) | PBE (SLA PW PBX PBC), NLCC |
| electrons, bands | 18, 13 | 18, 13 |
| smearing | Fermi-Dirac, 0.00225 Ha | Fermi-Dirac, 0.0045 Ry |
| spin | unpolarized, moment 0 | nspin = 1 |
| UPF | `Ni.pbe-spn-kjpaw_psl.1.0.0.UPF`, sha256 `f06a3d4b…4c70e` on both sides |

QE with symmetry on and QE with `nosym`, β = 0.2 give the same F to 1e-8 Ry at V0, so the symmetry-on runs are used as the QE side where `nosym` runs do not converge to the cubic state.

## Ni-FCC at V0

| pair | F BAANDI | F QE | ΔF (meV/atom) | −TS BAANDI / QE | QE Γ 3p spread | QE iterations |
|---|---|---|---|---|---|---|
| campaign input (QE β 0.7, `nosym`) | −214.553561103 | −214.506641395 | −1276.75 | −1.33589e-3 / −1.31491e-3 | 73 meV | 44 |
| QE β 0.2, `nosym` | −214.553561103 | −214.554836615 | +34.708 | −1.33589e-3 / −1.33576e-3 | 0.1 meV | 63 |
| QE symmetry on, β 0.7 | −214.553561103 | −214.554836615 | +34.708 | −1.33589e-3 / −1.33574e-3 | 0 | 8 |

Against the cubic QE state the internal energy differs by +1.27565e-3 Ha and −TS by −1.5e-7 Ha, so the entropy term plays no role. The Γ eigenvalues agree within 0.63 meV and the Fermi level within 0.21 meV. BAANDI converged and passed its fixed-point verification in every run.

### Ferromagnetic diagnostic (separate, starting magnetization 0.4)

QE with `nosym`, β = 0.2, nspin = 2 did not converge in 200 steps, so QE with symmetry on is used. BAANDI (main, `nosym`, collinear, free moment) converged and passed verification. BAANDI's spin path cannot use `pw92_prefactor = original` or `negative_density = abs`, so these two QE conventions are off in the BAANDI run; their effect elsewhere is below 2e-6 Ha.

| | BAANDI | QE |
|---|---|---|
| F (Ha) | −214.555370099 | −214.556646110 |
| total / absolute moment (μB) | 0.6379 / 0.7462 | 0.64 / 0.75 (printed to 2 decimals) |
| electrons up / down | 9.3189 / 8.6811 | 9.32 / 8.68 |
| −TS (Ha) | −6.9151e-4 | −6.9150e-4 |
| F(FM) − F(NM) (Ha) | −1.80900e-3 | −1.80950e-3 |

Both codes reach the same ferromagnetic state. The offset (+1.2760e-3 Ha) is the same as in the non-magnetic case.

## Three volumes (Ni-FCC, lattice scaled by (V/V0)^(1/3))

| V/V0 | V (bohr³) | F BAANDI main | F QE (symmetry on) | raw ΔF | F−F0 BAANDI | F−F0 QE | aligned Δ (meV/atom) |
|---|---|---|---|---|---|---|---|
| 0.97 | 70.94731 | −214.552853520 | −214.554128225 | +1.27470e-3 | +7.07583e-4 | +7.08390e-4 | −0.0220 |
| 1.00 | 73.14156 | −214.553561103 | −214.554836615 | +1.27551e-3 | 0 | 0 | 0 |
| 1.03 | 75.33580 | −214.552930587 | −214.554206130 | +1.27554e-3 | +6.30516e-4 | +6.30485e-4 | +0.0008 |

- Slope (F(1.03) − F(0.97)) / ΔV: BAANDI −1.75612e-5, QE −1.77521e-5 Ha/bohr³, i.e. 0.5167 and 0.5223 GPa. Ratio 0.989.
- Second difference F(0.97) + F(1.03) − 2F(1.00): 1.33810e-3 and 1.33887e-3 Ha (ratio 0.9994).
- BAANDI `0c6a720d` (frozen binary) gives the same three energies to the last digit as main.
- Analytic pressure: BAANDI has no stress on the dual-grid path, so only the numerical slopes are compared. QE's analytic pressure (−759, −787, −832 kbar) is dominated by the Pulay stress at 50 Ry (QE's own estimate (2/3)(E_cut/V) dE/dE_cut from 45/50/55 Ry runs is about −1000 kbar) and is not comparable with constant-cutoff slopes.
- QE with `nosym` is not reliable at these volumes: β = 0.2 converged at 0.97 to a symmetry-broken state (Γ 3p spread 44 meV, F 31.6 mHa above the cubic state) and did not converge at 1.03 in 200 steps; β = 0.7 did not converge at 0.97 and converged at 1.03 to F = −214.531728 (22.5 mHa above).

## Narrowing (one variable at a time)

### Density cutoff (ecutwfc fixed at 50 Ry; QE β 0.2 `nosym`, cubic state checked at Γ)

| ecutrho (Ry) | dense grid (both) | ΔF BAANDI − QE (Ha) |
|---|---|---|
| 200 (single grid) | 24³ | +1.27547e-3 |
| 300 | 25³ | +1.27551e-3 |
| 400 | 30³ | +1.27551e-3 |
| 600 | 40³ | +1.27551e-3 |
| 800 | 45³ | +1.27551e-3 |

The offset does not depend on the density grid (constant to 5e-8 Ha, including the single-grid case at 4 × ecutwfc). Density interpolation and augmentation on the grid are excluded as its source. A separate single-dense-grid diagnostic at 400 Ry was therefore not needed.

### PAW one-centre terms at fixed ρ_ij (QE's own occupancies)

QE's ρ_ij were read from `<outdir>/pw.save/paw.txt` (layout as in `../s3-paw-2026-12-01/README.md`; converted by `tools/qe_rhoij_to_baandi.py`, files in `one-centre/`). BAANDI's values come from its own one-centre code (`tools/paw_xc_at_rhoij.rs`, an example built against main `c812f6a8`; not part of the engine). The oracle is `scripts/oracles/paw_one_center_gga.py` (sha256 `4c4b3d8d…`, unchanged). Ni has one atom, so QE's printed AE/PS lines sum to its printed one-centre total (checked to 1e-8 Ry).

| case | BAANDI − QE, one-centre XC | BAANDI − QE, one-centre Hartree | BAANDI − oracle, XC |
|---|---|---|---|
| PBE, ρ_ij of QE β 0.2 `nosym` | +1.2990e-3 | +1.24e-6 | −1.4e-7 |
| PBE, ρ_ij of QE symmetry on | +1.2990e-3 | +1.23e-6 | −1.4e-7 |
| LDA-PZ (same UPF), ρ_ij of QE symmetry on | −1.8e-7 | +1.23e-6 | – |

- The self-consistent PBE offset (+1.2755e-3 Ha) is 98 % of the fixed-density one-centre XC difference (+1.3002e-3 Ha in total).
- The oracle's AE − PS XC does not change when its integration radius goes from r_aug = 1.787 to 4.6 bohr (AE and PS agree outside the sphere). The difference is inside the sphere.
- Oracle split of the PBE one-centre XC: LDA part −44.2096, radial gradient −2.1767, tangential gradient −3.2e-5 Ha. The offset appears only with the gradient terms.
- BAANDI's Lebedev order (110, 194, 302) changes its value by less than 1e-10 Ha at this ρ_ij.

### Same dataset regenerated on finer radial meshes

The PSL 1.0.0 Ni generation input (in the UPF header) was rerun with QE 7.6 `ld1.x`, changing only `dx` (`xmin = −7`, `rmax = 100`). The dx = 0.0125 file reproduces the PSL file in both codes (QE F within 1.5e-8 Ha, BAANDI within 1.6e-8 Ha). The files stay on dev08 (sha256 in `summary.json`). QE runs use symmetry on.

| dx | points | ΔF PBE (Ha) | Δ one-centre PBE (Ha) | ΔF LDA-PZ (Ha) |
|---|---|---|---|---|
| 0.0125 (PSL mesh) | 1195 | +1.27551e-3 | +1.25743e-3 | −4.254e-5 |
| 0.008 | – | +4.9652e-4 | +4.8052e-4 | – |
| 0.00625 | 2391 | +2.9288e-4 | +2.7033e-4 | −4.901e-5 |
| 0.005 | – | +1.8349e-4 | +1.5892e-4 | – |

A fit a + c·dx^p fits best for p = 2.0 to 2.1 (largest misfit 6e-6 and 1e-6 Ha) and gives a = −3.1e-5 to −0.5e-5 Ha; p = 2.2 gives +2.0e-5 Ha. The PBE offset is therefore mesh-driven and close to zero in the dx → 0 limit. The LDA difference does not change with the mesh.

Supporting data: QE `ld1.x` all-electron Ni atom (`ld1/ae_energies.txt`). PBE E_xc is −63.228863 (dx 0.0125), −63.227884 (0.008), −63.227619 (0.00625) and −63.227470 Ha (0.005). LDA-PZ E_xc is −60.700954 to −60.700955 Ha over the same meshes.

### Remaining, not explained

- **LDA residual −4.25e-5 Ha (−1.16 meV/atom, BAANDI lower)** with the same UPF and LDA-PZ on both sides. At fixed ρ_ij the one-centre energies agree to 1.1e-6 Ha, so the residual is self-consistent: BAANDI's own ρ_ij give a one-centre energy 3.9e-5 Ha lower, and the plane-wave terms differ by about 1e-4 Ha each but nearly cancel. It does not depend on ecutrho (−4.2532e-5 at 800 Ry) or on the radial mesh (−4.90e-5 at dx 0.00625). It does depend on ecutwfc: −1.786e-4 (40 Ry), −4.25e-5 (50 Ry), −2.71e-5 Ha (60 Ry), with identical plane-wave counts and grids. The PBE dx → 0 extrapolation leaves a value of the same size.
- Excluded with evidence: the dense grid and augmentation interpolation (ecutrho scan), Ewald (2.5e-9 Ha), the smearing entropy (1.5e-7 Ha), k sampling and symmetry (QE symmetry on = `nosym` to 1e-8 Ry), the band count and plane-wave sets (identical), and BAANDI's angular quadrature.
- Not yet tested: the L-dependent PAW augmentation functions Q_ij^L (`q_with_l`) on the plane-wave side, which the GBRV USPP control does not exercise; the consistency of D_ij^PAW with the one-centre energy in either code; and QE's tabulated interpolation of β(G) and Q(G). The ecutwfc dependence suggests a term tied to the wavefunction basis.

## Six PAW systems and the USPP control (campaign inputs, V0; BAANDI main `c812f6a8`)

QE "original" = campaign input rerun (`nosym`, campaign mixing, `verbosity = 'high'` only to print eigenvalues; identical F). QE "symmetry on" = the same input without `nosym`/`noinv`. All systems are non-magnetic on both sides (BAANDI moment 0, QE nspin = 1). Every BAANDI run converged and passed the fixed-point verification. Wall times are reference only.

| system | atoms | F BAANDI | F QE original | F QE symmetry on | ΔF vs original (meV/atom) | ΔF vs symmetry on (meV/atom) | QE original cubic at Γ | aligned Δ at 0.97 / 1.03 (meV/atom) |
|---|---|---|---|---|---|---|---|---|
| Mg-XO | 2 | −91.655303107 | −91.655864785 | −91.655864785 | +7.642 | +7.642 | yes | −0.0048 / +0.0044 |
| Mg-FCC | 1 | −70.693781897 | −70.694108025 | −70.694108025 | +8.874 | +8.874 | yes | – |
| Si-XO2 | 3 | −65.050791823 | −65.051902905 | −65.051902905 | +10.078 | +10.078 | yes | – |
| Si-Diamond | 2 | −46.724672028 | −46.725957490 | −46.725957490 | +17.490 | +17.490 | yes | −0.0215 / +0.0200 |
| Cu-FCC | 1 | −243.413275149 | −243.414631665 | −243.414631665 | +36.913 | +36.913 | yes | – |
| Ni-FCC | 1 | −214.553561103 | −214.506641395 | −214.554836615 | −1276.750 | +34.708 | **no** (3p spread 73 meV) | −0.0220 / +0.0008 |
| Ni-FCC GBRV USPP (45/360) | 1 | −171.639289276 | −171.639289405 | – | +0.0035 | – | yes | – |

- BAANDI main reproduces the campaign energies of `0c6a720d` for all six PAW systems and for the USPP control. QE reproduces the campaign energies. For the five systems other than Ni, QE's original state is also the symmetric state.
- The aligned three-volume differences (QE side with symmetry on; the QE `nosym` runs agree for Si and MgO) are at most 0.022 meV/atom for Si-Diamond, MgO and Ni. Curvature ratios are 0.99986 (Si), 0.99996 (MgO) and 0.9994 (Ni).
- The three-volume BAANDI runs for Mg-FCC, Si-XO2 and Cu-FCC are in `runs`; their QE counterparts were not run.

## Claims of issue #187 / DEF-ORACLE-001, checked

| claim | result here |
|---|---|
| QE β 0.7 `nosym` fell into a symmetry-broken state, 1.3 eV above | **holds**: 3p spread 73 meV, e_g 20 meV, negative ρ 0.1004, 48.2 mHa (1.31 eV) above the cubic state |
| with β 0.2 QE gives −214.5559 Ha, matching BAANDI | **does not hold**: β 0.2 gives −214.554836615 Ha at 50/400, 6×6×6; BAANDI is +34.7 meV/atom above it. Only eigenvalues (≤ 0.63 meV) and relative energies match |
| β 0.2 converges cleanly | **only partly**: at V0 yes (negative ρ 3.8e-5), but at 0.97 V0 it converged to another broken state and at 1.03 V0 it did not converge |
| remaining +7.6 to +36.9 meV/atom offsets cancel in relative energies | **holds** for Ni, Si-Diamond and MgO at ±3 % volume (≤ 0.022 meV/atom) |
| the offset comes from QE's radial-gradient discretization | **supported but still an inference**: it falls as about dx² when the dataset mesh is refined, and the oracle agrees with BAANDI. QE's source was not read |
| no BAANDI PAW code bug | **not fully shown**: the −4.3e-5 Ha (about −1.2 meV/atom) LDA residual is unexplained |

## Not done

- No engine change and no second PR: no engine defect was proven.
- QE three-volume runs for Mg-FCC, Si-XO2 and Cu-FCC (BAANDI ran them).
- A direct mesh-convergence test of the one-centre XC at fixed ρ_ij on a refined mesh of the same partial waves (only regenerated datasets were used).
- The tests listed under "Remaining", not yet tested.

## Reproduction

Runs were made on dev08 under `/scr/mino/def003` (dev08 paths in `summary.json` are written as `<SCR>`). Cores were pinned: QE used 4 ranks with `-nk 4`; BAANDI used 8 ranks, one thread each, with no `BAANDI_*` variables (`tools/qe_run.sh`, `tools/baandi_run.sh`, `tools/env.sh`). The scripts take their paths from environment variables, not placeholders: `DEF003_DEPS` (MPI prefix with `bin/mpirun`, required), `DEF003_PW` (QE `pw.x`, required by `qe_run.sh`), and optionally `DEF003_MKL_LIB` and `DEF003_EXTRA_LIB`; on dev08 the runs used `DEF003_DEPS=$HOME/fq/deps`, `DEF003_EXTRA_LIB=$HOME/fq/tc/lib` and `DEF003_PW=/scr/mino/oracles/qe-7.6/bin/pw.x`. Both scripts stop at once if a setting, the run directory, the input or the binary is missing; `qe_run.sh` removes only `<rundir>/tmp_qe` after checking it is inside the run directory. Usage: `tools/qe_run.sh <rundir> <np> <pe-list>` and `tools/baandi_run.sh <rundir> <binary> <np> <pe-list>`. Inputs were derived with `tools/mkcase.py`, parsed with `tools/parse.py`, and collected and tabulated with `tools/collect.py`, `tools/analyze.py` and `tools/build_summary.py`.
