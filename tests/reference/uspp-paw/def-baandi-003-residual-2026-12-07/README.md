Written by: claude-subagent for claude-main

# DEF-BAANDI-003 residual: Ni PAW against QE 7.6 after the oracle part (dev08, 2026-12-07)

Follow-up to the DEF-BAANDI-003 record (PR #189, `../def-baandi-003-2026-12-07/`) and issue #190. Owner decision of 2026-12-07: chase the residual of about −4.3e-5 Ha (−1.2 meV/atom, BAANDI lower, ecutwfc-dependent) in the order (a) plane-wave side of PAW, (b) D_ij^PAW by finite difference, (c) fixed-density one-centre XC on a refined mesh of the same partial waves; fix only a proven engine cause.

Energies in Ha, "diff" = BAANDI − QE 7.6 Mermin free energy, QE in the cubic state (symmetry on, as in PR #189). All numbers are in `derived.json` (made by `tools/derive_residual.py` from `runs.json`); `runs.json` has every run (119) with its command, input sha256, binary sha256 and parsed output, collected by `tools/collect_residual.py`. Inputs are in `inputs/` with `<PSEUDO_PSL>`, `<PSEUDO_GBRV>`, `<PSEUDO_REGEN>`, `<SCR>`, `<DEV08_HOME>`, `<QE_PW>` placeholders. No UPF file is committed; their sha256 are listed below.

Binaries: BAANDI main `c812f6a8` (sha256 `26aa0ed0…`), BAANDI fix = branch `claude-main/paw-beta-support` `de044602` (sha256 `a96022d4…`), both `--features mkl,mpi,dftd3`, 8 MPI ranks; QE 7.6 `pw.x` (sha256 `8704b2eb…`), 4 ranks, `-nk 4`.

## Result

1. **Cause found: BAANDI read β projector samples that the dataset marks as outside the projector.** PSL/ld1.x files store nonzero β samples beyond `cutoff_radius_index` (Ni PSL 1.0.0: indices 866 to 885, largest |β r| 4.6e-3; all PSL files checked have such tails; GBRV files have none). BAANDI kept every sample up to the last nonzero one; QE does not use them (zeroing them leaves QE bit-identical, below). The fix (separate PR) ends a projector of an augmented (USPP/PAW) file at its declared `cutoff_radius_index`, or for PAW at the augmentation sphere index `iraug` when that is larger. Norm-conserving files keep the existing G7B rule.
2. **After the fix the residual is gone:** Ni PAW LDA-PZ +1.09e-6 Ha (was −4.25e-5), USPP twin +2.4e-8 to +2.8e-8 at 40/50/60 Ry (was −3.71e-4, −8.89e-5, −5.53e-5). With PBE the remaining difference is the PBE one-centre XC offset of PR #189 alone: +1.3002e-3 Ha at all three volumes (fixed-density one-centre difference +1.3002e-3).
3. **The PBE offset is a mesh-discretization property of QE's GGA one-centre term, not of BAANDI.** With the same partial waves interpolated to half the radial step, BAANDI's fixed-density one-centre XC moves by 5e-10 Ha and its SCF energy is converged (x2 → x4: 2.5e-11 Ha); LDA PAW and the USPP twin agree with QE to 3e-8 on the refined mesh, while the PBE difference drops from +1.3002e-3 to +3.29e-4 (factor 3.95, as dx²).
4. **Excluded (numbers below):** D_ij^PAW (finite difference matches to 1.1e-9 / 1.4e-9), the dense and smooth grids, stored versus integrated q_ij, the radial mesh of the one-centre terms, the GBRV control (unchanged, +1.3e-7).

## (a) Plane-wave side

### Ni PAW, LDA-PZ on both sides (same PSL file), BAANDI main

| ecutwfc (Ry) | 40 | 50 | 60 | 50, ecutrho 800 |
|---|---|---|---|---|
| diff | −1.786e-4 | −4.254e-5 | −2.711e-5 | −4.253e-5 |

### USPP twin: same ld1.x input with `lpaw = .false.` (dx 0.0125; no one-centre terms)

| ecutwfc (Ry) | 40 | 50 | 60 |
|---|---|---|---|
| main, LDA-PZ | −3.713e-4 | −8.889e-5 | −5.526e-5 |
| main, LDA-PZ, q_ij from `PP_Q` instead of the integral | −3.666e-4 | −8.426e-5 | −5.064e-5 |
| main, LDA-PZ, smooth grid 30³ on both sides | −3.713e-4 | −8.889e-5 | not run |
| main, PBE | −3.453e-4 | −6.896e-5 | −3.665e-5 |
| main, β samples beyond `cutoff_radius_index` set to 0 in the file (both codes) | +2.38e-8 | +2.80e-8 | +2.69e-8 |
| QE: zeroed file minus original file | 0 | 0 | 0 |
| **fix**, original file | **+2.38e-8** | **+2.80e-8** | **+2.69e-8** |

The residual does not need PAW: it is in the USPP twin, so it is not the one-centre terms or `q_with_l` augmentation alone. It does not move with the smooth grid or with the q_ij source (4.7e-6). It disappears when the β tail is removed from the file, and QE does not change at all when the tail is removed, so QE never uses it.

### Ni PAW: which tail does QE ignore? (main binary, samples zeroed in the file, both codes)

| zeroed from index | LDA-PZ diff | PBE diff | QE zeroed − QE original (LDA-PZ) |
|---|---|---|---|
| 866 (`cutoff_radius_index`) | +7.09e-6 | +1.3044e-3 | +5.73e-5 |
| 874 (`iraug`, `cutoff_r_index`) | +1.086e-6 | +1.3002e-3 | 0 |

For PAW, QE uses β up to the augmentation sphere (index 874) and ignores the rest; zeroing from 866 changes QE. The fix follows this: support = max(`cutoff_radius_index`, `iraug`) for PAW, `cutoff_radius_index` for USPP. The fix binary on the original files gives exactly the 874-zeroed numbers (+1.086e-6 LDA-PZ, +1.3002e-3 PBE).

### GBRV USPP control (no β tail)

diff +1.315e-7 (35 Ry), +1.293e-7 (45), +1.286e-7 (55); fix at 45 Ry: +1.293e-7, bit-identical to main.

## (b) D_ij^PAW by finite difference

`tools/paw_dij_fd.rs` compares BAANDI's analytic one-centre D_ij = ∂E_PAW/∂ρ_ij with a central difference (h = 1e-4) at QE's ρ_ij, all 171 pairs: max |fd − analytic| 1.114e-9 Ha (PBE), 1.412e-9 Ha (LDA-PZ) (`one-centre/dij_fd_*.out`). D_ij is consistent with the energy.

## (c) Fixed-density one-centre XC on a refined mesh of the same partial waves

`tools/refine_upf_mesh.py` rewrites the PSL Ni file on a log mesh with step dx/m (m = 1, 2, 4): every mesh-length array is interpolated in ln r by 8-point Lagrange (exact at the old points), `rab` is recomputed, and mesh indices map i → m(i−1)+1 (`iraug` 874 → 1747 → 3493). m = 1 is a rewrite of the original (BAANDI energy bit-identical to the original file). Datasets: x1 `603d91eb…`, x2 `731f97e0…`, x4 `3a509ed4…`; USPP twin x2 `a84b60c3…`.

At QE's ρ_ij (PBE, Lebedev 302; oracle `scripts/oracles/paw_one_center_gga.py` sha256 `4c4b3d8d…`):

| mesh | BAANDI ΔE_xc (AE − PS) | oracle ΔE_xc |
|---|---|---|
| x1 (874 points) | −46.3862676301 | −46.3862674895 |
| x2 (1747) | −46.3862676296 | −46.3862676296 |
| x4 (3493) | −46.3862676296 | −46.3862676296 |

BAANDI's one-centre XC is converged on the original mesh to 5e-10 Ha; the oracle converges to the same value. The +1.30e-3 PBE offset is therefore not a discretization error of BAANDI's one-centre term.

Self-consistent, same input as V0 (fix binary):

| dataset | PBE diff | LDA-PZ diff | USPP twin LDA-PZ 50 Ry diff |
|---|---|---|---|
| x1 | +1.3002e-3 | +1.086e-6 | +2.80e-8 |
| x2 | +3.289e-4 | +3.21e-8 | +2.66e-8 |
| x4 | BAANDI −214.554033758 (x2: −214.554033758, Δ 2.5e-11); QE stops: "mesh > ndmx" in `allocate_radial_grid` | not run | not run |

Shift x1 → x2: LDA-PZ BAANDI −5.319e-4, QE −5.309e-4; USPP BAANDI −4.362e-4, QE −4.362e-4 (the interpolated data are a slightly different dataset; both codes see the same change). PBE: BAANDI −4.97e-4, QE +4.74e-4. Only QE's PBE result moves differently, and the PBE difference falls by 3.95 for a step halved, consistent with the dx² trend of the regenerated datasets in PR #189. This is evidence about QE's GGA one-centre evaluation on the dataset mesh; QE's source was not read.

## Effect of the fix on the six systems (three volumes, QE symmetric)

| system | fix − main at V0 | diff main (0.97 / 1.00 / 1.03) | diff fix | aligned to V0, main | aligned to V0, fix |
|---|---|---|---|---|---|
| Ni-FCC | +2.47e-5 | +1.2747e-3 / +1.2755e-3 / +1.2755e-3 | +1.3003e-3 / +1.3002e-3 / +1.3002e-3 | −8.1e-7 / +3.1e-8 | +5.4e-8 / −5.5e-8 |
| Mg-FCC | +5.68e-6 | +3.260e-4 / +3.261e-4 / +3.262e-4 | +3.318e-4 (all three) | −1.27e-7 / +1.17e-7 | −7.8e-9 / +7.0e-9 |
| Si-XO2 | +3.95e-6 | +1.1093e-3 / +1.1111e-3 / +1.1127e-3 | +1.1146e-3 / +1.1150e-3 / +1.1155e-3 | −1.74e-6 / +1.59e-6 | −4.8e-7 / +4.5e-7 |
| Cu-FCC | −5.13e-6 | +1.3565e-3 / +1.3565e-3 / +1.3564e-3 | +1.3514e-3 (all three) | +2.8e-8 / −1.06e-7 | +5.1e-8 / −5.1e-8 |
| Mg-XO | +1.11e-6 | +5.613e-4 / +5.617e-4 / +5.620e-4 | +5.627e-4 / +5.628e-4 / +5.629e-4 | −3.5e-7 / +3.3e-7 | −1.2e-7 / +1.2e-7 |
| Si-Diamond | +1.95e-5 | +1.2839e-3 / +1.2855e-3 / +1.2869e-3 | +1.3046e-3 / +1.3049e-3 / +1.3052e-3 | −1.58e-6 / +1.47e-6 | −3.0e-7 / +2.8e-7 |

Ha per cell. The volume dependence of BAANDI − QE becomes 2 to 16 times smaller in every system; what remains is the near-constant PBE one-centre offset. Ni FM diagnostic: diff +1.2760e-3 (main) → +1.3005e-3 (fix), moment 0.6379 μB (both) against QE 0.64.

## Status of issue #190

- The ecutwfc-dependent residual (−4.3e-5 Ha for Ni PAW, up to −3.7e-4 Ha for the USPP twin at 40 Ry) is a BAANDI input-reading defect, fixed in the projector-support PR; after it LDA PAW agrees to 1.1e-6 Ha and the USPP twin to 3e-8 Ha.
- The PBE one-centre offset (+1.30e-3 Ha for Ni) stays as classified in PR #189 (oracle side), now with direct evidence: BAANDI and the independent oracle are mesh-converged on the same partial waves, and QE's PBE result changes as dx².

## Reproduction (dev08)

Run scripts and env as in `../def-baandi-003-2026-12-07/tools/`. Dataset tools: `tools/zero_beta_tail.py IN OUT` (zero from each `cutoff_radius_index`), `tools/zero_beta_tail_at.py IN OUT N`, `tools/refine_upf_mesh.py IN OUT m`. One-centre: `paw_xc_at_rhoij <UPF> one-centre/qe_ni_sym_rhoij_baandi_order.txt pbe 302`, `paw_dij_fd <UPF> <rho> pbe|lda-pz` (examples built in `crates/dft-physics/examples/` of main `c812f6a8`; not part of the engine). Collect: `collect_residual.py RUNS EXPORT <runs…>`, then `derive_residual.py <record dir>`.

UPF sha256 (files stay on dev08): PSL Ni `f06a3d4b…`; USPP twin `ffed0f18…`; tail-zeroed USPP `3c8a5df4…`, PAW from 866 `6f436681…`, PAW from 874 `3936de8f…`.
