Written by: claude-subagent for claude-main

# DEF-BAANDI-003 residual: Ni PAW against QE 7.6 after the oracle part (dev08, 2026-12-07)

Follow-up to the DEF-BAANDI-003 record (PR #189, `../def-baandi-003-2026-12-07/`) and issue #190. Owner decision of 2026-12-07: chase the residual of about −4.3e-5 Ha (−1.2 meV/atom, BAANDI lower, ecutwfc-dependent) in the order (a) plane-wave side of PAW, (b) D_ij^PAW by finite difference, (c) fixed-density one-centre XC on a refined mesh of the same partial waves; fix only a proven engine cause.

Energies in Ha, "diff" = BAANDI − QE 7.6 Mermin free energy, QE in the cubic state (symmetry on, as in PR #189). All numbers are in `derived.json` (made by `tools/derive_residual.py` from `runs.json`); `runs.json` has every run (119) with its command, input sha256, binary sha256 and parsed output, collected by `tools/collect_residual.py`. Inputs are in `inputs/` with `<PSEUDO_PSL>`, `<PSEUDO_GBRV>`, `<PSEUDO_REGEN>`, `<SCR>`, `<DEV08_HOME>`, `<QE_PW>` placeholders. No UPF file is committed; their sha256 are listed below.

Binaries: BAANDI main `c812f6a8` (sha256 `26aa0ed0…`), BAANDI fix = branch `claude-main/paw-beta-support` `de044602` (sha256 `a96022d4…`), both `--features mkl,mpi,dftd3`, 8 MPI ranks; QE 7.6 `pw.x` (sha256 `8704b2eb…`), 4 ranks, `-nk 4`.

## Result

1. **Cause found: BAANDI read β projector samples that the dataset marks as outside the projector.** PSL/ld1.x files store nonzero β samples beyond `cutoff_radius_index` (Ni PSL 1.0.0: indices 866 to 885, largest |β r| 4.6e-3; all PSL files checked have such tails; GBRV files have none). BAANDI kept every sample up to the last nonzero one; QE does not use them (zeroing them leaves QE bit-identical, below). The fix (PR #192, as amended after owner review; see "Owner review of #192" below) integrates all projectors of a species to one common endpoint: the largest declared `cutoff_radius_index` over the species' projectors, and for PAW also the augmentation index `iraug` when larger. Norm-conserving files keep the existing G7B rule.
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

## Owner review of #192: one endpoint per species (2026-12-07)

The owner pointed out that the first version of #192 cut each projector at its own declared index. If QE integrates every projector of a species to one common endpoint, the samples of a shorter projector that lie between its own index and that endpoint would be used by QE and dropped by #192. None of the Ni files exposed this: all six Ni projectors are declared at 866. In the PSL PAW files the augmentation index is larger than every declared index, so the PAW support is the same under both rules. Files in `endpoint/`; tools `tools/beta_endpoint_variant.py`, `tools/beta_rules_oracle.py`, `tools/beta_transform_dump.rs`.

### Test dataset

The test dataset is the Ni USPP twin (`ffed0f18…`, six projectors, all declared at 866, samples nonzero to 885). It was edited with `beta_endpoint_variant.py`; no UPF is committed and the sha256 are in `endpoint/sha256_datasets_binaries.txt`.

| variant | declared index | zeroed samples (0-based) |
|---|---|---|
| O | all 866 (original) | none |
| B0 | β1, β2 (both l = 0) at 840; others 866 | none |
| B1 | as B0 | β1, β2 in [840, 866) |
| B2 | as B0 | β1, β2 from 866 on |
| C0 | all six at 840 | none |
| C1 | as C0 | all six from 840 on |
| C0_841, C0_842 | all six at 841 or 842 | none |

### Integrals first (B0)

The integral is β_i(q) = 4π∫ r u_i j_l(qr) dr, in Bohr^3/2, under three rules:
- (a) #192 head: cut at each projector's own declared index;
- (b) species-common endpoint, 866;
- (c) main: last nonzero sample, 885.

BAANDI's values come from its parser and `projector_transform`, built three times (main `c812f6a8`, #192 head `de044602`, and the amended code). The independent Python evaluation (`beta_rules_oracle.py`, stdlib only) gives the same support lengths for all six projectors and the same transforms to at most 1.1e-14.

| projector | q (1/Bohr) | support a / b / c | (a) per projector | (b) common | (c) last nonzero |
|---|---|---|---|---|---|
| β1 | 0 | 840 / 866 / 885 | 10.9016672686 | 10.9569363424 | 10.9571532823 |
| β1 | 3 | 840 / 866 / 885 | 1.9348634199 | 1.9258708812 | 1.9258389092 |
| β1 | 10 | 840 / 866 / 885 | 0.2833475180 | 0.2838903113 | 0.2838842369 |
| β2 | 0 | 840 / 866 / 885 | −16.3656555795 | −16.5151024146 | −16.5153076516 |
| β2 | 3 | 840 / 866 / 885 | 3.0500248318 | 3.0739705698 | 3.0740097371 |
| β3 | 3 | 866 / 866 / 885 | −3.7144936796 | −3.7144936796 | −3.7144518184 |
| β6 | 3 | 866 / 866 / 885 | −4.7395636442 | −4.7395636442 | −4.7375979566 |

Rule (a) changes β1(0) by 0.5 % and β2(0) by 0.9 % compared with rule (b). On every real file on dev08 (11 PSL PAW files, 8 GBRV USPP files, the Ni USPP twin), the #192 head and the amended code give byte-identical `beta_transform_dump` output: the same supports and the same transforms. All SCF numbers above therefore hold for the amended code without reruns.

β enters only through β(q) (and the stress slope, from the same samples). The q_ij values come from Q_ij(r), D⁰ from `PP_DIJ`, and the PAW one-centre terms from the partial waves. So no other projector integral depends on the rule.

### QE 7.6, behavioural (no source read)

Setup: Ni FCC, 2×2×2 k, ecutwfc 30 Ry, ecutrho 240 Ry, LDA-PZ, conv_thr 1e-12. QE runs on 4 ranks; BAANDI runs the amended code (`8a0a64fe…`) on 8 ranks. F is in Ha.

| variant | QE F | QE − QE(O) | BAANDI F | BAANDI − BAANDI(O) | BAANDI − QE |
|---|---|---|---|---|---|
| O | −167.317650100 | 0 | −167.317650059 | 0 | +4.1e-8 |
| B0 | −167.317650100 | 0 | −167.317650059 | 0 | +4.1e-8 |
| B1 | −167.314708315 | +2.942e-3 | −167.315267639 | +2.382e-3 | −5.6e-4 |
| B2 | −167.317650100 | 0 | −167.317650059 | 0 | +4.1e-8 |
| C0 | −166.545920670 | +0.7717 | −166.552107907 | +0.7655 | −6.2e-3 |
| C1 | −166.545920670 | +0.7717 | −166.552107907 | +0.7655 | −6.2e-3 |
| C0_841 | −166.803516160 | +0.5141 | −166.807875394 | +0.5098 | −4.4e-3 |
| C0_842 | −167.045493830 | +0.2722 | −167.048358168 | +0.2693 | −2.9e-3 |

What this shows about QE:
- **B0 = O:** QE does not stop the s projectors at their own index, 840.
- **B1 ≠ B0:** QE uses their samples in [840, 866).
- **B2 = B0:** QE ignores everything beyond 866. The endpoint is therefore the species maximum, taken over projectors of other l.
- **C0 ≠ O and C1 = C0:** the declared index does set the endpoint, and nothing beyond it is used.

This is rule (b). The amended BAANDI shows the same pattern: the same equalities, and the same variants change. The #192 head (rule a) would make B0 differ from O.

Limitation: when the dataset is cut through large projector values (B1, C0), BAANDI and QE differ by 3e-3 to 6e-3 Ha. The difference shrinks as the cut moves outward (C0, C0_841, C0_842: −6.2e-3, −4.4e-3, −2.9e-3). These are artificial truncations with a jump of up to 7.5 Bohr^-1/2 at the endpoint. The way the two codes treat such a jump was not studied. It does not affect which samples each code uses. With the real files, where the samples at the endpoint are at most 4.6e-3, the two codes agree to 3e-8 to 4e-8.

### Second owner review: no trimming of trailing zeros

The head `7cc354be` kept samples up to the common endpoint but still dropped exact zeros at its end, so one projector could be integrated over fewer points than the others. A shorter interval changes the Simpson weight of the last nonzero sample and can switch the odd/even end rule. The amended code keeps exactly the samples up to the common endpoint, and pads with zeros where a projector is stored only up to its own index. NC files are unchanged.

- **Test.** `augmented_projector_transform_runs_to_the_common_endpoint_through_trailing_zeros` (dft-upf) uses a projector with samples nonzero up to index 300 and exactly 0 after, with a common endpoint of 303 and of 304.
  - It checks BAANDI's β(q) at q = 0, 1, 3, 6 against an independent Python Simpson evaluation over the full endpoint.
  - On `7cc354be` it fails at endpoint 303, q = 0: BAANDI 4.37126350453 against Python 4.38125922494.
  - It passes after the fix.
- **Real files.** `tools/compare_dumps.py` compares `beta_transform_dump` from the two builds at q = 0, 0.5, 1, 2, 3, 4.5, 6, 8, 10, 14 for all 20 files; the table is `endpoint/compare_7cc354be_vs_notrim.md`.
  - 19 files are unchanged: identical supports and Δβ(q) = 0 exactly.
  - Ga PSL 1.0.0 (PAW, declared indices 897 and 909, `cutoff_r_index` 917) is the only exception. Its last stored sample at index 917 is exactly 0 for four projectors, so their support went from 916 to 917. The largest change is |Δβ(q)| = 4.15e-4 (3.4e-4 relative).
- **Energy check, one cheap run.** Ga FCC (a/2 = 2.12 Å), 2×2×2 k, 40/320 Ry, PBE, same file on both codes.
  - `7cc354be` (`8a0a64fe…`): F = −138.9676327319 Ha.
  - Fixed code (`cb3328fa…`): F = −138.9676327071 Ha.
  - The fix therefore moves F by +2.5e-8 Ha, which is negligible.
  - QE 7.6 gives −138.9691447250 Ha. The remaining BAANDI − QE of +1.51e-3 Ha is the PBE one-centre offset class of PR #189, not a projector effect.
  - Runs: `endpoint/runs_ga.json`.

## Status of issue #190

- The ecutwfc-dependent residual (−4.3e-5 Ha for Ni PAW, up to −3.7e-4 Ha for the USPP twin at 40 Ry) is a BAANDI input-reading defect, fixed in the projector-support PR; after it LDA PAW agrees to 1.1e-6 Ha and the USPP twin to 3e-8 Ha.
- The PBE one-centre offset (+1.30e-3 Ha for Ni) stays as classified in PR #189 (oracle side), now with direct evidence: BAANDI and the independent oracle are mesh-converged on the same partial waves, and QE's PBE result changes as dx².

## Reproduction (dev08)

Run scripts and env as in `../def-baandi-003-2026-12-07/tools/`. Dataset tools: `tools/zero_beta_tail.py IN OUT` (zero from each `cutoff_radius_index`), `tools/zero_beta_tail_at.py IN OUT N`, `tools/refine_upf_mesh.py IN OUT m`. One-centre: `paw_xc_at_rhoij <UPF> one-centre/qe_ni_sym_rhoij_baandi_order.txt pbe 302`, `paw_dij_fd <UPF> <rho> pbe|lda-pz` (examples built in `crates/dft-physics/examples/` of main `c812f6a8`; not part of the engine). Collect: `collect_residual.py RUNS EXPORT <runs…>`, then `derive_residual.py <record dir>`.

UPF sha256 (files stay on dev08): PSL Ni `f06a3d4b…`; USPP twin `ffed0f18…`; tail-zeroed USPP `3c8a5df4…`, PAW from 866 `6f436681…`, PAW from 874 `3936de8f…`.
