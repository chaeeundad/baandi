Written by: claude-dev08 (Claude Code, dev08 runner)

# USPP-S1 real-dataset UPF reader sweep on dev08 (2026-12-01)

These are the PR #107 `real_dataset_sweep` results on the same 214 real UPF files, at four commits:

| run | commit | result | gate (PR #107 comment) |
|---|---|---|---|
| 1 | `9f90ba1c3815f0d790dca3919f6af492c24d1513` | 214 files, 0 disagreements | FAIL on coverage: no real PAW and no GBRV file accepted |
| 2 | `f468df5e9a420eb3b26fba66a8e605106d8df4e8` | 214 files, 0 disagreements | FAIL: PSlibrary 1.0.0 PAW 11/11 ERROR (`cutoff_r` sentinel); GBRV 72/75 AGREE |
| 3 | `ce9a9e67848db47227e1970c7a5370882633a6aa` | 214 files, 0 disagreements | **PASS**: PSlibrary 1.0.0 PAW 11/11 AGREE (`from_index=true`, tail 0, ae_core_charge = Z − z_valence); PSlibrary 0.2 PAW 2/2 AGREE; GBRV 72/75 AGREE (Mg/Sn monopole pending the owner's decision) |
| 4 | `5faf17961c4088329eab897bb73a52b52fe96982` | 214 files, 0 disagreements | **PASS**: owner decision A. GBRV 75/75 AGREE, with `monopole_defect_warning` on mg_pbe_v1.4 (x2) and sn_pbe_v1.4; every other line unchanged from run 3 |

All runs used:

`BAANDI_UPF_SWEEP_DIR=<dir> cargo test --release -p dft-upf --test uspp_paw_parser -- --ignored --nocapture real_dataset_sweep`

with Python 3.11.17 and numpy 2.4.6. No UPF file is committed. Files are identified by sha256,
dataset label and public file name only.

## Datasets

| label | source | files |
|---|---|---|
| `c5-psl-paw` | PSlibrary 1.0.0 PAW, from the C5 inventory (Ce Cu Fe Ga Mg N Ni O Si Sr V) | 11 |
| `c5-gbrv-uspp` | GBRV USPP, from the C5 inventory | 10 |
| `gbrv-v1.5-all` | the complete GBRV `all_pbe_UPF_v1.5.tar.gz` (tar sha256 `4ebfeaa4c9d916c1ac2da6e89ec888fdffce096714f1956db01fea5ec9c9e4f0`) | 65 |
| `pseudodojo-nc-sr-04` | PseudoDojo nc-sr-04 PBE standard UPF (tgz sha256 `603d7f07d364b60b321aa5c8eb0ae809aab339c3e884e4b62f31c35370991067`) | 72 |
| `qe-dist-examples` | example UPF files shipped with the Quantum ESPRESSO distribution, used as data only. These are the only spin-orbit and GIPAW files available on dev08 | 56 |

Not covered, because they were not available locally: the complete PSlibrary set, and PseudoDojo PAW
(which is distributed as JTH xml, not UPF).

## Outcome counts

| dataset | run 1 (9f90ba1c) | run 2 (f468df5e) | run 3 (ce9a9e67) | run 4 (5faf1796) |
|---|---|---|---|---|
| c5-psl-paw (11) | 11 REJECTED gipaw | 11 ERROR `PP_AUGMENTATION/cutoff_r: outside the mesh` | 11 PAW AGREE | 11 PAW AGREE |
| c5-gbrv-uspp (10) | 10 REJECTED upf_version | 9 USPP AGREE, 1 ERROR (mg v1.4 monopole 2.12e-5) | same as run 2 | 10 USPP AGREE (mg v1.4 with warning) |
| gbrv-v1.5-all (65) | 65 REJECTED upf_version | 63 USPP AGREE, 2 ERROR (mg v1.4 2.12e-5, sn v1.4 1.15e-5 monopole) | same as run 2 | 65 USPP AGREE (mg v1.4, sn v1.4 with warning) |
| pseudodojo-nc-sr-04 (72) | 72 NC | 72 NC | 72 NC | 72 NC |
| qe-dist-examples (56) | 10 NC, 1 USPP, 17 REJECTED spin_orbit, 2 REJECTED gipaw, 25 REJECTED upf_version, 1 ERROR | 22 NC, 5 USPP, 19 REJECTED spin_orbit, 3 REJECTED section (v1 PP_PAW), 7 ERROR | 23 NC, 5 USPP, 2 PAW AGREE, 19 REJECTED spin_orbit, 3 REJECTED section, 4 ERROR | same as run 3 |

In run 2, every accepted GBRV file has `q_with_l=false` with nqf 6, 8 or 10. The worst q_defect is
6.14e-6. The join defect has min 6.6e-6, median 1.06e-4 and max 3.38e-3, and BAANDI and the oracle
agree exactly on every accepted file.

## Findings for run 4

- **Owner decision A.** A monopole defect above 1e-5 is now a recorded warning,
  `monopole_defect_warning`. A defect above 1e-3, or a non-finite one, is a named
  `CorruptAugmentation` error.
- **GBRV.** All 75 files AGREE. Exactly three lines carry a warning:
  - mg_pbe_v1.4 in `c5-gbrv-uspp`: 2.119e-5
  - mg_pbe_v1.4 in `gbrv-v1.5-all`: 2.119e-5
  - sn_pbe_v1.4: 1.147e-5

  All other files show `monopole_defect_warning=None`.
- **New field `gipaw_data_ignored`.** It is `true` on the 13 PAW lines: PSlibrary 1.0.0 ×11 and
  PSlibrary 0.2 As/Ga. It is `false` on the other 80 accepted lines.
- **Comparison with run 3.** After removing the two new fields, every line is identical to run 3
  except the three warned GBRV files, which changed from ERROR to USPP AGREE.
- **Gate.**
  - `scripts/check.sh full` 1312 passed / 0 failed.
  - mpi,mkl tests 1329 / 0.
  - Identity: si32, si8-strict, si64 and GaAs bit-identical (energy hex and density sha).

## Findings for run 3

- **PSlibrary 1.0.0 PAW.** All 11 files AGREE with `from_index=true`, meaning r_aug is taken from
  `cutoff_r_index`.
  - q_support_index and ae_ps_support_index are both below iraug.
  - The tail defect is 0.
  - charge ≤ 6.3e-11, multipole ≤ 5.2e-7, q_defect ≤ 5.2e-7.
  - ae_core_charge equals Z − z_valence for every element.
- **PSlibrary 0.2 PAW.** As and Ga both AGREE, with tail defects of 1.1e-16 and 0.
- **GBRV.** Unchanged from run 2. mg_pbe_v1.4 (2.12e-5) and sn_pbe_v1.4 (1.15e-5) are over the
  monopole bound, pending the owner's decision.
- **QE-example named errors.** The oracle agrees on each of these:
  - `O_PBE_TM`: `PP_BETA` has 3 trailing values `1.46 1.46 2S` after the 767 kkbeta samples. These
    are Rcut, Rcut-US and the label.
  - `Cu_US_PBE_3pj_lowE`, `Cu_halfh_US_PBE_3pj` and `Ch_PBE_TM_2pj`: a closing `</PP_PAW>` after the
    GIPAW reconstruction data, with no opening tag.

## Findings for run 2

- **PSlibrary 1.0.0 PAW.** Every file has `cutoff_r="-1.0"` together with a valid `cutoff_r_index`
  (shape `PSQ`), and every file fails with `cutoff_r: outside the mesh`. The oracle also reports a
  tail defect of 0.63-1.38.
- **PSlibrary 0.2 PAW** (QE examples). These fail with `PP_FULL_WFC` tail differences of about 1e-2
  beyond r_aug.
- **GBRV monopole.** `mg_pbe_v1.4` (2.12e-5) and `sn_pbe_v1.4` (1.15e-5) exceed the 1e-5 monopole
  tolerance. The oracle agrees.
- **Fixed since run 1.** `Fe.pz-n-nc` reads as NC.
- **Remaining UPF v1 errors in QE examples.** The oracle also marks these invalid or out of scope:
  `H_HSCV_PBE-1.0` (lmax), `Ch_PBE_TM_2pj` and the two `Cu_*US_PBE_3pj` files (unexpected closing
  tag), and `O_PBE_TM` (PP_BETA trailing values).

## Files

- `sweep-lines-<commit>.txt` holds the printed line for each file, with the path replaced by
  `<label>/<file name>`.
- `sweep-<commit>.json` holds the same data, structured, plus the counts.
