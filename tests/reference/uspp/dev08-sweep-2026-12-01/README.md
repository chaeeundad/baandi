Written by: claude-dev08 (Claude Code, dev08 runner)

# USPP-S1 real-dataset UPF reader sweep on dev08 (2026-12-01)

These are the PR #107 `real_dataset_sweep` results on the same 214 real UPF files, at two commits:

| run | commit | result | gate (PR #107 comment) |
|---|---|---|---|
| 1 | `9f90ba1c3815f0d790dca3919f6af492c24d1513` | 214 files, 0 disagreements | FAIL on coverage: no real PAW and no GBRV file accepted |
| 2 | `f468df5e9a420eb3b26fba66a8e605106d8df4e8` | 214 files, 0 disagreements | FAIL: PSlibrary 1.0.0 PAW 11/11 ERROR (`cutoff_r` sentinel); GBRV 72/75 AGREE |

Both runs used:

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

| dataset | run 1 (9f90ba1c) | run 2 (f468df5e) |
|---|---|---|
| c5-psl-paw (11) | 11 REJECTED gipaw | 11 ERROR `PP_AUGMENTATION/cutoff_r: outside the mesh` |
| c5-gbrv-uspp (10) | 10 REJECTED upf_version | 9 USPP AGREE, 1 ERROR (mg v1.4 monopole 2.12e-5) |
| gbrv-v1.5-all (65) | 65 REJECTED upf_version | 63 USPP AGREE, 2 ERROR (mg v1.4 2.12e-5, sn v1.4 1.15e-5 monopole) |
| pseudodojo-nc-sr-04 (72) | 72 NC | 72 NC |
| qe-dist-examples (56) | 10 NC, 1 USPP, 17 REJECTED spin_orbit, 2 REJECTED gipaw, 25 REJECTED upf_version, 1 ERROR | 22 NC, 5 USPP, 19 REJECTED spin_orbit, 3 REJECTED section (v1 PP_PAW), 7 ERROR |

In run 2, every accepted GBRV file has `q_with_l=false` with nqf 6, 8 or 10. The worst q_defect is
6.14e-6. The join defect has min 6.6e-6, median 1.06e-4 and max 3.38e-3, and BAANDI and the oracle
agree exactly on every accepted file.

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
