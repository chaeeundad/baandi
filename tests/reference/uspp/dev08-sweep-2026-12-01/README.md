Written by: claude-dev08 (Claude Code, dev08 runner)

# USPP-S1 real-dataset UPF reader sweep on dev08 (2026-12-01)

This is the PR #107 sweep at commit `9f90ba1c3815f0d790dca3919f6af492c24d1513`. It was run with:

`BAANDI_UPF_SWEEP_DIR=<dir> cargo test --release -p dft-upf --test uspp_paw_parser -- --ignored --nocapture real_dataset_sweep`

using Python 3.11.17 and numpy 2.4.6. The result was `214 files, 0 disagreements`, test ok.
The PR's gate verdict is **FAIL on coverage** (PR #107 comment): no real PAW file and no GBRV file was accepted.

No UPF file is committed. Files are identified by sha256, dataset label and public file name only.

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

| dataset | outcome | n |
|---|---|---|
| c5-psl-paw | REJECTED gipaw | 11 |
| c5-gbrv-uspp | REJECTED upf_version | 10 |
| gbrv-v1.5-all | REJECTED upf_version | 65 |
| pseudodojo-nc-sr-04 | NC | 72 |
| qe-dist-examples | NC | 10 |
| qe-dist-examples | USPP (accepted, AGREE) | 1 |
| qe-dist-examples | REJECTED spin_orbit | 17 |
| qe-dist-examples | REJECTED gipaw | 2 |
| qe-dist-examples | REJECTED upf_version | 25 |
| qe-dist-examples | ERROR malformed | 1 |

## Findings

- **PSlibrary 1.0.0 PAW.** Every header carries `has_gipaw="true" paw_as_gipaw="true"`, so all 11 files
  are rejected with `gipaw`. The real-data PAW checks (tail defect, `ae_core_charge` vs Z − z_valence)
  were therefore not exercised.
- **GBRV.** Every file is UPF v1 and is rejected with `upf_version`, so the `q_with_l=F` join-defect
  check was not exercised.
- **Accepted USPP.** The only one is `Au.pz-rrkjus_aewfc.UPF`: q_defect 1.67e-16, join 0, and BAANDI
  and the oracle agree exactly.
- **Rejection codes.** The spin-orbit and GIPAW codes match between BAANDI and the oracle in every case.
- **Malformed NC file.** `Fe.pz-n-nc.UPF` (ld1 v5.0.99, UPF 2.0.1) is reported as malformed. Its
  `PP_INPUTFILE` contains an unescaped `&input`, so the file is not strict XML.

## Files

- `sweep-lines.txt` holds the printed line for each file, with the path replaced by `<label>/<file name>`.
- `sweep.json` holds the same data, structured, plus the counts.
