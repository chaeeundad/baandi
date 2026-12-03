Written by: claude-dev08 (Claude Code, dev08 runner)

# NC-XC acceptance timing on dev08 (#150, 2026-12-02)

PR #150 (`orch/nc-xc-unpol` `3377a834`) adds `NC_XC_UNPOLARIZED_C = direct | polarized` (default `direct`). `polarized` routes unpolarized PBE correlation through xcx's equal-channel polarized path. These are dev08 timings of both values.

- **Setup:**
  - socket 0 (Xeon Gold 6230); `mpirun -np 1|8 --map-by pe-list=0..np-1:ordered --bind-to core`, one thread per rank;
  - `BAANDI_PHASE_PROFILE=on` in every arm; 3 interleaved runs per arm;
  - release mpi,mkl binary (sha256 in `summary.json`).
- **Inputs:** `docs/performance/lanes/NC-XC/inputs`, with the dev08 PseudoDojo nc-sr-04 PBE standard and GBRV v1.5 Cu files (`inputs/`, sha256 in `summary.json`; the same files as on H200).
- **Result:** all 60 runs exit 0. The table gives median [min..max] wall seconds and the change with `polarized`.

| ranks | case | `direct` (s) | `polarized` (s) | change | bits identical | maps |
|---|---|---|---|---|---|---|
| 1 | Si64 Γ | 56.86 [56.00..57.71] | 49.65 [49.05..51.64] | -12.7 % | yes | 12 |
| 1 | MgO8 k 2³ | 20.60 [20.46..21.96] | 19.22 [18.89..20.16] | -6.7 % | yes | 11 |
| 1 | Cu NC (PseudoDojo) k 6³ FD | 16.32 [16.26..17.04] | 15.97 [15.84..16.27] | -2.1 % | yes | 9 |
| 1 | Cu GBRV USPP k 6³ FD | 12.08 [12.08..12.53] | 11.61 [11.59..12.13] | -3.9 % | yes | 14 |
| 1 | H₂O, 16×17×22 box | 48.11 [48.04..49.66] | 36.44 [36.16..37.47] | -24.3 % | yes | 10 |
| 8 | Si64 Γ | 10.49 [10.37..10.61] | 9.45 [9.42..9.69] | -9.9 % | yes | 12 |
| 8 | MgO8 k 2³ | 3.84 [3.72..3.88] | 3.54 [3.50..3.59] | -7.8 % | yes | 11 |
| 8 | Cu NC (PseudoDojo) k 6³ FD | 3.08 [3.01..3.14] | 2.96 [2.91..2.97] | -3.9 % | yes | 9 |
| 8 | Cu GBRV USPP k 6³ FD | 2.33 [2.28..2.39] | 2.28 [2.24..2.31] | -2.1 % | yes | 14 |
| 8 | H₂O, 16×17×22 box | 11.11 [10.87..11.65] | 9.31 [9.12..9.43] | -16.2 % | yes | 10 |

- **Bits:** in every case the energy bits, density.bin and map count are identical between the two values.
- **Timing:** `polarized` is faster in all ten arms. The largest gains are H₂O (−24 % at 1 rank, −16 % at 8) and Si64 (−13 % / −10 %). For Cu (−2 to −4 %) the difference is within the 2–7 % spread of the runs.
- **Default:** which value becomes the default is the owner's decision; this record only reports the measurements.
