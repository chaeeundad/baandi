Written by: claude-dev08 (Claude Code, dev08 runner)

# PAW SCF performance on dev08 (PAW-SPEED, #144; 2026-12-02)

Timings of BAANDI's PAW SCF before (#136 `4763e007`) and after (#144 PAW-SPEED code `8031504a`, PR heads `b85ef0e7` / `1a26a184`; `f860b1c9` is bit-identical on these cases) the one-centre speed patches. All numbers are measured on dev08; `summary.json` holds every run (wall, maps, setup, verification, mean map time, energy bits, density hash, PAW sub-stage timers, binding, binary sha256) and the raw run logs.

No QE speed comparison is made here, and no "faster than QE at equal accuracy" claim: the PBE PAW one-centre offset to QE is open (ADR 0067).

## Setup

- dev08, socket 0 only (Xeon Gold 6230). `mpirun -np N --map-by pe-list=0..N-1:ordered --bind-to core`, one thread per rank, `BAANDI_PHASE_PROFILE=on` in every arm. Release mpi,mkl binaries (sha256 in `summary.json`).
- 3 runs per arm, interleaved. Socket 1 ran builds and tests during parts of the campaign; `/proc/loadavg` at each start is in the run logs.
- Inputs (`inputs/`, `<pseudo-dir>` = PSlibrary 1.0.0 PAW files, sha256 as in `../../uspp-paw/qe76-2026-12-01`):
  - `record137-*`: the #137 QE-matched inputs (threshold 1e-11 Ha), used for the 4763e007 baseline.
  - `lane-*`: `docs/performance/lanes/PAW-SPEED/inputs` (default stop; Si k 4³ there uses `kgrid` with time reversal), used for every A/B.
- No run failed (all exit 0).

## 4763e007 baseline (#137 inputs, np 8)

| case | median [min..max] (s) | maps | engine setup (s) | verification (s) | s per ordinary map |
|---|---|---|---|---|---|
| Si Γ | 125.08 [124.94..126.13] | 22 | 20.2 | 4.51 | 5.46 |
| Si k 4³ | 140.42 [140.13..143.00] | 25 | 20.3 | 4.57 | 5.42 |
| Si k 4³, Lebedev 194 | 92.68 [92.45..94.72] | 25 | 13.3 | 3.01 | 3.55 |
| MgO Γ | 354.34 [351.57..356.26] | 84 | 16.2 | 3.95 | 4.17 |
| MgO k 4³ | 231.51 [229.12..231.85] | 52 | 16.1 | 4.06 | 4.37 |

Energy and density bits are identical across the three runs of every arm. At 4763e007 the phase profile has no PAW timers (it covers about 0.06 s of the wall).

## 8031504a vs 4763e007, np 8 (lane inputs)

| case | base 4763e007 (s) | 8031504a (s) | A/A 8031504a (s) | speedup | bits base = new | maps |
|---|---|---|---|---|---|---|
| Si Γ | 92.17 [92.14..95.10] | 17.02 [16.76..17.83] | 16.96 [16.92..17.36] | 5.42× | yes | 15 |
| Si k 4³ | 126.22 [124.31..126.72] | 25.48 [25.20..26.44] | 26.76 [25.39..27.05] | 4.95× | yes | 22 |
| MgO Γ | 329.23 [328.01..333.44] | 66.31 [65.81..67.75] | 66.79 [66.04..66.97] | 4.97× | yes | 78 |
| Fe Γ | 76.04 [75.35..77.29] | 51.29 [51.18..52.15] | 52.01 [50.53..52.18] | 1.48× | yes | 32 |

## Per-patch switches (8031504a, np 8, change vs the 8031504a default)

| switch (8031504a, np 8) | Si Γ | Si k 4³ | MgO Γ | Fe Γ | bits = default |
|---|---|---|---|---|---|
| `PAW_OUTPUT_EVALUATION=full` | 17.88 s (+5.1 %) | 27.28 s (+7.1 %) | 69.53 s (+4.9 %) | 55.24 s (+7.7 %) | yes |
| `PAW_ONE_CENTRE_RANKS=root` | 32.16 s (+89.0 %) | 47.70 s (+87.2 %) | 128.07 s (+93.1 %) | 52.06 s (+1.5 %) | yes |
| `PAW_ONE_CENTRE_RANKS=replicate` | 33.22 s (+95.2 %) | 49.17 s (+93.0 %) | 131.78 s (+98.7 %) | 53.40 s (+4.1 %) | yes |
| `PAW_XC_UNPOLARIZED_C=direct` | 37.18 s (+118.4 %) | 53.74 s (+110.9 %) | 161.25 s (+143.2 %) | 51.94 s (+1.3 %) | yes |

Every switch value gives the same energy and density bits as the default. Fe Γ has one atom (nothing to distribute over ranks) and is spin-polarized (the unpolarized-correlation switch does not apply).

## Ranks (median wall, base 4763e007 → 8031504a)

| case | np 1 | np 2 | np 4 | np 8 |
|---|---|---|---|---|
| Si Γ | 88.8 → 33.5 s (2.66×) | 87.6 → 18.0 s (4.86×) | 90.9 → 17.5 s (5.19×) | 92.2 → 17.0 s (5.42×) |
| Si k 4³ | 125.2 → 54.6 s (2.29×) | 121.3 → 28.1 s (4.32×) | 122.1 → 26.1 s (4.67×) | 126.2 → 25.5 s (4.95×) |
| MgO Γ | 333.0 → 139.1 s (2.39×) | 366.5 → 80.3 s (4.56×) | 366.7 → 76.5 s (4.79×) | 329.2 → 66.3 s (4.97×) |
| Fe Γ | 80.5 → 58.5 s (1.37×) | 77.1 → 52.8 s (1.46×) | 76.9 → 52.0 s (1.48×) | 76.0 → 51.3 s (1.48×) |

At every rank count the base and new runs have identical energy and density bits. Across rank counts the energies differ in the last bits only (rounding of the reductions). The base does not speed up with ranks; the one-centre work dominated and ran effectively serially there.

## PAW sub-stages (8031504a)

Si Γ, 8031504a, np 8, rep 1 (`fine` bucket, maximum over ranks):

| stage | s | calls |
|---|---|---|
| `paw.one_centre` | 8.12 | 16 |
| `paw.one_centre_energy` | 7.40 | 16 |
| `paw.xc_call` | 12.31 | 64 |
| `paw.density` | 2.43 | 64 |
| `paw.xc_back` | 0.72 | 32 |
| `paw.hartree` | 0.06 | 64 |
| `paw.d_assembly` | 0.01 | 16 |


The timers are nested (`paw.xc_call` is inside the one-centre evaluations), so they must not be added. For the spin/FD driver (Fe) the `paw.*` keys exist but read zero: instrumentation gap, to be fixed in a follow-up.
