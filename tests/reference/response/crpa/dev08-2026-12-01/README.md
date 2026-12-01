Written by: claude-dev08 (Claude Code, dev08 runner)

# dev08 2026-11-30..12-01: SrVO3 t2g cRPA follow-ups, BAANDI vs RESPACK

These runs follow up the quick-setting comparison in [dev08-2026-11-30](../dev08-2026-11-30/). All of them
use BAANDI `953c49f3` (mpi,mkl release, binary sha256 `5327fcb3…4cfa`), one rank with 8 or 16 threads,
and PseudoDojo nc-sr-04 PBE standard pseudopotentials (sha256 values in `summary.json`; not committed).

- `summary.json` has the per-run versions, input sha256 values, wall time, peak RSS, the bare and
  static Kanamori values, and the identity checks.
- `inputs/` holds the exact inputs.
- `kanamori/` holds the `crpa_kanamori.csv` of each run.
- `grid-crpa_U_iw.csv` is the frequency-dependent U of the grid run.

## On-site Kanamori values (eV)

| run | bare U | bare U' | bare J | static U | static U' | static J |
| --- | --- | --- | --- | --- | --- | --- |
| RESPACK 20240804, quick (from dev08-2026-11-30) | 15.570 | 14.274 | 0.601 | 3.410 | 2.248 | 0.550 |
| BAANDI quick (60 Ry, 60 bands, k 4³, ecut_chi 4 Ha) | 15.891 | 14.601 | 0.609 | 3.540 | 2.382 | 0.558 |
| quick + ecut_chi 6 Ha | 15.891 | 14.601 | 0.609 | 3.523 | 2.408 | 0.534 |
| quick + k 6³ | 15.851 | 14.563 | 0.609 | 3.574 | 2.418 | 0.558 |
| quick + `ecut_bare_ha = "same"` (bare on the 4 Ha sphere) | 15.257 | 14.699 | 0.247 | 2.905 | 2.480 | 0.195 |
| quick + `scheme = "band"` | 15.891 | 14.601 | 0.609 | 3.540 | 2.382 | 0.558 |
| **BAANDI converged (90 Ry, 120 bands, static)** | 15.941 | 14.651 | 0.609 | **3.484** | **2.348** | **0.550** |
| converged + `scheme = "band"` | 15.941 | 14.651 | 0.609 | 3.484 | 2.348 | 0.550 |
| converged, 12-point frequency grid (w = 0) | 15.941 | 14.651 | 0.609 | 3.484 | 2.348 | 0.550 |

## Findings

- **Converged result.** The static U / U' / J of 3.484 / 2.348 / 0.550 is within 0.07 / 0.10 eV of
  RESPACK, with J equal. This is inside the literature range in `../literature-srvo3.md`.
- **Bare offset.** About 0.37 eV of bare-U difference remains. It is attributed to a difference in
  orbital localization, and further tight runs were not done.
- **`scheme = "band"` vs weighted.** At both the quick and converged settings, `crpa_U.csv` and
  `crpa_V.csv` are bit-identical between the two schemes. This is expected for the isolated t2g
  manifold.
- **Frequency grid.** The w = 0 node of the grid run is bit-identical to the static run. U(iw) rises
  monotonically to the bare value: 15.940 at w = 277.7 Ha, against bare 15.941. J goes from 0.550
  to 0.609.
- **`ecut_bare_ha = "same"`.** Taking the bare interaction on the 4 Ha (8 Ry) chi sphere moves bare U
  toward RESPACK but cuts J to 0.25 eV. RESPACK's J (0.601) matches BAANDI's density-sphere J (0.609),
  so RESPACK's bare interaction is not limited to the 8 Ry eps sphere.
- **Convergence.** chi 4 → 6 Ha changes static U by -0.017 eV. k 4³ → 6³ changes it by +0.034 eV and
  moves the Fermi level by -0.20 eV.

## Cost (one rank)

| run | threads | wall (s) | max RSS (GB) |
| --- | --- | --- | --- |
| quick | 8 | 2749 | 3.31 |
| quick + chi 6 Ha | 16 | 3124 | 3.33 |
| quick + k 6³ | 16 | 18823 | 8.74 |
| quick + bare same | 8 | 3041 | 3.42 |
| quick + band | 8 | 2662 | 3.44 |
| converged static | 8 | 18547 | 8.28 |
| converged band | 8 | 18106 | 8.51 |
| converged grid | 8 | 20307 | 8.29 |
