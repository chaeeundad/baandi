# NC-XC records (plane-wave unpolarized PBE correlation cost; H200 observations, 2026-12-02)

Branch `orch/nc-xc-unpol`, base `63d53caf` (main). Author: claude-subagent
(perf-optimizer role) of claude-main. All timings are H200 observations (shared
node, 2 x Xeon Platinum 8570, 48 cores visible, Open MPI 4.1.9a1,
`--bind-to none`, one thread per rank, load 21-63 from other users during the
A/B); acceptance timing is dev08's. Counts and bit identities are exact.

Question: the PAW one-centre XC paid a large xcx 0.3.1 unpolarized-GGA penalty
(ledger PS4). Does the plane-wave XC of norm-conserving and ultrasoft runs pay it
too, and is it worth routing through the equal-channel polarized path?

## Cases (`inputs/`)

PBE, standard stop rule, verification on (defaults). Pseudopotentials are not
committed; SHA-256 of the files used:

| Case | Cell | Atoms / k | Pseudopotential | Character |
|---|---|---|---|---|
| `si64` | cubic 20.52 Bohr | 64, Gamma | PseudoDojo NC-SR 0.4 PBE standard `Si.upf` `39822757...5282` (NLCC) | insulator, valence only |
| `mgo8` | cubic 7.96 Bohr | 8, 2x2x2 | Dojo `Mg.upf` `15cdd938...be14` (2s2p semicore), `O.upf` `2a543889...fb11` (NLCC) | ionic, semicore |
| `cu1` | fcc primitive (skewed) | 1, 6x6x6 shifted, FD 0.2 eV | Dojo `Cu.upf` `0b53f225...9919` (19 e, NLCC) | transition metal, semicore |
| `cu1us` | same | same | GBRV 1.2 `cu_pbe_v1.2.uspp.F.UPF` `9dede247...b004` (USPP), 40/200 Ry | ultrasoft |
| `h2o` | elongated vacuum box 16 x 17 x 22 Bohr | 3, Gamma | Dojo `O.upf`, `H.upf` `38add5ec...dd7d` | molecule in vacuum |

PseudoDojo archive `nc-sr-04_pbe_standard_upf.tgz` SHA-256 `603d7f07...1067`
(downloaded to the server only).

## Scripts and raw data

- `scripts/ncxc-probe.patch`: scratch probe (never committed to the source tree;
  applied to a server clone of `63d53caf` only). `NCXC_PROBE=time` times the
  exchange and correlation library calls of every unpolarized PBE evaluation;
  `NCXC_PROBE=full` additionally times the correlation per density decade and
  compares the unpolarized and equal-channel polarized outputs bit by bit
  (exc, v_rho, v_sigma) for correlation and exchange on every grid point.
- `scripts/run.sh` (one case per line, `<name><np>`), `scripts/campaigns.sh`,
  `scripts/xcsum.py` (probe summary), `scripts/absum.py` (A/B: median [min-max],
  maps, energy, density sha, eigenvalue/energy hash).
- `raw/step1-summary.txt`, `raw/step1-runlogs.txt`, `raw/ab-summary.txt`,
  `raw/ab-runlogs.txt`, `raw/binaries.txt` (bin-probe `6caf60aa...`, bin-impl
  `b2c74db0...` = `63d53caf` + the NC-XC patch before `cargo fmt`, which changed
  whitespace only).

## Step 1: share and per-point cost (bin-probe, `NCXC_PROBE=time`, one run each)

Share = time in the xcx calls on the slowest rank / process wall (start to end).

| Case | Ranks | Wall s | XC calls per rank | x s | c s | share x+c | share c | c ns/point | x ns/point |
|---|---|---|---|---|---|---|---|---|---|
| h2o | 1 | 37.35 | 13 | 1.47 | 13.43 | 39.9 % | 36.0 % | 861 | 94 |
| si64 | 1 | 57.10 | 19 | 0.88 | 8.82 | 17.0 % | 15.4 % | 1243 | 124 |
| mgo8 | 1 | 18.32 | 14 | 0.16 | 1.58 | 9.5 % | 8.6 % | 1236 | 123 |
| cu1 | 1 | 14.89 | 25 | 0.06 | 0.61 | 4.5 % | 4.1 % | 1231 | 122 |
| cu1us | 1 | 11.67 | 31 | 0.05 | 0.53 | 5.0 % | 4.5 % | 1232 | 126 |
| h2o | 8 | 7.82 | 13 | 0.20 | 1.93 | 27.2 % | 24.7 % | 848 | 90 |
| si64 | 8 | 8.05 | 17 | 0.10 | 0.97 | 13.3 % | 12.1 % | 1230 | 122 |
| mgo8 | 8 | 3.29 | 14 | 0.02 | 0.21 | 7.1 % | 6.4 % | 1236 | 122 |
| cu1 | 8 | 2.81 | 24 | 0.01 | 0.09 | 3.5 % | 3.2 % | 1278 | 129 |
| cu1us | 8 | 2.59 | 31 | 0.01 | 0.07 | 2.8 % | 2.6 % | 1249 | 124 |

The distributed path already splits the points over the ranks (slabs), so the
share stays similar at 8 ranks.

Density distribution (`NCXC_PROBE=full`, one rank, all points of all calls;
fraction of points, unpolarized / polarized-equal correlation ns per point):

- si64: 1e-3: 21.1 % 1322/444; 1e-2: 75.4 % 980/466; 1e-1: 3.4 % 1724/435.
- mgo8: 1e-2: 79.9 % 908/462; 1e-1: 17.4 % 1368/448; 1e0: 2.7 % 941/454.
- cu1 (NC): 1e-2: 78.0 % 1524/443; 1e-1: 15.9 % 969/464; 1e0: 6.0 % 941/451.
- cu1us: 1e-2: 77.9 %; 1e-1: 17.2 %; 1e0: 4.8 %; all bins 902-946 / 441-464.
- h2o: 28.8 % screened zeros; 1e-10 .. 1e0 all 872-1807 / 411-471.

Unlike the PAW one-centre grids (PS4: a slow window 0.1 <= n < 10 and 0.36
us/point elsewhere), every nonzero plane-wave density point here is in the slow
regime of the unpolarized correlation (0.87-1.8 us/point), from vacuum tails
(1e-10) to semicore densities (10): the subnormal intermediates depend on the
combination of n and sigma, and plane-wave valence grids sit in it everywhere.
The equal-channel polarized correlation costs 0.41-0.47 us/point (0.62 in a
handful of 1e-3 points of MgO).

Bit identity (full mode, every point of every evaluation):

| Case | Points | C: differing exc / v_rho / v_sigma | X polarized-equal: differing exc / v_rho / v_sigma, max rel exc |
|---|---|---|---|
| si64 | 7,091,712 | 0 / 0 / 0 | 765,561 / 2,949,704 / 726,928, 6.6e-16 |
| mgo8 | 1,275,750 | 0 / 0 / 0 | 141,298 / 529,754 / 135,429, 6.4e-16 |
| cu1 | 492,075 | 0 / 0 / 0 | 48,874 / 190,898 / 46,599, 6.6e-16 |
| cu1us | 428,544 | 0 / 0 / 0 | 44,019 / 167,834 / 41,779, 5.9e-16 |
| h2o | 15,600,000 | 0 / 0 / 0 | 1,184,427 / 4,361,057 / 1,171,720, 6.0e-16 |

Exchange stays on the unpolarized path: it is already fast there (89-129 ns per
point; polarized-equal 225-277) and not bit-identical through the polarized path.

## Step 2: `NC_XC_UNPOLARIZED_C=polarized|direct` (bin-impl, 3 runs per arm, arms interleaved)

Median [min-max] wall seconds (start to end); maps, energy bits, density.bin
SHA-256 and the eigenvalue/energy record hash identical in all six runs of each
case (both arms).

| Case | Ranks | direct | polarized | ratio | maps | E (Ha) |
|---|---|---|---|---|---|---|
| h2o | 1 | 37.15 [36.73-37.21] | 28.92 [28.70-28.98] | 0.778 | 11 | -17.716798126567951 |
| si64 | 1 | 57.23 [55.68-58.26] | 51.36 [50.44-52.36] | 0.897 | 16 | -270.542337142612837 |
| mgo8 | 1 | 18.34 [18.20-18.59] | 17.32 [17.20-17.72] | 0.944 | 12 | -304.201140060594639 |
| cu1 | 1 | 15.51 [15.33-15.61] | 14.99 [14.55-15.05] | 0.966 | 12 | F -189.60741531691247 |
| cu1us | 1 | 11.87 [11.56-11.99] | 11.52 [11.40-11.63] | 0.971 | 15 | F -201.89180361553105 |
| h2o | 8 | 8.69 [8.52-8.82] | 6.50 [6.38-7.19] | 0.748 | 11 | -17.716798126570751 |
| si64 | 8 | 8.33 [8.30-8.70] | 8.50 [7.66-9.03] | 1.021 (noise) | 15 | -270.542337142580095 |
| mgo8 | 8 | 3.15 [2.99-3.36] | 3.09 [2.85-3.34] | 0.979 | 12 | -304.201140060591797 |
| cu1 | 8 | 2.96 [2.74-3.00] | 2.92 [2.84-3.21] | 0.987 | 12 | F -189.60741531691289 |
| cu1us | 8 | 2.55 [2.40-2.64] | 2.54 [2.36-2.63] | 0.993 | 15 | F -201.89180361552874 |

The si64 8-rank pair is inside run-to-run noise on a node whose load rose to 63
during the campaign (expected saving about 0.5 s of 8.3 s from the step-1
correlation time); dev08 decides.

## Tests (H200, release)

- `cargo test --release -p dft-physics --test all nc_xc_c_path`:
  `nc_pbe_c_polarized_path_is_bit_identical` (cubic, skewed, elongated slab with
  vacuum; densities 1e-14 .. several hundred Bohr^-3; screening off/on):
  potential, energy, potential integral, stress metric and the
  `evaluate_for_derivatives` result and metric bit-identical. PASS.
- `cargo test --release -p dft-physics --test vacuum_distributed`:
  `distributed_pbe_c_polarized_path_is_bit_identical` (skewed slab cell, 1/3/8
  simulated ranks, screening off/on): owned potential and local energy
  bit-identical. PASS.
- `CHECK_NICE=0 scripts/check.sh fast dft-physics dft-numerics dft-cli` on H200
  (tree identical to commit `8a1547cf`, diff SHA-256 checked): build, test, fmt,
  clippy, production-check, production-clippy PASS, exit 0 (`raw/gates.txt`).
