# PAW-SPEED records (PAW one-centre cost; H200 observations, 2026-12-02)

Branch `orch/paw-onecentre-speed`, base `4763e007` (#136 head, PAW SCF). Author:
claude-subagent (perf-optimizer role) of claude-main. All timings here are H200
observations (shared node, 2 x Xeon Platinum 8570, 48 cores visible, Open MPI
4.1.9a1, `--bind-to none`, one thread per rank, load 8-35 from other users);
acceptance timing is dev08's. Counts and bit identities are exact.

## Commits

| Step | Commit | Change |
|---|---|---|
| 1 | `1c23454c` | phase-profile slots `paw.one_centre` / `paw.one_centre_energy` (atom evaluations, seconds) |
| 2 | `1a56356f` | `PawOneCenter::evaluate_energy`, used at rho_out (energy-only) |
| 1b | `b52b7a96` | sub-stage clocks (Hartree, density assembly, xcx call, XC back-projection, D assembly), sum over ranks, spin/FD CLI phase profile |
| 2b | `30d131dd` | `PAW_OUTPUT_EVALUATION=energy|full`, real-UPF fixed-rho gate, SCF A/B test, Lean L4 (f), Hartree-only start-up curvature |
| 3 | `f77aa2d7` | `PAW_ONE_CENTRE_RANKS=distribute|root|replicate`, `gather_records` (one evaluation per atom across ranks, exact-copy gather, failure propagation) |
| 4 | `8031504a` | `PAW_XC_UNPOLARIZED_C=polarized|direct` (unpolarized PBE correlation through the library's equal-channel polarized path) |

## Inputs

`inputs/`: Si diamond Gamma and 4x4x4 (time reversal, 36 k), Fe bcc Gamma collinear
FD, MgO rocksalt Gamma; PSlibrary 1.0.0 PAW files (`<pslib>`, not committed):
Si.pbe-n-kjpaw_psl.1.0.0.UPF `8f630aad...d39e`, Fe.pbe-spn-kjpaw_psl.1.0.0.UPF
`a8c4ca19...279a`, Mg.pbe-spnl-kjpaw_psl.1.0.0.UPF `c6420b82...810a`,
O.pbe-n-kjpaw_psl.1.0.0.UPF `6d4f573d...ccc0` (Mg/O downloaded from
pseudopotentials.quantum-espresso.org, SHA-256 equal to the #137 summary). Lebedev 302,
standard stop rule, verification on.

## Scripts and raw data

`scripts/run2.sh` (one case, `BAANDI_PHASE_PROFILE=on`), `scripts/campaign.sh`
(list of runs), `scripts/summary2.py` (per run: wall, start-up, SCF phase from
progress.jsonl, maps, PAW stage seconds max/sum and calls, energy bits,
density sha, eigenvalue hash), `scripts/stats.py` (median [min-max] per arm).
`scripts/zz_scratch_*.rs`, `scratch_dump.py`: server-only xcx micro-benchmarks
(never part of the build). `raw/*.txt`: per-run summaries and run logs.

## Findings

1. One atom evaluation (Si, 837 radial x 302 angular points, PBE, unpolarized)
   costs 0.77 s; the xcx call is 0.72 s of it (two kinds). Hartree 2 ms,
   density + gradient assembly 47 ms, XC back-projection 15 ms, D assembly
   below 1 ms. Energy-only at rho_out therefore saves 2-5 % of the SCF phase.
2. 52 s of the 107 s Si Gamma run was the start-up metric curvature: 18 full
   evaluations at unit occupancies (xcx about 1.4 s each). Hartree-only
   (`hartree_energies`) brings start-up from 54.8 s to 2.6 s, bit-identical.
3. Every MPI rank evaluated every atom; distribution by atom halves the Si
   wall at 2+ ranks (2 atoms); root-only evaluation keeps the wall and saves
   CPU.
4. xcx 0.3.1 unpolarized PBE correlation: 1.83 us/point for one-centre
   densities in roughly 0.1 <= n < 10 bohr^-3 (window depends on sigma),
   0.36 us/point elsewhere; the polarized path 0.42-0.45 us/point everywhere.
   With flush-to-zero/denormals-are-zero set (MXCSR, scratch only) the
   unpolarized path is 0.356 us/point in every window: the slowdown is
   subnormal intermediates (microcode assists) in the 2-component dual-number
   evaluation of the unpolarized path (`Gga::eval_unpol`, `energy_unpol`).
   Equal-channel polarized evaluation gives bit-identical exc, v_rho =
   (v_up + v_down)/2 and v_sigma = (v_uu + v_ud + v_dd)/4 on all 252774 AE and
   252774 PS points of the Si one-centre grid. Batching AE and PS into one
   call: no gain (0.272-0.278 s separate vs 0.285-0.289 s batched).

Tables per patch: see the ledger section `PAW-SPEED` in
[../../attempts-ledger.md](../../attempts-ledger.md).

## Summary tables

`raw/p1-stats.txt` (patch 1 A/B), `raw/p2-stats.txt` (patch 2 modes x ranks x
pools), `raw/p4-stats.txt` (patch 4 A/B and the combined 8-rank runs),
`raw/before-summary.txt` (commit-1 binary, single runs), `raw/gates.txt`
(fmt/clippy/test/Lean lines of every gate run), `raw/binaries.txt` (sha256).
Eigenvalue hashes of 8-rank runs can differ between repetitions only because
the stdout lines of 8 ranks interleave; energy bits and density sha are the
identity evidence there.
