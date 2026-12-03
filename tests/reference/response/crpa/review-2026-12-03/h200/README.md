# PR #69 H200 real-MPI observations

Written by: Codex (OpenAI Codex, implementer)

All 32 launches exited zero. All emitted scientific cRPA JSON/CSV files (five for Si, four for SrVO3) are byte-identical to the first baseline within each case/rank group, with no fields excluded. This covers the emitted tensors, residuals and other recorded quantities; it does not claim cross-rank bit identity or equality of internal arrays not emitted by the CLI.

Baseline: `e34a2b56e8c9d38ca1d74b8e9fa532cf5d34a01f`. Candidate: `482943bead9a5b14b9909b8081e017b3c059ae26`. Both release builds passed with Rust 1.99.1 and `--features mpi`, Open MPI 4.1.9a1. MKL was unavailable in the inspected installation. This is CPU work on H200 host main1, not GPU execution or dev08/MKL adoption evidence.

Protocol: Si sp3 and reduced SrVO3, each at one and two MPI ranks, one thread per rank, nice 10, pinned to physical CPUs 88/90. Each group has baseline A/A followed by three alternating baseline/candidate pairs. The tables exclude A/A; its values are retained in summary.json. Launcher wall time includes startup. Shared-host load is recorded for each run; the node was not exclusive. No general speedup or large-mesh extrapolation is justified.

| Case | Ranks | Baseline seconds median [min, max] | Candidate seconds median [min, max] | Median change |
|---|---:|---:|---:|---:|
| si | 1 | 13.717 [13.178, 13.762] | 14.128 [13.673, 14.226] | +2.99% |
| si | 2 | 13.193 [13.175, 13.727] | 13.541 [13.423, 14.068] | +2.64% |
| srvo3 | 1 | 235.172 [235.119, 239.153] | 175.828 [175.529, 177.481] | -25.23% |
| srvo3 | 2 | 219.734 [219.124, 220.972] | 158.387 [157.792, 159.065] | -27.92% |

SrVO3 improves by 25.23% / 27.92% in the one/two-rank observations. Si shows no speed improvement (+2.99% / +2.64% median wall). These are separate matched-rank comparisons.

Per-rank peak RSS is Linux `os.wait4` `ru_maxrss` in KiB, measured for each rank child. High-water marks are never summed into a simultaneous job peak. Each cell below is median [min, max] over three runs.

| Case | Ranks | Rank | Baseline KiB | Candidate KiB | Median delta KiB |
|---|---:|---:|---:|---:|---:|
| si | 1 | 0 | 668484 [666748, 668544] | 667052 [667020, 667212] | -1432 |
| si | 2 | 0 | 1238044 [1237816, 1239252] | 1237032 [1236968, 1237712] | -1012 |
| si | 2 | 1 | 1235320 [1233732, 1235760] | 1233348 [1232276, 1233504] | -1972 |
| srvo3 | 1 | 0 | 1470848 [1469560, 1474756] | 1474236 [1469372, 1478384] | +3388 |
| srvo3 | 2 | 0 | 1805392 [1793968, 1806304] | 1795336 [1791244, 1796508] | -10056 |
| srvo3 | 2 | 1 | 1793084 [1792404, 1806064] | 1783448 [1783236, 1783480] | -9636 |

The retained bands do not establish a universal memory saving: SrVO3 one-rank median RSS increases by 3388 KiB (3.31 MiB); two-rank medians fall by 10056 / 9636 KiB. The measured ranges overlap in several cases and allocator/shared-host variation remains.

## Reproduction and evidence

- [summary.json](summary.json): unrounded aggregation; regenerate with `python3 analyze.py evidence/measurements-attempt2.json`.
- [manifest.json](evidence/manifest.json): exact input, UPF and binary SHA-256, tool versions, remote raw-results root. UPF files and binaries are not committed.
- [measurements-attempt2.json](evidence/measurements-attempt2.json) and [runs.csv](evidence/runs.csv): all commands, load, elapsed times, 48 rank measurements and every scientific output hash.
- `evidence/runs/`: every rank metric and run log. `evidence/scientific/`: one exact scientific output set per case/rank. Complete outputs and progress logs remain under `/home/work/test/baandi-review-20261203/pr69/runs-attempt2`.
- `evidence/build.sh`, `measure-attempt2.py`, `rank.sh`, `rank_time.py` and input TOMLs preserve execution. Reproduction needs matching UPFs and toolchain and an available CPU allocation; paths/binding must be adapted for a new host.
- `evidence/logs/` records both successful builds and the early launcher failure before transfer completed. `evidence/attempt1/` preserves exit 127 because `/usr/bin/time` was absent; this occurred before calculation. Attempt 2 uses Python wait4, without installing system packages.
- The local CLI live-process recheck passed outside the sandbox with the same prebuilt executable; see [parent report](../report.json). The original aggregate gate exit 1 remains historical, not relabeled as a fresh full-suite pass.

## Post-measurement main integration

Main `841b22aa` was merged as `f1ecfdb7` after the measurements. The only conflicts were concurrent additions to the performance ledger/backlog; both were retained. The four cRPA implementation and regression source files are unchanged. On H200, release response tests (7 passed), the private-API doctest (1 passed), and the CLI MPI release check all exit 0; commands and raw logs are in `integration-check-attempt2.sh` and `integration-logs-attempt2/`. The initial engine-test commands incorrectly specified the CLI-only `mpi` feature and exited 101 before compilation; `integration-logs/` preserves this invocation failure and its successful CLI check. Performance numbers above remain attached to candidate `482943be`, not this newer integration. No fresh full-suite pass is claimed.
