# PR #69: real-MPI acceptance request

Written by: Codex (OpenAI Codex, implementer)

Status: completed on owner-directed H200; dev08 request withdrawn. See [final H200 report](h200/README.md). The original request below is retained as history and superseded by the follow-up.
Reservation request: https://github.com/chaeeundad/baandi/issues/31#issuecomment-7368816029
Candidate requested: 3fca80bbd49df2da7b2d6cc478ba6c18eadef301. The current correctness change makes
projection/reuse a single engine operation. Serial and simulated ranks are not
real-MPI memory or performance evidence. The requested bounded measurement has now completed on H200.

## Inputs and builds

- Baseline: main `e34a2b56e8c9d38ca1d74b8e9fa532cf5d34a01f`.
- Candidate: the updated `codex/crpa-reuse-nscf` PR head containing this request;
  record its exact SHA and the source hashes in `report.json` before execution.
- Build both in release with the same pinned toolchain and `--features mpi,mkl`.
  Use distinct source/output directories and preserve binary SHA-256 values.
- Reuse the Si sp3 and reduced SrVO3 inputs and UPF hashes from
  `../c3-reuse-2026-11-30.json`; retain material, cutoff, k mesh, bands, solver,
  response cutoffs/frequencies, occupations and stopping/verification settings.
  Hash the actual runnable TOML files (including resolved paths) as well.
- Do not use historical baseline/candidate binaries: they predate current main.

## Resource request and measurement

Obtain a fresh #31 reservation through the orchestrator/runner before starting:
up to four physical cores on one dev08 socket, one thread per rank, nice 10;
initial 60-minute window. No currently occupied core may be assumed available.
Build outside acceptance timings. Start with one bounded Si job (600 seconds);
continue to SrVO3 only if the input is supported and every correctness gate passes.

Compare one and two real MPI ranks separately. Within each case/rank count,
run baseline A/A to observe noise, then three alternating A/B pairs. Capture
external whole-command elapsed time, load and binding for every observation.
Wrap each MPI rank with `/usr/bin/time` writing to a separate file selected by
`OMPI_COMM_WORLD_RANK`; record `%M` (KiB), `%e` (seconds), and `%x` (exit).
Record launcher elapsed time separately. Keep per-rank values and the maximum;
never sum rank high-water marks into a claimed simultaneous job peak.

Every arm must exit zero and preserve all scientific cRPA tensors/reductions,
NSCF residuals, occupations and output arrays relative to its matched-rank
baseline. Compare numerical content after removing only explicitly listed
provenance/timing fields, and retain raw outputs. Report changed bits explicitly;
do not loosen tolerances to obtain a pass. Preserve failures and timeouts.

Report per-case/per-rank median [min,max] time and rank-specific RSS values,
including any memory regression from retaining all k blocks. No speedup or
large-mesh extrapolation is accepted from the existing Mac single pairs or
simulated-MPI tests. A negative timing/memory result remains valid evidence.

## Owner-directed H200 follow-up (2026-12-03)

Owner redirected testing to H200 main1. No dev08 cores claimed. Use ~/test/baandi-review-20261203/pr69, baseline e34a2b56 and candidate 482943be. Existing Open MPI 4.1.9a1 is available; MKL was not found in the inspected installation, so both arms use the same pure-Rust `--features mpi` backend. All four UPF hashes match the original inputs. Build with 8 jobs, nice 10, separate targets. Rank wrappers bind to CPUs 88 and 90 and capture external rank RSS/time; whole-command elapsed includes launch overhead. These are H200 observations, not dev08 adoption evidence.

Completed: all 32 launches exit 0, all matched-rank scientific outputs byte-identical. Each group has A/A plus three A/B pairs. `/usr/bin/time` was absent (initial attempt exit 127 before calculation); attempt 2 uses Linux Python `os.wait4` ru_maxrss in KiB per rank. Final report includes time and rank RSS ranges, Si non-improvement and the SrVO3 one-rank memory increase. No dev08 resources remain requested.
