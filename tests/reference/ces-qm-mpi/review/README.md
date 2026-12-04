# CES root defaults and LAMMPS script identity review

Written by: Codex (OpenAI Codex, implementer)

PR [#170](https://github.com/chaeeundad/baandi/pull/170), issue #167.
Main baseline: `d74c1c20655701f912f960680c5bbf6ffd62ff01`.
Candidate numerical source: `7fc0ba793dacd40b81cb9605b568f472336a17d0`,
including that main. H200 CPU only, existing Rust 1.99.1, Open MPI 4.1.9a1,
LAMMPS 2025-07-22, one thread per rank, `--bind-to none`. No installs.

## Omitted-band default root regression

The original `real-control-mliap/input.toml` from the foundation experiment is
copied byte-for-byte: neither `scf.nbands` nor `ces.qm_parallel` is present.
The synthetic fixture, threshold, cell, k points, MM frame and script are identical
for all launches. No band count was inserted to make the comparison pass.
The two QM iterations verify; outer CES intentionally does not converge in two
iterations. This is a fixed-frame synthetic regression, not a material benchmark.

| Build, ranks | Main | Candidate | Energy comparison |
| --- | --- | --- | --- |
| Default build, np=4 | 5 bands, exit 0 | 5 bands, exit 0 | Both QM energies and complete final ledger exactly equal (0 Ha difference) |
| MPI feature, np=1 | 5 bands, exit 0 | 5 bands, exit 0 | Exactly equal |
| MPI feature, np=4 | Announces 5 bands; times out after 90 s, exit 124 | 5 bands, verifies, exit 0 | Main has no completed QM energy; **no np=4 numerical parity claim** |

The default build uses the MPI-enabled LAMMPS library at runtime, while QM stays
on root. The MPI-feature build additionally registers the DFT communicator.
The candidate's root-only scope prevents engine collectives from leaking into
that root-only phase. Main's MPI-feature np=4 run stops after SCF entry; this
bounded observation is separate from the script-mismatch tests below.
The candidate MPI np=4 QM energies and ledger also exactly match main MPI np=1
as a numerical root-QM control; that does not replace the unavailable main np=4
energy and is not a performance comparison.

All successful runs resolve five bands with `scf.nbands = null` in metadata.
QM energies are `-1.541116167934795 Ha` (iteration 0) and
`-1.5362201578526198 Ha` (iteration 1); the final CES ledger total is
`-1.5362201578526198 Ha`. The comparison gate was 5e-9 Ha, not relaxed.
See `root-control/comparison.json`, raw outputs, exits and launch logs.

## Pre-execution script agreement

The candidate hashes the cached script body, including a presence marker, and
allgathers its SHA-256 digest using the **runtime LAMMPS communicator**. This
covers both build configurations. The check occurs before QM output staging or
LAMMPS session creation/commands. Every rank returns the same error on mismatch.
Identical bytes in different rank-local directories are allowed. The agreed
cached bytes are the bytes executed; the script is not reread after agreement.

Real MPI tests cover np=2/4 in three lanes: default-build root, MPI-feature root,
and MPI-feature collective. Six matching-body controls exit 0; six differing-body
launches exit 1 (not timeout), every rank reports the same script identity error,
and no QM output directory is created. The TOML is identical across ranks; only
rank 1's script has an extra valid command. No unguarded script-induced hang was
claimed or required. These are single-host rank-local-directory tests, not
multi-node qualification. External files read by `include`, `read_data`, etc.
are **not** recursively hashed by this change.

A new two-rank mock test also fails before a missing UPF can be read, checks the
same error on both ranks and finalization. The existing no-script root-QM-error
mock now supplies both FIFO directions for the preflight allgather; its original
QM-failure assertions are unchanged.

## Current mock failures, not historical inference

Fresh main: **9 passed, 2 failed**, exit 101. Current candidate: **10 passed,
2 failed**, exit 101; the added script-mismatch test passes. The failures are:

- `mpi_rank1_md_callback_error_terminates_all_ranks_without_deadlock`:
  `MPI_Allreduce(i64) failed with MPI error code 1` instead of the expected
  callback collective-termination message.
- `mpi_rank1_script_dir_chdir_failure_aborts_before_lammps_init`: rank zero
  unexpectedly succeeds, failing the assertion that it must exit nonzero.

`logs/mock-comparison.json` retains both failure blocks. After normalizing only
PIDs, source line numbers and whitespace, the paired blocks are identical.
Thus these are the same observed #145 failure signatures on this candidate,
not merely two failures with the same names. They remain failures, not skips.

## Build and full regression gates

- H200 full workspace gate exit 0: 1464 passed, 0 failed, 259 ignored; build/test/fmt/clippy/production-check/production-clippy pass.
- Default CES integration: main 11 passed, candidate 12 passed (exit 0).
- Candidate MPI-feature CLI clippy: exit 0.
- Both source manifests: exit 0. Offline raw-output audit: exit 0.
- MPI-feature mocks retain the two failures described above (exit 101).

## Provenance and reproduction

`main-source.sha256` (4,063 tracked files) and `candidate-source.sha256` (4,396)
are checked against the remote source trees. `git archive` avoids AppleDouble
files. Shared Cargo artifact mtimes required special care: the initial main build
reused the previous PR binary (SHA-256 `e1ceaacc577a16eed7ed530ace77d41d694e7c6b506637b365f69ce41c52bf79`),
which still exposed `ces.qm_parallel`, absent from main. That probe is explicitly
**rejected**, retained in `rejected-main-cache/`, and excluded from all comparisons.
The scripts now touch workspace Rust source mtimes before building, without
changing bytes. Fresh main's MPI binary SHA-256 is
`c6612449bc6011edd1dc2679f61a700093d2f2a8873598089902ad7320568797`,
and its schema does not expose the candidate option. Each actual launch records
its binary digest; the analyzer checks it and the expected schema distinction.
No executable or pseudopotential file is committed.

Build/run scripts retain actual H200 commands and paths. `analyze.py` runs beside
the copied binaries on H200; `classify-mocks.py` compares the two raw test logs.
For an independent offline audit, extract `raw-qm-results.tar.gz` here and run:

```sh
python3 -I check-evidence.py .
```

Regenerate the synthetic UPF with the helper in `../integrated/generate-fixture.py`
and an existing matching libm build artifact when rerunning calculations.
`script-identity.py` requires fresh case directories; adjust the recorded toolchain
and library paths on another installation. Durations are verification observations,
not speedup measurements. No new physics formula or Lean proof claim is made.
