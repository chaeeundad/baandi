# CES QM MPI: communicator/lifecycle foundation

Written by: Codex (OpenAI Codex, implementer)

Latest root-default/script-identity follow-up: [review report](review/README.md).

Current main-integrated source/results: [integrated report](integrated/README.md).

Historical foundation report. The subsequent opt-in collective QM implementation
and its validation are documented in [collective/README.md](collective/README.md).

Issue [#167](https://github.com/chaeeundad/baandi/issues/167). Numerical source
`c64f3d76d53649a87afe2b85b047b90a258c8dcb`, main baseline
`a15b733d1a4450e7e002818ae64a9ea7a0c80a4a`. This increment preserves the
rank-zero QM control when the CLI itself is compiled with MPI. It does **not**
implement collective QM. The feature milestone remains active.

The engine communicator is removed only during the root-only QM closure and
restored by RAII, including nested scopes, errors and unwind. CLI rank metadata
is scoped to serial for the same closure. MPI finalization happens after engine
communicator teardown: the CLI universe finalizes if it owns initialization,
then the runtime LAMMPS adapter checks whether finalization is still needed.

## Environment and evidence

All Rust and MPI execution below ran on the owner-authorized H200 host, using
CPU only, existing Rust 1.99.1 and existing Open MPI 4.1.9a1. Sources/logs are
under `/home/work/test/cq167`, short scratch under `/home/work/test/t167`.
`check.sh`, `full.sh`, and `baseline.sh` record the commands/environment. No
packages were installed. Shared-host timings are not performance measurements.

- `logs/scope.log`: three simulated ranks; exact communicator Arc restoration
  after nested calls, returned error and caught panic, then a successful sum.
- `logs/ces-default.log`: default-build CES integration tests.
- `logs/ces-mpi.log`: MPI-build CES integration tests. Two failures are retained,
  not skipped or converted to passes; compare the main baseline below.
- `logs/fmt.log`, `logs/clippy.log`: formatting and MPI-feature lint gates.
- `.exit` files contain the original exit codes.

## Full workspace gate

`logs/full.log` / `full.exit`: `bash scripts/check.sh full` exits 0. Build,
format, clippy, production-only check and production-only clippy all pass.
178 test binaries: **1448 passed, 0 failed, 256 ignored**. The ignored cases
were not exercised. Total gate wall was 1659 s, with two test-binary workers;
this is a shared-host verification duration, not a performance result.

## Baseline-build provenance

The first baseline invocation reused the candidate binary because archive
source mtimes predated the shared Cargo target. Its binary SHA-256 was identical
to the candidate (`e539b39d68300f01dbf913e61071a72767ff728dc04659d86fa34d47c54adca1`).
`baseline-cache-reuse.log` and `.exit` retain that rejected attempt; it is **not**
main-baseline evidence. `baseline.sh` now touches the three changed source files
after extracting main to force their recompilation without changing bytes.
The rebuilt main binary has digest
`931af44bf34b0cc7985d67f24cc5be8c2ef3fc072857e44667863fabca9b4c2d`.
`baseline-mpi.log` shows recompilation of dft-engine and dft-cli and the same two
failures (exit 101): `mpi_rank1_md_callback_error_terminates_all_ranks_without_deadlock`
and `mpi_rank1_script_dir_chdir_failure_aborts_before_lammps_init`. The first
reports `MPI_Allreduce(i64)` error 1; the second unexpectedly exits zero on root.
The three source digests in `baseline-sources.sha256` were checked against
`git show a15b733d:<path>`. These are main-common #145 failures, not a green MPI
mock gate. No broader MPI test-suite or new collective-QM qualification follows.

## Real MPI root-only control

`real-control-mliap/` contains actual np=1/2/4 results from the existing
`lammps-mliap/build/liblammps.so` (LAMMPS 2025-07-22). Both BAANDI and LAMMPS
resolve `/opt/hpcx/ompi/lib/libmpi.so.40`; `/usr/local/mpi` resolves to the same
Open MPI installation. CPU binding is disabled because this container rejected
Open MPI's core-binding bitmap. This is functional evidence only.

The synthetic He Gaussian-ion fixture comes from
`crates/dft-cli/tests/common/mod.rs::gaussian_with(2.0, 0.95, false, 161)` via
`ces_cli` (element renamed He). It is not a physical pseudopotential/reference;
no UPF file is committed. `hashes.txt` records the actual binary, fixture and
input digests. The two fixed H-type MM sites have opposite nonzero charges;
induction and DFT-CES2 Pauli terms are enabled. Two CES iterations exercise the
second QM solve with nonzero MM embedding. The outer loop is deliberately not
converged; each QM fixed-point verification passes. No relaxation or live MD
trajectory, independent physics oracle or speedup is claimed.

All three launches exit 0. The complete final energy ledger is bit-identical
(maximum absolute difference 0 Ha), and all four recorded grid digests match in
both iterations. See `real-control-mliap/comparison.json` and original
`out{1,2,4}/results.json`. QM still executes only on rank zero.

Initial unsuccessful probes are retained: `real-control/` exits 131 before
application start because core binding is disallowed. `real-control-unbound/`
exits 1 because the first candidate `lammps-mpi/build_mliap/liblammps.so` reports
a serial build, despite its directory name. No fallback was introduced into the
application; the subsequent test explicitly names the verified MPI library.
The Open MPI launcher also emits PMIX dstore permission warnings at shutdown;
these are visible in raw logs, including successful launches.

## Real MPI failure boundary

`real-failure.sh` places a regular file where rank zero must create its first
QM output directory. With np=2 and np=4 every rank reports its error and both
launches exit 1 within the 30-second bound (not timeout 124). The tagged
`fail2.log` / `fail4.log` retain root's filesystem error and every non-root's
synchronized QM failure. This tests the root-only preparation boundary, not
future collective-QM non-root failure handling.

## Remaining work

Collective QM entry needs synchronized input preparation and error handling,
identical embedding data on all participating ranks, canonical output ownership,
and an explicit supported-route/runtime-compatibility policy. Existing MPI mock
failures (#145), broader CLI liveness (#165), and mixed-basis intra-k work (#161)
are distinct. This first increment does not qualify spin/FD, PAW/USPP, relaxation,
mixed-basis MPI or MPI session reuse. There is no new physical formulation or
Lean verification claim.
