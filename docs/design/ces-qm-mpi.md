Written by: Codex (OpenAI Codex, implementer)
Owner: Codex for the implementation branch; repository owner for merge/adoption

## Problem and objective

`baandi ces` currently distributes LAMMPS MD but performs QM SCF/relax only on rank 0, then broadcasts QM density/potential/coordinates. The owner requests that the QM DFT phase also use MPI. Baseline inspected: main a15b733d (2026-12-03).

This is CES orchestration of the existing distributed DFT engine, not a new eigensolver and not a claim that all QM routes already scale. Pure-PW MPI is the initial target. PW+AO intra-k MPI remains #161; CES integration must accurately report/reject unqualified routes rather than label replicated work as distributed QM.

## Implementation stages

1. **Communicator and lifetime boundary (first increment).** Audit the CLI's compile-time Open MPI universe/engine communicator against runtime-loaded liblammps MPI. Preserve a reliable rank-0 QM control: scope its engine communicator and CLI rank metadata to serial and restore them on every return. Establish one MPI finalization owner; do not finalize while communicators or launch reporting can still use MPI. Link and reproduce existing CES `--features mpi` failures (#145), without treating mock tests as real MPI evidence.
2. **Collective QM SCF entry.** Add an explicit, provenance-recorded execution policy for CES QM. Stage input/output on root, agree on readiness/errors before collective calls, then have every participating rank enter the same existing distributed DFT solve with identical in-memory MM embedding grids. Capture/reduce QM exchange data collectively before peers enter MD. Keep canonical output root-only; do not let non-root early returns or file failures strand peers in collectives. Require compatible Open MPI runtime identity for DFT and LAMMPS; fail before entering mismatched communicators.
3. **Validation and extension.** Qualify fixed-geometry, NC/pure-PW ground-state SCF first on supported CES inputs. Preserve the current root-only control and fresh LAMMPS sessions. QM relaxation, spin/FD, PAW/USPP, mixed basis, subcommunicator layouts, multi-node scaling, and MPI session reuse require their own supported-route evidence; never silently fall back or imply qualification from another lane.

## Correctness and failure gates

- Same physical input, cell/grid, UPF hashes, bands, occupations, tolerances, embedding electrostatic/induction/Pauli terms and energy accounting in each comparison.
- `np=1`: root-only control identity. Fixed rank count: reproducible results. `np=2,4`: existing strict/standard accuracy contracts (1e-10 / 5e-9 Ha); independently record density/potential/forces where qualified, residuals, convergence and the complete CES energy ledger. Do not loosen thresholds to make MPI pass, or assert cross-rank bit identity for chaotic live MD.
- A fixed MM frame before short live MD; include a nonzero MM density and Pauli grid so a bare-vacuum solve cannot masquerade as embedding qualification.
- Bounded real MPI failure injection at root input/output, non-root preparation and QM failure boundaries; all ranks terminate nonzero without hangs, duplicate writes, orphan processes or double MPI finalization.
- Exercise both default and `--features mpi` builds. Track #145 and #165 as existing baseline failures and separate new regressions from main-common failures.
- No new physics formula is planned. If derivations/operator assumptions change, add the required Lean mapping and verification; communication/control-flow tests do not replace numerical gates.

## Performance and execution

Use owner-authorized H200, all source/build/log/scratch files under `~/test`, with short test scratch paths. Record exact source/binary/input hashes, MPI/LAMMPS versions, CPU/thread binding and shared-host load. Report QM, MD, exchange and whole-iteration wall separately, plus per-rank peak RSS (never sum rank high-water marks). Compare matched rank/thread models, A/A noise then alternating A/B repetitions. No speedup claim before measurement and no GPU or dev08 qualification inferred from H200 CPU runs.

## Delivery / status

The communicator/lifetime foundation is complete. The opt-in collective NC pure-PW adapter is implemented on `codex/ces-qm-mpi` and has passed the scoped H200 correctness/failure gates. The initial-source full run retained an intermittent hi_mcp queue-test failure; subsequent main integration is recorded separately below. Keep PR #170 draft for review; only the owner merges. Broader physics and performance remain unqualified. Related: #145, #161, #143, #121, ADRs 0041 and 0068.


## First increment and next integration seam

The initial source is `c64f3d76`: `ces::with_serial_qm` scopes both engine
communicator registration and CLI rank/size metadata, and main tears down the
engine registration before its MPI universe and runtime-loaded adapter.
Evidence and limitations are in
[the H200 foundation report](../../tests/reference/ces-qm-mpi/README.md).

The collective implementation must not simply run the existing root closure on all
ranks. That closure creates directories, writes QM inputs and optional cubes,
may enter ionic relaxation, and then invokes `run::execute_with_ces_memory`.
That run function can return on local preparation or output I/O failures, and
its MPI output convention uses per-rank directories. A local failure before a
peer's engine collective can strand that peer. Split the phase into agreed
preparation, qualified collective solve/capture, and agreed output/publication;
keep the serial-control route available for an equal-input comparison. Runtime
Open MPI identity and supported physics checks belong before the first
collective QM solve. The successful root-control np=1/2/4 run alone does not validate
that collective protocol; the second increment has its own evidence.


## Collective adapter contract (second increment)

`[ces] qm_parallel = "collective"` is explicit opt-in; `root` remains the
control/default. The collective adapter initially accepts reference-driver,
fixed-geometry, unpolarized NC pure-PW with explicit `scf.nbands`. It rejects
spin/occupations, mixed basis, Hubbard, solvation, QM D3, symmetry, QM forces/
stress and ionic relaxation. In-memory exchange and the exact same process-local
Open MPI world identity as the DFT adapter are required; matching rank counts
alone does not establish ABI/runtime compatibility.

All participants agree after preparation, compare input/species/embedding
hashes, enter the existing reference engine collectively, agree on convergence
and fixed-point verification, then collect per-rank RSS. Root alone captures
exchange data and writes output with engine collectives temporarily disabled;
all ranks agree on publication errors before the existing CES grid broadcast
and MD phase. SCF kernels/formulas are unchanged. The canonical QM payload has
an explicit `ces-qm-collective-1` schema, energy audit, verification, reference
iteration records, source/UPF digests and MPI provenance; it is not advertised as
the general-purpose `run` result schema. Standard cube exports remain available.

Qualification compares root vs collective with identical explicit bands and
physical inputs at np=1/2/4: energy-ledger absolute difference <=5e-9 Ha,
QM density/phi and MM rho/Pauli cube maximum absolute difference <=5e-9 in their
recorded atomic units. Fixed nonzero charged MM sites exercise the second QM
solve's embedding. Separately require bounded non-root input-preparation and
root publication failures, with every rank reporting failure. Timings from this
small shared-host functional fixture establish no speedup or scaling claim.

The initial Gamma and nonlocal/two-k-point np1/2/4 matrix, same-rank repeats,
ten negative launches are complete. The full workspace gate retains the hi_mcp queued-job failure. Detailed evidence:
[collective H200 report](../../tests/reference/ces-qm-mpi/collective/README.md).
The two main-common MPI mock failures remain tracked by #145.

## Main integration evidence

Source `36fec260` integrates main `af57bc7e`. Integrated H200 full gate exit 0: 178 binaries, 1457 passed, 0 failed, 258 ignored. Build/test/fmt/clippy/production-check/production-clippy all pass.
The Gamma/nonlocal-k2 np1/2/4 matrix, four same-rank repeats and ten negative
launches pass on that exact merged source. MPI mock failures #145 remain. See
[the integrated H200 report](../../tests/reference/ces-qm-mpi/integrated/README.md).

## LAMMPS script identity review follow-up

Before QM staging or a LAMMPS session is opened, compare SHA-256 of the exact
cached input-script body plus its presence marker using the runtime LAMMPS
communicator. Every rank receives all digests and reports the same error on
mismatch. This also covers root-only CES in builds without the DFT MPI feature.
The script is read only once, so the agreed bytes are the bytes passed to
`commands_string`. Different rank-local directories with identical bodies are
allowed. External files read by commands (`include`, `read_data`, etc.) are not
recursively hashed; script-body agreement does not establish their identity.

A bounded two-rank mock regression requires the same identity error on both
ranks before a missing UPF could be read or a QM output directory created.
Real MPI tests also compare rank-local scripts with identical and different
bodies. The no-script root-failure mock now supplies both FIFO directions for
the new preflight allgather; its existing QM-failure assertions are unchanged.

Review follow-up evidence on source `7fc0ba79` over main `d74c1c20`: H200 full workspace gate exit 0: 1464 passed, 0 failed, 259 ignored; build/test/fmt/clippy/production-check/production-clippy pass.
Default-build root np4 preserves five automatic bands and energies exactly. Main
MPI-feature np4 times out before energy publication; it is not counted as parity.
The script identity matrix and current mock-failure classification are recorded in
[the review report](../../tests/reference/ces-qm-mpi/review/README.md).
