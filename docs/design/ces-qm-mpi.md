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

Implementation started in `codex/ces-qm-mpi`; initial work is the communicator/lifetime boundary and its regressions. Full QM MPI is not yet implemented or qualified. Keep the first PR draft until its declared gates pass; only the owner merges. Related: #145, #161, #143, #121, ADRs 0041 and 0068.


## First increment and next integration seam

The initial source is `c64f3d76`: `ces::with_serial_qm` scopes both engine
communicator registration and CLI rank/size metadata, and main tears down the
engine registration before its MPI universe and runtime-loaded adapter.
Evidence and limitations are in
[the H200 foundation report](../../tests/reference/ces-qm-mpi/README.md).

The next implementation must not simply run the existing root closure on all
ranks. That closure creates directories, writes QM inputs and optional cubes,
may enter ionic relaxation, and then invokes `run::execute_with_ces_memory`.
That run function can return on local preparation or output I/O failures, and
its MPI output convention uses per-rank directories. A local failure before a
peer's engine collective can strand that peer. Split the phase into agreed
preparation, qualified collective solve/capture, and agreed output/publication;
keep the serial-control route available for an equal-input comparison. Runtime
Open MPI identity and supported physics checks belong before the first
collective QM solve. The successful root-control np=1/2/4 run does not validate
that future collective protocol.
