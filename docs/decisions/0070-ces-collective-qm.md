# ADR 0070: Collective QM phase in DFT-CES2

Status: Proposed in draft PR #170, owner-requested implementation for #167.
Written by: Codex (OpenAI Codex, implementer)

## Context

ADR 0068 distributes LAMMPS MD while QM runs on rank zero. Calling the ordinary
QM CLI on every rank would combine local filesystem failures with later engine
collectives, which can strand peers. The default control also needs an isolated
serial communicator and one MPI finalization owner, provided by the first
increment of #170.

## Decision

Add `[ces] qm_parallel = "collective"`, with `"root"` as the unchanged default.
The collective adapter uses the existing reference SCF facade. It supports only
explicit-band, fixed-geometry, unpolarized NC pure-PW calculations initially;
reject unqualified spin/occupation, mixed, Hubbard, symmetry, continuum, QM D3,
forces/stress and relaxation combinations. This is orchestration, not new physics.

Before branching, compare full CES configuration and exchange/session overrides.
Before the numerical solve, agree preparation errors and compare input, UPF and
embedding identities. All ranks then call the reference engine with its active
DFT communicator and must return a converged, verified scalar state. After
per-rank RSS collection, root alone captures/publishes output without engine
collectives, and all ranks agree publication errors before entering the existing
LAMMPS grid exchange/MD protocol. No duplicated serial SCF is used to generate
output. Kernel-internal failure propagation remains the existing engine contract.

Require MPI-enabled BAANDI, in-memory exchange, and equality of the process-local
Open MPI world handle identity between the linked DFT adapter and runtime LAMMPS
adapter, in addition to rank/size agreement. This address is neither dereferenced
nor compared between ranks. MPI remains feature-gated and LAMMPS remains
runtime-loaded; no new dependency or library installation is introduced.

Collective QM `results.json` uses the explicit `ces-qm-collective-1` profile,
containing energy audit, input/UPF hashes, resolved SCF options, verification,
iteration records and MPI provenance. It is not the ordinary `run` schema.
Canonical outputs are root-owned, including standard cube exports and density
bytes. Outer CES records the requested QM policy and participating rank count.

## Consequences and validation

The opt-in route requires shared access to the root-staged QM input. An inaccessible
non-root input is an agreed error, not a silent serial fallback. Root-only output
failures also terminate all ranks. Explicit bands keep root/collective comparisons
under the same numerical conditions.

Qualify np=1/2/4 with nonzero charged-MM/Pauli embedding and matched root controls,
then negative tests for non-root preparation, differing inputs/policies, root
publication, unsupported requests and unconverged SCF. Preserve raw failures and
the main-common MPI mock failures (#145). The design/gates are in
[ces-qm-mpi.md](../design/ces-qm-mpi.md); evidence is under
[tests/reference/ces-qm-mpi](../../tests/reference/ces-qm-mpi/).
No speedup, live-dynamics, real-material, MPI reuse, mixed-basis intra-k (#161),
or broader physics qualification follows from these adapter tests. A formula
change would require separate Lean/numerical evidence; this change makes none.
