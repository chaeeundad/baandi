TASK_ID: CES-QM-MPI
AUTHOR: Codex (OpenAI Codex, implementer)
ISSUE: #167
PR: #170 (draft; root-control foundation and opt-in collective NC QM)
BASE: a15b733d1a4450e7e002818ae64a9ea7a0c80a4a
GOAL: Distribute the DFT-CES2 QM phase using the existing DFT MPI engine, with explicit communicator ownership, phase agreement, supported-route qualification and root output ownership.
OWNED_FILES: crates/dft-cli/src/{ces,main,parallel,run,config,schema}.rs; crates/dft-mpi/src/{lib,ffi}.rs; docs/reference/{input-keys.md,input-schema.json}; crates/dft-cli/tests/ces_cli.rs; crates/dft-engine/src/parallel.rs; crates/dft-lammps/src/{ffi,mpi}.rs; tests/reference/ces-qm-mpi/**; docs/design/ces-qm-mpi.md; docs/decisions/0070-ces-collective-qm.md; docs/roadmap/progress/multiscale-ces-qm-mpi.json; artifacts/{sessions,agents,tests,task_titles}.json; this ticket.
SCOPE: First increment establishes serial-QM communicator/CLI-metadata scoping and one MPI finalization owner. Subsequent collective QM entry must agree on preparation failures, preserve identical embedding inputs, use qualified distributed pure-PW routes, and synchronize capture/output failures before MD. Keep root-only control; do not infer full QM MPI support from the first increment.
NON_GOALS: New physics/eigensolver, GPU, automatic installs, MPI session reuse, mixed-basis intra-k MPI (#161), public spin/PAW/USPP/relax qualification without separate evidence, root README changes, owner merges.
GATES: Thread-local communicator restoration on normal/error/unwind paths and nested scopes; default/MPI-build CES regressions; bounded H200 real Open MPI np=1/2/4 QM and failure-injection gates before collective enablement; actual timing/RSS qualification after correctness. Use short scratch under ~/test, preserve baseline failures #145/#165.
STATUS: Initial collective NC pure-PW increment complete; H200 full gate exit 1 (178 binaries, 1448 passed, 1 failed, 256 ignored), matched Gamma/nonlocal-k2 np1/2/4 parity, repeatability and ten negative gates pass. Default CES 11 pass; MPI CES 9 pass/2 main-common failures (#145). Draft PR #170. Broader physics/dynamics/performance qualification remains active; no speedup claim. See tests/reference/ces-qm-mpi/collective/report.json.

INTEGRATION: main af57bc7e merged for qualification; only JSON state-record conflicts required resolution. H200 integrated source checks running in session #3. Preserve initial-source evidence separately.
