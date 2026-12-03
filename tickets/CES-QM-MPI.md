TASK_ID: CES-QM-MPI
AUTHOR: Codex (OpenAI Codex, implementer)
ISSUE: #167
PR: #170 (draft; foundation only)
BASE: a15b733d1a4450e7e002818ae64a9ea7a0c80a4a
GOAL: Distribute the DFT-CES2 QM phase using the existing DFT MPI engine, with explicit communicator ownership, phase agreement, supported-route qualification and root output ownership.
OWNED_FILES: crates/dft-cli/src/{ces,main,parallel,run,config,schema}.rs; crates/dft-mpi/src/{lib,ffi}.rs; docs/reference/{input-keys.md,input-schema.json}; crates/dft-cli/tests/ces_cli.rs; crates/dft-engine/src/parallel.rs; crates/dft-lammps/src/{ffi,mpi}.rs; tests/reference/ces-qm-mpi/**; docs/design/ces-qm-mpi.md; docs/decisions/0070-ces-collective-qm.md; docs/roadmap/progress/multiscale-ces-qm-mpi.json; artifacts/{sessions,agents,tests,task_titles}.json; this ticket.
SCOPE: First increment establishes serial-QM communicator/CLI-metadata scoping and one MPI finalization owner. Subsequent collective QM entry must agree on preparation failures, preserve identical embedding inputs, use qualified distributed pure-PW routes, and synchronize capture/output failures before MD. Keep root-only control; do not infer full QM MPI support from the first increment.
NON_GOALS: New physics/eigensolver, GPU, automatic installs, MPI session reuse, mixed-basis intra-k MPI (#161), public spin/PAW/USPP/relax qualification without separate evidence, root README changes, owner merges.
GATES: Thread-local communicator restoration on normal/error/unwind paths and nested scopes; default/MPI-build CES regressions; bounded H200 real Open MPI np=1/2/4 QM and failure-injection gates before collective enablement; actual timing/RSS qualification after correctness. Use short scratch under ~/test, preserve baseline failures #145/#165.
STATUS: Collective NC pure-PW adapter implemented; final H200 Gamma and nonlocal two-k-point np1/2/4 correctness and failure gates pass. Unit/default/MPI regressions and full gate in progress. Draft PR #170; no speedup or broader physics qualification. Source identity is recorded in tests/reference/ces-qm-mpi/collective/.
