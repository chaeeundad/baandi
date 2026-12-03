TASK_ID: CES-QM-MPI
AUTHOR: Codex (OpenAI Codex, implementer)
ISSUE: #167
PR: #170 (draft; foundation only)
BASE: a15b733d1a4450e7e002818ae64a9ea7a0c80a4a
GOAL: Distribute the DFT-CES2 QM phase using the existing DFT MPI engine, with explicit communicator ownership, phase agreement, supported-route qualification and root output ownership.
OWNED_FILES: crates/dft-cli/src/{ces,main,parallel,run,config}.rs; crates/dft-cli/tests/ces_cli.rs; crates/dft-engine/src/parallel.rs; crates/dft-lammps/src/{ffi,mpi}.rs; tests/reference/ces-qm-mpi/**; docs/design/ces-qm-mpi.md; docs/roadmap/progress/multiscale-ces-qm-mpi.json; artifacts/{sessions,agents,tests,task_titles}.json; this ticket.
SCOPE: First increment establishes serial-QM communicator/CLI-metadata scoping and one MPI finalization owner. Subsequent collective QM entry must agree on preparation failures, preserve identical embedding inputs, use qualified distributed pure-PW routes, and synchronize capture/output failures before MD. Keep root-only control; do not infer full QM MPI support from the first increment.
NON_GOALS: New physics/eigensolver, GPU, automatic installs, MPI session reuse, mixed-basis intra-k MPI (#161), public spin/PAW/USPP/relax qualification without separate evidence, root README changes, owner merges.
GATES: Thread-local communicator restoration on normal/error/unwind paths and nested scopes; default/MPI-build CES regressions; bounded H200 real Open MPI np=1/2/4 QM and failure-injection gates before collective enablement; actual timing/RSS qualification after correctness. Use short scratch under ~/test, preserve baseline failures #145/#165.
STATUS: Active. Foundation implemented in draft PR #170; H200 real np1/2/4 root-control and np2/4 root-output-failure checks completed. Full gate exit 0 (1448 passed, 256 ignored); two MPI mock failures reproduced on freshly rebuilt main. Initial foundation delivery complete; collective implementation remains outstanding. Full QM MPI not implemented or qualified.
