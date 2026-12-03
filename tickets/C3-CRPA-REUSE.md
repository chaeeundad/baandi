TASK_ID: C3-CRPA-REUSE
AUTHOR: Codex (OpenAI Codex, implementer)
PR: #69
GOAL: Address retained-band Hamiltonian provenance review without changing cRPA arithmetic.
OWNED_FILES: crates/dft-engine/src/response/{crpa,subspace}.rs; crates/dft-engine/tests/response_crpa.rs; crates/dft-cli/src/crpa.rs; tests/reference/response/crpa/**; docs/performance/{attempts-ledger,backlog}.md; artifacts/{agents,sessions,tests,task_titles}.json; this ticket.
SCOPE: Integrate current main; make retained bands private and expose one atomic projection/response entry using the same immutable StartInput, density and communicator. Test changed-density recomputation, unchanged bit identity, fixed/FD occupations and serial/simulated ranks. Do not change physical formulas or tolerances.
STATUS: Implementation and targeted correctness validation complete. Broader gate exit 1: 757 passed, one existing CLI process-inspection failure under sandbox, 181 ignored; build/fmt/clippy/production gates pass. See tests/reference/response/crpa/review-2026-12-03/report.json. Real-MPI wall and per-rank RSS measurement still required before any performance claim.
