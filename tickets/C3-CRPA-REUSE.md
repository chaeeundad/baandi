TASK_ID: C3-CRPA-REUSE
AUTHOR: Codex (OpenAI Codex, implementer)
PR: #69
GOAL: Address retained-band Hamiltonian provenance review without changing cRPA arithmetic.
OWNED_FILES: crates/dft-engine/src/response/{crpa,subspace}.rs; crates/dft-engine/tests/response_crpa.rs; crates/dft-cli/src/crpa.rs; tests/reference/response/crpa/**; docs/performance/{attempts-ledger,backlog}.md; artifacts/{agents,sessions,tests,task_titles}.json; this ticket.
SCOPE: Integrate current main; make retained bands private and expose one atomic projection/response entry using the same immutable StartInput, density and communicator. Test changed-density recomputation, unchanged bit identity, fixed/FD occupations and serial/simulated ranks. Do not change physical formulas or tolerances.
STATUS: Implementation and scoped validation complete. H200 real-MPI: 32/32 launches pass, exact scientific output identity within each case/rank; SrVO3 median wall -25.23%/-27.92%, Si no improvement. Rank RSS and tradeoffs in tests/reference/response/crpa/review-2026-12-03/h200/README.md. Broader local gate historical exit 1 (757 passed, one sandbox process-inspection failure, 181 ignored); same failing executable rechecked outside sandbox passes, no source change. No fresh full-suite pass, dev08/MKL adoption or general performance claim.
INTEGRATION: Latest main 841b22aa merged as f1ecfdb7; documentation conflicts preserve both entries. H200 release response 7, API doctest 1, CLI MPI check pass; measured performance remains attached to 482943be.
