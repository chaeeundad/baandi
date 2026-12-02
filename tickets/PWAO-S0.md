TASK_ID: PWAO-S0
AUTHOR: Codex (OpenAI Codex, implementer/reviewer)
ISSUE: #103; coordination #31; follows merged #60 (Gemini)
GOAL: Establish auditable correctness/cost qualification before extending NC PW+AO.
OWNED_FILES:
- tests/reference/pw-ao-baseline/**
- docs/roadmap/pw-ao-completion.md
- tickets/PWAO-S0.md
- artifacts/visual-validation/pw-ao-baseline.html
- artifacts/visual-validation/pw-ao-baseline.json
- artifacts/task_titles.json, artifacts/tests.json, artifacts/sessions.json, artifacts/agents.json
READ_ONLY_CONTEXT: AGENTS.md; ownership.toml; ADR 0065; crates/dft-engine/src/mixed_basis.rs; docs/performance/AGENT-BRIEF.md, attempts-ledger.md, backlog.md; original Gemini visualizer.
INPUT_CONTRACT: Immutable source/binary/input/result hashes; explicit physical constraints and parallel configuration; verified whole-run results including verification cost. Missing evidence never qualifies a timing ratio.
PHYSICS_CONVENTIONS: docs/physics-conventions.md; Hartree and Bohr internally. Energy error per atom and maximum Cartesian force component compared to a separately qualified high-cutoff reference.
IMPLEMENTATION_STEPS: Audit support; implement fail-closed baseline analyzer and negative tests; record current dev08 mixed-basis suites; publish a separate provenance/scope visual aid linking existing Gemini fields.
TEST_COMMANDS: python3 -m unittest discover -s tests/reference/pw-ao-baseline -p 'test_*.py'; scripts/check.sh fast; targeted release mixed_basis physics/engine/CLI on dev08.
ACCEPTANCE_CRITERIA: Missing/unverified/nonfinite/changed-hash/mismatched-condition runs cannot produce a speed ratio. Both PW and PW+AO must pass the same declared accuracy gate against the common reference. At least three independent timing samples per arm. Test all rejection boundaries. Report actual exits and limits.
NON_GOALS: No spin/Hubbard activation, G4D bypass, oracle arithmetic changes, new thresholds, new physical formulation, claimed speedup, or UPF commits in S0.
DEPENDENCIES: S1 fixed-sector spin; S2 free-M G4D qualification; S3 Hubbard and #78 derivative work; S4 symmetry/restart/postprocessing; S5 stress/variable-cell. No USPP/PAW dependency for NC.
GIT: codex/pwao-baseline from origin/main b11a6793; owner explicitly authorizes commit/push/PR; owner merges.
RETURN_FORMAT: Actual commands/exit codes, evidence paths, unsupported capabilities and commit; authorship explicit.
