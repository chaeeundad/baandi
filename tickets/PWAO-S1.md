TASK_ID: PWAO-S1
AUTHOR: Codex (OpenAI Codex, implementer/reviewer)
ISSUE: #103; coordination #31; follows S0 PR #111 and Gemini PR #60
BASE: origin/main a0788c9a (2026-12-01)
GOAL: Qualify neutral NC collinear fixed-sector and fixed-total-moment FD PW+AO.
OWNED_FILES:
- docs/roadmap/pw-ao-fixed-spin.md
- tickets/PWAO-S1.md
- crates/dft-engine/src/mixed_basis.rs
- crates/dft-engine/src/mixed_basis/spin.rs
- crates/dft-engine/tests/mixed_basis_scf.rs
- crates/dft-cli/src/config.rs
- crates/dft-cli/src/run.rs
- crates/dft-cli/tests/mixed_basis_cli.rs
- formal/BaandiMath/BaandiMath/MixedBasisSpin.lean
- formal/BaandiMath/BaandiMath.lean
- tests/reference/pw-ao-fixed-spin/**
- artifacts/visual-validation/pw-ao-fixed-spin.html
- artifacts/visual-validation/pw-ao-fixed-spin.json
- artifacts/visual-validation/pw-ao-fixed-spin-scf.html
- artifacts/visual-validation/pw-ao-fixed-spin-scf.json
- artifacts/task_titles.json, artifacts/sessions.json, artifacts/agents.json, artifacts/tests.json
READ_ONLY_CONTEXT: ADR 0031, ADR 0047, ADR 0065; model/spin.rs; refscf/electronic.rs; physics mixed-basis kernels; existing MixedBasis Lean module.
IMPLEMENTATION_STEPS: Freeze channel/occupation/output/derivative contracts; prove exact channel composition and map assumptions; implement isolated channel-aware mixed driver; validate synthetic scalar-limit/spin-exchange and frozen-H checks; qualify independent physical cases and derivative/MPI behavior; only then enable qualified policies in CLI and engine together.
ACCEPTANCE_CRITERIA: No unimplemented policy accepted. Preserve pure-PW and unpolarized mixed results. Channel number/moment constraints, density/energy/free-energy audit, residual certificates, Pulay forces and deterministic MPI ordering must pass. Independent references must have identical constraints. Do not substitute total M=0 for surviving local AFM moments. Store real commands/exits.
GATES: scripts/check.sh dft-engine; scripts/check.sh; scripts/check_lean.sh on dev08; targeted release CLI/engine tests; independent FD force and constrained-spin reference runs. Heavy dev08 work requires a fresh #31 reservation.
NON_GOALS: Free-M PBE/G4D, Hubbard, GC/charged FD, stress, symmetry, checkpoint, ionic seed reuse, USPP/PAW. These remain rejected.
STATUS: S1a storage delivered; S1b test-only SCF implemented. Dev08 release qualification passed 5 tests; direct Lean elaboration passed. dev08 engine and full Lean gates passed; H200 CLI and full workspace gates passed. No production spin support enabled.
ESTIMATE: Initial contract/audit increment 1-2 hours; full implementation and independent validation estimate follows the audit.
ROADMAP_RECORD: Current main AGENTS.md references docs/roadmap/progress-guide.md and docs/roadmap/progress/, but neither exists at a0788c9a. Record this upstream inconsistency in #31; do not invent a competing schema or edit generated SVGs.
GIT: codex/pwao-fixed-spin from origin/main; owner merges only.

INITIAL_AUDIT_CHECK: CHECK_SCCACHE=0 CARGO_NET_OFFLINE=true bash scripts/check.sh fast exited 0; no crate affected, fmt checked, build/test/clippy skipped. No numerical test or Lean build was run for this draft.

S1A_DELIVERY: Explicit native channel storage and scalar force rejection checks implemented. Unit 4, release suite 7, engine gate 421, full gate 1293 tests passed; all exits 0. This is not spin SCF activation. See tests/reference/pw-ao-fixed-spin/report.json.
EXECUTION_POLICY: User directive 2026-12-01: heavy builds/tests/Lean checks run remotely; local work is editing and lightweight static inspection. The owner additionally authorized the H200 host on 2026-12-01, with all work files, toolchains, caches and logs restricted to ~/test. Current gates remain on dev08. Repository README.md is maintained by the management session, not feature PRs.

H200_TEST_PORTABILITY: Owner requested clock correction on 2026-12-01. Align two existing CLI hash-cache fixtures to an injected filesystem-domain clock through digest_at; no production cache or SCF changes. Validate on H200, all files under ~/test.

S1B_DELIVERY: Test-only constrained-spin SCF, per-channel charge-preserving mixing, non-cancelling certificate, Lean contracts and interactive report complete. dev08 spin 5 / engine 424 and full Lean passed; H200 cache fixtures 6 / CLI 296 / full 1296 passed, all exits 0. Full S1 remains open.

REVIEW_FOLLOWUP_2026_12_03: Integrated main e34a2b56 without rewriting the published branch, resolved dashboard and Lean import conflicts, preserved channel mixing/certificate tests. Fixed the newly required EnergyAudit.paw initialization (None on this NC test-only path). H200 engine 445, CLI 319, release spin 5 and release mixed SCF 7 tests passed, all exits 0. Current MixedBasis/MixedBasisSpin targeted Lean build and axiom audit passed, exit 0; full-project rerun timed out (124). Initial compilation failure and an unsuccessful overlapped precompile are preserved. See tests/reference/pw-ao-fixed-spin/review-2026-12-03/report.json. Keep draft and all unsupported paths explicitly rejected.

POST_155_REVIEW: Main 841b22aa integrated as dfd4f71c. c63ab7fe repairs the obsolete scalar-solver call while retaining the test-only serial spin residual solver and rejecting MPI. H200 release spin 5/mixed 8/CLI 6 pass; all four emitted spin diagnostic rows match earlier qualification. Related gate 791 pass/1 socket-path failure/183 ignored, other gates pass; identical prebuilt runtime test passes with short scratch. Original timeout 124 and gate exit 1 retained. Draft/no public activation. Evidence: tests/reference/pw-ao-fixed-spin/integration-2026-12-03/report.json.
