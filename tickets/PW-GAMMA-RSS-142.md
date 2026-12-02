TASK_ID: PW-GAMMA-RSS-142
AUTHOR: Codex (OpenAI Codex, implementer)
ISSUE: #142
BASELINE: 63d53caf08cd15f4631060bf2aa63994b20ca38d
GOAL: Reproduce and explain pure-PW Gamma peak RSS; distinguish live allocations, allocator retention and incomplete estimates.
OWNED_FILES:
- tests/reference/pw-gamma-rss-142/**
- tickets/PW-GAMMA-RSS-142.md
- artifacts/visual-validation/pw-gamma-rss-142.*
- artifacts/sessions.json, artifacts/agents.json, artifacts/tests.json, artifacts/task_titles.json
- docs/performance/attempts-ledger.md, docs/performance/optimization-log.md
- crates/dft-engine/src/refscf/driver.rs (pure-PW real Gamma candidate HX lifetime only)
EXCLUDED: #141 worktree/branch; mixed_basis paths; README files; convergence/accuracy thresholds; QE source.
STATUS: Original Case C received in #142 comment 7336535646. All four UPF hashes verified. Immutable-main BAANDI baseline running on dev08 CPU36; diagnostic copy running on H200 CPU92. QE will run sequentially on dev08 CPU36. Separate water fixtures remain explicitly synthetic.
COORDINATION: #31 comment 7336461888; no duplicate task found in 53 comments.
PLAN: One rank/thread same-node BAANDI and QE; exact input/UPF/source/binary hashes, sampled phase RSS plus high-water mark, live-buffer census and one fix candidate. Separate synthetic fixture is never labeled an original case.

RESULT: See tests/reference/pw-gamma-rss-142/diagnosis.md and report.json. Existing trim tested before HX-only. Full gate exit 0; PR publication pending. No further DFT run scheduled.
