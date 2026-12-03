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
STATUS: Complete. PR #153 open for owner review, not merged. Measurements and gates complete; no DFT job remaining.
COORDINATION: #31 comment 7336461888; no duplicate task found in 53 comments.
PLAN: One rank/thread same-node BAANDI and QE; exact input/UPF/source/binary hashes, sampled phase RSS plus high-water mark, live-buffer census and one fix candidate. Separate synthetic fixture is never labeled an original case.

RESULT: See tests/reference/pw-gamma-rss-142/diagnosis.md and report.json. Existing trim tested before HX-only. Full gate exit 0; PR #153 open; not merged. No further DFT run scheduled.

REVIEW_FOLLOWUP_2026_12_03: Integrated main e34a2b56; restored all existing dashboard IDs. Full local gate exit 1: 1414 passed / 1 failed / 256 ignored; the sole CLI liveness test is blocked by sandbox denial of ps. Build/fmt/clippy/production gates pass. See review-2026-12-03/report.json; no new performance campaign.

LATEST_MAIN_REVIEW: Main 841b22aa merged as 83dd1739. H200 full gate exit 1: 1445 passed, 2 failed, 256 ignored; build/fmt/clippy/production gates pass. Main-only and candidate environment-rule tests reproduce the same hi/launcher.rs failure. The other failure is Unix socket path length; same executable recheck with short ~/test scratch passes. No UI code change, new performance campaign or green full-gate claim. Evidence: tests/reference/pw-gamma-rss-142/integration-2026-12-03/report.json.
