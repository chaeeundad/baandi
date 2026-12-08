# Baseline 2026-11-30: current docs, no agent guide

Harness: `run_eval.py --guide docs` (README.md + docs/cli.md + docs/reference/input-keys.md
in the prompt, ~265 kB), branch `orch/intent-i6-eval` @ 2f86753c, debug `baandi validate`
with local PseudoDojo UPFs. Working directories outside the repository (no access to the
reference inputs). One run per intent and agent.

| Agent | Command | Score | Failures |
|---|---|---|---|
| Claude Code (default model) | `claude -p --permission-mode acceptEdits < prompt` | 15/15 | - |
| Codex CLI v0.172.0 (gpt-6-astra, reasoning effort low = its default) | `codex exec --skip-git-repo-check -s workspace-write -C workdir - < prompt` | 14/15 | 07 CH4 relax: ecutwfc 60 Ry, below PseudoDojo C/H low hints (74 / 64 Ry); spec minimum 70 Ry |

Scored with the checker after the fix of this date: an unshifted `kgrid = [1, 1, 1]`
counts as Gamma only (same physics, `baandi explain` shows the real-Gamma path for both).
The first automatic scoring had marked Claude's intents 05, 10, 11, 12 as failures for
that reason (11/15); those were checker false negatives, not agent errors.

The per-intent input, answer and verdict files remain in the [original archive at d13f7891](https://github.com/chaeeundad/baandi/tree/d13f78913652454c030067afdc4d7f1b84cd9daa/tests/agent-eval/records/baseline-2026-11-30).
Limits: 15 intents, one sample each, keyword-only assumption checks; not yet a measure
of a guide (block I2) effect.
