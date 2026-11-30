# Retroactive author attribution (owner rule, 2026-11-30)

All issues, PRs and commits are published under the owner's GitHub account and git
identity. This folder records which agent wrote the earlier ones. History is not
rewritten.

- `commits.tsv`: every commit on `main` up to the date of this file: sha, date, agent,
  evidence, subject. The `agent` column is filled only from direct evidence, in this order: an `Agent:` trailer; a message
  that names Codex as the implementer; a merge of a PR branch with a known prefix
  (`orch/` claude-main, `dev08/` claude-dev08, `codex/` codex, `trackb/` gemini);
  the `Claude-Session` trailer of the main or dev08 session; another Claude session id;
  otherwise `not recorded`. Indirect clues (a `Co-Authored-By: Claude` line without a session, a
  Track A/B/C subject, a delegated task branch: Codex before 2026-11-26, Claude subagents
  2026-11-26..12-01) go only into the `hint` column (AGENTS.md: never infer an unknown author).
- Issues and PRs: known ones got a title prefix `[agent]` and an attribution comment
  (claude-main, claude-dev08, codex, gemini). Issues #1-#28 and PRs #29, #30, #80,
  #81 have no recorded author and were left unchanged; the owner may fill them in.
