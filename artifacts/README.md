# artifacts/

Human-facing status views. Source of truth for the status dashboard.

- `milestones.json`, `issues.json`, `tests.json`: dashboard datasets. Update these after every verified change.
- `dashboard.html`: page source of the dashboard (published as a Claude Artifact).
- `extensible-dft-report.html`: standalone self-contained HTML report summarizing the Extensible-DFT program (Tracks B1, B2, C, A — ADRs `0061`, `0062`, `0064`, `0065`), L1–L5 verification results, and Lean 4 formal-audit coverage with inline SVG figures.

Rules: record only results that were actually run in this environment. A gate counts as done only after Claude re-runs it.
Dashboard: https://claude.ai/artifact/CEv2B7eMBsafD6f4JcKPvQ (private to the owner unless shared)
