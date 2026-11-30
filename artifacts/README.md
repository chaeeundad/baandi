# artifacts/

Human-facing status views. Source of truth for the status dashboard.

- `development-report.html`: standalone Korean owner-facing C1–C12 development and test report, including evidence, limitations and the next-task order. Regenerate with `python3 -I artifacts/render_dev_report.py` after checking the live gate status and updating the renderer's snapshot text. This is a static report, not a live monitor.

- `milestones.json`, `issues.json`, `tests.json`: dashboard datasets. Update these after every verified change.
- `dashboard.html`: page source of the dashboard (published as a Claude Artifact).

Rules: record only results that were actually run in this environment. A gate counts as done only after Claude re-runs it.
Dashboard: https://claude.ai/artifact/CEv2B7eMBsafD6f4JcKPvQ (private to the owner unless shared)
