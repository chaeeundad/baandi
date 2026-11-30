# artifacts/

Human-facing status views. Source of truth for the status dashboard.

- `milestones.json`, `issues.json`, `tests.json`: dashboard datasets. Update these after every verified change.
- `dashboard.html`: page source of the dashboard (published as a Claude Artifact).
- `extensible-dft-report.html`: standalone self-contained HTML report summarizing the Extensible-DFT program (Tracks B1, B2, C, A — ADRs `0061`, `0062`, `0064`, `0065`), L1–L5 verification results, and Lean 4 formal-audit coverage with inline SVG figures.
- `qmmm-verification-visualizer.html`: standalone self-contained HTML interactive 3D molecular/isosurface viewer, 2D slice & 1D H-bond axis profile inspector, and L1–L5 verification dashboard for Track C QM/MM & DFT-CES(2) (ADR `0064`), embedding real PseudoDojo PBE `H2O` Suite A/B/C 3D volumes (`72^3` downsampled 2x to `36^3`), forces, and `tests/reference/embedding/validation.json` metrics.

Rules: record only results that were actually run in this environment. A gate counts as done only after Claude re-runs it.
Dashboard: https://claude.ai/artifact/CEv2B7eMBsafD6f4JcKPvQ (private to the owner unless shared)
- `visual-validation/`: per-item interactive validation pages (index: `visual-validation/index.html`), each a copy of `visual-validation-template.html` with its `baandi-visual-validation-1` report embedded and the JSON next to it; generated from recorded evidence by `visual-validation/build_visualizers.py` (items: #59 DFT+U, #48 solvation FD, #87 k weights, #38 SrVO3 cRPA, PRELAX, RPA R2, RPA R3).
