# artifacts/

Human-facing status views. Source of truth for the status dashboard.

- `index.html`: GitHub Pages verification notebook. Each study includes the question or hypothesis, conditions, method, result, limits, and evidence. When adding a public report, link it here or from an already linked collection. Keep the original reports and evidence files at their stable URLs.
- `milestones.json`, `issues.json`, `tests.json`: dashboard datasets. Update these after every verified change.
- `dashboard.html`: page source of the dashboard (published as a Claude Artifact).
- `extensible-dft-report.html`: standalone self-contained HTML report summarizing the Extensible-DFT program (Tracks B1, B2, C, A — ADRs `0061`, `0062`, `0064`, `0065`), L1–L5 verification results, and Lean 4 formal-audit coverage with inline SVG figures.
- `dft-ces-surface-reaction-visualizer.html`: standalone self-contained HTML interactive 3D solid–liquid interface viewer, Vacuum vs DFT-CES vs DFT-CES2 reaction-energy dashboard, outer-loop convergence curves, and real 144-point planar-averaged `phi_QM(z)` / `rho_MM(z)` / `V_Pauli(z)` slice inspector for ADR `0068` (`baandi ces` coupled at runtime to real upstream `liblammps 2026-09-30` on `MgO(001)` water dissociation `*H2O -> *OH + *H` in 27 explicit TIP4P/2005 waters).
- `qmmm-verification-visualizer.html`: standalone self-contained HTML interactive 3D molecular/isosurface viewer, 2D slice & 1D H-bond axis profile inspector, and L1–L5 verification dashboard for Track C QM/MM & DFT-CES(2) (ADR `0064`), embedding real PseudoDojo PBE `H2O` Suite A/B/C 3D volumes (`72^3` downsampled 2x to `36^3`), forces, and `tests/reference/embedding/validation.json` metrics.
- `mixed-basis-verification-visualizer.html`: standalone self-contained HTML interactive 3D density/difference viewer, 2D slice inspector, and Pulay force verification dashboard for Track A PW+AO Mixed-Basis (ADR `0065`), embedding real PseudoDojo PBE `H2O` and `MgO` `36^3` volumetric densities and energies.
- `solvation-gcdft-visualizer.html`: standalone self-contained HTML live VASPsol/SCCS dielectric cavity explorer (computed on real `H2O` 3D density) and Track B1/B2 Implicit Solvation & GC-DFT electrochemistry dashboard (ADRs `0061`, `0062`) with `O2` ORR potential sweeps and capacitance curves.
- `kreduce-scaling-visualizer.html`: standalone self-contained HTML interactive 3D FCC Brillouin Zone & 48-fold `O_h` IBZ explorer plus Issue #88 / PR #95 `O(N_k^2) -> O(N_k)` scaling, `dev08 np8` `46^3` phase waterfall (`725.31 s -> 23.09 s`), and SHA-256 bit-identity dashboard.

Rules: record only results that were actually run in this environment. A gate counts as done only after Claude re-runs it.
Dashboard: https://claude.ai/artifact/CEv2B7eMBsafD6f4JcKPvQ (private to the owner unless shared)
- `visual-validation/`: per-item interactive validation pages (index: `visual-validation/index.html`), each a copy of `visual-validation-template.html` with its `baandi-visual-validation-1` report embedded and the JSON next to it; generated from recorded evidence by `visual-validation/build_visualizers.py` (items: #59 DFT+U, #48 solvation FD, #87 k weights, #38 SrVO3 cRPA, PRELAX, RPA R2, RPA R3).
