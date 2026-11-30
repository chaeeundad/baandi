TASK_ID: PAW-MEASURE (Codex task C5, branch `codex/paw-need`)
STATUS: open 2026-11-30; measurement only, no engine code. Amended 2026-11-30: the owner decided (U12, PR #63) that BAANDI supports USPP and PAW; this measurement now sets the order (USPP vs PAW first), the priority systems and the speed targets, not the go/no-go.

GOAL:
Decide with numbers whether BAANDI needs PAW (or USPP first). AGENTS.md U1 keeps
PAW/USPP out of scope "until a ticket and a measured need say otherwise"; this
ticket produces the measurement. Question: at EQUAL delivered accuracy, how much
faster is Quantum ESPRESSO 7.6 with PAW (and USPP) than with norm-conserving (NC)
pseudopotentials, per system class, and does that put BAANDI (NC only) out of
reach of the project target (BAANDI wall <= 0.90 x QE's best configuration)?

OWNED_FILES:
- tests/reference/paw-need/** (new: README.md, generator/analysis scripts, cases, dev08 records)
- docs/research/paw-need.md (new: result note, decision table)
- tickets/PAW-MEASURE.md (status line only)
- docs/INDEX.md (one line)

READ_ONLY_CONTEXT:
AGENTS.md (QE reference rule, speed comparison rule, generality rule, dev08 rules),
docs/performance/comparison-rules.md, docs/performance/benchmark-suite.md,
tests/reference/acwf/ (reuse its input generation and EOS code where it fits),
docs/handoff/codex-2026-11-30.md.

INPUT_CONTRACT:
Systems (different classes; all PBE, experimental or ACWF-like structures, stated in the case files):
1. Si diamond (sp control) 2. MgO rocksalt (ionic, wide gap) 3. GaN wurtzite (semicore 3d)
4. Cu fcc (3d metal, smearing) 5. bcc Fe ferromagnetic (3d magnetic metal, smearing)
6. NiO AFM-II rhombohedral cell (3d oxide, spin) 7. SrVO3 cubic (3d metal oxide, cRPA target)
8. CeO2 fluorite (4f, nonmagnetic). Add a slab or a molecule-in-box case if cheap.
Pseudopotential families (one file per element per family; SHA-256 recorded; files stay on dev08, never committed):
- NC: PseudoDojo v0.4 PBE standard (the family BAANDI runs).
- PAW: PSlibrary 1.0.0 (or SSSP precision PAW entries where PSlibrary lacks one).
- USPP: GBRV 1.5 (where available).

PHYSICS_CONVENTIONS:
Equal accuracy is defined per family against that family's own very-high-cutoff
reference, then checked across families:
- cutoff convergence: smallest ecutwfc (ecutrho = 4x for NC, 8x for PAW/USPP unless
  the family documentation requires more; record it) with |E/atom - E_ref/atom| <= 1 meV,
  |P - P_ref| <= 1 kbar and max force component change <= 1 meV/A (forces only for a
  case with a displaced atom; add one displaced copy per system);
- cross-family sanity: equilibrium volume and B0 from a 5-point EOS at the converged
  cutoff, families within 1 % in V0 (report all; a family that fails is flagged, not tuned).
Same k mesh, smearing, conv_thr (1e-10 Ry/atom-scaled as in the benchmark suite),
start, FFT grid policy and cores within each comparison.

IMPLEMENTATION_STEPS:
1. Write the case files and a generator for QE inputs (all three families) and BAANDI
   inputs (NC only, the cases BAANDI supports: spin, Fermi-Dirac, k points, PBE).
2. Cutoff ladders on dev08 (QE), pick the converged cutoff per system and family.
3. Timing at the converged cutoff: one core, and MPI 8 ranks (QE MPI vs BAANDI
   `--features mpi`, same ranks). Never put threads against MPI (comparison-rules.md).
   QE in its best configuration (Gamma trick where a Gamma case exists, best -nk/-nd
   found by a small scan). Record wall, SCF iterations, PW count, FFT grid, peak memory.
4. BAANDI NC wall at the NC converged cutoff for the same cases.
5. Summary JSON + README table; note in docs/research/paw-need.md.

dev08 rules: you run on dev08 directly now. Before heavy runs post on GitHub issue #31
(core range, expected hours) so the dev08 session's runs (K1 A/B, gates) are not disturbed;
pin cores, use the shared signal files (start/done/failed). Never echo or store API keys.

TEST_COMMANDS:
python3 -I -m pytest tests/reference/paw-need -q (generator/analysis unit tests, no QE needed);
scripts/check.sh (must stay green; nothing in crates/ changes).

ACCEPTANCE_CRITERIA:
- Every QE number carries command, QE version, input file, UPF SHA-256 and host (AGENTS.md).
- For each system and model (1 core, MPI 8): converged cutoff per family, t(QE NC),
  t(QE PAW), t(QE USPP), t(BAANDI NC), and the ratios t(QE NC)/t(QE PAW),
  t(BAANDI NC)/min over families of t(QE).
- Pre-registered flag (do not change after seeing data): a system is "PAW-bound" when
  t(BAANDI NC) > 0.90 x min_family t(QE) AND t(BAANDI NC) <= 0.90 x t(QE NC) would hold
  on the NC side alone (i.e. the miss is caused by the family, not by BAANDI's engine).
  Report the list; the decision to start USPP/PAW design is the owner's.

NON_GOALS:
No PAW/USPP code, no engine changes, no QE source, no UPF files in git, no tolerance
choices tuned to one material.

DEPENDENCIES: QE 7.6 and BAANDI release build on dev08; pseudopotential downloads on dev08.

GIT: branch `codex/paw-need` from origin/main; open a PR (owner merges); no Signed-off-by.

RETURN_FORMAT: docs/schemas/report.schema.json; STATUS line on the issue.
