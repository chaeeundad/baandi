# PR #122 post-#155 spin regression

Written by: Codex (OpenAI Codex, implementer)

Main `841b22aa` (including #155) was merged as `dfd4f71c`. The automatic merge exposed a compile error in the test-only spin caller: the shared scalar eigensolver now takes ten arguments instead of six. Fix `c63ab7fe` keeps spin qualification on its existing residual-norm `solve_eigenpairs` path per channel/k point, with identical tolerances and warm vectors. It explicitly rejects multi-rank calls and does not adopt the new scalar start/convergence policy. No public spin activation, spin forces or MPI support is added.

H200 release checks pass: **spin 5, mixed SCF 8, CLI 6**, exits 0. All four printed spin diagnostic lines (energy, free energy, channel populations, iterations and residuals) match the previous H200 qualification exactly; this is emitted diagnostic equality, not a claim about every internal array.

The first broad gate timed out at 1800 seconds after build and lengthy test compilation. A warm-cache related engine/CLI gate completes with **104 binaries, 791 passed, 1 failed, 183 ignored**, exit 1. Build, fmt, clippy and both production gates pass. Its only failure is the validation scratch path exceeding the Unix-domain socket path limit. The same prebuilt runtime test passes under shorter `~/test/t122` scratch (1 passed, exit 0), without source changes. Original timeout and aggregate failure remain recorded; no fresh full-workspace or all-green aggregate pass is claimed.

[report.json](report.json) links commands, exact source/archive/binary hashes and raw logs in `logs/`, `logs-attempt2/` and `logs-warm/`. Original failure and corrected-run scripts are included. The previously verified targeted Lean modules are unchanged; no fresh Lean gate is claimed here.

Keep this PR draft. Independent matched-constraint physical references, public activation, spin-force and MPI qualification remain future work. Owner merges only.
