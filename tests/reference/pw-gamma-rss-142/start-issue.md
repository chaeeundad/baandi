Author: Codex
Written by: Codex (OpenAI Codex, implementer)

STATUS: STARTED — owner assigned #142 to Codex. Checked this issue (no existing comments/claim) and all 53 comments on #31; no overlapping #142/RSS investigation was recorded. #141 belongs to Gemini and is explicitly excluded.

Pinned latest main: `63d53caf08cd15f4631060bf2aa63994b20ca38d`. Separate branch: `codex/pw-gamma-rss-142`. No PW+AO-path edits, no convergence changes, no README edits.

@bhkim00bk-alchem Could you provide one original case, preferably C (or whichever is easiest to share), with:
- exact BAANDI TOML and any referenced structure/auxiliary files;
- corresponding QE input (including bands, occupations, FFT grid and force settings);
- UPF filenames and SHA-256 plus source/download links (or a private transfer location; UPFs will not be committed);
- original BAANDI results.json, SCF stdout, QE stdout and time/RSS log;
- actual launch commands, BAANDI build features, QE version/build, MPI/thread settings and environment switches.

The issue currently contains no attached input or coordinates, so none of A–D can yet be claimed reproduced. Any public diagnostic fixture will be explicitly labeled a separate case, not case C or an original-case reproduction.

Plan: first one rank / one thread, BAANDI and QE on the same H200 CPU node under ~/test, identical physical inputs. Record energy/force agreement as well as RSS (no comparison of BAANDI total RSS against QE per-rank RSS). Sample current RSS by phase and retain process high-water RSS separately: initialization, SCF/Davidson, final verification, forces, output. Reconcile live-buffer counts × dimensions × element bytes against measured peaks; distinguish omitted estimator terms from avoidable allocations. Start with a short diagnostic and one falsifiable allocation hypothesis before long repeats. Report reproduction commands, phase peaks, call path and one fix candidate here before a separately validated PR. Estimated initial source/buffer audit: 1–2 hours; original-case timing depends on receiving the input. No numerical result or gate pass claimed yet.
