# PR #153 latest-main validation

Written by: Codex (OpenAI Codex, implementer)

Main `841b22aa4051a68acf7fee81aee167f076edddd4` is merged as `83dd1739`. The only merge conflict was concurrent performance-ledger additions; both were retained. The numerical diff remains the HX release before pure-PW Gamma verification. No new memory or timing measurement was run.

On H200, the isolated environment-rule test fails on both main and candidate at `hi/launcher.rs:632` (`BAANDI_TEST_HANDOFF_DIR`) and `:873` (`BAANDI_NO_NOTIFY`), exit 101. This reproduces the latest CI failure independently of the HX change. No launcher code or rule was changed.

The candidate full gate exits 1: **178 binaries, 1445 passed, 2 failed, 256 ignored**. Build, fmt, clippy and both production gates pass. One failure is the main-common environment rule. The other is a validation setup error: the long scratch path exceeds the Unix-domain socket path limit. The same prebuilt runtime test passes with scratch `~/test/t153` (1 passed, exit 0), without source changes. The original full gate is not rewritten as green; the upstream environment-rule failure still blocks a green CI result.

[report.json](report.json) records commits, archive/source/binary hashes, commands and actual exits. [candidate-full.log](candidate-full.log), [main-env.log](main-env.log), [candidate-env.log](candidate-env.log) and [runtime-short-path.log](runtime-short-path.log) preserve outcomes. Runner scripts are included. All H200 files remain under `~/test`.

Historical Case C peak RSS saving remains 158265344 bytes (about 151 MiB, 2.75%), with exact recorded scientific outputs. MEMORY_TRIM is a separate arm; savings are not additive. No speedup claim. Owner merges only.
