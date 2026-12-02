# PWAO-AUDIT-REPRO — issue #103 paddlewheel replay

Author: Codex

Replay colleague-provided Cu2(HCOO)4 inputs on H200 at original source
45f5b1b6c5f043739caafd4f7bb9cbc545b5ec36. Preserve thresholds and original
input bytes; change only pseudopotential paths for execution. Verify all four
UPF hashes against the colleague report. Record actual band counts, selected
SCF driver, convergence, energy identity diagnostics, commands and exit codes.
This is numerical reproduction, not a cross-host performance comparison or
validation of the full HKUST-1 framework. Numerical diagnostic tests and a root-cause repair are authorized by the user on 2026-12-02. Do not modify README.

OWNED_FILES: tickets/PWAO-AUDIT-REPRO.md; tests/reference/pw-ao-audit-repro/**;
artifacts/sessions.json; artifacts/task_titles.json; artifacts/agents.json;
artifacts/visual-validation/pw-ao-audit-repro.*

Inputs: two original paddlewheel inputs (70-band cap), two 64-band-cap
variants (mixed variant limited to 20 iterations), four H2O controls.
UPFs remain external and are never committed.

Additional OWNED_FILES: crates/dft-engine/tests/pwao_hartree_diagnostic.rs.

Repair scope: crates/dft-physics/src/hartree.rs; crates/dft-engine/src/mixed_basis.rs. Add compensated Hartree evaluation for PW+AO; preserve existing oracle entry-point arithmetic. No tolerance changes.

Additional validation scope: crates/dft-cli/src/run.rs, test-only hash-cache clock fixture backport from Codex b613cf7e (PR #122). First full H200 gate reproduces its two known clock-domain failures; production cache code remains unchanged.

Integration gate repair (main 10ea9cd7): register BAANDI_CES_EXCHANGE centrally without bypassing the environment-read guard. Additional OWNED_FILES: crates/dft-cli/src/ces.rs; crates/dft-numerics/src/switches.rs; crates/dft-numerics/tests/all/switches.rs. Preserve CLI override precedence, aliases, invalid-value errors and in-memory default; environment-only registry scope.

Additional integration test file: crates/dft-cli/tests/all/run.rs. Update both exact switch inventory expectations from 80 to 81 for the explicitly registered CES override.

Dashboard verification record: artifacts/tests.json. Final integrated full gate exit 0, 1374 passed / 0 failed / 252 ignored; release diagnostics 2 passed.
