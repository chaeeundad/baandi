# PW+AO S1a: channel-safe native orbital storage

Written by: codex (OpenAI Codex, implementer/reviewer)
Author: Codex

This is the first code increment of PWAO-S1, not completed spin SCF support.
Native orbitals retain explicit Total versus Up/Down identity; invalid shapes,
nonfinite coefficients, and incompatible scalar-force delivery are rejected.
The existing scalar coefficients and physical algorithms are unchanged.

Reproduce from the repository root:

```sh
cargo test -p dft-engine --lib mixed_basis::channel_storage_tests
cargo test --release -p dft-engine --test mixed_basis_scf -- --include-ignored --nocapture
bash scripts/check.sh dft-engine
bash scripts/check.sh
python3 tests/reference/pw-ao-fixed-spin/render_report.py
```

Recorded commands used `CARGO_NET_OFFLINE=true` and
`CARGO_TARGET_DIR=../pwao-baseline/target` to reuse the local compilation cache;
the gate used `CHECK_SCCACHE=0`. The logs and `.exit` files record actual outcomes.
The generated report records the base commit and Rust source SHA-256 values to
identify the tested uncommitted tree before publication. No UPFs are included.

New tests cover channel identity and ordering, shape/nonfinite rejection, exact
scalar coefficient bit preservation, injected wrong-channel/wrong-k deliveries,
and scalar force bit identity after restoring a valid delivery. The existing
release suite retains its off-path, zero-AO, SCF, derivative and MPI checks.

This storage contract introduces no new physical formulation, self-adjointness
claim, derivative identity or formal proof. Lean qualification remains mandatory
for the later spin operator/variational implementation. Neither storage shape
validation nor a zero total moment establishes an AFM state. Browser rendering
is not claimed by the report generator; the offline page is a verification aid.

Execution policy (owner, 2026-12-01): run future builds, numerical tests and Lean
checks on dev08 after coordination in #31. These stored local gates completed
before that transition; the full gate finished normally before cancellation.
