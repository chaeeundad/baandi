# #208 offline integration, 2026-12-10

Written by: Codex (OpenAI Codex, local integration verifier).

Separate worktree branch: `codex/dftu208-main-20261210`. Main
`927b6ee85ce9db4aa690798e89a3ac1897f0deae` merges cleanly with Draft #208
`adcaf3cec1572ad294e5a89732ad1bc1a116f385`. Index tree before the local test overlay:
`b946ce7e15b54cc3561845423196b6c08ce70700`.
No merge commit was created during verification; the numerical pin remains
unchanged. This publication adds evidence only. The isolated index contains incoming main changes, not newly authored
root README/paper edits. Do not publish the whole index as a feature commit.

`config.rs` merged automatically. Inspection of its diff against both parents
retains #208's route guards and main's MD/phonon configuration. `run.rs` is
unchanged relative to the PR parent. Main's MD/phonon entry points and engine
ionic evaluator still reject Hubbard. Direct calls with both exact center
projector inputs reject at the earlier collinear guard, before output creation.
That is route rejection evidence, not execution of the deeper Hubbard guard.

## Executed locally

Using pinned Rust 1.99.1, offline/locked dependencies and two build jobs:

```sh
cargo test --offline --locked -p dft-cli --test hubbard_forces -p dft-physics --test hubbard_derivatives
cargo test --offline --locked -p dft-cli --test schema --test dftu208_main_guards
python3 -I scripts/tests/test_qe_hubbard_forces.py
cargo fmt --all --check
git diff --check
```

All exit 0. First command: CLI 2 pass/1 ignored, physics 3 pass/1 ignored.
Second: schema 11 pass; integration-only route test 1 pass covering four cases.
Python: six pass (also invoked by Rust). No real-material SCF was executed.
The integration-only test is archived byte-for-byte as
[`dftu208_main_guards.rs.txt`](dftu208_main_guards.rs.txt), because it uses main's
new MD/phonon modules and must not compile against the old PR parent alone.
Its SHA-256 and tested tree are recorded in [the receipt](main-integration-20261210.json).

Prior [PR CI](https://github.com/chaeeundad/baandi/actions/runs/48297468582)
passed for `adcaf3ce`. It does not establish CI coverage of this newer local
merge tree. This is targeted local integration verification, not a fresh full
workspace, external QE, MPI, stress, or Lean qualification. Existing full-suite
failure disclosures and original 85-SCF FD evidence are unchanged.

## Oracle gate

[Minimal same-projector proof and explicit-force protocol](qe-normalization-proof.md)
separates a reviewer convention note, runtime projector evidence and actual
active-U component output. No total-force substitution is allowed. The exact
QE runtime normalization/Lowdin set remains unproven; no SCF is scheduled.
This publication contains the verification evidence only, not the integrated
main tree. Draft #208 remains blocked on the QE oracle.

The external-UPF no-SCF normalization check also passed (4/4):

```sh
DFTU208_NC_DIR=/path/to/pinned/upfs cargo test --offline --locked -p dft-physics --test hubbard_derivatives -- --include-ignored --nocapture
```

Both UPF SHA-256 values were rechecked. Every radial/PW/Lowdin receipt row
matches the previous pinned-source result exactly, including ortho defect
2.22044605025870688e-15. This remains BAANDI-only evidence.

## Reconstruct the historical tested tree

From a checkout containing this evidence update and both pinned commits, choose
a fresh path and preserve the evidence path before entering the new worktree:

```sh
evidence_dir="$PWD/tests/reference/hubbard/serial-readiness"
integration_dir=/tmp/dftu208-replay-20261210
git worktree add --detach "$integration_dir" adcaf3cec1572ad294e5a89732ad1bc1a116f385
cd "$integration_dir"
git merge --no-commit --no-ff 927b6ee85ce9db4aa690798e89a3ac1897f0deae
git write-tree
# Require b946ce7e15b54cc3561845423196b6c08ce70700 before adding the overlay.
cp "$evidence_dir/dftu208_main_guards.rs.txt" crates/dft-cli/tests/dftu208_main_guards.rs
# Check SHA-256 against integration_test_sha256 in the receipt.
CARGO_BUILD_JOBS=2 cargo test --offline --locked -p dft-cli --test schema --test dftu208_main_guards
```

The merge is deliberately uncommitted. A different tree is not the recorded
experiment. The commands require the pinned Rust toolchain and cached Cargo
dependencies; no installation, fetch, shared compute or QE execution is implied.
The local Rust binary path and original raw logs are intentionally not published.
