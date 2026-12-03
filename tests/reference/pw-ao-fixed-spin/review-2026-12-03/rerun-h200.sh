#!/bin/bash
set -u
root="$HOME/test/baandi-review-20261203/pr122"
while [ ! -f "$root/logs/engine.exit" ]; do sleep 10; done
cp "$root/logs/engine.log" "$root/logs/engine-attempt1-missing-paw.log"
cp "$root/logs/engine.exit" "$root/logs/engine-attempt1.exit"
cp "$root/fixed-spin.rs" "$root/src/crates/dft-engine/src/mixed_basis/spin.rs"
sha256sum "$root/src/crates/dft-engine/src/mixed_basis/spin.rs" > "$root/logs/fixed-spin.sha256"
cd "$root/src" || exit 90
export PATH="$HOME/test/baandi-codex-pwao-s1b-db110222/toolchain/1.99.1-x86_64-unknown-linux-gnu/bin:$PATH"
export CARGO_HOME="$HOME/test/baandi-codex-pwao-s1b-db110222/cargo-home"
export CARGO_TARGET_DIR="$root/target" CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=2 CARGO_INCREMENTAL=0
export BAANDI_TEST_TMP="$root/tmp" TMPDIR="$root/tmp" CHECK_SCCACHE=0 CHECK_TEST_JOBS=2
export RUST_TEST_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset RUSTC_WRAPPER
run() {
 local name="$1"; shift
 date -u +%FT%TZ > "$root/logs/$name.started"
 nice -n 10 "$@" > "$root/logs/$name.log" 2>&1
 local rc=$?; echo "$rc" > "$root/logs/$name.exit"
 return "$rc"
}
run engine bash scripts/check.sh dft-engine || exit $?
run spin cargo test --release -p dft-engine --lib mixed_basis::spin -- --include-ignored --nocapture || exit $?
run mixed cargo test --release -p dft-engine --test mixed_basis_scf -- --include-ignored --nocapture || exit $?
run cli bash scripts/check.sh dft-cli
