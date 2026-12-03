#!/bin/bash
set -u
root="$HOME/test/baandi-review-20261203/pr122"
cd "$root/src" || exit 90
export PATH="$HOME/test/baandi-codex-pwao-s1b-db110222/toolchain/1.99.1-x86_64-unknown-linux-gnu/bin:$PATH"
export CARGO_HOME="$HOME/test/baandi-codex-pwao-s1b-db110222/cargo-home"
export CARGO_TARGET_DIR="$root/target" CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=2 CARGO_INCREMENTAL=0
export BAANDI_TEST_TMP="$root/tmp" TMPDIR="$root/tmp" CHECK_SCCACHE=0 CHECK_TEST_JOBS=2
export RUST_TEST_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset RUSTC_WRAPPER
nice -n 10 cargo test --release -p dft-engine --lib mixed_basis::spin --no-run > "$root/logs/release-compile.log" 2>&1
rc=$?; echo "$rc" > "$root/logs/release-compile.exit"
exit "$rc"
