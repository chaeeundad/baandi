#!/bin/bash
set -u
root="$HOME/test/baandi-review-20261203/pr122-integration"
mkdir -p "$root/logs-warm" "$root/tmp-warm"
cd "$root/src" || exit 90
export PATH="$HOME/test/baandi-codex-pwao-s1b-db110222/toolchain/1.99.1-x86_64-unknown-linux-gnu/bin:$PATH"
export CARGO_HOME="$HOME/test/baandi-codex-pwao-s1b-db110222/cargo-home"
export CARGO_TARGET_DIR="$HOME/test/baandi-review-20261203/pr122/target" CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=4 CARGO_INCREMENTAL=0
export BAANDI_TEST_TMP="$root/tmp-warm" TMPDIR="$root/tmp-warm" CHECK_SCCACHE=0 CHECK_TEST_JOBS=3
export RUST_TEST_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset RUSTC_WRAPPER
run() {
 local name="$1"; shift
 date -u +%FT%TZ > "$root/logs-warm/$name.started"
 timeout 1800 nice -n 10 "$@" > "$root/logs-warm/$name.log" 2>&1
 local rc=$?; echo "$rc" > "$root/logs-warm/$name.exit"
 return "$rc"
}
run gate bash scripts/check.sh fast dft-engine dft-cli
echo done > "$root/logs-warm/done"
