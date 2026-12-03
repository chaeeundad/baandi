#!/bin/bash
# Author: Codex. Gates for production candidate; diagnostic markers excluded.
set -eu
root="$HOME/test/baandi-142-63d53caf"
mkdir -p "$root/candidate-src" "$root/gate-tmp"
tar -xf "$root/source.tar" -C "$root/candidate-src"
cp "$root/candidate-driver.rs" "$root/candidate-src/crates/dft-engine/src/refscf/driver.rs"
cd "$root/candidate-src"
export PATH="$HOME/test/baandi-codex-pwao-s1b-db110222/toolchain/1.99.1-x86_64-unknown-linux-gnu/bin:$PATH"
export CARGO_HOME="$HOME/test/baandi-codex-pwao-s1b-db110222/cargo-home" CARGO_TARGET_DIR="$root/target" CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=12 CARGO_INCREMENTAL=0
export BAANDI_TEST_TMP="$root/gate-tmp" TMPDIR="$root/gate-tmp" CHECK_SCCACHE=0 CHECK_TEST_JOBS=4
unset RUSTC_WRAPPER
sha256sum crates/dft-engine/src/refscf/driver.rs > "$root/logs/gate-source.sha256"
set +e
nice -n 10 taskset -c 80-91 bash scripts/check.sh dft-engine > "$root/logs/check-engine.log" 2>&1
rc=$?; echo "$rc" > "$root/logs/check-engine.exit"
if [ "$rc" != 0 ]; then exit "$rc"; fi
nice -n 10 taskset -c 80-91 bash scripts/check.sh full > "$root/logs/check-full.log" 2>&1
rc=$?; echo "$rc" > "$root/logs/check-full.exit"
exit "$rc"
