#!/bin/bash
# Author: Codex. Isolated single-allocation-lifetime candidate, unchanged baseline.
set -eu
root=/scr/mino/rustdft/codex-pw-rss142-63d53caf
mkdir -p "$root/candidate-src"
tar -xf "$root/source.tar" -C "$root/candidate-src"
cp "$root/candidate-driver.rs" "$root/candidate-src/crates/dft-engine/src/refscf/driver.rs"
cd "$root/candidate-src"
source /home/mino/rustdft_p6/toolchain/env.sh
export CARGO_HOME=/scr/mino/gate/cargo-home CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=3 CARGO_INCREMENTAL=0 CARGO_TERM_COLOR=never
export CARGO_TARGET_DIR=/scr/mino/rustdft/codex-pr59-080690b2-20261130/target-release
export BAANDI_TEST_TMP="$root/tmp" TMPDIR="$root/tmp"
unset RUSTC_WRAPPER
set +e
nice -n 10 taskset -c 37-39 cargo build --release --locked -p dft-cli --bin baandi > "$root/logs/candidate-build.log" 2>&1
rc=$?; echo "$rc" > "$root/logs/candidate-build.exit"
if [ "$rc" != 0 ]; then exit "$rc"; fi
cp "$CARGO_TARGET_DIR/release/baandi" "$root/bin/baandi-candidate"
sha256sum "$root/bin/baandi-candidate" "$root/candidate-driver.rs" > "$root/logs/candidate-binary.sha256"
