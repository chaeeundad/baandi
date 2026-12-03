#!/bin/bash
# Author: Codex. Baseline build on the same host as the existing QE reference.
set -u
root=/scr/mino/rustdft/codex-pw-rss142-63d53caf
mkdir -p "$root/src" "$root/logs" "$root/tmp" "$root/bin"
tar -xf "$root/source.tar" -C "$root/src"
cd "$root/src"
source /home/mino/rustdft_p6/toolchain/env.sh
export CARGO_HOME=/scr/mino/gate/cargo-home CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=4 CARGO_INCREMENTAL=0 CARGO_TERM_COLOR=never
export CARGO_TARGET_DIR=/scr/mino/rustdft/codex-pr59-080690b2-20261130/target-release
export BAANDI_TEST_TMP="$root/tmp" TMPDIR="$root/tmp"
unset RUSTC_WRAPPER
nice -n 10 cargo build --release --locked -p dft-cli --bin baandi > "$root/logs/build.log" 2>&1
rc=$?; echo "$rc" > "$root/logs/build.exit"
if [ "$rc" = 0 ]; then cp "$CARGO_TARGET_DIR/release/baandi" "$root/bin/baandi-baseline"; sha256sum "$root/bin/baandi-baseline" > "$root/logs/binary.sha256"; fi
exit "$rc"
