#!/bin/bash
# Author: Codex. Baseline source only, isolated H200 task directory.
set -u
root="$HOME/test/baandi-142-63d53caf"
mkdir -p "$root/src" "$root/logs" "$root/tmp" "$root/pseudo"
tar -xf "$root/source.tar" -C "$root/src"
cd "$root/src"
export PATH="$HOME/test/baandi-codex-pwao-s1b-db110222/toolchain/1.99.1-x86_64-unknown-linux-gnu/bin:$PATH"
export CARGO_HOME="$HOME/test/baandi-codex-pwao-s1b-db110222/cargo-home" CARGO_TARGET_DIR="$root/target" CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=12 TMPDIR="$root/tmp"
unset RUSTC_WRAPPER
nice -n 10 cargo build --release -p dft-cli --bin baandi > "$root/logs/build.log" 2>&1
rc=$?; echo "$rc" > "$root/logs/build.exit"
if [ "$rc" = 0 ]; then sha256sum "$root/target/release/baandi" > "$root/logs/binary.sha256"; fi
exit "$rc"
