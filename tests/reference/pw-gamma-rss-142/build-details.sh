#!/bin/bash
# Author: Codex. Never overwrite either baseline or coarse diagnostic binary.
set -eu
root="$HOME/test/baandi-142-63d53caf"
mkdir -p "$root/detail-src"
tar -xf "$root/source.tar" -C "$root/detail-src"
python3 "$root/instrument_phases.py" "$root/detail-src"
python3 "$root/instrument_details.py" "$root/detail-src"
cd "$root/detail-src"
export PATH="$HOME/test/baandi-codex-pwao-s1b-db110222/toolchain/1.99.1-x86_64-unknown-linux-gnu/bin:$PATH"
export CARGO_HOME="$HOME/test/baandi-codex-pwao-s1b-db110222/cargo-home" CARGO_TARGET_DIR="$root/target" CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=4 TMPDIR="$root/tmp"
unset RUSTC_WRAPPER
set +e
nice -n 10 taskset -c 88-91 cargo build --release -p dft-cli --bin baandi > "$root/logs/detail-build.log" 2>&1
rc=$?; echo "$rc" > "$root/logs/detail-build.exit"
if [ "$rc" != 0 ]; then exit "$rc"; fi
cp "$root/target/release/baandi" "$root/bin/baandi-detail"
sha256sum "$root/bin/baandi-detail" > "$root/logs/detail-binary.sha256"
