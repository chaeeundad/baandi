#!/bin/bash
# Author: Codex. Diagnostic copy only; preserve immutable production baseline.
set -eu
root="$HOME/test/baandi-142-63d53caf"
mkdir -p "$root/bin" "$root/profile-src"
cp "$root/target/release/baandi" "$root/bin/baandi-baseline"
tar -xf "$root/source.tar" -C "$root/profile-src"
python3 "$root/instrument_phases.py" "$root/profile-src" > "$root/logs/instrument.log"
cd "$root/profile-src"
export PATH="$HOME/test/baandi-codex-pwao-s1b-db110222/toolchain/1.99.1-x86_64-unknown-linux-gnu/bin:$PATH"
export CARGO_HOME="$HOME/test/baandi-codex-pwao-s1b-db110222/cargo-home" CARGO_TARGET_DIR="$root/target" CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=12 TMPDIR="$root/tmp"
unset RUSTC_WRAPPER
set +e
nice -n 10 cargo build --release -p dft-cli --bin baandi > "$root/logs/profile-build.log" 2>&1
rc=$?; echo "$rc" > "$root/logs/profile-build.exit"
if [ "$rc" != 0 ]; then exit "$rc"; fi
cp "$root/target/release/baandi" "$root/bin/baandi-profile"
sha256sum "$root/bin/baandi-profile" > "$root/logs/profile-binary.sha256"
python3 "$root/sample_rss.py" "$root" water1 --binary "$root/bin/baandi-profile" --label water1-profile --cpu 92 --limit 600 > "$root/logs/water1-profile-wrapper.log" 2>&1
