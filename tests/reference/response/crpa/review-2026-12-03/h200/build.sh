#!/bin/bash
set -eu
root="$HOME/test/baandi-review-20261203/pr69"
export PATH="$HOME/test/baandi-codex-pwao-s1b-db110222/toolchain/1.99.1-x86_64-unknown-linux-gnu/bin:/usr/local/mpi/bin:$PATH"
export CARGO_HOME="$HOME/test/baandi-codex-pwao-s1b-db110222/cargo-home"
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=8 CARGO_INCREMENTAL=0
export TMPDIR="$root/tmp" MPICC=/usr/local/mpi/bin/mpicc
unset RUSTC_WRAPPER
for arm in baseline candidate; do
 mkdir -p "$root/$arm"
 tar -xzf "$root/$arm.tar.gz" -C "$root/$arm"
 cd "$root/$arm"
 export CARGO_TARGET_DIR="$root/target-$arm"
 set +e
 nice -n 10 cargo build --release -p dft-cli --bin baandi --features mpi > "$root/logs/build-$arm.log" 2>&1
 rc=$?; echo "$rc" > "$root/logs/build-$arm.exit"
 set -e
 [ "$rc" = 0 ] || exit "$rc"
 sha256sum "$CARGO_TARGET_DIR/release/baandi" > "$root/logs/binary-$arm.sha256"
done
