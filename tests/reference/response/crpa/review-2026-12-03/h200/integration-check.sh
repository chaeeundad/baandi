#!/bin/bash
set -u
root="$HOME/test/baandi-review-20261203/pr69"
mkdir -p "$root/integration" "$root/integration-logs"
tar -xzf "$root/integration.tar.gz" -C "$root/integration"
cd "$root/integration"
export PATH="$HOME/test/baandi-codex-pwao-s1b-db110222/toolchain/1.99.1-x86_64-unknown-linux-gnu/bin:/usr/local/mpi/bin:$PATH"
export CARGO_HOME="$HOME/test/baandi-codex-pwao-s1b-db110222/cargo-home"
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=8 CARGO_INCREMENTAL=0
export TMPDIR="$root/tmp" MPICC=/usr/local/mpi/bin/mpicc CARGO_TARGET_DIR="$root/target-candidate"
unset RUSTC_WRAPPER
nice -n 10 cargo test --release -p dft-engine --features mpi --test response_crpa > "$root/integration-logs/response.log" 2>&1
echo "$?" > "$root/integration-logs/response.exit"
nice -n 10 cargo test --release -p dft-engine --features mpi --doc crpa_projected > "$root/integration-logs/doc.log" 2>&1
echo "$?" > "$root/integration-logs/doc.exit"
nice -n 10 cargo check --release -p dft-cli --features mpi > "$root/integration-logs/cli.log" 2>&1
echo "$?" > "$root/integration-logs/cli.exit"
echo done > "$root/integration-logs/done"
