#!/bin/bash
set -u
root="$HOME/test/baandi-review-20261203/pr69"
mkdir -p "$root/integration-logs-attempt2"
cd "$root/integration"
export PATH="$HOME/test/baandi-codex-pwao-s1b-db110222/toolchain/1.99.1-x86_64-unknown-linux-gnu/bin:/usr/local/mpi/bin:$PATH"
export CARGO_HOME="$HOME/test/baandi-codex-pwao-s1b-db110222/cargo-home"
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=8 CARGO_INCREMENTAL=0
export TMPDIR="$root/tmp" MPICC=/usr/local/mpi/bin/mpicc CARGO_TARGET_DIR="$root/target-candidate"
unset RUSTC_WRAPPER
nice -n 10 cargo test --release -p dft-engine --test response_crpa > "$root/integration-logs-attempt2/response.log" 2>&1
echo "$?" > "$root/integration-logs-attempt2/response.exit"
nice -n 10 cargo test --release -p dft-engine --doc crpa_projected > "$root/integration-logs-attempt2/doc.log" 2>&1
echo "$?" > "$root/integration-logs-attempt2/doc.exit"
nice -n 10 cargo check --release -p dft-cli --features mpi > "$root/integration-logs-attempt2/cli.log" 2>&1
echo "$?" > "$root/integration-logs-attempt2/cli.exit"
echo done > "$root/integration-logs-attempt2/done"
