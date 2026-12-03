#!/bin/bash
set -u
root="$HOME/test/baandi-review-20261203/pr153-main-integration"
while [ ! -f "$root/logs/main-env.exit" ]; do sleep 5; done
mkdir -p "$root/candidate" "$root/tmp"
tar -xzf "$root/candidate.tar.gz" -C "$root/candidate"
cd "$root/candidate" || exit 90
export PATH="$HOME/test/baandi-codex-pwao-s1b-db110222/toolchain/1.99.1-x86_64-unknown-linux-gnu/bin:/usr/local/mpi/bin:$PATH"
export CARGO_HOME="$HOME/test/baandi-codex-pwao-s1b-db110222/cargo-home"
export CARGO_TARGET_DIR="$HOME/test/baandi-142-63d53caf/target"
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=4 CARGO_INCREMENTAL=0 BAANDI_TEST_TMP="$root/tmp" TMPDIR="$root/tmp"
export CHECK_SCCACHE=0 CHECK_TEST_JOBS=3 RUST_TEST_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPICC=/usr/local/mpi/bin/mpicc
unset RUSTC_WRAPPER
nice -n 10 cargo test --release -p dft-numerics --test all switches::no_baandi_env_reads_outside_switches_module -- --exact --nocapture > "$root/logs/candidate-env.log" 2>&1
echo "$?" > "$root/logs/candidate-env.exit"
timeout 3600 nice -n 10 bash scripts/check.sh full > "$root/logs/candidate-full.log" 2>&1
echo "$?" > "$root/logs/candidate-full.exit"
echo done > "$root/logs/done"
