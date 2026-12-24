#!/bin/bash
set -u
r="$HOME/test/cq177-validation"
cd "$r/src" || exit 90
export PATH="$HOME/test/baandi-codex-pwao-s1b-db110222/toolchain/1.99.1-x86_64-unknown-linux-gnu/bin:/usr/local/mpi/bin:$PATH"
export CARGO_HOME="$HOME/test/baandi-codex-pwao-s1b-db110222/cargo-home" CARGO_TARGET_DIR="$HOME/test/baandi-review-20261203/pr122/target"
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=4 CARGO_INCREMENTAL=0 MPICC=/usr/local/mpi/bin/mpicc
export BAANDI_TEST_TMP="$HOME/test/t177" TMPDIR="$HOME/test/t177" RUST_TEST_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset RUSTC_WRAPPER
run() { local name="$1"; shift; timeout --kill-after=10 900 nice -n 10 "$@" > "$r/logs/$name.log" 2>&1; echo "$?" > "$r/logs/$name.exit"; }
run supplement-production-check cargo check -p dft-engine --no-default-features
run supplement-production-clippy cargo clippy -p dft-engine --no-default-features --all-targets -- -D warnings
run supplement-python python3 -I -m unittest discover -s python/baandi/tests -p test_qmmm_oracles.py -v
echo done > "$r/supplement.done"
