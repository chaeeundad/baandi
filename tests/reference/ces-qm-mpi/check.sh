#!/bin/bash
set -u
root="$HOME/test/cq167"
mkdir -p "$root/src" "$root/logs" "$HOME/test/t167"
tar -xzf "$root/source.tar.gz" -C "$root/src"
cd "$root/src" || exit 90
export PATH="$HOME/test/baandi-codex-pwao-s1b-db110222/toolchain/1.99.1-x86_64-unknown-linux-gnu/bin:/usr/local/mpi/bin:$PATH"
export CARGO_HOME="$HOME/test/baandi-codex-pwao-s1b-db110222/cargo-home"
export CARGO_TARGET_DIR="$HOME/test/baandi-review-20261203/pr122/target"
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=4 CARGO_INCREMENTAL=0
export BAANDI_TEST_TMP="$HOME/test/t167" TMPDIR="$HOME/test/t167" MPICC=/usr/local/mpi/bin/mpicc
export RUST_TEST_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset RUSTC_WRAPPER
run() {
 local name="$1"; shift
 timeout 1800 nice -n 10 "$@" > "$root/logs/$name.log" 2>&1
 local rc=$?; echo "$rc" > "$root/logs/$name.exit"
}
run scope cargo test --release -p dft-engine --lib root_only_scope_restores_exact_communicator_after_error_and_unwind -- --nocapture
run ces-default cargo test --release -p dft-cli --test ces_cli -- --nocapture
run ces-mpi cargo test --release -p dft-cli --features mpi --test ces_cli -- --nocapture
run fmt cargo fmt --all -- --check
run clippy cargo clippy -p dft-engine -p dft-cli --features dft-cli/mpi --all-targets -- -D warnings
echo done > "$root/logs/done"
