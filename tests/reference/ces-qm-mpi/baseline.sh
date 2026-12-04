#!/bin/bash
set -u
root="$HOME/test/cq167"
mkdir -p "$root/src" "$root/logs" "$HOME/test/t167"
while [[ ! -f "$root/logs/full.done" ]]; do sleep 5; done
mkdir -p "$root/base"
tar -xzf "$root/base.tar.gz" -C "$root/base"
cd "$root/base" || exit 90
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
export CHECK_SCCACHE=0 CHECK_TEST_JOBS=2
# Force fresh fingerprints: archive mtimes can predate the reused Cargo target.
touch crates/dft-cli/src/main.rs crates/dft-cli/src/ces.rs crates/dft-engine/src/parallel.rs
run baseline-mpi cargo test --release -p dft-cli --features mpi --test ces_cli mpi_rank1_ -- --nocapture
echo done > "$root/logs/baseline.done"
sha256sum "$CARGO_TARGET_DIR/release/baandi" > "$root/logs/baseline-binary.sha256"
