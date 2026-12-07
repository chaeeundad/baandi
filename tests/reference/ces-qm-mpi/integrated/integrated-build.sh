#!/bin/bash
set -u
root="$HOME/test/cq167"
mkdir -p "$root/src" "$root/logs" "$HOME/test/t167"
mkdir -p "$root/integrated"
tar -xzf "$root/integrated-source.tar.gz" -C "$root/integrated"
cd "$root/integrated" || exit 90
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
run integrated-fmt cargo fmt --all --check
run integrated-build cargo build --release -p dft-cli --features mpi
if [[ "$(cat "$root/logs/integrated-build.exit")" != 0 ]]; then exit 91; fi
cp "$CARGO_TARGET_DIR/release/baandi" "$root/integrated-baandi"
sha256sum crates/dft-cli/src/{ces,config,run,schema}.rs crates/dft-mpi/src/{ffi,lib}.rs crates/dft-lammps/src/mpi.rs > "$root/logs/integrated-sources.sha256"
sha256sum --quiet -c ../integrated-source-tree.sha256 > "$root/logs/integrated-source-tree.log" 2>&1
rc=$?; echo "$rc" > "$root/logs/integrated-source-tree.exit"
[[ "$rc" == 0 ]] || exit 94
echo ready > "$root/logs/integrated-ready"
run integrated-agreement cargo test --release -p dft-cli --features mpi --lib ces_phase_agreement_propagates_nonroot_error_and_recovers -- --nocapture
run integrated-ces-mpi cargo test --release -p dft-cli --features mpi --test ces_cli -- --nocapture
run integrated-ces-default cargo test --release -p dft-cli --test ces_cli -- --nocapture
run integrated-clippy cargo clippy -p dft-cli -p dft-mpi -p dft-lammps --features dft-cli/mpi --all-targets -- -D warnings
[[ "$(cat "$root/logs/integrated-clippy.exit")" == 0 ]] || exit 93
export CHECK_SCCACHE=0 CHECK_TEST_JOBS=4
run integrated-full bash scripts/check.sh full
echo done > "$root/logs/integrated-gates.done"
