#!/bin/bash
set -u
root="$HOME/test/cq167/review"
while [[ ! -f "$root/main-build.done" ]]; do sleep 2; done
mkdir -p "$root/candidate" "$root/logs" "$HOME/test/t167"
tar -xzf "$root/candidate.tar.gz" -C "$root/candidate"
cd "$root/candidate" || exit 90
export PATH="$HOME/test/baandi-codex-pwao-s1b-db110222/toolchain/1.99.1-x86_64-unknown-linux-gnu/bin:/usr/local/mpi/bin:$PATH"
export CARGO_HOME="$HOME/test/baandi-codex-pwao-s1b-db110222/cargo-home" CARGO_TARGET_DIR="$HOME/test/baandi-review-20261203/pr122/target"
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=4 CARGO_INCREMENTAL=0 MPICC=/usr/local/mpi/bin/mpicc
export BAANDI_TEST_TMP="$HOME/test/t167" TMPDIR="$HOME/test/t167" RUST_TEST_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset RUSTC_WRAPPER
run() { local name="$1"; shift; timeout 1800 nice -n 10 "$@" > "$root/logs/$name.log" 2>&1; local rc=$?; echo "$rc" > "$root/logs/$name.exit"; }
sha256sum --quiet -c ../candidate-source.sha256 > "$root/logs/candidate-source.log" 2>&1
rc=$?; echo "$rc" > "$root/logs/candidate-source.exit"; [[ "$rc" == 0 ]] || exit 91
# Archive mtimes can predate shared Cargo artifacts: force workspace source recompilation.
python3 - <<'PY_TOUCH'
from pathlib import Path
import os
for p in Path('crates').rglob('*.rs'):
    os.utime(p, None)
PY_TOUCH
run candidate-mpi-build cargo build --release -p dft-cli --features mpi
[[ "$(cat "$root/logs/candidate-mpi-build.exit")" == 0 ]] || exit 92
cp "$CARGO_TARGET_DIR/release/baandi" "$root/candidate-mpi-baandi"
echo ready > "$root/candidate-mpi.ready"
run candidate-mpi-mocks cargo test --release -p dft-cli --features mpi --test ces_cli -- --nocapture
run candidate-default-build cargo build --release -p dft-cli
[[ "$(cat "$root/logs/candidate-default-build.exit")" == 0 ]] || exit 93
cp "$CARGO_TARGET_DIR/release/baandi" "$root/candidate-default-baandi"
echo ready > "$root/candidate-default.ready"
run candidate-default-mocks cargo test --release -p dft-cli --test ces_cli -- --nocapture
run candidate-clippy cargo clippy -p dft-cli --features mpi --all-targets -- -D warnings
export CHECK_SCCACHE=0 CHECK_TEST_JOBS=4
run candidate-full bash scripts/check.sh full
echo done > "$root/candidate-build.done"
