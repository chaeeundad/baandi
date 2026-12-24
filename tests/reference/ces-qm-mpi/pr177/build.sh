#!/bin/bash
set -u
r="$HOME/test/cq177-validation"; mkdir -p "$r/src" "$r/logs"
tar -xzf "$r/source.tar.gz" -C "$r/src"
cd "$r/src" || exit 90
sha256sum --quiet -c ../source.sha256 > ../logs/source.log 2>&1
rc=$?; echo "$rc" > ../logs/source.exit; [[ "$rc" == 0 ]] || exit 91
export PATH="$HOME/test/baandi-codex-pwao-s1b-db110222/toolchain/1.99.1-x86_64-unknown-linux-gnu/bin:/usr/local/mpi/bin:$PATH"
export CARGO_HOME="$HOME/test/baandi-codex-pwao-s1b-db110222/cargo-home" CARGO_TARGET_DIR="$HOME/test/baandi-review-20261203/pr122/target"
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=4 CARGO_INCREMENTAL=0 MPICC=/usr/local/mpi/bin/mpicc
export BAANDI_TEST_TMP="$HOME/test/t177" TMPDIR="$HOME/test/t177" RUST_TEST_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$TMPDIR"; unset RUSTC_WRAPPER
python3 - <<'PY'
from pathlib import Path
import os
for p in Path('crates').rglob('*.rs'):os.utime(p,None)
PY
run() { local name="$1"; shift; timeout --kill-after=10 1800 nice -n 10 "$@" > "$r/logs/$name.log" 2>&1; echo "$?" > "$r/logs/$name.exit"; }
run build cargo build --release -p dft-cli --features mpi
[[ "$(cat "$r/logs/build.exit")" == 0 ]] || exit 92
cp "$CARGO_TARGET_DIR/release/baandi" "$r/baandi"
run adjoint-test cargo test --release -p dft-physics --lib induction_central_fd_field_and_bound_charge_are_exact_discrete_adjoints_on_triclinic_cell -- --nocapture
run real python3 -I "$r/real.py"
run mpi-mocks cargo test --release -p dft-cli --features mpi --test ces_cli -- --nocapture
echo done > "$r/done"
