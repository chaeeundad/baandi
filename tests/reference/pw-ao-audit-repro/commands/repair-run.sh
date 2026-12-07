#!/usr/bin/env bash
set -u
root="$HOME/test/baandi-pwao-audit-45f5b1b6"
cd "$root/src"
export PATH="$HOME/test/baandi-codex-pwao-s1b-db110222/toolchain/1.99.1-x86_64-unknown-linux-gnu/bin:$PATH"
export CARGO_HOME="$HOME/test/baandi-codex-pwao-s1b-db110222/cargo-home" CARGO_TARGET_DIR="$root/target" CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=32 TMPDIR="$root/tmp"
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset RUSTC_WRAPPER
python3 - <<'PATCH'
from pathlib import Path
p=Path('crates/dft-engine/src/mixed_basis.rs')
s=p.read_text().replace('hartree::evaluate(', 'hartree::evaluate_compensated(')
p.write_text(s)
PATCH
cargo build --release -p dft-cli --bin baandi > "$root/logs/repair-build.log" 2>&1
rc=$?; echo "$rc" > "$root/logs/repair-build.exit"
if [ "$rc" != 0 ]; then exit "$rc"; fi
sha256sum "$root/target/release/baandi" > "$root/logs/repair-binary.sha256"
taskset -c 48 "$root/target/release/baandi" run "$root/inputs/paddle-40-80.toml" --output-dir "$root/results/paddle-40-80-repaired" > "$root/logs/repair-scf.log" 2>&1
rc=$?; echo "$rc" > "$root/logs/repair-scf.exit"
exit "$rc"
