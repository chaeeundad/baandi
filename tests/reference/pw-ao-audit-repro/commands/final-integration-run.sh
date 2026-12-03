#!/usr/bin/env bash
set -u
root="$HOME/test/baandi-pwao-audit-45f5b1b6"
mkdir -p "$root/candidate"
while [ ! -f "$root/logs/integrated-diagnostic-final.exit" ]; do sleep 1; done
tar -xf "$root/inventory-fix.tar" -C "$root/candidate"
cd "$root/candidate"
export PATH="$HOME/test/baandi-codex-pwao-s1b-db110222/toolchain/1.99.1-x86_64-unknown-linux-gnu/bin:$PATH"
export CARGO_HOME="$HOME/test/baandi-codex-pwao-s1b-db110222/cargo-home" CARGO_TARGET_DIR="$HOME/test/baandi-codex-pwao-s1b-db110222/target" CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=32 TMPDIR="$root/tmp"
export CHECK_TEST_JOBS=12 RUST_TEST_THREADS=4 RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export BAANDI_TEST_TMP="$root/tmp" XDG_CACHE_HOME="$root/cache" XDG_CONFIG_HOME="$root/config" XDG_DATA_HOME="$root/data" MPLCONFIGDIR="$root/matplotlib"
unset RUSTC_WRAPPER
bash scripts/check.sh > "$root/logs/final-integrated-check.log" 2>&1
rc=$?; echo "$rc" > "$root/logs/final-integrated-check.exit"
export PWAO_DENSITY_BIN="$root/results/paddle-40-80/density.bin"
cargo test --release -p dft-engine --test pwao_hartree_diagnostic -- --ignored --nocapture > "$root/logs/final-integrated-diagnostic.log" 2>&1
rc=$?; echo "$rc" > "$root/logs/final-integrated-diagnostic.exit"
