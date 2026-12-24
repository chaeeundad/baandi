#!/bin/bash
# clippy, regression tests, CLI real test (spec section 11). Cores 8,10,11 (9 busy).
set -u
source ~/baandi-validation/work/claude-main-symderiv-b6df0274/env.sh
export RAYON_NUM_THREADS=1
cd $W/src
O=$W/out2; C="taskset -c 8,10,11"
guard() { free=$(df -BG --output=avail / | tail -1 | tr -dc 0-9); echo "df avail ${free}G"; [ "$free" -ge 10 ] || { echo "ABORT: disk"; exit 3; }; }
echo "== $(date -u +%FT%TZ) head $(git rev-parse HEAD) diff $(sha256sum $W/laneB-symderiv.diff | cut -c1-64)"
cargo fmt --all -- --check; echo "fmt rc=$?"
guard
$C cargo clippy -q --release -p dft-engine -p dft-cli --all-targets -- -D warnings 2>&1 | tail -40; echo "clippy rc=${PIPESTATUS[0]}"
guard
$C cargo test --release -p dft-engine --test uspp_paw_derivatives --test uspp_paw_symmetry_real --test paw_scf --test uspp_scf --test refscf_forces 2>&1 | grep -E "^test result|FAILED|panicked|Running" ; echo "engine-tests rc=${PIPESTATUS[0]}"
guard
$C cargo test --release -p dft-engine --lib -- forces stress uspp symmetry 2>&1 | grep -E "^test result|FAILED|panicked" ; echo "engine-lib rc=${PIPESTATUS[0]}"
guard
$C cargo test --release -p dft-cli --test uspp_cli --test paw_cli --test uspp_paw_derivatives_cli --test forces --test grid_symmetry 2>&1 | grep -E "^test result|FAILED|panicked|Running" ; echo "cli-tests rc=${PIPESTATUS[0]}"
guard
$C cargo test --release -p dft-cli --test uspp_paw_symmetry_cli_real -- --ignored --nocapture 2>&1 | grep -vE "^\s*$" | tail -30; echo "cli-real rc=${PIPESTATUS[0]}"
E=$(ls -t $W/target/release/deps/uspp_paw_symmetry_real-* | grep -v '\.d$' | head -1); sha256sum $E
taskset -c 10 env BAANDI_SYM_REAL_C3_KINDS=uspp $E --ignored --nocapture --test-threads=1 2>&1 | grep -E "^test |^test result|panicked|^\{" | cut -c1-400; echo "c3-control-regression rc=${PIPESTATUS[0]}"
for b in dft_cli uspp_paw_symmetry_cli_real; do ls -t $W/target/release/deps/$b-* 2>/dev/null | grep -v '\.d$' | head -1 | xargs -r sha256sum; done; sha256sum $W/target/release/dft-cli
guard; du -sh $W/target
echo "CHECK DONE $(date -u +%FT%TZ)"
