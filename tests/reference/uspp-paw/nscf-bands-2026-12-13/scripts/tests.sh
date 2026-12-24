#!/bin/bash
# fmt, clippy, build and run the targeted tests (release, cores 12-15)
source ~/baandi-validation/work/claude-main-nscf-b6df0274/env.sh
L=../out/tests.log
{
echo "== $(date -Is) head $(git rev-parse --short HEAD) diff $(sha256sum ../nscf.diff | cut -c1-12)"
df -h / | tail -1
cargo fmt --all -- --check >/dev/null 2>&1; echo "fmt rc=$?"
taskset -c 12-15 cargo clippy -q --release -p dft-engine -p dft-cli --all-targets -- -D warnings 2>&1 | tail -30; echo "clippy rc=${PIPESTATUS[0]}"
taskset -c 12-15 cargo build -q --release -p dft-cli 2>&1 | tail -3; echo "build-cli rc=${PIPESTATUS[0]}"
echo "binary $(sha256sum $CARGO_TARGET_DIR/release/dft-cli | cut -c1-64)"
echo "== engine uspp_paw_nscf (all, incl. ignored)"
taskset -c 12-15 cargo test -q --release -p dft-engine --test uspp_paw_nscf -- --include-ignored --nocapture --test-threads=1 2>&1 | grep -v "^$"; echo "engine-test rc=${PIPESTATUS[0]}"
echo "== cli uspp_paw_bands_cli (all, incl. ignored)"
taskset -c 12-15 cargo test -q --release -p dft-cli --test uspp_paw_bands_cli -- --include-ignored --nocapture --test-threads=1 2>&1 | grep -v "^$"; echo "cli-test rc=${PIPESTATUS[0]}"
echo "== cli uspp_cli"
taskset -c 12-15 cargo test -q --release -p dft-cli --test uspp_cli -- --nocapture --test-threads=1 2>&1 | grep -E "test result|FAILED|panicked|rejection"; echo "uspp-cli-test rc=${PIPESTATUS[0]}"
df -h / | tail -1
echo DONE
} > $L 2>&1
