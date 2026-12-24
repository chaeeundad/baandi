#!/bin/bash
V=/home/ec2-user/baandi-validation/work/claude-main-realupf-bb294cf8
export RUSTUP_HOME=/home/ec2-user/baandi-validation/toolchain/rustup CARGO_HOME=$V/cargo-home
export PATH=/home/ec2-user/baandi-validation/toolchain/cargo/bin:$PATH CARGO_TARGET_DIR=$V/target TMPDIR=$V/tmp CARGO_BUILD_JOBS=8
cd $V/src
echo "start $(date -Is) commit $(git rev-parse HEAD) dirty $(git status --short | wc -l) $(rustc --version)"
flock -w 1800 /home/ec2-user/baandi-validation/setup/compute-admission.lock taskset -c 8-15 cargo test --release -p dft-engine --test uspp_paw_symmetry_real --no-run 2>&1 | tail -5
echo build_rc=${PIPESTATUS[0]}
ls $V/target/release/deps/ | grep -E '^uspp_paw_symmetry_real-[0-9a-f]+$' | while read b; do sha256sum $V/target/release/deps/$b; done
echo "end $(date -Is)"
