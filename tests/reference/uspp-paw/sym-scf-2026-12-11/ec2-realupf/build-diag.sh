#!/bin/bash
V=/home/ec2-user/baandi-validation/work/claude-main-realupf-bb294cf8
export RUSTUP_HOME=/home/ec2-user/baandi-validation/toolchain/rustup CARGO_HOME=$V/cargo-home
export PATH=/home/ec2-user/baandi-validation/toolchain/cargo/bin:$PATH CARGO_TARGET_DIR=$V/target-diag TMPDIR=$V/tmp CARGO_BUILD_JOBS=8
cd $V/src-diag
echo "start $(date -Is) base bb294cf8 (git archive) + tests/uspp_paw_symmetry_real_diag.rs sha256 $(sha256sum crates/dft-engine/tests/uspp_paw_symmetry_real_diag.rs | cut -c1-64)"
taskset -c 16-23 cargo test --release -p dft-engine --test uspp_paw_symmetry_real_diag --no-run 2>&1 | grep -vE 'present in multiple|manifest' | tail -30
echo build_rc=${PIPESTATUS[0]}
for b in $(ls $V/target-diag/release/deps/ | grep -E '^uspp_paw_symmetry_real_diag-[0-9a-f]+$'); do sha256sum $V/target-diag/release/deps/$b; done
echo "end $(date -Is)"
