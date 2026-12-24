#!/bin/bash
G=/home/ec2-user/baandi-validation/work/claude-main-control-gate-ef593bde
export RUSTUP_HOME=/home/ec2-user/baandi-validation/toolchain/rustup CARGO_HOME=$G/cargo-home
export PATH=/home/ec2-user/baandi-validation/toolchain/cargo/bin:$PATH CARGO_TARGET_DIR=$G/target TMPDIR=$G/tmp CARGO_BUILD_JOBS=4
cd $G/src
T="taskset -c 22-25"
echo "start $(date -Is) base bb294cf8 + patch $(sha256sum ../control-gate-ef593bde.patch | cut -c1-16) $(rustc --version)"
$T cargo fmt --all -- --check; echo fmt_rc=$?
$T cargo clippy -p dft-engine --all-targets -- -D warnings 2>&1 | tail -3; echo clippy_rc=${PIPESTATUS[0]}
echo '== feature leak: production dependency graph of dft-cli (normal edges only)'
$T cargo tree -p dft-cli -e normal,features -i dft-engine 2>/dev/null | grep -c symmetry-test-controls; echo leak_check_done
$T cargo build -p dft-cli 2>&1 | tail -1; echo cli_build_rc=${PIPESTATUS[0]}
$T cargo test -p dft-engine --lib 2>&1 | grep -E '^test result|FAILED|panicked' ; echo lib_rc=${PIPESTATUS[0]}
$T cargo test -p dft-engine --test paw_scf 2>&1 | grep -E '^test |^test result|panicked'; echo paw_rc=${PIPESTATUS[0]}
echo "end $(date -Is)"
