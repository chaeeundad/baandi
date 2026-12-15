#!/bin/bash
set -u
W=~/baandi-validation/work/claude-main-merge258-e74c2b99
export RUSTUP_HOME=/home/ec2-user/baandi-validation/toolchain/rustup PATH=/home/ec2-user/baandi-validation/toolchain/cargo/bin:$PATH
export CARGO_HOME=~/baandi-validation/work/claude-main-symc3-da501d8a/cargo-home CARGO_TARGET_DIR=$W/target-rel CARGO_BUILD_JOBS=4
mkdir -p /tmp/cm258s; export TMPDIR=/tmp/cm258s BAANDI_TEST_TMP=/tmp/cm258s RAYON_NUM_THREADS=1
export BAANDI_SYM_REAL_UPF_DIR=~/baandi-validation/work/claude-main-realupf-bb294cf8/pseudo
cd $W/src; O=$W/real2; mkdir -p $O
echo "== $(date -u +%FT%TZ) head $(git rev-parse HEAD) tree $(git rev-parse HEAD^{tree})"
taskset -c 8-15 cargo test --release -p dft-engine --test uspp_paw_symmetry_derivatives_real --test uspp_paw_symmetry_real --no-run 2>&1 | grep -E "Executable|error"; echo "build-engine rc=${PIPESTATUS[0]}"
taskset -c 8-15 cargo test --release -p dft-cli --test uspp_paw_symmetry_cli_real --test uspp_paw_bands_cli --no-run 2>&1 | grep -E "Executable|error"; echo "build-cli rc=${PIPESTATUS[0]}"
E=$(ls -t $CARGO_TARGET_DIR/release/deps/uspp_paw_symmetry_derivatives_real-* | grep -v "\.d$" | head -1)
R=$(ls -t $CARGO_TARGET_DIR/release/deps/uspp_paw_symmetry_real-* | grep -v "\.d$" | head -1)
C=$(ls -t $CARGO_TARGET_DIR/release/deps/uspp_paw_symmetry_cli_real-* | grep -v "\.d$" | head -1)
B=$(ls -t $CARGO_TARGET_DIR/release/deps/uspp_paw_bands_cli-* | grep -v "\.d$" | head -1)
sha256sum $E $R $C $B
job() { core=$1; shift; log=$1; shift; ( ulimit -v 16000000; echo "== $(date -u +%FT%TZ) core $core: $*"; taskset -c $core env "$@"; echo "rc=$?"; echo "== $(date -u +%FT%TZ) end" ) > $O/$log.log 2>&1; }
T="--ignored --nocapture --test-threads=1"
job 12 fd BAANDI_SYM_DERIV_KINDS=uspp,paw BAANDI_SYM_DERIV_FD_OUT=$O/fd.jsonl $E $T symmetry_on_energy_finite_differences &
( job 8 cases BAANDI_SYM_DERIV_CASES=uspp-si-distorted,paw-si-distorted,uspp-si-strained,paw-si-strained,uspp-mgo-distorted,paw-mgo-distorted BAANDI_SYM_DERIV_OUT=$O/cases.jsonl $E $T symmetry_derivatives_match_full_mesh ) &
job 9 uspp-mgo-c3 BAANDI_SYM_DERIV_CASES=uspp-mgo-c3 BAANDI_SYM_DERIV_CONTROLS=1 BAANDI_SYM_DERIV_OUT=$O/uspp-mgo-c3.jsonl $E $T symmetry_derivatives_match_full_mesh &
job 10 paw-mgo-c3 BAANDI_SYM_DERIV_CASES=paw-mgo-c3 BAANDI_SYM_DERIV_OUT=$O/paw-mgo-c3.jsonl $E $T symmetry_derivatives_match_full_mesh &
job 11 symreal $R $T &
( cd $W/src/crates/dft-cli && job 13 clireal BAANDI_SYM_CLI_KINDS=uspp,paw $C $T; job 13 bandscli $B --include-ignored --nocapture --test-threads=1 ) &
( job 14 paw-c3-controls BAANDI_SYM_DERIV_THRESHOLD_RY=1e-13 BAANDI_SYM_DERIV_CASES=paw-mgo-c3 BAANDI_SYM_DERIV_CONTROLS=1 BAANDI_SYM_DERIV_OUT=$O/paw-mgo-c3-controls.jsonl $E $T symmetry_derivatives_match_full_mesh ) &
wait; echo "REAL DONE $(date -u +%FT%TZ)"
