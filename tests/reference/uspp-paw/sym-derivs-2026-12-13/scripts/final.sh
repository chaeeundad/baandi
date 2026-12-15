#!/bin/bash
# Final gate run (spec section 11). Cores 8-11 only; one process per core; 16 GB address-space cap.
set -u
source ~/baandi-validation/work/claude-main-symderiv-b6df0274/env.sh
export RAYON_NUM_THREADS=1
cd $W/src
O=$W/out3; mkdir -p $O
guard() { free=$(df -BG --output=avail / | tail -1 | tr -dc 0-9); echo "df avail ${free}G"; [ "$free" -ge 10 ] || { echo "ABORT: disk"; exit 3; }; }
{
echo "== $(date -u +%FT%TZ) head $(git rev-parse HEAD) diff $(sha256sum $W/laneB-symderiv.diff | cut -c1-64)"
cargo fmt --all -- --check; echo "fmt rc=$?"
guard
taskset -c 8,11 cargo clippy -q --release -p dft-engine -p dft-cli --all-targets -- -D warnings 2>&1 | tail -40; echo "clippy rc=${PIPESTATUS[0]}"
guard
taskset -c 8,11 cargo test --release -p dft-engine --test uspp_paw_symmetry_derivatives_real --test uspp_paw_derivatives --no-run 2>&1 | grep -E "Executable|error"; echo "build-engine rc=${PIPESTATUS[0]}"
taskset -c 8,11 cargo test --release -p dft-cli --test uspp_paw_symmetry_cli_real --no-run 2>&1 | grep -E "Executable|error"; echo "build-cli rc=${PIPESTATUS[0]}"
taskset -c 8,11 cargo test --release -p dft-engine --test uspp_paw_derivatives 2>&1 | grep -E "^test |^test result"; echo "guard-test rc=${PIPESTATUS[0]}"
guard
} > $O/build.log 2>&1
E=$(ls -t $W/target/release/deps/uspp_paw_symmetry_derivatives_real-* | grep -v '\.d$' | head -1)
CL=$(ls -t $W/target/release/deps/uspp_paw_symmetry_cli_real-* | grep -v '\.d$' | head -1)
{ echo "head $(git rev-parse HEAD) diff $(sha256sum $W/laneB-symderiv.diff | cut -c1-64)"; sha256sum $E $CL $W/target/release/dft-cli; date -u +%FT%TZ; } > $O/provenance.txt
job() { core=$1; shift; log=$1; shift; ( ulimit -v 16000000; echo "== $(date -u +%FT%TZ) core $core: $*"; taskset -c $core env "$@"; echo "rc=$?"; echo "== $(date -u +%FT%TZ) end" ) > $O/$log.log 2>&1; }
T="--ignored --nocapture --test-threads=1"
( job 8 si BAANDI_SYM_DERIV_CASES=uspp-si-distorted,paw-si-distorted,uspp-si-strained,paw-si-strained BAANDI_SYM_DERIV_OUT=$O/si.jsonl $E $T symmetry_derivatives_match_full_mesh
  job 8 fd BAANDI_SYM_DERIV_KINDS=uspp,paw BAANDI_SYM_DERIV_FD_OUT=$O/fd.jsonl $E $T symmetry_on_energy_finite_differences
  job 8 cli BAANDI_SYM_CLI_KINDS=uspp,paw $CL $T ) &
( job 11 mgo-distorted BAANDI_SYM_DERIV_CASES=uspp-mgo-distorted,paw-mgo-distorted BAANDI_SYM_DERIV_OUT=$O/mgo-distorted.jsonl $E $T symmetry_derivatives_match_full_mesh
  job 11 uspp-mgo-c3 BAANDI_SYM_DERIV_CASES=uspp-mgo-c3 BAANDI_SYM_DERIV_CONTROLS=1 BAANDI_SYM_DERIV_OUT=$O/uspp-mgo-c3.jsonl $E $T symmetry_derivatives_match_full_mesh ) &
# PAW C3 with controls: waits for core 9 (the earlier out2 job) to finish.
( until grep -q "^rc=" $W/out2/paw-mgo-c3.log; do sleep 30; done
  job 9 paw-mgo-c3 BAANDI_SYM_DERIV_CASES=paw-mgo-c3 BAANDI_SYM_DERIV_CONTROLS=1 BAANDI_SYM_DERIV_OUT=$O/paw-mgo-c3.jsonl $E $T symmetry_derivatives_match_full_mesh ) &
wait
echo "FINAL DONE $(date -u +%FT%TZ)"
