#!/bin/bash
# Final gate run v4 (reporting fixes only vs out3). Cores 8-11 only; 16 GB cap per process.
set -u
source ~/baandi-validation/work/claude-main-symderiv-b6df0274/env.sh
export RAYON_NUM_THREADS=1
cd $W/src
O=$W/out4; mkdir -p $O
free=$(df -BG --output=avail / | tail -1 | tr -dc 0-9); echo "df avail ${free}G"; [ "$free" -ge 10 ] || { echo "ABORT: disk"; exit 3; }
{ echo "== $(date -u +%FT%TZ) head $(git rev-parse HEAD) tree diff $(git diff b6df0274 | sha256sum | cut -c1-64)"
cargo fmt --all -- --check; echo "fmt rc=$?"
taskset -c 10 cargo clippy -q --release -p dft-engine --test uspp_paw_symmetry_derivatives_real -- -D warnings 2>&1 | tail -30; echo "clippy-test rc=${PIPESTATUS[0]}"
taskset -c 10 cargo test --release -p dft-engine --test uspp_paw_symmetry_derivatives_real --no-run 2>&1 | grep -E "Executable|error"; echo "build rc=${PIPESTATUS[0]}"
} > $O/build.log 2>&1
E=$(ls -t $W/target/release/deps/uspp_paw_symmetry_derivatives_real-* | grep -v '\.d$' | head -1)
{ echo "head $(git rev-parse HEAD) tree diff $(git diff b6df0274 | sha256sum | cut -c1-64)"; sha256sum $E; date -u +%FT%TZ; } > $O/provenance.txt
job() { core=$1; shift; log=$1; shift; ( ulimit -v 16000000; echo "== $(date -u +%FT%TZ) core $core: $*"; taskset -c $core env "$@"; echo "rc=$?"; echo "== $(date -u +%FT%TZ) end" ) > $O/$log.log 2>&1; }
T="--ignored --nocapture --test-threads=1"
job 10 paw-mgo-c3 BAANDI_SYM_DERIV_CASES=paw-mgo-c3 BAANDI_SYM_DERIV_CONTROLS=1 BAANDI_SYM_DERIV_OUT=$O/paw-mgo-c3.jsonl $E $T symmetry_derivatives_match_full_mesh &
( until grep -q "MPI DONE\|ABORT" $W/logs/mpi-a.log; do sleep 30; done
  job 8 cases BAANDI_SYM_DERIV_CASES=uspp-si-distorted,paw-si-distorted,uspp-si-strained,paw-si-strained,uspp-mgo-distorted,paw-mgo-distorted BAANDI_SYM_DERIV_OUT=$O/cases.jsonl $E $T symmetry_derivatives_match_full_mesh
  job 8 uspp-mgo-c3 BAANDI_SYM_DERIV_CASES=uspp-mgo-c3 BAANDI_SYM_DERIV_CONTROLS=1 BAANDI_SYM_DERIV_OUT=$O/uspp-mgo-c3.jsonl $E $T symmetry_derivatives_match_full_mesh
  job 8 fd BAANDI_SYM_DERIV_KINDS=uspp,paw BAANDI_SYM_DERIV_FD_OUT=$O/fd.jsonl $E $T symmetry_on_energy_finite_differences ) &
wait
echo "FINAL4 DONE $(date -u +%FT%TZ)"
