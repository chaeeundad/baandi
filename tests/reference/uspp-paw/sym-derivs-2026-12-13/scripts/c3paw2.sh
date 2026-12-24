#!/bin/bash
# PAW C3: does the full mesh converge at 1e-18/1e-19 Ry with more iterations? Cores 8, 9, 11; 16 GB cap.
set -u
source ~/baandi-validation/work/claude-main-symderiv-b6df0274/env.sh
export RAYON_NUM_THREADS=1
cd $W/src
taskset -c 8 cargo test --release -p dft-engine --test uspp_paw_symmetry_derivatives_real --no-run 2>&1 | grep -E "Executable|error"
O=$W/out6; mkdir -p $O
E=$(ls -t $W/target/release/deps/uspp_paw_symmetry_derivatives_real-* | grep -v '\.d$' | head -1)
{ echo "head $(git rev-parse HEAD) tree diff $(git add -N . && git diff b6df0274 | sha256sum | cut -c1-64)"; sha256sum $E; date -u +%FT%TZ; } > $O/provenance.txt
job() { core=$1; shift; log=$1; shift; ( ulimit -v 16000000; echo "== $(date -u +%FT%TZ) core $core: $*"; taskset -c $core env "$@"; echo "rc=$?"; echo "== $(date -u +%FT%TZ) end" ) > $O/$log.log 2>&1; }
T="--ignored --nocapture --test-threads=1 symmetry_derivatives_match_full_mesh"
job 8 thr1e-18 BAANDI_SYM_DERIV_THRESHOLD_RY=1e-18 BAANDI_SYM_DERIV_CASES=paw-mgo-c3 BAANDI_SYM_DERIV_OUT=$O/thr1e-18.jsonl $E $T &
job 9 thr1e-18-it600 BAANDI_SYM_DERIV_MAX_ITER=600 BAANDI_SYM_DERIV_THRESHOLD_RY=1e-18 BAANDI_SYM_DERIV_CASES=paw-mgo-c3 BAANDI_SYM_DERIV_OUT=$O/thr1e-18-it600.jsonl $E $T &
job 11 thr1e-19-it600 BAANDI_SYM_DERIV_MAX_ITER=600 BAANDI_SYM_DERIV_THRESHOLD_RY=1e-19 BAANDI_SYM_DERIV_CASES=paw-mgo-c3 BAANDI_SYM_DERIV_OUT=$O/thr1e-19-it600.jsonl $E $T &
wait; echo "C3PAW2 DONE $(date -u +%FT%TZ)"
