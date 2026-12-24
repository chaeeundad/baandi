#!/bin/bash
set -u
source ~/baandi-validation/work/claude-main-symderiv-b6df0274/env.sh
export RAYON_NUM_THREADS=1
O=$W/out7; mkdir -p $O
E=$(ls -t $W/target/release/deps/uspp_paw_symmetry_derivatives_real-* | grep -v "\.d$" | head -1)
{ cd $W/src; echo "head $(git rev-parse HEAD) tree diff $(git add -N . && git diff b6df0274 | sha256sum | cut -c1-64)"; sha256sum $E; date -u +%FT%TZ; } > $O/provenance.txt
job() { core=$1; shift; log=$1; shift; ( ulimit -v 16000000; echo "== $(date -u +%FT%TZ) core $core: $*"; taskset -c $core env "$@"; echo "rc=$?"; echo "== $(date -u +%FT%TZ) end" ) > $O/$log.log 2>&1; }
T="--ignored --nocapture --test-threads=1 symmetry_derivatives_match_full_mesh"
job 8 thr1e-20-it1000 BAANDI_SYM_DERIV_MAX_ITER=1000 BAANDI_SYM_DERIV_THRESHOLD_RY=1e-20 BAANDI_SYM_DERIV_CASES=paw-mgo-c3 BAANDI_SYM_DERIV_OUT=$O/thr1e-20-it1000.jsonl $E $T &
job 9 thr1e-21-it1000 BAANDI_SYM_DERIV_MAX_ITER=1000 BAANDI_SYM_DERIV_THRESHOLD_RY=1e-21 BAANDI_SYM_DERIV_CASES=paw-mgo-c3 BAANDI_SYM_DERIV_OUT=$O/thr1e-21-it1000.jsonl $E $T &
wait; echo "C3PAW3 DONE $(date -u +%FT%TZ)"
