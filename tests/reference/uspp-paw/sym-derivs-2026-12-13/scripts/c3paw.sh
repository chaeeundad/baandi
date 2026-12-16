#!/bin/bash
# PAW C3 threshold scan and controls (same binary as out4). Cores 8, 9, 11; 16 GB cap.
set -u
source ~/baandi-validation/work/claude-main-symderiv-b6df0274/env.sh
export RAYON_NUM_THREADS=1
O=$W/out5; mkdir -p $O
E=$(ls -t $W/target/release/deps/uspp_paw_symmetry_derivatives_real-* | grep -v '\.d$' | head -1)
{ cd $W/src; echo "head $(git rev-parse HEAD) tree diff $(git add -N . && git diff b6df0274 | sha256sum | cut -c1-64)"; sha256sum $E; date -u +%FT%TZ; } > $O/provenance.txt
job() { core=$1; shift; log=$1; shift; ( ulimit -v 16000000; echo "== $(date -u +%FT%TZ) core $core: $*"; taskset -c $core env "$@"; echo "rc=$?"; echo "== $(date -u +%FT%TZ) end" ) > $O/$log.log 2>&1; }
T="--ignored --nocapture --test-threads=1 symmetry_derivatives_match_full_mesh"
job 8 paw-mgo-c3-controls-thr1e-13 BAANDI_SYM_DERIV_THRESHOLD_RY=1e-13 BAANDI_SYM_DERIV_CASES=paw-mgo-c3 BAANDI_SYM_DERIV_CONTROLS=1 BAANDI_SYM_DERIV_OUT=$O/paw-mgo-c3-controls-thr1e-13.jsonl $E $T &
job 9 paw-mgo-c3-thr1e-17 BAANDI_SYM_DERIV_THRESHOLD_RY=1e-17 BAANDI_SYM_DERIV_CASES=paw-mgo-c3 BAANDI_SYM_DERIV_OUT=$O/paw-mgo-c3-thr1e-17.jsonl $E $T &
job 11 paw-mgo-c3-thr1e-16 BAANDI_SYM_DERIV_THRESHOLD_RY=1e-16 BAANDI_SYM_DERIV_CASES=paw-mgo-c3 BAANDI_SYM_DERIV_OUT=$O/paw-mgo-c3-thr1e-16.jsonl $E $T &
wait; echo "C3PAW DONE $(date -u +%FT%TZ)"
