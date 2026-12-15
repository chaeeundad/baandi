#!/bin/bash
# Gate runs v2 (spec section 11). Cores 8-11 only, one process per core, 16 GB address-space cap each.
set -u
source ~/baandi-validation/work/claude-main-symderiv-b6df0274/env.sh
export RAYON_NUM_THREADS=1
cd $W/src
taskset -c 8-11 cargo test --release -p dft-engine --test uspp_paw_symmetry_derivatives_real --no-run 2>&1 | tail -2
O=$W/out2; mkdir -p $O
E=$(ls -t $W/target/release/deps/uspp_paw_symmetry_derivatives_real-* | grep -v '\.d$' | head -1)
{ echo "head $(git rev-parse HEAD) diff $(sha256sum $W/laneB-symderiv.diff | cut -c1-64)"; sha256sum $E; date -u +%FT%TZ; } > $O/provenance.txt
job() { core=$1; shift; log=$1; shift; ( ulimit -v 16000000; echo "== $(date -u +%FT%TZ) core $core: $*"; taskset -c $core env "$@"; echo "rc=$?"; echo "== $(date -u +%FT%TZ) end" ) > $O/$log.log 2>&1; }
T="--ignored --nocapture --test-threads=1"
job 8 uspp-mgo-c3 BAANDI_SYM_DERIV_CASES=uspp-mgo-c3 BAANDI_SYM_DERIV_CONTROLS=1 BAANDI_SYM_DERIV_OUT=$O/uspp-mgo-c3.jsonl $E $T symmetry_derivatives_match_full_mesh &
job 9 paw-mgo-c3 BAANDI_SYM_DERIV_CASES=paw-mgo-c3 BAANDI_SYM_DERIV_CONTROLS=1 BAANDI_SYM_DERIV_OUT=$O/paw-mgo-c3.jsonl $E $T symmetry_derivatives_match_full_mesh &
( job 10 si BAANDI_SYM_DERIV_CASES=uspp-si-distorted,paw-si-distorted,uspp-si-strained,paw-si-strained BAANDI_SYM_DERIV_OUT=$O/si.jsonl $E $T symmetry_derivatives_match_full_mesh
  job 10 fd-uspp BAANDI_SYM_DERIV_KINDS=uspp BAANDI_SYM_DERIV_FD_OUT=$O/fd-uspp.jsonl $E $T symmetry_on_energy_finite_differences ) &
( job 11 mgo-thr1e-15 BAANDI_SYM_DERIV_THRESHOLD_RY=1e-15 BAANDI_SYM_DERIV_CASES=uspp-mgo-distorted,paw-mgo-distorted BAANDI_SYM_DERIV_OUT=$O/mgo-thr1e-15.jsonl $E $T symmetry_derivatives_match_full_mesh
  job 11 fd-paw BAANDI_SYM_DERIV_KINDS=paw BAANDI_SYM_DERIV_FD_OUT=$O/fd-paw.jsonl $E $T symmetry_on_energy_finite_differences ) &
wait
echo "RUN2 DONE $(date -u +%FT%TZ)"
