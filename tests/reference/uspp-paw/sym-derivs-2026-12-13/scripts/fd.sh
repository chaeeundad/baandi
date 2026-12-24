#!/bin/bash
set -u
source ~/baandi-validation/work/claude-main-symderiv-b6df0274/env.sh
export RAYON_NUM_THREADS=1
cd $W/src
df -h / | tail -1
taskset -c 8,10 cargo test --release -p dft-engine --test uspp_paw_symmetry_derivatives_real --no-run 2>&1 | tail -2
O=$W/out2
E=$(ls -t $W/target/release/deps/uspp_paw_symmetry_derivatives_real-* | grep -v '\.d$' | head -1)
{ echo "fd: head $(git rev-parse HEAD) diff $(sha256sum $W/laneB-symderiv.diff | cut -c1-64)"; sha256sum $E; date -u +%FT%TZ; } >> $O/provenance.txt
job() { core=$1; shift; log=$1; shift; ( ulimit -v 16000000; echo "== $(date -u +%FT%TZ) core $core: $*"; taskset -c $core env "$@"; echo "rc=$?"; echo "== $(date -u +%FT%TZ) end" ) > $O/$log.log 2>&1; }
T="--ignored --nocapture --test-threads=1"
job 10 fd-uspp BAANDI_SYM_DERIV_KINDS=uspp BAANDI_SYM_DERIV_FD_OUT=$O/fd-uspp.jsonl $E $T symmetry_on_energy_finite_differences &
job 8 fd-paw BAANDI_SYM_DERIV_KINDS=paw BAANDI_SYM_DERIV_FD_OUT=$O/fd-paw.jsonl $E $T symmetry_on_energy_finite_differences &
wait; echo FD DONE
