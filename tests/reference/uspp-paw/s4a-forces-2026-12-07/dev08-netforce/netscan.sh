#!/bin/bash
# Net-force cutoff scan: base geometry only, ecutrho raised at fixed ecutwfc.
source <DEV08_DEF003>/scripts/env.sh
for v in $(env | grep -o "^BAANDI_[A-Z0-9_]*" || true); do unset "$v"; done
B=<DEV08_WORK>/target/release/baandi
G=<DEV08_WORK>/pseudo-gbrv; P=<DEV08_RUSTDFT>/qe76-uspp-paw/pseudo-psl
lane(){ pe=$1; shift; for c in "$@"; do d=<DEV08_WORK>/netscan/$c; mkdir -p $d
  sed -e "s#<PSEUDO_GBRV>#$G#g" -e "s#<PSEUDO_PSL>#$P#g" netinputs/$c/base/input.toml > $d/input.toml
  (cd $d && mpirun -np 6 --map-by pe-list=$pe:ordered --bind-to core $B run input.toml --output-dir out --no-progress > stdout.log 2> stderr.log); echo $? > $d/exit_code; echo "$c rc=$(cat $d/exit_code)"; done; }
lane 20,21,22,23,24,25 paw-fe-720 paw-fe-960 &
lane 26,27,28,29,30,31 uspp-gan-480 uspp-gan-640 &
lane 32,33,34,35,36,37 uspp-fe-480 paw-gan-600 &
wait; touch netscan.done
