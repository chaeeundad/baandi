#!/bin/bash
# usage: run2.sh <binary> <tag> cases...   case = <sig|sik|fe><np>   (env passthrough: BAANDI_* set by caller)
D=${ROOT:?}; P=$D/ps
BIN=$1; TAG=$2; shift 2
export BAANDI_PHASE_PROFILE=on OMP_NUM_THREADS=1
XS=(); for v in $(env | grep -o "^BAANDI_[A-Z_0-9]*"); do XS+=(-x $v); done
mkdir -p $P/runs/$TAG
for c in "$@"; do
  case $c in
    sig*) IN=$P/si-gamma.toml;; mgo*) IN=$P/mgo-gamma.toml;; sik*) IN=$P/si-k444.toml;; fe*) IN=$D/fe/fe-g.toml;;
  esac
  np=${c##*[a-z]}
  O=$P/runs/$TAG/$c; rm -rf $O; mkdir -p $O
  echo "== $c np=$np start $(date +%T) load $(cut -d' ' -f1 /proc/loadavg) env ${XS[*]}" >> $P/runs/$TAG/log
  if [ $np = 1 ]; then
    $BIN run $IN --output-dir $O/out > $O/stdout 2> $O/stderr; rc=$?
  else
    mpirun -np $np --bind-to none -x OMP_NUM_THREADS "${XS[@]}" $BIN run $IN --output-dir $O/out > $O/stdout 2> $O/stderr; rc=$?
  fi
  echo "$c rc=$rc end $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)" >> $P/runs/$TAG/log
done
echo DONE >> $P/runs/$TAG/log
