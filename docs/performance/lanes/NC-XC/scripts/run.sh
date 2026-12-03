#!/bin/bash
# run.sh <binary> <tag> cases...   case = <name><np>, e.g. si641 mgo88 ; env NCXC_PROBE / BAANDI_* passed through
D=~/test/baandi-claude-main; P=$D/ncxc-lane
BIN=$1; TAG=$2; shift 2
export OMP_NUM_THREADS=1
XS=(); for v in $(env | grep -o "^\(BAANDI_\|NCXC_\|NC_XC_\)[A-Z_0-9]*"); do XS+=(-x $v); done
mkdir -p $P/runs/$TAG
for c in "$@"; do
  np=${c: -1}; name=${c%?}
  IN=$P/inputs/$name.toml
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
