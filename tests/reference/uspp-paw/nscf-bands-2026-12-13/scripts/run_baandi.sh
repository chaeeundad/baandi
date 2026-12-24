#!/bin/bash
# usage: run_baandi.sh <case>  (BAANDI bands, dos, nscf on cores 12-15)
W=~/baandi-validation/work/claude-main-nscf-b6df0274
B=$W/target/release/dft-cli
c=$1; d=$W/cases/$c; cd $d
{
echo "case $c start $(date -Is) head $(cd $W/src && git rev-parse HEAD) diff $(sha256sum $W/nscf.diff | cut -c1-64) binary $(sha256sum $B | cut -c1-64) input $(sha256sum input.toml | cut -c1-64)"
for cmd in bands dos nscf; do
  s=$(date +%s)
  OMP_NUM_THREADS=1 taskset -c 12-15 $B $cmd input.toml --output-dir $cmd > $cmd.log 2>&1
  echo "$cmd rc=$? wall_s=$(( $(date +%s) - s ))"
done
echo "end $(date -Is)"
} > baandi-meta.txt 2>&1
