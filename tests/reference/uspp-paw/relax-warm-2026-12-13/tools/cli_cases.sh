#!/bin/bash
# usage: cli_cases.sh <binary> <tag> <case...>
set -u
source ~/baandi-validation/work/claude-main-relaxwarm-b6df0274/env.sh
BIN=$1; TAG=$2; shift 2
echo "== binary $BIN sha256 $(sha256sum $BIN | cut -c1-16) tag $TAG"
for c in "$@"; do
  D=$W/cli/$TAG/$c; rm -rf $D; mkdir -p $D; cp $W/cases/$c.toml $D/input.toml
  ( cd $D && /usr/bin/time -f "wall %e s" taskset -c 4-7 $BIN relax input.toml --output-dir out > stdout.log 2> stderr.log; echo "rc=$?" >> stderr.log )
  echo "== $c $(tail -2 $D/stderr.log | tr '\n' ' ')"
done
echo DONE
