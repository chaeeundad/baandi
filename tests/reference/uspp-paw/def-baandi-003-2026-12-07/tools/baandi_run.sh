#!/bin/bash
source <SCR>/def003/scripts/env.sh
# usage: baandi_run.sh <rundir with input.toml> <binary> <np> <pelist>
d=$1; bin=$2; np=$3; pe=$4
cd $d
sha256sum input.toml > input.toml.sha256; sha256sum $bin > binary.sha256
/usr/bin/time -v -o time.log <DEV08_HOME>/fq/deps/bin/mpirun -np $np --map-by pe-list=$pe:ordered --bind-to core $bin run input.toml --output-dir out --no-progress > stdout.log 2> stderr.log
echo $? > exit_code
