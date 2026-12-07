#!/bin/bash
source <SCR>/def003/scripts/env.sh
# usage: qe_run.sh <rundir with qe.in> <np> <pelist>
d=$1; np=$2; pe=$3
cd $d
sha256sum qe.in > qe.in.sha256
/usr/bin/time -v -o time.log <DEV08_HOME>/fq/deps/bin/mpirun -np $np --map-by pe-list=$pe:ordered --bind-to core <SCR>/oracles/qe-7.6/bin/pw.x -nk $np -in qe.in > qe.out 2> stderr.log
echo $? > exit_code
rm -rf tmp_qe
