#!/bin/bash
set -u
cd "$HOME/test/cq167/real-control-mliap" || exit 90
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$HOME/test/t167" BAANDI_TEST_TMP="$HOME/test/t167"
for n in 2 4; do
 mkdir -p "fail$n/iter_00"
 printf '%s\n' 'intentional root-only QM output failure' > "fail$n/iter_00/qm"
 timeout 30 /usr/local/mpi/bin/mpirun --bind-to none --tag-output -np "$n" ./baandi ces input.toml --output-dir "fail$n" > "fail$n.log" 2>&1
 echo "$?" > "fail$n.exit"
done
