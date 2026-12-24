#!/bin/bash
# usage: run_qe.sh <case> <sym|nosym> <core> <nr>
Q=/home/ec2-user/baandi-validation/work/claude-main-realupf-bb294cf8/qe
P=/home/ec2-user/baandi-validation/software/qe-7.6-mkl-cpu/bin/pw.x
c=$1; m=$2; core=$3; n1=$4; n2=$5; n3=$6
d=$Q/runs/$c-$m; mkdir -p $d; cd $d
sed -e "s#<PSEUDO_DIR>#$Q/../pseudo#" -e "s#<NR1>#$n1#;s#<NR2>#$n2#;s#<NR3>#$n3#" $Q/decks/$c/qe-$m.in > pw.in
echo "start $(date -Is) case $c $m core $core pw.x $(sha256sum $P | cut -c1-64) deck $(sha256sum pw.in | cut -c1-64)" > meta.txt
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c $core $P -in pw.in > pw.out 2>&1
echo "rc=$? end $(date -Is)" >> meta.txt
rm -rf tmp_qe
