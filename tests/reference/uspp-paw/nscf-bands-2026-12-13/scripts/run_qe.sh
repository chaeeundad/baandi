#!/bin/bash
# usage: run_qe.sh <case>  (QE 7.6 scf + bands + nscf with BAANDI's grids and k lists; OMP 4 on cores 12-15)
W=~/baandi-validation/work/claude-main-nscf-b6df0274
Q=~/baandi-validation/software/qe-7.6-mkl-cpu/bin/pw.x
c=$1; d=$W/cases/$c; cd $d
python3 $W/mkqe.py $c || exit 1
mkdir -p qe; cd qe
{
echo "case $c start $(date -Is) pw.x $(sha256sum $Q | cut -c1-64)"
for step in scf bands nscf; do
  s=$(date +%s)
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 taskset -c 12-15 $Q -in $step.in > $step.out 2>&1
  echo "$step rc=$? wall_s=$(( $(date +%s) - s )) input $(sha256sum $step.in | cut -c1-64)"
  cp tmp_qe/$c.save/data-file-schema.xml $step.xml 2>/dev/null
done
rm -rf tmp_qe
echo "end $(date -Is)"
} > qe-meta.txt 2>&1
