#!/bin/bash
W=~/baandi-validation/work/claude-main-nscf-b6df0274
cd $W
for c in "$@"; do
  echo "== $c $(date -Is)"
  bash run_baandi.sh $c; cat cases/$c/baandi-meta.txt
  bash run_qe.sh $c; cat cases/$c/qe/qe-meta.txt
  python3 compare.py $c 2>&1 | tail -5
done
echo CASES-DONE
