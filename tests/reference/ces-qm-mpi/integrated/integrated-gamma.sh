#!/bin/bash
set -u
root="$HOME/test/cq167"
while [[ ! -f "$root/logs/integrated-ready" ]]; do sleep 2; done

case_dir="$root/integrated-gamma"
mkdir -p "$case_dir"
cp "$root/integrated-baandi" "$case_dir/baandi"
cp "$root/real-control-mliap/He.xml" "$root/real-control-mliap/solvent.in" "$case_dir/"
export CASE_DIR="$case_dir"
python3 - <<'PY2'
from pathlib import Path
import os
p=Path(os.environ['CASE_DIR'])
s=(p.parent/'real-control-mliap/input.toml').read_text().replace('[scf]','[scf]\nnbands = 5').replace('standard_threshold_ha = 1e-7','standard_threshold_ha = 1e-8')
(p/'root.toml').write_text(s.replace('[ces]','[ces]\nqm_parallel = "root"'))
(p/'collective.toml').write_text(s.replace('[ces]','[ces]\nqm_parallel = "collective"'))
PY2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export BAANDI_TEST_TMP="$HOME/test/t167" TMPDIR="$HOME/test/t167" BAANDI_XC_SCREEN_NEGATIVE=off
cd "$case_dir" || exit 90
sha256sum baandi He.xml root.toml collective.toml solvent.in > hashes.txt
for mode in root collective; do
 for n in 1 2 4; do
  timeout 120 /usr/local/mpi/bin/mpirun --bind-to none --tag-output -np "$n" ./baandi ces "$mode.toml" --output-dir "$mode$n" > "$mode$n.log" 2>&1
  echo "$?" > "$mode$n.exit"
 done
done
