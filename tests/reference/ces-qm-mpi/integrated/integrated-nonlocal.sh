#!/bin/bash
set -u
root="$HOME/test/cq167"
while [[ ! -f "$root/logs/integrated-ready" ]]; do sleep 2; done

case_dir="$root/integrated-nonlocal"
mkdir -p "$case_dir"
cp "$root/integrated-baandi" "$case_dir/baandi"
cp "$root/real-control-mliap/He.xml" "$root/real-control-mliap/solvent.in" "$case_dir/"
export CASE_DIR="$case_dir"
python3 - <<'PY2'
from pathlib import Path
import os
p=Path(os.environ['CASE_DIR'])
import math,re,xml.etree.ElementTree as E
s=(p.parent/'real-control-mliap/input.toml').read_text().replace('[scf]','[scf]\nnbands = 5').replace('standard_threshold_ha = 1e-7','standard_threshold_ha = 1e-8').replace('max_iterations = 40','max_iterations = 80')
s=re.sub(r'^kpoints = .*$', 'kpoints = [[0.125, 0.0, 0.0, 0.5], [-0.125, 0.0, 0.0, 0.5]]',s,flags=re.M).replace('"He.xml"','"He_NL.xml"')
tree=E.parse(p/'He.xml'); header=tree.find('PP_HEADER'); header.set('number_of_proj','3')
r=[float(x) for x in tree.find('PP_MESH/PP_R').text.split()]
nl=tree.find('PP_NONLOCAL'); nl.clear()
for i,l in enumerate((0,0,1)):
 beta=E.SubElement(nl,f'PP_BETA.{i+1}',index=str(i+1),angular_momentum=str(l),cutoff_radius='12',cutoff_radius_index=str(len(r)))
 beta.text=' '.join(format(x**(l+1)*math.exp(-x*x/(i+1)),'.17e') for x in r)
E.SubElement(nl,'PP_DIJ').text='2 0.4 0 0.4 4 0 0 0 6'
tree.write(p/'He_NL.xml',encoding='unicode')
(p/'root.toml').write_text(s.replace('[ces]','[ces]\nqm_parallel = "root"'))
(p/'collective.toml').write_text(s.replace('[ces]','[ces]\nqm_parallel = "collective"'))
PY2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export BAANDI_TEST_TMP="$HOME/test/t167" TMPDIR="$HOME/test/t167" BAANDI_XC_SCREEN_NEGATIVE=off
cd "$case_dir" || exit 90
sha256sum baandi He_NL.xml root.toml collective.toml solvent.in > hashes.txt
for mode in root collective; do
 for n in 1 2 4; do
  timeout 120 /usr/local/mpi/bin/mpirun --bind-to none --tag-output -np "$n" ./baandi ces "$mode.toml" --output-dir "$mode$n" > "$mode$n.log" 2>&1
  echo "$?" > "$mode$n.exit"
 done
done
python3 -I "$root/compare-collective.py" "$PWD" > compare.log 2>&1
echo "$?" > compare.exit
