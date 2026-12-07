#!/usr/bin/env python3
"""Read stored root-QM outputs and tagged MPI logs without executing a binary.
Extract raw-qm-results.tar.gz first. Usage: python3 -I check-evidence.py EVIDENCE_DIR
"""
from pathlib import Path
import hashlib,json,math,re,sys
p=Path(sys.argv[1]); root=p/'root-control'
r=json.loads((root/'comparison.json').read_text())
assert len(r['launches'])==8
assert 'nbands' not in (root/'input.toml').read_text()
assert 'qm_parallel' not in (root/'input.toml').read_text()
assert hashlib.sha256((root/'input.toml').read_bytes()).hexdigest()==json.loads((root/'input-hashes.json').read_text())['input.toml']
outputs={}
for row in r['launches']:
 name=row['name'];code=int((root/f'{name}.exit').read_text());assert code==row['exit_code']
 if name=='main-mpi-np4':
  assert code==124 and row['announced_bands']==[5]
  assert not (root/name/'results.json').exists()
  continue
 assert code==0
 outer=json.loads((root/name/'results.json').read_text())
 assert len(outer['history'])==2
 qm=[]
 for i in (0,1):
  q=json.loads((root/name/f'iter_{i:02}/qm/results.json').read_text())
  assert q['bands']==5 and q['scf']['nbands'] is None and q['verified']
  assert math.isfinite(q['total_energy']['ha']);qm.append(q['total_energy']['ha'])
 assert all(math.isfinite(v) for v in outer['final_energies'].values())
 outputs[name]=(qm,outer['final_energies'])
for left,right in [('main-default-np4','candidate-default-np4'),('main-mpi-np1','candidate-mpi-np1'),('main-default-np1','candidate-default-np1'),('main-mpi-np1','candidate-mpi-np4')]:
 assert outputs[left]==outputs[right],(left,right)
 print(left,right,'same five bands and exactly equal QM energies/ledger')
rows=json.loads((p/'script-identity/comparison.json').read_text());assert len(rows)==12
for row in rows:
 case=p/'script-identity'/row['case'];log=(p/'script-identity'/f"{row['case']}.log").read_text()
 for rank,sha in enumerate(row['script_sha256_per_rank']):
  assert hashlib.sha256((case/f'rank{rank}/solvent.in').read_bytes()).hexdigest()==sha
  assert hashlib.sha256((case/f'rank{rank}/input.toml').read_bytes()).hexdigest()==row['toml_sha256']
 assert int((p/'script-identity'/f"{row['case']}.exit").read_text())==row['exit_code']
 if row['mismatch']:
  assert row['exit_code']==1 and not row['qm_output_directory_exists']
  for rank in range(row['ranks']):
   assert re.search(r'\[1,'+str(rank)+r'\]<stderr>:.*CES LAMMPS input script differs between ranks; refusing to execute',log)
 else:assert row['exit_code']==0
 assert row['pass_gate']
print('12 script identity cases: pass')
m=json.loads((p/'logs/mock-comparison.json').read_text());assert m['same_failure_signatures'] and all(m['normalized_blocks_equal'].values());assert m['candidate']['new_script_test_passed']
print('Both existing mock failure signatures match; new mismatch test passes')
