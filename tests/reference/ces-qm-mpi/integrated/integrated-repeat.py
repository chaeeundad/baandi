#!/usr/bin/env python3
"""Bounded same-rank reproducibility check of each final collective fixture."""
from pathlib import Path
import hashlib,json,os,subprocess
root=Path.home()/'test/cq167'
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',BAANDI_TEST_TMP=str(Path.home()/'test/t167'),TMPDIR=str(Path.home()/'test/t167'),BAANDI_XC_SCREEN_NEGATIVE='off')
rows=[]
for case in ('integrated-gamma','integrated-nonlocal'):
 p=root/case
 for n in (2,4):
  name=f'repeat{n}'
  with (p/f'{name}.log').open('w') as log:
   result=subprocess.run(['timeout','120','/usr/local/mpi/bin/mpirun','--bind-to','none','--tag-output','-np',str(n),'./baandi','ces','collective.toml','--output-dir',name],cwd=p,env=env,stdout=log,stderr=subprocess.STDOUT)
  (p/f'{name}.exit').write_text(str(result.returncode)+'\n')
  assert result.returncode==0,(case,n,result.returncode)
  a=json.loads((p/f'collective{n}/results.json').read_text()); b=json.loads((p/name/'results.json').read_text())
  energies_equal=a['final_energies']==b['final_energies'] and all({k:v for k,v in x.items() if k.startswith('e_')}=={k:v for k,v in y.items() if k.startswith('e_')} for x,y in zip(a['history'],b['history']))
  grids={}
  for i in (0,1):
   for field in ('qm/density.cube','qm/electrostatic_potential.cube','mm/rho_mm.cube','mm/v_pauli.cube'):
    path=f'iter_{i:02}/{field}'
    h=[hashlib.sha256((p/d/path).read_bytes()).hexdigest() for d in (f'collective{n}',name)]
    grids[path]={'original_sha256':h[0],'repeat_sha256':h[1],'equal':h[0]==h[1]}
  row=dict(case=case,ranks=n,exit_code=result.returncode,energies_exactly_equal=energies_equal,grids=grids,pass_gate=energies_equal and all(x['equal'] for x in grids.values()))
  rows.append(row)
(root/'integrated-repeat-comparison.json').write_text(json.dumps(rows,indent=2)+'\n')
assert all(r['pass_gate'] for r in rows)
