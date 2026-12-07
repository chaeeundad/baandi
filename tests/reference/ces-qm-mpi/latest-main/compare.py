from pathlib import Path
import json,math,sys
p=Path(sys.argv[1]);rows=[]
a=json.loads((p/'root4/results.json').read_text());b=json.loads((p/'collective4/results.json').read_text())
assert 'nbands' not in (p/'root.toml').read_text() and 'qm_parallel' not in (p/'root.toml').read_text()
assert (p/'collective.toml').read_text()==(p/'root.toml').read_text().replace('[scf]','[scf]\nnbands = 5').replace('[ces]','[ces]\nqm_parallel = "collective"')
assert all(int((p/(m+'.exit')).read_text())==0 for m in ('root','collective'))
assert len(a['history'])==len(b['history'])==2
assert not a['converged'] and not b['converged']
diffs={}
for label,x,y in [('final',a['final_energies'],b['final_energies'])]+[(str(i),x,y) for i,(x,y) in enumerate(zip(a['history'],b['history']))]:
 keys={k for k in x if k.startswith('e_')};assert keys=={k for k in y if k.startswith('e_')}
 for k in keys:
  assert math.isfinite(x[k]) and math.isfinite(y[k]);diffs[label+'/'+k]=abs(x[k]-y[k])
for i in (0,1):
 q=[json.loads((p/f'{m}4/iter_{i:02}/qm/results.json').read_text()) for m in ('root','collective')]
 assert all(x['bands']==5 and x['verified'] for x in q)
 assert q[0]['convergence']['converged'] and q[1]['converged']
 assert q[0]['scf']['nbands'] is None and q[1]['scf']['nbands']==5
 assert all(x['scf']['standard_threshold_ha']==1e-7 for x in q)
 assert q[1]['parallel']['ranks']==4
 assert [(v['name'],v['sha256']) for v in q[0]['species']]==[(v['name'],v['sha256']) for v in q[1]['species']]
 rows.append(dict(iteration=i,bands=5,root_converged=True,collective_converged=True,root_verified=True,collective_verified=True))
def cube(f):
 l=f.read_text().splitlines();n=abs(int(l[2].split()[0]));header=l[2:6+n];v=[float(x) for s in l[6+n:] for x in s.split()];assert all(math.isfinite(x) for x in v);return header,v
fields={}
for i in (0,1):
 for f in ('qm/density.cube','qm/electrostatic_potential.cube','mm/rho_mm.cube','mm/v_pauli.cube'):
  h,x=cube(p/f'root4/iter_{i:02}/{f}');j,y=cube(p/f'collective4/iter_{i:02}/{f}');assert h==j and len(x)==len(y)==1728
  fields[f'{i}/{f}']=max(abs(v-w) for v,w in zip(x,y))
r=dict(ranks=4,qm_iterations=rows,outer_converged=False,outer_iterations=2,energy_gate_ha=5e-9,grid_gate_atomic_units=5e-9,energy_max_abs_ha=max(diffs.values()),energy_differences=diffs,grid_max_abs=fields,grid_overall_max_abs=max(fields.values()),pass_gate=max(diffs.values())<=5e-9 and max(fields.values())<=5e-9)
(p/'comparison.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2));assert r['pass_gate']
