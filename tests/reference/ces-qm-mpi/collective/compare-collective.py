from pathlib import Path
import json,sys,math
p=Path(sys.argv[1])
rows=[]
def cube(path):
 lines=path.read_text().splitlines(); atoms=abs(int(lines[2].split()[0])); return [float(x) for l in lines[6+atoms:] for x in l.split()]
for n in (1,2,4):
 a=json.loads((p/f"root{n}/results.json").read_text()); b=json.loads((p/f"collective{n}/results.json").read_text())
 assert len(a['history'])==len(b['history'])==2
 assert a['final_energies'].keys()==b['final_energies'].keys()
 assert all(math.isfinite(v) for r in (a,b) for v in r['final_energies'].values())
 e=max(abs(a['final_energies'][k]-v) for k,v in b['final_energies'].items())
 for ah,bh in zip(a['history'],b['history']):
  assert {k for k in ah if k.startswith('e_')}=={k for k in bh if k.startswith('e_')}
  assert all(math.isfinite(v) for r in (ah,bh) for k,v in r.items() if k.startswith('e_') and isinstance(v,(int,float)))
  e=max(e,max(abs(ah[k]-v) for k,v in bh.items() if k.startswith('e_') and isinstance(v,(int,float))))
 for it in (0,1):
  rq=json.loads((p/f"root{n}/iter_{it:02}/qm/results.json").read_text())
  cq=json.loads((p/f"collective{n}/iter_{it:02}/qm/results.json").read_text())
  assert rq['verified'] and cq['verified']
  assert rq['scf']['nbands']==cq['scf']['nbands']==5
  assert rq['scf']['standard_threshold_ha']==cq['scf']['standard_threshold_ha']==1e-8
  assert [(v['name'],v['sha256']) for v in rq['species']]==[(v['name'],v['sha256']) for v in cq['species']]
  assert rq['cell']['lattice_columns_bohr']==cq['model']['lattice_columns_bohr']
  assert rq['basis']['fft_grid']==cq['grid_dims']
  if 'kpoints' in rq:
   assert [{'fractional':k['fractional'],'weight':k['weight']} for k in rq['kpoints']['points']]==cq['model']['kpoints']
  else:
   # The ordinary Gamma run schema omits the kpoints object.
   assert 'kpoints = [[0.0, 0.0, 0.0]]' in (p/'root.toml').read_text()
   assert cq['model']['kpoints']==[{'fractional':[0.0,0.0,0.0],'weight':1.0}]
 fields={}
 for it in (0,1):
  for field in ('qm/density.cube','qm/electrostatic_potential.cube','mm/rho_mm.cube','mm/v_pauli.cube'):
   x=cube(p/f"root{n}/iter_{it:02}/{field}"); y=cube(p/f"collective{n}/iter_{it:02}/{field}")
   assert len(x)==len(y)
   assert all(math.isfinite(v) for v in x+y)
   fields[f"{it}/{field}"]=max(abs(v-w) for v,w in zip(x,y))
 q=json.loads((p/f"collective{n}/iter_01/qm/results.json").read_text())
 assert q['verified'] and q['parallel']['ranks']==n
 rows.append(dict(ranks=n,energy_max_abs_ha=e,grid_max_abs=fields,pass_gate=e<=5e-9 and max(fields.values())<=5e-9,qm_parallel=q['parallel']))
print(json.dumps(rows,indent=2))
(p/'comparison.json').write_text(json.dumps(rows,indent=2)+'\n')
sys.exit(0 if all(r['pass_gate'] for r in rows) else 5)
