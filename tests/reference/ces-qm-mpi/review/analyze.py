from pathlib import Path
import json,hashlib,subprocess,re
r=Path.home()/'test/cq167/review';p=r/'root-control'
launches=json.loads((p/'launches.json').read_text());assert len(launches)==8
rows=[]
for run in launches:
 tag=f"{run['source']}-{run['build']}";name=f"{tag}-np{run['ranks']}";binary=r/f'{tag}-baandi'
 assert hashlib.sha256(binary.read_bytes()).hexdigest()==run['binary_sha256']
 schema=subprocess.check_output([str(binary),'schema','--json'],text=True)
 assert ('qm_parallel' in schema)==(run['source']=='candidate'),('cached wrong source',tag)
 row={**run,'name':name,'schema_has_qm_parallel':'qm_parallel' in schema,'qm':[], 'announced_bands':[int(v) for v in re.findall(r', (\d+) bands,', (p/f'{name}.log').read_text())]}
 if (p/name/'results.json').exists():
  outer=json.loads((p/name/'results.json').read_text());row['final_energies']=outer['final_energies'];row['outer_converged']=outer['converged']
  for it in (0,1):
   q=json.loads((p/name/f'iter_{it:02}/qm/results.json').read_text())
   row['qm'].append(dict(iteration=it,bands=q['bands'],reported_scf_nbands=q['scf']['nbands'],energy_ha=q['total_energy']['ha'],verified=q['verified'],input_sha256=q['input_sha256'],species=q['species']))
 else:
  row['partial_files']=[str(f.relative_to(p/name)) for f in (p/name).rglob('*') if f.is_file()]
 rows.append(row)
comparisons=[]
for build in ('default','mpi'):
 for n in (1,4):
  a=next(x for x in rows if x['source']=='main' and x['build']==build and x['ranks']==n)
  b=next(x for x in rows if x['source']=='candidate' and x['build']==build and x['ranks']==n)
  complete=a['exit_code']==b['exit_code']==0 and len(a['qm'])==len(b['qm'])==2
  c=dict(build=build,ranks=n,main_exit=a['exit_code'],candidate_exit=b['exit_code'],numerical_comparison_available=complete)
  if complete:
   c.update(bands_equal=[q['bands'] for q in a['qm']]==[q['bands'] for q in b['qm']],max_qm_energy_delta_ha=max(abs(x['energy_ha']-y['energy_ha']) for x,y in zip(a['qm'],b['qm'])),max_ledger_delta_ha=max(abs(a['final_energies'][k]-v) for k,v in b['final_energies'].items()))
   c['pass_gate']=c['bands_equal'] and c['max_qm_energy_delta_ha']<=5e-9 and c['max_ledger_delta_ha']<=5e-9 and all(q['verified'] for q in a['qm']+b['qm'])
  else:c['pass_gate']=None
  comparisons.append(c)
a=next(x for x in rows if x['source']=='main' and x['build']=='mpi' and x['ranks']==1)
b=next(x for x in rows if x['source']=='candidate' and x['build']=='mpi' and x['ranks']==4)
serial_control=dict(description='Numerical root-QM rank invariance only; not a performance comparison or substitute for unavailable main np4 energy.',bands_equal=[q['bands'] for q in a['qm']]==[q['bands'] for q in b['qm']],max_qm_energy_delta_ha=max(abs(x['energy_ha']-y['energy_ha']) for x,y in zip(a['qm'],b['qm'])),max_ledger_delta_ha=max(abs(a['final_energies'][k]-v) for k,v in b['final_energies'].items()))
result=dict(launches=rows,matched_build_comparisons=comparisons,mpi_serial_control=serial_control,energy_gate_ha=5e-9)
(p/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
# Missing baseline results remain unqualified, never treated as numerical parity.
assert all(x['pass_gate'] for x in comparisons if x['numerical_comparison_available'])
assert all(x['exit_code']==0 for x in rows if x['source']=='candidate')
