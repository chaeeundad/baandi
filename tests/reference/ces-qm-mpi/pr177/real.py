from pathlib import Path
import os,shutil,subprocess,time,json,hashlib
r=Path.home()/'test/cq177-validation';p=r/'real';p.mkdir()
o=Path.home()/'test/cq167/real-control-mliap'
s=(o/'input.toml').read_text().replace('[scf]','[scf]\nnbands = 5')+'\n[[ces.pauli_species]]\nsymbol = "H"\nrepulsion_a_au = 0.0\npolarizability_alpha_bohr3 = 1.693\n'
script=(o/'solvent.in').read_text().replace('charge 0.05','charge 0.0').replace('charge -0.05','charge 0.0')+'\ndump force_audit all custom 1 mm-forces.dump id type xs ys zs fx fy fz\ndump_modify force_audit append yes sort id format float %.17g\n'
# No integrator: retain the same fixed MM frame at every sampled step.
env=dict(os.environ,BAANDI_XC_SCREEN_NEGATIVE='off');rows=[]
for sigma in (0.0,0.4):
 for n in (2,4):
  for mode in ('root','collective'):
   name=f'sigma{sigma}-{mode}-np{n}';d=p/name;d.mkdir();shutil.copyfile(o/'He.xml',d/'He.xml');(d/'solvent.in').write_text(script)
   inp=s.replace('charge_smearing_bohr = 0.4',f'charge_smearing_bohr = {sigma}')
   if mode=='collective':inp=inp.replace('[ces]','[ces]\nqm_parallel = "collective"')
   (d/'input.toml').write_text(inp)
   cmd=['timeout','--kill-after=5','120','/usr/local/mpi/bin/mpirun','--bind-to','none','--tag-output','-np',str(n),str(r/'baandi'),'ces','input.toml','--output-dir','out']
   with (d/'run.log').open('w') as f:
    start=time.monotonic();rc=subprocess.run(cmd,cwd=d,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
   (d/'run.exit').write_text(str(rc)+'\n');rows.append(dict(case=name,sigma_bohr=sigma,mode=mode,ranks=n,command=cmd,cwd=str(d),exit_code=rc,elapsed_s=time.monotonic()-start,hashes={f:hashlib.sha256((d/f).read_bytes()).hexdigest() for f in ('input.toml','He.xml','solvent.in')}))
   (p/'launches.json').write_text(json.dumps(rows,indent=2)+'\n')
# Explicit unsupported collective-QM force request: record bounded rejection, not invented forces.
d=p/'collective-forces-unsupported';d.mkdir();shutil.copyfile(o/'He.xml',d/'He.xml');(d/'solvent.in').write_text(script)
(d/'input.toml').write_text(s.replace('[ces]','[ces]\nqm_parallel = "collective"')+'\n[output]\nforces = true\n')
cmd=['timeout','--kill-after=5','60','/usr/local/mpi/bin/mpirun','--bind-to','none','--tag-output','-np','4',str(r/'baandi'),'ces','input.toml','--output-dir','out']
with (d/'run.log').open('w') as f:rc=subprocess.run(cmd,cwd=d,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
(d/'run.exit').write_text(str(rc)+'\n');(d/'command.json').write_text(json.dumps(cmd,indent=2)+'\n')
(p/'binary.sha256').write_text(hashlib.sha256((r/'baandi').read_bytes()).hexdigest()+'\n')
assert all(x['exit_code']==0 for x in rows)
assert rc==1
