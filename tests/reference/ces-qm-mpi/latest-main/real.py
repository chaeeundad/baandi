from pathlib import Path
import os,shutil,subprocess,time,json,hashlib
r=Path.home()/'test/cq170-latest';p=r/'real';p.mkdir()
o=Path.home()/'test/cq167/real-control-mliap'
for f in ('He.xml','solvent.in'):shutil.copyfile(o/f,p/f)
s=(o/'input.toml').read_text();assert 'nbands' not in s and 'qm_parallel' not in s
(p/'root.toml').write_text(s)
(p/'collective.toml').write_text(s.replace('[scf]','[scf]\nnbands = 5').replace('[ces]','[ces]\nqm_parallel = "collective"'))
h={f:hashlib.sha256((p/f).read_bytes()).hexdigest() for f in ('He.xml','solvent.in','root.toml','collective.toml')};h['binary']=hashlib.sha256((r/'baandi').read_bytes()).hexdigest();(p/'hashes.json').write_text(json.dumps(h,indent=2)+'\n')
env=dict(os.environ,BAANDI_XC_SCREEN_NEGATIVE='off')
a=[]
for mode in ('root','collective'):
 cmd=['timeout','--kill-after=5','120','/usr/local/mpi/bin/mpirun','--bind-to','none','--tag-output','-np','4',str(r/'baandi'),'ces',mode+'.toml','--output-dir',mode+'4']
 with (p/(mode+'.log')).open('w') as f:
  start=time.monotonic();rc=subprocess.run(cmd,cwd=p,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
 (p/(mode+'.exit')).write_text(str(rc)+'\n');a.append(dict(mode=mode,command=cmd,exit_code=rc,elapsed_s=time.monotonic()-start))
(p/'launches.json').write_text(json.dumps(a,indent=2)+'\n')
assert all(x['exit_code']==0 for x in a)
