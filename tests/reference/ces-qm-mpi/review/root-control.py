from pathlib import Path
import os,shutil,subprocess,time,json,hashlib
r=Path.home()/'test/cq167/review';p=r/'root-control';p.mkdir(exist_ok=True)
original=r.parent/'real-control-mliap'
for a,b in [('input.toml','input.toml'),('solvent.in','solvent.in'),('He.xml','He.xml')]:shutil.copyfile(original/a,p/b)
text=(p/'input.toml').read_text();assert 'nbands' not in text and 'qm_parallel' not in text
(p/'input-hashes.json').write_text(json.dumps({f:hashlib.sha256((p/f).read_bytes()).hexdigest() for f in ('input.toml','solvent.in','He.xml')},indent=2)+'\n')
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',BAANDI_TEST_TMP=str(Path.home()/'test/t167'),TMPDIR=str(Path.home()/'test/t167'),BAANDI_XC_SCREEN_NEGATIVE='off')
rows=[]
for source in ('main','candidate'):
 for build in ('mpi','default'):
  tag=f'{source}-{build}'
  while not (r/f'{tag}.ready').exists():time.sleep(2)
  binary=r/f'{tag}-baandi'
  for n in (1,4):
   name=f'{tag}-np{n}';cmd=['timeout','--kill-after=5','90','/usr/local/mpi/bin/mpirun','--bind-to','none','--tag-output','-np',str(n),str(binary),'ces','input.toml','--output-dir',name]
   with (p/f'{name}.log').open('w') as out:
    start=time.monotonic(); result=subprocess.run(cmd,cwd=p,env=env,stdout=out,stderr=subprocess.STDOUT)
   (p/f'{name}.exit').write_text(str(result.returncode)+'\n')
   rows.append(dict(source=source,build=build,ranks=n,exit_code=result.returncode,elapsed_s=time.monotonic()-start,binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),command=cmd))
   (p/'launches.json').write_text(json.dumps(rows,indent=2)+'\n')
(r/'root-control.done').write_text('done\n')
