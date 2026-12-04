from pathlib import Path
import os,shutil,subprocess,time,json,re,hashlib
r=Path.home()/'test/cq167/review';p=r/'script-identity';p.mkdir(exist_ok=True)
original=r.parent/'real-control-mliap'
base=(original/'input.toml').read_text();assert 'nbands' not in base and 'qm_parallel' not in base
script=(original/'solvent.in').read_text()
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',BAANDI_TEST_TMP=str(Path.home()/'test/t167'),TMPDIR=str(Path.home()/'test/t167'),BAANDI_XC_SCREEN_NEGATIVE='off')
rows=[]
for build in ('mpi','default'):
 while not (r/f'candidate-{build}.ready').exists():time.sleep(2)
 for mode in (('root','collective') if build=='mpi' else ('root',)):
  for n in (2,4):
   for mismatch in (False,True):
    name=f'{build}-{mode}-np{n}-'+('different' if mismatch else 'same');case=p/name;case.mkdir()
    text=base if mode=='root' else base.replace('[scf]','[scf]\nnbands = 5').replace('[ces]','[ces]\nqm_parallel = "collective"')
    scripts=[]
    for rank in range(n):
     d=case/f'rank{rank}';d.mkdir();(d/'input.toml').write_text(text);shutil.copyfile(original/'He.xml',d/'He.xml')
     body=script+('print "different rank-local script"\n' if mismatch and rank==1 else '')
     (d/'solvent.in').write_text(body);scripts.append(hashlib.sha256(body.encode()).hexdigest())
    wrapper=case/'rank.sh';wrapper.write_text('#!/bin/bash\ncd "'+str(case)+'/rank$OMPI_COMM_WORLD_RANK" || exit 90\nexec "'+str(r/f'candidate-{build}-baandi')+'" ces input.toml --output-dir "'+str(case/'out')+'"\n');wrapper.chmod(0o755)
    cmd=['timeout','--kill-after=5','90','/usr/local/mpi/bin/mpirun','--bind-to','none','--tag-output','-np',str(n),str(wrapper)]
    with (p/f'{name}.log').open('w') as out:
     result=subprocess.run(cmd,env=env,stdout=out,stderr=subprocess.STDOUT)
    (p/f'{name}.exit').write_text(str(result.returncode)+'\n');log=(p/f'{name}.log').read_text()
    expected='CES LAMMPS input script differs between ranks; refusing to execute'
    errors=[bool(re.search(r'\[1,'+str(rank)+r'\]<stderr>:.*'+re.escape(expected),log)) for rank in range(n)]
    passed=(result.returncode==1 and all(errors) and not (case/'out').exists()) if mismatch else (result.returncode==0 and (case/'out/results.json').exists())
    rows.append(dict(case=name,build=build,mode=mode,ranks=n,mismatch=mismatch,exit_code=result.returncode,toml_sha256=hashlib.sha256(text.encode()).hexdigest(),script_sha256_per_rank=scripts,all_ranks_same_error=all(errors) if mismatch else None,qm_output_directory_exists=(case/'out').exists(),pass_gate=passed))
    (p/'comparison.json').write_text(json.dumps(rows,indent=2)+'\n')
(r/'script-identity.done').write_text('done\n')
assert len(rows)==12 and all(x['pass_gate'] for x in rows),rows
