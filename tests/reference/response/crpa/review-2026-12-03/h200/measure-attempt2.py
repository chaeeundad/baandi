import pathlib,os,time,subprocess,json,hashlib,statistics
root=pathlib.Path.home()/'test/baandi-review-20261203/pr69'
for arm in ['baseline','candidate']:
 f=root/'logs'/('build-'+arm+'.exit')
 while not f.exists(): time.sleep(5)
 if f.read_text().strip()!='0': raise SystemExit('build failed: '+arm)
env=os.environ.copy()
env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
rows=[]
for case in ['si','srvo3']:
 for ranks in [1,2]:
  reference=None
  for i,arm in enumerate(['baseline','baseline']+['baseline','candidate']*3):
   out=root/'runs-attempt2'/f'{case}-np{ranks}-{i}-{arm}';out.mkdir(parents=True)
   env['RANK_METRICS']=str(out)
   binary=root/('target-'+arm)/'release/baandi'
   cmd=['timeout','600','nice','-n','10','/usr/local/mpi/bin/mpirun','--bind-to','none','-np',str(ranks),'bash',str(root/'rank.sh'),str(binary),'crpa',str(root/(case+'.toml')),'--output-dir',str(out/'output')]
   load=os.getloadavg();t=time.monotonic()
   with (out/'run.log').open('w') as log: rc=subprocess.call(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
   row=dict(case=case,ranks=ranks,arm=arm,index=i,command=cmd,elapsed_seconds=time.monotonic()-t,exit_code=rc,load_before=load,load_after=os.getloadavg(),rank_metrics={f.name:f.read_text().strip() for f in out.glob('rank-*.time')})
   rows.append(row);(root/'measurements-attempt2.json').write_text(json.dumps(rows,indent=2)+'\n')
   if rc: raise SystemExit('run failed: '+str(out))
   files={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (out/'output').glob('crpa*') if f.is_file()}
   if not files or 'crpa.json' not in files: raise SystemExit('missing output')
   row['output_sha256']=files
   if reference is None: reference=files
   row['exact_output_identity']=files==reference
   (root/'measurements-attempt2.json').write_text(json.dumps(rows,indent=2)+'\n')
   if files!=reference: raise SystemExit('output mismatch: '+str(out))
(root/'measurement-attempt2.exit').write_text('0\n')
