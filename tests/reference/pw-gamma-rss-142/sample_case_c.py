#!/usr/bin/env python3
"""Author: Codex. Same-node, singleton-process Case C memory sampler."""
import argparse,hashlib,json,os,pathlib,subprocess,time
p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('engine',choices=['baandi','qe']);p.add_argument('--binary',required=True);p.add_argument('--label',required=True);p.add_argument('--cpu',type=int,default=36);p.add_argument('--limit',type=int,default=1200);p.add_argument('--memory-trim',choices=['off','on']);a=p.parse_args();r=pathlib.Path(a.root).resolve();binary=pathlib.Path(a.binary).resolve();inp=r/'inputs'/('case-c.toml' if a.engine=='baandi' else 'case-c-qe.in');out=r/'results'/a.label
if out.exists() or (r/'logs'/f'{a.label}.rss.json').exists():raise SystemExit('Refusing overwrite')
(r/'results').mkdir(exist_ok=True);(r/'logs').mkdir(exist_ok=True)
env={k:v for k,v in os.environ.items() if not k.startswith(('BAANDI_','REFSCF_','P14'))};env.update({k:'1' for k in ['RAYON_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']});env['TMPDIR']=str(r/'tmp')
if a.memory_trim is not None:env['BAANDI_REFSCF_MEMORY_TRIM']=a.memory_trim
cmd=['taskset','-c',str(a.cpu),str(binary)]+(['run',str(inp),'--output-dir',str(out)] if a.engine=='baandi' else ['-in',str(inp)])
rec={'author':'Codex','source_sha':'63d53caf08cd15f4631060bf2aa63994b20ca38d' if a.engine=='baandi' else None,'case':'original Case C / TEMPOH','engine':a.engine,'requested_memory_trim':a.memory_trim,'source_variant':'unmodified baseline' if binary.name=='baandi-baseline' else 'diagnostic or candidate; see binary hash and patch provenance','command':cmd,'cpu':a.cpu,'ranks':1,'threads':1,'input_sha256':hashlib.sha256(inp.read_bytes()).hexdigest(),'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),'epoch_start_ns':time.time_ns(),'samples':[]}
with (r/'logs'/f'{a.label}.stdout').open('w') as log:
 start=time.monotonic();proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,cwd=r,env=env);timed_out=False
 while True:
  t=time.monotonic()-start
  if t>a.limit and not timed_out:proc.terminate();timed_out=True
  if t>a.limit+10:proc.kill()
  try:
   m={}
   for line in pathlib.Path(f'/proc/{proc.pid}/status').read_text().splitlines():
    if line.startswith(('VmRSS:','VmHWM:','RssAnon:','RssFile:','VmSize:','Threads:')):
     k,v,*_=line.split();m[k[:-1]]=int(v)
   rec['samples'].append({'elapsed_s':t,**m})
  except FileNotFoundError:pass
  pid,status,usage=os.wait4(proc.pid,os.WNOHANG)
  if pid:proc.returncode=os.waitstatus_to_exitcode(status);break
  time.sleep(.1)
rec.update(exit_code=proc.returncode,timed_out=timed_out,wall_s=time.monotonic()-start,peak_rss_kib=usage.ru_maxrss,user_s=usage.ru_utime,system_s=usage.ru_stime)
(r/'logs'/f'{a.label}.rss.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps({k:v for k,v in rec.items() if k!='samples'}));raise SystemExit(124 if timed_out else (0 if proc.returncode==0 else 1))
