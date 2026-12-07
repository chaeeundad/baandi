#!/usr/bin/env python3
"""Author: Codex. Single-process Linux RSS sampling; no MPI aggregation claim."""
import argparse,hashlib,json,os,pathlib,subprocess,time
p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('case');p.add_argument('--cpu',type=int,default=92);p.add_argument('--limit',type=int,default=600);p.add_argument('--binary');p.add_argument('--label');a=p.parse_args();r=pathlib.Path(a.root).resolve();binary=pathlib.Path(a.binary).resolve() if a.binary else r/'target/release/baandi';label=a.label or a.case;inp=r/'inputs'/f'{a.case}.toml';out=r/'results'/label
if out.exists():raise SystemExit('Refusing overwrite')
(r/'logs').mkdir(exist_ok=True);env={k:v for k,v in os.environ.items() if not k.startswith(('BAANDI_','REFSCF_','P14'))};env.update({k:'1' for k in ['RAYON_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']});env['TMPDIR']=str(r/'tmp')
cmd=['taskset','-c',str(a.cpu),str(binary),'run',str(inp),'--output-dir',str(out)]
rec={'author':'Codex','source_sha':'63d53caf08cd15f4631060bf2aa63994b20ca38d','scope':'Separate synthetic fixture, not original #142 A-D','command':cmd,'cpu':a.cpu,'ranks':1,'threads':1,'input_sha256':hashlib.sha256(inp.read_bytes()).hexdigest(),'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),'samples':[],'epoch_start_ns':time.time_ns()}
with (r/'logs'/f'{label}.stdout').open('w') as log:
 start=time.monotonic();proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,cwd=r,env=env);timed_out=False
 while True:
  t=time.monotonic()-start
  if t>a.limit and not timed_out:proc.terminate();timed_out=True
  try:
   status=pathlib.Path(f'/proc/{proc.pid}/status').read_text();m={}
   for line in status.splitlines():
    if line.startswith(('VmRSS:','VmHWM:','RssAnon:','RssFile:','VmSize:','Threads:')):
     key,value,*_=line.split();m[key[:-1]]=int(value)
   rec['samples'].append({'elapsed_s':t,**m})
  except FileNotFoundError:pass
  pid,status,usage=os.wait4(proc.pid,os.WNOHANG)
  if pid:proc.returncode=os.waitstatus_to_exitcode(status);break
  time.sleep(.1)
rec.update(exit_code=proc.returncode,timed_out=timed_out,wall_s=time.monotonic()-start,peak_rss_kib=usage.ru_maxrss,user_s=usage.ru_utime,system_s=usage.ru_stime)
(r/'logs'/f'{label}.rss.json').write_text(json.dumps(rec,indent=2)+'\n')
print(json.dumps({k:v for k,v in rec.items() if k!='samples'}))
