#!/usr/bin/env python3
"""Author: Codex. Replay original inputs without numerical changes."""
import concurrent.futures, hashlib, json, os, pathlib, subprocess, time
root = pathlib.Path(__file__).resolve().parent
for _ in range(1800):
    if (root / 'logs/build.exit').exists(): break
    time.sleep(1)
else: raise SystemExit('Build did not finish within 30 minutes; no calculations launched')
if (root / 'logs/build.exit').read_text().strip() != '0':
    raise SystemExit('Build failed; no calculations launched')
manifest=json.loads((root/'manifest.json').read_text())
for name, expected in manifest.items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected, name
binary=root/'target/release/baandi'
env={k:v for k,v in os.environ.items() if not k.startswith('BAANDI_')}
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','RAYON_NUM_THREADS']:
    env[key]='1'
env['TMPDIR']=str(root/'tmp')
(root/'logs/binary.sha256').write_text(hashlib.sha256(binary.read_bytes()).hexdigest()+'\n')
def run(case, cpu):
    inp=root/'inputs'/f'{case}.toml'
    record={'author':'Codex','source_sha':'45f5b1b6c5f043739caafd4f7bb9cbc545b5ec36','case':case,'cpu':cpu,'commands':[]}
    for stage, command in [('validate',[str(binary),'validate',str(inp)]), ('run',['taskset','-c',str(cpu),str(binary),'run',str(inp),'--output-dir',str(root/'results'/case)])]:
        started=time.time()
        with (root/'logs'/f'{case}.{stage}.log').open('w') as log:
            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=env,cwd=root)
        record['commands'].append({'command':command,'exit_code':result.returncode,'elapsed_seconds':time.time()-started})
        (root/'logs'/f'{case}.json').write_text(json.dumps(record,indent=2)+'\n')
        if stage=='validate' and result.returncode: break
    return record
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    results=list(pool.map(lambda args:run(*args), [('paddle-40-80',48),('paddle-80-0',49)]))
(root/'logs/pair.json').write_text(json.dumps(results,indent=2)+'\n')
