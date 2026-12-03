from pathlib import Path
import json,csv,hashlib,shutil,tarfile,platform,subprocess
root=Path.home()/'test/baandi-review-20261203/pr69'
out=root/'evidence';out.mkdir(exist_ok=True)
rows=json.loads((root/'measurements-attempt2.json').read_text())
for name in ['measurements.json','measurements-attempt2.json','measure.log','measure-attempt2.log','si.toml','srvo3.toml','build.sh','rank.sh','rank_time.py','measure.py','measure-attempt2.py']:
 if (root/name).exists(): shutil.copy2(root/name,out/name)
shutil.copytree(root/'logs',out/'logs',dirs_exist_ok=True)
for run in (root/'runs-attempt2').iterdir():
 dest=out/'runs'/run.name;dest.mkdir(parents=True,exist_ok=True)
 for f in run.iterdir():
  if f.is_file(): shutil.copy2(f,dest/f.name)
 if '-0-baseline' in run.name and (run/'output').exists():
  d=out/'scientific'/run.name;d.mkdir(parents=True,exist_ok=True)
  for f in (run/'output').glob('crpa*'):
   if f.is_file(): shutil.copy2(f,d/f.name)
shutil.copytree(root/'runs',out/'attempt1',dirs_exist_ok=True)
with (out/'runs.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['case','ranks','index','arm','launcher_seconds','rank','peak_rss_kib','rank_seconds','rank_exit','launch_exit','exact_output_identity'])
 for x in rows:
  for rank in range(x['ranks']):
   metric=x['rank_metrics'].get(f'rank-{rank}.time','').split()
   w.writerow([x['case'],x['ranks'],x['index'],x['arm'],x['elapsed_seconds'],rank,*(metric if len(metric)==3 else ['','','']),x['exit_code'],x.get('exact_output_identity',False)])
files=[root/'si.toml',root/'srvo3.toml',*list((root/'pseudo').iterdir()),root/'target-baseline/release/baandi',root/'target-candidate/release/baandi']
manifest=dict(host=platform.node(),platform=platform.platform(),hashes={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},complete=len(rows)==32 and all(x['exit_code']==0 and x.get('exact_output_identity') for x in rows),rss_method='Linux wait4 ru_maxrss in KiB per rank, not summed',raw_results_root=str(root/'runs-attempt2'),excluded='Full progress.jsonl logs remain in the raw remote directories; one full scientific output set per case/rank is stored, all run output hashes are retained.')
manifest['rustc']=subprocess.check_output([str(Path.home()/'test/baandi-codex-pwao-s1b-db110222/toolchain/1.99.1-x86_64-unknown-linux-gnu/bin/rustc'),'--version'],text=True).strip()
manifest['mpi']=subprocess.check_output(['/usr/local/mpi/bin/mpirun','--version'],text=True).strip()
(out/'cpu-topology.txt').write_text(subprocess.check_output(['lscpu'],text=True))
(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
with tarfile.open(root/'evidence.tar.gz','w:gz') as tar: tar.add(out,arcname='evidence')
print(json.dumps(manifest,indent=2))
