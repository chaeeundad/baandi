from pathlib import Path
import subprocess,os
r=Path.home()/'test/cq167'; p=Path.home()/'test/baandi-review-20261203/pr122/target/debug/deps'
binary=max((f for f in p.glob('hi_mcp-*') if f.is_file() and not f.suffix and os.access(f,os.X_OK)),key=lambda f:f.stat().st_mtime_ns)
env=dict(os.environ,BAANDI_TEST_TMP=str(Path.home()/'test/t167'),TMPDIR=str(Path.home()/'test/t167'),RUST_TEST_THREADS='1',OMP_NUM_THREADS='1')
with (r/'logs/hi-queue-recheck.log').open('w') as out:
 print('Executable:',binary,file=out,flush=True)
 result=subprocess.run(['timeout','120',str(binary),'regression_pr149_queued_job_rechecks_host_health_at_dependency_release','--exact','--nocapture'],env=env,stdout=out,stderr=subprocess.STDOUT)
(r/'logs/hi-queue-recheck.exit').write_text(str(result.returncode)+'\n')
