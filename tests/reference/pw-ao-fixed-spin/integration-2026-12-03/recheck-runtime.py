import pathlib,os,subprocess,json,hashlib
home=pathlib.Path.home()
root=home/'test/baandi-review-20261203/pr122-integration'
target=home/'test/baandi-review-20261203/pr122/target/debug/deps'
choices=[p for p in target.glob('reference_runtime-*') if p.is_file() and os.access(p,os.X_OK)]
exe=max(choices,key=lambda p:p.stat().st_mtime_ns)
scratch=home/'test/t122';scratch.mkdir(exist_ok=True)
env=dict(os.environ,BAANDI_TEST_TMP=str(scratch),TMPDIR=str(scratch),RUST_TEST_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
cmd=[str(exe),'--exact','cli_plain_observe_and_agent_have_identical_outputs','--nocapture']
with (root/'logs-warm/runtime-short-path.log').open('w') as log:rc=subprocess.call(cmd,cwd=root/'src',env=env,stdout=log,stderr=subprocess.STDOUT)
(root/'logs-warm/runtime-short-path.json').write_text(json.dumps(dict(command=cmd,exit_code=rc,executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),scratch=str(scratch),source_change=False),indent=2)+'\n')
print(rc)
