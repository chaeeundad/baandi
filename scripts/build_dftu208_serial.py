"""Plan (default), or build exact2b729914 on an approved idle Linux host.

No downloads, installations, MPI, SCF or submission. --build is deliberately
separate from printing the plan. The caller must establish a noncontending slot.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import subprocess

PIN = '2b7299140a2399ba37bba57c2fd0216783e1443b'
TOOLCHAIN = '1.99.1'
COMMAND = ['cargo', '+'+TOOLCHAIN, 'build', '--offline', '--locked', '--release',
           '--no-default-features', '-p', 'dft-cli', '--bin', 'baandi']

def capture(argv, cwd):
    return subprocess.check_output(argv, cwd=cwd, text=True, timeout=30).strip()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True, help='isolated clean git checkout at pinned SHA')
    p.add_argument('--output', type=Path, required=True, help='fresh artifact directory outside source')
    p.add_argument('--build', action='store_true')
    a = p.parse_args(); source = a.source.resolve(); out = a.output.resolve()
    if capture(['git','rev-parse','HEAD'],source) != PIN:
        raise SystemExit('source must be exact pinned commit; no automatic checkout')
    if out == source or source in out.parents:
        raise SystemExit('output must be outside source checkout')
    plan={'source':PIN,'tree':capture(['git','rev-parse','HEAD^{tree}'],source),
          'command':COMMAND,'features':'CLI default features disabled; dependency strict-oracle remains enabled; no mpi/mkl/dftd3',
          'toolchain':TOOLCHAIN,'target':'x86_64-unknown-linux-gnu','jobs':1,'timeout_seconds':900,
          'Cargo.lock_sha256':hashlib.sha256((source/'Cargo.lock').read_bytes()).hexdigest(),
          'rust_toolchain_sha256':hashlib.sha256((source/'rust-toolchain.toml').read_bytes()).hexdigest(),
          'binary_sha256':None,'status':'plan only; no Linux binary produced'}
    if not a.build:
        print(json.dumps(plan,indent=2)); return
    if platform.system()!='Linux' or platform.machine()!='x86_64':
        raise SystemExit('requires existing x86_64 Linux; no emulation/installation')
    if capture(['git','status','--porcelain'],source):
        raise SystemExit('source checkout must be clean, including untracked files')
    rust = capture(['rustup','run',TOOLCHAIN,'rustc','-vV'], source)
    if 'host: x86_64-unknown-linux-gnu' not in rust:
        raise SystemExit('wrong Rust host target')
    if any(os.environ.get(k) for k in ['RUSTFLAGS','CARGO_ENCODED_RUSTFLAGS','CARGO_BUILD_TARGET']):
        raise SystemExit('custom flags/target require a separately reviewed build')
    out.mkdir(parents=True, exist_ok=False)
    env=dict(os.environ,CARGO_TARGET_DIR=str(out/'target'),CARGO_BUILD_JOBS='1',CARGO_NET_OFFLINE='true',
             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    plan.update(rustc=rust,status='building')
    receipt=out/'receipt.json'
    try:
        feature_cmd=['cargo','+'+TOOLCHAIN,'tree','--offline','--locked','-p','dft-cli','--no-default-features','-e','features']
        features=capture(feature_cmd,source);(out/'features.txt').write_text(features+'\n')
        plan['feature_tree_sha256']=hashlib.sha256((features+'\n').encode()).hexdigest()
        with (out/'build.log').open('w') as log:
            proc=subprocess.Popen(COMMAND,cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                rc=proc.wait(timeout=900)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGTERM)
                try: proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL); proc.wait()
                plan['exit_code']=124
                raise RuntimeError('build timeout; process group terminated')
        plan['exit_code']=rc
        if rc: raise RuntimeError('build failed; preserve log')
        binary=out/'target/release/baandi'
        links=capture(['ldd',str(binary)],source);(out/'ldd.txt').write_text(links+'\n')
        if 'libmpi' in links.lower() or 'libmkl' in links.lower():
            raise RuntimeError('unexpected MPI/MKL linkage')
        plan.update(status='built; not SCF-qualified',binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                    binary=str(binary),ldd_sha256=hashlib.sha256((links+'\n').encode()).hexdigest())
    except Exception as exc:
        plan.update(status='failed',failure=str(exc)); raise
    finally:
        receipt.write_text(json.dumps(plan,indent=2)+'\n')

if __name__=='__main__':main()
