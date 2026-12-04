#!/bin/bash
set -u
root="$HOME/test/cq167"
cd "$root/collective" || exit 90
export PATH="$HOME/test/baandi-codex-pwao-s1b-db110222/toolchain/1.99.1-x86_64-unknown-linux-gnu/bin:/usr/local/mpi/bin:$PATH"
export CARGO_HOME="$HOME/test/baandi-codex-pwao-s1b-db110222/cargo-home"
export CARGO_TARGET_DIR="$HOME/test/baandi-review-20261203/pr122/target"
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=4 CARGO_INCREMENTAL=0
export BAANDI_TEST_TMP="$HOME/test/t167" TMPDIR="$HOME/test/t167" MPICC=/usr/local/mpi/bin/mpicc
export RUST_TEST_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CHECK_SCCACHE=0 CHECK_TEST_JOBS=4
unset RUSTC_WRAPPER
python3 - <<'PY' > "$root/logs/archive-metadata-quarantine.log" 2>&1
from pathlib import Path
import json,shutil
r=Path.cwd(); destination=r.parent/'appledouble-quarantine'
manifest={line.split('  ',1)[1] for line in (r.parent/'source-tree.sha256').read_text().splitlines()}
for p in sorted(r.rglob('._*')):
 if not p.is_file(): continue
 rel=p.relative_to(r)
 assert str(rel) not in manifest
 assert p.read_bytes().startswith(bytes.fromhex('0005160700020000')),(rel,'not AppleDouble')
 q=destination/rel;q.parent.mkdir(parents=True,exist_ok=True);shutil.move(p,q)
 print('Quarantined untracked AppleDouble:',rel)
PY
rc=$?; echo "$rc" > "$root/logs/archive-metadata-quarantine.exit"; [[ "$rc" == 0 ]] || exit 91
sha256sum --quiet -c ../source-tree.sha256 > "$root/logs/final6-source-tree.log" 2>&1
rc=$?; echo "$rc" > "$root/logs/final6-source-tree.exit"; [[ "$rc" == 0 ]] || exit 92
python3 - <<'PY' > "$root/logs/source-scan-recheck.log" 2>&1
from pathlib import Path
import subprocess,os
p=Path(os.environ['CARGO_TARGET_DIR'])/'debug/deps'
for prefix,test in [('all-','switches::no_baandi_env_reads_outside_switches_module'),('driver_routing-','switch_reads_are_owned_by_selector')]:
 found=[]
 for f in p.glob(prefix+'*'):
  if not f.is_file() or f.suffix or not os.access(f,os.X_OK):continue
  listed=subprocess.run([str(f),'--list'],capture_output=True,text=True)
  if test+': test' in listed.stdout:found.append(f)
 assert found,test
 # The newest compiled matching executable is from the completed full gate.
 f=max(found,key=lambda x:x.stat().st_mtime_ns)
 print('Executable:',f,'test:',test,flush=True)
 subprocess.run([str(f),test,'--exact','--nocapture'],check=True)
PY
rc=$?; echo "$rc" > "$root/logs/source-scan-recheck.exit"; [[ "$rc" == 0 ]] || exit 93
timeout 1800 nice -n 10 bash scripts/check.sh full > "$root/logs/final6-full.log" 2>&1
echo "$?" > "$root/logs/final6-full.exit"
echo done > "$root/logs/final6-gates.done"
