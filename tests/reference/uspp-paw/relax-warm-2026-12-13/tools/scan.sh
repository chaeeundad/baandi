#!/bin/bash
set -u
source ~/baandi-validation/work/claude-main-relaxwarm-b6df0274/env.sh
ulimit -v 16000000
cd $W/src
git checkout -q -- . && git clean -fdq && git apply $W/patch2.diff || { echo "apply failed"; exit 2; }
echo "== head $(git rev-parse HEAD) diff $(sha256sum $W/patch2.diff | cut -c1-16)"
diskcheck
cargo fmt --all
cargo fmt --all -- --check; echo fmt-rc=$?
BINT=$(taskset -c 4-7 cargo test --release -p dft-engine --test uspp_paw_relax_warm --no-run 2>&1 | tee $W/out/build-scan.log | grep -o '/[^ )]*uspp_paw_relax_warm-[0-9a-f]*'); echo "== bin $BINT"
[ -x "$BINT" ] || { tail -20 $W/out/build-scan.log; exit 3; }
for t in 5e-13 5e-15 5e-17; do
  S4B_PSEUDO_GBRV=$U S4B_PSEUDO_PSL=$U WARM_CASES=uspp-mgo WARM_PATHS=ions,cell WARM_THREADS=4 WARM_REAL_THRESHOLD_HA=$t /usr/bin/time -f "wall %e s" taskset -c 4-7 $BINT --ignored --nocapture --exact --test-threads=1 real_dataset_cold_equals_warm_and_finite_differences > $W/out/scan-uspp-mgo-$t.log 2>&1; echo rc=$? >> $W/out/scan-uspp-mgo-$t.log
  echo "== scan $t"; grep -E "geometry|rc=|wall" $W/out/scan-uspp-mgo-$t.log
done
echo SCAN DONE
