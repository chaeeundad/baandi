#!/bin/bash
set -u
source ~/baandi-validation/work/claude-main-relaxwarm-b6df0274/env.sh
ulimit -v 16000000
cd $W/src
git checkout -q -- . && git clean -fdq && git apply $W/patch-final.diff || { echo "apply failed"; exit 2; }
echo "== head $(git rev-parse HEAD) diff $(sha256sum $W/patch-final.diff | cut -c1-16) $(date -u +%FT%TZ)"
diskcheck
cargo fmt --all -- --check > $W/out/final-fmt.log 2>&1; echo "== fmt rc=$?"
BINT=$(taskset -c 4-7 cargo test --release -p dft-engine --test uspp_paw_relax_warm --no-run 2>&1 | tee $W/out/final-build-engine.log | grep -o '/[^ )]*uspp_paw_relax_warm-[0-9a-f]*'); echo "== engine test binary $BINT $(sha256sum $BINT | cut -c1-16)"
BINC=$(taskset -c 4-7 cargo test --release -p dft-cli --test uspp_paw_relax_warm_cli --no-run 2>&1 | tee $W/out/final-build-cli.log | grep -o '/[^ )]*uspp_paw_relax_warm_cli-[0-9a-f]*'); echo "== cli test binary $BINC $(sha256sum $BINC | cut -c1-16)"
taskset -c 4-7 cargo build --release -p dft-cli > $W/out/final-build-bin.log 2>&1; echo "== dft-cli build rc=$? sha256 $(sha256sum $CARGO_TARGET_DIR/release/dft-cli | cut -d' ' -f1)"
( cd $W/src/crates/dft-cli && /usr/bin/time -f "wall %e s" taskset -c 4-7 $BINC --include-ignored --nocapture --test-threads=1 > $W/out/final-cli-tests.log 2>&1; echo rc=$? >> $W/out/final-cli-tests.log )
echo "== cli tests"; grep -E "^test |test result|rc=|wall" $W/out/final-cli-tests.log | cut -c1-200
( cd $W/src/crates/dft-engine && /usr/bin/time -f "wall %e s" taskset -c 4-7 $BINT --include-ignored --nocapture --test-threads=1 --skip real_dataset > $W/out/final-synthetic.log 2>&1; echo rc=$? >> $W/out/final-synthetic.log )
echo "== synthetic"; grep -E "^test |test result|rc=|wall" $W/out/final-synthetic.log | cut -c1-200
for c in uspp-si uspp-mgo paw-si paw-mgo; do
  ( cd $W/src/crates/dft-engine && S4B_PSEUDO_GBRV=$U S4B_PSEUDO_PSL=$U WARM_CASES=$c WARM_THREADS=4 WARM_HISTORY=1 /usr/bin/time -f "wall %e s" taskset -c 4-7 $BINT --ignored --nocapture --exact --test-threads=1 real_dataset_cold_equals_warm_and_finite_differences > $W/out/final-real-$c.log 2>&1; echo rc=$? >> $W/out/final-real-$c.log )
  echo "== real $c $(grep -E 'test result|wall' $W/out/final-real-$c.log | tr '\n' ' ') $(tail -1 $W/out/final-real-$c.log)"
done
echo "FINAL DONE $(date -u +%FT%TZ)"
