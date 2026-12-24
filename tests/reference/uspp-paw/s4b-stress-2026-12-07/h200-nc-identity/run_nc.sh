#!/bin/bash
# H200 S4b: NC bit identity, base origin/main 2455efc1 (S4a base binary) vs branch.
set -uo pipefail
source ~/test/baandi-claude-main/s4b-env.sh
W=$D/s4b-nc; cd $W
for v in $(env | grep -o "^BAANDI_[A-Z0-9_]*" || true); do unset "$v"; done
NEW=$D/target-s4b/release/baandi; OLD=$D/target-s4a-base/release/baandi
sha256sum $NEW $OLD > binaries.sha256
run(){ # dir bin cores
  local d=$1; local c=$(basename $(dirname $d)); local rc=0
  sed -e "s#<PSEUDO_DOJO>#$D/pseudo/dojo#g" inputs/$c.toml > $d/input.toml
  local cmd=run; case $c in *relax*) cmd=relax;; esac
  if [ $cmd = relax ]; then
    ( cd $d && OMP_NUM_THREADS=1 taskset -c $3 $2 relax input.toml --output-dir out > stdout.log 2> stderr.log ) || rc=$?
  else
    ( cd $d && OMP_NUM_THREADS=1 taskset -c $3 $2 run input.toml --output-dir out --no-progress > stdout.log 2> stderr.log ) || rc=$?
  fi
  echo $rc > $d/exit_code; echo "$(date -Is) $d rc=$rc"
}
i=0
for f in inputs/*.toml; do c=$(basename $f .toml); core=$((80+2*i)); i=$((i+1))
  ( for arm in old new; do mkdir -p runs/$c/$arm; done
    run runs/$c/old $OLD $core; run runs/$c/new $NEW $core ) &
done
wait
touch nc.done
