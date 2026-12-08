#!/bin/bash
# H200 S4a: NC bit-identity (base 2455efc1 vs branch) and MPI parity P=1,2,4 (branch)
set -uo pipefail
source ~/test/baandi-claude-main/s4a-env.sh
W=$D/s4a-par; cd $W
for v in $(env | grep -o "^BAANDI_[A-Z0-9_]*" || true); do unset "$v"; done
NEW=$D/target-s4a/release/baandi; OLD=$D/target-s4a-base/release/baandi
sha256sum $NEW $OLD > binaries.sha256
sub(){ sed -e "s#<PSEUDO_GBRV>#$D/gbrv#g" -e "s#<PSEUDO_PSL>#$D/pslib#g" -e "s#<PSEUDO_DOJO>#$D/pseudo/dojo#g" "$1" > "$2"; }
run(){ # dir bin np cores
  local d=$1; mkdir -p $d; [ -f $d/exit_code ] && [ "$(cat $d/exit_code)" = 0 ] && return
  local rc=0
  ( cd $d && OMP_NUM_THREADS=1 taskset -c $4 mpirun -np $3 --bind-to none $2 run input.toml --output-dir out --no-progress > stdout.log 2> stderr.log ) || rc=$?
  echo $rc > $d/exit_code; echo "$(date -Is) $d rc=$rc"
}
for f in nc/*.toml; do c=$(basename $f .toml)
  for arm in old new; do mkdir -p runs/$c/$arm; sub $f runs/$c/$arm/input.toml; done
  run runs/$c/old $OLD 1 88; run runs/$c/new $NEW 1 88
done
for f in par/*.toml; do c=$(basename $f .toml)
  for np in 1 2 4; do mkdir -p runs/$c/np$np; sub $f runs/$c/np$np/input.toml; done
  run runs/$c/np1 $NEW 1 88; run runs/$c/np2 $NEW 2 88,89; run runs/$c/np4 $NEW 4 88,89,90,91
done
touch par.done
