#!/bin/bash
# usage: baandi_run.sh <rundir with input.toml> <baandi binary> <np> <pe-list>
# Settings: see env.sh (DEF003_DEPS required).
set -euo pipefail
[ $# -eq 4 ] || { echo "usage: $0 <rundir> <binary> <np> <pe-list>" >&2; exit 2; }
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/env.sh"
d=$1; np=$3; pe=$4
bin=$(realpath -e "$2")
cd "$d" || { echo "baandi_run.sh: cannot enter $d" >&2; exit 1; }
[ -f input.toml ] || { echo "baandi_run.sh: no input.toml in $d" >&2; exit 1; }
sha256sum input.toml > input.toml.sha256
sha256sum "$bin" > binary.sha256
rc=0
/usr/bin/time -v -o time.log "$DEF003_DEPS/bin/mpirun" -np "$np" --map-by "pe-list=$pe:ordered" --bind-to core \
  "$bin" run input.toml --output-dir out --no-progress > stdout.log 2> stderr.log || rc=$?
echo "$rc" > exit_code
exit "$rc"
