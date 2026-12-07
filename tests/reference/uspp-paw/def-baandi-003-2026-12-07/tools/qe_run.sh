#!/bin/bash
# usage: qe_run.sh <rundir with qe.in> <np> <pe-list>
# Settings: see env.sh (DEF003_DEPS required) and
#   DEF003_PW   path to the QE 7.6 pw.x binary (required; on dev08 /scr/mino/oracles/qe-7.6/bin/pw.x)
# qe.in must set outdir = './tmp_qe' (relative), which is removed after the run.
set -euo pipefail
[ $# -eq 3 ] || { echo "usage: $0 <rundir> <np> <pe-list>" >&2; exit 2; }
: "${DEF003_PW:?set DEF003_PW to the pw.x binary}"
[ -x "$DEF003_PW" ] || { echo "qe_run.sh: $DEF003_PW is not executable" >&2; exit 1; }
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/env.sh"
np=$2; pe=$3
d=$(realpath -e "$1")
cd "$d" || { echo "qe_run.sh: cannot enter $d" >&2; exit 1; }
[ -f qe.in ] || { echo "qe_run.sh: no qe.in in $d" >&2; exit 1; }
sha256sum qe.in > qe.in.sha256
rc=0
/usr/bin/time -v -o time.log "$DEF003_DEPS/bin/mpirun" -np "$np" --map-by "pe-list=$pe:ordered" --bind-to core \
  "$DEF003_PW" -nk "$np" -in qe.in > qe.out 2> stderr.log || rc=$?
echo "$rc" > exit_code
# Remove only the scratch directory inside the verified run directory.
[ "$(pwd -P)" = "$d" ] && rm -rf -- "$d/tmp_qe"
exit "$rc"
