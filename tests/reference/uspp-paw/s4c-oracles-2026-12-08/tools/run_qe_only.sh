#!/bin/bash
# USPP-S4c: run QE 7.6 alone on <inputs>/<dir>/qe.in (sign/unit check and diagnostics).
# usage: run_qe_only.sh <inputs dir> <runs dir> <dir> <class uspp|paw> <np> <pe-list>
# Settings: as tools/run_case.sh (S4C_DEPS, S4C_PW, S4C_PSEUDO_GBRV, S4C_PSEUDO_PSL; S4C_BAANDI unused).
set -uo pipefail
[ $# -eq 6 ] || { echo "usage: $0 <inputs> <runs> <dir> <uspp|paw> <np> <pe-list>" >&2; exit 2; }
: "${S4C_DEPS:?}" "${S4C_PW:?}" "${S4C_PSEUDO_GBRV:?}" "${S4C_PSEUDO_PSL:?}"
inputs=$(realpath -e "$1") || exit 1
runs=$2; sub=$3; cls=$4; np=$5; pe=$6
case $cls in uspp) pd=$S4C_PSEUDO_GBRV ;; paw) pd=$S4C_PSEUDO_PSL ;; *) echo "unknown class $cls" >&2; exit 1 ;; esac
[ -f "$inputs/$sub/qe.in" ] || { echo "run_qe_only.sh: no $inputs/$sub/qe.in" >&2; exit 1; }
export LD_LIBRARY_PATH=${S4C_MKL_LIB:-/opt/intel/oneapi/mkl/2026.1/lib/intel64}:$S4C_DEPS/lib${S4C_EXTRA_LIB:+:$S4C_EXTRA_LIB}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PATH=$S4C_DEPS/bin:$PATH OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$runs/$sub" || exit 1
d=$(realpath -e "$runs/$sub") || exit 1
cd "$d" || { echo "run_qe_only.sh: cannot enter $d" >&2; exit 1; }
sed -e "s#<PSEUDO_DIR>#$pd#g" "$inputs/$sub/qe.in" > qe.in
sha256sum "$inputs/$sub/qe.in" > qe.in.template.sha256
sha256sum "$S4C_PW" > binary.sha256
prefix=$(sed -n "s/^ *prefix *= *'\(.*\)'.*/\1/p" qe.in)
rc=0
/usr/bin/time -v -o time.log mpirun -np "$np" --map-by "pe-list=$pe:ordered" --bind-to core \
  "$S4C_PW" -nk 4 -in qe.in > qe.out 2> stderr.log || rc=$?
echo "$rc" > exit_code
[ -f "tmp_qe/$prefix.save/data-file-schema.xml" ] && cp "tmp_qe/$prefix.save/data-file-schema.xml" data-file-schema.xml
[ "$(pwd -P)" = "$d" ] && rm -rf -- "$d/tmp_qe"
echo "$(date -Is) $sub qe rc=$rc"
exit "$rc"
