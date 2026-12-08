#!/bin/bash
# USPP-S4c: run QE 7.6 and then BAANDI on one case/geometry, on the same FFT grids.
# usage: run_case.sh <inputs dir> <runs dir> <case> <geom> <np> <pe-list>
# Settings (environment variables, all required; the script stops if one is missing):
#   S4C_DEPS          MPI prefix (bin/mpirun, lib/)
#   S4C_PW            QE 7.6 pw.x binary
#   S4C_BAANDI        BAANDI binary (dft-cli, --features mkl,mpi)
#   S4C_PSEUDO_GBRV   directory of the GBRV USPP files (cases uspp-*)
#   S4C_PSEUDO_PSL    directory of the PSlibrary 1.0.0 PAW files (cases paw-*)
# Optional: S4C_MKL_LIB, S4C_EXTRA_LIB (library directories), S4C_SKIP_QE=1 (reuse qe.out).
# On dev08 (2026-12-08): the values in dev08/env.sh (machine paths written as <...> placeholders).
set -uo pipefail
[ $# -eq 6 ] || { echo "usage: $0 <inputs> <runs> <case> <geom> <np> <pe-list>" >&2; exit 2; }
: "${S4C_DEPS:?}" "${S4C_PW:?}" "${S4C_BAANDI:?}" "${S4C_PSEUDO_GBRV:?}" "${S4C_PSEUDO_PSL:?}"
inputs=$(realpath -e "$1") || exit 1
runs=$2; case=$3; geom=$4; np=$5; pe=$6
src=$inputs/$case/$geom
[ -f "$src/qe.in" ] && [ -f "$src/baandi.toml.in" ] || { echo "run_case.sh: inputs missing in $src" >&2; exit 1; }
case $case in uspp-*) pd=$S4C_PSEUDO_GBRV ;; paw-*) pd=$S4C_PSEUDO_PSL ;; *) echo "unknown class: $case" >&2; exit 1 ;; esac
[ -d "$pd" ] || { echo "run_case.sh: no pseudo dir $pd" >&2; exit 1; }
export LD_LIBRARY_PATH=${S4C_MKL_LIB:-/opt/intel/oneapi/mkl/2026.1/lib/intel64}:$S4C_DEPS/lib${S4C_EXTRA_LIB:+:$S4C_EXTRA_LIB}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PATH=$S4C_DEPS/bin:$PATH OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
for v in $(env | grep -o "^BAANDI_[A-Z0-9_]*" || true); do unset "$v"; done
d=$runs/$case/$geom
mkdir -p "$d/qe" "$d/baandi" || exit 1
d=$(realpath -e "$d") || exit 1

# --- QE ---
cd "$d/qe" || { echo "run_case.sh: cannot enter $d/qe" >&2; exit 1; }
if [ "${S4C_SKIP_QE:-0}" != 1 ]; then
  sed -e "s#<PSEUDO_DIR>#$pd#g" "$src/qe.in" > qe.in
  sha256sum "$src/qe.in" > qe.in.template.sha256
  sha256sum "$S4C_PW" > binary.sha256
  rc=0
  /usr/bin/time -v -o time.log mpirun -np "$np" --map-by "pe-list=$pe:ordered" --bind-to core \
    "$S4C_PW" -nk 4 -in qe.in > qe.out 2> stderr.log || rc=$?
  echo "$rc" > exit_code
  [ -f tmp_qe/$case.save/data-file-schema.xml ] && cp tmp_qe/$case.save/data-file-schema.xml data-file-schema.xml
  [ "$(pwd -P)" = "$d/qe" ] && rm -rf -- "$d/qe/tmp_qe"
  echo "$(date -Is) $case $geom qe rc=$rc"
  [ "$rc" = 0 ] || exit "$rc"
fi
dense=$(grep -m1 "Dense  grid" qe.out | sed -E 's/.*FFT dimensions: \( *([0-9]+), *([0-9]+), *([0-9]+)\).*/[\1, \2, \3]/')
smooth=$(grep -m1 "Smooth grid" qe.out | sed -E 's/.*FFT dimensions: \( *([0-9]+), *([0-9]+), *([0-9]+)\).*/[\1, \2, \3]/')
case $dense in \[*) ;; *) echo "run_case.sh: no dense grid in qe.out" >&2; exit 1 ;; esac
case $smooth in \[*) ;; *) echo "run_case.sh: no smooth grid in qe.out" >&2; exit 1 ;; esac

# --- BAANDI ---
cd "$d/baandi" || { echo "run_case.sh: cannot enter $d/baandi" >&2; exit 1; }
sed -e "s#<FFT_GRID>#$dense#" -e "s#<SMOOTH_GRID>#$smooth#" "$src/baandi.toml.in" > input.template.toml
sed -e "s#<PSEUDO_DIR>#$pd#g" input.template.toml > input.toml
sha256sum "$S4C_BAANDI" > binary.sha256
rc=0
/usr/bin/time -v -o time.log mpirun -np "$np" --map-by "pe-list=$pe:ordered" --bind-to core \
  "$S4C_BAANDI" run input.toml --output-dir out --no-progress > stdout.log 2> stderr.log || rc=$?
echo "$rc" > exit_code
echo "$(date -Is) $case $geom baandi rc=$rc"
exit "$rc"
