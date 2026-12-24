#!/bin/bash
# usage: run_fd.sh <inputs dir> <runs dir> <baandi binary> <np> <pe-list> <case>...
# Runs every geometry (base, x/y/z +-h, x +-2h) of each case in order with
# MPI, pinned to the cores of <pe-list>. Pseudopotential placeholders are
# replaced from PSEUDO_GBRV / PSEUDO_PSL (directories on this machine).
# Environment: source the dev08 MPI/MKL environment first (DEF003 env.sh of
# tests/reference/uspp-paw/def-baandi-003-2026-12-07/tools); no BAANDI_*
# switch is set.
set -uo pipefail
inputs=$1; runs=$2; bin=$(realpath -e "$3"); np=$4; pe=$5; shift 5
: "${PSEUDO_GBRV:?}" "${PSEUDO_PSL:?}"
for v in $(env | grep -o "^BAANDI_[A-Z0-9_]*" || true); do unset "$v"; done
for c in "$@"; do
  for tag in base x+h x-h y+h y-h z+h z-h x+2h x-2h; do
    d=$runs/$c/$tag
    mkdir -p "$d"
    [ -f "$d/exit_code" ] && [ "$(cat "$d/exit_code")" = 0 ] && continue
    sed -e "s#<PSEUDO_GBRV>#$PSEUDO_GBRV#g" -e "s#<PSEUDO_PSL>#$PSEUDO_PSL#g" "$inputs/$c/$tag/input.toml" > "$d/input.toml"
    sha256sum "$inputs/$c/$tag/input.toml" > "$d/input.template.sha256"
    sha256sum "$bin" > "$d/binary.sha256"
    rc=0
    ( cd "$d" && /usr/bin/time -v -o time.log mpirun -np "$np" --map-by "pe-list=$pe:ordered" --bind-to core \
        "$bin" run input.toml --output-dir out --no-progress > stdout.log 2> stderr.log ) || rc=$?
    echo "$rc" > "$d/exit_code"
    echo "$(date -Is) $c $tag rc=$rc"
  done
done
