#!/bin/bash
# USPP-S4c: ABINIT attempt on the same UPF files. usage: run_abinit.sh <abi file> <rundir>
# Settings: S4C_ABINIT (abinit binary), S4C_PSEUDO_GBRV / S4C_PSEUDO_PSL, optional S4C_ABINIT_LIB.
set -uo pipefail
: "${S4C_ABINIT:?}" "${S4C_PSEUDO_GBRV:?}" "${S4C_PSEUDO_PSL:?}"
abi=$(realpath -e "$1") || exit 1
case $(basename "$abi") in uspp-*) pd=$S4C_PSEUDO_GBRV ;; paw-*) pd=$S4C_PSEUDO_PSL ;; *) exit 1 ;; esac
mkdir -p "$2" || exit 1
cd "$2" || { echo "cannot enter $2" >&2; exit 1; }
export LD_LIBRARY_PATH=${S4C_ABINIT_LIB:+$S4C_ABINIT_LIB:}${LD_LIBRARY_PATH:-}
sed -e "s#<PSEUDO_DIR>#$pd#" "$abi" > input.abi
sha256sum "$S4C_ABINIT" > binary.sha256
rc=0
"$S4C_ABINIT" input.abi > abinit.log 2>&1 || rc=$?
echo "$rc" > exit_code
echo "rc=$rc"
