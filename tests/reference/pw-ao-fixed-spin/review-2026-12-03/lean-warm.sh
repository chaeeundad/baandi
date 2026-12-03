#!/bin/bash
cd /scr/mino/rustdft/codex-pwao-s1b-db110222/review-20261203 || exit 90
export LEAN_NUM_THREADS=1
timeout 600 nice -n 15 taskset -c 71 bash scripts/check_lean.sh targeted/formal/BaandiMath > lean-targeted-warm.log 2>&1
rc=$?
echo "$rc" > lean-targeted-warm.exit
exit "$rc"
