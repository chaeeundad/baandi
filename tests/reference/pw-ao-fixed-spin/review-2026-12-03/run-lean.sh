#!/bin/bash
set -u
review=/scr/mino/rustdft/codex-pwao-s1b-db110222/review-20261203
find "$review/formal" -name '._*' -type f -delete
cd "$review" || exit 90
if [ -f lean-check.log ]; then mv lean-check.log lean-attempt1-archive-metadata.log; fi
export LEAN_NUM_THREADS=1
timeout 600 nice -n 15 taskset -c 71 bash scripts/check_lean.sh > lean-check.log 2>&1
rc=$?
echo "$rc" > lean-check.exit
exit "$rc"
