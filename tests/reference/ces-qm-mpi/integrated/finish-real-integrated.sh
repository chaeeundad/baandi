#!/bin/bash
set -u
root="$HOME/test/cq167"
while [[ ! -f "$root/logs/integrated-real.done" || ! -f "$root/integrated-nonlocal/compare.exit" ]]; do sleep 2; done
python3 -I "$root/validate-failures.py" "$root/integrated-gamma" > "$root/logs/integrated-failure-validation.log" 2>&1
echo "$?" > "$root/logs/integrated-failure-validation.exit"
python3 -I "$root/integrated-repeat.py" > "$root/logs/integrated-repeat.log" 2>&1
echo "$?" > "$root/logs/integrated-repeat.exit"
echo done > "$root/logs/integrated-real-validation.done"
