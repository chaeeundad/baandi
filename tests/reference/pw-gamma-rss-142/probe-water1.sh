#!/bin/bash
# Author: Codex. Only the small synthetic fixture; no original-case claim.
set -u
root="$HOME/test/baandi-142-63d53caf"
while [ ! -f "$root/logs/build.exit" ]; do sleep 2; done
if [ "$(cat "$root/logs/build.exit")" != 0 ]; then exit 1; fi
python3 "$root/sample_rss.py" "$root" water1 --cpu 92 --limit 600 > "$root/logs/water1-wrapper.log" 2>&1
printf '%s\n' "$?" > "$root/logs/water1-wrapper.exit"
