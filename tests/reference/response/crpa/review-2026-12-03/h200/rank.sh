#!/bin/bash
set -eu
rank=${OMPI_COMM_WORLD_RANK:?}
cpu=$((88 + 2 * rank))
exec taskset -c "$cpu" python3 "$HOME/test/baandi-review-20261203/pr69/rank_time.py" "$@"
