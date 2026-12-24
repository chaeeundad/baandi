#!/bin/bash
set -u
source ~/baandi-validation/work/claude-main-symderiv-b6df0274/env.sh
cd $W/src
git reset -q --hard b6df0274 && git clean -fdq
git apply $W/laneB-symderiv.diff && echo "applied head $(git rev-parse HEAD) diff sha256 $(sha256sum $W/laneB-symderiv.diff | cut -c1-64)"
cargo fmt --all && git diff > $W/laneB-symderiv-fmt.diff && echo "after fmt: $(sha256sum $W/laneB-symderiv-fmt.diff | cut -c1-64)"
cargo fmt --all -- --check && echo "fmt check rc=0"
