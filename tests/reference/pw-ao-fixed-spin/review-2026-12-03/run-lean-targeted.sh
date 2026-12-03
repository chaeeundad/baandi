#!/bin/bash
set -eu
review=/scr/mino/rustdft/codex-pwao-s1b-db110222/review-20261203
project="$review/targeted/formal/BaandiMath"
mkdir -p "$project/BaandiMath" "$project/.lake"
cp "$review/formal/BaandiMath/lean-toolchain" "$review/formal/BaandiMath/lakefile.toml" "$review/formal/BaandiMath/lake-manifest.json" "$project/"
cp "$review/formal/BaandiMath/BaandiMath/MixedBasis.lean" "$review/formal/BaandiMath/BaandiMath/MixedBasisSpin.lean" "$project/BaandiMath/"
printf 'import BaandiMath.MixedBasisSpin\n' > "$project/BaandiMath.lean"
cp -a "$review/formal/BaandiMath/.lake/build" "$project/.lake/"
ln -s "$review/formal/BaandiMath/.lake/packages" "$project/.lake/packages"
cd "$review"
export LEAN_NUM_THREADS=1
set +e
timeout 600 nice -n 15 taskset -c 71 bash scripts/check_lean.sh "$project" > lean-targeted.log 2>&1
rc=$?
echo "$rc" > lean-targeted.exit
exit "$rc"
