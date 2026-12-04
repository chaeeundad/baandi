#!/bin/bash
kind="$1"; n="$2"; rank="$OMPI_COMM_WORLD_RANK"
out="$PWD/$kind$n"
if [[ "$rank" != 0 ]]; then out="$out-rank$rank"; fi
exec ./baandi ces collective.toml --output-dir "$out"
