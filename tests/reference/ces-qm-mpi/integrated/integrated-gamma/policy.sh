#!/bin/bash
input=collective.toml
if [[ "$OMPI_COMM_WORLD_RANK" == 1 ]]; then input=root.toml; fi
exec ./baandi ces "$input" --output-dir policy
