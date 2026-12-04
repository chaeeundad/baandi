#!/bin/bash
cd "/home/work/test/cq167/review/script-identity/mpi-collective-np2-different/rank$OMPI_COMM_WORLD_RANK" || exit 90
exec "/home/work/test/cq167/review/candidate-mpi-baandi" ces input.toml --output-dir "/home/work/test/cq167/review/script-identity/mpi-collective-np2-different/out"
