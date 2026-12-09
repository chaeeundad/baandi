#!/bin/bash
cd <S4C_WORK> || exit 1
source ./env.sh
for t in y+ y- exy+ exy- exx+ exx-; do tools/run_qe_only.sh inputs runs signcheck/$t uspp 4 20,21,22,23; done > signcheck.log 2>&1
touch signcheck.done
