source <DEV08_DEF003>/scripts/env.sh
export PSEUDO_GBRV=<DEV08_WORK>/pseudo-gbrv PSEUDO_PSL=<DEV08_RUSTDFT>/qe76-uspp-paw/pseudo-psl
B=<DEV08_WORK>/target/release/baandi
T=<DEV08_WORK>/tools/run_fd.sh
$T inputs runs $B 6 20,21,22,23,24,25 uspp-si paw-si uspp-si-skew paw-si-skew uspp-mgo paw-fe > lane-a.log 2>&1 &
$T inputs runs $B 6 26,27,28,29,30,31 uspp-fe uspp-gan paw-gan > lane-b.log 2>&1 &
$T inputs runs $B 6 32,33,34,35,36,37 uspp-cu paw-cu paw-mgo > lane-c.log 2>&1 &
wait
echo DONE > campaign.done
