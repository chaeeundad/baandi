#!/bin/bash
# USPP-S4c campaign: five lanes of four cores on NUMA node 1 of dev08.
cd <S4C_WORK> || exit 1
source ./env.sh
T=tools/run_case.sh
lane() { pe=$1; shift; for cg in "$@"; do $T inputs runs ${cg%:*} ${cg#*:} 4 $pe; done; }
lane 20,21,22,23 paw-fe:d uspp-si:ds > lane1.log 2>&1 &
lane 24,25,26,27 paw-fe:ds uspp-mgo:d > lane2.log 2>&1 &
lane 28,29,30,31 uspp-fe:d uspp-fe:ds uspp-mgo:ds > lane3.log 2>&1 &
lane 32,33,34,35 paw-gan:d paw-gan:ds paw-si:d > lane4.log 2>&1 &
lane 36,37,38,39 paw-mgo:d paw-mgo:ds uspp-gan:d uspp-gan:ds paw-si:ds > lane5.log 2>&1 &
wait
touch campaign.done
