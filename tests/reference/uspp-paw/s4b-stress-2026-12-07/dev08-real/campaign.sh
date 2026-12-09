#!/bin/bash
# USPP-S4b real-dataset frozen-Miller strain FD (engine test, one case per process).
B=$(ls <DEV08_WORK>/target/release/deps/uspp_paw_derivatives-* | grep -v "\.d$" | head -1)
export S4B_PSEUDO_GBRV=<PSEUDO_GBRV> S4B_PSEUDO_PSL=<PSEUDO_PSL> S4B_THREADS=4
for v in $(env | grep -o "^BAANDI_[A-Z0-9_]*" || true); do unset "$v"; done
mkdir -p <DEV08_WORK>/real; cd <DEV08_WORK>/real
sha256sum $B > binary.sha256
touch campaign.start
i=0
for c in uspp-si uspp-si-skew uspp-mgo uspp-gan uspp-fe uspp-cu paw-si paw-si-skew paw-mgo paw-gan paw-fe paw-cu; do
  lo=$((16 + 4*i)); hi=$((lo+3)); i=$((i+1))
  ( S4B_CASES=$c taskset -c $lo-$hi $B real_dataset --ignored --nocapture --test-threads 1 > $c.log 2>&1; echo $? > $c.exit ) &
done
wait
touch campaign.done
