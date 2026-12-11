#!/bin/bash
V=/home/ec2-user/baandi-validation/work/claude-main-realupf-bb294cf8
B=$V/target-diag/release/deps/uspp_paw_symmetry_real_diag-769c4bb102c58e9e
c=$1; core=$2
echo "start $(date -Is) case $c core $core binary_sha256 $(sha256sum $B | cut -c1-64) base bb294cf8 + diag test f69a3e67"
cd $V/src-diag/crates/dft-engine
BAANDI_SYM_REAL_UPF_DIR=$V/pseudo BAANDI_SYM_REAL_CASES=$c TMPDIR=$V/tmp RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c $core $B --ignored --nocapture --test-threads=1
echo "rc=$? end $(date -Is)"
