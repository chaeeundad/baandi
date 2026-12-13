#!/bin/bash
# usage: run_case.sh <case> <core>
V=/home/ec2-user/baandi-validation/work/claude-main-realupf-bb294cf8
B=$V/target/release/deps/uspp_paw_symmetry_real-4f33889123d2db54
c=$1; core=$2
echo "start $(date -Is) case $c core $core binary_sha256 $(sha256sum $B | cut -c1-64) commit bb294cf85faeaf950fd28e108f892c2e297f0bf3"
echo "upf: $(cd $V/pseudo && sha256sum -c ../upf-expected.sha256 2>&1 | tr '\n' ' ')"
cd $V/src/crates/dft-engine
BAANDI_SYM_REAL_UPF_DIR=$V/pseudo BAANDI_SYM_REAL_CASES=$c BAANDI_SYM_REAL_OUT=$V/out/$c.jsonl TMPDIR=$V/tmp RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1   /usr/bin/time -v taskset -c $core $B --ignored --nocapture --test-threads=1 real_upf_symmetry_matches_full_mesh
echo "rc=$? end $(date -Is)"
