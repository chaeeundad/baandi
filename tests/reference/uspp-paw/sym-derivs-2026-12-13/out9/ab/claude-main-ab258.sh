#!/bin/bash
# Paired A/B for #258 paw-mgo-distorted becsum: A original 41b3d1e9, B merged 89dc41b3, C 41b3d1e9+#257 only.
set -u
export RUSTUP_HOME=/home/ec2-user/baandi-validation/toolchain/rustup PATH=/home/ec2-user/baandi-validation/toolchain/cargo/bin:$PATH
export CARGO_HOME=~/baandi-validation/work/claude-main-symc3-da501d8a/cargo-home CARGO_BUILD_JOBS=4
U=~/baandi-validation/work/claude-main-realupf-bb294cf8/pseudo
A=~/baandi-validation/work/claude-main-ci258-41b3d1e9; B=~/baandi-validation/work/claude-main-merge258-e74c2b99; C=~/baandi-validation/work/claude-main-ab257-41b3d1e9
O=~/baandi-validation/work/claude-main-ab258; mkdir -p $O /tmp/cmab
echo "== $(date -u +%FT%TZ) rustc $(rustc -V) cargo $(cargo -V)"
echo "UPF: $(cd $U && sha256sum Mg.pbe-spnl-kjpaw_psl.1.0.0.UPF O.pbe-n-kjpaw_psl.1.0.0.UPF | tr "\n" " ")"
for X in A C; do eval D=\$$X; ( cd $D/src && echo "$X head $(git rev-parse HEAD) tree $(git rev-parse HEAD^{tree})"; CARGO_TARGET_DIR=$D/target-rel taskset -c $([ $X = A ] && echo 16-19 || echo 24-27) cargo test --release -p dft-engine --test uspp_paw_symmetry_derivatives_real --no-run > $O/build-$X.log 2>&1; echo "$X build rc=$?" ) & done; wait
echo "B head $(git -C $B/src rev-parse HEAD) tree $(git -C $B/src rev-parse HEAD^{tree})"
bin() { ls -t $1/target-rel/release/deps/uspp_paw_symmetry_derivatives_real-* | grep -v "\.d$" | head -1; }
EA=$(bin $A); EB=$(bin $B); EC=$(bin $C); sha256sum $EA $EB $EC
run() { tag=$1; core=$2; exe=$3; shift 3; ( echo "== $(date -u +%FT%TZ) $tag core $core $exe $*"; taskset -c $core env RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 TMPDIR=/tmp/cmab BAANDI_TEST_TMP=/tmp/cmab BAANDI_SYM_REAL_UPF_DIR=$U BAANDI_SYM_DERIV_CASES=paw-mgo-distorted BAANDI_SYM_DERIV_OUT=$O/$tag.jsonl "$@" $exe --ignored --nocapture --test-threads=1 --exact symmetry_derivatives_match_full_mesh; echo "rc=$?" ) > $O/$tag.log 2>&1; }
run A1 16 $EA &
run B1 17 $EB &
run C1 18 $EC &
run A2 19 $EA &
run B2 24 $EB &
run D-B-thr1e-20 25 $EB BAANDI_SYM_DERIV_THRESHOLD_RY=1e-20 BAANDI_SYM_DERIV_MAX_ITER=1000 &
run D-A-thr1e-20 26 $EA BAANDI_SYM_DERIV_THRESHOLD_RY=1e-20 BAANDI_SYM_DERIV_MAX_ITER=1000 &
wait
python3 -I - $O <<"PY"
import json,sys,glob,os
for f in sorted(glob.glob(sys.argv[1]+"/*.jsonl")):
    for l in open(f):
        d=json.loads(l)
        print(os.path.basename(f)[:-6], "thr",d["threshold_ry"],"conv",d["converged"],"dE %.2e"%d["abs_de_ha"],"becsum %.3e"%d["max_dbecsum"],"selfasym %.2e"%d["full_becsum_self_asymmetry"],"dF %.2e"%d["max_df_ha_bohr"],"dsig %.2e"%d["max_dsigma_ha_bohr3"],"E_sym %.13f"%d["e_sym_ha"],"pass",d["pass"])
PY
rm -rf /tmp/cmab; echo "AB DONE $(date -u +%FT%TZ)"
