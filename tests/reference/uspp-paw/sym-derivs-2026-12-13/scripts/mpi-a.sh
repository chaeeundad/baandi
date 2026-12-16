#!/bin/bash
# MPI parity (spec section 11): dft-cli --features mpi (Open MPI 4 at /usr/lib64/openmpi), separate target dir.
set -u
source ~/baandi-validation/work/claude-main-symderiv-b6df0274/env.sh
export RAYON_NUM_THREADS=1 MPICC=/usr/lib64/openmpi/bin/mpicc PATH=/usr/lib64/openmpi/bin:$PATH
export LD_LIBRARY_PATH=/usr/lib64/openmpi/lib:${LD_LIBRARY_PATH:-}
export CARGO_TARGET_DIR=$W/target-mpi
O=$W/out3/mpi-a; mkdir -p $O
cd $W/src
free=$(df -BG --output=avail / | tail -1 | tr -dc 0-9); echo "df avail ${free}G"; [ "$free" -ge 11 ] || { echo "ABORT: disk"; exit 3; }
echo "== $(date -u +%FT%TZ) head $(git rev-parse HEAD) tree diff $(git diff b6df0274 | sha256sum | cut -c1-64)"
mpicc --showme:version 2>&1
taskset -c 8,11 cargo build --release -p dft-cli --features mpi 2>&1 | tail -3; echo "build-mpi rc=${PIPESTATUS[0]}"
B=$CARGO_TARGET_DIR/release/dft-cli; sha256sum $B
df -h / | tail -1; du -sh $CARGO_TARGET_DIR
h=5.13060642835
for kind in uspp paw; do
  case $kind in uspp) upf=$U/si_pbe_v1.uspp.F.UPF;; paw) upf=$U/Si.pbe-n-kjpaw_psl.1.0.0.UPF;; esac
  for arm in np1 np2-pools-off np2-pools-on np2-pools-auto; do
    d=$O/$kind-$arm; rm -rf $d; mkdir -p $d
    cat > $d/input.toml <<TOML
[system]
name = "si-distorted"
lattice_unit = "bohr"
lattice_vectors = [[0.0, $h, $h], [$h, 0.0, $h], [$h, $h, 0.0]]
[[system.atoms]]
species = "Si"
fractional = [-0.131, -0.131, -0.131]
[[system.atoms]]
species = "Si"
fractional = [0.131, 0.131, 0.131]
[pseudopotentials]
Si = "$upf"
[basis]
ecutwfc_ry = 40.0
kgrid = [2, 2, 2]
fft_grid = [30, 30, 30]
[xc]
functional = "pbe"
[scf]
nbands = 8
standard_threshold_ha = 5e-14
[output]
forces = true
stress = true
[symmetry]
mode = "auto"
TOML
    case $arm in
      np1) np=1; pools=off;; np2-pools-off) np=2; pools=off;; np2-pools-on) np=2; pools=on;; np2-pools-auto) np=2; pools=auto;;
    esac
    ( cd $d; ulimit -v 16000000; taskset -c 8,11 mpirun --bind-to none -np $np -x RAYON_NUM_THREADS=1 -x BAANDI_REFSCF_K_POOLS=$pools $B run input.toml > run.log 2>&1; echo "$kind $arm np=$np pools=$pools rc=$?" )
  done
done
python3 - $O <<'PY'
import json,sys,os
O=sys.argv[1]
def load(k,a):
    p=f"{O}/{k}-{a}/results/results.json"
    return json.load(open(p)) if os.path.exists(p) else None
def flat(v): return [x for r in v for x in r]
for k in ["uspp","paw"]:
    base=load(k,"np1")
    if base is None: print(k,"np1 missing"); continue
    for a in ["np2-pools-off","np2-pools-on","np2-pools-auto"]:
        r=load(k,a)
        if r is None: print(k,a,"missing"); continue
        de=abs(r["energies"]["total"]["ha"]-base["energies"]["total"]["ha"])
        df=max(abs(x-y) for x,y in zip(flat(r["forces"]["values"]),flat(base["forces"]["values"])))
        ds=max(abs(x-y) for x,y in zip(flat(r["stress"]["values"]),flat(base["stress"]["values"])))
        pools=r.get("scf",{}).get("switches",{}).get("BAANDI_REFSCF_K_POOLS")
        print(json.dumps({"kind":k,"arm":a,"k_count":r["kpoints"]["count"],"k_layout":pools,"e_np1_ha":base["energies"]["total"]["ha"],"abs_de_ha":de,"max_df_ha_bohr":df,"max_dsigma_ha_bohr3":ds,"bit_identical":de==0 and df==0 and ds==0}))
PY
echo "MPI DONE $(date -u +%FT%TZ)"
