#!/bin/bash
set -u
root="$HOME/test/cq167"
case_dir="$root/real-control-unbound"
mkdir -p "$case_dir"
cp "$HOME/test/baandi-review-20261203/pr122/target/release/baandi" "$case_dir/baandi"
cp "$HOME/test/t167/baandi-ces-cli-mpi_rank1_chdir_fail-1883655-10/rank0_case/He.xml" "$case_dir/He.xml"
export CASE_DIR="$case_dir"
python3 - <<'PY2'
from pathlib import Path
import os
p=Path(os.environ['CASE_DIR'])
src=Path.home()/'test/t167/baandi-ces-cli-mpi_rank1_chdir_fail-1883655-10/rank0_case/input.toml'
s=src.read_text().split('[md.lammps]')[0]
s+='[md.lammps]\nlibrary_path = "/home/work/test/build_lammps/lammps-mpi/build_mliap/liblammps.so"\ninput_script = "solvent.in"\nworking_dir = "script_dir"\nunits = "real"\nmpi_mode = "mpi"\nfix_id = "ces_ext"\nequil_steps = 0\naverage_steps = 2\nsample_interval = 1\nspecies_types = { "1" = "H" }\n\n[ces]\nmode = "dft-ces2"\nmax_iterations = 2\nmixing_beta = 0.7\ncharge_smearing_bohr = 0.4\nenable_induction = true\n'
(p/'input.toml').write_text(s)
(p/'solvent.in').write_text('units real\natom_style charge\nboundary p p p\nregion box block 0 3.175063265418 0 3.175063265418 0 3.175063265418\ncreate_box 1 box\ncreate_atoms 1 single 0.4 0.4 0.4\ncreate_atoms 1 single 2.4 2.4 2.4\nmass 1 1.008\nset atom 1 charge 0.05\nset atom 2 charge -0.05\npair_style zero 1.0\npair_coeff * *\nfix ces_ext all external pf/callback 1 1\nfix_modify ces_ext energy yes\n')
PY2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export BAANDI_TEST_TMP="$HOME/test/t167" TMPDIR="$HOME/test/t167"
export BAANDI_XC_SCREEN_NEGATIVE=off
cd "$case_dir" || exit 90
sha256sum baandi He.xml input.toml solvent.in > hashes.txt
/usr/local/mpi/bin/mpirun --version > mpi-version.txt
for n in 1 2 4; do
 timeout 120 /usr/local/mpi/bin/mpirun --bind-to none -np "$n" ./baandi ces input.toml --output-dir "out$n" > "np$n.log" 2>&1
 echo "$?" > "np$n.exit"
done
