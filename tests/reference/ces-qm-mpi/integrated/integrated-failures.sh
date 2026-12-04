#!/bin/bash
set -u
root="$HOME/test/cq167"
while [[ ! -f "$root/integrated-gamma/collective4.exit" ]]; do sleep 2; done
cd "$root/integrated-gamma" || exit 90
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$HOME/test/t167" BAANDI_TEST_TMP="$HOME/test/t167" BAANDI_XC_SCREEN_NEGATIVE=off
cat > per-rank.sh <<'WRAP'
#!/bin/bash
kind="$1"; n="$2"; rank="$OMPI_COMM_WORLD_RANK"
out="$PWD/$kind$n"
if [[ "$rank" != 0 ]]; then out="$out-rank$rank"; fi
exec ./baandi ces collective.toml --output-dir "$out"
WRAP
chmod +x per-rank.sh
for n in 2 4; do
 timeout 45 /usr/local/mpi/bin/mpirun --bind-to none --tag-output -np "$n" ./per-rank.sh prep "$n" > "prep$n.log" 2>&1
 echo "$?" > "prep$n.exit"
 mkdir -p "publish$n/iter_00/qm/results.json"
 timeout 45 /usr/local/mpi/bin/mpirun --bind-to none --tag-output -np "$n" ./baandi ces collective.toml --output-dir "publish$n" > "publish$n.log" 2>&1
 echo "$?" > "publish$n.exit"
 for ((r=1;r<n;r++)); do
  mkdir -p "mismatch$n-rank$r/iter_00"
  sed 's/nbands = 5/nbands = 6/' collective1/iter_00/qm_input.toml > "mismatch$n-rank$r/iter_00/qm_input.toml"
 done
 timeout 45 /usr/local/mpi/bin/mpirun --bind-to none --tag-output -np "$n" ./per-rank.sh mismatch "$n" > "mismatch$n.log" 2>&1
 echo "$?" > "mismatch$n.exit"
done
sed '/nbands = 5/d' collective.toml > no-bands.toml
cp collective.toml forces.toml
printf '\n[output]\nforces = true\n' >> forces.toml
sed 's/max_iterations = 40/max_iterations = 1/' collective.toml > nonconverged.toml
for case in no-bands forces nonconverged; do
 timeout 45 /usr/local/mpi/bin/mpirun --bind-to none --tag-output -np 2 ./baandi ces "$case.toml" --output-dir "$case" > "$case.log" 2>&1
 echo "$?" > "$case.exit"
done
cat > policy.sh <<'POLICY'
#!/bin/bash
input=collective.toml
if [[ "$OMPI_COMM_WORLD_RANK" == 1 ]]; then input=root.toml; fi
exec ./baandi ces "$input" --output-dir policy
POLICY
chmod +x policy.sh
timeout 45 /usr/local/mpi/bin/mpirun --bind-to none --tag-output -np 2 ./policy.sh > policy.log 2>&1
echo "$?" > policy.exit
python3 -I "$root/compare-collective.py" "$PWD" > compare.log 2>&1
echo "$?" > compare.exit
echo done > "$root/logs/integrated-real.done"
