# Environment for the DEF-BAANDI-003 runs. Sourced by baandi_run.sh and qe_run.sh.
# Required setting (environment variable):
#   DEF003_DEPS     prefix holding the MPI used for the runs (bin/mpirun, lib/)
# Optional settings:
#   DEF003_MKL_LIB  MKL library directory (default /opt/intel/oneapi/mkl/2026.1/lib/intel64)
#   DEF003_EXTRA_LIB extra library directory for the toolchain runtime (default: none)
# On dev08 the runs used DEF003_DEPS=$HOME/fq/deps and DEF003_EXTRA_LIB=$HOME/fq/tc/lib.
: "${DEF003_DEPS:?set DEF003_DEPS to the MPI prefix (contains bin/mpirun)}"
[ -x "$DEF003_DEPS/bin/mpirun" ] || { echo "env.sh: $DEF003_DEPS/bin/mpirun not found" >&2; return 1 2>/dev/null || exit 1; }
DEF003_MKL_LIB=${DEF003_MKL_LIB:-/opt/intel/oneapi/mkl/2026.1/lib/intel64}
export LD_LIBRARY_PATH=$DEF003_MKL_LIB:$DEF003_DEPS/lib${DEF003_EXTRA_LIB:+:$DEF003_EXTRA_LIB}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PATH=$DEF003_DEPS/bin:$PATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PMIX_MCA_pcompress_base_silence_warning=1
# The runs used no BAANDI_* switches: clear any that are set.
for v in $(env | grep -o "^BAANDI_[A-Z0-9_]*" || true); do unset "$v"; done
