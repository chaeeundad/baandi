export LD_LIBRARY_PATH=/opt/intel/oneapi/mkl/2026.1/lib/intel64:/opt/intel/oneapi/mkl/2026.1/lib:<DEV08_HOME>/fq/deps/lib:<DEV08_HOME>/fq/tc/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PATH=<DEV08_HOME>/fq/deps/bin:$PATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PMIX_MCA_pcompress_base_silence_warning=1
for v in $(env | grep -o "^BAANDI_[A-Z0-9_]*"); do unset $v; done
