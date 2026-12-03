Author: Codex

STATUS #142 — original Case C reproduced at main 63d53caf08cd15f4631060bf2aa63994b20ca38d. Production baseline on dev08: exit 0, 442.923 s, wait4 peak 5613376 KiB = 5.748 GB decimal. QE 7.6 is now running sequentially on the same CPU36 with its banner confirming 1 MPI process / 1 thread. Accuracy comparison is pending, so no BAANDI/QE ratio yet.

Reproduction (task root /scr/mino/rustdft/codex-pw-rss142-63d53caf):
```
python3 prepare_case_c.py . original-case-c
python3 sample_case_c.py . baandi --binary bin/baandi-baseline --label case-c-baseline --cpu 36 --limit 1200
LD_LIBRARY_PATH=/opt/intel/oneapi/mkl/2026.1/lib:/home/mino/fq/deps/lib:/home/mino/fq/tc/lib python3 sample_case_c.py . qe --binary /home/mino/fq/builds/orig-mpi-dfti/bin/pw.x --label case-c-qe --cpu 36 --limit 1200
```
The sampler launches taskset with RAYON/OMP/MKL/OPENBLAS_NUM_THREADS=1, saves command and binary/input hashes, samples /proc every 0.1 s and records wait4 high-water RSS and actual exit status. It refuses to overwrite existing results; choose a new label for a repeat and a fresh QE outdir. All four original UPF hashes matched.

A separate boundary-instrumented binary on H200 (same source/input physics; diagnostic only, not a speed comparator) gives:

| Phase | Sampled maximum RSS (KiB) |
|---|---:|
| Initialization | 2828164 |
| Ordinary SCF/Davidson | 5160432 |
| Final fixed-point verification | 5593700 |
| Output preparation | 2373828 |
| Forces | 2627236 |
| Final output | Too short to resolve at 0.1 s |

Independent wait4 peak: 5591540 KiB; diagnostic exit 0. /proc and wait4 differ slightly in Linux accounting; neither value is silently substituted for the other. The original input reproduces the multi-GB footprint, and its peak is in verification, not force output. Detailed subphase census is in progress.

Code-level facts: 238033 real Gamma rows, 37 bands, Davidson capacity 74, FFT grid 180x160x144. The six Davidson work arrays alone occupy 10*238033*37*8 = 704577680 bytes. Returned X/HX retain capacity-wide backing: 2*238033*74*8 = 281831072 bytes, including the previous candidate while verification evaluates the check state. These are lifetime-dependent quantities, not independently additive maxima. The 240448336-byte CLI preflight estimate counts only orbitals and one real/complex grid. It excludes Davidson, 530841600-byte retained real-space slabs, projectors/GEMM/FFT buffers, history, transient PBE fields and allocator retention. Existing memory_breakdown is explicitly incomplete and its maxima cannot be summed into RSS.

One narrow candidate to test: release the candidate map's dead `step.solve.hx` just before verification in `refscf/driver.rs`. Its residual and energy audits are already complete; later verification/delivery reads candidate eigenvectors/eigenvalues/density, while kept-HX has its own independent entry. This would retire 238033*74*8 = 140915536 bytes before the observed peak, without changing a numerical operation or threshold. This is a candidate, not a measured saving yet. The pure-PW Gamma dispatch is separate from mixed_basis in refscf/api.rs; no #141 path changes are planned. A PR will be opened only after same-input identity/RSS evidence and gates.
