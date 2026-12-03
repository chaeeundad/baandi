# #142 case C (30 atoms, C/H/O/N, Gamma, 90 Ry)

Original files of case C, unchanged except that the cluster home path is replaced by `$HOME` and the pseudopotential directory by `PSEUDO_DIR`.

| file | what |
|---|---|
| `input.toml` | BAANDI input as run (structure inline) |
| `pw.in` | QE 7.6 input, same cell, coordinates, UPFs, cutoff (90/360 Ry), FFT grid (180x160x144 via nr1..nr3), fixed occupations, nosym, `conv_thr=1e-10`, forces |
| `results.json` | BAANDI output |
| `baandi.log`, `baandi.err` | BAANDI stdout / stderr incl. `/usr/bin/time -v` (peak RSS 5,645,652 kB) |
| `pw.out`, `qe.err` | QE stdout / stderr incl. `/usr/bin/time -v` around `mpirun` (largest process 502,156 kB) |
| `bvr.pbs`, `job-stdout.o55766` | PBS job script (exact launch commands and environment) and its stdout |

UPFs: PseudoDojo NC-SR v0.4 PBE standard, https://www.pseudo-dojo.org/pseudos/nc-sr-04_pbe_standard_upf.tgz (ONCVPSP 3.3.0), files renamed to `<El>.upf`:

| file | SHA-256 |
|---|---|
| C.upf | f828e50a154e3cad756d748c0b6d5320f920bbcd36d07f2cde696fd68f0fc188 |
| H.upf | 38add5ec2a81b907d7ae0891de1d8353c5d60f4b53b27ed854f05c2a955d7ddf |
| N.upf | 287a8723d1e8959fdab0c143bb4673be4fa0f82dfc4bff6497417d2e1a6c6079 |
| O.upf | 2a543889f6522e2a1f94e2c2ff1477e61cb89f25c67b27c54940e8263ec6fb11 |

Build and run environment:
- BAANDI a5d26b34edf7018ed360fd698c15c98c34db5faf, `cargo build --release --locked -j 1 -p dft-cli` (default features, no MPI/MKL, no RUSTFLAGS/target-cpu), rustc 1.99.1, Linux x86_64. Launched as `baandi run input.toml --output-dir out` with `RAYON_NUM_THREADS=4 OMP_NUM_THREADS=1`; `results.json` reports `threads_used = 1` (no thread CLI option was passed). No BAANDI_* environment switches set.
- QE 7.6 `pw.x` built with gfortran + MKL (`-D__MPI -D__SCALAPACK -D__DFTI`), Open MPI 4.1.6, `mpirun -np 4 --bind-to core`, `OMP_NUM_THREADS=1`.
- Node: PBS queue avx2, 2x Intel Xeon E5-2670 v3, job request 4 cpus / 10 GB, shared node (other jobs were running).
