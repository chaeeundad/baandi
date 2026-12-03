# Pure-PW Gamma RSS diagnosis — #142

Author: Codex. Base: `63d53caf08cd15f4631060bf2aa63994b20ca38d`.
Branch: `codex/pw-gamma-rss-142`. No #141/PW+AO or README changes.

The original Case C reproduces a 5.75 GB process peak. The peak is in the
fixed-point verification's output-energy/PBE audit, while candidate and check
states coexist. It is not the force calculation. The existing P4-MEM option
reduces the measured peak more than the narrowly scoped HX-release patch.
Neither result explains away all remaining memory or justifies a global switch
change. The patch retires one dead array; larger workspace changes remain
outside this PR.

## Original input, provenance and conditions

Original Case C (TEMPOH, 30 atoms: C9 H19 N1 O1) was supplied in
[#142 comment 7336535646](https://github.com/chaeeundad/baandi/issues/142#issuecomment-7336535646)
through [the author's gist](https://gist.github.com/bhkim00bk-alchem/45ab7e7915c0c1e60b91ad599c904265).
`original-case-c/source-manifest.json` preserves raw-file URLs and SHA-256.
The supplied README is stored as `original-case-c/author-notes.md`; no project
README was modified. The supplied PBS script is provenance only and was not run.

Both fresh codes use the original coordinates/cell (14.5 × 13.5 × 12.5 Å),
PBE, 90/360 Ry, Gamma, fixed occupations, symmetry off, 66 electrons, 37 bands,
and 180 × 160 × 144 FFT grid. QE `nbnd=37` was made explicit to match BAANDI's
actual automatic count. The original BAANDI 5e-9 Ha stopping threshold and
fixed-point verification, and QE `conv_thr=1e-10` Ry, are preserved. No Hubbard U.
All four PseudoDojo `nc-sr-04_pbe_standard_upf` files match the author's hashes:

| UPF | SHA-256 |
|---|---|
| C | f828e50a154e3cad756d748c0b6d5320f920bbcd36d07f2cde696fd68f0fc188 |
| H | 38add5ec2a81b907d7ae0891de1d8353c5d60f4b53b27ed854f05c2a955d7ddf |
| N | 287a8723d1e8959fdab0c143bb4673be4fa0f82dfc4bff6497417d2e1a6c6079 |
| O | 2a543889f6522e2a1f94e2c2ff1477e61cb89f25c67b27c54940e8263ec6fb11 |

UPFs and full density arrays remain remote/ignored, never committed. QE source
was not read. The original QE four-rank result is not a comparator for these
singleton runs. Original GNU time's 5645652 **KiB** means 5.781 GB decimal;
its numerical value must not be relabeled as decimal kB.

## Same-node measurements, in requested order

All four comparison runs were sequential on **dev08 CPU36, one rank/thread**
(Xeon Gold 6230, Linux 5.14.0-611.24.1.el9_7.x86_64). BAANDI uses the default
release pure-Rust backend; the existing QE 7.6 binary uses MKL. OMP, MKL,
OpenBLAS and Rayon thread environment variables are one. QE's banner confirms
one MPI process and one thread. There is no MPI launcher-memory substitution.

| Arm | Effective MEMORY_TRIM | Process peak KiB | Process peak GB | Verification sample KiB | Wall s | Exit |
|---|---|---:|---:|---:|---:|---:|
| Unmodified main, control | off/default, consulted | 5613376 | 5.748 | 5613816 | 442.9228 | 0 |
| Same binary, existing P4-MEM | on/env, consulted | 5175760 | 5.300 | 5176232 | 383.2168 | 0 |
| HX patch only | off/env, consulted | 5458820 | 5.590 | 5459196 | 389.8481 | 0 |
| QE 7.6 singleton | N/A | 1763416 | 1.806 | N/A | 157.8381 | 0 |

Existing option: **448118784 B** less process peak. HX-only patch:
**158265344 B** less process peak, approximately 2.75%. The retired HX backing
is **140915536 B**; this is not the RSS reduction. Do not add the option and
patch savings: there was no combined arm. Wall values are one-run screens
under shared-node load, not speedup medians or default-adoption evidence.

Process high-water is `wait4.ru_maxrss`; phase maxima are `/proc/PID/status`
samples every 0.1 s. Linux accounting can differ slightly. The unmodified
binary's verification intervals are aligned from existing `verification_start_s`
and `verification_end_s`, using the first SCF progress event and `run.start_s`.
This includes small boundary/progress-clock uncertainty; no diagnostic code
was used for the dev08 measurements. `analyze_verification.py` records intervals,
peak samples and the actual consulted switch manifest. These are process-wide
singleton values, not sums of per-rank maxima. No multi-rank run was made.

### Accuracy and identity

The existing-option and HX-only arms retain exact total/term energies, every
force component, eigenvalues, band-accuracy records, solver work, and verification
values/decisions excluding timing fields. All three deliver
**−92.30207760368467 Ha**, pass fixed-point verification, and have identical
`density.bin` SHA-256:
`ecdcfb77879490fdc10d8a5396a4093a2065f08d51e82d362d5ff39278a72867`.
The final verification Coulomb error is 4.5998438213317676e-10 Ha in all arms.

QE delivers −92.302088905 Ha from its rounded text output. The preregistered
pilot comparison passes: |ΔE| = **1.1301315339551365e-5 Ha**, maximum Cartesian
|ΔF| = **9.539653795586061e-6 Ha/Bohr**, both ≤ 2e-5. These delivered-output
caps are not a claim of 1e-10 Ha cross-code equality. QE converged and exited 0
with JOB DONE and finite results, but printed an IEEE_DIVIDE_BY_ZERO teardown
warning; it is preserved in `dev08/case-c-qe.stdout`.

## Phase localization and allocation ownership

A separate H200 diagnostic copy of the same main source adds only coarse and
map-boundary markers plus allocation-size printouts. The two diagnostic copies
have identical density hashes; the coarse diagnostic's final energy is exactly
the author's original energy. H200 results are not paired with dev08 timings.

| Original Case C, H200 coarse diagnostic | Sampled peak KiB |
|---|---:|
| Initialization | 2828164 |
| Ordinary SCF/Davidson | 5160432 |
| Fixed-point verification | 5593700 |
| Output preparation | 2373828 |
| Forces | 2627236 |
| Final output | unresolved by 0.1 s coarse sampling |

Independent whole-process peak: 5591540 KiB; exit 0. The finer diagnostic
resolves final output at 2627360 KiB and locates the largest sampled value,
5593696 KiB, in **verification / map_audit**, after the verification Davidson
and density stages. Call chain: `refscf::driver::run_stage` → `solve_map` →
`map::evaluate` → `map::audit` → `cached_fields` / `fields_with_budget` →
`gga::distributed::evaluate_pw92`. PBE has three gradient grids, rho/sigma,
XC library outputs and divergence/transform temporaries while candidate and
check-state allocations remain live. The detailed data are in
`h200/case-c-detail.analysis.json`. No elementwise logging was introduced.

| Owner | Array formula / observed backing B | Lifetime and classification |
|---|---|---|
| Davidson six row arrays | `(4×74 + 2×37) × 238033 × 8 = 704577680` | Workspace; constructor maxima, not additive to cached/returned categories |
| Candidate X + HX, default | `2 × 74 × 238033 × 8 = 281831072` | Returned backing overlaps the check solve; HX is dead after candidate audits |
| Candidate X + HX, trim on | `2 × 37 × 238033 × 8 = 140915536` | Existing compact return; row cache grows by the complementary amount |
| Davidson cached rows | off 422746608; on 563662144 | Reused row ownership, not a second independent workspace total |
| Hamiltonian projectors | `238033 × 188 × 8 = 358001632` | Run-owned, absent from minimal estimate |
| Hamiltonian GEMM tiles | `ceil(238033/256) × 188² × 8 = 262959360` | Run-owned workspace; packing adds 282752 B |
| Hamiltonian image / packed H buffer | 70457768 / 72362032 | Run-owned; no mirror payload at one rank |
| Hamiltonian FFT send/receive | `2 × 776700 × 19 × 16 = 472233600` | Grows to 19 pairs, remains allocated; observed direct=false |
| FFT stick / middle / slab work | 12427200 / 181760 / 368640 | Same sparse wavefunction FFT owner; full-field plans are separate |
| Davidson GEMM tiles | `930 × 74² × 8 = 40741440` | Solve-owned; packing adds 44992 B |
| Atomic-start GEMM tiles | `930 × 63² × 8 = 29529360` | Initialization only, not retained atomic-orbital payload |
| Kept real-space pair slabs | 530841600 | Run-stage cache, capped at 512 MiB; not altered |
| Broyden history | independent maximum 289480656 | Owned half-sphere history, not full-grid history |
| Field cache / candidate input fields / PBE | multiple 8×4147200-byte real and 16×4147200-byte complex grids | Transient and cached ownership overlaps; no complete allocator census |

**Do not sum this table into RSS.** Some entries describe the same storage at
different ownership stages. Full-field/density FFT metadata and buffers, backend
library internals, Vec capacity and allocator retention are not completely
attributed. The observed difference between a partial payload inventory and RSS
is not automatically a leak or reclaimable memory.

The CLI's 240448336-byte preflight value counts orbitals plus one real and one
complex grid only. `memory_estimate` excludes scratch/projectors/allocator;
`reference_scf.memory_breakdown` declares `complete=false` and independent
component maxima. A separate `run.peak_rss_bytes_per_rank` already records
VmHWM through output preparation, but not complete-process final serialization.
The reporting gap and removable allocations are different problems.

### Existing P4-MEM versus the small patch

Read [the existing P4-MEM record](../../../docs/performance/lanes/RSCF/p4-mem-dev08-request.md)
first. It releases dead start/map arrays, compacts returned matrices and cleans
up before delivery. It does not release candidate HX before verification.
On Case C, that HX is capacity-wide (140915536 B) with trim off and band-wide
(70457768 B) with trim on: there is partial overlap, not complete duplication.

The production patch sets `step.solve.hx = None` after completed candidate
residual/energy audits and before allocating the check map. Later driver work
uses candidate Ritz vectors/eigenvalues/density; kept-HX owns a separate warm
entry. Failed verification still continues from the candidate, and the
checkpoint path does not require the retired block. Pure-PW real-Gamma dispatch
is separate from `mixed_basis` in `refscf/api.rs`. No shared FFT/GEMM/PBE code
or solver arithmetic was edited. Mathematical formulas are unchanged, so no
new Lean theorem is required. Existing numerical gates remain applicable.

The measured saving is small relative to the remaining 5.59 GB. The patch is
not widened. The next attribution targets are simultaneous candidate/check
ownership, full-field FFT workspaces/metadata, and the 188-column Hamiltonian
GEMM tile allocation. Changing any of them needs a separate scoped measurement
and validation; no such optimization is claimed here.

## Commands and evidence

`prepare_case_c.py` replaces only task-local paths and adds QE `nbnd=37`.
`sample_case_c.py` strips inherited experimental BAANDI switches, explicitly
sets the four thread counts, pins CPU36, refuses output overwrite, imposes a
1200 s limit and records command/input/binary hashes and actual child status.
For existing output directories, use a new label and a fresh QE outdir.

```sh
python3 prepare_case_c.py . original-case-c
python3 sample_case_c.py . baandi --binary bin/baandi-baseline --label case-c-baseline --cpu 36 --limit 1200
LD_LIBRARY_PATH=/opt/intel/oneapi/mkl/2026.1/lib:/home/mino/fq/deps/lib:/home/mino/fq/tc/lib python3 sample_case_c.py . qe --binary /home/mino/fq/builds/orig-mpi-dfti/bin/pw.x --label case-c-qe --cpu 36 --limit 1200
python3 sample_case_c.py . baandi --binary bin/baandi-baseline --label case-c-trim-on --memory-trim on --cpu 36 --limit 1200
python3 sample_case_c.py . baandi --binary bin/baandi-candidate --label case-c-hx-only --memory-trim off --cpu 36 --limit 1200
```

The candidate was built from the pinned main archive plus the single driver
file patch; `dev08/hx-comparison.json` and `h200/gate-source.sha256` identify
the exact driver SHA-256. Final PR commit attribution is posted on #142.
Baseline binary SHA-256: `54c60b350bcc9789ec5639a8f96c290b249c93820a041e48653931602ff38b9f`.
Candidate binary SHA-256: `aa1f740732590aed994efda94ecf31d0a474d6828ebaa0beb21ee6c0da0628f5`.
Input SHA-256: `d9f4612574a877f359d14a5c33becf49cfc7609db191f59156bf90f2c9506d42`.

| Verification command, H200 candidate source | Actual exit | Result |
|---|---:|---|
| `scripts/check.sh dft-engine` | 0 | 429 passed, 0 failed, 132 ignored; 637 s gate wall |
| `scripts/check.sh full` | 0 | 1401 passed, 0 failed, 255 ignored; 917 s gate wall |

Both gates passed build/test/fmt/clippy/production-check/production-clippy.
Heavy work ran remotely. Logs and source hashes are stored alongside this
report. The initial separate water fixtures were screening inputs, never
relabeled as original Case C or QE references. No additional run or global
default adoption is implied by these single-case results.
