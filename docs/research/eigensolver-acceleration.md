# Eigensolver acceleration study (EIG-STUDY, 2026-11-30)

Question: where can BAANDI's iterative eigensolvers (real-Gamma reference block
Davidson, complex k reference Davidson and its spin/FD use, distributed
variants, RMM-DIIS) still be accelerated, by how much, and with what evidence?

Scope and status: study and measurement only; no engine code changed. Base
`origin/main` 78f55014, pure release build (`cargo build --release -p dft-cli`,
binary sha256 3cf9290a...). Labels: **C** read from code (exact), **M** Mac
count (exact, deterministic), **O** Mac timing observation (shared Apple Silicon
host, T=1, load 4-22, one run per arm, profile switches on; never acceptance),
**R** relayed dev08 number from the ledger, **E** estimate (method stated),
**L** literature (DOI resolved through Crossref on 2026-11-30; claims about a
paper's content are from the paper's abstract or from memory where marked).
Same-model rule: no BAANDI-vs-QE ratio in this document mixes parallel models.
Raw per-case numbers: [summary.json](../performance/lanes/EIG-STUDY/summary.json),
inputs (UPF paths scrubbed) and analysis scripts in
[lanes/EIG-STUDY](../performance/lanes/EIG-STUDY/).

Short answer: the block Davidson already follows QE's structure (capacity 2n,
bordered generalized reduced problem, Ritz-change test, ratchet threshold) and
saves QE's per-call start H block through the kept H X. What is left inside the
eigensolver is a handful of measured, bounded items worth 2 to 10 % each
(not a factor): (1) the k-path kept-H X update costs a full both-way FFT per
band per map outside the solve clock (21 % of GeTe wall on the Mac; the existing
`K_KEPT_SLABS` switch halves it, bit-identical); (2) the Gamma map 1 applies H
twice to vectors whose H X is already known (5.5-6.2 % of all H columns on
Si64/Si128); (3) Davidson iterations that run only for the empty buffer bands
(23-38 % of iterations on Si64/Si128 Gamma, 13-25 % on the k cases); (4) the
complex reduced problem still runs on faer on MKL builds (4-8 % of the FD
Davidson time); (5) first-iteration corrections of empty bands that turn out
not to move (5-8.5 % of H columns on the k/FD cases). Algorithm swaps (RMM-DIIS,
Chebyshev filtering, PPCG/LOBPCG, locking, larger capacity) are negative or
neutral on every measured or modelled case at BAANDI's sizes; the reasons are
quantified in section 3.2. The two large shares that remain, the H application
kernels (37-42 % of Gamma wall) and dense GEMM efficiency (33-39 % on the Mac
pure build), are kernel questions, not eigensolver-algorithm questions.

## 1. Current algorithm map (C)

| Path | Code | Algorithm and defaults |
|---|---|---|
| Real Gamma reference Davidson | `crates/dft-solvers/src/ref_davidson.rs`, `ref_davidson/{workspace,stream,ideal_reset}.rs` | Block Davidson on orthonormal real coordinates; capacity `2n` (`Options::capacity = 0`); generalized reduced problem `H c = e S c` (S border, guarded Cholesky, bordered factor extension); convergence = Ritz-value change per band, occupied `ethr`, empty `max(5 ethr, 5e-6 Ha)`, all bands occupied in the first SCF step; at most 20 iterations per call; QE smooth diagonal preconditioner with kinetic + mean local + nonlocal diagonal; restart = contraction of V and HV to the n Ritz vectors with ideal reset (S = I, H = diag) and restart corrections; border-only Grams with the triangle (GEN-2432530), wide-rotate MKL dispatch, single GEMM, sqrt preconditioner (P3 series); reduced EVD `dsyevd` on MKL builds, faer on pure |
| Gamma driver | `crates/dft-engine/src/refscf/driver.rs`, `kept_hx.rs`, `profile.rs:49` | `ethr` ratchet `min(prev, 0.1 dr2 / N)` Ry, floor 1e-13 Ry; map 1 at 1e-2 Ry all-occupied, redo at `0.1 dr2/N` when `dr2 < ethr N` (`driver.rs:669`), the redo invalidates the kept H X (`driver.rs:695`); retry up to 6 calls when more than `max(5, n/4)` roots are unconverged; kept H X (REFSCF_KEPT_HX) with retained real-space slabs, so a hit costs one forward FFT per band pair (dV update); verification maps warm (REFSCF_VERIFY_WARM) |
| Complex k reference Davidson | `crates/dft-solvers/src/ref_davidson_complex.rs` | Same rules; border Gram (GK10), bordered factor and fused correction stream (GK10B), workspace reuse (GK3); reduced problem (Cholesky, triangular solves, full Hermitian EVD) on faer on every build |
| k driver | `refscf/k_driver.rs`, `k_map.rs`, `k_kept.rs`, `k_pool.rs` | Same ratchet and redo; kept H X per k updated by dV with a both-way FFT of every band (`kept.prepare`, `k_map.rs:173`, outside the diagonalization clock that starts at `k_map.rs:189`); `K_KEPT_SLABS` (GK17, keep psi(r) from the density pass so only the forward FFT remains) default off; start and redo kept H X (GK10B) on; k pools `auto` (GK9/GK9B) |
| Spin/FD | `refscf/electronic_map.rs` | Complex Davidson on n retained + `max(4, ceil(n/10))` buffer columns; `FD_EMPTY_THRESHOLD=weighted` (GK13), `FD_EMPTY_VERIFY=on`, `SCF_ETHR_GUARD=off` |
| RMM-DIIS | `crates/dft-solvers/src/ref_rmm.rs` | QE schedule (Davidson at maps 1, 2, every fifth), one sweep of at most 4 DIIS steps, block Gram-Schmidt 16; `REFSCF_RMM=off` (P3r) |
| Research/legacy modules (no default caller) | `filtered_subspace.rs`, `chebyshev_complex.rs`, `locking.rs`, `rmm.rs` (P10A), `real_davidson.rs`, `lean_davidson.rs`, `distributed_davidson.rs` | ChFSI replay (G-FILTER-REPLAY), complex Chebyshev, P24A locking, converged RMM hybrid, legacy/M2 paths |

Profiling used here: `BAANDI_DAVIDSON_STAGES=on` (per-call stage clocks and the
per-stage work table), `BAANDI_PHASE_PROFILE=on`; per-call records
(`active_bands_per_iteration`, `ritz_changes_ha`, `inner_clocks`) are part of
every results.json. `BAANDI_DAVIDSON_PROFILE` records nothing on the reference
path (it traces the legacy lean solver only).

## 2. Measured breakdown (M counts, O timings)

Cases (one run each, `dft-cli run`, T=1, pure build): Si8, Si64, Si128 Gamma
(Si.pz-vbc LDA, 30 Ry, `scripts/fast_screen.py` geometry, seed 601,
amplitude 1e-3); Si2 shifted 4x4x4 (32 k, LDA); GeTe R3m 6x6x6 (32 irreducible
k, PseudoDojo PBE, 40 Ry, 19 bands, narrow gap); Au fcc 6x6x6 shifted FD
0.2 eV (28 k, PseudoDojo PBE, 40 Ry) and Au4 conventional 4x4x4 shifted FD
(4 k, 51 solved columns). All runs converged and verified.

### 2.1 Where the wall goes (O)

| Case | Wall (s) | Davidson inner | of which H apply | dense GEMM (border / restart / return / corrections) | reduced EVD | outside inner clocks in solve (kept-H X update, glue) | density | setup |
|---|---|---|---|---|---|---|---|---|
| Si64 Gamma, n=132 | 22.0 | 16.7 (76 %) | 9.03 (41 %): FFT 5.52, nonlocal 3.07 | 7.33 (33 %): 3.39 / 1.71 / 1.11 / 1.13 | 0.34 (1.5 %) | 1.9 (8.5 %) | 1.68 | 1.07 |
| Si128 Gamma, n=260 | 192.9 | 148.3 (77 %) | 70.8 (37 %): FFT 37.8, nonlocal 30.6 | 75.0 (39 %): 34.3 / 19.3 / 11.0 / 10.5 | 2.21 (1.1 %) | 20.3 (10.5 %) | 12.6 | 8.2 |
| GeTe k, 32 k, n=19 | 8.53 | 3.99 (47 %) | 3.20 (37.5 %) | 0.68 (8 %) | 0.08 (1 %) | 1.80 (21 %) (outside the solve clock) | 1.08 | 0.58 |
| Si2 k444s, n=8 | 1.23 | 0.61 (50 %) | 0.52 (42 %) | 0.07 | 0.01 | 0.23 (19 %) | 0.16 | 0.08 |
| Au4 FD, 4 k, n=51 | 3.32 | 1.59 (48 %) | 0.72 (22 %) | 0.73 (22 %): 0.33 / 0.15 / 0.13 / 0.11 | 0.13 (3.9 %; 8.3 % of Davidson) | n/a | n/a | 0.56 |

Gamma rows include verification solves (Si64 2 attempts, 777 H columns, 3.94 s;
Si128 2 attempts, 1416 H columns, 22.1 s). H cost per column: Si64 2.13 ms,
Si128 7.44 ms (O). Dense GEMM rate on the Mac pure build 31-39 GFLOP/s
(work table, O). On dev08 MKL the GEMM share is smaller (P3i: GEMMs at 60-80 %
of the per-core peak; si128 MPI8 apply_h 15.8 s against about 7 s of dense
stages, R), so the Mac overstates the dense share by roughly 1.5-2x.

### 2.2 Work structure (M)

| Case | maps | H columns per band per map (maps >= 2) | first-iteration share of H columns (maps >= 2) | Davidson iterations | iterations beyond the second | iterations whose active set is empty bands only | map-1 H columns (of all incl. verification) |
|---|---|---|---|---|---|---|---|
| Si8 | 14 | 1.61 | 62 % | 51 | 26 | 2 | 64 of 651 |
| Si64 | 13 | 1.77 | 57 % | 70 | 43 | 26 (38 %) | 663 of 4237 |
| Si128 | 17 | 1.63 | 61 % | 73 | 38 | 16 (23 %) | 1305 of 9517 |
| Si2 k444s | 6 | 1.59 | 63 % | 634 | 244 | 123 (25 %) | 976 of 3345 |
| GeTe | 8 | 1.43 (+1 dV update per band) | 70 % | 725 | 213 | 67 (13 %) | 1160 of 8208 |
| Au FD | 6 | 1.33 | 75 % | 484 | 117 | ~64 (approx., FD) | 1401 of 5447 |
| Au4 FD | 8 | 1.51 | 66 % | 89 | 22 | ~12 (approx., FD) | 480 of 2994 |

Readings:
- **Per-call floor.** QE pays `2n` H columns per call (n start columns plus one
  full correction block); BAANDI pays `n` dV-updated columns (forward FFT only on
  Gamma, both-way FFT on k) plus the full first block and a tail: 1.3-1.8 n per
  band per map. The first correction block is 57-75 % of all H columns.
- **ethr evolution (Si64, Ry):** 1e-2 (coarse) / 7.4e-4 (redo), 8.4e-4, 3.0e-5,
  8.8e-7, 3.1e-7, 1.1e-8, 1.1e-8, 1.0e-9, 2.1e-10, 7.0e-11, 2.5e-11, 3.2e-12,
  4.7e-13; H columns per map 663, 132, 202, 293, 286, 343, 213, 235, 235, 198,
  205, 249, 206. Maps 1-3 (loose, ethr >= 3e-5 Ry) hold 24 % of the ordinary H
  columns; the last four maps 21 %; verification 18 % of all H columns.
- **Map 1 recomputes known products (C+M).** Si64 map 1 = coarse call 396
  columns (132 start H + 132 + 132) plus redo 267 (132 re-applied + 132 + 3). The
  132 start columns are H applied to atomic Ritz vectors whose `(HQ) C` exists in
  the start (256 atomic H applications), and the redo re-applies H on the same
  potential because the Gamma driver invalidates the kept H X before the redo.
  GK10B removed exactly these two on the k path (`K_START_KEPT_HX`,
  `K_REDO_KEPT_HX`); the Gamma driver has no counterpart. Avoidable: Si8 20 of
  651 (3.1 %), Si64 264 of 4237 (6.2 %), Si128 520 of 9517 (5.5 %) H columns.
- **The tail is the empty buffer.** In Si64 maps 5 and 6 bands 128-131 (the four
  empty bands, eigenvalues 0.2466-0.2471 Ha, part of a conduction cluster cut by
  the band count) change by 5e-6 to 1e-2 Ha per iteration for 14-17 iterations
  with 3-4 active columns; map 6 hits the 20-iteration cap with 3 unconverged
  (below the retry limit, accepted). Si128 map 4: 14 iterations for bands
  256/258/259. The empty-band floor `5e-6 Ha` is QE's `1e-5 Ry`, so QE pays the
  same tail. Per-call regression (total inner time = a H columns + b iterations
  + c restarts, O): Si64 a 3.0 ms, b 25 ms, c 66 ms; Si128 a 12.7 ms, b 143 ms,
  c 0.79 s. Iterations beyond the second cost 13 % (Si64), 9 % (Si128), 15 %
  (Si k444s), 4 % (GeTe), 5-7 % (Au, Au4) of the ordinary Davidson time;
  empty-only iterations about 0.88 s on Si64 (6.5 % of ordinary Davidson,
  4 % of wall) and 2.7 s on Si128 (1.4 % of wall).
- **First-iteration corrections that did not move.** Corrections in the first
  iteration of maps >= 2 whose realized Ritz change was below a tenth of their
  band's threshold (an after-the-fact ceiling for any residual screen): Si64
  0.4 %, Si128 2.8 %, Si k444s 5.8 %, GeTe 5.4 %, Au 8.5 %, Au4 7.7 % of all H
  columns, almost all of them empty bands. For occupied bands of insulators the
  ratchet keeps every band within a factor ten of its threshold at map entry, so
  screening occupied bands saves nothing (0 of 1584 on Si64).
- **Work on converged bands** is the restart and return rotation of all n
  vectors: 17 % (Si64) and 20 % (Si128) of the Davidson inner time. Corrections
  and H are already restricted to unconverged bands.
- **k-path kept-H X update.** GeTe spends 1.6-1.8 s per run (8 maps x 32 k x
  19 bands) outside the solve clock, mostly the both-way FFT of the dV update.
  With `BAANDI_K_KEPT_SLABS=on`: 0.92 s, engine 8.45-8.53 -> 7.74 s, total
  energy identical to all printed digits (-192.29126300514946 Ha), identical H
  columns (7233), retained slabs 454 MB at one rank (all 32 k; with pools the
  bytes split over ranks). One run per arm, O.
- **RMM arm (Si64, `REFSCF_RMM=on`, O).** Wall 22.0 -> 26.2 s, maps 13 -> 14,
  ordinary H columns 3460 -> 5524, verification attempts 2 -> 3 (777 -> 1636 H),
  energy difference 1.8e-11 Ha. Same direction as the dev08 P3r rows (R).

## 3. Candidates

Amdahl bounds use the shares above (O); "dev08" bounds scale the H/dense split by
the relayed P3i ratios where stated (E). Ledger IDs in brackets.

### 3.1 Ranked candidates (recommended for experiments)

**K1. `K_KEPT_SLABS=on` as the k/FD default (existing switch, GK17).**
Mechanism: keep psi(r) of the leading bands from the density pass so the next
map's dV update needs only the forward FFT. Gain: measured O -0.7 to -0.9 s of
8.5 s on GeTe (8-10 % of wall), bit-identical; bound = half the update share
(21 % -> ~10 %) on k cases with small n and many k. Risk: memory (bounded by
`K_KEPT_SLAB_MB`, default 1024 MiB per rank; GeTe all-k 454 MB at one rank),
determinism unchanged (same arithmetic as the both-way path on the Mac:
identical energy and H columns). Generality: insulators and FD (spin/FD path
shares the mechanism per GF1). Ledger: GK17 implemented, dev08 A/B pending; this
is the first measured Mac evidence of its size. Effort: none (switch exists).
dev08 plan: MPI8 socket 0, one run per arm, verify on, GeTe, B12, IrI3, Au/Hg,
plus si64 as a must-not-change control; report engine wall, `kept_hx`
`retained_slab_bytes_per_rank`, VmHWM. Adopt if the median wall improves and RSS
stays within the node budget.

**K2. Gamma map-1 H X reuse (port of GK10B to the real driver).**
Mechanism: (a) keep `H X = (H Q) C` from the atomic start (one GEMM) and seed
the kept-H X cache before map 1; (b) do not invalidate the kept H X before the
first-iteration redo (same potential), and since the coarse output are Ritz
vectors of the same operator, the redo can also skip the setup Rayleigh-Ritz
(QE's rotate-flag idea). Gain: removes 2n H columns and up to two n x n border
GEMM pairs per run: Si8 3.1 %, Si64 6.2 %, Si128 5.5 % of all H columns; E
0.6-0.8 s of 22 s on Si64 (3-3.5 % of wall), 4.9-5.5 s of 193 s on Si128
(2.5-2.8 %). dev08 estimate (E): at 279278d si64 MPI8 applied 6025 H columns
in 2.78 s (issue #24, R), 0.46 ms per column; 264 columns are about 0.12 s
against the current si64 MPI8 verify-off wall of about 4.6 s (LAD2 snapshot, R),
about 2.7 % before the skipped border GEMMs; so 2-4 %. Larger relative gain on short runs (few maps)
and in relaxations (every ionic step pays map 1). Risk: rounding class
((HQ)C vs H(QC)); the seeded-cache safety rule of GK10B applies (the cache key
must be the exact start vectors). Generality: every Gamma run with the atomic
start; no tuned constant. Ledger: new for Gamma (GK10B covered k only; its lesson
"check every invalidate of a product cache" applies). Effort: small (1-2 days,
mirrors `refstart.rs` `finish_kpoints(keep_hx)` and `k_driver` redo handling).
dev08 plan: si64, si128, elongated, rskew MPI8 plus si64 one core, one run per
arm, verify on; counts first (map-1 H columns must fall by 2n), then wall.

**K3. Converge only the occupied set in ordinary fixed-occupation maps
(empty bands computed, not tested).**
Mechanism: in ordinary (non-first, non-verification) maps of fixed-occupation
runs, end the Davidson call when every occupied band meets `ethr` and every empty
band has received at least one correction in this call; the empty bands stay in
the basis as guards and are restarted, rotated and returned as today. Final map
and verification solves keep the current empty-band rule, so the delivered
eigenvalues keep today's accuracy. This is DFTK's convergence set (it computes
`n_bands_compute >= n_bands_converge + 3` bands but checks only the first
`n_bands_converge`, read from the DFTK source, section 4; ABINIT's `nbdbuf`
buffer bands are the same idea, from memory, unverified).
Gain: removes the empty-only iterations: Si64 26 of 68 iterations (E 0.88 s,
4 % of wall), Si128 16 of 70 (E 2.7 s, 1.4 %), Si k444s 123 of 485 iterations and
6.4 % of H columns, GeTe 67 of 529 iterations (1.2 % of columns). At MPI8 each
removed iteration also removes its collectives and reduced solve, so the dev08
share can exceed the Mac one. Risk: trajectory class. The buffer is load-bearing
for the top Ritz pairs (A17, GF2 `FD_BUFFER=off` rejected): this candidate does
not remove the buffer, it only stops iterating for it; possible costs are a
worse start for the next map (more first-iteration columns) and slower HOMO
cluster convergence when the cut sits inside a cluster; both are counted by the
A/B. The occupied bands keep their threshold, verification is unchanged.
Generality: insulators on Gamma and k; FD already has the weighted rule (GK13)
and is out of scope. Ledger: premise differs from A18 (looser buffer factor on
the strict-certificate legacy path, where the certificate required converged
buffers; the reference path verifies the density, not the buffer) and from P42A
(band-count policy). Effort: small (one rule in the per-band test with a
"corrected once" flag; switch). dev08 plan: si64, si128, GeTe, B12, elongated,
slab/skew controls, MPI8, verify on, one run per arm; report maps, H columns,
iterations, verification attempts and the delivered empty-band eigenvalue error
against the off arm.

**K4. MKL route for the complex reduced problem (k and FD).**
Mechanism: `zpotrf`/`ztrsm` + `zheevd` (or `zheevr` for the lowest n of up to
2n) behind a switch instead of faer on MKL builds; the real path already uses
`dsyevd` (MKL-EVD). Gain: Au4 reduced EVD 0.13 s of 1.59 s Davidson (8.3 %),
Au 9 %, GeTe 2 %, Si k444s 1.7 % (O, faer on the Mac); a 2-3x faster library
EVD gives 3-6 % of the FD Davidson time. Risk: rounding class; determinism needs
a fixed MKL thread count (1) and identical inputs on every rank (already
replicated). Generality: all complex paths, largest where n is 40-150 and the
basis is small (metals, many k). Ledger: backlog item from GF2 (not tried).
Effort: medium (FFI adapter, tests need an MKL host). dev08 plan: Au/Hg/Ta6Zn7,
GeTe, B12, MPI8, one run per arm; stage clock `reduced_eigen` before/after.

**K5. Residual-screened first iteration for empty bands (k and FD).**
Mechanism: the kept H X makes the residual of every band free at call entry;
skip the first correction of an empty (or low-occupation) band whose predicted
Ritz change from its preconditioned residual is far below its threshold, keep
the Ritz-change exit test unchanged. Gain ceiling (realized changes below a
tenth of the threshold): Si k444s 5.8 %, GeTe 5.4 %, Au 8.5 %, Au4 7.7 % of H
columns, Si64 0.4 %, Si128 2.8 %; a predictor will catch part of it, E 2-5 % of
H on k/FD, about 0 on Gamma insulators. Risk: trajectory class; a stale empty
band must not hide a state entering from above, so screened bands must still be
tested after the iteration (they are, as part of the reduced problem). Ledger:
backlog GF2 "residual-screened first iteration" (not tried); this study supplies
its ceiling. Do after K3 (they overlap on empty bands). dev08 plan as K3 plus
FD cases.

### 3.2 Evaluated and not recommended now (with the reason)

| Idea | Ledger status | Evidence here | Verdict |
|---|---|---|---|
| Locking / soft locking of converged roots | A56 gated, P24A rejected (MACs -6 %/-12.5 %, H +21-24 %, failed gates) | Corrections and H already skip converged bands; the remaining work on converged bands is the restart/return rotation (17-20 % of Davidson inner, M/O); locking would remove part of it at the trajectory cost P24A measured | No new premise; do not repeat |
| Larger capacity to avoid the post-iteration-1 restart | A08/A13/P31A rejected on the legacy path | Flop model on the measured active sequences (`capmodel.py`, E): total dense GEMM flops for 2n / 2.5n / 3n / 4n = Si64 384 / 383 / 430 / 436 GFLOP, Si128 3671 / 3655 / 3997 / 4016: the saved restart is paid back by larger borders, corrections and returns | Closed (model negative); the restart after a full first block is structural (QE does the same) |
| Davidson -> RMM-DIIS hand-off (QE rmm-davidson) | A22 opt-in, P3r not adopted (dev08 si128 35.5 -> 43.6 s) | Si64 Mac arm: wall +19 %, H +60 %, one more verification attempt (O). Model: RMM uses about 5n H columns and about half the dense flops per map against Davidson's 1.6-1.8n; it wins only if dense/H per map exceeds about 3.6; measured 0.85 (Si64 Mac), about 0.5 (si128 dev08, R) | Not before n is several thousand or dense/H rises above ~3; the module stays switchable |
| Chebyshev filtering across maps (ChFSI, issue #24) | G-FILTER-REPLAY stop (optimistic net -9.9 s at si64 MPI8) | H inflation is the failure mode and H is 37-42 % of the Gamma wall and 80 % of the k Davidson; nothing here changes the replay premise | No new premise |
| PPCG / LOBPCG | literature; QE 7.6 rejects the `ppcg` input value since December 2024 (C, QE input handling) | Both need at least n H columns per iteration for all unconverged bands and two or more iterations per map, against 1.3-1.8n per map now; their saving is the Rayleigh-Ritz, which is 1-4 % here (reduced EVD) | Not for n below about 10^3 |
| Mixed precision (fp32 H in loose maps; fp32 GEMM for H borders) | B34/P47B: fp32 lane slower than the fused fp64 path; the 10 % rule that also closed it was superseded by the 2026-11-10 adoption rule | Loose maps (ethr >= 3e-5 Ry) hold 24 % of ordinary Si64 H columns; with a 1.7x fp32 kernel on the FFT share the ceiling is about 3 % of the Davidson time (E) | Premise only half changed (rule yes, kernel no): reopen only with a fused fp32 pair FFT that is measurably faster on dev08 |
| Adaptive ethr constant | A21 rejected (legacy, L2 metric) | Same scaling as DFTK (residual tolerance 0.2 x density change norm, capped, versus BAANDI's 0.1 dr2/N in the Coulomb metric); the reference path's map counts already match QE's (ledger, R) | Low expected gain; trajectory class; only as part of a multi-system sweep, not a priority |
| Narrow kernels for tail iterations (u <= 4) | per-core backlog item | Non-H cost per tail iteration 13 ms (Si64) / 102 ms (Si128); fusing corrections and borders into one pass over V and HV saves at most a third of that: about 1-1.5 % of wall, less after K3 | Low; do after K3 |
| Batched or many-band FFT | A11, A28 rejected | FFT 5.5 s of 9.0 s H on Si64 at an effective 26 GFLOP/s per core on the pruned pair path (O) | Kernel question, not an eigensolver lever |
| Real-space nonlocal projectors | not tried | Nonlocal is 43 % of H on Si128 (30.6 of 70.8 s, at about 61 GFLOP/s, O) and grows with atoms; real-space projectors (King-Smith, Payne, Lin 1991) change the scaling but bring aliasing control and accuracy questions | Long-term H-kernel item for >100 atoms; outside this study |
| Response preconditioning (#21), direct minimization (#22) | open research issues | Outer-loop changes; the eigensolver share they could remove is bounded by the map count, which already matches QE on the reference path (R) | Out of the eigensolver scope; keep as research |
| MPI / k pools | GK9/GK9B adopted (`auto`), remainder layout open | Not measured here (Mac has no MPI); K3 removes per-iteration collectives, K1 reduces per-k FFT traffic | Remainder layout stays in the backlog |

### 3.3 What the Amdahl bounds add up to

Gamma insulators (Si64/Si128 class): K2 2.5-3.5 % + K3 1.4-4 % + tail kernels
<= 1.5 % = about 5-9 % of wall on the Mac (E, not additive with certainty: K3 and
the tail kernels overlap). k insulators (GeTe class): K1 8-10 % + K3 1-3 % + K5
2-5 % of H + K4 about 1 %. FD metals: K4 3-6 % of the Davidson time + K5 2-5 %
of H (+ K1 on the FD path). No single eigensolver change reaches the size of the
remaining H-kernel and GEMM-efficiency shares; the eigensolver is not the place
where a factor is left.

## 4. Literature (L)

- QE structure and solvers: Giannozzi et al., "Quantum ESPRESSO toward the
  exascale", J. Chem. Phys. 152, 154105 (2020), doi:10.1063/5.0005082; Carnimeo
  et al., "Quantum ESPRESSO: one further step toward the exascale", J. Chem.
  Theory Comput. 19, 6992 (2023), doi:10.1021/acs.jctc.3c00249 (both describe
  the Davidson/ParO/RMM options and band-group/many-FFT batching; content from
  memory, not re-read). ParO: Pan, Dai, de Gironcoli, Gong, Rignanese et al.,
  J. Comput. Phys. 348, 482 (2017), doi:10.1016/j.jcp.2017.07.033.
- VASP blocked Davidson and RMM-DIIS: Kresse and Furthmüller, Phys. Rev. B 54,
  11169 (1996), doi:10.1103/PhysRevB.54.11169, and Comput. Mater. Sci. 6, 15
  (1996), doi:10.1016/0927-0256(96)00008-0; RMM origin: Wood and Zunger, J. Phys.
  A 18, 1343 (1985), doi:10.1088/0305-4470/18/9/018; Davidson, J. Comput. Phys.
  17, 87 (1975), doi:10.1016/0021-9991(75)90065-0; preconditioner: Teter, Payne,
  Allan, Phys. Rev. B 40, 12255 (1989), doi:10.1103/PhysRevB.40.12255. VASP's
  default "Fast" mode (Davidson for the first steps, then RMM-DIIS) is from the
  VASP documentation (memory, unverified here); its premise (RMM pays when
  subspace algebra dominates) matches the crossover model in 3.2.
- Chebyshev filtering: Zhou, Saad, Tiago, Chelikowsky, J. Comput. Phys. 219, 172
  (2006), doi:10.1016/j.jcp.2006.03.017, and Phys. Rev. E 74, 066704 (2006),
  doi:10.1103/PhysRevE.74.066704; ChASE: Winkelmann, Springer, Di Napoli, ACM
  TOMS 45, 21 (2019), doi:10.1145/3313828; plane-wave comparison of Chebyshev,
  LOBPCG and CG: Levitt and Torrent, Comput. Phys. Commun. 187, 98 (2015),
  doi:10.1016/j.cpc.2014.10.015 (abstract: Chebyshev pays at large core counts;
  the earlier note `diagonalization-literature.md` read it in more detail).
- PPCG: Vecharynski, Yang, Pask, J. Comput. Phys. 290, 73 (2015),
  doi:10.1016/j.jcp.2015.02.030 (gains reported at about 2000-2550 bands where
  the Rayleigh-Ritz dominates; numbers in `diagonalization-literature.md`).
  LOBPCG: Knyazev, SIAM J. Sci. Comput. 23, 517 (2001),
  doi:10.1137/S1064827500366124; basis selection and stability: Hetmaniuk and
  Lehoucq, J. Comput. Phys. 218, 324 (2006), doi:10.1016/j.jcp.2006.02.007; soft
  locking in practice: Knyazev et al., BLOPEX, SIAM J. Sci. Comput. 29, 2224
  (2007), doi:10.1137/060661624; Davidson-type restarts (GD+k) and locking:
  Stathopoulos, SIAM J. Sci. Comput. 29, 481 (2007), doi:10.1137/050631574;
  Stathopoulos and McCombs, PRIMME, ACM TOMS 37 (2010), doi:10.1145/1731022.1731031;
  background: Saad, Numerical Methods for Large Eigenvalue Problems, SIAM (2011),
  doi:10.1137/1.9781611970739.
- DFTK adaptive tolerance and convergence set: Herbst, Levitt, Cancès, JuliaCon
  Proc. 3, 69 (2021), doi:10.21105/jcon.00069. From the DFTK source (MIT
  license, read as documentation 2026-11-30, `src/scf/scf_callbacks.jl`,
  `src/scf/nbands_algorithm.jl`): the eigensolver tolerance is 0.2 times the
  smallest density-change norm so far, clamped to at most 0.005 (looser on the
  first step), and the authors note in the source that system-size-aware
  variants made little difference; the SCF computes at least three more bands
  than it converges and checks convergence only on the first set (supports K3).
  Analysis background: Cancès, Kemlin, Levitt, SIAM J. Matrix Anal. Appl. 42, 243
  (2021), doi:10.1137/20M1332864; Herbst, Levitt, Cancès, Faraday Discuss. 224,
  227 (2020), doi:10.1039/D0FD00048E; Herbst and Levitt, J. Comput. Phys. 459,
  111127 (2022), doi:10.1016/j.jcp.2022.111127 and J. Phys. Condens. Matter 33,
  085503 (2021), doi:10.1088/1361-648X/abcbdb.
- Mixed precision: Das, Motamarri, Gavini et al., SC19 (2019),
  doi:10.1145/3295500.3357157 (finite elements, Chebyshev filtering with
  single-precision parts); DFT-FE 1.0, Comput. Phys. Commun. 280, 108473 (2022),
  doi:10.1016/j.cpc.2022.108473. Plane-wave mixed-precision claims in
  `diagonalization-literature.md` were second hand (SNIPPET there) and remain
  unverified.
- Direct minimization (#22): Altmann, Peterseim, Stykel, J. Sci. Comput. 101
  (2024), doi:10.1007/s10915-024-02612-3. Real-space nonlocal: King-Smith,
  Payne, Lin, Phys. Rev. B 44, 13063 (1991), doi:10.1103/PhysRevB.44.13063.

Unverified or not transferable: no source found reports an eigensolver
comparison at 20-260 bands on one core or one socket; published wins for
PPCG, ChFSI and RMM are at hundreds to thousands of bands or large core counts.

## 5. Recommended experiment plan (no percentage gates; adoption rule 2026-11-10)

Order chosen by (bound x confidence) / effort. Every item is a switch resolved
once per run, default off until dev08 shows a median-wall improvement with no
regression beyond run-to-run noise; correctness gates are the accuracy classes
(strict 1e-10 Ha, standard 5e-9 Ha), verification passed, thread/rank-count
determinism within a backend.

1. **K1 (no code):** dev08 A/B of `K_KEPT_SLABS=on` (GeTe, B12, IrI3, Au, Hg;
   si64 control), MPI8 socket 0, one run per arm, verify on; record VmHWM.
2. **K2 (small ticket):** Gamma start/redo H X reuse behind a switch (e.g.
   `REFSCF_START_KEPT_HX`, `REFSCF_REDO_KEPT_HX`, names for the ticket); Mac gate:
   map-1 H columns fall by 2n, energies within the classes on the generality set
   (cubic, skewed, elongated, slab, Gamma Si8/16/64, synthetic projectors,
   simulated ranks 1/3/8); dev08 si64, si128, elongated, rskew MPI8 and si64 one
   core.
3. **K3 (small ticket):** occupied-only convergence set for ordinary
   fixed-occupation maps (Gamma and k), switch default off; Mac counts on the
   seven cases above plus skew/slab/elongated; dev08 si64, si128, GeTe, B12,
   elongated MPI8. Report delivered empty-band eigenvalue errors.
4. **K4 (medium ticket, MKL host):** complex reduced problem on MKL; dev08 FD
   set (Au, Hg, Ta6Zn7) and GeTe/B12; stage clock `reduced_eigen`.
5. **K5 (after K3):** residual-screened first iteration for empty bands; same
   case set as K3 plus FD.

dev08 job shape for each (development protocol, 2026-11-25 user rule): one case
per job, at most 600 s, A/B one run per arm at the same binary hash, phase and
Davidson stage profiles on in both arms, then a precise campaign only for the
stacked survivors.

## 6. Limits

- All timings are one Mac run per arm under load 4-22: shares, not speedups.
  dev08 has a different GEMM/FFT balance (MKL) and MPI latency per iteration.
- The tail and first-iteration ceilings are computed from realized Ritz changes
  (after the fact); a predictor captures less.
- FD "empty-only" counts use a band-index proxy for occupation (FD thresholds
  follow the weighted rule), so they are approximate.
- The capacity result is a flop model on fixed active sequences; a changed
  capacity also changes the trajectory, which the model ignores.
- No MPI run (no MPI toolchain on the Mac); distributed-path statements are from
  code and relayed rows.
