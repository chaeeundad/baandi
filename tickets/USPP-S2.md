TASK_ID: USPP-S2
STATUS: design written 2026-11-30 (Issue #82, stage S0); starts after USPP-S1 is merged and ADR 0067 is approved.
DESIGN: `docs/roadmap/uspp-paw-design.md` sections 4–7.2, 9–10, 11.2, 12; ADR `docs/decisions/0067-uspp-paw.md` decisions 4–7.

GOAL: Deliver spin-unpolarized USPP SCF (Gamma and k-meshes, fixed and Fermi–Dirac occupations, serial and MPI G-distribution/k-pools, `symmetry = off`) with parameterized dual smooth/dense FFT grids (`ecutrho >= 4 * ecutwfc`), Hermitian positive-definite overlap operator $S$ with runtime SPD certification, isolated generalized `ref_davidson_generalized` solver ($H c = \varepsilon S c$, $C^\dagger S C = I$), reciprocal-space augmentation density $n_{\mathrm{aug}}(\mathbf{G})$ and `becsum` ($\rho_{ij}^I$), SCF-updated full-symmetric $D_{ij}^{\mathrm{eff}}$, exact energy/Bregman accounting, Lean 4 items `L1`–`L3`, and `dev08` QE 7.6 USPP real-run validation. Pure-NC paths stay bit-identical.

SCOPE:
1. `dft-basis` & dual grids:
   - Add `PlaneWaveBasis::density_basis_with_cutoff(cell, ecutrho_ha)` alongside unchanged `density_basis(cell)` (`4 * ecutwfc`).
   - Add ADR 0033 `GridTransfer` / smooth-to-dense Fourier embedding and dense-to-smooth potential restriction (serial and MPI `SmoothDenseGMap` over `DistributedPairFft`), plus diagnostic `BAANDI_USPP_SINGLE_GRID=on` switch.
2. `dft-physics::uspp` (new isolated module):
   - `OverlapOperator` ($S = I + P Q P^\dagger$, shared projector table, `s_diag`, runtime SPD check via projected Gram matrix $M_S(\mathbf{k}) = I + \Sigma^{1/2} U^\dagger Q U \Sigma^{1/2}$ rejecting $\lambda_{\min}(S) \le 10^{-8}$).
   - `DistributedGeneralizedComplexHamiltonian` implementing `apply_h_and_s_block` (single shared $P^\dagger X$ GEMM for both $V_{\mathrm{nl}} X$ and $S X$), `apply_s_block`, mutable full-symmetric `nc × nc` per-atom $D_{ij}^{\mathrm{eff}}$, and refreshed `h_diag`.
   - `AugmentationTables`: precomputed $Q_{ij}^{I,L}(|\mathbf{G}|)$ & $Y_{LM}(\hat{\mathbf{G}})$ on dense sphere $\mathcal{B}_d$; deterministic `becsum` ($\rho_{ij}^I$) accumulation (fixed band order, global k order, ascending-rank `tree_sum`), $n_{\mathrm{aug}}(\mathbf{G})$ assembly, and $D_{ij}^{\mathrm{eff},I} = D_{ij}^{(0),I} + \Omega \sum_{\mathbf{G}} \operatorname{Re}[V_{\mathrm{eff}}^*(\mathbf{G}) Q_{ij}^I(\mathbf{G})]$.
3. `dft-solvers`:
   - Add `DistributedGeneralizedComplexOperator` trait and sibling module `ref_davidson_generalized.rs` (leaving `ref_davidson.rs` and `ref_davidson_complex.rs` NC entry points completely untouched!): $S_r = V^\dagger (S V)$, residual $r = H X - \theta S X$, preconditioner $h_{\mathrm{diag}} - \theta s_{\mathrm{diag}}$, `reset_norm_guard` via $\langle X_b | S | X_b \rangle$, `repair` whitening $S Q = (S V) T^\dagger$ with $C_{\mathrm{new}} = (S Q)^\dagger X$ and $S$-metric DGKS/MGS, returning `sx: Option<ComplexMatrix>`.
4. `dft-engine`:
   - Add `ScfOptions::density_cutoff_hartree: Option<f64>` and `smooth_grid_override: Option<[usize; 3]>`; attach `StartState::uspp_paw: Option<Box<UsppPawState>>`.
   - Wire `DensityPlan::with_fft(ecutrho_ha, 4.0 * cutoff_hartree, ...)` in `refscf::k_driver` and `refscf::electronic` (routing Gamma USPP through `k_driver` / `electronic` per ADR 0067 decision 6/7).
   - Add `refscf::uspp` map glue (`k_map` / `electronic_map` opt-in dispatch when `uspp_paw.is_some()`): dense fields -> $D^{\mathrm{eff}}$ + restricted $V_{\mathrm{eff},s}$ -> generalized Davidson -> `becsum` -> total $n = \tilde{n} + n_{\mathrm{aug}}$ -> Broyden -> verification energy & fixed-point audit (with bare $D^{(0)}$ in `EnergyAudit.nonlocal`, zero double counting).
   - Disable `KeptHx` (reported `disabled: uspp_paw`) and reject `REFSCF_RMM` on USPP.
   - Append conditional `uspp_overlap` and `uspp_augmentation` rows (`force_available = stress_available = false`) to `forces::derivative_ledger`, and extend `PseudoIdentity` / `ModelDescription` in `force_identity.rs`.
5. `dft-cli`:
   - Add `[basis] ecutrho_ry: Option<f64>` and `[basis] smooth_fft_grid: Option<[usize; 3]>` (`config.rs`); reject `ecutrho_ry < 4 * ecutwfc_ry`; require/warn per owner decision on ADR 0067 Open Question 1.
   - Lift USPP rejection for unpolarized `symmetry = off`, non-force/stress SCF on `Driver::Reference`; keep PAW, spin, symmetry, forces, stress, solvation, GC-DFT, embedding, mixed-basis, DFT+U, checkpoints, and `StrictOracle` fail-closed.
   - Emit additive `uspp` metadata (`ecutrho_ry`, `smooth_grid`, `dense_grid`, `min_overlap_eigenvalue`, `max_s_orthonormality_defect`) in `results.json` only when active.
6. Lean 4 (`formal/BaandiMath/BaandiMath/UsppPaw.lean`): prove and audit items `L1`, `L2`, `L3` under `scripts/check_lean.sh`, and add their theorem-to-Rust rows to `docs/research/extensible-dft/formal-verification-map.md`.
7. `dev08` QE 7.6 USPP real runs (through `dev08` session): `Si`, `MgO`, `GaN`, `Al`, `Cu`, skewed `Si`, and slab (`nosym = .true., noinv = .true.`, matched grids, GBRV & PSlibrary USPP, SHA-256 recorded).

OWNED_FILES:
- crates/dft-basis/src/lib.rs
- crates/dft-basis/src/grid_transfer.rs (new)
- crates/dft-basis/tests/dual_grid.rs (new)
- crates/dft-solvers/src/lib.rs
- crates/dft-solvers/src/ref_davidson_generalized.rs (new)
- crates/dft-solvers/tests/generalized_davidson.rs (new)
- crates/dft-physics/src/lib.rs (module declaration only)
- crates/dft-physics/src/uspp/mod.rs (new)
- crates/dft-physics/src/uspp/overlap.rs (new)
- crates/dft-physics/src/uspp/augmentation.rs (new)
- crates/dft-physics/src/uspp/hamiltonian.rs (new)
- crates/dft-physics/tests/uspp.rs (new)
- crates/dft-engine/src/model/options.rs
- crates/dft-engine/src/force_identity.rs
- crates/dft-engine/src/forces.rs (ledger entries only)
- crates/dft-engine/src/stress.rs (precondition rejection only)
- crates/dft-engine/src/refstart.rs
- crates/dft-engine/src/refscf/mod.rs (module declaration only)
- crates/dft-engine/src/refscf/uspp.rs (new)
- crates/dft-engine/src/refscf/k_driver.rs
- crates/dft-engine/src/refscf/k_map.rs
- crates/dft-engine/src/refscf/electronic.rs
- crates/dft-engine/src/refscf/electronic_map.rs
- crates/dft-engine/src/refscf/k_kept.rs (disable flag only)
- crates/dft-engine/src/refscf/driver.rs (named USPP rejection / routing guard only)
- crates/dft-engine/tests/uspp_scf.rs (new)
- crates/dft-cli/src/config.rs
- crates/dft-cli/src/preflight.rs
- crates/dft-cli/src/driver_select.rs
- crates/dft-cli/src/run.rs
- crates/dft-cli/tests/uspp_cli.rs (new)
- formal/BaandiMath/BaandiMath/UsppPaw.lean (new)
- formal/BaandiMath/BaandiMath.lean (import line only)
- docs/research/extensible-dft/formal-verification-map.md (L1–L3 rows)
- tests/reference/uspp/README.md and tests/reference/uspp/dev08-<date>/* (new; real runs only, no UPFs)
- docs/cli.md (`ecutrho_ry`, `smooth_fft_grid`)
- docs/decisions/0067-uspp-paw.md (S2 amendment)
- tickets/USPP-S2.md
- crates/dft-engine/src/refscf/dual_grid.rs (new, S2a: dual-grid field transfer shared by NC and USPP)
- crates/dft-engine/tests/dual_grid_scf.rs (new, S2a)
- crates/dft-engine/src/model/options.rs (S2a: density cutoff options and named rejections)
- crates/dft-cli/src/schema.rs, docs/reference/input-keys.md, docs/reference/input-schema.json (S2a: new keys, regenerated)
- crates/dft-cli/src/checkpoint_io.rs (S2a: named checkpoint rejection and wire defaults only)
- docs/architecture/agent-preflight.md (S2a: PF_ECUTRHO_BELOW_AUGMENTED row)

CONTRACTS:
- Pure-NC paths (`uspp_paw == None` and `ecutrho == 4 * ecutwfc`) execute untouched NC operators/solvers and produce bit-identical energies, forces, stresses, and JSON schemas.
- `NonlocalOperator`, `DistributedRealHamiltonian`, `DistributedComplexHamiltonian`, `ref_davidson::solve`, and `ref_davidson_complex::solve` are NOT modified.
- `S`-orthonormality $\max|X^\dagger S X - I| \le 10^{-12}$ certified on every converged SCF run; non-SPD $S$ fails closed at setup.
- All unsupported combinations (PAW, spin, symmetry, forces, stress, solvation, GC, embedding, mixed-basis, DFT+U, checkpoints, RMM, StrictOracle) fail closed with named errors.

GATES (pre-registered, design 11.2):
- NC bit-identity: `|dE| = 0`, `|dF| = 0`, zero USPP keys.
- $Q = 0$ USPP vs NC SCF: `<= 1e-12 Ha`.
- Generalized Davidson vs dense $H c = \varepsilon S c$: eigenvalues `<= 1e-11 Ha`, $\max|X^\dagger S X - I| \le 10^{-12}$, non-SPD rejection verified.
- Dual-grid adjointness `<= 1e-14`; dual-grid vs `BAANDI_USPP_SINGLE_GRID=on` `<= 1e-11 Ha` on smooth synthetic fixtures.
- Orbital FD of $E_{\mathrm{USPP}}$ vs $H_{\mathrm{eff}} \tilde{\psi}$: `<= 1e-9` rel ($h^2$ trend); charge conservation `<= 1e-11 e`; Bregman audit passes; MPI `P = 1, 2, 4` parity `<= 1e-12` rel.
- Lean 4: `scripts/check_lean.sh formal/BaandiMath` PASS (`L1`–`L3`, zero `sorry`, standard axioms only).
- `dev08` QE 7.6 USPP real runs (`Si`, `MgO`, `GaN`, `Al`, `Cu`, skewed `Si`, slab; GBRV & PSlibrary): `|E_B - E_Q| <= 1e-6 Ha/atom` at matched dense & smooth grids, aligned eigenvalues `<= 1e-5 Ha`, `|N_e - Q_ion| <= 1e-11 e`.
- `scripts/check.sh full` PASS + `dev08` full gate PASS.

RISKS:
- Fourier ringing negative densities in augmented $\tilde{n} + n_{\mathrm{aug}}$ near cores/vacuum: verify audited screening behavior vs QE 7.6 on hard 2p/3d USPP (`MgO`, `Cu`) before relaxing any audit threshold.
- MPI dual-grid `SmoothDenseGMap` stick mismatch across ranks: test `P = 1, 2, 4` on cubic and skewed cells with both `greedy` and `mirror` sticks.

ESTIMATE: 10 to 14 implementer days plus 1 to 2 days `dev08` QE 7.6 & full gate runs.

RULES:
- Do not read QE source; QE 7.6 runs only as a black-box oracle on `dev08`.
- Never commit UPF files; stay inside `OWNED_FILES`; no `Signed-off-by` on agent commits; PR only (owner merges).

## S2a status (2026-12-01, branch `orch/uspp-s2a`, claude-subagent)

Scope items 1 and 5 (dual grids, CLI keys) plus the NC wiring of item 4
(`ScfOptions::density_cutoff_hartree` / `smooth_grid_override`, dense
`DensityPlan`). USPP/PAW SCF stays rejected until S2c. Mac-local evidence
(debug-optimized test profile; dev08 gates pending):

| Gate | Result |
| --- | --- |
| GridTransfer round trip on B_s (dft-basis, 3 cells x 4/6/8x) | bit-exact |
| Adjoint, real-space quadrature form, naive DFT | max 5.8e-17 relative (gate 1e-14) |
| SmoothDenseGMap np 1/2/3 vs serial (blocked vs strided layouts) | bit-identical |
| Engine DualGrid through the distributed FFT, np 2/3 vs serial | bit-identical (restrict, prolong, round trip) |
| Engine DualGrid adjoint / charge / round trip (skewed cell) | 1.2e-15 / 6.2e-16 / 7.7e-16 |
| NC k path: explicit ecutrho = 4x vs absent (skewed, elongated) | bit-identical energies, density, eigenpairs |
| NC 8x dual vs 4x (synthetic NLCC fixture, ecutwfc 3 Ry) | dE = -4.19e-6 Ha (skewed), +4.81e-6 Ha (elongated); converged, verification passed |
| Threads 1 vs 2 (8x dual) | bit-identical |
| Simulated P = 2 vs P = 1 (8x dual) | 2.4e-15 Ha |
| Electronic driver FD / fixed spin: 4x explicit vs absent | bit-identical; 8x dF = 1.6e-7 / 7.7e-8 Ha; pooled P = 2 within 2.2e-15 Ha |
| `validate` PF_ECUTRHO_BELOW_AUGMENTED (USPP header fixture) | at absent and 6x, not at 8x/12x |

Not run on the Mac (owner instruction 2026-12-01: light compiling only):
`scripts/check.sh full`, workspace tests, real Si, MPI builds; see the S2a
report for the dev08 list.

STATUS (slices):

| Slice | Scope items | Branch / PR | State (2026-12-01) |
| --- | --- | --- | --- |
| S2a | 1 (dual grids, `GridTransfer`) | PR #120 | merged |
| S2b | 2 (operator part: `OverlapOperator`, `DistributedGeneralizedComplexHamiltonian`, species q/D^0 tables), 3 (`ref_davidson_generalized`) | PR #123 | implemented; Mac targeted tests and dev08 gate passed at `f14f197e`; no SCF wiring |
| S2c | 2 (augmentation, `becsum`, `D^eff`), 4-7 | - | not started |
| S2a | 1 (dual grids, `GridTransfer`) | PR #120 | open |
| S2b | 2 (operator part: `OverlapOperator`, `DistributedGeneralizedComplexHamiltonian`, species q/D^0 tables), 3 (`ref_davidson_generalized`) | `orch/uspp-s2b` | implemented, synthetic gates pass on Mac (targeted tests); dev08 gate pending |
| S2c | 2 (augmentation, `becsum`, `D^eff`), 4-6 | `orch/uspp-s2c` | implemented; synthetic gates on H200 (see S2c status); dev08 real-file / QE 7.6 / Lean build pending (item 7) |

## S2c status (2026-12-01, branch `orch/uspp-s2c`, claude-subagent)

Built and tested on the H200 server only (synthetic USPP datasets written by
the tests; no UPF file committed). Numbers from `crates/dft-physics/tests/uspp.rs`
(`augmentation::*`), `crates/dft-engine/tests/uspp_scf.rs`,
`crates/dft-cli/tests/uspp_cli.rs` and real `mpirun` runs of the `--features
mpi` CLI:

| Gate | Result |
| --- | --- |
| `Omega Q_ab(0) = q_ab` (overlap q from Q(r)) | 1.2e-15 |
| `Q_ab(G)` vs direct real-space quadrature (no Gaunt/Bessel) | 9.7e-12 abs / 8.1e-4 max (1.2e-8 rel, quadrature-limited) |
| `int V n_aug = sum rho (D^eff - D^0)`; `n_aug(-G) = conj n_aug(G)` | 1.0e-15; 6e-19 |
| Orbital FD of the augmented model functional vs `H_eff` (cubic/skewed, Gamma/k) | <= 5.4e-10 rel, h^2 ratio 3.99-4.01 |
| Q = 0 USPP vs NC SCF (k list, 1e-12 Ry stop) | dE = 2.4e-13 Ha skewed, 1.4e-13 Ha slab (gate 1e-12). End-of-SCF occupied eigenvalues differ 1.47e-8 / 7.8e-8 Ha: different SCF paths (kept H X on for NC, off for USPP), eigenvalues first order in the residual density error; no gate (owner decision A, 2026-12-01) |
| Q = 0 equal potential (converged NC density; NC operator vs USPP(Q=0) generalized operator, same potential and start) | occupied eigenvalues and eigenvectors bitwise identical; occupied-subspace projection defect <= 3.9e-15 (gate 1e-12) |
| SCF fcc / skewed / slab, Gamma (complex k path) and k list, 8x dual grid | converged, verification passed; charge error <= 8.0e-15 e; `max|X^H S X - I|` <= 2.9e-15; `|E_bf - E|` <= 7.1e-15 Ha; `|E_HF - E|` <= 5.1e-10 Ha |
| Dual grid vs single dense grid (`smooth_fft_grid` = dense) | 8.0e-14 / 1.8e-15 Ha |
| Fermi-Dirac (electronic driver), fcc / skewed k list | converged, verified; charge error 9.9e-14 / 2.5e-13 e; S-defect <= 2.6e-15 |
| Simulated ranks 2/3, k pools 2 vs serial | <= 1.2e-15 rel; threads 1 vs 2 bitwise |
| Real `mpirun` np 1/2/3/4 (G distribution) and np 2/3 with `BAANDI_REFSCF_K_POOLS=on` (CLI, 3 k points, 8x) | <= 6.0e-16 rel energy, <= 5e-15 Ha eigenvalues, S-defect <= 5.4e-15 |
| Named rejections (engine and CLI) | symmetry auto, spin, forces/stress (ledger rows), DOS, real-Gamma driver, strict, GC, RMM |

Pending on dev08: `scripts/check.sh full` (also run on H200, see the report),
NC identity against the gen89 bits, MKL build, real GBRV/PSlibrary USPP files
and the QE 7.6 comparison of item 7, and the Lean build of `UsppPaw.lean`.
