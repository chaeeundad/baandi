TASK_ID: R4B-CRPA
STATUS: design written 2026-11-29 (task R4-DESIGN); starts after R4A-PROJECTORS slice 1 is merged. Former stage "R5" of the plan.
STATUS UPDATE 2026-11-29: slice 1 implemented (branch r4b-slice1 on b0a5de40, uncommitted), ADR 0063 Proposed; internal gates pass on the Mac; dev08 gate, MPI 2/4/8, `scripts/check_lean.sh` and the SrVO3 t2g series pending. Deviations: default q0 head `madelung` (the design's `mini-bz` converges as N_q^(-1/3), ADR 0063 item 9); CLI subspace route atomic-projection only and fixed occupations only (finite-T CLI context outside the owned files); no `crpa_q_v1` checkpoint (slice 2 per this ticket).
STATUS UPDATE 2026-11-29 (R4-SLICE1B, uncommitted): CLI Fermi-Dirac context for `subspace`/`crpa`, odd-electron unpolarized NSCF start, `[subspace] method = "wannier90"` route in crpa, `write_gauge` Loewdin export, bare-sphere clip margin fix, SrVO3 t2g inputs and dev08 instructions (`tests/reference/response/crpa/`); ADR 0063 amendment. FD left-band occupation floor (default 1e-12, ADR 0063 amendment item 7). Open: dev08 SrVO3 runs.
DESIGN: `docs/roadmap/crpa-r4-design.md` (all sections; formulas are normative); plan `docs/roadmap/rpa-crpa-plan.md` 2.9-2.11 and stage R4; ADRs 0054, 0055, 0059, 0060.

GOAL: Constrained RPA for a localized subspace: constrained chi0 (projector-weighted default, band exclusion, later disentangled), the partially screened interaction W_r, bare V and screened U four-index tensors in the localized basis at omega = 0 and on the imaginary frequency grid, Kanamori U, U', J and Hubbard averages for DFT+U, collinear-spin blocks, with exact limits and determinism, as `baandi crpa`.

ALREADY PROVIDED (reuse, do not duplicate):
- Pair densities with umklapp (`pair::PairFft`, `transitions::Transitions::block`), chi0 GEMM accumulation (`chi0::Accumulator`), optical head/wings with nonlocal velocity (`velocity`, `acfdt::optical_term`, `OpticalTerm::macroscopic`), Hermitian Cholesky (`dft_numerics::linalg::hermitian_cholesky`), frequency grid with an omega = 0 node (`frequency`), full-mesh q units and first-zone images (`dft_engine::response::rpa`), MPI level-1 unit dealing and `tree_sum_f64` reduction, spin channels (R3), many-band NSCF (ADR 0052), `CorrelatedSubspace` (R4A-PROJECTORS).
MISSING (this ticket): per-transition weights, fractional occupations in transitions, constraint schemes, Wannier pair densities M^q, Coulomb module with the q = 0 mini-zone integral, W_r contraction, tensor reductions, writers, checkpoint.

SCOPE, slice 1 (first implementation slice):
1. `chi0::Accumulator::add_weighted(pairs, delta, weights, slopes)`; `add` delegates (R2/R3 bits unchanged). Zero-weight columns skipped; positive-weight columns need `delta < 0`.
2. `transitions::Transitions`: explicit left band list (f > 0) and right band list (f < 1); the driver forms weights `s_k c_nm (f_n - f_m)` for pairs with `f_n > f_m` (design 4.1), zero otherwise.
3. Constraint schemes `weighted` (default, `c = 1 - p_n p_m`) and `band` (window exclusion). Constrained-gap guard (design 4.3): any column with weight > 1e-12 and `|D| < gap_floor_ha` (default 1e-6) rejects with (k, q, n, m).
4. `dft_response::coulomb`: `v`, `v^1/2`, polyhedral Wigner-Seitz cell of the q mesh and `r(q^)`, the mini-zone direction integral `(2/pi) <r(q^)/eps(q^)>` (product direction rule, convergence recorded), `sphere` diagnostic scheme.
5. `dft_response::crpa`: `WannierPairs` building `M^q_ij(G) = (1/N_k) sum_k [U(k)^H R^{k,q}(G) U(k+q)]_ij` from `PairFft` on window bands; `contract(S, chi0_r)` giving `V^q = S^H S` and `U^q = S^H (1 - X_r)^-1 S` with `S = v^1/2 M` (one Cholesky per q and frequency, N_orb^2 right-hand sides); q = 0 term per design 5.4 (head from the constrained macroscopic function with local fields, wings dropped, optical body); accumulation `U_{ij,kl}(R=0) = (1/(N_k Omega)) sum_q sum_GG' conj(M_ji) W M_kl`; reductions: Kanamori U, U', J, Hubbard averages UU, JJ (Vaugier-Jiang-Biermann definitions), U_eff derived.
6. Bare sphere `ecut_bare_ha` (default density sphere) separate from `ecut_chi_ha`; oracle-matched mode `same`.
7. `dft_engine::response::crpa::{crpa, crpa_with}`: verified ground state (spin-unpolarized slice 1), full-mesh NSCF (`bands`, dense default), occupations (insulator integers, or Fermi-Dirac re-solved), `CorrelatedSubspace` from R4A, units (q, k, band block) dealt round robin with one counter, per-q reduction by `tree_sum_f64`, contraction replicated on identical bits. Frequencies: `static` (omega = 0) or `grid` (R2 grid; U(i w) output).
8. CLI `baandi crpa <input.toml> [--output-dir]`, `[task] type = "crpa"`, `[crpa]` table (design 7); writers `crpa.json`, `crpa_U.csv`, `crpa_V.csv`, `crpa_kanamori.csv`, `crpa_U_iw.csv` (grid); Python reader test of the CSV/JSON consistency.
9. ADR `docs/decisions/0063-crpa-conventions.md` (Proposed until R4C level 2): tensor ordering, M^q definition, schemes, guard, q = 0 scheme, bare sphere, outputs.
10. Lean: `formal/BaandiMath/BaandiMath/Crpa.lean` items 1-4 of design section 8 (weights in [0,1], projector invariance, isolated equality, operator order) with a theorem-to-Rust map `docs/research/crpa-formal-verification-map.md`; `scripts/check_lean.sh` on dev08 with exit code and toolchain recorded.

SCOPE, slice 2 (separate run after slice 1 gates):
- `disentangled` scheme (Miyake-Aryasetiawan-Imada 2009, design 4.2): rotation of window coefficient columns into d (eigenvectors of H^(W)) and r (eigenvectors of the complement-projected window Hamiltonian) states; d -> d removed.
- Collinear spin: per-channel subspaces, `chi0_r = sum_s chi0_r^s`, `U^{s s'}` blocks and averages (NiO AFM).
- R != 0 shells (`neighbors`), phase `exp(-i q.R)`, WS-supercell R list with aliasing note.
- Slater F0..F6 least squares with own real-harmonic Gaunt quadrature (full l shells from atomic projection only).
- Writers in VASP-wiki `UIJKL/VIJKL/UIIJJ/UIJJI` layout and RESPACK-manual-style per-R matrices, each with independent Python readers from the public descriptions.
- Per-q checkpoint `crpa_q_v1` (rank-0 JSON with IEEE bits, fingerprint `sha256("crpa_q_v1|" + input + "|" + density + "|" + subspace fingerprint)`, ADR 0055 item 9 pattern).
- Lean item 5 (occupation pairing).

SCOPE, slice 3 (own ticket, on measured need): chi0_r on irreducible q with W_r rotation for symmetry-closed subspaces (design 5.5); MPI scaling series; level-2 distributed algebra (D7).

OWNED_FILES (slice 1; slice 2 adds the listed test files and writers in the same paths):
- crates/dft-response/src/lib.rs
- crates/dft-response/src/chi0.rs
- crates/dft-response/src/transitions.rs
- crates/dft-response/src/coulomb.rs
- crates/dft-response/src/crpa.rs
- crates/dft-response/tests/crpa.rs
- crates/dft-response/tests/coulomb.rs
- crates/dft-response/AGENTS.md
- crates/dft-engine/src/response.rs (module declaration only)
- crates/dft-engine/src/response/crpa.rs
- crates/dft-engine/tests/response_crpa.rs
- crates/dft-cli/src/config.rs
- crates/dft-cli/src/task.rs
- crates/dft-cli/src/main.rs
- crates/dft-cli/src/crpa.rs
- crates/dft-cli/tests/crpa_r4b.rs
- scripts/tests/test_crpa_outputs.py
- formal/BaandiMath/BaandiMath.lean
- formal/BaandiMath/BaandiMath/Crpa.lean
- docs/research/crpa-formal-verification-map.md
- docs/decisions/0063-crpa-conventions.md
- docs/roadmap/rpa-crpa-plan.md (R4 status line only)
- artifacts/task_titles.json
- tickets/R4B-CRPA.md

DESIGN CONTRACTS (normative text: design doc sections 3-6):
- Units Ha, Bohr; `v(p) = 4 pi/|p|^2`; tensors in Ha in the core, eV only in writers via `dft_units`.
- chi0 weights: `s_k = (2 or 1) w_k / Omega`, `w_k = 1/N_k`; weighted form of design 4.1; time-reversal-symmetric full mesh checked (as R2).
- k and q: Gamma-centred full mesh, q over the same mesh with weight 1/N_q, `k + q = k' + G0` as in `Transitions::new`; response sphere q+G (default) or G mode with first-zone image (ADR 0055 item 2); `E_cut^chi <= 4 E_cut`.
- Tensor ordering `U_{ij,kl} = <<conj(w_i) w_j | W | conj(w_k) w_l>>` (design 5.2); Kanamori U = U_{ii,ii}, U' = U_{ii,jj}, J = U_{ij,ji}.
- Static U is the omega = 0 node exactly; U(i w) on the R2 grid.
- Determinism: frequencies split over threads, each sequential; np = 1 bit-identical to threads; tree reduction fixed association.
- Hot loop: no allocation, logging or I/O inside the transition loop (`docs/performance/README.md`); no speed target (D10), costs ledgered.

PRE-REGISTERED GATES (internal; external gates in R4C-ORACLE):
- R2/R3 regression: `crates/dft-response/tests/oracles.rs`, `acfdt.rs` and engine `response_r2.rs`, `response_r3.rs` bit-identical after `add_weighted`.
- Limits (design section 6): U == V with chi0_r = 0 (1e-14 rel.); empty target equals full RPA via independent eps~^-1 (1e-10 rel.); weighted == band on isolated manifolds (1e-12 rel.); Loewner `V >= U_r >= U_full` (min eigenvalue >= -1e-12 of max); tensor Hermiticity and pair-swap symmetry 1e-12; `M^0_ij(0) = delta_ij` 1e-10.
- Gauge: chi0_r invariant under random `U(k) Q(k)` (1e-12 rel.); tensor covariant under a k-independent unitary rotation (1e-10 rel.).
- Fractional occupations: folded weighted sum equals the unfolded complex-frequency ordered-pair sum (1e-12 rel.) on a synthetic model.
- Guard: a synthetic entangled metal under `weighted` rejects; the isolated-target metal fixture runs.
- q = 0: mini-zone direction integral of `r(q^)` against an independent 3D cubature of `1/q^2` over the cell (1e-6 rel.) for cubic, fcc, hexagonal, skewed meshes.
- Frequency: U(i w) non-decreasing in w and below V; 12 -> 24 grid points change UU by less than 0.1 meV (recorded on the generality set).
- MPI: np 1 bit-identical, 2/3/4 within 1e-12 rel. (engine tests); dev08 np 2/4/8 within 1e-12.
- `scripts/check.sh` PASS, `test_no_hardcoded_units.py` PASS, `scripts/check_lean.sh` PASS (dev08), full gate on dev08 via `gate/<name>`.

RISKS:
- Cost: chi0_r for every q of the full mesh (no symmetry in slice 1). SrVO3 with V semicore, 4x4x4, N_G about 600, about 200 bands: roughly 1 to 2 h on 8 ranks static (pair FFTs dominate); 6x6x6 several hours; symmetry (slice 3) cuts this by the star size.
- q = 0 term dominates the bare V at small meshes (order 1 eV head at 6x6x6 for SrVO3); the O(1/N_q) remainder must be shown by a mesh series before any oracle comparison.
- Weighted cRPA in entangled metals is ill-posed at the Fermi surface (guard rejects by design); users may expect Ni to run in slice 1. It does not; disentangled + metallic response come later.
- Matching Wannier functions across codes is a percent-level source of difference (R4C handles by spread matching).
- Memory: N_w N_G^2 chi0 accumulators plus N_G x N_orb^2 M (small); unchanged order from R3.

EFFORT: slice 1 5 to 7 implementer days plus 1 day review and dev08 gate; slice 2 about 5 days; slice 3 own estimate.

RULES:
- Follow AGENTS.md, ownership.toml (no new crate dependencies), dft-units, output-format policy, Lean policy (theorem-to-Rust map, never claim a proof without `check_lean.sh`).
- Never read or copy RESPACK/Wannier90/QE/ABINIT/VASP source; foreign layouts from public documentation only.
- Tests over about 10 s debug are `#[ignore]` with their release command; heavy runs on dev08 via the master session.
- Leave changes uncommitted; report per `docs/schemas/report.schema.json`.
