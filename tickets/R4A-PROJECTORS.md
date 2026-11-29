TASK_ID: R4A-PROJECTORS
STATUS: design approved for implementation after orchestrator review (written 2026-11-29, task R4-DESIGN).
IMPLEMENTATION (slice 1, 2026-11-29, Claude subagent, uncommitted in worktree branch r4a-slice1): scope items 1-7 implemented; local gates pass (numbers in `tests/reference/response/r4/README.md`, ADR 0059 amendment, ADR 0060 amendment). Open: item 8 (dev08 oracle runs) and the dev08 full gate; CLI Fermi-Dirac inputs still stop at the shared `Context` guard in `crates/dft-cli/src/bands.rs` (not owned). Builds on RPA-R4A-ATOMIC-PROJECTION (ADR 0059) and RPA-R4B-WANNIER90 (ADR 0060), both implemented and Proposed.
DESIGN: `docs/roadmap/crpa-r4-design.md` sections 1-3, 7, 8, 10; plan `docs/roadmap/rpa-crpa-plan.md` stage R4.

GOAL: Turn the existing localized-subspace code (atomic projection with Loewdin orthonormalization, Wannier90 gauge import) into the single, validated, cRPA-ready subspace: one typed handoff for every method, spreads and centers for the Loewdin functions, metallic and collinear-spin ground states, a consistency check on imported gauges, gauge-invariance tests, real-space Wannier functions for inspection, and the pending dev08 oracle runs of R4a/R4b. SCDM is an optional slice 2; an own MLWF minimizer stays out (decision D2) unless a measured need appears.

ALREADY PROVIDED (do not rewrite):
- `dft_response::subspace::{project_k, KProjection, raw_overlap_all_bands, projected_populations, wigner_seitz_points, build_real_space_hamiltonian, RealSpaceHamiltonian}`.
- `dft_response::wannier::{find_bvector_shells, mesh_neighbors, bloch_overlap, evaluate_spreads, project_with_gauge}`.
- `dft_engine::response::subspace::{resolve_trial_orbitals, build_trial_matrix_at_k, select_window_bands, subspace_with}`, `dft_engine::response::wannier::{wannier_export_with, subspace_from_wannier_with}`.
- CLI `baandi subspace`, `baandi wannier-export`, `subspace.json` with `projector_fingerprint`, `subspace_hr.dat`.

SCOPE (slice 1):
1. Handoff type `dft_response::subspace::CorrelatedSubspace`: mesh, k list (mesh and basis coordinates), per spin channel and k the window band indices, the semi-unitary gauge `U_s(k)` (|W| x N_orb), weights `p_s,mk` over ALL solved bands (zero outside the window), occupations used, orbital table (labels, atom, l, m or "wannier i"), centers (Bohr), and a caller-supplied fingerprint string. Built by both `atomic-projection` and `wannier90` paths; constructor validates `U^H U = I` (1e-12 Loewdin, 1e-8 imported), `sum_m p_mk = N_orb` (1e-12), periodic-gauge mesh consistency.
2. Spreads and centers for any gauge: the atomic-projection path computes Marzari-Vanderbilt spreads (Omega_I, Omega_tilde, Omega, per-orbital spreads, centers) with automatic B1 shells via `bloch_overlap` + `evaluate_spreads`; reported in `subspace.json` and `subspace_populations.csv` (Bohr^2 and Angstrom^2 through `dft_units`).
3. Metals: when the ground state carries Fermi-Dirac occupations, the subspace driver re-solves the Fermi level on the NSCF mesh with the SCF smearing (`dft_physics::occupations::FermiDirac`), uses it as the window reference (`reference = "fermi"`, recorded), and computes populations with fractional occupations. Insulators keep the VBM reference bit for bit. Non-monotone smearing rejects.
4. Collinear spin: two densities -> one projection per channel (same orbitals and window rule, independent gauges), per-channel populations and moments. Removes the "deferred to R5b" reject. Spin-unpolarized output unchanged bit for bit.
5. Gauge-import consistency: `wannier-export` records, per k, the SHA-256 of the IEEE bits of the window coefficient block and of `A(k)`; `subspace_from_wannier` recomputes `A(k)` from its own NSCF and requires `max |A_now - A_exported| <= 1e-10` (relative to max |A|) at every k, else rejects ("imported gauge does not match these Bloch vectors; re-export"). The fingerprint of the resulting subspace includes the export hashes.
6. Real-space Wannier functions (`dft_response::wfgrid`): `w_i0(r)` on the BvK supercell grid restricted to a box (home cell plus a margin in cells, default 1), via the Bloch sum of section 3 of the design; checks: norm over the full BvK supercell = 1 (1e-10, small meshes), centers equal the spread-functional centers within the finite-difference error (reported), `M^0_ij(G=0) = delta_ij` (1e-10). CLI writer: XSF (`subspace_wf_<i>.xsf`, real and imaginary parts, Angstrom) per the public XSF specification, opt-in (`[subspace] write_functions = true`); independent Python reader test.
7. Gauge-invariance tests (internal oracles):
   - Loewdin covariance: random Bloch phases and random unitary rotations inside degenerate band sets leave `w_i(r)`, `H(R)`, `p_mk` and spreads unchanged (1e-10);
   - Omega_I and `p_mk` invariant under `U(k) -> U(k) Q(k)` with random unitary Q(k) (1e-12); Omega_tilde changes (asserted non-invariant);
   - Wannier interpolation reproduces the window eigenvalues on the mesh (isolated) to 1e-12 Ha and the interpolated bands of the R4a test set converge with the mesh (recorded).
8. dev08 oracle runs pending from R4a/R4b (`tests/reference/response/r4/README.md`): QE 7.6 `projwfc.x` Loewdin populations; Wannier90 3.x on BAANDI exports versus on QE `pw2wannier90.x` exports; cases SrVO3 t2g (metal, new), Si sp3, diamond C, wurtzite AlN.

SCOPE (slice 2, optional, separate run): SCDM gauge (`[subspace] method = "scdm"`, Damle-Lin-Ying 2015 isolated; Damle-Lin 2018 entangled with a complementary-error-function weight of mu and sigma recorded), column-pivoted QR from faer at a Gamma-centred real-space grid of the density-matrix columns; outputs through the same handoff. Gate: on isolated manifolds SCDM spreads within 10 % of MLWF (Wannier90) and `p_mk` identical to the Loewdin ones (projector of an isolated manifold is unique, 1e-10).

OWNED_FILES:
- crates/dft-response/src/lib.rs
- crates/dft-response/src/subspace.rs
- crates/dft-response/src/wannier.rs
- crates/dft-response/src/wfgrid.rs
- crates/dft-response/src/scdm.rs (slice 2)
- crates/dft-response/tests/subspace.rs
- crates/dft-response/tests/wannier.rs
- crates/dft-response/tests/subspace_gauge.rs
- crates/dft-response/AGENTS.md
- crates/dft-engine/src/response.rs (module declarations only)
- crates/dft-engine/src/response/subspace.rs
- crates/dft-engine/src/response/wannier.rs
- crates/dft-engine/tests/response_r4a.rs
- crates/dft-engine/tests/response_r4b.rs
- crates/dft-engine/tests/response_r4_metal_spin.rs
- crates/dft-cli/src/config.rs
- crates/dft-cli/src/subspace.rs
- crates/dft-cli/src/wannier.rs
- crates/dft-cli/tests/subspace_r4a.rs
- crates/dft-cli/tests/wannier_r4b.rs
- scripts/tests/test_xsf_reader.py
- docs/decisions/0059-subspace-atomic-projection.md (amendment section)
- docs/decisions/0060-wannier90-file-interface.md (amendment section)
- tests/reference/response/r4/README.md
- docs/roadmap/rpa-crpa-plan.md (R4 status line only)
- artifacts/task_titles.json
- tickets/R4A-PROJECTORS.md

DESIGN CONTRACTS:
- Units: Ha, Bohr in core types; eV, Angstrom only in writers through `dft_units`.
- Bloch states cell-normalized (`docs/physics-conventions.md`); Wannier functions normalized over the BvK supercell: `w_iR(r) = (1/N_k) sum_k exp(-i k.R) sum_m U_mi(k) psi_mk(r)`.
- k mesh: Gamma-centred full mesh, mesh coordinates [0,1)^3, basis Bloch vectors wrapped to [-1/2,1/2)^3 (as `nscf`, ADR 0054/0055); periodic gauge `U(k + G0) = U(k)`.
- Weights `p_mk = sum_i |U_mi(k)|^2`, zero outside the window, in [0,1], sum N_orb.
- Real-harmonic order and names: ADR 0059 item 1, unchanged.
- Window reference: VBM (insulator) or Fermi level (Fermi-Dirac metal), recorded as `reference_kind`.
- Determinism: np = 1 bit-identical to the serial path; dense NSCF bits rank-independent (ADR 0052).

PRE-REGISTERED GATES:
- Orthonormality `max |U^H U - I| <= 1e-12` (Loewdin), `<= 1e-8` (imported).
- Weight sum rule 1e-12; `M^0_ij(G=0) = delta_ij` 1e-10; supercell norm 1e-10.
- Gauge invariances of scope item 7 at the stated tolerances.
- Gauge-import mismatch (rotated degenerate pair, changed solver bits) rejects in a test.
- Metal: SrVO3-like synthetic metal fixture: populations sum to the electron count in the window to 1e-10; insulator outputs bit-identical to before.
- Spin: a spin-unpolarized density split into two equal channels gives identical per-channel gauges and populations (1e-14).
- Rank counts 1/2/3 (engine tests): np = 1 bit-identical, others within 1e-12.
- dev08 (R4 README gates, unchanged): populations vs `projwfc.x` within 1e-3 e; `.amn/.mmn` |M| within 1e-5; final Wannier90 spreads within 1 %; `hr.dat` and interpolated bands within 1 meV in the frozen window.
- `scripts/check.sh` PASS; `python3 -I scripts/tests/test_no_hardcoded_units.py` PASS; full gate on dev08 via `gate/<name>` branch.

RISKS:
- Metallic SrVO3 needs a converged Fermi-Dirac SCF with V semicore: cutoff and band cost; window choice near band edges (O 2p / t2g / e_g separations) must be checked per k (the run rejects when |W(k)| < N_orb).
- Degenerate eigenvectors from Chebyshev differ between rank counts; the import check will reject such reuse by design (use dense or re-export).
- Projection onto PSWFC of semicore-rich UPFs: the default channel rule (highest occupation, valence over semicore) must be stated in every record.
- XSF of complex functions: two data blocks; size limits on large meshes (box margin bounded).

EFFORT: slice 1 about 2 to 3 implementer days plus half a day review; dev08 oracle runs about half a day of wall (QE + Wannier90 already approved under D3). Slice 2 about 2 days.

RULES:
- Follow AGENTS.md, ownership.toml (no new crate dependencies), dft-units (no conversion literals), output-format policy (independent reader tests).
- Never read or copy Wannier90/QE/RESPACK/ABINIT source; formats from public documentation only.
- Tests over about 10 s in debug are `#[ignore]` with their release command.
- Leave changes uncommitted in the task worktree; report per `docs/schemas/report.schema.json`.
