TASK_ID: USPP-PAW-RELAX-WARM
STATUS: implemented and validated 2026-12-13 (lane A of the USPP/PAW function lanes, branch `claude-main/uspp-paw-relax-warm`, base origin/main `b6df0274`); gates below; awaiting review.
DESIGN: ADR `docs/decisions/0067-uspp-paw.md` decisions 9/10 (S4 relaxation, S5 staging) and its USPP-RELAX-WARM amendment; `docs/roadmap/uspp-paw-design.md`.
EVIDENCE: `tests/reference/uspp-paw/relax-warm-2026-12-13/`.

GOAL: an opt-in warm start of fixed-cell and variable-cell relaxation for ultrasoft (USPP) and PAW runs. Default off: every augmented step keeps the cold atomic start, bit for bit.

SWITCH (decision): an explicit `[relax]` key, `augmented_warm_start = false`, not a `switches.rs` TABLE entry. Reasons: it is a per-run workflow choice of the user (like `warm_start` and `start_extrapolation`), it belongs in the input record and the input schema, and it must be checked against the other relax keys before any SCF; the TABLE switches are environment A/B toggles of performance defaults, outside the input record. The field is not serialized when false, so default `results.json` / `restart.json` bytes do not change. Rejected by name: with a norm-conserving-only run, with `warm_start = false`, with `start_extrapolation` (its density predictor would replace the rebuilt start).

SCOPE (what the warm start does):
1. Coefficients: the NC `KSeed` mapping is reused unchanged (same frozen Miller rows per k; `IonicSeed::in_cell` for cells, which needs the frozen segment). `KSeed::inject` was split into a non-mutating `owned_orbitals` (the same checks and messages) plus the assignment; the NC path is unchanged.
2. Geometry-dependent state: the seeded run builds its whole k start at the NEW geometry (`refstart::start_kpoints`): beta(k) projectors, q_ij and S, the dense-sphere Q_ij(G) tables, D^0 and the PAW one-centre data. Nothing of these is carried; the seed's density is not used either (its augmentation charge sits at the old positions and old Q(G) shapes).
3. `refscf::uspp::warm_start` (called by the k driver instead of `inject` for augmented runs): per k, `X' = X (X^H S X)^(-1/2)` with the new S (Loewdin; refused if the Gram matrix is not finite or has lambda_min <= 1e-8 lambda_max, or if the algebraic defect of C^H M C - I exceeds 1e-10); the soft band density of X' (fixed occupations, k weights), its becsum with the new projectors, n_aug with the new Q_ij(G) (through the dual-grid prolongation when active), n = ~n + n_aug, checked finite and equal to the electron count within 1e-8 N; PAW `rho_in = rho_out = becsum(X')`. Choice of rebuilding from the S-re-orthonormalized orbitals rather than from the mapped density: it is the only start in which density, becsum, PAW rho_ij and the orbitals are mutually consistent at the new geometry and the charge is exactly N (sum f w <x|S|x> = N); a mapped density would need the old becsum and Q tables to remove the stale augmentation and would still mix old soft density with new augmentation. D^eff = D^0 + int V_eff[n] Q + D^PAW[rho_in] is then rebuilt by the first map (`update_couplings`), as on a cold start.
4. Refusals and fallback: every refusal is a named error with the prefix `USPP/PAW warm start:` (k-point pools, crystal symmetry, incompatible seed = cell / strain reference / cutoff / grid incl. dual-grid change / k mesh / charge, orbital shape = band count or basis or non-finite values, failed S-orthonormalization, rebuilt density not finite or wrong charge). The state is changed only after every check passed. `baandi relax` catches exactly these errors (`uspp::is_warm_start_error`) and reruns the same geometry from the cold start; an `in_cell` failure of an augmented cell seed does the same. The reason is written to the frame's `start_fallback` and the provenance is `fresh`. Any other SCF error propagates unchanged.
5. Unchanged guards: DFT+U, symmetry (the warm start refuses a prepared group; USPP/PAW relax with symmetry stays rejected by `validate_uspp_scope`), NSCF, spin and Fermi-Dirac relaxation, the ionic evaluator (MD/phonon) Phase 1 scope, checkpoints of USPP runs.

SPIN / FERMI-DIRAC SCOPE NOTE (decision: not implemented, kept rejected by name): relaxation of any pseudopotential class is rejected for collinear spin and Fermi-Dirac occupations (`relax currently requires unpolarized fixed occupations`, `crates/dft-cli/src/relax.rs`), and the reference API refuses ionic seeds on the spin/FD driver for every class (`reference API: ionic seeds with electronic policy are unsupported`, `reference API: spin/FD ionic seeds are unsupported`). A USPP/PAW spin/FD warm start would need, first, the NC spin/FD warm start (per-channel orbitals, buffer bands with fractional occupations, a defined start for the occupations and the Fermi level, the per-channel becsum / PAW rho_ij^s), and the spin/FD relaxation driver itself; then the same gates as here per channel, plus moment continuity across steps (a warm start may select a different spin state than a cold one, so cold-vs-warm identity is only a valid gate on systems with one stable moment). None of these exist, so nothing here is justified to implement; this lane does not touch those guards.

OWNED_FILES (lane A):
- crates/dft-engine/src/refscf/uspp.rs (`warm_start`, `is_warm_start_error`, `WARM_START_PREFIX`)
- crates/dft-engine/src/refscf/delivered.rs (`KSeed::owned_orbitals`, `SeedMismatch`, test-only `seed_test_controls`)
- crates/dft-engine/src/refscf/k_driver.rs (the seeded-USPP guard only)
- crates/dft-engine/Cargo.toml (test-only feature `warm-start-test-controls`, enabled only by the self dev-dependency)
- crates/dft-engine/tests/uspp_paw_relax_warm.rs (new)
- crates/dft-cli/src/relax.rs (setting, validation, fallback), crates/dft-cli/src/schema.rs (annotation)
- crates/dft-cli/tests/uspp_paw_relax_warm_cli.rs (new)
- docs/reference/input-schema.json, docs/reference/input-keys.md (regenerated), docs/user/relaxation.md, docs/decisions/0067-uspp-paw.md (amendment)

GATES (fixed before measuring; none relaxed):
- G1 default-off identity: the cold path is unchanged; `baandi relax` default runs (USPP and PAW, ions and ions_cell; NC ions and ions_cell with the default NC warm start through the refactored `inject`) produce bit-identical relaxation and SCF records with the baseline binary of `b6df0274`.
- G2 cold vs warm on the SAME geometry path: per geometry |dE| <= 1e-10 Ha, max |dF| <= 1e-6 Ha/Bohr, variable cell max |d sigma| <= 1e-8 Ha/Bohr^3; both arms converge and pass the fixed-point verification.
- G3 bad seeds: non-finite, zero (S-dependent), wrong band count, other cell, other dense grid are refused by name; a perturbed seed converges to the cold answer within G2.
- G4 finite differences of warm-started energies against the forces of a warm-started state: 1e-6 Ha/Bohr synthetic, 1e-4 Ha/Bohr real datasets (USPP-S4a FD classes).
- G5 entry point: `baandi relax` with `[relax] augmented_warm_start = true`, USPP and PAW, ions and ions_cell: later steps are `warm_transfer` without fallback, first step bit-identical to the off arm; named rejections of the key.

RESULTS: see the evidence README (numbers copied there from the logs) and the summary below.

RESULTS_SUMMARY (2026-12-13, EC2 cores 4-7, release, tree b6df0274 + lane diff sha256 d32eacdf...; numbers from `tests/reference/uspp-paw/relax-warm-2026-12-13/README.md`):
- G1: default-off `baandi relax` records bit-identical to the `b6df0274` binary (USPP and PAW Si ions / ions_cell, NC ions / ions_cell); `restart.json` differs only in its build-identity hash.
- G2 real (SCF threshold 5e-15 Ha in both arms): worst abs dE 1.17e-12 Ha, max abs dF 7.91e-8 Ha/Bohr, max abs d sigma 2.00e-9 Ha/Bohr^3 over uspp-si, uspp-mgo, paw-si, paw-mgo (ions and cell, 2 warm geometries each). Synthetic: dE <= 3.1e-13 Ha, dF <= 3.5e-7 Ha/Bohr, d sigma <= 1.0e-9 Ha/Bohr^3.
- G3: all bad seeds refused by name, the perturbed seed converges within G2.
- G4: FD max abs diff 3.68e-8 Ha/Bohr real (gate 1e-4), 2.54e-7 synthetic (gate 1e-6).
- G5: CLI 5/5 (warm_transfer frames without fallback, frame 1 abs dE <= 3.6e-14 Ha, three named rejections).
- Previous failure uspp-mgo cell (dF 1.02e-6, d sigma 1.68e-8 at threshold 5e-13 Ha) was the SCF stopping error of the two arms: threshold scan 5e-13 / 5e-15 / 5e-17 Ha gave dF 1.02e-6 / 5.3e-8 / 1.3e-9 and d sigma 1.68e-8 / 2.0e-9 / 3.3e-10; the harness threshold was tightened for both arms, gates unchanged, no engine change.
- Previous failure of the CLI rejection test: its NC input used a dual grid, which an earlier NC guard rejects; the NC case now uses ecutrho = 4 ecutwfc (test-only fix, guards unchanged).
- Full CI-equivalent validation: see the evidence README.

LIMITS:
- Serial and distributed-row layouts only; k-point pools (`BAANDI_REFSCF_K_POOLS`) fall back to the cold start by name (MPI rank-count independence of the warm start was not measured in this lane).
- Crystal symmetry: refused by name (USPP/PAW relaxation with symmetry is itself rejected today; lane B).
- Not a performance claim: SCF iteration counts are observations from one run per arm on a shared host.
- `relax --resume` still restarts the first resumed step cold (the reference seed is not persisted), as for NC.
- SCF iteration counts: warm PAW (and to a lesser degree USPP) runs sometimes need more SCF iterations than cold ones (paw-si 31 vs 28, 42 vs 32), sometimes far fewer (paw-mgo 47 vs 82). Both arms go through the same non-monotone residual plateau of the joint density + rho_ij Broyden mixing (plain mixing); the warm start starts 10x lower but its error is more long-ranged. Not a correctness issue (all gates pass); a mixer change for every PAW run is out of scope.
- The real-dataset cold-vs-warm force/stress gates need a tight SCF threshold (5e-15 Ha) in both arms, because forces and stress are first order in the SCF residual.
