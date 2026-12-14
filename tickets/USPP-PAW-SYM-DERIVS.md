TASK_ID: USPP-PAW-SYM-DERIVS
STATUS: implemented and gated on EC2 2026-12-13 (lane B of the USPP/PAW lanes started by claude-main; owner authorized USPP/PAW function development). Committed on branch `claude-main/uspp-paw-sym-derivs` only (not pushed); the orchestrator reviews and opens the Draft PR.
SPEC: `docs/roadmap/uspp-paw-symmetry-spec.md` sections 4, 7, 8 item 2, 9, 10 and 11 (this ticket); ADR `docs/decisions/0067-uspp-paw.md`.

GOAL: Forces and frozen-Miller stress of ultrasoft (USPP) and PAW runs with crystal symmetry on the reduced k mesh, for the nonmagnetic (unpolarized), fixed-occupation, single-density-grid scope only, and the user-facing `symmetry.mode = "auto"` path for that scope. Lift the #224 force/stress guard only there, once the pre-registered gates pass.

SCOPE:
1. `dft-engine`:
   - `forces::validate`: the #224 guard accepts a symmetry list for an augmented state only when it is an unpolarized fixed-occupation k-driver state (`ElectronicState::Fixed`) on a single density grid; collinear spin, Fermi-Dirac and the dual grid stay rejected by name.
   - `forces::symmetrized_occupancy`: the derivative pass replaces the irreducible-k occupancy `rho_ij` by its Wigner-D group average (the becsum the SCF used) before `D^PAW`, the augmentation force and the augmentation stress use it. Per-k nonlocal-plus-overlap records stay irreducible and are symmetrized with the assembled force (atom map plus rotation) and stress.
   - `stress::frozen_pass`: for an augmented state with symmetry the antisymmetric-part check runs on the group average of the raw tensor (the full-star tensor); every other state is unchanged.
   - `refscf::uspp`: `install_symmetry` and the new `derivative_symmetrizer` share one builder (same operations, same test controls); behaviour of the SCF path unchanged.
   - `forces::augmented_occupancy` (doc-hidden): the derivative becsum, for the becsum gate.
2. `dft-cli`: `Config::validate_uspp_scope` accepts `symmetry.mode = "auto"` with USPP/PAW and rejects by name: collinear spin, Fermi-Dirac occupations, a dual density grid, relaxation, the Pulay cutoff scan. DFT+U and the other sections stay rejected as before.
3. Tests: `dft-engine/tests/uspp_paw_symmetry_derivatives_real.rs` (real-file gates, `#[ignore]`), `dft-cli/tests/uspp_paw_symmetry_cli_real.rs` (CLI end to end, `#[ignore]`), `uspp_cli.rs::augmented_symmetry_scope_is_named`, and the guard test renamed to `augmented_forces_and_stress_reject_symmetry_outside_the_validated_scope`.

OUT OF SCOPE (kept rejected by name): collinear spin and magnetic groups, Fermi-Dirac occupations with symmetry, the dual density grid with symmetry, relaxation with symmetry (lane A owns warm starts), the Pulay cutoff scan with symmetry, the crystal density group for derivatives (rejected for every class), DFT+U, solvation, embedding, NSCF/bands/DOS (lane C).

OWNED_FILES:
- crates/dft-engine/src/forces.rs
- crates/dft-engine/src/stress.rs
- crates/dft-engine/src/refscf/uspp.rs
- crates/dft-engine/tests/uspp_paw_derivatives.rs (guard test only)
- crates/dft-engine/tests/uspp_paw_symmetry_derivatives_real.rs (new)
- crates/dft-cli/src/config.rs (`validate_uspp_scope` only)
- crates/dft-cli/tests/uspp_cli.rs
- crates/dft-cli/tests/uspp_paw_symmetry_cli_real.rs (new)
- docs/roadmap/uspp-paw-symmetry-spec.md (section 11)
- tests/reference/uspp-paw/sym-derivs-2026-12-13/ (new)
- tickets/USPP-PAW-SYM-DERIVS.md

GATES (pre-registered, spec section 8 item 2 and section 4 item 4; never relaxed):
- Full mesh (symmetry off) against the reduced mesh (symmetry on, mesh group), both converged, same files, cutoffs, grid, bands, threshold, verification and start: `|dE| <= 1e-10` Ha, becsum atom by atom `<= 1e-10`, `max |dF| <= 1e-6` Ha/Bohr, `max |dsigma| <= 1e-8` Ha/Bohr^3. Cases, USPP (GBRV) and PAW (PSlibrary): distorted Si, strained Si, strained and distorted MgO, the 8-atom C3 MgO.
- Negative controls on C3 MgO: transposed D and identity atom map (SCF and derivative pass under the control) must exceed the force gate (1e-6 Ha/Bohr) or the stress gate (1e-8 Ha/Bohr^3).
- Central FD of the symmetry-on energy (distorted Si, USPP and PAW): one force component `<= 1e-6` Ha/Bohr (h = 1e-3 Bohr), one strain component `<= 1e-7` Ha/Bohr^3 (h = 5e-4, frozen Miller set): the S4a/S4b FD classes.
- MPI parity across ranks for one case if the EC2 box can build `--features mpi`, otherwise recorded as a limit.
- Symmetry off and NC unchanged (code paths untouched when the symmetry list is empty or no augmented species is present).
- `cargo fmt --all -- --check`, `cargo clippy --release -p dft-engine -p dft-cli --all-targets -- -D warnings`.

SCF THRESHOLD (a convergence setting of the harness, not a gate): 1e-13 Ry for Si, 1e-20 Ry with up to 1000 iterations for both MgO cells (distorted MgO was 1e-19 Ry until the PR #257 Davidson change moved its PAW becsum difference to 2.0e-10 at 1e-19; spec 11.3); at 1e-13 the full-mesh MgO becsum is not group-symmetric to 1e-10 (spec 11.3).

RESULTS: all gates pass (spec section 11.3); controls detected on C3 MgO; FD within the S4a/S4b classes; CLI end to end passes for USPP and PAW; MPI (Open MPI 4.1.2, 1 and 2 ranks, pools off/on/auto) agrees to 1e-12 relative, not bit-identical across rank counts. Details: spec section 11 and `tests/reference/uspp-paw/sym-derivs-2026-12-13/README.md`.
