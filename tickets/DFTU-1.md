TASK_ID: DFTU-1
STATUS: implemented 2026-11-30 on orch/dftu-impl (PR, needs gate; see ADR 0066 implementation amendment for the parts left out); design written 2026-11-30 (task DFTU-DESIGN); implementation waits for the owner's review of ADR 0066 (Proposed).
DESIGN: `docs/roadmap/dftu-design.md` sections 1-7, 9, 11.1, 12; ADR `docs/decisions/0066-dft-plus-u.md`.

GOAL: First DFT+U slice: Dudarev `U_eff` functional with `ortho-atomic` (default) and `atomic` projectors built from UPF `PP_CHI`, occupation matrices recomputed from the orbitals of every SCF map, Hubbard energy and potential, the Hubbard operator in `H|psi>`, joint density/occupation mixing, energy and free-energy accounting, symmetrization, site-resolved starting magnetization, `[hubbard]` input, outputs and level-1 tests. Unpolarized and collinear, fixed and Fermi-Dirac occupations, k points and Gamma (complex path), symmetry. NO forces or stress (requests reject through the derivative ledger).

SCOPE:
1. `dft_physics::hubbard::projectors`: AO columns per k (ADR 0059 section 1 arithmetic; cross-test bit-equal to `dft_engine::response::subspace::build_trial_matrix_at_k`), full AO set and Hubbard subset, `ortho-atomic` (Hermitian EVD of `O(k)`, singular guard 1e-10, orthonormality gate 1e-12) and `atomic`; projector fingerprint payload; capability errors for missing/ambiguous channels and `|int chi^2 - 1| > 1e-6`.
2. `dft_physics::hubbard::{occupations, energy, potential}`: `n` (design 4.1) with the deterministic order of 4.2, Hermitization and diagnostics (4.3), `E_U`, `V`, `R_U`, per-site and per-spin records; unpolarized convention `n^up = n^down = n/2`.
3. `dft_physics::hubbard::rotation` and symmetrization: real-harmonic `D^l(R_c)` by exact product quadrature, group average with atom permutation, TR `Re` (design 4.4).
4. `dft_physics::hubbard::operator::HubbardOperator`: packed columns per k block, complex Hermitian couplings, `apply_into` (caller scratch), block path (two GEMMs), `expectation_values`; projector interface `project`/`expand` with metric `M = I` (Track A seam). The `NonlocalOperator` type is NOT modified.
5. `dft_engine::refscf::hubbard` (shared state: cached columns per k block, `n_in`, `V`, start matrices, mixer block, energy terms) and integration in the reference spin/Fermi-Dirac driver `electronic` / `electronic_map` (scalar FD, collinear fixed and FD; unpolarized insulators as collinear with zero total moment): map `(rho_in, n_in) -> (rho_out, n_out)`; joint mixing (metric block weight `|U_eff|` in Ry, U_eff < 0 rejected, counted once across ranks; switch `BAANDI_HUBBARD_MIX_WEIGHT`) and `mixing = "lagged"` A/B mode; stop rule on the joint norm; two separate verification checks reported with their utilization: per site and spin `||Delta n^{Is}||_F <= tau_n` (1e-5 strict, 1e-4 standard) and the aggregate energy budget `sum mult (|U_eff|/2) ||Delta n||_F^2 <= eps_class/2`; kept-HX disabled while active (reported); the fixed-occupation unpolarized k driver `k_map` and the real-Gamma driver reject with a named message (native `k_map` support deferred to a later ticket, design 6.6).
6. Energy: `EnergyAudit.hubbard: Option<HubbardEnergyLedger>`, band form, Harris-Foulkes, `|R_U|` in `functional_difference_bound`, `total_hartree`; verification energy (ADR 0044) and fixed-point verification (ADR 0043) include `E_U`; free energy `F = E - TS` unchanged otherwise.
7. Derivative ledger: active `hubbard` entry with `force_available = stress_available = false`; force, stress and relax requests reject with the ledger message.
8. Site-resolved starting magnetization: `[spin] starting_magnetization = { label = mu }` (`mu in [-1, 1]`), atomic start density per channel; structure-file `magmom` mapped when consistent per label; absent = bit-identical to today.
9. CLI: `[hubbard]` (`form`, `projector`, `mixing`, `[[hubbard.site]]` with `species`, `shell` | `l` + `channel`, `u_ev` | `u_ha` | `u_source`, `j_ev` | `j_ha`), validation and rejections (design 2 and 7); `u_source` from `crpa.json` with the fingerprint rule of design 9.2; model record and state block in `results.json`; `hubbard_occupations.csv`; progress stream fields; `docs/cli.md` section; example input without UPF.
10. Rejections: NSCF/bands/DOS/subspace/dielectric/RPA/cRPA commands with `[hubbard]`, checkpoint restore of a Hubbard run, `form = "liechtenstein"`, noncollinear, unsupported datasets.
11. Independent oracle script `scripts/oracles/hubbard_matrix.py` (numpy, no BAANDI import) and its self-test.

OWNED_FILES:
- crates/dft-physics/src/hubbard/mod.rs (new)
- crates/dft-physics/src/hubbard/projectors.rs (new)
- crates/dft-physics/src/hubbard/occupations.rs (new)
- crates/dft-physics/src/hubbard/energy.rs (new)
- crates/dft-physics/src/hubbard/operator.rs (new)
- crates/dft-physics/src/hubbard/rotation.rs (new)
- crates/dft-physics/src/lib.rs (module declaration only)
- crates/dft-physics/tests/hubbard.rs (new)
- crates/dft-engine/src/refscf/hubbard.rs (new)
- crates/dft-engine/src/refscf/mod.rs (module declaration only)
- crates/dft-engine/src/refscf/k_map.rs
- crates/dft-engine/src/refscf/k_driver.rs
- crates/dft-engine/src/refscf/electronic.rs
- crates/dft-engine/src/refscf/electronic_map.rs
- crates/dft-engine/src/refscf/broyden.rs (Hubbard block only)
- crates/dft-engine/src/refscf/metric.rs (Hubbard block only)
- crates/dft-engine/src/refscf/kept_hx.rs and crates/dft-engine/src/refscf/k_kept.rs (disable flag and report only)
- crates/dft-engine/src/refscf/checkpoint.rs (reject restore of Hubbard runs only)
- crates/dft-engine/src/refscf/driver.rs (reject active Hubbard on the real-Gamma path only)
- crates/dft-engine/src/refscf/api.rs (Hubbard model in the request, outputs in the delivery)
- crates/dft-engine/src/energy.rs
- crates/dft-engine/src/forces.rs and crates/dft-engine/src/stress.rs (ledger entry only)
- crates/dft-engine/src/refstart.rs (site-resolved magnetization start only)
- crates/dft-engine/src/model/spin.rs, crates/dft-engine/src/model/options.rs (Hubbard model and starting magnetization fields)
- crates/dft-engine/tests/hubbard_scf.rs (new)
- crates/dft-cli/src/config.rs
- crates/dft-cli/src/hubbard_out.rs (new)
- crates/dft-cli/src/finite_run.rs, crates/dft-cli/src/spin_run.rs, crates/dft-cli/src/run.rs, crates/dft-cli/src/driver_select.rs, crates/dft-cli/src/task.rs (Hubbard wiring, records and rejections only)
- crates/dft-cli/src/structure_input.rs (magmom mapping only)
- crates/dft-cli/src/lib.rs (module declaration only)
- crates/dft-cli/tests/hubbard.rs (new)
- crates/dft-cli/tests/all/symmetry.rs (remove `[hubbard]` from the rejected list, keep the others)
- crates/dft-cli/tests/read_hubbard_outputs.py (new, independent reader)
- scripts/oracles/hubbard_matrix.py (new)
- scripts/tests/test_hubbard_oracle.py (new)
- examples/nio_afm_dftu.toml (new)
- docs/cli.md (`[hubbard]` and `starting_magnetization` sections)
- docs/decisions/0066-dft-plus-u.md (implementation amendment)
- docs/roadmap/dftu-design.md (status line)
- tests/reference/hubbard/README.md (new; level-1 numbers)
- artifacts/task_titles.json
- tickets/DFTU-1.md

CONTRACTS:
- No `[hubbard]` or all `U_eff = 0`: no Hubbard operator, no mixer block, energy/density/eigenvalues/iteration count bit-identical to the run without it.
- Core crates stay free of I/O, serde and logging; writers only in dft-cli (ADR 0017); Hartree internally.
- No allocation in `apply_into`/block apply; no logging in hot loops.
- Accumulation orders of design 4.2; small dense algebra single-threaded and replicated.
- Every out-of-scope combination rejects with the key named; never a silent fallback.
- Default numerical choices switchable by environment variable (adoption rule).

GATES (pre-registered, design 11.1): items 1-16 with their numbers; in particular U = 0 bit identity; matrix oracle <= 1e-12 Ha; invariance <= 1e-12; E_U central FD <= 1e-10 Ha; orbital FD h^2 trend and best <= 1e-9 rel.; operator Hermiticity <= 1e-13 rel.; ortho-atomic orthonormality <= 1e-12 and n eigenvalues in [-1e-12, 1 + 1e-12]; gauge <= 1e-12; unpolarized vs zero-moment collinear <= 1e-10 Ha; full vs reduced mesh E <= 1e-10 Ha, n <= 1e-9; dE/dU_eff vs FD <= 1e-6; R_U identity <= 1e-14 rel.; threads bit-identical, np 2/4 <= 1e-12 rel. (one map; converged n bounded by the last-map occupation step, see design 4.2); `scripts/check.sh` PASS (slow tests `#[ignore]` with release commands); dev08 full gate through the master session (`gate/<name>` branch).

RISKS:
- Joint mixing weight may need tuning; decide only on the generality set (design 12), keep `lagged` for A/B.
- Orbital-ordering branches (FeO, CoO) from isotropic starts; record eigenvalue fingerprints, do not tune the start to one material.
- PP_CHI availability and labels differ between dataset families; check with the parser before choosing oracle files.
- Symmetrization sign conventions: rely on the full-mesh gate, not on derivation.
- Touches the two reference maps: keep the Hubbard code in `refscf::hubbard` and the map edits small.

ESTIMATE: 7 to 10 implementer days (Codex or Claude subagent) plus orchestrator review; dev08 gate about 2 hours.

RULES:
- Do not read QE or any other DFT+U source; methods from the cited papers only.
- Stay inside OWNED_FILES; leave changes uncommitted (sandbox) and report per `docs/schemas/report.schema.json` with real exit codes and numbers.
- No UPF files committed; real-material runs only on dev08 through the master session.

Owner review (2026-11-30, PR #54): `U_eff < 0` rejects in slice 1; every convergence/tolerance quantity uses `|U_eff,I|`; the post-convergence checks are separate per-site occupation tolerances (`tau_n`, U-independent) and a total Hubbard energy error budget (`sum (|U|/2)||dn||^2 <= eps_class/2`), both reported (design 6.3-6.4). Tests: a two-site case with very different U where one site's residual is large must fail the per-site check even when the budget passes.
