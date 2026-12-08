TASK_ID: USPP-S4
STATUS: design written 2026-11-30 (Issue #82, stage S0); starts after USPP-S3 is merged.
DESIGN: `docs/roadmap/uspp-paw-design.md` sections 8, 10, 11.4, 12; ADR `docs/decisions/0067-uspp-paw.md` decision 9.

GOAL: Deliver exact analytic forces and frozen-Miller stress for both USPP and PAW (including the generalized nonlocal + $\varepsilon$-weighted $S$-derivative Pulay term, reciprocal-space augmentation charge derivative $\int V_{\mathrm{eff}} \partial Q_{ij}$, and PAW one-centre $D_{ij}^{\mathrm{PAW}}$ coupling), release the derivative ledger rows and fixed-/variable-cell relaxation for USPP and PAW, prove Lean 4 item `L5`, validate against central finite differences and `dev08` QE 7.6 / ABINIT real forces and stress, and update the generated README validation block and all 5 translations.

SCOPE:
1. `dft-physics::uspp::derivatives` (new):
   - Generalized nonlocal + $\varepsilon$-weighted $S$-derivative force kernel: per-band $(D_{ij}^{\mathrm{eff},I,s} - \varepsilon_{n\mathbf{k}s} q_{ij}^I)$ contracted with $\langle \partial\beta_i^I / \partial\boldsymbol{\tau}_I | \psi_{n\mathbf{k}s} \rangle \langle \psi_{n\mathbf{k}s} | \beta_j^I \rangle$ (full symmetric `nc × nc` blocks, deterministic band/k/MPI-DERIV accumulation order).
   - Reciprocal-space augmentation force kernel: $-\Omega \sum_{\mathbf{G}\in\mathcal{B}_d} \mathbf{G} \sum_{ij,s} \rho_{ij}^{I,s} \operatorname{Im}[V_{\mathrm{eff},d}^{s*}(\mathbf{G}) Q_{ij}^I(\mathbf{G})]$.
   - Generalized nonlocal + $\varepsilon$-weighted $S$-derivative frozen-Miller stress kernel: reuses `projector_transform_slope` and `harmonic` gradient without cross-$l$ rejection, using per-band $(D_{ij}^{\mathrm{eff},I,s} - \varepsilon_{n\mathbf{k}s} q_{ij}^I)$.
   - Reciprocal-space augmentation frozen-Miller stress kernel: uses $d Q_{ij}^{I,L}/dG$ (from S1 `dft-upf::radial`) and $\nabla_{\mathbf{G}} Y_{LM}$ up to $L \le 6$ plus exact volume-scaling term.
2. `dft-engine`:
   - Wire USPP & PAW force terms into `forces.rs` (dense-grid local/core with total $n = \tilde{n} + n_{\mathrm{aug}}$, `uspp_nl_and_overlap`, `uspp_augmentation`; `ForceResult` adds `augmentation: Option<Vec<[f64; 3]>>`, `None` for NC).
   - Wire USPP & PAW frozen-Miller stress terms into `stress.rs` (and GD2 joint `forces_and_frozen_stress` pass).
   - Flip `uspp_overlap`, `uspp_augmentation`, and `paw_one_center` ledger entries to `force_available = stress_available = true` ONLY after all FD gates pass; never emit partial forces or stress.
   - Verify symmetry projection of forces and stress (`forces::symmetrize`, `stress::symmetrize`) and MPI-DERIV rank parity (`P = 1, 2, 4`).
3. `dft-cli`:
   - Lift force, stress, fixed-cell relaxation, and variable-cell relaxation rejections for USPP and PAW (keep unsupported S5 feature combinations fail-closed).
   - Emit additive `augmentation` force/stress breakdown in `results.json` only when USPP/PAW is active.
4. Lean 4 (`formal/BaandiMath/BaandiMath/UsppPaw.lean`): add and audit item `L5` ($\frac{d}{d\lambda}\langle\psi, H\psi\rangle = \langle\psi, H'\psi\rangle - \varepsilon\langle\psi, S'\psi\rangle$ and exact $(D^{\mathrm{eff}} - \varepsilon q)$ sign) under `scripts/check_lean.sh`, and complete the `L1`–`L5` map in `docs/research/extensible-dft/formal-verification-map.md`.
5. `dev08` QE 7.6 & ABINIT real force/stress runs on displaced/strained `Si`, `MgO`, `GaN`, `Fe` (USPP & PAW) + stored evidence under `tests/reference/uspp_paw/dev08-<date>/` (no UPFs committed).
6. Update README validation block via `scripts/make_readme_figures.py` (with threshold-derived verdicts and breach tests) and sync all 5 full translations (`ko`, `ja`, `zh`, `es`, `pt`), verified by `scripts/check_readme_translations.py` and `scripts/tests/test_readme_*.py`.

OWNED_FILES:
- crates/dft-physics/src/uspp/derivatives.rs (new)
- crates/dft-physics/src/uspp/mod.rs (module declaration only)
- crates/dft-physics/tests/uspp_paw_derivatives.rs (new)
- crates/dft-engine/src/forces.rs
- crates/dft-engine/src/stress.rs
- crates/dft-engine/src/refscf/api.rs (derivative wiring only)
- crates/dft-engine/tests/uspp_paw_derivatives.rs (new)
- crates/dft-cli/src/preflight.rs
- crates/dft-cli/src/run.rs
- crates/dft-cli/src/relax.rs
- crates/dft-cli/tests/uspp_paw_derivatives_cli.rs (new)
- formal/BaandiMath/BaandiMath/UsppPaw.lean (add L5)
- docs/research/extensible-dft/formal-verification-map.md (L5 row)
- scripts/make_readme_figures.py and scripts/tests/test_readme_figures.py
- README.md, README.ko.md, README.ja.md, README.zh.md, README.es.md, README.pt.md, docs/img/ (generated validation block & figure only)
- tests/reference/uspp_paw/README.md and tests/reference/uspp_paw/dev08-<date>/* (new; real runs only, no datasets)
- docs/decisions/0067-uspp-paw.md (S4 amendment & Accepted readiness)
- docs/validation/forces.md and docs/validation/stress.md (USPP/PAW scope lines)
- tickets/USPP-S4.md

CONTRACTS:
- Inactive USPP/PAW (`ForceResult.augmentation == None`): NC forces and stresses stay bit-identical (8-entry derivative ledger unchanged).
- Ledger-first safety: never return partial forces or stress; every active term must pass its term-isolated and full-SCF FD gate before release.
- Explicit sign and unit conversion (`Ry/Bohr -> Ha/Bohr`, `kbar -> Ha/Bohr^3`, tensile-positive Cauchy stress) verified before any QE/ABINIT comparison.

GATES (pre-registered, design 11.4):
- Term-isolated frozen-orbital FD for $\mathbf{F}^{\mathrm{nl+S}}$, $\mathbf{F}^{\mathrm{aug}}$, $\sigma^{\mathrm{nl+S}}$, $\sigma^{\mathrm{aug}}$: `<= 1e-8` relative with $h^2$ convergence.
- Full-SCF central FD forces: synthetic `<= 1e-6 Ha/Bohr`; real USPP & PAW displaced cells (`Si`, `MgO`, `GaN`, `Fe`, `Cu`, skewed cell) `<= 1e-4 Ha/Bohr` (uncertainty $\le 1/3$ cap). Net force (owner decision 2026-12-07, option A, replaces the earlier "`<= 1e-6 Ha/Bohr` on resolved grids"): the analytic net force must equal $-dE/d$(rigid translation of all atoms) within the FD error of that derivative; the absolute net force and its fall with `ecutrho` are recorded as information, not gated (egg-box is a grid-discretization property, not a force error).
- Term-isolated FD gates are judged on the Richardson-extrapolated value (owner decision 2026-12-07); the plain smallest-step error (about 4e-8 relative in S4a) is $h^2$ truncation and is accepted.
- Full-SCF frozen-Miller strain FD stress (diagonal + shear): synthetic `<= 1e-7 Ha/Bohr^3`; real USPP & PAW `<= 1e-5 Ha/Bohr^3`; antisymmetric part `<= 1e-10 Ha/Bohr^3`.
- Symmetry full-mesh vs reduced-mesh forces (`<= 1e-8 Ha/Bohr`) & stress (`<= 1e-9 Ha/Bohr^3`); MPI `P = 1, 2, 4` parity `<= 1e-12` rel.
- Lean 4: `scripts/check_lean.sh formal/BaandiMath` PASS (`L1`–`L5`, zero `sorry`, standard axioms only).
- `dev08` QE 7.6 real forces (`<= 1e-4 Ha/Bohr`) and stress (`<= 1e-5 Ha/Bohr^3`) on displaced/strained `Si`, `MgO`, `GaN`, `Fe` (USPP & PAW).
- `scripts/check_readme_translations.py` (5/5 ok), `test_readme_figures.py` + `test_readme_translations.py` PASS, `scripts/check.sh full` PASS, and `dev08` full gate PASS.

RISKS:
- Volume prefactor in $\sigma_{\alpha\beta}^{\mathrm{aug}}$ under frozen-Miller strain: pin immediately with term-isolated frozen-orbital strain FD (both isotropic and shear) before running full-SCF tests.
- Egg-box noise on coarse dense grids for hard 2p/3d augmentation charges: ensure `ecutrho >= 8 * ecutwfc` (or `10–12 * ecutwfc` on `O`/`Cu`) in real-material force FD gates and report net force explicitly.

ESTIMATE: 8 to 12 implementer days plus 1 to 2 days `dev08` QE/ABINIT derivative & full gate runs.

RULES:
- Do not read QE or ABINIT source code; run them only as black-box oracles on `dev08`.
- Never commit UPF/PAW dataset files; stay inside `OWNED_FILES`; no `Signed-off-by` on agent commits; PR only (owner merges).

PROGRESS (2026-12-07, stage S4a, claude-subagent for claude-main, branch `claude-main/uspp-paw-s4a-forces`):
- Done: USPP/PAW analytic forces (scope items 1 force kernels, 2 forces part, 3 forces part).
  - `dft-physics::uspp::derivatives`; `UsppAugmentation::potential_integral_gradients`.
  - Engine wiring with `ForceResult.augmentation`.
  - Ledger rows `uspp_overlap`, `uspp_augmentation` and `paw_one_center` are force_available (stress_available false).
  - The CLI releases forces; stress, `[relax]` and S5 combinations fail closed (stage S4b).
- Gates: see `docs/validation/forces.md` "USPP and PAW forces (USPP-S4a)" and `tests/reference/uspp-paw/s4a-forces-2026-12-07/`.
  - Term-isolated and synthetic FD pass.
  - Real-dataset FD: 12/12 within 1e-4 Ha/Bohr, max 6.1e-6.
  - MPI-DERIV force-pass parity is exact.
  - NC is bit-identical.
  - Net force: owner decision 2026-12-07 (option A). The gate is analytic net force = -dE/d(rigid translation) within FD error; PAW Fe 60/480 gives -dE/dy 4.25e-5 against net_y 4.41e-5 (pass). The absolute net force is information only (PAW Fe 4.4e-5, 3.1e-5, 1.2e-5 at ecutrho 8x, 12x, 16x).
- Evidence path: the ticket text names `tests/reference/uspp_paw/`; the existing hyphenated `tests/reference/uspp-paw/` directory was used instead.
- Files touched outside OWNED_FILES:
  - `crates/dft-physics/src/uspp/augmentation.rs` (gradient method);
  - `crates/dft-cli/src/config.rs` (scope messages);
  - `crates/dft-cli/src/schema.rs` and the generated `docs/reference/input-schema.json` and `input-keys.md` (one note);
  - the existing tests `crates/dft-engine/tests/uspp_scf.rs` and `paw_scf.rs`, and `crates/dft-cli/tests/uspp_cli.rs` and `paw_cli.rs` (updated to the new contract).
- Remaining:
  - S4b: stress kernels, frozen-Miller FD, relaxation.
  - S4c: QE 7.6 / ABINIT force and stress oracles.
  - Lean L5.
  - Symmetry (Wigner-D rho_ij).
  - README block (managing session).

PROGRESS (2026-12-07, stage S4b, claude-subagent for claude-main, branch `claude-main/uspp-paw-s4b-stress`, stacked on S4a / PR #201):
- Done: USPP/PAW analytic frozen-Miller stress (scope items 1 stress kernels, 2 stress part, 3 stress and relaxation part).
  - `dft-physics::uspp::derivatives`: strain records, `nonlocal_stress`, `augmentation_strain_integrals` and `augmentation_stress`.
  - Engine: the `augmentation` stress term and the dense sphere under the strain reference.
  - Ledger rows `uspp_overlap`, `uspp_augmentation` and `paw_one_center` are now stress_available.
  - CLI: stress and `[relax]` (ions and ions_cell; unpolarized fixed occupations as for NC) are released for USPP/PAW. Crystal symmetry and the S5 combinations stay fail-closed. NC dual-grid stress/relax stays rejected.
- Gates: `docs/validation/stress.md` "USPP and PAW stress (USPP-S4b)" and `tests/reference/uspp-paw/s4b-stress-2026-12-07/`.
- Files touched outside OWNED_FILES:
  - `crates/dft-engine/src/model/options.rs` (dense sphere under `strain_reference`; the dual-grid + strain-reference rejection is removed);
  - `crates/dft-engine/src/refscf/uspp.rs` (strain-reference rejection removed);
  - `crates/dft-cli/src/config.rs` (scope: stress/relax released for USPP/PAW; new `validate_nc_dual_grid_derivatives`);
  - `crates/dft-cli/src/relax/cell.rs` (variable-cell grid from the dense sphere on a dual grid);
  - `crates/dft-cli/src/schema.rs` and the generated `docs/reference/input-schema.json` and `input-keys.md` (one note);
  - the existing tests `crates/dft-engine/tests/uspp_scf.rs`, `paw_scf.rs`, `crates/dft-cli/tests/uspp_cli.rs` and `paw_cli.rs` (updated to the new contract).
- Remaining:
  - S4c: QE 7.6 / ABINIT force and stress oracles.
  - Lean L5.
  - Symmetry (Wigner-D rho_ij) and its full-vs-reduced-mesh gates.
  - Warm-start relaxation for augmented runs (each step starts fresh now).
  - Spin and Fermi-Dirac relaxation (engine stress supports them; relaxation is limited as for NC).
  - README block (managing session).

PROGRESS (2026-12-08, stage S4c, claude-subagent for claude-main, branch `claude-main/uspp-paw-s4c-oracles`, from origin/main `41a8cea4`):
- Done: scope item 5 (dev08 QE 7.6 / ABINIT force and stress oracles) and scope item 4 (Lean L5 and the L1-L5 map). No engine, CLI or tolerance change.
- QE 7.6 (dev08): displaced (`d`) and displaced + strained (`ds`) Si, MgO, GaN, Fe (collinear, Fermi-Dirac), GBRV USPP and PSL 1.0.0 PAW, PBE; 16 runs per code on identical conditions (UPF files, cell, positions, cutoffs, QE's FFT grids, bands, smearing, full k mesh with symmetry off, starting magnetization 0.4).
  - Conversions verified first: Ry -> Ha (printed vs XML, 2.5e-9), kbar vs Ry/Bohr^3, signs from central differences of QE's own energy (F = -dE/dR; sigma_QE = -(1/Omega) dE/deps, compared with -sigma_QE against BAANDI's tensile-positive sigma).
  - Forces: 16/16 within 1e-4 Ha/Bohr; largest 2.3e-5 (PAW Fe), which is BAANDI's egg-box net force (QE returns zero-sum forces); with BAANDI's mean force removed, at most 1.1e-6.
  - Stress: 16/16 within 1e-5 Ha/Bohr^3; largest 1.3e-7 (PAW GaN `ds`).
  - Fe: same ferromagnetic state (moments within 7.2e-5 mu_B); no symmetry-broken QE state.
  - PBE PAW energies carry the known QE one-centre offset (5.7e-4 to 3.4e-3 Ha per cell, geometry-independent to 1e-6); no effect on forces or stress at this resolution.
- ABINIT 10.8.3 is installed on dev08 but rejects both GBRV USPP (UPF v1) and PSL PAW (UPF v2) files at the pseudopotential read; no ABINIT number (nothing installed or substituted).
- Lean L5: `generalized_hellmann_feynman`, `uspp_force_kernel` (+ `hasDerivAt_innerC_form`, `hasDerivAt_projector_operator`, `projector_derivative_form`) in `formal/BaandiMath/BaandiMath/UsppPaw.lean`; map rows in `docs/research/extensible-dft/formal-verification-map.md` section 1.10. `bash scripts/check_lean.sh` on dev08: exit code 0, `LEAN_CHECK_PASS`, 132 axiom entries (standard axioms only), toolchain leanprover/lean4:v4.36.0.
- Evidence: `tests/reference/uspp-paw/s4c-oracles-2026-12-08/` (hyphenated directory, as for S4a/S4b). Docs: `docs/validation/forces.md` and `docs/validation/stress.md` ("... against QE 7.6 (USPP-S4c)"), ADR 0067 S4c amendment.
- Files touched outside OWNED_FILES: none (the evidence directory uses the existing `uspp-paw` spelling).
- Remaining: crystal symmetry for USPP/PAW (Wigner-D rho_ij) and its full- vs reduced-mesh gates; warm-start relaxation of augmented runs; README validation block and translations (managing session); ADR 0067 Accepted status (owner).
