TASK_ID: USPP-S3
STATUS: design written 2026-11-30 (Issue #82, stage S0); starts after USPP-S2 is merged.
DESIGN: `docs/roadmap/uspp-paw-design.md` sections 7.3–7.5, 9–10, 11.3, 12; ADR `docs/decisions/0067-uspp-paw.md` decisions 8 & 10–12.

GOAL: Deliver full PAW SCF (LDA and PBE, unpolarized and collinear spin, fixed and Fermi–Dirac occupations, crystal symmetry with Wigner-$D^l(R)$ symmetrization of $\rho_{ij}^{I,s}$, serial and MPI) layered cleanly on top of S2's USPP machinery: atomic-sphere radial×Lebedev one-centre Hartree and XC ($E_1^I - \tilde{E}_1^I$), exact one-centre potentials $D_{ij}^{\mathrm{PAW},I,s}$, `EnergyAudit.paw`, joint Broyden mixing of $(n(\mathbf{G}), \rho_{ij}^I)$, Lean 4 item `L4`, independent Python radial oracle, and `dev08` QE 7.6 PAW + ABINIT 10.8.3 PAW real-run validation.

SCOPE:
1. `dft-physics::paw` (new isolated module, zero new crate deps):
   - `lebedev.rs`: embedded exact Lebedev spherical quadrature grids (orders 110, 194 [default], 302; switchable via `BAANDI_PAW_LEBEDEV`), verified for exactness on all $Y_{LM}$ products up to degree 23 (`<= 1e-14`).
   - `hartree.rs`: exact multipole 1D radial Poisson solver on `RadialMesh` for $L \le 2 l_{\max} \le 6$, computing $E_H^1 - \tilde{E}_H^1$ (including compensation multipoles) and exact $D_{ij}^{H,I}$.
   - `xc.rs`: radial×Lebedev one-centre LDA (PZ81/PW92) and PBE (radial finite difference on logarithmic `RadialMesh` + exact analytic angular spherical gradients $\frac{1}{r}\nabla_\Omega Y_{LM}$) calling BAANDI's existing `xc::lda_pz`, `pbe_pw92`, and `xcx::Functional::eval` (both `Spin::Unpolarized` and `Spin::Polarized`), computing $E_{\mathrm{xc}}^1 - \tilde{E}_{\mathrm{xc}}^1$ and exact chain-rule $D_{ij}^{\mathrm{xc},I,s}$.
   - `one_center.rs`: combines Hartree + XC + `core_energy_ha`, returns `PawOneCenterResult { energy_hartree_ha, energy_xc_ha, core_energy_ha, total_ha, d_paw_per_spin, bregman_remainder_ha }`.
   - `symmetrize.rs`: real-harmonic Wigner-$D^l(R_c)$ rotation matrices ($l \le 3$, shared with or cross-tested against ADR 0066 `hubbard::rotation`) and per-atom $\rho_{ij}^{I,s}$ group averaging + TR `Re`.
2. `dft-engine`:
   - Extend `EnergyAudit` with `pub paw: Option<PawEnergyLedger>` (`None` for NC and USPP; bit-identical `total_hartree()` when `None`), plus exact PAW band-form / Harris–Foulkes double-counting and Bregman remainder accounting.
   - Add collinear spin support to `refscf::uspp` (`electronic_map`) for both USPP and PAW (`rho_{ij}^{I,s}`, per-spin $D_{ij}^{\mathrm{eff},I,s}$, spin-dependent $V_{\mathrm{eff}}^s$, site-resolved starting magnetization compatibility).
   - Add joint Broyden mixing block for $\rho_{ij}^{I,s}$ in `refscf::{broyden, metric}` (replicated, counted once on rank 0, positive metric weight; `BAANDI_PAW_MIX_MODE=lagged` A/B switch) and post-convergence $\rho_{ij}^I$ verification check.
   - Enable crystal symmetry + TR for USPP and PAW (`symmetry.rs` calling $\rho_{ij}^{I,s}$ symmetrization before $n_{\mathrm{aug}}$ and PAW one-centre evaluation).
   - Append conditional `paw_one_center` row (`force_available = stress_available = false`) to `forces::derivative_ledger`.
3. `dft-cli`:
   - Lift preflight rejections for PAW SCF, USPP/PAW collinear spin, and USPP/PAW crystal symmetry; keep forces, stress, relaxation, checkpoints, DFT+U, solvation, GC-DFT, embedding, mixed-basis, and post-SCF response fail-closed until S4/S5.
   - Emit additive `paw` energy/telemetry summary in `results.json` only when PAW is active.
4. Independent Python radial oracle `scripts/oracles/paw_one_center.py` (no BAANDI import) + self-tests.
5. Lean 4 (`formal/BaandiMath/BaandiMath/UsppPaw.lean`): add and audit item `L4` under `scripts/check_lean.sh`, and update `docs/research/extensible-dft/formal-verification-map.md`.
6. `dev08` QE 7.6 PAW & ABINIT 10.8.3 PAW real runs (`Si`, `MgO`, `GaN`, `Al`, `Cu`, `Fe` FM, `SrVO3`, `NiO` AFM-II, skewed cell, slab; PSlibrary PAW & PseudoDojo-PAW; dataset SHA-256 recorded).

OWNED_FILES:
- crates/dft-physics/src/lib.rs (module declaration only)
- crates/dft-physics/src/paw/mod.rs (new)
- crates/dft-physics/src/paw/lebedev.rs (new)
- crates/dft-physics/src/paw/hartree.rs (new)
- crates/dft-physics/src/paw/xc.rs (new)
- crates/dft-physics/src/paw/one_center.rs (new)
- crates/dft-physics/src/paw/symmetrize.rs (new)
- crates/dft-physics/tests/paw_one_center.rs (new)
- crates/dft-engine/src/energy.rs
- crates/dft-engine/src/forces.rs (paw_one_center ledger entry only)
- crates/dft-engine/src/refscf/uspp.rs
- crates/dft-engine/src/refscf/paw.rs (new)
- crates/dft-engine/src/refscf/electronic.rs
- crates/dft-engine/src/refscf/electronic_map.rs
- crates/dft-engine/src/refscf/k_map.rs
- crates/dft-engine/src/refscf/broyden.rs (PAW occupancy block only)
- crates/dft-engine/src/refscf/metric.rs (PAW occupancy weight only)
- crates/dft-engine/src/refscf/symmetry.rs
- crates/dft-engine/tests/paw_scf.rs (new)
- crates/dft-cli/src/preflight.rs
- crates/dft-cli/src/run.rs
- crates/dft-cli/tests/paw_cli.rs (new)
- formal/BaandiMath/BaandiMath/UsppPaw.lean (add L4)
- docs/research/extensible-dft/formal-verification-map.md (L4 row)
- scripts/oracles/paw_one_center.py (new)
- scripts/tests/test_paw_one_center_oracle.py (new)
- tests/reference/paw/README.md and tests/reference/paw/dev08-<date>/* (new; real runs only, no datasets)
- docs/decisions/0067-uspp-paw.md (S3 amendment)
- tickets/USPP-S3.md

CONTRACTS:
- NC (`EnergyAudit.paw == None`, `uspp_paw == None`) and USPP (`EnergyAudit.paw == None`) paths stay bit-identical to S2.
- Zero new crate dependencies (`Cargo.toml` and `ownership.toml` untouched).
- PAW one-centre PBE radial+angular derivatives must pass central FD against $\Delta E_{\mathrm{PAW}}$ before any real-material run.
- Forces, stress, and relaxation remain fail-closed through the derivative ledger until S4.

GATES (pre-registered, design 11.3):
- Independent Python oracle `scripts/oracles/paw_one_center.py`: $E_H^1 - \tilde{E}_H^1$, $E_{\mathrm{xc}}^1 - \tilde{E}_{\mathrm{xc}}^1$ (LDA & PBE, unpolarized & spin), and $D_{ij}^{\mathrm{PAW},I,s}$ agree to `<= 1e-11 Ha`.
- One-centre central FD $\partial \Delta E_{\mathrm{PAW}}^I / \partial \rho_{ij}^{I,s}$ vs $D_{ij}^{\mathrm{PAW},I,s}$: `<= 1e-10 Ha` (LDA & PBE, unpolarized & spin).
- Lebedev convergence (110 vs 194 vs 302 points): `< 1e-9 Ha` on nonspherical $d$/$f$ test densities.
- USPP limit ($\phi^{\mathrm{AE}} = \tilde{\phi}^{\mathrm{PS}}$, $n_{c,1} = \tilde{n}_{c,1}$): `<= 1e-13 Ha` vs S2 USPP.
- Crystal symmetry full-mesh vs reduced-mesh (cubic, hexagonal, skewed, AFM): `|dE| <= 1e-10 Ha`, `max|rho_full - rho_sym| <= 1e-9`.
- Lean 4: `scripts/check_lean.sh formal/BaandiMath` PASS (`L1`–`L4`).
- `dev08` QE 7.6 PAW real runs (`Si`, `MgO`, `GaN`, `Al`, `Cu`, `Fe` FM, `SrVO3`, `NiO` AFM-II, skewed cell, slab): total energy `<= 1e-5 Ha/atom` (EOS differences `<= 1e-6 Ha/atom`), aligned eigenvalues `<= 1e-5 Ha`, magnetic moments `<= 1e-3 mu_B`; ABINIT 10.8.3 PAW EOS cross-check: lattice constant `<= 0.05%`, bulk modulus `<= 1%`.
- `scripts/check.sh full` PASS + `dev08` full gate PASS.

RISKS:
- Exact UPF v2 PAW `PP_DIJ` static core-valence & `core_energy` offset convention varies subtly across generators (PSlibrary vs PseudoDojo): verify on `Si` and `MgO` against QE 7.6 immediately after the radial oracle passes, following the failure-tracing order of design §12.
- Logarithmic radial-mesh numerical differentiation near $r \to 0$ for PBE one-centre XC: use high-order stencil on the uniform index grid $x_i$ ($r(x_i)$, $\partial_r f = \frac{1}{r'(x_i)}\partial_x f$) and verify against central FD of $E_{\mathrm{xc}}^1$!

ESTIMATE: 12 to 16 implementer days plus 2 days `dev08` QE 7.6 / ABINIT PAW & full gate runs.

RULES:
- Do not read QE or ABINIT source code; run them only as black-box oracles on `dev08`.
- Never commit UPF/PAW dataset files; stay inside `OWNED_FILES`; no `Signed-off-by` on agent commits; PR only (owner merges).

PROGRESS (2026-12-01, branch `orch/paw-s3-onecentre`, claude-subagent; Mac checks only):
- One-centre module `dft_physics::paw` (`lebedev.rs`, `hartree.rs`, `xc.rs`, `one_center.rs`, `mod.rs` with radial operators and `PawSphere::from_upf`), independent of the S2 SCF wiring. `symmetrize.rs`, `EnergyAudit.paw`, mixing, CLI and Lean L4 are not part of this change.
- Gates measured on synthetic analytic data (`crates/dft-physics/tests/paw_one_center.rs`): Lebedev 110/194/302 exact on all monomials up to degree (<= 1e-14, moment residual 2.8e-15); radial Poisson vs analytic Gaussian multipoles L = 0..6: max|v| 9.1e-11, max|E| 7.8e-12; D_ij vs Richardson central FD (LDA-PZ, LDA-PW, PBE; unpolarized and collinear): rel <= 4.1e-10, abs <= 4.5e-12 Ha; independent oracle `scripts/oracles/paw_one_center.py` (Hartree + PW92, unpolarized and collinear): energies <= 1.2e-11 Ha, D <= 1.0e-11 Ha; USPP limit 0 exactly; octahedral rotations exact to 2.5e-15; generic rotation Hartree 1.6e-15.
- FAILING pre-registered gate (not loosened, test ignored with reason): Lebedev convergence < 1e-9 Ha on synthetic s/p/d/f densities: |194 - 302| = 1.1e-5 Ha (LDA), 3.6e-5 Ha (PBE); vs a converged 48x96 product rule, 302 is off by 5.5e-8 Ha. Default order is an open decision; dev08 measures real datasets with `real_upf_lebedev_convergence`.

PROGRESS (2026-12-01, branch `orch/paw-s3-scf`, claude-subagent; built and tested on the H200 server only):
- First working PAW SCF (slice S3-SCF) on top of the S2c ultrasoft machinery and the one-centre module:
  `dft_engine::refscf::paw` (`PawState`: per-atom `PawOneCenter` from `PawSphere::from_upf`, Lebedev
  302 default, atomic start `rho_ij` from `PP_OCCUPATIONS` spread over m; `D^PAW[rho_in]` added to
  `D^eff` in `uspp::update_couplings`; ledger at `rho_out` in `uspp::finish_map`);
  `EnergyAudit.paw: Option<PawEnergyLedger>` (`None` for NC and USPP; `total_hartree()` adds
  `Delta E[rho_out]`; band form subtracts `sum D^PAW[rho_in] rho_out`; Harris-Foulkes adds
  `Delta E[rho_in] - sum D^PAW[rho_in] rho_in`; Bregman remainder in the bound). The dataset
  `core_energy` is reported (`core_energy_ha`, `total_with_core_energy_ha` in results.json) and is NOT
  in the total (to be confirmed against QE 7.6 on dev08).
- Mixing (owner decision 4): joint Broyden block of the independent entries of `rho_ij^{I,s}` on both
  reference k drivers (`k_driver` fixed occupations, `electronic` FD/spin), metric weight 2 x the
  atom's largest all-electron one-centre Hartree self-curvature `K_(ii,ii) = 2 E_H^AE[e_ii]` (Ry) per
  squared Frobenius entry, rank 0 only; `BAANDI_PAW_MIX_MODE=lagged` (registered switch
  `PAW_MIX_MODE`, docs/reference regenerated); verification map runs at `(n_out, rho_out)` and reports
  `max ||rho_out(verify) - rho_out(stop)||_F`.
- Collinear spin for USPP and PAW on the electronic driver: per-channel `D^eff,s` from `V_eff^s`
  (+ `D^PAW,s`), per-channel becsum and `n_aug^s`; the generalized k operators are shared by the
  channels (`uspp::select_channel`). LDA-PZ + spin is rejected by the existing driver rule.
  Site-resolved starting magnetization is no longer rejected for USPP/PAW (start density only; the PAW
  `rho_ij` start is split evenly).
- Still fail closed: crystal symmetry (Wigner-D symmetrization of `rho_ij` NOT implemented in this
  slice), forces/stress/relaxation (`paw_one_center` derivative-ledger row, force coverage review of
  `EnergyAudit.paw`), checkpoints, DFT+U, solvation, embedding, mixed basis, NSCF, strict oracle, RMM,
  grand canonical, real-Gamma driver.
- Gates measured on synthetic PAW datasets (`crates/dft-engine/tests/paw_scf.rs`, 8/8 pass;
  `crates/dft-cli/tests/paw_cli.rs`, 2/2 pass):
  - USPP limit (`Q_ij^L = phi phi - phi~ phi~` for every L, `n_c = n~_c`): one-centre `Delta E = 0`,
    `max|D^PAW| = 1.3e-16 Ha`; SCF against the same file read as USPP (skewed cell, k list, 1e-13 Ry
    stop): `|dE| = 3.4e-14 Ha` (lagged), `3.7e-14 Ha` (joint) <= 1e-13.
  - joint vs lagged (skewed, k list): `|dE| = 7.1e-14 Ha` (<= 1e-9), `max|d rho_ij| = 1.2e-8`.
  - one-centre `D^PAW` vs Richardson central FD at the converged occupancy: PW92 and PBE, unpolarized
    and collinear, `<= 3.4e-13 Ha` (<= 1e-10). LDA-PZ (diagnostic only): 8.3e-7 Ha, because PZ81 is not
    differentiable at `r_s = 1` (formula switch), which the converged densities cross.
  - whole-SCF Hellmann-Feynman in `D^0` (central FD of tight SCF energies vs `sum rho_ij + rho_ji`):
    4.4e-8 (D0(0,1), sum rho = 0.536) and 6.0e-10 (D0(2,2)); test bound 1e-7 (set in this slice, not
    pre-registered).
  - charge `|Q - N| <= 1.1e-14 e`, `max|X^H S X - I| <= 2.9e-15`, `|E_bf - E| <= 7.1e-15`, `|E_HF - E| <=
    2.3e-9` at the standard stop on fcc, skewed and slab cells, Gamma and k list.
  - spin: 4 up / 4 down (LDA-PW) vs unpolarized `|dE| = 3.6e-14 Ha`, moment 0; FD fixed moment 2
    (LDA-PW, PBE; USPP spin too): channel charges exact to 3e-13, `|E_bf - E| <= 8.9e-16`.
  - ranks 2/3 and k pools vs serial: rel `<= 4.9e-16` (fixed), `3.2e-15` (spin FD, ranks 2); threads 1
    vs 2 bitwise (energy and density).
- NOT done in this slice: Wigner-D symmetrization (symmetry stays rejected), independent Python radial
  oracle for PBE / spin beyond the one-centre slice, real-dataset runs (dev08), Lean L4 build (written,
  unbuilt; dev08 runs `scripts/check_lean.sh`).
- dev08 request list: see `tests/reference/paw/README.md`.
