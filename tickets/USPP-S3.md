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

DIAGNOSIS (2026-12-01, claude-subagent; dev08 #136 gate fail, Si PSL 1.0.0 PAW vs QE 7.6: BAANDI - QE = +1.28e-3 Ha/cell). Gates unchanged.
- Dataset: `Si.pbe-n-kjpaw_psl.1.0.0.UPF` downloaded on H200 only (`$D/pslib`, never committed), sha256
  `8f630aad...1d39e` = the QE record. Mesh 1141 points; BAANDI sphere 837 points (r = 2.2500 = iraug;
  q_support 819, ae_ps_support 817); AE and PS cores coincide beyond point 793 (r = 1.298); AE core charge
  10.00000000 e (PP_AE_NLCC is n_c, no 4 pi r^2), PS core 2.6047 e.
- BAANDI Si Gamma (QE grids 45^3/32^3, 45/360 Ry, PBE, 1e-12 Ry): E = -46.0991973328 Ha, QE -46.1004775881,
  diff +1.280e-3 Ha (22 maps joint, 20 lagged; QE 12). One-centre at the converged rho_ij (cell sums, Ha):
  H AE 3.48113432, H PS 3.46889261, xc AE -41.08322287, xc PS -5.48074354; Delta H = 0.0122417103, Delta xc =
  -35.6024793336. QE's printed "-> PAW ..." lines are Hartree (their sum, -35.59147 Ha, equals the one-centre
  total -71.18294902 Ry): Delta H(QE) = 0.01222356, Delta xc(QE) = -35.60369798, so BAANDI - QE = +1.8e-5 (H),
  +1.219e-3 (xc). QE's absolute AE and PS terms are each larger in magnitude (H +0.0789, xc AE -0.0362, xc PS
  -0.0350): consistent with QE integrating to a slightly larger radius (common shift), which cancels in Delta.
- Hypotheses tested on the converged BAANDI rho_ij (`real_si_paw_one_center_decomposition`, ignored test,
  `BAANDI_PAW_SI_UPF`); change of Delta xc:
  (a) sphere end: any end between 837 points and r = 12 Bohr (sweep of 10 single points past 2.25 and r =
      2.5, 3, 4, 5, 6, 8, 10, 12): 0 to 1e-10 Ha (AE and PS shift identically; Delta H moves <= 6e-6). The full
      100 Bohr mesh is unusable (unbound partial waves overflow). REJECTED.
  (b) compensation charge out of the PS XC density: +6.1e-2 Ha. REJECTED (wrong magnitude; QE's Delta H
      agrees to 1.8e-5, so QE includes n^).
  (c) core conventions: no PS core in the PS term: -3.75 Ha; AE core charge exact (10 e) with the n_c
      convention. REJECTED.
  (d) radial quadrature / 7-point derivative: dx doubled (every second point) +4.4e-8 Ha. REJECTED.
  (e) angular: Lebedev 110 / 194 vs 302: +2.7e-8 / +4.3e-9; Gauss products 3x6 .. 48x96: -5.1e-5 .. -7e-10.
      REJECTED.
  (f) negative-density screening: the spherical PS one-centre density (valence + n^ + n~_c) is >= 0.044
      everywhere in the sphere. REJECTED.
- Conclusion so far: the BAANDI one-centre evaluation is converged in radius, radial and angular
  discretization to <= 5e-8 Ha and Delta xc does not depend on the sphere end; no variant moves Delta xc by
  ~1.2e-3. Because the two codes' states differ (each code's own minimum), the per-term split is not a
  same-state comparison; the decisive next measurement is the one-centre energy of both codes at ONE rho_ij:
  dev08 to check whether QE 7.6 stores the PAW becsum in `<prefix>.save` (charge-density file) for
  `paw-si-gamma`; if so, BAANDI evaluates Delta H and Delta xc at QE's rho_ij (the ignored test takes it
  directly). Not fixed: no evidence-identified cause yet.
- Iteration count: lagged 20 maps vs joint 22 (QE 12), so the occupancy metric weight is not the main cause;
  the gap is in the density mixing itself (BAANDI beta 0.7 Broyden vs QE beta 0.5); not changed.
- Driver routing (dev08 Fe): free-moment collinear FD PBE runs with a USPP/PAW dataset or a dual density
  grid no longer take the G4D strict-oracle fallback (`driver_select::l1`); CLI test
  `free_moment_collinear_fd_pbe_paw_runs_on_the_reference_driver` (driver "reference", converged).
- SAME-STATE COMPARISON (QE 7.6 rho_ij from dev08 PR #137, `paw.txt`, mapped to BAANDI real harmonics: m
  order p (z, x, y) -> (m = 0, +1, -1), d (z2, xz, yz, x2-y2, xy) -> (0, +1, -1, +2, -2); signs chosen as the
  closest match to BAANDI's converged rho over all 256 combinations: p_x and p_z... see test output
  `[1, -1, 1, -1, 1, 1, 1, 1]` (p offsets 0..2, d offsets 0..4); ||rho_QE - rho_BAANDI||_F = 6.0e-2, max 1.3e-2):
  BAANDI one-centre at rho_QE, both atoms (Ha): Delta H = 0.0122235589 vs QE 0.01222356 (diff -1.1e-9: the
  Hartree part and the channel mapping agree); Delta xc = -35.6023986483 vs QE -35.60369798 (diff +1.299e-3).
  So the +1.28e-3 Ha total offset is the one-centre XC evaluation at equal occupancies, not the SCF state.
  QE's absolute AE and PS Hartree terms both exceed BAANDI's by 0.0761540 (equal to 1e-9: a common outer
  region, QE integrates past r = 2.25); its XC terms exceed by -0.0353977 (AE) and -0.0340984 (PS): after the
  common shift QE's AE XC carries the extra -1.3e-3. BAANDI's own evaluation is converged (radial dx doubling
  4e-8, angular <= 3e-8, radius-independent). Not fixed: the evidence shows a difference, not which side is
  wrong; next step is an independent PBE one-centre oracle (no BAANDI import, published formulas) on this
  dataset at rho_QE to adjudicate.
- INDEPENDENT ORACLE (`scripts/oracles/paw_one_center_gga.py`: stdlib Python, no BAANDI import, own UPF
  reader, Gauss-Legendre x uniform-phi 16x32 grid, own real harmonics and analytic tangential gradients,
  Gaunt by quadrature, 7-point Lagrange radial derivative in the index coordinate, Simpson in the index,
  published PW92 and PBE) at rho_QE, Si, 837 points, both atoms (Ha):
  PBE (A = 0.0310907): AE -41.0840676634, PS -5.4816689996, Delta -35.6023986638
    vs BAANDI AE -41.0840675072, PS -5.4816688589, Delta -35.6023986483 (diff 1.6e-8 in Delta, 1.6e-7 AE);
    vs QE Delta -35.60369798 (oracle - QE = +1.299e-3).
  PBE with PW92 A = 0.031091: Delta -35.6024044943 (-5.8e-6 vs 0.0310907).
  Split (A = 0.0310907): LDA -33.7232550785, radial gradient -1.8791057722, tangential gradient -3.78e-5.
  r < 0.2 Bohr: AE -19.2879222965, PS -0.1020313726 (PBE); AE -17.9654638325 (LDA).
  LDA-PW92 control: oracle (A = 0.0310907) Delta -33.7232550785, BAANDI LdaPw Delta -33.7232616447 (6.6e-6;
  BAANDI's LDA-PW uses the PW92 A = 0.031091 of the library's LDA correlation).
  VERDICT: the independent oracle reproduces BAANDI's one-centre PBE XC at QE's occupancies to 1.6e-8 Ha and
  disagrees with QE's printed value by 1.30e-3 Ha. No published-formula variant tested (PW92 A, tangential
  gradient omitted, sphere end, n^ in/out, cores, radial and angular resolution) reproduces QE's value. BAANDI
  is not changed; the remaining offset is attributed to QE's one-centre XC evaluation (its AE term, which
  holds the core cusp, -19.3 Ha below r = 0.2 Bohr) and is reported as a gate finding for the owner.
- Fe PAW spin stall (dev08 fd5abac0, "spin mixing has no feasible common step"): PSL 1.0.0 Fe PAW on H200
  (sha256 a8c4ca19... = #132). Cause: the spin mixer's feasibility fraction was measured on the bare channel
  densities, which on augmented runs (smooth + compensation) are not pointwise positive; the minority proposal
  is -0.08..-0.19 at 1-9 points, the input minimum shrinks x0.1 per map (1.05e-2 -> 1.3e-11) and the fraction
  collapses (0.56 -> 2.7e-10). The spin XC argument (channel + half partial core) stays >= 1.44e-2 there.
  Fix (5e4b98f1): on USPP/PAW runs feasibility is measured on channel + half partial core (NC unchanged).
  Fe Gamma (dev08 input): converged in 32 maps, moment 3.9999988 mu_B (QE 4.00), F = -164.9291412 Ha vs QE
  -164.9303588 (+1.22e-3, the GGA one-centre offset). Fe k 3x3x3 (explicit list): converged in 13 maps,
  F = -164.6332297 Ha, moment 2.872 mu_B (no QE record at 3^3).
- Owner review of the two test changes (3049dcff, H200):
  PZ81: |v_xc - Richardson FD of n eps_xc| <= 9.7e-12 Ha over r_s 0.2..8 away from r_s = 1; eps_c jumps by
  -3.21e-5 Ha and v_c by -2.78e-5 Ha across r_s = 1 (formula switch). The synthetic gate density has 1213 (AE)
  / 3007 (PS) of 116400 points with r_s in [0.9, 1.1] and LDA-PZ passes the unchanged gate there (abs 2.1e-12,
  rel 1.4e-10); the converged Si-like synthetic density has 124060 (AE) / 92894 (PS) of 135296 points in that
  window and LDA-PZ gives 8.3e-7 (PW92/PBE <= 3.4e-13 on the same state).
  Sharp set (original amplitude 0.3, AE core alpha 6), now a test: at ecutrho 12 Ha both fail closed in the
  PLANE-WAVE XC audit (limit set: start, minimum -6.24e-2 at grid point 570, screened 1.80 e; PAW set, FD:
  map, minimum -4.09e-3 at grid point 906, screened 4.36e-3 e; budget 1e-4 x 8 e); at 48 Ha the limit set
  still fails (-5.32e-3, 1.09e-2 e) and the PAW set converges; at 120 Ha both converge: resolution of the
  sharp core / compensation charges, not a defect.


## Acceptance change (owner decision 2026-12-02, option A)
PBE PAW: QE total-energy gate replaced by one-centre vs independent oracle (<= 1e-6 Ha), QE eigenvalues and moments, and LDA PAW total energy vs QE (<= 1e-5 Ha/atom); PBE total-energy differences to QE stay recorded. Evidence: ADR 0067 section "Owner decision 2026-12-02". Two test changes (LDA-PZ excluded only from the converged-state FD gate; softened synthetic dataset with the sharp one kept as a fail-closed test) accepted by the owner on 2026-12-02.
