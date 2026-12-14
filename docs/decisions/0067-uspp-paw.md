# ADR 0067: Ultrasoft (USPP) and Projector Augmented Wave (PAW) Pseudopotential Architecture (U12)

- **Status**: **Proposed** 2026-11-30 (Issue #82, stage S0 design; no Rust code in this change). Accepted only after owner review of the open questions below and after stages S1–S4 pass their pre-registered internal, Lean 4, and `dev08` QE 7.6 / ABINIT real-run gates.
- **Scope**: `dft-upf` (native augmented UPF v2 parser, $L \le 6$ radial transforms, Gaunt tables), `dft-basis` (parameterized `ecutrho` density basis and smooth/dense grid descriptors), `dft-solvers` (isolated generalized `H c = eps S c` Davidson seam), `dft-physics` (USPP overlap/augmentation operators, PAW one-centre radial/Lebedev solver, generalized forces & stress), `dft-engine` (dual-grid `StartState`, generalized `refscf` maps, `EnergyAudit.paw`, derivative ledger, `PseudoIdentity`), `dft-cli` (`[basis] ecutrho_ry`, `smooth_fft_grid`, preflight, additive outputs), and `formal/BaandiMath/BaandiMath/UsppPaw.lean` (Lean items `L1`–`L5`).
- **Relates to**: normative design [`docs/roadmap/uspp-paw-design.md`](../roadmap/uspp-paw-design.md); staged plan [`docs/roadmap/uspp-paw-plan.md`](../roadmap/uspp-paw-plan.md); scope decision U12 (`AGENTS.md`, PR #63); `docs/physics-conventions.md`; `docs/upf-support.md`; ADR 0017 (coupling & CLI-only writers); ADR 0031–0033 (spin, occupations, grid roles & derivative ledger); ADR 0043/0044 (verification); ADR 0047 (single production reference driver); ADR 0050 (symmetry & TR); ADR 0061–0066 (solvation, GC-DFT, cRPA, QM/MM, PW+AO mixed-basis, DFT+U); and `PAW-MEASURE` (Issue #62, PR #79).

## Context

Owner decision U12 (`AGENTS.md`, 2026-11-30) establishes that BAANDI will support all three pseudopotential classes supported by Quantum ESPRESSO: norm-conserving (NC, present), ultrasoft (USPP, Vanderbilt 1990), and projector augmented wave (PAW, Blöchl 1994; Kresse & Joubert 1999). USPP is implemented first (stages S1–S2) to build and validate the shared generalized-eigenproblem and augmentation machinery; PAW adds the one-centre atomic-sphere layer on top (stage S3), followed by full forces and stress (stage S4), feature extensions (stage S5), and speed optimization (stage S6).

A codebase audit on `main` (`d84b637d`) identified six structural boundaries that this ADR resolves without touching pure-NC hot paths:

1. `dft-upf` wraps the vendored `upf = "0.1"` crate, which models only NC fields (`PP_BETA.1..3`) and lacks `PP_AUGMENTATION` and `PP_PAW` structures; `parser.rs` hard-rejects `is_ultrasoft`, `is_paw`, `pseudo_type != "NC"`, and `l > 3`.
2. `dft-upf::radial` caps `spherical_bessel`, `real_spherical_harmonic`, and `projector_transform*` at `l <= 3`, whereas augmentation charges require $L \le 2 l_{\max}$ (up to $L = 6$ for $f$-projectors) and real-harmonic Gaunt coefficients.
3. `PlaneWaveBasis::density_basis`, `refstart.rs`, `refscf/*`, `forces.rs`, and `stress.rs` hardcode `ecutrho = 4 * ecutwfc` and a single FFT grid, although `DensityPlan::with_fft` (`refscf/density.rs`), `Metric`, and `Broyden` already distinguish `smooth` vs `dense` G-vectors.
4. `NonlocalOperator`, `DistributedRealHamiltonian`, and `DistributedComplexHamiltonian` assume immutable $(l,m)$-diagonal $D_{ij}$ and $S = I$, while `KeptHx` assumes fixed $D_{ij}$ between SCF steps.
5. `ref_davidson` and `ref_davidson_complex` already solve a generalized reduced eigenproblem $H_r c = \theta S_r c$ via bordered Cholesky, but compute $S_r = V^\dagger V$, residuals $H x - \varepsilon x$, and Euclidean norm guards assuming $S = I$.
6. `dft-physics` has no radial+angular (Lebedev) one-centre Hartree/XC layer, though `xcx`, `lda_pz`, and `pbe_pw92` already operate on flat slices decoupled from 3D `Array3` grids.

## Decision

1. **Typed Pseudopotential Variant & Zero NC Hot-Path Intrusion.**
   Introduce `PseudopotentialClass::{NormConserving, Ultrasoft, Paw}` in `dft-upf` and store augmented data in `Option<Box<AugmentedData>>` (and PAW radial data in `Option<Box<PawData>>`), with `StartState::uspp_paw: Option<Box<UsppPawState>>` in `dft-engine`. When every species in a run is `NormConserving`, no generalized operator, overlap matrix, smooth/dense transfer, augmentation density, or PAW one-centre code is constructed or dispatched; the existing NC `DistributedRealHamiltonian`, `DistributedComplexHamiltonian`, `ref_davidson::solve`, `ref_davidson_complex::solve`, `KeptHx`, and `EnergyAudit::total_hartree` execute the exact same instructions and remain **bit-identical**.
   - *Rejected*: adding `if is_uspp` branches inside `NonlocalOperator`, `Distributed*Hamiltonian::apply_block`, or `ref_davidson::solve`. Reason: risks code-gen, cache, and floating-point drift on the NC hot path and violates U12.

2. **Native UPF v2 Augmentation & PAW Reader in `dft-upf` (Stage S1).**
   Parse `PP_AUGMENTATION` (`PP_Q`, `PP_QIJL.*`, `PP_QIJ.*`, `PP_RINNER`, `PP_QFCOEF`, `q_with_l`, `nqf`, `nqlc`) and `PP_PAW` (`PP_AEWFC.*`, `PP_PSWFC_AE`/`PP_FULL_WFC`, `PP_AE_RHO_ATC`, `PP_PS_RHO_ATC`, `PP_OCCUPATIONS`, `PP_AUGMENT_INTEGRALS`, `core_energy`, shape-function attributes) with a native zero-dependency XML/numeric parser inside `dft-upf`, supporting arbitrary projector counts (`number_of_proj > 3`) and `l <= 3` projectors ($L \le 6$ augmentation). Convert all energies from Ry to Ha once at parse time (`PP_LOCAL`, `PP_DIJ`, `core_energy`, PAW one-centre energy constants); keep lengths in Bohr. Validate integral consistency ($q_{ij} = \int Q_{ij}^{L=0}(r)\,dr$ within tolerance) and PAW AE/PS partial-wave norms. Explicitly reject with named `UpfError::Unsupported` variants: UPF v1, `has_so = true` / `relativistic = "full"`, GIPAW (`has_gipaw = true`, `paw_as_gipaw = true`), unsupported augmentation shape functions, `l > 3` projectors, and non-nominal explicit unit attributes.
   - *Rejected*: extending or patching the vendored `upf = "0.1"` crate or adding a new external XML/UPF crate. Reason: `upf = "0.1"` hardcodes 3-projector enums and NC-only schemas; adding a new crate requires manifest changes (`Cargo.toml` is frozen) and license/maintenance review under ADR 0003 when BAANDI already has a balanced-markup XML scanner in `dft-upf/src/parser.rs`.

3. **Radial Math Extension up to $L \le 6$ and Real-Harmonic Gaunt Tables.**
   Extend `dft-upf::radial` with `spherical_bessel_upto` / `spherical_bessel` for $L \le 6$ (using Taylor expansion for small $x$ and downward Miller recurrence when $x < L + 4$, avoiding upward-recurrence loss of precision), real spherical harmonics $Y_{LM}(\hat{\mathbf{q}})$ and gradients $\nabla_{\mathbf{q}} Y_{LM}$ up to $L \le 6$ (reusing the arbitrary-$l$ solid-harmonic polynomial basis of `stress.rs`), and exact real-harmonic Gaunt coefficients $G(l_1 m_1, l_2 m_2; L M) = \int Y_{l_1 m_1} Y_{l_2 m_2} Y_{LM}\,d\Omega$ computed by exact Lebedev/product quadrature of degree $\ge 4 l_{\max}$ and verified against Wigner $3j$ identities to $10^{-14}$.
   - *Rejected*: reusing the existing `l <= 3` upward Bessel recurrence for $L = 4, 5, 6$. Reason: upward recurrence is numerically unstable for $x < L$ and fails at small $q r$.

4. **Dual Smooth/Dense FFT Grid Policy (`ecutrho >= 4 * ecutwfc`).**
   Parameterize the density sphere cutoff as `ecutrho_ha = options.density_cutoff_hartree.unwrap_or(4.0 * options.cutoff_hartree)` and expose `[basis] ecutrho_ry` and `[basis] smooth_fft_grid` in `dft-cli`. For NC runs with `ecutrho_ry` omitted, `ecutrho_ha == 4.0 * ecutwfc_ha` and a single FFT grid is used (bit-identical). For USPP/PAW runs where `ecutrho_ha > 4.0 * ecutwfc_ha`, construct two ADR 0033 `GridDescriptor`s:
   - **Smooth grid** (`cutoff = 4 * ecutwfc_ha`): wavefunction FFTs in $H|\psi\rangle$ and soft valence density $\tilde{n}(\mathbf{r}) = \sum f |\tilde{\psi}(\mathbf{r})|^2 / \Omega$.
   - **Dense grid** (`cutoff = ecutrho_ha`): augmentation charge $n_{\mathrm{aug}}(\mathbf{G})$, total density $n = \tilde{n} + n_{\mathrm{aug}}$, Hartree, XC, local ionic potential, and $V_{\mathrm{eff}}(\mathbf{r})$.
   Transfer between smooth and dense grids via exact zero-padded Fourier embedding / truncation (`GridTransfer`, ADR 0033), preserving the $G = 0$ mode and adjointness $\langle P u, v \rangle_d = \langle u, P^\dagger v \rangle_w$. Reuse `DensityPlan::with_fft(ecutrho_ha, 4.0 * ecutwfc_ha, ...)`, which already limits Broyden history and Thomas–Fermi screening to smooth modes and applies simple linear mixing to high-$G$ dense modes. Provide a single-dense-grid test switch (`BAANDI_USPP_SINGLE_GRID=on`, forcing `smooth_grid == dense_grid`) to isolate dual-grid interpolation error in S2 gates.
   - *Rejected*: permanently forcing all wavefunction FFTs onto the dense `ecutrho` grid (8–12× cutoff). Reason: inflates every $H|\psi\rangle$ FFT cost by $(8/4)^{3/2} \approx 2.8\times$ to $(12/4)^{3/2} \approx 5.2\times$ and memory correspondingly, undermining USPP/PAW's core advantage; single-dense-grid stays only as a diagnostic oracle switch.

5. **Overlap Operator $S$ and Positive-Definiteness Runtime Guard (Lean `L1`).**
   Define $S(\mathbf{k}) = I + \sum_I \sum_{ij} |\beta_i^I(\mathbf{k})\rangle q_{ij}^I \langle \beta_j^I(\mathbf{k})|$ with real symmetric per-atom $q_{ij}^I = \int Q_{ij}^{I,L=0}(r)\,dr$ (stored as an `nc × nc` symmetric block per atom in the packed projector basis). $S(\mathbf{k})$ is Hermitian positive definite on the finite PW basis iff the small projected Gram overlap matrix $M_S(\mathbf{k}) = I_M + G_B(\mathbf{k})^{1/2} Q G_B(\mathbf{k})^{1/2} \succ 0$ (equivalently $I_r + \Sigma^{1/2} U^\dagger Q U \Sigma^{1/2} \succ 0$ on the positive-eigenvalue subspace of $G_B(\mathbf{k}) = P(\mathbf{k})^\dagger P(\mathbf{k}) = U \Sigma U^\dagger$, with $\lambda_{\min}(S(\mathbf{k})) = \min(1, \lambda_{\min}(M_S(\mathbf{k})))$; Lean item `L1`). At setup for every $\mathbf{k}$-point (or whenever $\mathbf{k}$-basis is built), run an explicit SPD check on $S(\mathbf{k})$ via $M_S(\mathbf{k})$ (cost $O(N_{\mathrm{pw}} N_{\mathrm{proj}}^2)$ once per geometry) and fail closed with `ScfError::NonPositiveOverlap { k_index, min_eigenvalue }` if $\lambda_{\min}(S) \le \tau_S = 10^{-8}$.
   - *Rejected*: skipping the SPD check and letting Cholesky fail mid-Davidson. Reason: a non-SPD overlap from an under-converged cutoff or defective UPF would otherwise surface as an opaque subspace-repair error rather than an actionable preflight/setup failure.

6. **Generalized Eigenproblem $H c = \varepsilon S c$ in Dedicated Davidson Entry Points (Lean `L2`).**
   Add `DistributedGeneralizedRealOperator` and `DistributedGeneralizedComplexOperator` in `dft-solvers` exposing `apply_h_and_s_block` (sharing the single projector GEMM $P^\dagger X$ between $V_{\mathrm{nl}} X$ and $S X$, with zero extra FFTs) and `apply_s_block`, paired with dedicated generalized entry points in `ref_davidson` and `ref_davidson_complex`. Keep existing NC traits and entry points completely untouched. Adapt the solver's existing generalized reduced-problem infrastructure (`lean::extend_factor` / `ComplexOverlapFactor`) to the $S$-metric: $S_r = V^\dagger (S V)$, residuals $r_b = H x_b - \varepsilon_b S x_b$, preconditioner denominator $h_{\mathrm{diag}} - \varepsilon_b s_{\mathrm{diag}}$, `reset_norm_guard` using $\langle x_b | S | x_b \rangle$, and `repair` whitening $S Q = (S V) T^\dagger$ with $C_{\mathrm{new}} = (S Q)^\dagger X$ and $S$-metric DGKS/MGS. Disable `REFSCF_RMM` and `KeptHx` on USPP/PAW in stages S2–S4 (fail closed for RMM; bypass `KeptHx` and report `disabled: uspp_paw`), deferring generalized RMM and $\Delta D_{\mathrm{eff}}$-aware `KeptHx` to S6.
   - *Rejected*: dense Cholesky whitening of $S$ in the full $N_{\mathrm{pw}}$ space, or mutating the NC `ref_davidson::solve` loop with `Option<S>`. Reason: full $N_{\mathrm{pw}} \times N_{\mathrm{pw}}$ whitening is $O(N_{\mathrm{pw}}^3)$ (intractable), and `Option<S>` inside NC loops violates bit-identity.

7. **USPP Augmented Density, `becsum`, Effective $D_{ij}^{\mathrm{eff}}$, and Energy Accounting (Stage S2, Lean `L3`).**
   Accumulate the per-atom, per-spin augmentation occupancy matrix $\rho_{ij}^{I,s} = \sum_{\mathbf{k},n} w_{\mathbf{k}} f_{n\mathbf{k}s} \langle \psi_{n\mathbf{k}s} | \beta_i^I \rangle \langle \beta_j^I | \psi_{n\mathbf{k}s} \rangle$ in fixed band and global $\mathbf{k}$-index order (identical to ADR 0066 §4.2 determinism), summing across $\mathbf{k}$-pools via ascending-rank tree sum. Assemble $n_{\mathrm{aug}}(\mathbf{G})$ on the dense sphere using exact $Q_{ij}^{I,L}(|\mathbf{G}|) Y_{LM}(\hat{\mathbf{G}})$ and Gaunt coefficients, add to Fourier-embedded $\tilde{n}(\mathbf{G})$, and transform to real space on the dense grid. Update the full real symmetric `nc × nc` per-atom nonlocal coupling every SCF step as $D_{ij}^{\mathrm{eff},I,s} = D_{ij}^{(0),I} + \int_\Omega V_{\mathrm{eff}}^s(\mathbf{r}) Q_{ij}^I(\mathbf{r})\,d\mathbf{r}$ (+ PAW $D_{ij}^{\mathrm{PAW},I,s}$ in S3), evaluated in reciprocal space as $\Omega \sum_{\mathbf{G} \in \mathcal{B}_{\mathrm{dense}}} V_{\mathrm{eff}}^{s*}(\mathbf{G}) Q_{ij}^I(\mathbf{G})$. In `EnergyAudit`, `nonlocal` records bare $\sum_{I,i,j,s} D_{ij}^{(0),I} \rho_{ij}^{I,s}$ only; the $\int V_{\mathrm{eff}} Q$ contribution is included via total $n = \tilde{n} + n_{\mathrm{aug}}$ in `local + hartree + xc`, and cancels exactly in band-form and Harris–Foulkes double counting (Lean `L3`). Stage S2 delivers spin-unpolarized Gamma and $\mathbf{k}$-mesh USPP SCF (insulators and metals) through the reference drivers (`k_driver`, `electronic`, with real-Gamma complex-fallback or native generalized real-Gamma; see Open Question 3).
   - *Rejected*: keeping $D_{ij}$ $(l,m)$-diagonal or computing $Q_{ij}(\mathbf{r})$ in real space in S2. Reason: nonspherical $V_{\mathrm{eff}}$ couples different $(l,m)$ projectors so full symmetric `nc × nc` $D_{ij}^{\mathrm{eff}}$ is physically required; real-space $Q_{ij}$ evaluation is a speed optimization deferred to S6 after reciprocal-space exactness is established.

8. **PAW One-Centre Layer (Stage S3, Lean `L4`).**
   Reuse 100% of S2's USPP machinery and add an isolated `dft_physics::paw` one-centre module evaluating $\Delta E_{\mathrm{PAW}}^I = E_1^I[\rho^I] - \tilde{E}_1^I[\rho^I]$ on each atom's native UPF radial mesh (`RadialMesh`) crossed with an embedded Lebedev spherical quadrature grid (default 194 points, exact degree 23, switchable up to 302 points for convergence checks; zero new crate dependencies). Compute:
   - One-centre kinetic/local terms from UPF bare $D_{ij}^{(0)}$ and core-energy offset;
   - Exact multipole one-centre Hartree $E_H^1 - \tilde{E}_H^1$ via radial Poisson integration for each angular channel $L \le 2 l_{\max}$ (including compensation charges $\hat{n}^I$ matching multipole moments $q_{ij}^{I,L}$);
   - One-centre XC $E_{\mathrm{xc}}^1[n_1 + n_{c,1}] - \tilde{E}_{\mathrm{xc}}^1[\tilde{n}_1 + \tilde{n}_{c,1} + \hat{n}]$ for LDA (PZ/PW92) and PBE (radial + angular $\nabla_\Omega$ spherical gradients) calling BAANDI's existing `xcx` / `lda_pz` / `pbe_pw92` kernels on flat slices;
   - Exact one-centre potential $D_{ij}^{\mathrm{PAW},I,s} = \partial \Delta E_{\mathrm{PAW}}^I / \partial \rho_{ij}^{I,s}$ added to $D_{ij}^{\mathrm{eff},I,s}$, and `EnergyAudit.paw: Option<PawEnergyLedger>` (`None` for NC and USPP).
   Mix `(rho(G), rho_{ij}^I)` jointly in Broyden for PAW (with a consistent energy-curvature weight and a `lagged` A/B switch, mirroring ADR 0066 §6.3), and add per-atom `rho_{ij}^I` Wigner-$D^l(R)$ symmetrization when symmetry is enabled.
   - *Rejected*: evaluating PAW one-centre XC only with spherical-average density (ignoring angular $L > 0$ terms) or adding an external Lebedev crate. Reason: nonspherical one-centre XC is mandatory for transition-metal $d$/$f$ and covalent accuracy against QE/ABINIT; a static Rust table for Lebedev grids (orders 110, 194, 302) is compact, exact, auditable, and needs zero external dependencies.

9. **Generalized Forces and Stress (Stage S4, Lean `L5`).**
   Add three additive derivative ledger rows (`uspp_overlap`, `uspp_augmentation`, `paw_one_center`) that start with `force_available = stress_available = false` in S1–S3 (so `forces::require_complete` and `stress::preconditions` fail closed automatically) and flip to `true` in S4 only after FD and QE/ABINIT gates pass. Implement:
   - Generalized nonlocal force and stress replacing static $D_{ij}$ with $(D_{ij}^{\mathrm{eff},I,s} - \varepsilon_{n\mathbf{k}s} q_{ij}^I)$ per band $n$ (capturing the exact $\varepsilon$-weighted Pulay overlap derivative $-\sum_{n} w f \varepsilon \langle \psi | \partial S | \psi \rangle$, Lean `L5`);
   - Reciprocal-space augmentation force $-\sum_{I,i,j,s} \rho_{ij}^{I,s} \int V_{\mathrm{eff}}^s \frac{\partial Q_{ij}^I}{\partial \boldsymbol{\tau}_I}\,d\mathbf{r}$ and frozen-Miller strain stress involving $Q_{ij}^{I,L}(G)$, $d Q_{ij}^{I,L}/dG$, $\nabla_{\mathbf{G}} Y_{LM}$, and $\Omega^{-1}$ scaling;
   - PAW one-centre derivative audit: because the atomic radial+angular sphere co-moves rigidly with atom $I$ at fixed $\rho_{ij}^I$, explicit $\partial \Delta E_{\mathrm{PAW}}^I / \partial \boldsymbol{\tau}_I = 0$ and $\partial \Delta E_{\mathrm{PAW}}^I / \partial \eta_{\alpha\beta} = 0$; all PAW one-centre force and stress effects enter through $D_{ij}^{\mathrm{PAW},I,s}$ in the $\partial\beta$ term and through $\hat{Q}_{ij}^I$ in the augmentation term (verified by full-SCF central FD!).
   Extend `PseudoIdentity` and `ModelDescription` (`force_identity.rs`) to hash all augmented/PAW fields and `ecutrho_ha` / `smooth_grid`.

10. **Feature Interaction Staging (Stages S2–S5).**
    Explicitly gate every existing BAANDI feature against USPP/PAW in preflight and engine entry, lifting rejections stage-by-stage (design §9):
    - S2: unpolarized Gamma & $\mathbf{k}$-mesh USPP SCF (fixed & Fermi–Dirac), no symmetry (full mesh), serial + MPI G-distribution & $\mathbf{k}$-pools.
    - S3: PAW SCF (unpolarized + collinear spin, LDA & PBE) + crystal symmetry with Wigner-$D^l(R)$ symmetrization of $\rho_{ij}^I$.
    - S4: USPP & PAW analytic forces, frozen-Miller stress, fixed-cell and variable-cell relaxation.
    - S5 (separate per-feature tickets): DFT+U projectors with $S$ ($p = \Phi_H^\dagger S \psi$, ADR 0066 §5.3), D3 dispersion (already geometry-only; verify passthrough), implicit solvation (ADR 0061), GC-DFT (ADR 0062), QM/MM & DFT-CES(2) (ADR 0064), PW+AO mixed-basis (ADR 0065), checkpoints v2+ (storing $\rho_{ij}^I$), and RPA/cRPA augmented pair densities (ADR 0063).
    - Legacy `StrictOracle` (`BAANDI_REFERENCE_STRICT=on`) and legacy `finite_run`/`spin_run` reject USPP/PAW permanently; USPP/PAW run exclusively on `Driver::Reference` (ADR 0047).

11. **Formal Verification (`formal/BaandiMath/BaandiMath/UsppPaw.lean`, Lean `L1`–`L5`).**
    Formalize and audit items `L1`–`L5` under `scripts/check_lean.sh` (`leanprover/lean4:v4.36.0`, zero `sorry`, standard axioms only), with an explicit hypothesis-to-Rust assumption table in `docs/roadmap/uspp-paw-design.md` §10 and `docs/research/extensible-dft/formal-verification-map.md`.

12. **Pre-Registered Validation Oracles & Generality Set.**
    Combine Level-1 synthetic/analytic/independent-Python oracles (including USPP-with-$Q=0$ $\equiv$ NC bit/roundoff reduction, independent Python UPF reader, independent PAW radial solver, and central FD forces/stress) with Level-2 `dev08` real runs against **QE 7.6** (USPP: GBRV & PSlibrary; PAW: PSlibrary & PseudoDojo-PAW) and **ABINIT 10.8.3** (PAW) across the `PAW-MEASURE` priority systems (`Si`, `MgO`, `GaN`, `Cu`, `Fe`, `SrVO3`, `NiO`) plus `Al`, skewed cells, and a surface slab, recording exact commands, versions, inputs, and dataset SHA-256 hashes (never committing dataset files).

## Consequences

- Zero edits to frozen files (`Cargo.toml`, `ownership.toml`, `docs/physics-conventions.md`, `docs/schemas/`, `AGENTS.md`, `rust-toolchain.toml`) and zero new crate dependencies across S1–S4.
- Pure-NC execution, outputs, and timings remain bit-identical at every stage.
- Every unsupported USPP/PAW combination fails closed with a named error or incomplete derivative ledger entry rather than silently producing wrong energies or partial forces.
- PAW reuses the entire S1–S2 USPP overlap, dual-grid, augmentation, and generalized-Davidson stack without duplication.

## Owner Decisions (2026-12-01)

The four open questions were decided by the owner on 2026-12-01, with consistency
across pseudopotential classes as the guiding rule (what applies to NC applies to
USPP/PAW unless the physics differs).

1. **Density cutoff:** one `[basis] ecutrho_ry` key with the same meaning and the
   same default for NC, USPP and PAW (absent: `4 * ecutwfc_ry`, NC bit-identical).
   For USPP/PAW, `baandi validate` reports a finding below `8 * ecutwfc_ry`; the
   accuracy protocols (block I3) set the value per class. No class-specific
   requirement or default. (Replaces the earlier option A "explicit key required
   for USPP/PAW only".)
2. **`q_with_l = "F"` (GBRV) support in S1:** option A, both forms in S1.
3. **Gamma path:** final state as for NC (real-Gamma fast path and complex-k path).
   Order: S2-S4 on the complex-k path (as DFT+U, ADR 0066); the generalized
   real-Gamma path in S6.
4. **PAW `rho_ij^I` mixing:** option A, joint Broyden with the density (as the DFT+U
   occupation matrices), lagged as an A/B switch: state variables besides the
   density are mixed jointly.

<details><summary>Original open questions (as proposed)</summary>

### Open Questions for Owner Review

1. **Default `ecutrho_ry` when omitted on USPP/PAW inputs** (design §4.1):
   - *Option A (Recommended)*: Require explicit `[basis] ecutrho_ry` (with `ecutrho_ry >= 4.0 * ecutwfc_ry`, and a preflight warning if `< 8.0 * ecutwfc_ry`) for USPP/PAW inputs in S2–S4, keeping NC default `4.0 * ecutwfc_ry` unchanged. Prevents silent under-convergence from hidden defaults and makes QE comparisons unambiguous.
   - *Option B*: Silently default `ecutrho_ry = 8.0 * ecutwfc_ry` for USPP/PAW when omitted.
2. **Legacy UPF `q_with_l = "F"` (`PP_QIJ` with `PP_RINNER` / `PP_QFCOEF` polynomial expansion) support in S1** (design §2.3):
   - *Option A (Recommended)*: Support BOTH `q_with_l = "T"` (`PP_QIJL.*`, standard in PSlibrary & PseudoDojo-PAW) AND `q_with_l = "F"` (`PP_QIJ.*` + `PP_RINNER` + `PP_QFCOEF`, used by GBRV USPP!) in S1, so GBRV, PSlibrary, and PseudoDojo-PAW all parse on day one without disqualifying GBRV.
   - *Option B*: Support only `q_with_l = "T"` in S1 and reject `q_with_l = "F"` (deferring GBRV USPP to a later ticket).
3. **Gamma-only real-wavefunction (`refscf::driver`) vs complex-k path (`refscf::k_driver`) for USPP/PAW in S2** (design §6.4):
   - *Option A (Recommended)*: Route Gamma USPP/PAW through the generalized complex-k path (`k_driver` / `electronic`) in S2–S4 (just like ADR 0066 DFT+U), and add the dedicated generalized ORC real-Gamma fast path (`DistributedGeneralizedRealOperator`) in S6 speed optimization once S2–S4 physics gates pass.
   - *Option B*: Implement both generalized real-Gamma and generalized complex-k in S2 (doubles S2 Davidson/operator surface area before physics validation).
4. **PAW Broyden mixing of atomic occupancies $\rho_{ij}^I$ in S3** (design §7.5):
   - *Option A (Recommended)*: Joint Broyden mixing of `(rho(G), rho_{ij}^I)` by default (mirroring ADR 0066 DFT+U joint mixing, with positive energy-curvature metric weights and an A/B `lagged` switch).
   - *Option B*: Mix only total `rho(G)` and reconstruct `rho_{ij}^I` from the latest wavefunctions (`lagged`).

</details>

## S1 status note (2026-12-01, USPP-S1, branch `orch/uspp-s1`)

Implemented on synthetic data, awaiting the dev08 real-dataset sweep and
review: native USPP/PAW UPF v2 reader (`parse_upf_any_class`, both
`q_with_l = "T"` and `"F"` per the owner's answer to open question 2),
named `UpfError::UnsupportedFeature` rejections, L <= 7 Bessel / L <= 6
harmonics (new `*_extended` functions; the l <= 3 functions and their l > 3
rejections are unchanged for NC bit identity), real-harmonic Gaunt table,
augmentation transforms, CLI inspection and fail-closed SCF preflight. Gates
and measured numbers: `docs/upf-support.md`, section "USPP and PAW reader".

## S1 note: monopole defect policy (2026-12-01, owner decision option A)

The dev08 sweep found GBRV mg_pbe_v1.4 and sn_pbe_v1.4 with
`|q_ij - int Q_ij^0 dr|` of 2.12e-5 and 1.15e-5, above the reader's 1e-5
rejection. Decision: a defect above 1e-5 is a recorded warning
(`monopole_defect_warning` in the reader data, `inspect-upf --json` and the
dev08 sweep line); only a defect above 1e-3, or a non-finite one, is rejected
as a corrupt file (`UpfError::CorruptAugmentation`). From S2 on the engine
uses `q_ij = int Q_ij^0(r) dr` computed from the file's Q(r) consistently
(overlap S, augmentation charge and D_ij), never the stored `PP_Q`, so the
file's inconsistency does not enter results.

## S2a amendment (2026-12-01, USPP-S2 slice S2a, branch `orch/uspp-s2a`)

Dual smooth/dense grids for every class, following owner decision 1.
`dft-basis`: `PlaneWaveBasis::density_basis_with_cutoff` (beside the unchanged
`density_basis`), `DualGridSpec` (smooth `4 * ecutwfc` / dense `ecutrho`
roles; aliased single grid at 4x), `GridTransfer` (embedding and restriction
as pure Fourier copies on the smooth sphere; exact adjoint) and
`SmoothDenseGMap` (deterministic pairing for one equal-block all-to-all).
Engine: `ScfOptions::density_cutoff_hartree` / `smooth_grid_override`;
`refscf::dual_grid::DualGrid` restricts the local potential once per map and
prolongs the band density once per map on the reference k drivers (`k_driver`
/ `k_map`, `electronic` / `electronic_map`, pools included); the `DensityPlan`
is built at the dense cutoff with the smooth flags on the 4x sphere. Gamma runs
with a dual grid take the complex k path (decision 3; the real-Gamma start
rejects a dual grid by name). Without the key, or at exactly 4x, no new code
runs. CLI: `[basis] ecutrho_ry`, `[basis] smooth_fft_grid`, the
`PF_ECUTRHO_BELOW_AUGMENTED` validate finding for USPP/PAW below 8x, and named
rejections of the combinations listed in `docs/cli.md` ("Density cutoff and
dual grids"). Measured numbers: `tickets/USPP-S2.md` (S2a status).

## S2b status note (2026-12-01, USPP-S2 slice S2b, branch `orch/uspp-s2b`)

Implemented and tested on synthetic data, with the [dev08 gate for PR #123](https://github.com/chaeeundad/baandi/pull/123#issuecomment-7301973171)
recorded separately (no SCF wiring; that is S2c):

- `dft_physics::uspp` (new, isolated): `OverlapOperator` (`S = I + P Q P^H`
  on owned rows, projector rows from the shared NC table, `s_diag`, runtime
  certificate `lambda_min(S) = min(1, lambda_min(I + W^H Q W))` from the
  replicated projector Gram matrix, fail-closed
  `UsppError::NonPositiveOverlap` at `lambda_min(S) <= 1e-8`);
  `DistributedGeneralizedComplexHamiltonian` (`apply_h_and_s_block` with one
  shared `P^H X` GEMM and reduction, `apply_s_block`, mutable full-symmetric
  per-atom `D_ij` with refreshed diagonal; S2b uses the bare `D^0`);
  `UsppSpeciesTables` (`q_ij = int Q_ij^{L=0}(r) dr` from the file's Q(r) per
  the S1 note, never `PP_Q`; channel expansion identical to
  `NonlocalOperator::new`).
- `dft_solvers::ref_davidson_generalized` (new sibling; `ref_davidson.rs` and
  `ref_davidson_complex.rs` unchanged): trait
  `DistributedGeneralizedComplexOperator`, S-metric Rayleigh-Ritz via the
  Cholesky of `S_r = V^H (S V)`, residual `H x - theta S x`, preconditioner at
  `h_diag - theta s_diag`, S-metric ideal-reset guard, repair with
  `C = (S Q)^H X` and S-metric DGKS/MGS, returned `sx`, residual norms and
  `max |X^H S X - I|`.
- Convergence keeps the reference Ritz-change rule of the NC solvers (not a
  residual threshold), which is what makes the `S = I` case bit-identical to
  `ref_davidson_complex::solve`; residual norms are reported for
  certification. A residual-based stop, if wanted, is an S2c decision.
- Not in S2b: augmentation tables, `becsum`, `D^eff` update, SCF/CLI wiring,
  Lean `L1`/`L2` files (optional in the slice; left to S2c).

## S2c amendment (2026-12-01, USPP-S2 slice S2c, branch `orch/uspp-s2c`)

First working ultrasoft SCF, synthetic evidence only (dev08 real-file and QE
7.6 gates pending):

- `dft_physics::uspp::augmentation`: `AugmentationTables` (`Q_ab^I(G) =
  e^{-iG.tau}/Omega sum_LM (-i)^L G(lm,l'm';LM) Y_LM(G^) Q_ij^L(|G|)` on the
  rank's dense-sphere G list, one structure-factor-free table per species and
  channel pair plus one phase per atom; exact radial transform per distinct
  |G|), `n_aug(G)`, the Parseval-dual integrals `int V Q_ab` of `D^eff`, and
  `accumulate_becsum` (fixed band order, exactly symmetric).
  `OverlapOperator::projections` and `ensure_capacity` on the S2b operators.
- `dft_engine::refscf::uspp` (opt-in, `KStartState::uspp`): built in
  `refstart::finish_kpoints` beside the NC operators (same projector table,
  same owned rows); per map `D^eff = D^0 + Omega sum_G Re(conj V_eff(G)
  Q(G))` from the dense input potential (ascending-rank tree sum), the
  generalized Davidson on the restricted smooth potential, `becsum` per k
  summed in global k order (pools: allgathered records), `n_aug` added to the
  prolonged soft density on the dense grid. Energy ledger unchanged: total
  density in `local`/`hartree`/`xc`/double counting, bare `sum D^0 rho` as
  `nonlocal`, generalized eigenvalues in the band sum (Lean L3).
- Hooks: `k_map` and `electronic_map` (fixed and Fermi-Dirac, unpolarized),
  kept H X disabled (`disabled: uspp_paw`), Gamma kept on the complex k path
  by `k_driver` and the CLI (`gamma_real` off; the real-Gamma driver rejects
  USPP by name), named rejections of symmetry, spin, seeds, checkpoints,
  grand canonical, RMM, strict, DFT+U, solvation, embedding, mixed basis,
  NSCF; derivative ledger rows `uspp_overlap` and `uspp_augmentation`
  (`force_available = stress_available = false`); `PseudoIdentity` hashes the
  class and every `Q_ij^L(r)`, `ModelDescription` the density cutoff and smooth
  grid override.
- CLI: ultrasoft UPFs are read by the augmented reader for SCF (NC files keep
  the NC reader), `Config::validate_uspp_scope`, additive `results.json`
  `uspp` record (`docs/cli.md`, "Ultrasoft SCF").
- Not added: the `BAANDI_USPP_SINGLE_GRID` switch of the S2a scope; the
  equivalent oracle is `smooth_fft_grid` = the dense grid (tested,
  `|dE| <= 8e-14 Ha`).
- Lean `formal/BaandiMath/BaandiMath/UsppPaw.lean` (L1-L3) written, not built.

## S3 amendment (2026-12-01, USPP-S3 PAW SCF slice, branch `orch/paw-s3-scf`)

First working PAW SCF, synthetic evidence only (H200 build and tests; dev08
real-dataset and QE 7.6 gates pending, request list in
`tests/reference/paw/README.md`):

- `dft_engine::refscf::paw::PawState` inside `UsppState`: one
  `dft_physics::paw::PawOneCenter` per PAW species (Lebedev 302 default,
  `BAANDI_PAW_LEBEDEV`), `D^eff,s = D^0 + int V_eff^s Q + D^PAW,s[rho_in]`,
  ledger at `rho_out` after augmentation. `EnergyAudit.paw` (`None` for NC
  and USPP, sums bit-identical) adds `Delta E[rho_out]` to the total; band
  form and Harris-Foulkes carry the PAW parts of design 7.3 item 4 (Lean L4).
- Dataset `core_energy`: reported (`energies.paw.core_energy_ha`,
  `total_with_core_energy_ha`), NOT part of `energies.total`; to be confirmed
  against QE 7.6 (design 12 step 6).
- Owner decision 4 implemented: joint Broyden block of the independent
  `rho_ij^{I,s}` entries on both reference k drivers, metric weight
  2 x `max_i K^AE_(ii,ii)` (Ry; the all-electron one-centre Hartree
  self-curvature of the atom, positive by construction) per squared
  Frobenius entry, counted once on rank 0; `PAW_MIX_MODE=lagged` A/B switch.
- Collinear spin for USPP and PAW (electronic driver): per-channel couplings,
  becsum and `n_aug`; the generalized k operators are shared by the channels.
- Still fail closed: crystal symmetry (no Wigner-D `rho_ij` symmetrization
  yet), forces/stress (`paw_one_center` ledger row), DFT+U, solvation,
  embedding, checkpoints, NSCF, strict oracle, RMM, grand canonical.
- `PseudoIdentity` still hashes the class and `Q_ij^L(r)` only (not the PAW
  partial waves / cores); it guards derivatives, which are unavailable for
  PAW.

## Owner decision 2026-12-02: PBE PAW acceptance against QE 7.6

Evidence (#136, records #137): with LDA (PSL 0.1 pz Si PAW) BAANDI matches QE 7.6 to 1.2-1.4e-6 Ha/atom (one-centre XC -1.2e-6 Ha); with PBE the one-centre XC differs by +1.30e-3 Ha for Si at QE's own rho_ij, while an independent Python PBE one-centre oracle agrees with BAANDI to 1.6e-8 Ha. QE's atomic code ld1.x gives an all-electron PBE XC that changes by 4.0e-4 Ha between radial meshes (dx 0.0125 vs 0.008) and moves towards the mesh-converged oracle value (oracle changes by <= 1.5e-6 Ha under mesh halving). The offset is therefore attributed to the radial-gradient discretization of the QE side (inference; QE source not read).
Decision (option A): for GGA (PBE) PAW, the QE total-energy gate (1e-5 Ha/atom) is not an acceptance gate. PAW is accepted on (1) the one-centre terms against the independent oracle (<= 1e-6 Ha), (2) QE eigenvalues and magnetic moments (existing gates), and (3) the LDA PAW total energy against QE (<= 1e-5 Ha/atom). The PBE total-energy difference to QE is still recorded for every case.

## Amendment 2026-12-07: projector support of augmented datasets (DEF-BAANDI-003)

Finding (records `tests/reference/uspp-paw/def-baandi-003-2026-12-07/`, issue #190):
- PSlibrary 1.0.0 files (written by ld1.x) store nonzero projector samples beyond `cutoff_radius_index`. For Ni the samples run from index 866 to 885, up to 4.6e-3 Bohr^-1/2; for Si up to 5.2e-2.
- The S1 reader applied the NC full-stored-support rule (G7B) and integrated these samples.
- Ni-FCC, LDA-PZ on the same PAW file, BAANDI − QE 7.6: −4.25e-5 Ha before the change. After zeroing the samples beyond `cutoff_r_index` = 874 in a copy of the file, it is +1.09e-6 Ha, and QE is bit-identical.
- A USPP file generated by ld1.x from the same input: BAANDI − QE = −3.7e-4, −8.9e-5 and −5.5e-5 Ha at 40, 50 and 60 Ry. After zeroing the samples beyond the declared index 866 it is +2.4e-8 to +2.8e-8 Ha, and QE is unchanged.

Decision:
- For USPP and PAW, the projector ends at the declared index. For PAW it ends at the larger of the declared index and the augmentation index, since a PAW projector is defined inside the augmentation sphere, where the one-centre terms are evaluated.
- Samples beyond are excluded and recorded.
- NC files keep G7B unchanged (bit-identical).


### Correction 2026-12-07 (owner review of PR #192): one endpoint per species

The first version of this amendment cut each projector at its own declared index. Owner review pointed out that projectors of one species with different declared indices would then lose samples that a common integration endpoint keeps. A behavioural test settled it (no QE source read; records in `tests/reference/uspp-paw/def-baandi-003-residual-2026-12-07/endpoint/`):

- Dataset: the ld1.x USPP twin of Ni (all six projectors declared at index 866, stored samples nonzero to 885). Variants set the declared index of the two s projectors to 840 (B0), and additionally zero their samples in [840, 866) (B1) or from 866 on (B2). Variant C0 declares all six at 840; C1 also zeroes all samples from 840 on. Ni FCC, 2×2×2 k, 30/240 Ry, LDA-PZ.
- QE 7.6: B0 and B2 equal the original file to the last printed digit; B1 changes the energy by +2.94e-3 Ha; C1 equals C0. QE therefore integrates every projector of the species to one common endpoint, the largest declared index (866 here), uses a shorter projector's samples up to it, and ignores everything beyond it.

Decision (replaces the per-projector rule above):
- Augmented files: all projectors of a species share one endpoint, the largest declared `cutoff_radius_index` over the species' projectors; for PAW, also `cutoff_r_index` when larger. Every projector keeps exactly its stored samples up to that endpoint, also beyond its own declared index. Trailing exact zeros are kept (second owner review): a shorter integration interval changes the Simpson weights at its end and the odd/even rule, so trimming them changed β(q) by up to 3.4e-4 (relative) for Ga PSL 1.0.0, the only real file on dev08 affected. Samples beyond the common endpoint are excluded; the largest sample beyond each projector's own declared index is still recorded.
- For the PSlibrary 1.0.0 PAW files on dev08 the augmentation index is larger than every declared index. As a result, the PAW support and the Ni numbers above are unchanged.
- NC files keep G7B unchanged.

## S4a amendment (2026-12-07, USPP-S4 stage S4a, branch `claude-main/uspp-paw-s4a-forces`)

Analytic forces for USPP and PAW (stress, relaxation, QE/ABINIT force oracles and Lean L5 follow in S4b/S4c). Evidence: `tests/reference/uspp-paw/s4a-forces-2026-12-07/`.

- Kernels in `dft_physics::uspp::derivatives`:
  - The band pass is separated from the couplings. Each k block yields, per atom, the n×n matrices rho_ab = sum w Re(conj(O_a) O_b), A^x_ab = sum w Im(conj(T^x_a) O_b) and the same with an eigenvalue weight (E^x). Here O = <beta|psi> and T^x = <(k+G)_x beta|psi>, so dO/dtau_x = i T^x.
  - The generalized nonlocal + S force is F^x = -2 sum_s sum_ab (D^eff,s_ab A^x_ab - q_ab E^x_ab). This is design 8 with the per-band (D^eff - eps q) contraction written as two sums, which is exact.
  - The augmentation force is F^aug_I = -sum_s sum_ab rho^s_ab g^s_ab, with g^s_ab = Omega sum_G G Im(conj(V^s_eff(G)) Q_ab(G)) on the dense sphere (`UsppAugmentation::potential_integral_gradients`).
  - PAW enters only through D^PAW,s inside D^eff. The local and core terms use the total density n~ + n_aug on the dense grid, through the unchanged NC kernels.
- Engine:
  - The force pass rebuilds V_eff^s and D^eff,s from the delivered state, using the same zero-mode convention as the SCF, so that a constant shift cancels between D^eff and eps q. D^PAW comes from the delivered rho_ij.
  - Records follow the deterministic MPI-DERIV block order (spin-major). The dense-sphere augmentation term is evaluated on every rank; it is replicated work and is not distributed.
  - `ForceResult.augmentation` is `Some` only for augmented runs.
  - The ledger rows `uspp_overlap`, `uspp_augmentation` and `paw_one_center` are `force_available = true`; `stress_available` stays false.
  - Norm-conserving runs take the unchanged path: forces and energies are bit-identical, and the 8-entry ledger is unchanged.
- CLI:
  - Forces are released for USPP and PAW.
  - Stress, `[relax]` and the S5 combinations stay fail-closed, with messages naming stage S4b.
  - Crystal symmetry stays rejected (symmetry.mode = off; no Wigner-D rho_ij symmetrization yet), so the symmetry gate is not run in S4a.
  - `results.json` gains `forces.per_term.augmentation` only for augmented runs.
- Gates: see `docs/validation/forces.md`, section "USPP and PAW forces (USPP-S4a)".
- Measured in S4a (all numbers in the evidence README):
  - Term-isolated FD has h^2 ratio 4.00 and Richardson relative error at most 9.2e-12.
  - Synthetic full-SCF FD error is at most 1.4e-7 Ha/Bohr.
  - Real GBRV/PSL datasets (12 cases) give an FD error of at most 6.1e-6 Ha/Bohr.
  - MPI-DERIV parity is exact, and NC runs are bit-identical.
- The net force on real Fe stays at 5e-6 to 4e-5 Ha/Bohr up to ecutrho = 16 ecutwfc. It equals the rigid-translation derivative of the discrete energy (egg-box), so it is not a missing term.
- Owner decision (2026-12-07, option A) on the net-force and term-isolated gates:
  - The net-force gate is redefined. The analytic net force must equal -dE/d(rigid translation of all atoms) within the FD error of that derivative. It is no longer "abs(sum F) <= 1e-6 Ha/Bohr". The absolute net force, and how it falls with ecutrho, stay recorded as information. The egg-box effect is a property of the grid discretization, not a force error.
  - Example: PAW Fe gives 4.4e-5, 3.1e-5, 1.2e-5 Ha/Bohr at ecutrho 8x, 12x, 16x ecutwfc; its rigid y-translation gives -dE/dy = 4.25e-5 against the analytic net force 4.41e-5 (pass).
  - The FD derivative gates are unchanged: 1e-8 relative (term-isolated), 1e-6 Ha/Bohr (synthetic full SCF), 1e-4 Ha/Bohr (real datasets).
  - The term-isolated gate is judged on the Richardson-extrapolated FD value. The plain smallest-step error, about 4e-8 relative, is h^2 truncation and is accepted.
  - The same rules apply to the S4b stress gates (strain FD).

## S4b amendment (2026-12-07, USPP-S4 stage S4b, branch `claude-main/uspp-paw-s4b-stress`)

Analytic frozen-Miller stress for USPP and PAW, and fixed- and variable-cell relaxation. The QE 7.6 / ABINIT stress oracles, Lean L5 and symmetry follow in S4c. Evidence: `tests/reference/uspp-paw/s4b-stress-2026-12-07/`.

- Strain convention: the same as the NC stress. A(eta) = (I + eta) A with fixed Miller indices and fixed fractional positions, so q = k + G changes as dq_a/deta_bc = -delta_ab q_c (after symmetrisation). The Omega^(-1/2) normalisation of plane waves adds -delta/2 per bra-ket. sigma = (1/Omega) dE/deta (free energy for Fermi-Dirac). Tensile is positive.
- Kernels in `dft_physics::uspp::derivatives`:
  - Band pass. Each k block yields, per atom, 20 n×n matrices: rho, R (eps-weighted rho), M^ab and N^ab. Here M^ab = sum w Re(conj(T^ab) O), N^ab is the same with an eigenvalue weight, and T^ab_c = <q_a d_b beta_c | psi>. The radial slope comes from `projector_transform_slope` and the gradients of the real harmonics come from `stress::harmonic`, with no cross-l restriction. The rho block is computed with the force-record arithmetic and is bit-identical to it.
  - Generalized nonlocal + S stress: sigma^nl+S_ab = (1/Omega) sum_s sum_ij [ -delta_ab (D^eff,s_ij rho_ij - q_ij R_ij) - 2 (D^eff,s_ij M^ab_ij - q_ij N^ab_ij) ].
  - Augmentation stress: sigma^aug_ab = (1/Omega) sum_s sum_ij rho^s_ij S^s,ab_ij, with S^ab_ij = -sum_G G_a Re[conj(V^s_eff(G)) e^(-iG.tau) d_b Q^_ij(G)] on the dense sphere. Q^ is the Omega-free augmentation transform. Its gradient uses `augmentation_transform_slope` and the harmonic gradients up to L <= 6. Under frozen-Miller strain at a frozen potential only G changes inside Q^, so the kernel has no separate volume term; the volume dependence of the dense-grid energies is carried by the NC local, Hartree and XC kernels acting on the total density. The term-isolated strain FD pins this convention (both isotropic and shear strains).
  - Local, Hartree, XC (LDA/PBE, NLCC) and kinetic stress use the unchanged NC kernels. Local, Hartree and XC act on the total dense density n~ + n_aug, and kinetic acts on the wavefunctions. PAW enters only through D^PAW inside D^eff; the one-centre energies are strain-invariant at fixed rho_ij.
- Engine:
  - `stress::frozen_pass` builds the augmented fields once, through `forces::augmented_fields`. The force arithmetic is unchanged.
  - Records follow the MPI-DERIV block order. The augmentation part is reported as its own `augmentation` term.
  - Augmented runs take separate force and stress passes. The GD2 joint pass returns `None` for them; this is a cost choice, not a physics one.
  - Dual-grid stress needs the dense sphere under the strain reference. `ModelOptions::density_sphere` now honours `strain_reference`; this is bit-identical for single-grid runs, whose sphere already came from the wavefunction basis.
  - The ledger rows `uspp_overlap`, `uspp_augmentation` and `paw_one_center` are `stress_available = true`.
  - NC runs are bit-identical. NC dual-grid stress stays rejected; that combination has not been validated.
- CLI:
  - `[output] stress = true` and `[relax]` (ions, and ions_cell) are released for USPP and PAW.
  - Relaxation stays limited to unpolarized fixed occupations, as for NC. Augmented runs use the reference SCF from a fresh start at each step (`warm_start = false`): the warm-start transfer of a converged USPP state between geometries is not validated.
  - The variable-cell grid follows the dense sphere when the dual grid is active.
  - Crystal symmetry stays rejected for USPP/PAW, and the S5 combinations stay fail-closed.
- Gates: see `docs/validation/stress.md`, section "USPP and PAW stress (USPP-S4b)". The owner decision of 2026-12-07 (Richardson judgement for term-isolated FD) applies.

## S4c amendment (2026-12-08, USPP-S4 stage S4c, branch `claude-main/uspp-paw-s4c-oracles`)

QE 7.6 force and stress oracles and Lean L5. No engine, CLI or tolerance change. Evidence: `tests/reference/uspp-paw/s4c-oracles-2026-12-08/`.

- Oracle runs on dev08: displaced and displaced+strained Si, MgO, GaN and Fe (collinear, Fermi-Dirac), GBRV USPP and PSL 1.0.0 PAW, PBE; same UPF files, cell, positions, cutoffs, FFT grids, bands, smearing, full k mesh (symmetry off) and starting magnetization on both sides. BAANDI origin/main `41a8cea4`.
- Conventions verified per run before comparing: Ry -> Ha (printed against XML, 2.5e-9), kbar against Ry/Bohr^3, and the signs from central differences of QE's own energy (F = -dE/dR; sigma_QE = -(1/Omega) dE/deps, compression positive, against BAANDI's tensile-positive sigma).
- Results: forces 16/16 within 1e-4 Ha/Bohr (largest 2.3e-5, PAW Fe; it is BAANDI's egg-box net force, since QE returns zero-sum forces; with BAANDI's mean force removed at most 1.1e-6); stress 16/16 within 1e-5 Ha/Bohr^3 (largest 1.3e-7). Fe spin state identical (moments within 7.2e-5 mu_B).
- ABINIT 10.8.3 on dev08 cannot read GBRV USPP (UPF v1) or PSL PAW (UPF v2) files, so no ABINIT oracle exists for the same datasets; nothing was installed.
- Lean L5 in `BaandiMath.UsppPaw`: `generalized_hellmann_feynman` (d/dt<psi, H psi> = <psi, H' psi> - eps <psi, S' psi> from the eigen equation at t0 and the normalization for all t) and `uspp_force_kernel` (the exact `(D^eff - eps q)` kernel for H = H0 + P D P^H, S = 1 + P q P^H with moving projectors). Map rows in `docs/research/extensible-dft/formal-verification-map.md` section 1.10.
- Remaining before the Accepted status (owner decision): crystal symmetry for USPP/PAW and its full- vs reduced-mesh gates, warm-start relaxation of augmented runs, and the README validation block (managing session).

## USPP-RELAX-WARM amendment (2026-12-13, ticket `tickets/USPP-PAW-RELAX-WARM.md`, branch `claude-main/uspp-paw-relax-warm`)

Opt-in warm start of fixed- and variable-cell relaxation for USPP and PAW. Evidence: `tests/reference/uspp-paw/relax-warm-2026-12-13/`.

- Switch: `[relax] augmented_warm_start = false` (default). Off, every augmented step starts cold as in S4b (bit-identical records, checked against the `b6df0274` binary). It requires `warm_start = true` and is rejected by name without an augmented species or with `start_extrapolation`.
- The seeded k start is built at the new geometry (projectors, q_ij / S, Q_ij(G), D^0, PAW one-centre data); only the plane-wave coefficients are mapped (the NC `KSeed` rows; `in_cell` for frozen-Miller cells). `refscf::uspp::warm_start` S-orthonormalizes them with the new S (Loewdin) and rebuilds the start density (soft + n_aug), becsum and PAW rho_in from those orbitals; the previous density is not used. D^eff is rebuilt by the first map.
- Refusals carry the prefix `USPP/PAW warm start:` (k pools, symmetry, incompatible seed, orbital shape or non-finite values, failed S-orthonormalization, rebuilt density); `baandi relax` reruns the geometry cold and records the reason in `start_fallback`.
- Spin-polarized and Fermi-Dirac warm-start relaxation stay rejected (relaxation itself requires unpolarized fixed occupations; scope note in the ticket).
- Gates (cold vs warm on the same geometry path: 1e-10 Ha, 1e-6 Ha/Bohr, 1e-8 Ha/Bohr^3; bad seeds by name; FD 1e-6 synthetic / 1e-4 real) and their numbers: ticket and evidence README.
