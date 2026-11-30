# ADR 0064: Electrostatic QM/MM, DFT-CES(2) 3D Grid Coupling, and Subtractive QM/MLIP Seam (Track C)

- Status: **Proposed** (Gate 3 design locked on branch `research/track-c-qmmm-mlip-ces`; pending Gate 4 L1–L5 verification, `dev08` `gate.sh`, Lean 4 audit, and Gate 5 Research Lead merge approval).
- Scope: `dft-physics::embedding` (exact periodic QM/MM point/Gaussian charges, MM–QM Ewald cross-sum, analytic QM & MM reaction forces, DFT-CES(2) 3D grid Poisson/Pauli operator and spectral QM-ion forces), `dft-engine` (`ScfOptions::embedding`, `EnergyAudit::embedding`, `ForceResult::{embedding, mm_forces}`, `StartState::embedding`, `refscf/{map,k_map,electronic_map,driver,k_driver,electronic}`, `force_identity`, `forces`, `stress`), `dft-cli` (`[embedding]` TOML schema, strict Gaussian `.cube` reader, `"electrostatic_potential"` volumetric export, `preflight`, `driver_select`, `checkpoint_io`, additive `results.json`), `baandi-py` & `python/baandi/qmmm.py` (subtractive QM/MLIP + link-atom ASE calculator and DFT-CES(2) QM↔MD driver), `formal/BaandiMath/BaandiMath/Embedding.lean`.
- Relates to: [ADR 0017 (Coupling Commitments)](0017-coupling-commitments.md), [ADR 0021 (Volumetric Output)](0021-volumetric-output.md), [ADR 0033 (Derivative Ledger)](0033-grids-derivative-ledger.md), [ADR 0061 (Accepted)](0061-typed-electrostatics-and-solvation-seam.md), [ADR 0062 (Accepted)](0062-grand-canonical-dft-seam.md), [qmmm-dft-ces-theory-and-architecture.md](../research/extensible-dft/qmmm-dft-ces-theory-and-architecture.md), [decision-log.md](../research/extensible-dft/decision-log.md) (`D-017`, `D-019`).

## Context

Multiscale simulations of electrochemical interfaces, heterogeneous catalysis, and solvated biomolecules require coupling BAANDI's plane-wave Kohn–Sham DFT engine to classical environments and machine-learning interatomic potentials (MLIPs) across three tightly related regimes:

1. **Electrostatic Embedding QM/MM**: explicit classical point or Gaussian-smeared MM charges $\{q_a, \mathbf{R}_a, \sigma_a\}$ polarizing the periodic QM wavefunction, with spill-out suppression ($\sigma_a > 0$), MM–MM self-interaction strictly excluded, and exact Hellmann–Feynman forces on both QM ions and MM sites satisfying Newton's third law.
2. **DFT-CES / DFT-CES2 Mean-Field 3D Grid Coupling**: time-averaged MM charge density $\langle\rho_{\mathrm{MM}}(\mathbf{r})\rangle$ and optional Pauli/external potential $V_{\mathrm{Pauli}}(\mathbf{r})$ supplied on the exact QM FFT grid, paired with zero-mean QM electrostatic potential $\phi_{\mathrm{QM}}(\mathbf{r})$ (excluding $V_{\mathrm{xc}}$, per ADR 0017) and electron density $n_e(\mathbf{r})$ exported in Gaussian `.cube` format for iterative QM↔MD self-consistency.
3. **Subtractive QM/MLIP (ONIOM-style) with Link Atoms**: exact energy/force composition $E_{\mathrm{tot}}(\mathbf{R}_{\mathrm{full}}) = E_{\mathrm{low}}(\mathbf{R}_{\mathrm{full}}) + E_{\mathrm{high}}(\mathbf{R}_{\mathrm{core}}) - E_{\mathrm{low}}(\mathbf{R}_{\mathrm{core}})$ with affine link-atom coordinate mapping and chain-rule force projection conserving linear and angular momentum identically.

## Decision

### 1. Pure-Physics Embedding Core (`dft-physics::embedding`)
Add a self-contained, I/O-free module `crates/dft-physics/src/embedding.rs` using `dft_units::{ElectrostaticPotentialHaPerE, ElectronPotentialEnergyHa}` at every sign boundary:
- **MM Site Electrostatic Embedding (`MmCharge { charge_e, fractional_position, sigma_bohr }`)**:
  - Zero-mean reciprocal MM potential $\tilde{\phi}_{\mathrm{MM}}(\mathbf{G}) = \frac{4\pi}{\Omega G^2}\sum_a q_a e^{-\sigma_a^2 G^2/2} e^{-i\mathbf{G}\cdot\mathbf{R}_a}$ on $\mathbf{G} \in \mathcal{B}_{\mathrm{dens}}\setminus\{\mathbf{0}\}$ with even-axis Nyquist modes zeroed (exact real fields on skew cells, zero egg-box/aliasing).
  - Exact $G=0$ smearing reconciliation $\alpha_{\mathrm{MM}}^{\mathrm{sm}} = \frac{2\pi}{\Omega}\sum_a q_a \sigma_a^2$, yielding $V_{\mathrm{MM}}(\mathbf{r}) = -\tilde{\phi}_{\mathrm{MM}}(\mathbf{r}) + \alpha_{\mathrm{MM}}^{\mathrm{sm}}$ so energies and KS eigenvalues are strictly $\sigma_a$-independent outside MM cores for both neutral and charged QM cells.
  - Exact periodic Ewald QM-ion–MM-site cross-sum $E_{\mathrm{ion\text{-}MM}}$ (strictly excluding QM–QM and MM–MM; strictly $\eta$-independent, with exact $-\frac{\pi Q_{\mathrm{ion}} Q_{\mathrm{MM}}}{\Omega\eta^2}$ background cross-term and Gaussian short-range correction $-\operatorname{erfc}(r/(\sqrt{2}\sigma_a))/r$).
  - Analytic Hellmann–Feynman QM-ion forces $\mathbf{F}_I^{\mathrm{ion\text{-}MM}}$ and MM reaction forces $\mathbf{F}_a^{\mathrm{MM}} = \mathbf{F}_a^{\mathrm{el\text{-}MM}} + \mathbf{F}_a^{\mathrm{ion\text{-}MM}}$, preserving term-by-term pairwise cancellation and global Newton's third law $\sum_I \mathbf{F}_I^{\mathrm{QM}} + \sum_a \mathbf{F}_a^{\mathrm{MM}} = \mathbf{0}$.
- **DFT-CES / DFT-CES2 3D Grid Coupling (`CesGridInput { dims, rho_mm, v_pauli }`)**:
  - Spectral Poisson solve $-\nabla^2\phi_{\mathrm{MM}} = 4\pi(\rho_{\mathrm{MM}} - \bar{\rho}_{\mathrm{MM}})$ with $\mathbf{G}=\mathbf{0}$ and even-axis Nyquist zeroed; electron potential $V_{\mathrm{KS}}^{\mathrm{grid}} = -\phi_{\mathrm{MM}} + V_{\mathrm{Pauli}}$ (preserving $V_{\mathrm{Pauli}}(\mathbf{G}=\mathbf{0})$).
  - Exact spectral Fourier interpolation for $E_{\mathrm{ion\text{-}MM}}^{\mathrm{grid}} = \sum_I Z_I \phi_{\mathrm{MM}}(\mathbf{R}_I)$ and analytic spectral QM ionic force $\mathbf{F}_I^{\mathrm{ion\text{-}MM,grid}} = -Z_I\nabla\phi_{\mathrm{MM}}(\mathbf{R}_I)$ (zero grid-interpolation error).
- **Combined Embedding**: Both `mm_charges` and `ces_grid` may be active individually or together; their potentials, energies, and forces superpose linearly.

### 2. Zero-Regression Engine Seam (`dft-engine`)
- Add `pub embedding: Option<Box<EmbeddingConfig>>` to `ScfOptions` (default `None`).
- Store static precomputed `pub embedding: Option<Box<EmbeddingState>>` on `StartState` (distributed on `StartFields` owned planes via `fields.plane_offsets()` — identical semantics for $P=1$ and $P>1$ MPI), keeping `state.ionic` completely pure so pure-PW `local`, `local_zero_mode`, and `forces::local_or_core_cached` are untouched.
- Add `v_ext_planes` into `potential = ionic + hxc + v_ext` (outside `hxc` double counting) in `refstart.rs`, `refscf/map.rs`, `refscf/k_map.rs`, and `refscf/electronic_map.rs`. Because $E_{\mathrm{el,ext}}[n] = \int n V_{\mathrm{ext}}\,d\mathbf{r}$ is strictly linear in $n$, its Bregman remainder is identically zero and `band_form`, `harris_foulkes`, and `variational` energy audits remain exact by adding static `e_ion_ext_ha`.
- Add `pub embedding: Option<EmbeddingEnergyLedger>` to `EnergyAudit` (`el_mm_ha`, `ion_mm_ha`, `pauli_ha`, `total_ha`) and `pub embedding: Option<Vec<[f64; 3]>>` + `pub mm_forces: Option<Vec<[f64; 3]>>` to `ForceResult`.
- Record bit-exact `EmbeddingIdentity` (including SHA-256 digest of any 3D grid) in `ModelDescription`.
- **Fail-closed guards (ADR 0017 #2)**:
  - Reject `[embedding]` combined with `[solvation]` or fixed-$\mu$ GC-DFT at preflight and engine entry (prevents unscreened QM–MM next to screened QM–QM until a coupled LPB+MM dielectric RHS is explicitly implemented).
  - Reject non-trivial crystal symmetry (`symmetry.mode = "auto"` or non-identity ops) when `[embedding]` is active so asymmetric MM/grid fields are never silently symmetrized away.
  - Reject `stress` when `[embedding]` is active (`stress_available = false`), reject legacy `StrictOracle` driver, and fail closed on v1 checkpoints.

### 3. Additive CLI, `.cube` I/O, `baandi-py`, and Subtractive QM/MLIP (`dft-cli`, `baandi-py`, `python/baandi/`)
- Add optional `[embedding]` table (`#[serde(deny_unknown_fields)]`) supporting `mm_charges` (fractional or Bohr Cartesian + `charge_e` + optional `sigma_bohr`), `rho_mm_cube`, and `v_pauli_cube`.
- Add a strict Gaussian `.cube` reader in `dft-cli::volumetric_out` validating grid dimensions, cell voxel match ($10^{-10}$ Bohr), origin, and finite values, plus `"electrostatic_potential"` (zero-mean $\phi_{\mathrm{QM}} = -(V_H + V_{\mathrm{ion}}^{\mathrm{loc}} - \overline{V_{\mathrm{ion}}^{\mathrm{loc}}})$, excluding $V_{\mathrm{xc}}$) in `[output.volumetric]`.
- Emit `"embedding"` in `results.json` (`energies.embedding`, `forces.per_term.embedding`, `forces.mm_forces`, `forces.derivative_ledger`) ONLY when active.
- Extend `baandi-py` (`Options`/`Session`/`Result`) with functional selection, embedding configuration, `mm_forces`, and `electrostatic_potential` export, and provide `python/baandi/qmmm.py` implementing:
  1. `SubtractiveQMMM` ASE `Calculator` (ONIOM/QM-MLIP with PBC-aware affine link-atom projection and optional electrostatic embedding), and
  2. `DftCesDriver` (mean-field QM↔MD outer fixed-point loop with separate inner/outer convergence checks, linear/DIIS grid mixing, and double-counting-free free-energy accounting).

### 4. Formal Verification (`formal/BaandiMath/BaandiMath/Embedding.lean`)
Machine-check the six core algebraic & variational theorems in Lean 4 (zero `sorry`, zero custom axioms, audited via `scripts/check_lean.sh`).

## Consequences

- Zero changes to frozen files (`Cargo.toml`, `ownership.toml`, `docs/physics-conventions.md`, `docs/schemas/`, `AGENTS.md`).
- Zero behavioral or performance changes to pure-PW, Phase B1 solvation, or Phase B2 GC-DFT paths when `[embedding]` is absent (`Option::None`).
- All three Track C pillars (point/Gaussian QM/MM, DFT-CES/DFT-CES2 3D grid coupling, and subtractive QM/MLIP) share one unified, typed, MPI-consistent seam.
