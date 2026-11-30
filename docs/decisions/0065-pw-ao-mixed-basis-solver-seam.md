# ADR 0065: Joint Variational PW + AO Mixed-Basis Solver Seam (Track A)

- **Status**: Proposed (Track A implementation on `trackb/pw-ao-mixed-basis`, issue #53, coordinated under #31)
- **Date**: 2026-11-30
- **Relates to**: ADR 0047 (single reference SCF path), ADR 0059 (UPF atomic-orbital Fourier/harmonic conventions), ADR 0061 (solvation seam), ADR 0062 (GC-DFT seam), ADR 0064 (Track C embedding seam), `docs/research/extensible-dft/pw-ao-mixed-basis-theory-and-architecture.md`
- **Scope**: `dft-physics::mixed_basis`, `dft-engine::mixed_basis`, `dft-cli` (`[mixed_basis]`), `formal/BaandiMath/BaandiMath/MixedBasis.lean`

## Context

Hard norm-conserving pseudopotentials (such as first-row 2p elements `O`, `N`, `F` and 3d transition metals `Ti`, `Fe`, `Cu`) require high plane-wave cutoffs (`70–100 Ry`) primarily to represent localized atomic-like oscillations near the ionic cores. Naive mixed plane-wave + atomic-orbital (PW + AO) bases suffer from severe PW–AO linear dependence ($\kappa_2(S) \gg 10^{10}$) as the PW cutoff grows and require invasive changes to orthonormal ($S = I$) plane-wave eigensolvers.

BAANDI's architecture policy (`docs/research/extensible-dft/triage-report.md` Q6) further requires that any Track A mixed-basis solver remain strictly isolated from pure-PW hot paths (`DistributedRealHamiltonian`, `DistributedComplexHamiltonian`, `ref_davidson*`, `KeptHx`, `EnergyAudit`) with bit-identical off-path execution when `[mixed_basis]` is omitted.

## Decision

### 1. Augmented-Sphere PW + PW-Orthogonalized AO Complement Basis

For cutoffs $0 < E_{\mathrm{cut,PW}} < E_{\mathrm{cut,aug}}$ (Hartree) at Bloch wavevector $\mathbf{k}$, partition the augmentation plane-wave sphere into $\mathcal{G}_{\mathrm{aug}}(\mathbf{k}) = \mathcal{G}_{\mathrm{PW}}(\mathbf{k}) \sqcup \mathcal{G}_{\mathrm{comp}}(\mathbf{k})$. Atom-centered localized orbitals $\phi_\mu(\mathbf{k}+\mathbf{G})$ are evaluated on the complement shell $\mathcal{G}_{\mathrm{comp}}(\mathbf{k})$ using BAANDI's exact UPF radial transform (`dft_upf::radial`) and real spherical harmonic conventions (ADR 0059), forming the PW-orthogonalized complement $\tilde{\Phi}(\mathbf{k}) = (I - P_{\mathrm{PW}})\Phi(\mathbf{k})$.

Three typed `AoEnrichmentMode` options are provided:
- `pswfc` (default): normalized UPF `PP_PSWFC` valence/semicore radial channels ($l \le 3$).
- `pswfc_radial_deriv`: `pswfc` plus exact $L^2$-orthogonal radial-breathing dilation channels $f_{\alpha,l}^{(\mathrm{deriv})}(q) = -(l + \tfrac{3}{2}) f_{\alpha,l}(q) + 4\pi q \int_0^\infty r^2 \chi_{\alpha,l}(r) j_{l+1}(qr)\,dr$ (zero noisy mesh differentiation).
- `contracted_gaussian`: analytic $r^{l+1} e^{-\alpha r^2}$ shells with closed-form Fourier–Bessel transform (for synthetic potentials without `PP_PSWFC` and optional polarization shells).

The tiny $N_{\mathrm{AO}} \times N_{\mathrm{AO}}$ complement Gram matrix $\tilde{S}(\mathbf{k}) = \tilde{\Phi}^\dagger \tilde{\Phi}$ is canonically orthonormalized ($\lambda_a > \tau_{\mathrm{svd}}$, default $10^{-10}$) and rotated into the kinetic-canonical gauge (diagonalizing $\chi^\dagger T_{\mathrm{comp}} \chi$), producing an exact isometric embedding $Q(\mathbf{k}) = [\iota_{\mathrm{PW}},\; \iota_{\mathrm{comp}}\chi(\mathbf{k})]$ satisfying:
- $Q^\dagger Q = I_{N_{\mathrm{mixed}}}$ ($\kappa_2(S_{\mathrm{mixed}}) = 1$ identically),
- strict variational nesting $\mathcal{H}_{\mathrm{PW}}(\mathbf{k}) \subseteq \mathcal{V}_{\mathrm{mixed}}(\mathbf{k}) \subseteq \mathcal{H}_{\mathrm{aug}}(\mathbf{k})$, guaranteeing
  $$E_{\mathrm{KS,aug}}^{\mathrm{SCF}} \le E_{\mathrm{KS,mixed}}^{\mathrm{SCF}} \le E_{\mathrm{KS,PW@aug\_grid}}^{\mathrm{SCF}}$$
  and monotonic improvement as AO enrichment is added,
- exact reduction to pure PW when $N_{\mathrm{AO}} = 0$.

### 2. Zero-Duplication Augmentation Hamiltonian & Isolated Engine Seam

`dft_physics::mixed_basis::MixedBasisHamiltonian` wraps an augmentation-cutoff `dft_physics::hamiltonian::Hamiltonian` directly (reusing BAANDI's exact FFT, $V_{\mathrm{loc}}$, $V_{\mathrm{nl}}$, Hartree, XC, NLCC, Ewald, and ionic force routines on the augmentation grid with zero duplication). The engine dispatches opt-in `ScfOptions::mixed_basis: Option<Box<MixedBasisConfig>>` at the top of `refscf::api::run_request` and `forces::forces` to `crates/dft-engine/src/mixed_basis.rs`, leaving all pure-PW hot paths and `EnergyAudit` completely untouched.

### 3. Exact Hellmann–Feynman + Pulay Forces & Fail-Closed Truncation Policy

Total ionic forces sum the augmentation-grid Hellmann–Feynman terms (`ewald + local + nonlocal + core`) and the exact analytic Pulay force:
- When $\tilde{S}(\mathbf{k})$ is full-rank ($N_{\mathrm{AO}}^{\mathrm{eff}} = N_{\mathrm{AO}}$), converting to raw complement coordinates $d_{\mathrm{raw}} = X d$ eliminates all basis-orthonormalization derivatives ($\partial \tilde{S}^{-1/2}$) identically:
  $$F_{I,\alpha}^{\mathrm{Pulay}} = +2 \sum_{\mathbf{k}} w_{\mathbf{k}} \sum_n f_{n\mathbf{k}} \sum_{\mu \in I} \operatorname{Im}\!\left[ d_{\mathrm{raw},n\mathbf{k},\mu}^* \sum_{\mathbf{G} \in \mathcal{G}_{\mathrm{comp}}(\mathbf{k})} (k_\alpha + G_\alpha)\, \tilde{\phi}_\mu(\mathbf{k}+\mathbf{G})^*\, r_{n\mathbf{k}}(\mathbf{k}+\mathbf{G}) \right],$$
  where $|r_{n\mathbf{k}}\rangle = (H_{\mathrm{aug},\mathbf{k}} - \varepsilon_{n\mathbf{k}} I)|\psi_{n\mathbf{k}}\rangle$.
- When non-null modes ($\lambda_b > 10^{-24}$) are truncated by $\tau_{\mathrm{svd}}$, the default `truncation_force_policy = "fail_closed"` rejects force evaluation explicitly; opt-in `truncation_force_policy = "exact_daleckii_krein"` adds the exact Kato/Daleckii–Krein projector-derivative correction $\Delta F^{\mathrm{Pulay,trunc}}$.
- `ForceResult` adds `pulay: Option<Vec<[f64; 3]>>` and appends a `"pulay"` `DerivativeEntry` (`force_available = true`, `stress_available = false`).

### 4. Fail-Closed Compatibility Matrix (Phase 1)

When `[mixed_basis]` is present, preflight and runtime explicitly reject: `[solvation]`, `[embedding]`, fixed chemical potential (GC-DFT), `symmetry.mode != "off"`, `output.stress = true` (and variable-cell relaxation), `StrictOracle`, collinear spin, checkpoints save/resume, and post-SCF response/band commands (`bands`, `dos`, `nscf`, `subspace`, `crpa`). Fixed-cell ionic relaxation (`mode = "ions"`) is supported with atomic-start per step.

## Consequences

- Zero edits to frozen files (`Cargo.toml`, `ownership.toml`, `docs/physics-conventions.md`, `docs/schemas/`, `AGENTS.md`, `rust-toolchain.toml`) and zero new crate dependencies.
- Bit-identical off-path execution when `[mixed_basis]` is omitted (`mixed_basis = None`).
- Exact machine-checked Lean 4 verification of all variational, orthogonality, conditioning, Pulay, Daleckii–Krein, and momentum-conservation identities in `formal/BaandiMath/BaandiMath/MixedBasis.lean`.
