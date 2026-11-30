# Track A Theory & Architecture: Joint Variational PW + AO Mixed-Basis Solver (ADR 0065)

- **ADR**: [ADR 0065](../../decisions/0065-pw-ao-mixed-basis-solver-seam.md)
- **Branch**: `trackb/pw-ao-mixed-basis` (issue #53, coordinated under #31)
- **Units**: Hartree atomic units ($\hbar = m_e = e = 1$; Bohr, Hartree, cell volume $\Omega$).

## 1. Mathematical Formulation

### 1.1 Nested Augmentation Subspaces & PW-Complement Projection

Given primary plane-wave cutoff $E_{\mathrm{cut,PW}}$ and augmentation cutoff $E_{\mathrm{cut,aug}} > E_{\mathrm{cut,PW}}$ (both in Hartree) at Bloch wavevector $\mathbf{k}$:

$$\mathcal{G}_{\mathrm{PW}}(\mathbf{k}) = \left\{\mathbf{G} : \tfrac{1}{2}|\mathbf{k}+\mathbf{G}|^2 \le E_{\mathrm{cut,PW}}\right\}, \qquad \mathcal{G}_{\mathrm{aug}}(\mathbf{k}) = \left\{\mathbf{G} : \tfrac{1}{2}|\mathbf{k}+\mathbf{G}|^2 \le E_{\mathrm{cut,aug}}\right\},$$
$$\mathcal{G}_{\mathrm{comp}}(\mathbf{k}) = \mathcal{G}_{\mathrm{aug}}(\mathbf{k}) \setminus \mathcal{G}_{\mathrm{PW}}(\mathbf{k}).$$

Localized atomic orbitals centered on atom $I$ at $\mathbf{R}_I$ are evaluated in reciprocal space using BAANDI's ADR 0059 / `refstart.rs` Fourier convention:

$$\phi_\mu(\mathbf{k}+\mathbf{G}) = (-i)^l e^{-i(\mathbf{k}+\mathbf{G})\cdot \mathbf{R}_I}\,\Omega^{-1/2}\,f_{\alpha,l}(|\mathbf{k}+\mathbf{G}|)\,Y_{lm}(\widehat{\mathbf{k}+\mathbf{G}}), \qquad f_{\alpha,l}(q) = 4\pi \int_0^\infty r\,\chi_{\alpha,l}(r)\,j_l(qr)\,dr,$$

with radial wavefunctions normalized to $\int_0^\infty |\chi_{\alpha,l}(r)|^2\,dr = 1$. Restricting to $\mathcal{G}_{\mathrm{comp}}(\mathbf{k})$ computes the exact PW-orthogonalized complement $|\tilde{\phi}_\mu(\mathbf{k})\rangle = (I - P_{\mathrm{PW}})|\phi_\mu(\mathbf{k})\rangle$ with zero PW–AO cross-overlap:

$$B(\mathbf{k}) = [\iota_{\mathrm{PW}},\; \iota_{\mathrm{comp}}\tilde{\Phi}(\mathbf{k})], \qquad S_{\mathrm{raw}}(\mathbf{k}) = B(\mathbf{k})^\dagger B(\mathbf{k}) = \begin{pmatrix} I_{N_{\mathrm{PW}}} & 0 \\ 0 & \tilde{S}(\mathbf{k}) \end{pmatrix}, \qquad \tilde{S}(\mathbf{k}) = \tilde{\Phi}^\dagger \tilde{\Phi}.$$

### 1.2 Orthonormalization & Kinetic-Canonical Preconditioning

Eigendecomposition $\tilde{S} = V\Lambda V^\dagger$ keeping modes $\mathcal{K} = \{a : \lambda_a > \tau_{\mathrm{svd}}\}$ gives $X_{\mathrm{can}} = V_+ \Lambda_+^{-1/2}$ and $\chi_{\mathrm{can}} = \tilde{\Phi} X_{\mathrm{can}}$. Rotating by the eigenvectors $W_\chi$ of $\chi_{\mathrm{can}}^\dagger T_{\mathrm{comp}} \chi_{\mathrm{can}}$ yields $X = X_{\mathrm{can}} W_\chi$ and $\chi = \chi_{\mathrm{can}} W_\chi$ with exact isometry $Q(\mathbf{k}) = [\iota_{\mathrm{PW}},\; \iota_{\mathrm{comp}}\chi(\mathbf{k})]$, $Q^\dagger Q = I_{N_{\mathrm{mixed}}}$, $\kappa_2(S_{\mathrm{mixed}}) = 1$, and exact diagonal kinetic preconditioning on both the PW and AO complement blocks.

### 1.3 AO Enrichment Modes

1. `pswfc`: normalized UPF `PP_PSWFC` channels ($l \le 3$).
2. `pswfc_radial_deriv`: `pswfc` plus exact $L^2$-orthogonal radial-dilation functions $\chi_{\alpha,l}^{(\mathrm{deriv})}(r) = r\chi'_{\alpha,l}(r) + \tfrac{1}{2}\chi_{\alpha,l}(r)$ whose exact Fourier–Bessel transform avoids numerical mesh differentiation:
   $$f_{\alpha,l}^{(\mathrm{deriv})}(q) = -\!\left(l + \frac{3}{2}\right) f_{\alpha,l}(q) + 4\pi q \int_0^\infty r^2 \chi_{\alpha,l}(r)\,j_{l+1}(qr)\,dr.$$
3. `contracted_gaussian`: analytic $r^{l+1} e^{-\alpha r^2}$ shells with closed-form transform $\propto q^l e^{-q^2/(4\alpha)}$ (enabling synthetic UPFs without `PP_PSWFC` and optional polarization shells).

### 1.4 Variational Monotonicity

Because $\mathcal{H}_{\mathrm{PW}}(\mathbf{k}) \subseteq \mathcal{V}_{\mathrm{mixed}}(\mathbf{k}) \subseteq \mathcal{H}_{\mathrm{aug}}(\mathbf{k})$ share the exact augmentation density grid $\mathcal{M}_{\mathrm{aug}}$ ($4E_{\mathrm{cut,aug}}$), both frozen-Hamiltonian band energies and self-consistent Kohn–Sham energies obey:

$$E_{\mathrm{KS,aug}}^{\mathrm{SCF}} \le E_{\mathrm{KS,mixed,deriv}}^{\mathrm{SCF}} \le E_{\mathrm{KS,mixed,pswfc}}^{\mathrm{SCF}} \le E_{\mathrm{KS,PW@aug\_grid}}^{\mathrm{SCF}}.$$

## 2. Exact Hellmann–Feynman + Pulay Forces

Let $|r_{n\mathbf{k}}\rangle = (H_{\mathrm{aug},\mathbf{k}} - \varepsilon_{n\mathbf{k}} I)|\psi_{n\mathbf{k}}\rangle$ ($Q^\dagger r_{n\mathbf{k}} = 0$).

- **Full-rank complement ($\lambda_{\min}(\tilde{S}) > \tau_{\mathrm{svd}}$)**: With raw AO complement coordinates $d_{\mathrm{raw},n\mathbf{k}} = X d_{n\mathbf{k}}$, the orthonormalization derivative $\partial_{R_{I,\alpha}} X$ lies strictly inside $\operatorname{col}(\chi)$ and vanishes against $|r_{n\mathbf{k}}\rangle$, leaving:
  $$F_{I,\alpha}^{\mathrm{Pulay}} = +2 \sum_{\mathbf{k}} w_{\mathbf{k}} \sum_n f_{n\mathbf{k}} \sum_{\mu \in I} \operatorname{Im}\!\left[ d_{\mathrm{raw},n\mathbf{k},\mu}^* \sum_{\mathbf{G} \in \mathcal{G}_{\mathrm{comp}}(\mathbf{k})} (k_\alpha + G_\alpha)\, \tilde{\phi}_\mu(\mathbf{k}+\mathbf{G})^*\, r_{n\mathbf{k}}(\mathbf{k}+\mathbf{G}) \right].$$
- **Rank-truncated complement ($\exists b : \lambda_b \le \tau_{\mathrm{svd}}$)**:
  - Default `truncation_force_policy = "fail_closed"` rejects non-null truncation ($\lambda_b > 10^{-24}$) whenever forces are requested.
  - Opt-in `truncation_force_policy = "exact_daleckii_krein"` adds the exact Kato / Daleckii–Krein projector-derivative correction:
    $$\Delta F_{I,\alpha}^{\mathrm{Pulay,trunc}} = -2\operatorname{Re}\sum_{\mathbf{k}} w_{\mathbf{k}} \sum_n f_{n\mathbf{k}} \sum_{a \in \mathcal{K}} \sum_{b \notin \mathcal{K}} \frac{d_{n\mathbf{k},a}^*\,\big(v_a^\dagger (\partial_{R_{I,\alpha}}\tilde{S}) v_b\big)}{(\lambda_a - \lambda_b)\sqrt{\lambda_a}} \,\langle \iota_{\mathrm{comp}}(\tilde{\Phi} v_b) \,|\, r_{n\mathbf{k}} \rangle.$$

## 3. Isolated Architecture & Verification Gates

- `crates/dft-physics/src/mixed_basis.rs`: `MixedBasisConfig`, `MixedBasisSpace`, `MixedBasisHamiltonian` (wrapping `dft_physics::hamiltonian::Hamiltonian` on `basis_aug` + `grid_aug`), mixed-basis block Davidson + dense solver, exact full-rank & Daleckii–Krein Pulay force evaluator.
- `crates/dft-engine/src/mixed_basis.rs`: isolated mixed-basis SCF & force driver dispatched cleanly from `refscf/api.rs` and `forces.rs` only when `options.mixed_basis.is_some()`.
- `crates/dft-cli/src/{config, preflight, driver_select, run, bands, checkpoint_io, finite_run, spin_run, relax}.rs`: `[mixed_basis]` TOML schema, fail-closed guards, and additive `results.json` telemetry.
- `formal/BaandiMath/BaandiMath/MixedBasis.lean`: 16 machine-checked Lean 4 theorems verified by `scripts/check_lean.sh`.

### Pre-Declared L1–L5 Gates
- **L1 (Lean 4)**: `scripts/check_lean.sh` exits 0 with all 16 `BaandiMath.MixedBasis` theorems checked (`sorry` = 0, custom axioms = 0).
- **L2 (`dft-physics::mixed_basis`)**: $\max|Q^\dagger Q - I| < 10^{-14}$; Davidson vs dense generalized $H_{\mathrm{raw}} c = \varepsilon S_{\mathrm{raw}} c$ within $< 10^{-12}$ Ha; frozen-$H$ band monotonicity; complete-complement limit $< 10^{-13}$; Daleckii–Krein truncated Pulay FD $< 10^{-9}$ Ha/Bohr.
- **L3 (`dft-engine --test mixed_basis_scf`)**: Off-path bit identity; zero-AO reduction $< 10^{-13}$ Ha; strict SCF variational monotonicity on common `aug` grid; Bregman `< 1e-9` Ha; full-SCF analytic vs central-FD force `< 1e-6` Ha/Bohr with non-trivial Pulay and Newton's 3rd law `< 1e-6` Ha/Bohr; k-mesh & Fermi–Dirac FD `< 1e-6` Ha/Bohr.
- **L4/L5 (`dev08` Real PseudoDojo PBE)**: Suite A off-path `|dE| == 0`, `max|dF| == 0`; Suite B `H2O` (`35 / 80 Ry`) strict variational ordering, high-$G$ error recovery $\ge 80\%$ (`pswfc`) / $\ge 90\%$ (`pswfc_radial_deriv`), FD force `< 5e-6` Ha/Bohr; Suite C hard solid (`MgO` or `Cu`, k-mesh) variational ordering, recovery, and FD force `< 5e-6` Ha/Bohr.
