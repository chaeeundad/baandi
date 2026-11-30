# Track C Theory & Architecture: Electrostatic QM/MM, DFT-CES(2) Grid Coupling, and Subtractive QM/MLIP

- **ADR**: [ADR 0064](../../decisions/0064-qmmm-dft-ces-and-subtractive-embedding-seam.md)
- **Branch**: `trackb/qmmm-dft-ces` (branched from `main = c48696dc`, merged with `998952ca`)
- **Formal Proofs**: `formal/BaandiMath/BaandiMath/Embedding.lean`

## 1. Unified Electrostatic Sign & Unit Contract

All internal quantities use Hartree atomic units ($e = m_e = \hbar = 4\pi\varepsilon_0 = 1$) and BAANDI's compile-time sign wrappers (`dft-units/src/lib.rs`):
- Valence electron number density $n_e(\mathbf{r}) \ge 0$ ($\mathrm{Bohr}^{-3}$), electric charge density $\rho_e(\mathbf{r}) = -n_e(\mathbf{r})$.
- `ElectrostaticPotentialHaPerE` ($\phi$, $\mathrm{Ha}/e$): potential energy of a $+1e$ probe satisfying $-\nabla^2\phi = 4\pi\rho_{\mathrm{charge}}$.
- `ElectronPotentialEnergyHa` ($U_{\mathrm{el}} = -\phi$, $\mathrm{Ha}$): potential energy of an electron ($-1e$) added directly to $V_{\mathrm{eff}}(\mathbf{r})$.

## 2. Pillar 1 — Periodic Electrostatic Embedding QM/MM

Given MM sites $\{q_a, \mathbf{R}_a, \sigma_a\}_{a=1}^{N_{\mathrm{MM}}}$ with Gaussian smearing width $\sigma_a \ge 0$ (Bohr; $\sigma_a = 0$ is the point-charge limit in the fixed density sphere $\mathcal{B}_{\mathrm{dens}}$):
- Zero-mean reciprocal MM potential (even-axis Nyquist modes zeroed):
  $$\tilde{\phi}_{\mathrm{MM}}(\mathbf{G}) = \frac{4\pi}{\Omega G^2}\sum_a q_a e^{-\sigma_a^2 G^2/2} e^{-i\mathbf{G}\cdot\mathbf{R}_a} \quad (\mathbf{G} \in \mathcal{B}_{\mathrm{dens}}\setminus\{\mathbf{0}\}).$$
- Smearing-reconciled potential and electron energy:
  $$\alpha_{\mathrm{MM}}^{\mathrm{sm}} = \frac{2\pi}{\Omega}\sum_a q_a\sigma_a^2, \qquad V_{\mathrm{MM}}(\mathbf{r}) = -\tilde{\phi}_{\mathrm{MM}}(\mathbf{r}) + \alpha_{\mathrm{MM}}^{\mathrm{sm}}.$$
- Electron–MM energy: $E_{\mathrm{el\text{-}MM}} = \Delta V \sum_{\mathbf{r}} n_e(\mathbf{r}) V_{\mathrm{MM}}(\mathbf{r})$.
- QM-ion–MM-site Ewald cross-energy (MM–MM and QM–QM excluded, strictly $\eta$-independent):
  $$E_{\mathrm{ion\text{-}MM}} = \sum_{I,a,\mathbf{L}} Z_I q_a \frac{\operatorname{erfc}(\eta r_{Ia\mathbf{L}}) - \operatorname{erfc}(r_{Ia\mathbf{L}}/(\sqrt{2}\sigma_a))}{r_{Ia\mathbf{L}}} + \frac{4\pi}{\Omega}\sum_{\mathbf{G}\ne\mathbf{0}} \frac{e^{-G^2/(4\eta^2)}}{G^2}\operatorname{Re}[S_{\mathrm{QM}}^*(\mathbf{G}) S_{\mathrm{MM}}(\mathbf{G})] - \frac{\pi Q_{\mathrm{ion}} Q_{\mathrm{MM}}}{\Omega\eta^2}.$$
- Analytic forces: $\mathbf{F}_I^{\mathrm{ion\text{-}MM}} = -\partial E_{\mathrm{ion\text{-}MM}}/\partial\mathbf{R}_I$ and $\mathbf{F}_a^{\mathrm{MM}} = \mathbf{F}_a^{\mathrm{el\text{-}MM}} + \mathbf{F}_a^{\mathrm{ion\text{-}MM}}$ satisfy exact pairwise cancellation and global Newton's third law $\sum_I \mathbf{F}_I^{\mathrm{QM}} + \sum_a \mathbf{F}_a^{\mathrm{MM}} = \mathbf{0}$.

## 3. Pillar 2 — DFT-CES / DFT-CES2 3D Grid Coupling

Given exact-FFT-grid inputs $\rho_{\mathrm{MM}}(\mathbf{r})$ ($e/\mathrm{Bohr}^3$) and optional $V_{\mathrm{Pauli}}(\mathbf{r})$ ($\mathrm{Ha}$):
- Spectral Poisson solve: $\phi_{\mathrm{MM}}(\mathbf{G}\ne\mathbf{0}) = \frac{4\pi}{G^2}\rho_{\mathrm{MM}}(\mathbf{G})$ (zero-mean, even-Nyquist zeroed).
- Variational electron potential: $V_{\mathrm{KS}}^{\mathrm{grid}}(\mathbf{r}) = -\phi_{\mathrm{MM}}(\mathbf{r}) + V_{\mathrm{Pauli}}(\mathbf{r})$.
- Exact spectral QM-ion coupling and force:
  $$E_{\mathrm{ion\text{-}MM}}^{\mathrm{grid}} = \sum_I Z_I \sum_{\mathbf{G}} \operatorname{Re}[\phi_{\mathrm{MM}}^*(\mathbf{G}) e^{-i\mathbf{G}\cdot\mathbf{R}_I}], \qquad \mathbf{F}_I^{\mathrm{ion\text{-}MM,grid}} = -Z_I \sum_{\mathbf{G}} \mathbf{G}\operatorname{Im}[\phi_{\mathrm{MM}}^*(\mathbf{G}) e^{-i\mathbf{G}\cdot\mathbf{R}_I}].$$
- Exported QM fields for MD: zero-mean electrostatic potential $\phi_{\mathrm{QM}}(\mathbf{r}) = -(V_H(\mathbf{r}) + V_{\mathrm{ion}}^{\mathrm{loc}}(\mathbf{r}) - \overline{V_{\mathrm{ion}}^{\mathrm{loc}}})$ (`ElectrostaticPotentialHaPerE`, strictly excluding $V_{\mathrm{xc}}$) and electron density $n_e(\mathbf{r})$ in Gaussian `.cube` format (Bohr, z-fastest, 17 digits).

## 4. Pillar 3 — Subtractive QM/MLIP & Link-Atom Embedding

With boundary link atoms $\mathbf{R}_{L_\ell} = (1 - g_\ell)\mathbf{R}_{Q_\ell} + g_\ell \mathbf{R}_{M_\ell}$ (minimum-image unwrapped under PBC):
$$E_{\mathrm{tot}} = E_{\mathrm{low}}(\mathbf{R}_{\mathrm{full}}) + E_{\mathrm{high}}(\mathbf{R}_{\mathrm{core}}) - E_{\mathrm{low}}(\mathbf{R}_{\mathrm{core}}),$$
$$\mathbf{F}_I^{\mathrm{tot}} = \mathbf{F}_I^{\mathrm{low,full}} + \Delta\mathbf{F}_I^{\mathrm{core}} + \sum_{\ell:Q_\ell=I}(1-g_\ell)\Delta\mathbf{F}_{L_\ell}^{\mathrm{core}}, \qquad \mathbf{F}_J^{\mathrm{tot}} = \mathbf{F}_J^{\mathrm{low,full}} + \sum_{\ell:M_\ell=J} g_\ell\Delta\mathbf{F}_{L_\ell}^{\mathrm{core}}.$$
Conserves both total linear momentum and total 3D torque identically.

## 5. Verification Ladder (L1–L5)

- **L1 (Lean 4 Formal Proofs)**: 6 theorems in `formal/BaandiMath/BaandiMath/Embedding.lean`, audited via `scripts/check_lean.sh` (zero `sorry`, allowlist `{propext, Classical.choice, Quot.sound}`).
- **L2 (Unit & Analytic Checks)**: Ewald $\eta$-independence, MM–MM exclusion, coincident-site guard, $\sigma_a$-invariance outside MM cores (neutral & charged QM), DFT-CES spectral force vs FD ($< 10^{-11}$ Ha/Bohr), Gaussian `.cube` round-trip ($< 10^{-15}$), subtractive link-atom FD force + linear/angular momentum conservation ($< 10^{-12}$).
- **L3 (End-to-End SCF Integration Tests)**: Gamma-real & complex-k SCF with point/Gaussian MM charges + DFT-CES 3D grids, QM-ion & MM-site finite-difference force checks ($< 10^{-6}$ Ha/Bohr), Newton's 3rd law ($\|\sum \mathbf{F}^{\mathrm{QM}} + \sum \mathbf{F}^{\mathrm{MM}}\| < 10^{-5}$), zero-embedding bit-exactness, fail-closed guards (solvation/GC/symmetry/stress/strict-oracle/v1-checkpoint), MPI $P=1$ vs $P=4$ parity.
- **L4/L5 (`dev08` Real PseudoDojo PBE Benchmarks & Full Gate)**:
  - Suite A: Off-path zero regression on `Si8` & `H2O` (bit-exact `dE = 0`, `dF = 0`, zero embedding JSON keys).
  - Suite B: Real PseudoDojo PBE `H2O` polarized by MM TIP3P-like water / point-charge dipole + DFT-CES(2) 3D grid coupling ($\rho_{\mathrm{MM}}$ + $V_{\mathrm{Pauli}}$) with QM/MM FD forces, Newton's 3rd law, `.cube` $\phi_{\mathrm{QM}}$ round-trip, MPI `P=4` parity, and subtractive QM/MLIP link-atom verification.
  - Full `dev08` `gate.sh` (`hard=0 new=0`).
