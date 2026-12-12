# NEGF Phase 4 Roadmap: Self-Consistent Electrostatics, Open-Boundary DFT, Non-Orthogonal Basis, and Spin/SOC

- **Status:** Future architecture & staged dependency roadmap (**NOT implemented in Phases 1–3**).
- **Written by:** `negf-spec-lean` (Antigravity, Lane A specification & architecture).
- **Relates to:** Issue `#222`, [`docs/research/negf-phase1-design.md`](negf-phase1-design.md) (Phase 1), [`docs/research/negf-phase2-design.md`](negf-phase2-design.md) (P2a), [`docs/research/negf-phase2b-design.md`](negf-phase2b-design.md) (P2b), [`docs/research/negf-phase3-design.md`](negf-phase3-design.md) (P3 fixed-$H$ finite-bias $I(V)$).

---

## 1. Honest Scope Boundary: What Phases 1–3 Deliver vs What Requires Phase 4

Phases 1–3 deliver a verified, formally audited coherent transport stack in `crates/dft-negf` and `crates/dft-cli`:
- **Phase 1 (`#223`):** Nearest-neighbor principal-layer two-terminal Caroli solver (`greens.rs`, `two_terminal.rs`), verified against analytic oracles, Kwant 1.5.0, and TBtrans (SIESTA 5.4.2).
- **Phase 2a (`ff8589cc`):** Exact $H(\mathbf{R}) \to (H_{00}, H_{01})$ principal-layer packing with single `1/g(R)`, transverse $\mathbf{k}_\perp$ folding, folded-band parity gate, and BAANDI `subspace` / Wannier90 `*_hr.dat` / `*_htB.dat` CLI integration.
- **Phase 2b (`16481763`):** Separate-supercell device junction with Frobenius-optimal global scalar alignment, fail-closed $H_{00} / H_{01} / \text{range} / \text{wrap}$ verification, optional unitary gauge, and mandatory pristine zero-reflection gate.
- **Phase 3 (current):** Fixed-Hamiltonian (`fixed_h_landauer_non_self_consistent`) finite-bias Landauer–Büttiker current $I(V, T_L, T_R)$ and differential conductance $dI/dV$.

The following four capabilities lie **outside** Phases 1–3 and define the staged Phase 4 roadmap. No public claim of support for any item below may be made until its own ADR, Lean 4 formal proofs, numerical gates, and independent external oracles pass and merge.

---

## 2. Staged Phase 4 Architecture & Dependency Graph

```text
Phase 3 (fixed-H orthonormal spinless/single-channel Landauer I-V)
  │
  ├── Stage 4A: Non-orthogonal basis S(R) != I
  │     └── Generalized resolvent (z S - H - Sigma)^-1, generalized surface Dyson,
  │         generalized mode pencil (H01 - E S01) l^2 - (E S00 - H00) l + (H01^H - E S01^H) = 0
  │
  ├── Stage 4B: Collinear spin-resolved & Non-collinear / SOC (2-spinor) transport
  │     └── Spin-resolved I_up(V), I_down(V), TMR, spin-mixing 2x2 spinor blocks
  │
  ├── Stage 4C: Nonequilibrium density matrix (equilibrium contour + bias-window Keldysh G^<)
  │     └── Complex-plane Ozaki/Fermi-pole contour for rho_eq + real-axis G^R Gamma_L/R G^A for delta_rho_neq
  │
  └── Stage 4D: Self-consistent Poisson–NEGF electrostatics & open-boundary DFT
        ├── Mixed Dirichlet (lead boundaries: V_H(z_L) = +alpha V, V_H(z_R) = -(1-alpha) V) +
        │   periodic transverse (x, y) 3D Poisson solver
        ├── Hartree/KS potential update V_eff[rho_eq + delta_rho_neq] + Anderson/Pulay mixing
        └── Self-consistent charge neutrality, current conservation under bias, and
            independent TranSIESTA / TBtrans finite-bias oracle validation
```

### Stage 4A — Non-Orthogonal Localized Basis $S(\mathbf{R}) \ne I$
- **Motivation:** Enables direct consumption of LCAO / SIESTA / atomic-orbital Hamiltonians (`TSHS` / non-Loewdin projected bases) without requiring prior Loewdin orthogonalization (which can lengthen real-space hopping range).
- **Core changes (`crates/dft-negf`):**
  - Extend `Lead` and `TwoTerminalSystem` (or add `GeneralizedLead` / `GeneralizedSystem`) with Hermitian positive-definite overlap blocks $(S_{00}, S_{01}, S_D, S_{LD}, S_{DR})$, validated fail-closed for SPD ($\lambda_{\min}(S(\mathbf{k})) > \tau_S > 0$).
  - Replace $z I - H$ with $z S - H$ in `greens` resolvents, surface Dyson residual $\|(z S_{00} - H_{00} - (H_{01} - z S_{01}) g (H_{01}^\dagger - z S_{01}^\dagger)) g - I\|_F / \sqrt{n}$, and the generalized mode pencil.
- **Required Lean 4 proofs:** Congruence invariance under Löwdin transformation $S^{-1/2} H S^{-1/2}$ proving identical Caroli transmission $T(E)$ between the generalized $(H, S)$ formulation and its orthogonalized counterpart.
- **Independent oracles:** Direct Löwdin orthogonalization cross-check ($\le 10^{-10}$) + SIESTA/TBtrans non-orthogonal `TSHS` reference.

### Stage 4B — Collinear Spin & Non-Collinear / SOC Transport
- **Motivation:** Magnetic tunnel junctions (Fe/MgO/Fe TMR), spin-polarized defects, and heavy-element SOC channels.
- **Prerequisites:** BAANDI collinear spin `subspace` (already supported per ADR 0059 Amendment A3: `subspace_up_hr.dat`, `subspace_down_hr.dat`) for 4B-1; BAANDI non-collinear / SOC SCF + 2-spinor Wannier projection for 4B-2.
- **Core changes:**
  - **4B-1 (Collinear):** Paired `(up, down)` transport driver invoking P2a/P2b/P3 with `g_s = 1` per channel, reporting $T_\uparrow(E), T_\downarrow(E)$, $I_\uparrow(V), I_\downarrow(V)$, spin polarization $P = (I_\uparrow - I_\downarrow)/(I_\uparrow + I_\downarrow)$, and tunnel magnetoresistance (TMR).
  - **4B-2 (Non-collinear / SOC):** $2 N_{\text{orb}} \times 2 N_{\text{orb}}$ spinor blocks with broken spin-rotation symmetry (preserving TRS for pure SOC without magnetism, breaking both for magnetic + SOC), verifying Kramers channel degeneracy ($T(E) \in 2\mathbb{Z}$ for TRS SOC pristine leads) and spin-current conservation.

### Stage 4C — Equilibrium + Nonequilibrium Density Matrix ($\rho_{\text{eq}} + \delta\rho_{\text{neq}}$)
- **Motivation:** Prerequisite for self-consistent bias-dependent electrostatics (Stage 4D) and current-induced forces.
- **Formulation (Keldysh / lesser Green function $G^<$):**
  $$
  \rho = \frac{1}{2\pi i} \int_{-\infty}^{\infty} G^<(E)\,dE = \underbrace{-\frac{1}{\pi} \operatorname{Im} \int_{\mathcal{C}} G^R(z)\,f_{\text{ref}}(z)\,dz}_{\rho_{\text{eq}}\text{ (complex contour, smooth, few } z \text{ points)}} + \underbrace{\frac{1}{2\pi} \int_{-\infty}^{\infty} G^R(E)\,\Gamma_{\text{neq}}(E)\,G^A(E)\,\big[f_L(E) - f_R(E)\big]\,dE}_{\delta\rho_{\text{neq}}\text{ (real-axis bias window, reusing P3 quadrature)}}.
  $$
- **Required Lean 4 proofs:** Exact decomposition $G^< = i(f_R A + (f_L - f_R) G^R \Gamma_L G^A)$ from the lossless Ward identity $A = G^R (\Gamma_L + \Gamma_R) G^A$, Hermiticity and positive semidefiniteness of $\delta\rho_{\text{neq}}$, and exact equivalence of left-anchored vs right-anchored contour splits.
- **Fail-closed checks:** Bound-state pole detection inside the bias window, contour-radius convergence, and charge conservation $\operatorname{Tr}(\rho S) = N_e$ at $V = 0$ against equilibrium DFT `subspace` populations!

### Stage 4D — Self-Consistent Poisson–NEGF Electrostatics & Open-Boundary DFT
- **Motivation:** True finite-bias electronic structure where electrostatic screening, dipole formation, Schottky barriers, and nonlinear $I(V)$ (including negative differential resistance) emerge self-consistently.
- **Dependencies:** Requires Stage 4C ($\rho_{\text{eq}} + \delta\rho_{\text{neq}}$) + a dedicated 3D mixed-boundary Poisson solver (periodic in transverse $(x, y)$, Dirichlet voltage boundary conditions $\phi(z_L) = \phi_L^{\text{bulk}} + \alpha_V V$, $\phi(z_R) = \phi_R^{\text{bulk}} - (1 - \alpha_V) V$ at outer lead planes) integrated with `dft-physics` / `dft-engine` (reusing `ElectrostasticPotentialHaPerE` / `ElectronPotentialEnergyHa` sign contracts from `dft-units`).
- **Mandatory gates before claiming self-consistent finite-bias support:**
  1. $V = 0$ equilibrium fixed-point reproduces periodic DFT supercell density and potential to $\le 10^{-8}\text{ Ha}$.
  2. Linear potential ramp on an empty vacuum capacitor reproduces exact parallel-plate capacitance $C = \varepsilon_0 A / d$ to $\le 10^{-10}$.
  3. Gauge invariance of converged $I(V)$ under shifting both $\phi_L, \phi_R$ and $\mu_L, \mu_R$ by the same constant $\Delta\phi$ (independent of $\alpha_V$!).
  4. Independent finite-bias comparison against TranSIESTA / TBtrans on a benchmark molecular or atomic-chain junction.

---

## 3. Summary Dependency Matrix

| Stage | Depends On | Crate Scope | External Oracle |
|---|---|---|---|
| **4A** Non-orthogonal $S(\mathbf{R})$ | P2b | `dft-negf`, `dft-cli` | Löwdin orthogonalization + SIESTA/TBtrans `TSHS` |
| **4B** Collinear & SOC spin | P3 (+ BAANDI SOC for 4B-2) | `dft-negf`, `dft-cli`, `dft-response` | Analytic spin channels + Kwant/TBtrans |
| **4C** Keldysh $\rho_{\text{eq}} + \delta\rho_{\text{neq}}$ | P2b, P3 (+ 4A) | `dft-negf` | Zero-bias equilibrium DFT density + analytic resonant level |
| **4D** Poisson–NEGF SCF | 4C, `dft-physics` Poisson | `dft-physics`, `dft-engine`, `dft-negf`, `dft-cli` | Parallel-plate Poisson + TranSIESTA finite-bias $I(V)$ |
