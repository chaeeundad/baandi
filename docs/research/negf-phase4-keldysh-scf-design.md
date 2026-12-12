# NEGF Stage 4C + 4D-1D Design Specification: Keldysh Nonequilibrium Density Matrix & 1D Self-Consistent Open-Boundary Poisson–NEGF (Issue `#222`)

- **Status:** Frozen pre-run design specification (frozen BEFORE viewing any Stage 4C/4D-1D solver output).
- **Written by:** `negf-spec-lean` (Antigravity, Lane A specification & Lean 4 formal verification).
- **Relates to:** Issue `#222`, Phase 1 (`docs/research/negf-phase1-design.md`, `#223`), P2a (`docs/research/negf-phase2-design.md`, ADR 0072), P2b (`docs/research/negf-phase2b-design.md`), P3 (`docs/research/negf-phase3-design.md`, `#237`), Phase 4 roadmap (`docs/research/negf-phase4-roadmap.md`).
- **Worktree / Branch:** `/Volumes/990-2TB/Develop/baandi-negf-p4-scf` (`feat/negf-phase4-keldysh-scf`, stacked on `#237` `782ac2e6`).

---

## 1. Strict Honesty Scope & Architecture Boundary

### 1.1 Mandatory Model Tag & Honest Scope
Every result struct produced by this stage carries the mandatory, immutable model tag:
```rust
pub const MODEL_TAG: &str = "tight_binding_poisson_negf_1d_model";
```
This stage implements:
1. **Stage 4C (Keldysh Nonequilibrium Density Matrix):** Exact single-spin lesser-Green-function density matrix $\rho = \rho_{\text{eq}} + \delta\rho_{\text{neq}}$ for orthonormal two-terminal tight-binding junctions (`TwoTerminalSystem`) and wide-band resonant-level models (`WideBandSystem`), with **both** right-lead and left-lead contour anchors and an explicit `anchor_diff_frob` self-consistency diagnostic.
2. **Stage 4D-1D (1D Discrete Open-Boundary Poisson–NEGF SCF):** Exact $O(N)$ Thomas tridiagonal Dirichlet Poisson solver coupled self-consistently to the Keldysh density matrix, updating the device diagonal potential energy $H_D[v] = H_D^{(0)} + \operatorname{diag}(v)$ alongside bias-shifted lead on-site potentials $H_{L,00}(V) = H_{L,00}^{(0)} + v_L I$, $H_{R,00}(V) = H_{R,00}^{(0)} + v_R I$ to restore **exact bias-gauge invariance** ($\alpha_V$-independence of converged $I_{\text{SCF}}(V)$ and site occupations $n_i^*$).

This stage explicitly does **NOT** implement:
- Full 3D plane-wave or real-space open-boundary Kohn–Sham DFT (3D mixed-BC Hartree + $V_{\text{xc}}[\rho(\mathbf{r})]$ + ionic cores in `dft-physics`/`dft-engine`, deferred to Stage 4D-3D per [`docs/research/negf-phase4-roadmap.md`](negf-phase4-roadmap.md));
- Non-orthogonal overlap $S(\mathbf{R}) \ne I$ (Stage 4A) or spin-polarized / SOC channels (Stage 4B);
- Inelastic electron–phonon / vertex self-energies $\Sigma_{\text{int}}$.

### 1.2 Crate Placement (ADR 0017) & Phase 1 Immutability
- **Pure numerical core (`crates/dft-negf/src/keldysh_scf.rs`, re-exported from `lib.rs`):** Zero file I/O, zero `serde`, zero CLI, zero logging, unit-agnostic in whatever consistent energy unit the caller supplies (Hartree a.u. or tight-binding $t$).
- **Phase 1 immutability:** `crates/dft-negf/src/greens.rs` and `crates/dft-negf/src/two_terminal.rs` remain **unchanged**; `keldysh_scf.rs` calls existing `greens::{surface_green, surface_green_modes, surface_dyson_residual, resolvent, broadening, adjoint, frobenius, check_hermitian, check_shape, min_hermitian_eigenvalue}` and `landauer_iv::{fermi_dirac, fermi_diff}` directly.

---

## 2. Exact Mathematical Conventions & Sign Contracts

All signs match Phase 1 (`greens.rs`, `two_terminal.rs`), Phase 2b (`device_junction.rs`), and Phase 3 (`landauer_iv.rs`) 1:1.

### 2.1 Retarded Green Function, Broadenings & Ward Identity
For a device Hamiltonian $H_D \in \mathbb{C}^{N_D \times N_D}$ ($H_D^\dagger = H_D$) coupled to left and right semi-infinite leads (or wide-band reservoirs):
- **Retarded Green function** at any $z \in \mathbb{C}$ with $\operatorname{Im}(z) > 0$:
  $$G^R(z) = \big(z I - H_D - \Sigma_L^R(z) - \Sigma_R^R(z)\big)^{-1}.$$
  For a `TwoTerminalSystem`, $\Sigma_L^R(z) = V_{LD}^\dagger g_L^R(z) V_{LD}$ and $\Sigma_R^R(z) = V_{DR} g_R^R(z) V_{DR}^\dagger$ where $g_L^R(z), g_R^R(z)$ solve the surface Dyson equations with outward hoppings $H_{L,01}^\dagger$ and $H_{R,01}$ respectively. For a `WideBandSystem`, $\Sigma_X^R(z) = -\frac{i}{2}\Gamma_X$ with constant Hermitian PSD $\Gamma_X \succeq 0$.
- **Advanced Green function** on the real axis ($z = E + i\eta$, $\eta > 0$): $G^A(E) = (G^R(E + i\eta))^\dagger$.
- **Lead broadenings** (Hermitian PSD):
  $$\Gamma_X(E) = i\big(\Sigma_X^R(E + i\eta) - \Sigma_X^R(E + i\eta)^\dagger\big) \succeq 0, \qquad X \in \{L, R\}.$$
- **Spectral function** (matching `greens::spectral`):
  $$A(E) = i\big(G^R(E + i\eta) - G^A(E)\big) = G^R(E + i\eta)\,\big(\Gamma_L(E) + \Gamma_R(E) + 2\eta I\big)\,G^A(E) \succeq 0.$$
  In the lossless open-boundary limit ($\eta \to 0^+$ with no isolated bound states at $E$), this reduces to the exact Ward identity:
  $$A(E) = G^R(E)\,\big(\Gamma_L(E) + \Gamma_R(E)\big)\,G^A(E).$$
- **Hermitian part operator** (preserving exact Hermiticity even for complex broken-TRS Hamiltonians):
  $$\operatorname{Herm}(M) := \frac{1}{2}\big(M + M^\dagger\big).$$

### 2.2 Keldysh Lesser Green Function & Dual-Anchor Decomposition
For non-interacting / mean-field electrons with lead occupations $f_X(E) = \big(1 + \exp((E - \mu_X)/k_B T_X)\big)^{-1}$ ($X \in \{L, R\}$):
$$G^<(E) = i\,G^R(E)\,\big(f_L(E)\,\Gamma_L(E) + f_R(E)\,\Gamma_R(E)\big)\,G^A(E).$$
The single-spin density matrix $\rho \in \mathbb{C}^{N_D \times N_D}$ is:
$$\rho = \frac{1}{2\pi i}\int_{-\infty}^{\infty} G^<(E)\,dE = \frac{1}{2\pi}\int_{-\infty}^{\infty} G^R(E)\,\big(f_L(E)\,\Gamma_L(E) + f_R(E)\,\Gamma_R(E)\big)\,G^A(E)\,dE,$$
and the spin-summed site occupation for spin degeneracy $g_s \in \{1, 2\}$ is $n_i = g_s \operatorname{Re}(\rho_{ii})$.

Using the lossless Ward identity $A(E) = G^R(\Gamma_L + \Gamma_R)G^A$, $\rho$ admits two algebraically identical decompositions (`ContourAnchor`):

1. **`ContourAnchor::RightLead`** ($\mu_{\text{ref}} = \mu_R$, $k_B T_{\text{ref}} = k_B T_R$):
   $$\rho^{(R)} = \rho_{\text{eq}}(\mu_R, k_B T_R) + \delta\rho_{\text{neq}}^{(R)},$$
   $$\rho_{\text{eq}}(\mu, k_B T) = \frac{1}{2\pi}\int_{-\infty}^{\infty} A(E)\,f(E;\mu,k_B T)\,dE, \qquad \delta\rho_{\text{neq}}^{(R)} = \frac{1}{2\pi}\int_{-\infty}^{\infty} G^R(E)\,\Gamma_L(E)\,G^A(E)\,\big[f_L(E) - f_R(E)\big]\,dE.$$
2. **`ContourAnchor::LeftLead`** ($\mu_{\text{ref}} = \mu_L$, $k_B T_{\text{ref}} = k_B T_L$):
   $$\rho^{(L)} = \rho_{\text{eq}}(\mu_L, k_B T_L) + \delta\rho_{\text{neq}}^{(L)},$$
   $$\delta\rho_{\text{neq}}^{(L)} = \frac{1}{2\pi}\int_{-\infty}^{\infty} G^R(E)\,\Gamma_R(E)\,G^A(E)\,\big[f_R(E) - f_L(E)\big]\,dE.$$

**Exact finite-$\eta$ anchor discrepancy identity (diagnostic):**
At finite broadening $\eta > 0$,
$$\rho^{(R)} - \rho^{(L)} = \frac{\eta}{\pi}\int_{-\infty}^{\infty} G^R(E + i\eta)\,G^A(E + i\eta)\,\big[f_R(E) - f_L(E)\big]\,dE.$$
- On a scattering junction with no isolated bound states inside the bias window, $\|\rho^{(R)} - \rho^{(L)}\|_F = O(\eta)$ (so $\eta = 10^{-11}$ guarantees $\|\rho^{(R)} - \rho^{(L)}\|_F \sim 10^{-12} \ll 10^{-10}$; on wide-band Lorentzians with $\Gamma_L + \Gamma_R \succ 0$, $\eta$ can be $10^{-12}$ or $0$ in the wide-band resolvent).
- If an isolated bound state (zero coupling to both leads) falls inside the bias window, $\frac{\eta}{\pi} G^R G^A \to \delta(E - E_b) |\psi_b\rangle\langle\psi_b|$ produces an $O(1)$ anchor discrepancy, immediately flagged by `anchor_diff_frob = ||rho^(R) - rho^(L)||_F`!

### 2.3 Equilibrium Contour Evaluation ($\rho_{\text{eq}}$): Ozaki Poles (`TwoTerminalSystem`), Real-Axis Tangent Mapping (`WideBandSystem`), & Exact Imaginary Axis ($k_B T = 0$)
Because $\rho_{\text{eq}}(\mu, k_B T) = \frac{i}{2\pi}(\mathcal{I} - \mathcal{I}^\dagger)$ where $\mathcal{I} = \int_{-\infty}^{\infty} G^R(E)\,f(E;\mu,k_B T)\,dE$ and $G^R(z) = z^{-1} I + O(z^{-2})$ as $|z| \to \infty$ in the upper half-plane, we choose the exact cutoff-free, strictly shift-invariant representation matched to each model's asymptotic spectral decay:

1. **Finite temperature ($k_B T > 0$) on compactly supported tight-binding `TwoTerminalSystem` — Ozaki Continued-Fraction Pole Expansion (T. Ozaki, PRB 75, 035123 (2007)):**
   Because $\Sigma_X^R(z) = O(1/z)$ on finite-bandwidth tight-binding leads, $\operatorname{Herm}(G^R(\mu + iy))$ has only even inverse powers $O(y^{-2}, y^{-4}, \dots)$ and Ozaki converges super-exponentially.
   Construct the $2M \times 2M$ real symmetric tridiagonal matrix $B$ with zero diagonal and off-diagonal entries:
   $$B_{j, j+1} = B_{j+1, j} = \frac{1}{2\sqrt{(2j+1)(2j+3)}}, \qquad j = 0, \dots, 2M - 2.$$
   From the $M$ strictly positive eigenvalues $\lambda_p > 0$ and the first components $u_{0,p}$ of the corresponding normalized eigenvectors, the poles and residues are:
   $$y_p = \frac{1}{\lambda_p} > 0, \qquad R_p = \frac{u_{0,p}^2}{4\lambda_p^2} > 0, \qquad z_p = \mu + i\,y_p k_B T.$$
   Closing in the upper half-plane yields the exact Hermitian, **cutoff-free**, **strictly shift-invariant** formula:
   $$\rho_{\text{eq}}(\mu, k_B T) = \frac{1}{2} I + 2 k_B T \sum_{p=1}^{M} R_p\,\operatorname{Herm}\!\big(G^R(\mu + i\,y_p k_B T)\big).$$
   - **Built-in shift-invariant pole-adequacy certification (fail-closed):** Define the strictly gauge-shift-invariant spectral distance
     $$E_{\text{span}} = \|H_D - \mu I\|_F + \|H_{L,00} - \mu I\|_F + 2\|H_{L,01}\|_F + \|H_{R,00} - \mu I\|_F + 2\|H_{R,01}\|_F + 2.0,$$
     so auto-selected Ozaki pole counts are identical across all bias-split values $\alpha_V$. Evaluate the scalar Ozaki approximation error $\max_{x \in \mathcal{G}} \left|f(x) - \left(\frac{1}{2} - \sum_{p=1}^M \frac{2 R_p x}{x^2 + y_p^2}\right)\right|$ on a log-spaced grid up to $x_{\max} = E_{\text{span}} / k_B T$.
   - Starting from `ozaki_poles` (default `64`), if the scalar Ozaki error exceeds `contour_tol` (default `1e-12`), auto-increase $M$ up to `max_ozaki_poles` (default `256`, covering $x_{\max} \lesssim 1.6 \times 10^4$ to $< 10^{-13}$); if still above `contour_tol`, fail closed with `KeldyshScfError::ContourNotConverged` (never silently return an under-resolved density matrix!).

2. **Finite temperature ($k_B T > 0$) on infinite-tail `WideBandSystem` — Exact Real-Axis Tangent Mapping:**
   For constant wide-band self-energy $\Sigma_X = -\frac{i}{2}\Gamma_X$, the Lorentzian spectral tail $A(E) \sim \Gamma / E^2$ extends to $-\infty$, giving an odd $O(y^{-3})$ term in $\operatorname{Herm}(G^R(\mu + i y))$ for which Ozaki poles would decay only algebraically as $O(M^{-4})$. Instead, `WideBandSystem` at $k_B T > 0$ uses the **exact, cutoff-free, strictly shift-invariant** real-axis tangent substitution $E = \mu + y_0 \tan\theta$ ($\theta \in (-\pi/2, \pi/2)$, $y_0 > 0$ default `1.0`):
   $$\rho_{\text{eq}}^{\text{WB}}(\mu, k_B T) = \frac{1}{2\pi}\int_{-\pi/2}^{\pi/2} \operatorname{Herm}\!\Big(G^R(E)\,\big(\Gamma_L + \Gamma_R\big)\,G^A(E)\Big)\,f(E;\mu, k_B T)\,y_0\sec^2\theta\,d\theta,$$
   integrated adaptively via embedded **G7-K15** (open endpoints). As $\theta \to -\pi/2^+$, the integrand approaches the smooth finite limit $(\Gamma_L + \Gamma_R)/(2\pi y_0)$; as $\theta \to +\pi/2^-$, $f(E)$ decays super-exponentially to $0$; and shifting $H_D \mapsto H_D + c I$, $\mu \mapsto \mu + c$ leaves every quadrature node's integrand identically invariant!

3. **Zero temperature ($k_B T = 0$, both `TwoTerminalSystem` and `WideBandSystem`) — Exact Continuous Imaginary-Axis Integral:**
   Taking the $k_B T \to 0^+$ limit along $z = \mu + i y$ ($y \in (0, \infty)$) and substituting $y = y_0 \tan\theta$ ($\theta \in (0, \pi/2)$, $y_0 > 0$ default `1.0`) gives:
   $$\rho_{\text{eq}}(\mu, 0) = \frac{1}{2} I + \frac{1}{\pi}\int_{0}^{\pi/2} \operatorname{Herm}\!\big(G^R(\mu + i\,y_0\tan\theta)\big)\,y_0\sec^2\theta\,d\theta.$$
   Because $\operatorname{Herm}(G^R(\mu + iy)) = (\mu I - H_D - \operatorname{Herm}(\Sigma(\mu+iy)))/y^2 + O(y^{-3})$ for both tight-binding and wide-band models, the anti-Hermitian $-i/y$ term cancels identically and the integrand approaches a finite smooth constant at $\theta \to \pi/2^-$. Integrated adaptively via embedded **G7-K15** (open endpoints, never touching $\theta = 0$ or $\theta = \pi/2$), with fail-closed `QuadratureNotConverged`.

### 2.4 Nonequilibrium Bias-Window Integral ($\delta\rho_{\text{neq}}$)
For `RightLead` ($\Gamma_{\text{neq}} = \Gamma_L$, $w(E) = f_L(E) - f_R(E)$) or `LeftLead` ($\Gamma_{\text{neq}} = \Gamma_R$, $w(E) = f_R(E) - f_L(E)$):
- Integration window:
  - $k_B T_L = k_B T_R = 0$: exact $[\min(\mu_L, \mu_R), \max(\mu_L, \mu_R)]$ (vanishes identically if $\mu_L = \mu_R$).
  - Otherwise: $[E_{\text{lo}}, E_{\text{hi}}] = [\min(\mu_L,\mu_R) - W k_B T_{\max},\, \max(\mu_L,\mu_R) + W k_B T_{\max}]$ with $W = 40.0$ (fail-closed $W \ge 10.0$).
- Integrand at each quadrature node $E$:
  $$M(E) = \frac{1}{2\pi}\,\operatorname{Herm}\!\Big(G^R(E + i\eta)\,\Gamma_{\text{neq}}(E)\,G^A(E + i\eta)\Big)\,w(E),$$
  using Phase 3's 3-branch overflow-safe, cancellation-free `fermi_diff`.
- Adaptive embedded **G7-K15** matrix quadrature: panel error is measured by the Frobenius norm $\|Q_{K15} - Q_{G7}\|_F$, subdividing the worst panel until $\sum_{\text{panels}} \text{err} \le \max(\text{abs\_tol}, \text{rel\_tol} \cdot \|Q\|_F)$ or failing closed on `QuadratureNotConverged`.

### 2.5 Electron Potential Energy Sign & 1D Discrete Dirichlet Poisson Equation (Stage 4D-1D)
We work strictly in **electron potential energy** $v_i \in \mathbb{R}$ (same energy units as $H$; in electrostatic voltage $\Phi$, $v = -e\Phi$ with $e > 0$):
- **Bias and lead boundary potentials** (for bias $V = \Delta\mu = \mu_L - \mu_R$ and arbitrary split $\alpha_V \in [0, 1]$):
  $$\mu_L = E_F + \alpha_V V, \qquad \mu_R = E_F - (1 - \alpha_V) V,$$
  $$v_L = +\alpha_V V, \qquad v_R = -(1 - \alpha_V) V.$$
- **Hamiltonian potential coupling:**
  $$H_{L,00}(V) = H_{L,00}^{(0)} + v_L I_{n_L}, \qquad H_{R,00}(V) = H_{R,00}^{(0)} + v_R I_{n_R}, \qquad H_D[v] = H_D^{(0)} + \operatorname{diag}(v).$$
  (For `WideBandSystem`, $\Sigma_L = -\frac{i}{2}\Gamma_L$ and $\Sigma_R = -\frac{i}{2}\Gamma_R$ are energy-independent and already strictly shift-invariant.)
- **1D Discrete Open-Boundary Dirichlet Poisson Equation** on $N \ge 1$ interior sites $i = 1, \dots, N$ ($v_0 = v_L$, $v_{N+1} = v_R$, coupling $\kappa \ge 0$):
  $$-v_{i-1} + 2 v_i - v_{i+1} = \kappa\,\delta n_i, \qquad \delta n_i := n_i - n_i^{\text{ref}}, \qquad i = 1, \dots, N.$$
  In matrix form $L v = \kappa\,\delta n + b(v_L, v_R)$ where $L \in \mathbb{R}^{N \times N}$ has $L_{ii} = 2$, $L_{i,i\pm 1} = -1$, and $b_i = v_L \delta_{i,1} + v_R \delta_{i,N}$.
  - **Physical sign check:** Excess electrons ($\delta n_i > 0$) yield $v_i > v_{\text{ramp}, i}$ (positive Hartree repulsion raises the on-site energy $H_{ii}$, providing stabilizing negative feedback). For $N = 1$, $2 v_1 = v_L + v_R + \kappa\,\delta n_1 \implies v_1 = \frac{v_L + v_R}{2} + U\,\delta n_1$ with $U = \kappa / 2$.
  - **Solver:** Exact $O(N)$ Thomas tridiagonal elimination (pivots $d_i = (i+1)/i > 1$, unconditionally stable with zero pivoting) with residual verification $\|L v - \kappa\,\delta n - b\|_\infty \le 10^{-13}$.

### 2.6 Exact Self-Consistent Bias-Gauge Invariance Theorem
Under ANY change of bias split $\alpha_V \mapsto \alpha_V'$ at fixed bias $V$, let $c = (\alpha_V' - \alpha_V) V$. Then $\mu_X' = \mu_X + c$, $v_X' = v_X + c$, $H_{X,00}' = H_{X,00} + c I$, and shifting the self-consistent potential by $v' = v + c\mathbf{1}$ leaves:
1. $L v' - b(v_L', v_R') = L v - b(v_L, v_R) = \kappa\,\delta n$ identically (since $L\mathbf{1} = b(1, 1)$);
2. $G'^R(z + c) = G^R(z)$ and $T'(E + c) = T(E)$ identically;
3. $\rho' = \rho$, $n' = n$, $\delta n' = \delta n$ identically;
4. Converged self-consistent current $I_{\text{SCF}}'(V) = I_{\text{SCF}}(V)$ identically!

This is formally proved in Lean 4 (`BaandiMath.NegfKeldyshScf`, Section K4) and directly tested by Dev Gate 3 and Holdouts P4-A/P4-B.

---

## 3. Self-Consistent Loop Algorithm & Fail-Closed Guards

### 3.1 `solve_poisson_negf_1d` Procedure
1. Validate model shapes, Hermiticity, `kappa >= 0`, `tol_scf > 0`, `max_iterations >= 1`, `0 <= mixing <= 1`, finite parameters, `spin_degeneracy in {1, 2}`, `eta > 0`.
2. Determine reference site occupations $n_i^{\text{ref}}$:
   - `ReferenceDensity::EquilibriumZeroBias` (default): evaluate equilibrium $\rho^{(0)}$ at $V = 0, v = 0$ and set $n_i^{\text{ref}} = g_s \operatorname{Re}(\rho_{ii}^{(0)})$.
   - `ReferenceDensity::Explicit(n_ref)`: validate length $N$ and finiteness.
3. Initialize $v^{(0)}$ to the exact vacuum linear ramp $v_i^{(0)} = v_L + (v_R - v_L)\frac{i}{N+1}$ (if $V = 0$ and `EquilibriumZeroBias`, converged at iteration 0 with $v^* = 0$!).
4. At SCF iteration $k = 1, \dots, \text{max\_iterations}$:
   - Update $H_D[v^{(k-1)}]$ and bias-shifted lead blocks $H_{L,00}(V), H_{R,00}(V)$.
   - Compute Keldysh density matrix $\rho^{(k)}$ (primary anchor, e.g. `RightLead`), site occupations $n_i^{(k)} = g_s \operatorname{Re}(\rho_{ii}^{(k)})$, and $\delta n_i^{(k)} = n_i^{(k)} - n_i^{\text{ref}}$.
   - Solve 1D Dirichlet Poisson $L v_{\text{out}}^{(k)} = \kappa\,\delta n^{(k)} + b(v_L, v_R)$.
   - Compute residual $r^{(k)} = v_{\text{out}}^{(k)} - v^{(k-1)}$ and $\|r^{(k)}\|_\infty$.
   - If $\|r^{(k)}\|_\infty \le \text{tol}_{\text{scf}}$, accept $v^* = v_{\text{out}}^{(k)}$ (or $v^{(k-1)}$ after final density re-evaluation so $\rho^*, n^*, v^*$ satisfy the coupled system at $v^*$ to $\le \text{tol}_{\text{scf}}$!).
   - Otherwise update $v^{(k)}$ via Anderson / Pulay DIIS mixing (history depth `anderson_depth`, default `6`, with damping `beta`, default `0.3`, falling back to damped linear mixing `v + beta * r` if the Anderson normal matrix is ill-conditioned or non-finite).
5. If not converged within `max_iterations`, fail closed with `KeldyshScfError::ScfNotConverged`.
6. On convergence:
   - Audit BOTH `RightLead` and `LeftLead` anchors at the converged $v^*$ to compute `anchor_diff_frob = ||rho^(R) - rho^(L)||_F` (fail closed if `anchor_tol` is set and exceeded).
   - Compute converged self-consistent current $I_{\text{SCF}}(V)$ (in $e/h$ and atomic units $e^2/\hbar = 1$) using the converged $H_D[v^*], H_{L,00}(V), H_{R,00}(V)$ and Phase 3's G7-K15 Landauer current quadrature.

### 3.2 Fail-Closed Error Variants (`KeldyshScfError`)
- `Greens(GreensError)` — underlying Green function / Hermiticity / Dyson failure.
- `Landauer(LandauerIvError)` — underlying Landauer quadrature failure.
- `InvalidParameter { what, value }` — negative $\kappa$, non-finite parameters, invalid `mixing`, `alpha_V`, `spin_degeneracy`, `tail_multiplier < 10`, mismatched `n_ref` length, empty device.
- `ContourNotConverged { poles, max_poles, max_fermi_error, tolerance }` — Ozaki pole expansion did not reach `contour_tol` within `max_ozaki_poles`.
- `QuadratureNotConverged { what, error_estimate, tolerance, evaluations }` — adaptive G7-K15 exhausted budget.
- `PoissonResidualExceeded { residual, tolerance }` — Thomas solver residual above tolerance.
- `AnchorMismatch { anchor_diff_frob, tolerance }` — left/right Keldysh anchor discrepancy above configured tolerance (e.g., isolated bound state inside bias window).
- `ScfNotConverged { iterations, max_iterations, last_residual, tolerance }` — Poisson–NEGF loop did not converge within `max_iterations`.

---

## 4. Frozen Verification Plan: Dev Gates 1–4 & Separate Frozen Holdouts P4-A / P4-B

All tolerances and test specifications below are **frozen before implementation or execution**. Dev tests (`dev1_`..`dev4_`) must pass 100% BEFORE executing holdout tests (`holdout_p4_`). Any post-run relaxation is forbidden without a dated Amendment in §6 approved by `@transport-reviewer`.

### 4.1 Dev Gates (`crates/dft-negf/tests/keldysh_scf.rs`)

| Gate | Test System & Parameters | Exact Oracle / Invariant | Frozen Tolerance |
| --- | --- | --- | --- |
| **Dev 1a** | Single-site `WideBandSystem`: $E_0 = 0.25$, $\Gamma_L = 0.30$, $\Gamma_R = 0.10$ ($\Gamma = 0.40$), $g_s = 1$, at $T = 0$ and finite $T$ ($k_B T_L = k_B T_R = 0.05$; unequal $k_B T_L = 0.04, k_B T_R = 0.08$), $E_F = 0.0$, $V \in \{0.0, 0.6\}$, $\alpha_V = 0.4$. | Exact $T = 0$: $n_d = \frac{1}{2} + \frac{1}{\pi}\big[\frac{\Gamma_L}{\Gamma}\arctan\frac{\mu_L - E_0}{\Gamma/2} + \frac{\Gamma_R}{\Gamma}\arctan\frac{\mu_R - E_0}{\Gamma/2}\big]$. Exact finite $T$: independent 8192-panel real-axis Simpson / digamma reference. Left vs right anchor parity. | $|n_d - n_{\text{exact}}| \le 10^{-10}$, `anchor_diff_frob <= 1e-10` |
| **Dev 1b** | 5-site `TwoTerminalSystem` chain: $t = 1.0$, device on-site $[0.0, 0.3, 0.7, 0.2, 0.0]$, $E_F = 0.1$, $V = 0.5$, $\alpha_V = 0.5$, $k_B T = 0.05$, $\eta = 10^{-11}$. | Left vs right anchor parity, Hermiticity, $\delta\rho_{\text{neq}}^{(R)} \succeq 0$ for $\mu_L \ge \mu_R$, physical spectrum $0 \le \lambda(\rho) \le 1$, and $V = 0$ $\operatorname{Tr}(\rho)$ vs direct real-axis DOS integral. | `anchor_diff_frob <= 1e-10`, $\|\rho - \rho^\dagger\|_F \le 10^{-12}$, $\lambda_{\min}(\delta\rho_{\text{neq}}^{(R)}) \ge -10^{-12}$, $|\operatorname{Tr}(\rho) - N_{\text{DOS}}| \le 10^{-9}$ |
| **Dev 2** | `solve_poisson_1d_dirichlet` on $N \in \{1, 5, 20\}$: vacuum ($\delta n = 0$), discrete sine eigenfunction $\delta n_i = \sin(\pi i/(N+1))$, and constant boundary shift $(v_L+c, v_R+c)$. | Exact linear ramp $v_L + (v_R - v_L)\frac{i}{N+1}$, exact sine eigenvalue $4\sin^2(\frac{\pi}{2(N+1)})$, exact shift covariance $v + c\mathbf{1}$, residual $\|L v - \kappa\delta n - b\|_\infty$. | Vacuum & shift $\le 10^{-14}$; sine & residual $\le 10^{-13}$ |
| **Dev 3** | **Gold-standard bias-gauge invariance:** Asymmetric 5-site `TwoTerminalSystem` ($t = 1.0$, on-site $[0.0, 0.6, 0.1, -0.2, 0.0]$, $\kappa = 0.5$, $E_F = 0.1$, $k_B T = 0.05$, $V = 0.6$, $\eta = 10^{-11}$, $g_s = 2$) across $\alpha_V \in \{0.0, 0.3, 0.5, 1.0\}$. | Identical converged $I_{\text{SCF}}(V)$ and site occupations $n_i^*$ across all 4 $\alpha_V$; exact potential shift $v^*(\alpha') - v^*(\alpha) = (\alpha' - \alpha) V \mathbf{1}$; contrast check confirming fixed-$H$ current varies by $> 10^{-2}$ across $\alpha_V$. | $|I_{\text{SCF}}(\alpha') - I_{\text{SCF}}(\alpha)| \le 10^{-9}$, $\|n^*(\alpha') - n^*(\alpha)\|_\infty \le 10^{-9}$, $\|v^*(\alpha') - v^*(\alpha) - \Delta\alpha V\mathbf{1}\|_\infty \le 10^{-9}$ |
| **Dev 4** | **Single-level Hartree charging oracle + fail-closed guards:** 1-site `WideBandSystem` ($E_0 = 0.2$, $\Gamma_L = 0.25$, $\Gamma_R = 0.15$, $n_0 = 0.5$, $U = 0.8 \implies \kappa = 1.6$, $g_s = 1$, $E_F = 0.0$, $V = 0.7$, $k_B T = 0.04$, $\alpha_V \in \{0.5, 0.2\}$) + negative controls. | Independent 1D scalar bisection root of $n_d = n_{\text{exact}}(E_0 + \frac{v_L+v_R}{2} + U(n_d - n_0))$ and exact $I(V)$ at $E_0^*$; fail-closed rejections for $\kappa < 0$, `max_iterations = 1`, tiny `max_ozaki_poles = 2`, non-finite input, non-Hermitian $H_D$. | $|n_d^* - n_{\text{bisect}}| \le 10^{-10}$, $|I_{\text{SCF}} - I_{\text{bisect}}| \le 10^{-10}$, all 5 negative controls return `Err(...)` |

### 4.2 Frozen Holdouts (`holdout_p4_*` in `crates/dft-negf/tests/keldysh_scf.rs`)

| Holdout | Test System & Parameters | Frozen Pass Criteria |
| --- | --- | --- |
| **Holdout P4-A** | **Asymmetric double-barrier resonant tunneling junction:** 7-site `TwoTerminalSystem` ($t = 1.0$, on-site $[0.0, 0.85, 0.15, -0.10, 0.15, 0.55, 0.0]$, $\kappa = 0.45$, $E_F = 0.05$, $k_B T = 0.04$, $\eta = 10^{-11}$, $g_s = 2$) at $V \in \{0.0, 0.4, 0.8\}$, comparing $\alpha_V = 0.25$ vs $\alpha_V = 0.75$. | At $V = 0$: $\|v^*\|_\infty \le 10^{-12}$, $|I_{\text{SCF}}(0)| \le 10^{-12}$. At $V = 0.4, 0.8$: $|I_{\text{SCF}}(0.25) - I_{\text{SCF}}(0.75)| \le 10^{-9}$, $\|n^*(0.25) - n^*(0.75)\|_\infty \le 10^{-9}$, $\|(v^*(0.75) - v^*(0.25)) - 0.5 V \mathbf{1}\|_\infty \le 10^{-9}$, `anchor_diff_frob <= 1e-10`, and nontrivial Hartree charging $\|v^* - v_{\text{ramp}}\|_\infty > 10^{-3}$. |
| **Holdout P4-B** | **Multi-site metallic screening decay:** 15-site uniform `TwoTerminalSystem` ($t = 1.0$, $H_D^{(0)} = 0$, $E_F = 0.0$, $k_B T = 0.05$, $\eta = 10^{-11}$, $g_s = 2$, $V = 0.2$) at $\kappa = 0.0$ (vacuum ramp) vs $\kappa = 0.8$ (Thomas–Fermi screening), $\alpha_V = 0.5$ vs $\alpha_V = 0.2$. | At $\kappa = 0.8, \alpha_V = 0.5$: spatial antisymmetry $|v_{16-i}^* + v_i^*| \le 10^{-9}$ and $|\delta n_{16-i}^* + \delta n_i^*| \le 10^{-9}$; interior electric field $|v_9^* - v_8^*| < 0.5 \cdot V / 16$ (strict Thomas–Fermi screening below bare capacitor ramp); dipole sign $\delta n_1^* < 0 < \delta n_{15}^*$; `anchor_diff_frob <= 1e-10`; gauge invariance between $\alpha_V = 0.5$ and $\alpha_V = 0.2$ to $\le 10^{-9}$. |

---

## 5. Level-1 Lean 4 Formal Verification Scope (`BaandiMath.NegfKeldyshScf`)

The companion Lean 4 module [`formal/BaandiMath/BaandiMath/NegfKeldyshScf.lean`](../../formal/BaandiMath/BaandiMath/NegfKeldyshScf.lean) proves the core algebraic, spectral, electrostatic, and gauge-invariance theorems (zero `sorry`, zero `admit`, zero custom axioms, `{propext, Classical.choice, Quot.sound}` only):
- **Section K1 (Lossless Ward Identity & Dual-Anchor Keldysh Equivalence):** Exact spectral identity $A = G^R(\Gamma_L + \Gamma_R + 2\eta I)G^A$ for Hermitian $H_D$, exact lossless ($\eta = 0$) decomposition $G^R(f_L \Gamma_L + f_R \Gamma_R)G^A = f_R A + (f_L - f_R) G^R \Gamma_L G^A = f_L A + (f_R - f_L) G^R \Gamma_R G^A$, and exact left/right anchor equivalence $\rho^{(R)} = \rho^{(L)}$.
- **Section K2 (Hermiticity & Positive Semidefiniteness of $\delta\rho_{\text{neq}}$ and $\rho$):** For Hermitian PSD $\Gamma_L, \Gamma_R \succeq 0$, $G^R \Gamma_X G^A$ is Hermitian PSD; for $\mu_L \ge \mu_R$ ($f_L \ge f_R$) and non-negative quadrature weights, $\delta\rho_{\text{neq}}^{(R)}$ is Hermitian PSD; and for $0 \le f_L, f_R \le 1$, the Keldysh integrand is Hermitian PSD.
- **Section K3 (1D Discrete Open-Boundary Dirichlet Poisson Operator):** Strict positive definiteness $x^T L x = x_0^2 + \sum (x_{i+1}-x_i)^2 + x_{N-1}^2 > 0$ for all $x \ne 0$, uniqueness of solution ($L v_1 = L v_2 \implies v_1 = v_2$), exact vacuum linear ramp solution $v_i = v_L + (v_R - v_L)\frac{i+1}{N+1}$ when $\delta n = 0$, exact single-site Hartree formula $v_0 = \frac{v_L + v_R}{2} + \frac{\kappa}{2}\delta n_0$, and exact constant-shift covariance $L(v + c\mathbf{1}) = L v + b(c, c)$.
- **Section K4 (Exact Self-Consistent Bias-Gauge Invariance):** Under $\alpha_V \mapsto \alpha_V'$ with shift $c = (\alpha_V' - \alpha_V)V$, shifting $z \mapsto z + c$, $H_D \mapsto H_D + c I$, $\mu_X \mapsto \mu_X + c$, $v_X \mapsto v_X + c$, and $v \mapsto v + c\mathbf{1}$ leaves the retarded resolvent, Caroli transmission $T(E+c) = T(E)$, Keldysh integrand, site occupations, discrete Poisson residual, and converged self-consistent current $I_{\text{SCF}}(V)$ identically invariant.

---

## 6. Post-Run Amendments Log

*(None — frozen specification.)*
