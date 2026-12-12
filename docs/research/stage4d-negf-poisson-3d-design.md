# Stage 4D-3D: Scoped 3D Self-Consistent Open-Boundary Poisson–NEGF Coupling

- **Written by:** `baandi-transport` (Antigravity Gemini)
- **Relates to:** Issue `#222`, Phase 4 roadmap (`docs/research/negf-phase4-roadmap.md`), `#238` (`feat/negf-phase4-keldysh-scf` @ `746adc3b`), standalone 3D mixed-boundary Poisson kernel (`docs/research/stage4d-poisson-3d-design.md`, commit `afe416cb`).
- **Model Tag:** `MODEL_TAG = "tight_binding_poisson_negf_3d_model"` (`crates/dft-engine/src/negf_poisson_3d.rs`).

## 1. Strict Honesty Scope and Rejected Cases

This module couples `dft_negf::keldysh_scf` (exact single-spin Keldysh nonequilibrium density matrix and Landauer–Büttiker current) to `dft_physics::mixed_poisson` (direct constant-permittivity orthorhombic 3D mixed-boundary Poisson solver) inside `dft-engine` with zero edits to `dft-negf` or `%4`'s `#235`/`#242` files.

### Supported scope (`tight_binding_poisson_negf_3d_model`)
- Orthonormal (`S = I`) localized-orbital two-terminal devices (`TwoTerminalSystem` or `WideBandSystem`) expressed strictly in **Hartree (`Ha`)** energy units.
- Spin degeneracy $g_s \in \{1, 2\}$, constant relative permittivity $\varepsilon_r \ge 1.0$, orthorhombic grid with periodic $(x, y)$ and inclusive Dirichlet electrode planes at $z_0 = 0$ ($k = 0$) and $z_{N_z - 1} = L_z$ ($k = N_z - 1$).
- Explicit, interior-supported, discretely normalized basis-to-grid maps:
  1. `BasisProjectionKind::SiteWeights`: nonnegative site shape functions $w_\alpha(\mathbf{r}_g) \ge 0$ ($\text{Bohr}^{-3}$) with $\sum_{g \in \text{int}} w_\alpha dV = 1$, mapping diagonal excess occupations $\Delta n_\alpha$ and projecting to diagonal on-site shifts $(\Delta H)_{\alpha\alpha}$.
  2. `BasisProjectionKind::OrthonormalOrbitals`: real-space orbitals $\psi_\alpha(\mathbf{r}_g)$ ($\text{Bohr}^{-3/2}$) with discrete interior Gram matrix $\|G - I\|_\infty \le 10^{-10}$ (including symmetric Löwdin orthogonalization $G^{-1/2}$), mapping the full Hermitian excess density matrix $\Delta\rho_{\alpha\beta}$ and projecting to a full real-symmetric (Hermitian) matrix $(\Delta H)_{\alpha\beta}$.

### Explicitly unsupported / fail-closed rejected
- Non-Hartree Hamiltonian energy units (e.g. `"eV"`) $\to$ `UnsupportedEnergyUnit`.
- Nonzero orbital weight/amplitude on clamped Dirichlet boundary planes $k = 0$ or $k = N_z - 1$ $\to$ `BoundarySupportViolation`.
- Unnormalized weights, negative site weights, non-orthogonal Mode B orbitals, or singular/ill-conditioned raw overlaps $\to$ `BasisNormalization` / `NegativeSiteWeight` / `BasisNonOrthogonal` / `SingularBasisOverlap`.
- Non-orthorhombic cells, $\varepsilon_r < 1$, non-Hermitian base $H_D$ or reference $\rho_{\text{ref}}$, invalid mixing/tolerance/iteration bounds, or non-converged outer SCF $\to$ typed `NegfPoisson3dError`.
- **Not implemented and not claimed**: General 3D plane-wave open-boundary Kohn–Sham DFT ($V_{\text{xc}}[n(\mathbf{r})]$ + pseudopotential ionic cores), non-orthogonal $S(\mathbf{R}) \ne I$ (Stage 4A), collinear/SOC spin polarization (Stage 4B), spatially varying $\varepsilon(\mathbf{r})$ or interior gate Dirichlet regions, and MPI-distributed 3D Poisson–NEGF.

## 2. Gauge, Sign, Reference-Subtraction, and Lead/Electrode Boundary Contract

All quantities use Hartree atomic units ($\text{Bohr}$, $\text{Ha}$, $e = 1$, $4\pi\varepsilon_0 = 1$):

1. **Bias-split and lead/electrode alignment**:
   Given Fermi energy $E_F$, bias $V$, and gauge split $\alpha_V$:
   $$v_L = \alpha_V V, \qquad v_R = -(1 - \alpha_V) V, \qquad \mu_L = E_F + v_L, \qquad \mu_R = E_F + v_R.$$
   - Lead on-site blocks shift identically with electron potential energy:
     $H_{L,00}(V) = H_{L,00}^{(0)} + v_L I$, $H_{R,00}(V) = H_{R,00}^{(0)} + v_R I$.
   - Dirichlet electrode planes are set via `DirichletZBoundary::uniform_electron_energies(v_L, v_R)`, enforcing $\phi_L = -v_L$ and $\phi_R = -v_R$ in $\text{Ha}/(+1e)$ so $U_{\text{el}}(z=0) = v_L$ and $U_{\text{el}}(z=L_z) = v_R$.
2. **Reference-subtracted density to aligned charge**:
   Let $\Delta\rho_{\text{orb}} = \rho - \rho_{\text{ref}}$ (default $\rho_{\text{ref}} = \rho_{\text{eq}}(E_F, k_B T_L)$ at $V = 0$, $\rho_{\text{ext}} = 0$).
   - `SiteWeights`: $\Delta n_e(\mathbf{r}_g) = g_s \sum_\alpha \operatorname{Re}(\Delta\rho_{\alpha\alpha})\,w_\alpha(\mathbf{r}_g)$.
   - `OrthonormalOrbitals`: $\Delta n_e(\mathbf{r}_g) = g_s \sum_{\alpha,\beta} \operatorname{Re}(\Delta\rho_{\alpha\beta})\,\psi_\alpha(\mathbf{r}_g)\psi_\beta(\mathbf{r}_g)$ (Hermiticity cancels imaginary off-diagonal parts identically).
   - Net electric charge density entering 3D Poisson is $\rho_{\text{net}}(\mathbf{r}) = \rho_{\text{ext}}(\mathbf{r}) - \Delta n_e(\mathbf{r})$ (`e/Bohr^3`), so excess electrons ($\Delta n_e > 0$) produce $\rho_{\text{net}} < 0$, $\phi < 0$, and repulsive $U_{\text{el}} = -\phi > 0$.
3. **Adjoint Hermitian potential projection and exact bias-gauge covariance**:
   - `SiteWeights`: $(\Delta H)_{\alpha\beta} = \delta_{\alpha\beta}\sum_{g \in \text{int}} w_\alpha(\mathbf{r}_g)\,U_{\text{el}}(\mathbf{r}_g)\,dV$.
   - `OrthonormalOrbitals`: $(\Delta H)_{\alpha\beta} = \sum_{g \in \text{int}} \psi_\alpha(\mathbf{r}_g)\,U_{\text{el}}(\mathbf{r}_g)\,\psi_\beta(\mathbf{r}_g)\,dV$.
   - Because all orbitals are strictly supported on interior planes $k = 1 \dots N_z - 2$ and normalized ($G = I$ in Mode B, $\sum_{g \in \text{int}} w_\alpha dV = 1$ in Mode A):
     - **Exact discrete charge conservation**: $Q_{\text{int}} = \sum_{g \in \text{int}} \rho_{\text{net}} dV = Q_{\text{ext,int}} - \Delta N_e$.
     - **Exact variational adjointness**: $g_s \operatorname{Tr}(\Delta\rho_{\text{orb}}\,\Delta H) = \sum_{g \in \text{int}} \Delta n_e(\mathbf{r}_g)\,U_{\text{el}}(\mathbf{r}_g)\,dV$.
     - **Exact gauge-shift covariance**: shifting $\alpha_V \mapsto \alpha_V'$ shifts $v_{L,R} \mapsto v_{L,R} + c$, $\mu_{L,R} \mapsto \mu_{L,R} + c$, $U_{\text{el}}(\mathbf{r}) \mapsto U_{\text{el}}(\mathbf{r}) + c$, and $\Delta H \mapsto \Delta H + c I$ ($c = (\alpha_V' - \alpha_V)V$), leaving $\rho^*$, $\Delta n_e(\mathbf{r})$, Gauss flux balance, and $I_{\text{SCF}}(V)$ invariant.
4. **Exact 1D planar limit**:
   With $N_z = N_{\text{sites}} + 2$ and uniform planar weights $w_\alpha(i, j, k) = \delta_{k, \alpha+1} / (L_x L_y \Delta z)$, the 3D mixed-boundary equations reduce identically to `#238`'s 1D discrete Dirichlet Poisson–NEGF system with
   $$\kappa_{\text{1D}} = \frac{4\pi\,\Delta z}{\varepsilon_r\,L_x L_y}.$$
5. **Outer SCF loop & convergence audit**:
   Regularized Anderson/Pulay mixing (with damped linear fallback) operates on the compact symmetric projected potential $\Delta H$ starting from the bare $\Delta n_e = 0$ Poisson projection. At convergence ($\|\Delta H_{\text{out}} - \Delta H_{\text{in}}\|_\infty \le \text{tol\_scf}$), the solver executes a verified final pass auditing dual-anchor Keldysh consistency (`anchor_diff_frob`), real-space 7-point Poisson residual, discrete Gauss-law balance, $\Delta H$ Hermiticity, discrete charge conservation, and forward/reverse Landauer–Büttiker current conservation $|I_L - I_R|$.

## 3. Verification Matrix (`crates/dft-engine/tests/negf_poisson_3d.rs`)

1. **Zero-bias invariance**: asymmetric 2-leg 8-orbital 3D ladder in both `SiteWeights` and `OrthonormalOrbitals` modes at $V = 0$ (0 iterations, $\|U_{\text{el}}\|_\infty \le 10^{-13}$, $\|\Delta H\|_\infty \le 10^{-13}$, $|I(0)| \le 10^{-13}$).
2. **Exact 1D planar limit vs `#238`**: asymmetric 7-site double-barrier resonant tunneling junction ($\kappa_{\text{1D}} = 0.45$, $\alpha_V \in \{0.25, 0.75\}$) matches `dft_negf::keldysh_scf::solve_poisson_negf_1d` to $\le 10^{-10}$ on potentials, occupations, and current, with nontrivial Hartree charging $> 10^{-3}\text{ Ha}$.
3. **Analytic 3D single-level Hartree charging oracle**: 1-site `WideBandSystem` + 3D Gaussian cloud compared against independent arctangent Breit–Wigner scalar bisection (`<= 1e-10` on $n_d^*$ and $I_{\text{SCF}}$).
4. **Bias-gauge invariance**: $\alpha_V = 0.2$ vs $0.8$ on an asymmetric 2-leg 8-orbital 3D ladder in both `SiteWeights` and `OrthonormalOrbitals` modes ($\le 10^{-9}$), contrasted against fixed-$H$ current variation ($> 10^{-3}$).
5. **Transverse asymmetric external source**: positive localized charge near leg 0 of a symmetric 2-leg 3D bridge attracts screening electrons ($n_{\text{leg0}} > n_{\text{leg1}}$), induces nonzero Hermitian off-diagonal $\Delta H$ in `OrthonormalOrbitals` mode, and satisfies discrete Gauss's law, charge conservation, current conservation, dual-anchor consistency, and bias-gauge invariance.
6. **Independent nontrivial 3D device**: non-coplanar 6-orbital staggered two-path molecular junction with 2-channel leads, asymmetric barriers, inter-path cross-coupling, and $\varepsilon_r = 2.2$ (`OrthonormalOrbitals` mode) at $V \in \{0.0, 0.25, 0.50\}\text{ Ha}$.
7. **Variational adjointness & failure modes**: direct adjoint identity check ($\le 10^{-13}$) plus 15 fail-closed negative controls including `ScfNotConverged` (`max_iterations = 1`), `UnsupportedEnergyUnit("eV")`, boundary support violation, unnormalized/negative weights, non-orthogonal/singular overlaps, out-of-range `bias_split`, invalid permittivity/mixing/external charge, non-Hermitian reference/device, and Ozaki contour non-convergence.
