# Stage 4D-3D: Standalone 3D Mixed-Boundary Poisson Numerical Kernel

**Status**: Local standalone numerical kernel (`dft-physics::mixed_poisson`), verified against independent manufactured solutions and canaries on Linux (see §5). **Not** connected to device/NEGF self-consistency; **no** claim of 3D self-consistent NEGF.

## 1. Scope and Non-Goals

### In scope
- Constant-permittivity ($\varepsilon_r \ge 1$) 3D Poisson solver on an axis-aligned orthorhombic grid.
- **Periodic** boundary conditions in the transverse $(x, y)$ plane and **Dirichlet** electrode boundary planes at $z = 0$ and $z = L_z$.
- Explicit Hartree atomic units and type-level separation between electrostatic potential $\phi$ (`Ha/(+1e)`) and electron potential energy $U_{\text{el}} = -\phi$ (`Ha`).
- Explicit $z$-endpoint conventions, fail-closed validation, and independent real-space residual and discrete Gauss-law diagnostics.

### Explicitly out of scope (deferred to later Stage 4D work)
- Self-consistent NEGF–Poisson iteration ($\rho \leftrightarrow G^< \leftrightarrow \Delta H$) and outer density/potential mixing.
- Spatially varying permittivity $\varepsilon(\mathbf{r})$ (dielectric slabs / gate oxides) or interior gate Dirichlet regions.
- Non-orthorhombic / skewed cells or MPI-distributed solves.
- Modifications to `dft-negf`, `Cargo.toml`, `ownership.toml`, or active `#235–#242` / `#244` branches.

## 2. Physics, Units, and Sign Contract

All quantities follow `docs/physics-conventions.md` in Hartree atomic units ($e = 1$, $\hbar = 1$, $m_e = 1$, $4\pi\varepsilon_0 = 1$):

$$-\nabla^2 \phi(x, y, z) = \frac{4\pi}{\varepsilon_r}\,\rho(x, y, z), \qquad U_{\text{el}}(x, y, z) = -e\,\phi(x, y, z) = -\phi(x, y, z), \qquad \mathbf{E} = -\nabla \phi.$$

The kernel reuses `dft_units::{Bohr, ElectrostaticPotentialHaPerE, ElectronPotentialEnergyHa}` directly so electrostatic potential and electron potential energy are distinct Rust types:

| Quantity | Rust Type / Method | Units | Sign Convention |
| --- | --- | --- | --- |
| Net charge density $\rho = \rho_{\text{ion}} - n_e$ | `ChargeDensityGrid` | $e/\text{Bohr}^3$ | Positive for excess positive charge; `from_electron_number_density(n_e)` sets $\rho = -n_e$ |
| Electrostatic potential $\phi$ | `ElectrostaticPotentialHaPerE` / `electrostatic_potential_ha_per_e()` | $\text{Ha}/(+1e)$ | Positive ($\phi > 0$) near positive net charge ($\rho > 0$); negative near excess electrons ($n_e > 0$) |
| Electron potential energy $U_{\text{el}}$ | `ElectronPotentialEnergyHa` / `electron_potential_energy_ha()` | $\text{Ha}$ | $U_{\text{el}} = -\phi$; attractive ($U_{\text{el}} < 0$) near positive charge, repulsive ($U_{\text{el}} > 0$) near excess electrons |
| Dirichlet electrode boundary | `DirichletZBoundary` | $\text{Ha}/(+1e)$ | `uniform_potentials(phi_L, phi_R)`, `uniform_electron_energies(U_L, U_R)` ($\phi = -U$), or 2D `planes_ha_per_e` |
| Electric field $\mathbf{E} = -\nabla \phi$ | Interior / half-plane finite difference | $\text{Ha}/(e\cdot\text{Bohr})$ | Points from higher $\phi$ to lower $\phi$; electrons feel force $-\nabla U_{\text{el}} = +\nabla\phi = -\mathbf{E}$ |
| Boundary electric flux $\Phi_{L,R} = \sum_{i,j} E_{z;L,R}\,\Delta x\Delta y$ | `left_boundary_flux_ha_bohr_per_e`, `right_boundary_flux_ha_bohr_per_e` | $\text{Ha}\cdot\text{Bohr}/e$ | Area-integrated $E_z$ across $z_{1/2}$ and $z_{N_z-3/2}$; satisfies $\Phi_R - \Phi_L = (4\pi/\varepsilon_r) Q_{\text{int}}$ |

### Kernel Reuse Decisions
- **Reused**: `dft_units::{Bohr, ElectrostaticPotentialHaPerE, ElectronPotentialEnergyHa}` for unit/sign contracts; `dft_numerics::RustFftPlan3d` (via `Fft3d`, planned as `[nx, ny, 1]`) for deterministic 2D periodic transverse FFTs with zero new crate dependencies; `dft_geometry::Cell` for orthorhombic periodic-cell validation.
- **Not reused**: `dft_physics::solvation::poisson` (3D fully periodic, MPI-distributed iterative PCG for spatially varying $\varepsilon(\mathbf{r})$) and `dft_physics::hartree` (3D periodic $G=0$-removed Coulomb kernel). Neither supports Dirichlet $z$ boundary planes, so a dedicated direct 2D-FFT + 1D-Thomas solver in `dft_physics::mixed_poisson` is cleaner and exact to roundoff.

## 3. Grid and Endpoint Conventions

`MixedPoissonGrid` enforces `nx >= 1`, `ny >= 1`, `nz >= 3` and `ZEndpointConvention::InclusiveDirichletPlanes`:

- **Transverse periodic axes**:
  - $x_i = i\,\Delta x$, $i \in \{0, \dots, N_x - 1\}$, $\Delta x = L_x / N_x$.
  - $y_j = j\,\Delta y$, $j \in \{0, \dots, N_y - 1\}$, $\Delta y = L_y / N_y$.
- **Dirichlet $z$ axis (inclusive boundary planes)**:
  - $z_k = k\,\Delta z$, $k \in \{0, \dots, N_z - 1\}$, $\Delta z = L_z / (N_z - 1)$.
  - Left electrode plane sits at $k = 0$ ($z_0 = 0$), interior planes at $k = 1, \dots, N_z - 2$, and right electrode plane at $k = N_z - 1$ ($z_{N_z - 1} = L_z$).
  - Because $k = 0$ and $k = N_z - 1$ are Dirichlet-clamped, `rho[[i, j, 0]]` and `rho[[i, j, nz - 1]]` do not enter the interior PDE (though they are still validated for finiteness).

### Explicit Constructors to Prevent Periodic/Dirichlet Span Confusion
- `MixedPoissonGrid::new([lx, ly, lz], [nx, ny, nz])`: `lz` is the electrode-to-electrode Dirichlet span $z_{N_z - 1} - z_0$, giving $\Delta z = L_z / (N_z - 1)$.
- `MixedPoissonGrid::from_spacing_bohr([dx, dy, dz], [nx, ny, nz])`: derives $L_x = N_x \Delta x$, $L_y = N_y \Delta y$, and $L_z = (N_z - 1)\Delta z$.
- `MixedPoissonGrid::from_orthorhombic_periodic_cell(cell, [nx, ny, nz])`: validates an axis-aligned positive orthorhombic DFT `Cell` (rejecting skewed or negative-diagonal cells) and uses the exact periodic FFT spacings $(\Delta x, \Delta y, \Delta z) = (C_x / N_x, C_y / N_y, C_z / N_z)$, placing the right Dirichlet plane at $z_{N_z - 1} = (N_z - 1) C_z / N_z = C_z - \Delta z$. This guarantees 1-to-1 grid alignment with BAANDI's periodic FFT density grid without introducing an $N_z / (N_z - 1)$ axial distortion.

## 4. Discretization and Numerical Properties

For each interior plane $k \in \{1, \dots, N_z - 2\}$, the solver directly inverts the 3D 7-point second-order finite-difference negative Laplacian:

$$(-\nabla_h^2 \phi)_{i,j,k} = -\frac{\phi_{i-1,j,k} - 2\phi_{i,j,k} + \phi_{i+1,j,k}}{\Delta x^2} - \frac{\phi_{i,j-1,k} - 2\phi_{i,j,k} + \phi_{i,j+1,k}}{\Delta y^2} - \frac{\phi_{i,j,k-1} - 2\phi_{i,j,k} + \phi_{i,j,k+1}}{\Delta z^2} = \frac{4\pi}{\varepsilon_r}\rho_{i,j,k}$$

with periodic wrapping in $(i, j)$ and exact Dirichlet values at $k = 0, N_z - 1$.

1. **2D forward FFT** in $(x, y)$ decouples the system into $N_x N_y$ independent 1D tridiagonal systems along $z$ with symmetrized transverse eigenvalues:
   $$\lambda_\perp(m_x, m_y) = \frac{4}{\Delta x^2}\sin^2\!\left(\frac{\pi \min(m_x, N_x - m_x)}{N_x}\right) + \frac{4}{\Delta y^2}\sin^2\!\left(\frac{\pi \min(m_y, N_y - m_y)}{N_y}\right) \ge 0.$$
   Symmetrizing `m.min(n - m)` ensures conjugate modes receive bit-identical eigenvalues, preserving real-space Hermitian symmetry to roundoff.
2. **Exact 1D SPD Thomas solve** along $z$: for every mode, the tridiagonal diagonal is $2/\Delta z^2 + \lambda_\perp \ge 2/\Delta z^2 > 0$ and off-diagonals are $-1/\Delta z^2$, so the matrix is strictly irreducibly diagonally dominant SPD (pivots strictly $> 1/\Delta z^2$, zero pivoting required, $O(N_z)$ exact solve).
3. **2D inverse FFT** reconstructs interior real-space planes and checks that the discarded imaginary residual satisfies $\max|\text{Im}(\phi)| \le 10^{-10} \max(1, \|\phi\|_\infty)$ (fail-closed `MixedPoissonError::ImaginaryResidual` otherwise).
4. **Independent real-space diagnostics**: every solve evaluates the real-space 7-point residual and the exact discrete Gauss-law balance across the interior control volume $[z_{1/2}, z_{N_z - 3/2}]$:
   $$\Phi_R - \Phi_L = \sum_{i,j}\left(E_{z,R}(i,j) - E_{z,L}(i,j)\right)\Delta x\Delta y = \frac{4\pi}{\varepsilon_r}\sum_{i,j}\sum_{k=1}^{N_z-2}\rho_{i,j,k}\,\Delta x\Delta y\Delta z = \frac{4\pi}{\varepsilon_r}Q_{\text{int}}.$$
5. **M-matrix maximum principle**: because the 7-point operator is a discrete M-matrix, nonnegative charge ($\rho \ge 0$) with grounded boundaries ($\phi_L = \phi_R = 0$) guarantees $\phi \ge 0$ everywhere without transverse Gibbs ringing.

## 5. Verification Coverage (`crates/dft-physics/tests/mixed_poisson_3d.rs`)

- **Vacuum nonzero-boundary ramp**: exact linear $\phi(z)$, $U_{\text{el}}(z) = -\phi(z)$, uniform $E_z$, exact $\varepsilon_r$-invariance across `[8, 6, 17]`, `[4, 4, 3]`, `[1, 1, 11]`, `[5, 7, 10]`, `Planes` vs `Uniform` parity, and `uniform_electron_energies` sign contract.
- **Transverse Fourier harmonic mode ($\rho = 0$)**: discrete-exact hyperbolic decay ($\tilde{\kappa} = \frac{2}{\Delta z}\operatorname{asinh}(\frac{\Delta z}{2}\sqrt{\lambda_\perp})$) to `< 1e-13 Ha/e` AND $O(h^2)$ convergence to the continuous mode across `(8, 8, 9) -> (64, 64, 65)`.
- **3D transverse Fourier interior source**: combined nonzero boundaries + 3D sinusoidal source ($\varepsilon_r = 3.9$), verified both discrete-exact (`< 1e-13 Ha/e`) and $O(h^2)$ continuous convergence.
- **$k_\perp = 0$ planar sources**: exact quadratic parabola for uniform slab (`< 1e-13 Ha/e`), $O(\Delta z^2)$ convergence for $\sin(3\pi z/L_z)$ across `nz - 1 in {16, 32, 64, 128}`, and off-center Gaussian sheet image-charge lever rule $\Phi_R / (-\Phi_L) = z_c / (L_z - z_c)$.
- **General 3D asymmetric residual, flux, superposition, reuse, and boundary-$\rho$ invariance**: independent inline 7-point stencil residual (`< 1e-12`), discrete Gauss flux balance (`< 1e-12`), linearity (`< 1e-13`), bit-identical solver reuse, and exact invariance to finite $\rho$ on boundary planes $k = 0, N_z - 1$.
- **Gauge-shift invariance**: shifting boundaries by $+\Delta\phi$ shifts $\phi$ by $+\Delta\phi$ and $U_{\text{el}}$ by $-\Delta\phi$ (`< 1e-13`), leaving fluxes and residuals invariant (`< 1e-12`).
- **Sign, permittivity, reflection, translation, and `Cell` canaries**: positive charge vs electron number density (`from_electron_number_density`) vs neutral sum, $1/\varepsilon_r$ scaling, $z$-reflection, periodic $(x, y)$ translation, and `from_orthorhombic_periodic_cell` spacing parity.
- **Fail-closed guards**: invalid dimensions (`nx=0`, `ny=0`, `nz<3`, overflow), non-positive/non-finite/subnormal lengths, skewed or left-handed cells, $\varepsilon_r < 1$ or non-finite, NaN/Inf in source/boundaries/shift, negative `n_e`, and shape mismatches.

## 6. Proposed Interface and Local Handoff to `%4` (NEGF Owner)

This kernel lives purely in `crates/dft-physics/src/mixed_poisson.rs` with zero changes to `crates/dft-negf`. For later Stage 4D self-consistent coupling ($\rho(x, y, z) \to \phi \to \Delta U_{\text{el}} \to \Delta H$), the intended incremental feedback contract is:

```rust
// 1. Align Poisson grid 1-to-1 with the orthorhombic DFT periodic density grid:
let grid = MixedPoissonGrid::from_orthorhombic_periodic_cell(&cell, fft_dims)?;
let mut poisson = MixedPoissonSolver::new(grid, relative_permittivity)?;

// 2. From NEGF nonequilibrium electron density difference delta_n_e(r) = n_e(r) - n_e^eq(r) (Bohr^-3):
let delta_rho = ChargeDensityGrid::from_electron_density_delta(&delta_n_e)?;

// 3. Electrode bias boundary in electron-energy units (e.g., lead Fermi shifts delta_mu_L, delta_mu_R in Ha):
//    Note: U_el = -phi, so raising lead electron energy by +delta_mu corresponds to phi = -delta_mu.
let boundary = DirichletZBoundary::uniform_electron_energies(
    ElectronPotentialEnergyHa(delta_mu_left_ha),
    ElectronPotentialEnergyHa(delta_mu_right_ha),
)?;

// 4. Solve for delta_phi (Ha/e) and extract delta_U_el = -delta_phi (Ha) for Hamiltonian feedback:
let sol = poisson.solve(&delta_rho, &boundary)?;
let delta_u_el_ha: Array3<f64> = sol.electron_potential_energy_ha();
// Future adapter (in dft-engine / transport driver, not in dft-negf core):
//   - Project delta_u_el_ha onto the localized/projected channel basis:
//       Delta H_{alpha, beta} = <phi_alpha | delta_U_el(r) | phi_beta>
//   - Verify electrode-plane alignment between lead self-energy reference and k = 0, nz - 1
//   - Wrap in outer Broyden/Pulay mixing loop with explicit charge/potential convergence gates.
```

### Open Integration Items Reserved for Later Stage 4D
1. **Real-space density reconstruction & basis projection**: mapping NEGF lesser Green's function $G^<$ in the projected channel basis onto `delta_n_e: Array3<f64>` and projecting `delta_u_el_ha` back to $\Delta H_{\alpha\beta}$ (preserving Hermiticity and lead-block alignment).
2. **Buffer-layer / boundary-plane alignment**: ensuring the two Dirichlet planes $k = 0$ and $k = N_z - 1$ sit inside the screened electrode buffer regions where `delta_n_e` vanishes and $\Delta U_{\text{el}}$ matches the shifted lead potential $(\Delta \mu_L, \Delta \mu_R)$.
3. **Spatially varying $\varepsilon(\mathbf{r})$ and gate electrodes**: requires extending beyond the direct constant-$\varepsilon_r$ FFT+Thomas kernel (e.g., preconditioned CG using this constant-$\varepsilon_r$ direct solver as an exact preconditioner!).
