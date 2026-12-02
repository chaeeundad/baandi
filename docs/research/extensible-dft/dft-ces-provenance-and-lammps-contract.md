# DFT-CES & DFT-CES2 Provenance, Clean-Room Physics Specification, and LAMMPS Library Contract

- **ADR**: [ADR 0068](../../decisions/0068-rust-dft-ces-and-lammps-library-loading.md)
- **Related ADR**: [ADR 0064](../../decisions/0064-qmmm-dft-ces-and-subtractive-embedding-seam.md)
- **Rust Modules**: `crates/dft-physics/src/ces.rs`, `crates/dft-physics/src/embedding.rs`, `crates/dft-lammps/src/{lib,resolve,ffi,registry}.rs`, `crates/dft-cli/src/{ces,setup}.rs`

## 1. Source Provenance & License Audit

All DFT-CES and DFT-CES2 functionality in BAANDI is an **independent clean-room Rust implementation** derived solely from the published scientific equations and documented coupling workflows below.

| Reference | Citation / URL | Audited Commit | Inspected Non-QE Files | Observed License | Reuse Decision |
|---|---|---|---|---|---|
| **DFT-CES (2016) Paper** | H.-K. Lim, H. Lee, H. Kim, *J. Chem. Theory Comput.* **2016**, 12(10), 5088–5099 (`doi:10.1021/acs.jctc.6b00469`) | Published article | Published equations & mean-field algorithm | Published scientific literature | Equations & physical conventions reproduced independently |
| **DFT-CES Repo** | `https://github.com/SeungJay/DFT-CES` | `main` @ `08f2242106c0eb4af90c40228c1c986b27353b3e` (2026-07-03) | `README.md`, `DFT-CES_DFT/v6.3/License`, `DFT-CES_MD/v. 11Aug17/{License,grid.cpp,fix_gridforce.cpp}` (QE `.patch`/`.f90` **not read or copied** per `AGENTS.md`) | "GNU General Public License" without version or SPDX (`license: null` on GitHub API) | **No code copied or translated**; inspected to verify signs/units/CIC gridding, implemented independently in Rust |
| **DFT-CES2 (2025) Paper** | T. Jang, S.-J. Shin, H.-K. Lim, W. A. Goddard III, H. Kim, *JACS Au* **2025**, 5(4), 2047–2058 (`doi:10.1021/jacsau.5c00176`) | Published article | Published equations, Pauli repulsion parameters, interaction partitioning | Published scientific literature | Equations & physical conventions reproduced independently |
| **DFT-CES2 Repo** | `https://github.com/dft-ces/dft-ces2` | `main` @ `71b163934b0ba4218f7425fb406e86652504e76d` (2026-07-22) | `README.md`, `example/{qmmm_dftces2.sh,base.in.lammps}`, `lammps-2Aug2023.patch`, `tools/1-cube/cube_dip_parse.c`, `tools/3-poisson/dipc2.cpp` (QE `.patch` files **not read or copied** per `AGENTS.md`) | No `LICENSE` file (`license: null`; copyright notice only) | **No code copied or translated**; inspected to verify coupling order/Pauli/induction/bound-charge conventions, implemented independently in Rust |
| **LAMMPS C Library API** | `https://docs.lammps.org/Library.html` (`lammps/lammps`, `library.h`) | Public C API documentation (`stable_30Sep2026_update1` source pin) | Public C API documentation only (no LAMMPS headers or code copied) | `GPL-2.0-only` | Runtime `dlopen` only (`dft-lammps`, no bundling, no linking exception; see ADR 0068 §1) |

### Compliance with BAANDI `AGENTS.md`
1. **QE source rule**: No Quantum ESPRESSO source code or QE patch files (`Mod.patch`, `PP.patch`, `PW.patch`, `dft_ces.f90`, `mod.patch`, `pp.patch`, `pw.patch`, `new*.patch`) were read, cloned, transcribed, or copied.
2. **License & SPDX rule**: Because neither `SeungJay/DFT-CES` nor `dft-ces/dft-ces2` carries a verified `GPL-3.0-or-later`-compatible SPDX declaration, zero code lines or expressions were copied or ported. Every Rust routine was written cleanly from the mathematical specification.
3. **LAMMPS `GPL-2.0-only` boundary**: Mirrors `docs/legal/license-transition-2026-12.md` §6 (Intel oneMKL). BAANDI is source-only `GPL-3.0-or-later` with no linking exception and never commits or redistributes LAMMPS binaries.

---

## 2. Reproduced Mathematical & Behavioral Specification

### 2.1 Coupling Order (Outer Mean-Field QM ↔ MD Self-Consistent Loop)
Reproducing Lim et al. (*JCTC* 2016) and Jang et al. (*JACS Au* 2025):

1. **Iteration $k = 0$ (Vacuum QM SCF)**:
   - Run periodic Kohn–Sham SCF with $\rho_{\mathrm{MM}}^{(0)} = 0$, $V_{\mathrm{Pauli}}^{(0)} = 0$.
   - Extract on the exact density FFT grid $(N_x, N_y, N_z)$:
     - Zero-mean QM electrostatic potential $\phi_{\mathrm{QM}}^{(0)}(\mathbf{r}) = -(V_H(\mathbf{r}) + V_{\mathrm{ion}}^{\mathrm{loc}}(\mathbf{r}) - \overline{V_{\mathrm{ion}}^{\mathrm{loc}}})$ in $\mathrm{Ha}/e$ (strictly excluding $V_{\mathrm{xc}}$, per ADR 0017).
     - QM valence electron number density $n_{\mathrm{QM}}^{(0)}(\mathbf{r}) \ge 0$ in $\mathrm{Bohr}^{-3}$.
   - **DFT-CES2 only**: For each solvent atom species $b$ with isotropic polarizability $\alpha_b$ ($\mathrm{Bohr}^3$) and Pauli repulsion coefficient $a_b$ ($\mathrm{Ha}\cdot\mathrm{Bohr}^3$), compute the Gaussian convolution radius
     $$\sigma_b = \left(\sqrt{\frac{2}{\pi}}\,\frac{\alpha_b}{3}\right)^{1/3}\quad [\mathrm{Bohr}],$$
     and prepare the blurred QM density grid
     $$\hat{\rho}_{\mathrm{QM}}^{(k)}(\mathbf{r}; \sigma_b) = \left(n_{\mathrm{QM}}^{(k)} * G_{\sigma_b}\right)(\mathbf{r}), \qquad \widehat{G_\sigma}(\mathbf{G}) = \exp\!\left(-\frac{\sigma^2 G^2}{2}\right)$$
     (zeroing even-axis Nyquist modes so $\hat{\rho}_{\mathrm{QM}}$ is strictly real on both orthorhombic and triclinic cells and conserves total electron number $\Delta V \sum_{\mathbf{r}} \hat{\rho}_{\mathrm{QM}}(\mathbf{r}; \sigma_b) = N_e$).

2. **MD Equilibration and Production Averaging (via `liblammps` `fix external pf/callback`)**:
   - Solvent atoms move under classical MM force-field interactions plus the external QM grid forces injected through `lammps_set_fix_external_callback`:
     - **Electrostatic grid energy & force** (both DFT-CES and DFT-CES2; verified against `fix_gridforce.cpp` where QE electron potential $-\phi_{\mathrm{QM}}$ is multiplied by `weight = -1`):
       $$U_a^{\mathrm{elec}} = +q_a\,\phi_{\mathrm{QM}}^{(k)}(\mathbf{r}_a), \qquad \mathbf{F}_a^{\mathrm{elec}} = -q_a\,\nabla\phi_{\mathrm{QM}}^{(k)}(\mathbf{r}_a).$$
     - **2nd-order induced polarization energy & force** (DFT-CES2, verified against `triInterInduce` in `lammps-2Aug2023.patch`, expressed cleanly in Hartree atomic units where the `real`-unit constant `0.237154` reduces to `1/2`):
       $$\mathbf{E}_{\mathrm{QM}}(\mathbf{r}_a) = -\nabla\phi_{\mathrm{QM}}^{(k)}(\mathbf{r}_a), \qquad \mathbf{p}_a^{\mathrm{eff}} = \frac{1}{2}\,\alpha_{b(a)}\,\mathbf{E}_{\mathrm{QM}}(\mathbf{r}_a),$$
       $$U_a^{\mathrm{ind}} = -\frac{1}{2}\,\alpha_{b(a)}\,|\mathbf{E}_{\mathrm{QM}}(\mathbf{r}_a)|^2, \qquad \mathbf{F}_a^{\mathrm{ind}} = +\frac{1}{2}\,\alpha_{b(a)}\,\nabla\!\left(|\mathbf{E}_{\mathrm{QM}}(\mathbf{r}_a)|^2\right).$$
       The $\frac{1}{2}$ factor in $\mathbf{p}_a^{\mathrm{eff}}$ (matching `Polar2 = Polar / 2` in `fix_gridforce.cpp`) accounts for MM solvent self-polarization energy so the QM embedding energy $\int \phi_{\mathrm{QM}}\rho_{\mathrm{bound}}\,d\mathbf{r} = -\frac{1}{2}\alpha_b|\mathbf{E}_{\mathrm{QM}}|^2$ is exact in linear response.
     - **Pauli repulsion grid energy & force** (DFT-CES2, verified against `triInterRep` where `RepX = a_b * 627.509474 kcal/mol·Bohr^3`):
       $$U_a^{\mathrm{Pauli}} = +a_{b(a)}\,\hat{\rho}_{\mathrm{QM}}^{(k)}(\mathbf{r}_a; \sigma_{b(a)}), \qquad \mathbf{F}_a^{\mathrm{Pauli}} = -a_{b(a)}\,\nabla\hat{\rho}_{\mathrm{QM}}^{(k)}(\mathbf{r}_a; \sigma_{b(a)}).$$
   - Run `equil_steps` equilibration steps (forces applied, grids not accumulated), followed by `average_steps` production steps sampling every `sample_interval` steps to accumulate:
     - Time-averaged permanent MM charge density $\langle\rho_{\mathrm{MM}}^{\mathrm{perm}}(\mathbf{r})\rangle$ ($e/\mathrm{Bohr}^3$).
     - In DFT-CES2: time-averaged induced polarization density $\langle\mathbf{P}(\mathbf{r})\rangle$ ($e/\mathrm{Bohr}^2$), converted into bound charge density $\rho_{\mathrm{bound}}(\mathbf{r}) = -\nabla\cdot\langle\mathbf{P}(\mathbf{r})\rangle$ (verified against `tools/1-cube/cube_dip_parse.c`) and summed with permanent charge $\langle\rho_{\mathrm{MM}}\rangle = \langle\rho_{\mathrm{MM}}^{\mathrm{perm}}\rangle + \rho_{\mathrm{bound}}$, plus time-averaged species number densities $\langle n_b^{\mathrm{MM}}(\mathbf{r})\rangle$ ($\mathrm{Bohr}^{-3}$).
     - Time-averaged total MM potential energy $\langle E_{\mathrm{MM}}^{\mathrm{tot}}\rangle$ and external QM-grid contribution $\langle E_{\mathrm{grid}}^{\mathrm{MM}}\rangle$.

3. **MM → QM Grid Post-Processing & Mixing**:
   - Optional spectral Gaussian smearing of $\langle\rho_{\mathrm{MM}}\rangle$ with width $\sigma_{\mathrm{chg}}$ (Bohr): $\tilde{\rho}_{\mathrm{MM}}(\mathbf{G}) = \langle\rho_{\mathrm{MM}}\rangle(\mathbf{G}) e^{-\sigma_{\mathrm{chg}}^2 G^2 / 2}$ (conserving $\mathbf{G}=\mathbf{0}$ total charge).
   - **DFT-CES2 Pauli potential on QM grid**:
     $$V_{\mathrm{Pauli}}^{\mathrm{raw}}(\mathbf{r}) = \sum_b a_b \left(\langle n_b^{\mathrm{MM}}\rangle * G_{\sigma_b}\right)(\mathbf{r}) \quad [\mathrm{Ha}],$$
     preserving its $\mathbf{G}=\mathbf{0}$ mean (repulsive positive potential added directly to $V_{\mathrm{eff}}(\mathbf{r})$).
   - Linear damping with mixing parameter $\beta \in (0, 1]$ for $k \ge 1$:
     $$\rho_{\mathrm{MM}}^{\mathrm{in},(k+1)} = (1 - \beta)\rho_{\mathrm{MM}}^{\mathrm{in},(k)} + \beta\langle\rho_{\mathrm{MM}}^{(k)}\rangle, \qquad V_{\mathrm{Pauli}}^{\mathrm{in},(k+1)} = (1 - \beta)V_{\mathrm{Pauli}}^{\mathrm{in},(k)} + \beta V_{\mathrm{Pauli}}^{\mathrm{raw},(k)}.$$

4. **Iteration $k + 1$ (Embedded QM SCF) & Convergence Check**:
   - Solve BAANDI periodic Kohn–Sham SCF with `CesGridInput { dims, rho_mm_e_per_bohr3, v_pauli_ha }` (`dft-physics::embedding`):
     - Spectral Poisson solve $-\nabla^2 \phi_{\mathrm{MM}} = 4\pi(\rho_{\mathrm{MM}} - \bar{\rho}_{\mathrm{MM}})$ ($\mathbf{G}=\mathbf{0}$ and even-Nyquist zeroed).
     - Electron potential energy $V_{\mathrm{KS}}^{\mathrm{grid}}(\mathbf{r}) = -\phi_{\mathrm{MM}}(\mathbf{r}) + V_{\mathrm{Pauli}}(\mathbf{r})$ (`ElectronPotentialEnergyHa`).
     - Exact spectral QM-ion energy $E_{\mathrm{ion\text{-}MM}}^{\mathrm{grid}} = \sum_I Z_I \phi_{\mathrm{MM}}(\mathbf{R}_I)$ and analytic spectral QM-ion force $\mathbf{F}_I^{\mathrm{ion\text{-}MM,grid}} = -Z_I\nabla\phi_{\mathrm{MM}}(\mathbf{R}_I)$.
   - Evaluate double-counting-free internal QM energy change (matching the DFT-CES2 convergence test):
     $$E_{\mathrm{ces}}^{\mathrm{QM},(k)} = E_{\mathrm{el\text{-}MM}}^{(k)} + E_{\mathrm{ion\text{-}MM}}^{(k)} + E_{\mathrm{Pauli}}^{(k)}, \qquad E_{\mathrm{QM}}^{\mathrm{internal},(k)} = E_{\mathrm{QM}}^{\mathrm{emb},(k)} - E_{\mathrm{ces}}^{\mathrm{QM},(k)},$$
     $$\Delta E_{\mathrm{QM}}^{\mathrm{internal}} = \left|E_{\mathrm{QM}}^{\mathrm{internal},(k)} - E_{\mathrm{QM}}^{\mathrm{internal},(k-1)}\right|.$$
   - Converged when $\Delta E_{\mathrm{QM}}^{\mathrm{internal}} \le \varepsilon_E$ and $\|\rho_{\mathrm{MM}}^{\mathrm{in},(k+1)} - \rho_{\mathrm{MM}}^{\mathrm{in},(k)}\|_\infty \le \varepsilon_\rho$.

### 2.2 Charge Gridding, Trilinear Interpolation, and Exact Adjoint Identity
- **Cloud-In-Cell (CIC) deposition** (`deposit_charges_cic`): each particle at periodic fractional coordinates $(s_x, s_y, s_z) \in [0, 1)^3$ maps to scaled grid indices $(u_x, u_y, u_z) = (s_x N_x, s_y N_y, s_z N_z)$ and distributes its weight $w_a$ ($q_a$ for charge density, $1$ for species number density) across the 8 enclosing grid vertices with trilinear weights $W_{\delta_x,\delta_y,\delta_z} = t_x t_y t_z$, divided by the voxel volume $\Delta V = \Omega / (N_x N_y N_z)$.
- **Trilinear force & value interpolation** (`sample_grid_trilinear_and_gradient`): evaluates $f(\mathbf{r}_a) = \sum_{\mathbf{g}} W_{\mathbf{g}}(\mathbf{r}_a) f_{\mathbf{g}}$ and exact analytic gradient $\nabla_{\mathbf{r}} f = A^{-T} \nabla_{\mathbf{s}} f$ (valid for both orthorhombic and general triclinic cells $A$ with lattice vectors as columns).
- **Adjoint conservation**: Because the same trilinear weights are used for grid-to-particle interpolation and particle-to-grid deposition, the inner-product adjoint identity
  $$\sum_a w_a f(\mathbf{r}_a) = \Delta V \sum_{\mathbf{g}} \rho_{\mathrm{CIC}}(\mathbf{g}) f_{\mathbf{g}}$$
  holds to machine precision ($\sim 10^{-15}$), ensuring exact energy consistency between QM-grid evaluation and MM-grid deposition.

### 2.3 Units and Sign Conventions

| Quantity | BAANDI Internal | LAMMPS `real` | LAMMPS `metal` | LAMMPS `electron` |
|---|---|---|---|---|
| Length | `Bohr` | `Å` ($\times 0.529177210903$) | `Å` ($\times 0.529177210903$) | `Bohr` ($\times 1$) |
| Energy | `Ha` | `kcal/mol` ($\times 627.5094740631$) | `eV` ($\times 27.211386245988$) | `Ha` ($\times 1$) |
| Force | `Ha/Bohr` | `kcal/(mol·Å)` ($\times 1185.821048...$) | `eV/Å` ($\times 51.4220674763...$) | `Ha/Bohr` ($\times 1$) |
| Charge | `e` | `e` ($\times 1$) | `e` ($\times 1$) | `e` ($\times 1$) |
| Electrostatic potential $\phi$ | `Ha/e` ($+1e$ probe) | — (converted inside Rust callback) | — | — |
| Electron potential $V_{\mathrm{el}}$ | `Ha` ($-\phi + V_{\mathrm{Pauli}}$) | — | — | — |

### 2.4 Double-Counting-Free Energy Ledger & Frame-Matched Sampling Contract
To avoid double counting the QM–MM interaction energy that appears both inside the embedded QM total energy ($E_{\mathrm{ces}}^{\mathrm{QM}}$) and inside LAMMPS's `fix_modify energy yes` potential energy ($E_{\mathrm{grid}}^{\mathrm{MM}}$):
- **Timestep-based production cadence**: With `fix external pf/callback 1 1`, LAMMPS invokes `FixExternal::setup()` at the starting timestep $t_0$ before advancing the integrator. BAANDI applies physical forces on setup callbacks but samples **only** completed production timesteps $t_k = t_0 + k \cdot \Delta_{\mathrm{sample}}$ ($t_k > t_0$, each eligible timestep counted once). If `average_steps < sample_interval`, zero samples are collected and BAANDI fails cleanly.
- **Fail-closed `fix_modify <fix_id> energy yes` verification**: Before equilibration/production, BAANDI runs a zero-step (`run 0 pre yes post no`) energy-sensitivity probe confirming that `lammps_get_thermo("pe")` tracks `lammps_fix_external_set_energy_global` with unit slope (`+100.0`). Incompatible scripts (`fix_modify <fix_id> energy no` or omitted `energy yes`) are rejected before any subtraction occurs.
- **Exact same-frame averaging & ramp invariance (`start`/`stop`)**: Each sampling interval executes as a continuous Verlet chunk passing the shared production span `run <chunk> start <t_0> stop <t_0 + N> pre <yes|no> post no` (`pre yes` on chunk 1, `pre no` thereafter). Passing the common `start`/`stop` preserves LAMMPS's ramp fraction $(t - t_0)/N$ for ramped fixes (such as `fix nvt temp T_0 T_1`, `fix npt`, `fix deform`) so MD trajectories are bit-for-bit invariant to `sample_interval`, while ensuring LAMMPS tallies `pe(t_k)` after `fix_external_set_energy_global` and `final_integrate` complete on frame $t_k$. Total MM potential energy $\langle E_{\mathrm{MM}}^{\mathrm{tot}}\rangle$, external coupling energy $\langle E_{\mathrm{grid}}^{\mathrm{MM}}\rangle$, QM–MM BJ dispersion $\langle E_{\mathrm{disp}}^{\mathrm{QM\text{-}MM}}\rangle$, and MM charge/species densities are therefore averaged over the **exact same frame set** $\{t_1, \dots, t_M\}$:
$$E_{\mathrm{MM}}^{\mathrm{pure}} = \frac{1}{M}\sum_{k=1}^M \left(E_{\mathrm{MM}}^{\mathrm{tot}}(t_k) - E_{\mathrm{grid}}^{\mathrm{MM}}(t_k)\right) = \langle E_{\mathrm{MM}}^{\mathrm{tot}}\rangle - \langle E_{\mathrm{grid}}^{\mathrm{MM}}\rangle,$$
$$E_{\mathrm{tot}}^{\mathrm{CES}} = E_{\mathrm{QM}}^{\mathrm{internal}} + E_{\mathrm{ces}}^{\mathrm{QM}} + E_{\mathrm{MM}}^{\mathrm{pure}} + E_{\mathrm{disp}}^{\mathrm{QM\text{-}MM}} = E_{\mathrm{QM}}^{\mathrm{emb}} + E_{\mathrm{MM}}^{\mathrm{pure}} + E_{\mathrm{disp}}^{\mathrm{QM\text{-}MM}}.$$

### 2.5 Surface & Solvent Extensions (Full DFT-CES2 Feature Parity in Pure Rust)
All four DFT-CES2 surface/solvent extensions from `dft-ces/dft-ces2` are implemented independently in pure Rust without requiring custom LAMMPS patches:

1. **Periodic Slab Dipole Correction (`[ces.dipole_correction]`, `apply_slab_dipole_correction`)**:
   - Reproduces the 1D charge-conserving dipole sheet cancellation (`dipc2.cpp` in `dft-ces/dft-ces2`, fixing the original $y$-axis inner-loop typo) along any crystal axis (`0`, `1`, or `2`) at fractional plane `position_frac` inside the vacuum gap.
   - Cancels the net periodic dipole of $\rho_{\mathrm{MM}}$ to $< 10^{-12}$ while conserving total charge to $< 10^{-12}$.
2. **TIP4P Virtual M-Site Variational Chain-Rule Forces (`[md.lammps.tip4p]`, `Tip4pGeometry`)**:
   - Pairs rigid water oxygen (`id`) with its two bonded hydrogens (`id+1`, `id+2`, decoding 4-byte `SMALLBIG` or 8-byte `BIGBIG` LAMMPS `tagint` via `lammps_extract_setting("tagint")`).
   - Evaluates electrostatic and 2nd-order induction potentials/gradients at the virtual M-site $\mathbf{r}_M = \mathbf{r}_O + \frac{\alpha}{2}\big((\mathbf{r}_{H_1}-\mathbf{r}_O) + (\mathbf{r}_{H_2}-\mathbf{r}_O)\big)$ (with PBC minimum-image unwrapping and $\alpha = d_{OM} / (d_{OH}\cos(\theta/2))$), evaluates Pauli repulsion at the physical oxygen nucleus $\mathbf{r}_O$, and redistributes forces variationally:
     $$\mathbf{F}_O = \mathbf{F}_O^{\mathrm{Pauli}} + (1 - \alpha)\mathbf{F}_M, \qquad \mathbf{F}_{H_1} = \mathbf{F}_{H_2} = \frac{\alpha}{2}\mathbf{F}_M.$$
   - Verified against central finite differences on all 9 Cartesian coordinates to $< 10^{-10}\,\mathrm{Ha/Bohr}$, and verified live inside upstream `liblammps` (`TotEng` constant to $\pm 0.04\,\mathrm{kcal/mol}$ across MD steps).
3. **Becke–Johnson Damped $C_6$ Dispersion (`[[ces.bj_dispersion]]`, `evaluate_bj_dispersion_qm_mm`)**:
   - Evaluates periodic QM–MM dispersion $E_{\mathrm{disp}} = -\sum_{i\in\mathrm{QM}, j\in\mathrm{MM}} C_{6,ij}/(r_{ij}^6 + R_{0,ij}^6)$ (with optional cutoff shift and DFT-CES2 default $\beta = 2.1$ scaling `BjDispersionPair::r0_from_polarizability`), returning exact analytic forces on both QM and MM atoms (verified against central FD $< 10^{-10}$ and Newton's 3rd law $< 10^{-14}$ on triclinic cells).
4. **Outer-Loop QM Ionic Relaxation (`ces.qm_relax = true`)**:
   - On iterations $k \ge 1$, invokes `baandi relax` under the fixed MM embedding potential (`rho_mm_in.cube`, `v_pauli_in.cube`) AND variationally injects the time-averaged per-QM-unit-cell BJ dispersion forces $\langle\mathbf{F}_I^{\mathrm{disp}}\rangle$ (via linear external potential $E_{\mathrm{ext}}(\mathbf{R}) = -\sum_I \langle\mathbf{F}_I^{\mathrm{disp}}\rangle \cdot (\mathbf{R}_I - \mathbf{R}_I^{\mathrm{ref}})$ so L-BFGS/FIRE line searches see exact $\mathbf{F} = -\nabla E$, matching `qmmm_dftces2.sh`'s `ATOMIC_FORCES` injection). Partial relaxation steps hitting `[relax].max_steps` are accepted cleanly and updated QM coordinates feed the next MD pass.
   - All MM energies (`e_mm_total_ha`, `e_mm_grid_ha`, `e_mm_pure_ha`), `e_disp_qm_mm_ha`, and `qm_dispersion_forces_ha_bohr` in the ledger are normalized by `supercell_factor` so every quantity is extensive per 1 QM unit cell (matching `qmmm_dftces2.sh`).

### 2.6 LAMMPS Input Script Notes for Unmodified Upstream `liblammps`
- **Ordering with `minimize`**: Place any pure-MM `minimize` command *before* `fix <id> all external pf/callback 1 1` in the LAMMPS script, because BAANDI binds the Rust callback immediately after loading the script and before issuing `run <equil_steps>` / `run <average_steps>`.
- **Slab boundary conditions**: For 2D slab interfaces with confining $z$-walls, use `boundary p p f` and `kspace_modify slab 3.0` (matching the DFT-CES2 slab convention), and place the lower exclusion plane above the topmost QM adsorbate nucleus so MM point charges cannot collapse onto bare QM cores in pure-electrostatic DFT-CES.

---

## 3. LAMMPS Library Resolution & Setup Contract

1. **Resolution precedence**:
   1. Input file `[md.lammps].library_path` (relative to input file directory).
   2. `--config <FILE>` (`[md.lammps].library_path` or `[lammps].library_path`, relative to `<FILE>` directory).
   3. `~/.baandi.conf` (`[md.lammps].library_path` or `[lammps].library_path`, relative to `~`).
   4. BAANDI managed cache (`$XDG_CACHE_HOME/baandi/lammps/<pin>/lib/<lib>` or `~/.cache/baandi/lammps/...`).
2. **Fail-closed semantics**: If an explicit path (tier 1, 2, or 3) fails to open or fails compatibility checks, BAANDI aborts immediately, naming the exact config source, raw/resolved paths, and failure reason — never silently falling through to a lower tier.
3. **Output provenance**: Every run records `library_path`, `library_source`, `version`, `version_code`, and `mpi_mode` (`serial` / `mpi`) in `results.json`.
4. **Execution vs setup**: `baandi ces input.toml` never downloads or compiles `liblammps`. On unconfigured/uncached setups it instructs the user to run `baandi setup lammps` (backed by `registry/lammps.json` and `scripts/fetch_lammps.py` with pinned upstream `stable_30Sep2026_update1` source SHA-256 `60e648992f6edf3c47e2093a1c0a0bcce42fb89b7ac4370f15ab56abc0b0eea6`, building a self-contained `liblammps` with `MOLECULE`, `KSPACE`, and `RIGID` and zero third-party shared-library dependencies).

---

## 4. Real `liblammps` + PseudoDojo PBE Surface-Reaction Verification

To validate the complete Rust DFT-CES / DFT-CES2 stack end-to-end against a real upstream `liblammps` shared library (not only mock libraries), we benchmarked water dissociation on a 2-layer `MgO(001)` terrace slab:

$$^*\mathrm{H}_2\mathrm{O}/\mathrm{MgO}(001) \longrightarrow (^*\mathrm{OH} + ^*\mathrm{H})/\mathrm{MgO}(001)$$

### Setup & Provenance
- **QM subsystem**: `MgO(001)` 2-layer `(1×1)` slab (`4 Mg + 4 O`) + adsorbed `*H2O` (reactant) or `*OH + *H` (product) in an `a = b = 4.212 Å`, `c = 15.000 Å` cell; PseudoDojo PBE norm-conserving UPFs (`Mg`, `O`, `H`), `ecutwfc = 60 Ry`, `40×40×144` FFT grid, Gamma-only (`14,049` PWs), 40 bands, `standard_threshold_ha = 1e-6`.
- **MM subsystem**: Unmodified upstream LAMMPS **`stable_30Sep2026_update1`** (`liblammps.dylib`, `version = 2026-09-30`, `mpi_mode = serial`, loaded via Tier 4 BAANDI managed cache, `otool -L` verified zero third-party deps), `3×3×1` lateral supercell (`12.636 × 12.636 × 15.0 Å`, `supercell_factor = 9`) containing **27 explicit rigid TIP4P/2005 water molecules** (`lj/cut/tip4p/long`, `pppm/tip4p 1e-4`, `kspace_modify slab 3.0`, SHAKE, NVT 300 K, `1000` equil + `2000` avg steps, `sample_interval = 5`, `400` samples/iter).
- **Coupling controls**: `[md.lammps.tip4p]` M-site variational forces, `[ces.dipole_correction]` (`axis = 2`, `position_frac = 0.92`, `z = 13.8 Å`), `charge_smearing_bohr = 0.5`, `mixing_beta = 0.7`, `energy_tol_ha = 2e-4`, `density_tol = 2e-2`; DFT-CES2 additionally enables 2nd-order induction, Pauli repulsion (`O`, `H`), and 6 `(Mg/O/H × MM O/H)` `[[ces.bj_dispersion]]` pairs.

### Measured Results (4/4 Outer Loops Converged; Frame-Matched Timesteps `[1105..3100]`, Extensive Per QM Unit Cell)

| Method | State | Outer Iters | Converged | Final $\|\Delta E_{\mathrm{QM,int}}\|$ (Ha) | $E_{\mathrm{QM}}^{\mathrm{emb}}$ (Ha) | $E_{\mathrm{ces}}^{\mathrm{QM}}$ (Ha) | $E_{\mathrm{MM}}^{\mathrm{pure}}$ (Ha) | $E_{\mathrm{disp}}^{\mathrm{QM\text{-}MM}}$ (Ha) | $E_{\mathrm{tot}}^{\mathrm{CES}}$ (Ha) | Wall Time |
|---|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| **Vacuum PBE** | `*H2O` | — | yes | — | `-321.623638` | `0.000000` | — | `0.000000` | `-321.623638` | `4.3 s` |
| **Vacuum PBE** | `*OH + *H` | — | yes | — | `-321.580219` | `0.000000` | — | `0.000000` | `-321.580219` | `4.2 s` |
| **DFT-CES** (`liblammps` `2026-09-30`) | `*H2O` | 6 | **yes** | `1.70e-4` | `-321.650819` | `-0.032833` | `-0.040001` | `0.000000` | `-321.690819` | `32.7 s` |
| **DFT-CES** (`liblammps` `2026-09-30`) | `*OH + *H` | 5 | **yes** | `1.66e-4` | `-321.612546` | `-0.035588` | `-0.041390` | `0.000000` | `-321.653936` | `25.9 s` |
| **DFT-CES2** (`liblammps` `2026-09-30`) | `*H2O` | 3 | **yes** | `1.97e-4` | `-321.617870` | `+0.005222` | `-0.044311` | `-0.005426` | `-321.667606` | `15.5 s` |
| **DFT-CES2** (`liblammps` `2026-09-30`) | `*OH + *H` | 3 | **yes** | `2.02e-5` | `-321.589658` | `-0.009747` | `-0.042144` | `-0.004138` | `-321.635941` | `17.9 s` |

### Reaction Energy Summary ($\Delta E_{\mathrm{rxn}} = E(^*\mathrm{OH}+^*\mathrm{H}) - E(^*\mathrm{H}_2\mathrm{O})$)

| Environment | $\Delta E_{\mathrm{rxn}}^{\mathrm{QM\text{-}emb}}$ (kcal/mol) | $\Delta E_{\mathrm{rxn}}^{\mathrm{QM\text{-}emb}}$ (eV) | QM-emb Shift vs Vacuum | $\Delta E_{\mathrm{rxn}}^{\mathrm{total}}$ (kcal/mol) | Total Shift vs Vacuum | Interfacial Solvent Dipole Flip (`*H2O` → `*OH+*H`) |
|---|---:|---:|---:|---:|---:|---|
| **Vacuum PBE** | `+27.25` | `+1.181` | `0.00` (ref) | `+27.25` | `0.00` (ref) | — |
| **DFT-CES** (Elec + TIP4P + `dipc2`) | `+24.02` | `+1.041` | **`-3.23 kcal/mol`** | `+23.14` | **`-4.10 kcal/mol`** | `+282.6` → `-108.3` |
| **DFT-CES2** (+ Induction + Pauli + BJ disp) | `+17.70` | `+0.768` | **`-9.54 kcal/mol`** | `+19.87` | **`-7.38 kcal/mol`** | `+202.8` → `-403.7` |

**Physical verification observations**:
- Both DFT-CES and DFT-CES2 capture polar-solvent stabilization of the dissociated `*OH + *H` surface ion pair relative to molecular `*H2O` on flat `MgO(001)` consistently in **both** $\Delta E_{\mathrm{rxn}}^{\mathrm{QM\text{-}emb}}$ and extensive per-unit-cell $\Delta E_{\mathrm{rxn}}^{\mathrm{total}}$ (`+24.02` / `+23.14 kcal/mol` in DFT-CES; `+17.70` / `+19.87 kcal/mol` in DFT-CES2), accompanied by a clear sign flip in the raw interfacial water slab dipole (`+203..+283` for `*H2O` vs `-108..-404` for `*OH + *H`, cleanly cancelled in periodic DFT by `dipc2`).
- In DFT-CES2, the exact `0.5 * alpha` linear-response self-polarization scaling converges both `*H2O` and `*OH + *H` in just **3 outer iterations** (`15.5 s` / `17.9 s`); Pauli repulsion prevents unphysical QM density spill-out (`E_ces_qm`: `-0.0328 Ha` → `+0.0052 Ha` for `*H2O`), while per-unit-cell BJ dispersion (`-0.00543 Ha = -3.40 kcal/mol` for `*H2O`, `-0.00414 Ha = -2.60 kcal/mol` for `*OH + *H`) restores physical dispersion binding.
- Frame-matched averaging of $E_{\mathrm{MM}}^{\mathrm{pure}} = \langle\mathrm{PE}(t) - E_{\mathrm{grid}}(t)\rangle / N_{\mathrm{super}}$ across the exact 400 sampled timesteps `[1105..3100]` yields consistent TIP4P/2005 solvent cohesive energy (`-0.040 .. -0.044 Ha` for 3 waters per `1×1` MgO cell) and was verified independently against LAMMPS's `epair + emol` thermo log to `< 10^{-9}` kcal/mol in a dedicated 2-frame `[102, 104]` confirmation on unmodified serial `liblammps 2026-09-30`.
- Interactive visual verification page: [`artifacts/dft-ces-surface-reaction-visualizer.html`](../../../artifacts/dft-ces-surface-reaction-visualizer.html).

---

## 5. In-Memory QM↔MM Grid Exchange & LAMMPS Session Safety

### 5.1 Typed In-Memory Grid Contract (`dft_physics::ces`)
To eliminate CUBE file round-trips across the QM↔MM boundary while keeping `baandi ces input.toml` unchanged and preserving CUBE files strictly as verification/visualization outputs:
- **Typed grid container**: `CesScalarGrid { meta: CesGridMetadata, values: Vec<f64> }`, bundled as `QmGridExchange { phi_qm, n_qm }` (QM→MM) and `MmGridExchange { rho_mm, v_pauli }` (MM→QM).
- **Explicit metadata**: Every exchanged grid explicitly carries:
  - `unit`: `CesGridUnit::{HartreePerE, ElectronsPerBohr3, ChargePerBohr3, Hartree}`
  - `cell_columns_bohr`: 3×3 lattice matrix in Bohr (columns = lattice vectors)
  - `origin_bohr`: Cartesian grid origin in Bohr (`[0.0, 0.0, 0.0]` for periodic FFT grids)
  - `dims`: `[nx, ny, nz]`
  - `axis_order`: `CesGridAxisOrder::{ZFastest, XFastest}` (`ZFastest` required by BAANDI FFT/CES kernels)
- **Fail-closed validation (`CesScalarGrid::validate_against`)**: Any mismatch in unit, axis order, origin (`> 1e-10 Bohr`), cell (`> 1e-10 Bohr`), grid dimensions, buffer length, or non-finite values returns a structured `EmbeddingError` immediately. BAANDI never silently converts units, transposes axes, shifts origins, or ignores mismatches.
- **Zero CUBE reads on the default path**: `dft_cli::run::execute_with_ces_memory` and `dft_cli::relax::execute_with_external_forces` accept `&MmGridExchange` directly in memory (skipping CUBE reads in both preflight and SCF/relax) and return `QmGridExchange` directly from the converged density and shared `volumetric_out::compute_electrostatic_potential` kernel (`cube_reads = 0`). Diagnostic/visualization CUBE files (`iter_XX/qm/{density,electrostatic_potential}.cube`, `iter_XX/mm/{rho_mm,v_pauli}.cube`) are still written, and `iter_XX/qm_input.toml` remains standalone reproducible.
- **A/B rollback switch**: `BAANDI_CES_EXCHANGE=memory|cube` (default `memory`) allows exact control-group comparison against the PR #106 CUBE-file path on an unmodified `input.toml`; invalid values fail closed.

### 5.2 Fresh LAMMPS Session Default, Opt-In Deterministic Reuse (`reuse_reset`) & Defense-in-Depth Guards (`dft_lammps`)
- **Safe default (`[md.lammps].session_mode = "fresh"`)**: Because upstream LAMMPS `clear` preserves script-level `variable` definitions (including variables created or mutated inside quoted `if ... then "..."` blocks, `next`, `include`, `jump`, or `run ... every`), `baandi ces` defaults to opening and closing a fresh `LammpsSession` on every outer iteration so existing inputs always run with complete LAMMPS state isolation.
- **Opt-in deterministic serial session reuse (`[md.lammps].session_mode = "reuse_reset"`)**: Reuses a single `LammpsSession` across outer iterations via `LammpsSession::reset_to_initial_state(fix_id, cached_script)` (strictly separated from warm MD continuation; resets back to the exact initial script state, and **restricted to `serial` `liblammps`** — blocked fail-closed under MPI until multi-rank MPI reuse parity and single-rank failure collective termination are verified) with **two-layer fail-closed variable isolation**:
  1. **Layer 1 — Static lexical & nested-command audit (`dft_lammps::validate_script_safe_for_clear_reuse`)**: Joins LAMMPS `&` line continuations, strips unquoted `#` comments, parses `"..."`/`'...'`/`"""..."""` quotes, and rejects pre-SCF any stateful/control-flow/nested-execution directive (`variable`, `next`, `if`, `include`, `jump`, `label`, `clear`, `python`, `shell`, `run`, `rerun`, `partition`, `quit`, `log`, `package`, `suffix`, `print`), any variable expansion (`$x`, `${var}`, `$(expr)`, `v_name`), stateful `fix` styles (`print`, `halt`, `python/invoke`, `controller`, `store/state`), or quoted embedded forbidden commands.
  2. **Layer 2 — Live runtime variable-table audit (`LammpsSession::assert_no_live_variables`)**: Queries LAMMPS's actual live runtime variable table via `info variables out overwrite <tmp>` right after initial script setup and before/after every `clear` + script replay; fails closed (tainting the session and refusing `reuse_reset`) if the probe file cannot be read, lacks LAMMPS's `Variable information:` header, contains any truncated or malformed `Variable[...]` entry line, or lists **any** live variable in the LAMMPS instance.
- **Script working directory policy (`[md.lammps].working_dir`)**: Defaults to `"cwd"` (preserving existing `#106` behavior: LAMMPS resolves relative directives such as `read_data` from the caller's invocation directory so existing inputs never silently switch files). When a workflow explicitly sets `working_dir = "script_dir"` (as in Example 19), `baandi ces` uses an RAII `CurrentDirGuard` to execute LAMMPS inside `input_script`'s parent directory and unconditionally restore CWD on drop, while keeping `--output-dir` anchored to the caller's invocation directory.
- **Callback & taint safety**: An RAII `CallbackGuard` clears `lammps_set_fix_external_callback(handle, fix_id, NULL, NULL)` on every return/error/unwind. Any LAMMPS runtime, script, callback, audit, or probe error sets `session.tainted = true`, causing any subsequent call on that `LammpsSession` to fail closed immediately with `LammpsError::SessionTainted` without touching the C++ handle.

### 5.3 Real `liblammps` (`2026-09-30`) Parity & Walltime Verification (`dev08`, Socket 1)
Executed on `dev08` (socket 1, `16` threads, unmodified upstream `liblammps.so` version `2026-09-30`, `mpi_mode = serial`, PseudoDojo PBE UPFs) comparing the PR #106 control (`BAANDI_CES_EXCHANGE=cube`) against the default in-memory exchange (`BAANDI_CES_EXCHANGE=memory`, fresh LAMMPS session per iteration on both):

#### A. Short Real LAMMPS Regression (`reset_timestep 100`, Ramped `fix nvt temp 300 500 20`, `[output] forces = true`, 3 Outer Iters)
- **Setup**: `MgO(001) + *H2O` QM slab (`60 Ry`, `40×40×144` grid, `standard_threshold_ha = 1e-8`, `forces = true`) coupled to 8 explicit TIP4P/2005 waters (`2×2×1` lateral cell, `equil = 4`, `avg = 12`, `sample_interval = 4` → non-zero sample IDs `[108, 112, 116]` under `300 → 500 K` NVT ramp with shared `start`/`stop`).
- **Parity vs `#106` Control**:
  - Sample IDs: **exact** `[108, 112, 116]` on all 3 iterations (`cube_reads`: `14 → 0`, `session_opens = 3`).
  - All 4 exchanged grids (`phi_qm`, `n_qm`, `rho_mm`, `v_pauli`): **bit-exact** (identical SHA-256 digests; `0.000e+00` max abs diff vs CUBE).
  - Per-atom MM callback forces (`first_sample` & `last_sample` sorted-ID SHA-256) and QM ionic forces: **bit-exact** (`0.000e+00 Ha/Bohr`).
  - All 8 energies (`E_QM_emb`, `E_ces_QM`, `E_QM_int`, `E_MM_tot`, `E_MM_grid`, `E_MM_pure`, `E_disp`, `E_tot_CES`): **bit-exact** (`0.000e+00 Ha`, ULP = 0; BAANDI's CUBE writer uses 17 significant digits `%.16e`, so IEEE-754 `f64` round-trips bit-exact).

| Run Mode | Opens / CUBE Reads | `session_setup` | `file_io` | `qm` | `md` | `total_walltime` | Max Diff vs `#106` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `#106` Control (`cube`) | `3 / 14` | `0.819 s` | `2.888 s` | `61.492 s` | `0.626 s` | `65.974 s` | ref |
| Default (`in_memory`) | `3 / 0` | `0.605 s` | `2.674 s` | `60.746 s` | `0.630 s` | `64.804 s` | **`0.0` (bit-exact)** |

#### B. Stateful LAMMPS Variable Regression (`variable seed index 20261201 20261202 20261203` + `next seed`)
- Verified on real `liblammps.so` (`2026-09-30`, `dev08` socket 1, 2 outer iterations, `reset_timestep 100`, `300 → 400 K` NVT ramp):
  - Default `in_memory` opens a fresh LAMMPS instance per iteration (`session_opens = 2`, `cube_reads = 0`), isolates `seed = 20261201` on every iteration, and matches the `#106` `cube` control **bit-for-bit (`0.0 Ha`, identical grid & MM force SHA-256)**.

#### C. MgO(001) `*H2O` DFT-CES2 Pilot (Identical to §4, 27 TIP4P/2005 Waters, `1000` Equil + `2000` Avg, `400` Samples/Iter)
- **Convergence & Parity vs `#106` Control**:
  - Both converged in **3 outer iterations** (`converged = true`), exact sample IDs `[1105..3100]` (`400` samples/iter), `session_opens = 3`, `cube_reads: 14 → 0`.
  - **Bit-exact (`0.000e+00`, ULP = 0)** across all 3 iterations on all 4 grid SHA-256 digests, first/last sample per-atom MM force SHA-256 digests, and all 8 final energies (`E_QM_emb = -321.618679397316 Ha`, `E_ces_QM = +0.004535256788 Ha`, `E_MM_pure = -0.044776643943 Ha`, `E_disp = -0.005636358509 Ha`, `E_tot_CES = -321.669092399767 Ha`).

| Run Mode | Opens / CUBE Reads | `session_setup` | `file_io` | `qm` | `md` | `total_walltime` | Max Diff vs `#106` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `#106` Control (`cube`) | `3 / 14` | `0.440 s` | `2.041 s` | `41.255 s` | `11.330 s` | `55.194 s` | ref |
| Default (`in_memory`) | `3 / 0` | `0.449 s` | `1.785 s` (`-12.6%`) | `41.037 s` | `11.269 s` | `54.668 s` (`-1.0%`) | **`0.0` (bit-exact)** |

#### D. Example 19 Live Repository-Root Execution (`examples/19-dft-ces-and-qmmlip`)
- Executed verbatim from the repository root (`python3 examples/prepare.py 19-dft-ces-and-qmmlip` → `target/release/baandi validate "$input"` → `target/release/baandi ces "$input" --output-dir results/19-dft-ces`) with real upstream `liblammps.so` (`2026-09-30`, `serial`, loaded from the BAANDI managed cache) and PseudoDojo PBE `O.upf`/`H.upf` (`80 Ry`, `72×72×72` FFT grid, 2 TIP4P/2005 waters, `200` equil + `500` avg, `100` samples/iter):
  - Relative `read_data water_tip4p.data` inside `target/tmp/examples/19-dft-ces-and-qmmlip/water_tip4p.in` resolved cleanly via explicit `working_dir = "script_dir"` (`CurrentDirGuard`), while results wrote to `results/19-dft-ces/results.json` anchored to the repository root.
  - Converged in **3 outer iterations** (`converged = true`, `dE = 1.84e-4 Ha`, `rho_mm_rms = 5.54e-3 e/Bohr^3`, `E_QM_emb = -17.726346 Ha`, `E_ces_QM = -0.011264 Ha`, `E_MM_pure = -0.012926 Ha`, `E_disp = -0.001529 Ha`, `E_tot_CES = -17.740801 Ha`).
  - **Bit-exact (`0.000e+00`, ULP = 0)** vs `BAANDI_CES_EXCHANGE=cube` across all 3 iterations on sample IDs `[255..750]`, all 4 grid SHA-256 digests, MM/QM forces, and all 8 energies (`cube_reads: 14 → 0`, `file_io: 1.495 s → 1.075 s` [`-28.1%`], `total_walltime: 44.672 s → 44.292 s`).
  - **Opt-in `reuse_reset` verification (`[md.lammps].session_mode = "reuse_reset"`, real serial `liblammps 2026-09-30`)**:
    - Stateless Example 19 (`water_tip4p.in`): `session_opens: 3 → 1`, `session_resets: 0 → 2`, `cube_reads = 0`, live `info variables` audit passed, **bit-exact (`0.000e+00`, ULP = 0)** vs `fresh` on all grids, forces, and energies (`session_setup: 0.237 s → 0.216 s` [`-8.6%`], `total_walltime: 45.439 s → 45.097 s`).
    - Adversarial nested `if "1 == 1" then "variable seed index 20261201 20261202 20261203" "next seed"` variant: rejected fail-closed before QM/MD execution (`line 28 uses 'if', which can define or mutate persistent state across LAMMPS 'clear'`), and Layer 2 runtime `info variables` audit independently catches live variables in unit/integration tests.

*Observation: Eliminating 14 CUBE reads and 4 intermediate staging CUBE writes reduced `file_io` by `12.6%` on MgO(001) and `28.1%` on Example 19 while retaining all diagnostic/visualization CUBE outputs; QM SCF (`75–93%`) and MD (`4–21%`) dominate total walltime.*

---

## 6. Real Multi-Rank MPI `liblammps` Qualification & Optional ASE CES Backend

### 6.1 Runtime Multi-Rank MPI Bridge (`dft_lammps::mpi` & `dft_cli::ces`)
BAANDI remains free of compile-time MPI and GPL-2.0 LAMMPS dependencies. When an MPI-enabled `liblammps` shared library (`[md.lammps].mpi_mode = "mpi"`, installed separately via `baandi setup lammps --mpi`) is loaded via `libloading`:
- **Dynamic Open MPI symbol resolution (fail-closed on non-Open-MPI)**: `dft_lammps::mpi` resolves Open MPI predefined handles (`ompi_mpi_comm_world`, `ompi_mpi_double`, `ompi_mpi_int64_t`, `ompi_mpi_op_{sum,min,max}`) and `MPI_Comm_rank`, `MPI_Comm_size`, `MPI_Allreduce`, `MPI_Bcast`, `MPI_Allgather`, `MPI_Allgatherv`, `MPI_Barrier`, `MPI_Initialized`, `MPI_Finalized`, and `MPI_Finalize` directly from the loaded `liblammps` dependency DAG, and finalizes MPI once at process exit (`finalize_mpi_if_initialized`). Because multi-rank hardware qualification has only been performed on Open MPI (5.0.8), non-Open-MPI libraries (e.g., MPICH / Intel MPI) fail closed with an actionable diagnostic rather than running an unverified ABI.
- **Fail-closed serial guard**: Launching a serial `liblammps` (`mpi_mode = serial`) under a multi-rank MPI launcher (`OMPI_COMM_WORLD_SIZE` / `PMI_SIZE` / `PMIX_SIZE` / `MV2_COMM_WORLD_SIZE > 1`) fails closed immediately instead of running duplicate serial instances that race on `output_dir`.
- **Rank-0 QM + deadlock-free failure propagation + parallel multi-rank LAMMPS MD**:
  - Rank 0 runs QM SCF/relax and diagnostic file I/O (`iter_XX/qm`, `iter_XX/mm`, `results.json`). Before every collective (`MPI_Bcast` / `MPI_Barrier`), `sync_root_status` broadcasts a rank-0 success/failure flag (`i64`) to all ranks so any rank-0 QM or I/O error cleanly unwinds and finalizes MPI on every rank without deadlocking non-root ranks in `MPI_Bcast`.
  - When rank 0 succeeds, `QmGridExchange` (`phi_qm`, `n_qm`), QM coordinates, and outer convergence status are broadcast to all ranks via `MPI_Bcast`.
  - All ranks execute LAMMPS MD in lockstep. Even if a single rank hits an FFI callback input error (`nlocal < 0`, NULL `x`/`fexternal` or row pointer), `dft_lammps` still invokes the Rust callback with `StepCallbackView::input_error` so every rank participates in the per-step `MPI_Allreduce(..., MAX)` error decision and records the collective failure via `StepCallbackView::callback_error`. Every MD stage (`chdir` to `script_dir` **before** collective `lammps_open_no_mpi`, session open, input script execution, atom count query, external energy probe, equilibration, each production chunk, remainder, and post-MD local/grid checks) runs through `sync_all_ranks_result` (`MPI_Allreduce(..., MAX)`) so no rank can return early on a local error while peer ranks wait in a collective LAMMPS call. On every normal callback step, local external energies are summed via `MPI_Allreduce` before `lammps_fix_external_set_energy_global` (which takes a global scalar in LAMMPS); split-boundary TIP4P molecules gather `(id, pos)` and route cross-rank H forces by atom ID; sampled frames assert `sum(nlocal) == natoms` with zero duplicate atom IDs across ranks; and rank-local CIC grids (`rho_perm`, `pol[0..3]`, species densities) and QM dispersion forces are summed via `MPI_Allreduce` with cross-rank sample timestamp synchronization checks.

### 6.2 Real Multi-Rank MPI Qualification (`dev08`, Open MPI 5.0.8 + `liblammps 2026-09-30`)
Executed on `dev08` (socket 1, pinned MPI `liblammps.so` version `2026-09-30` built with `baandi setup lammps --mpi --offline` against Open MPI 5.0.8, `MgO(001) + *H2O` at `60 Ry`, `40×40×144` FFT, 27 explicit TIP4P/2005 waters = 81 MM atoms, full DFT-CES2 with induction, Pauli repulsion, TIP4P M-site, BJ dispersion, and slab dipole correction):

#### A. Fixed-Frame Multi-Rank Comparison (`np = 1, 2, 4`, Frozen Coordinates, 2 Outer Iterations)
| MPI Ranks | Global Atoms / Duplicates | Sample Timesteps | `max|ΔF_norm|` (Ha/Bohr) | `max|ΔΣF|` (Ha/Bohr) | `max|Δρ_MM|` (e/Bohr³) | `max|ΔV_Pauli|` (Ha) | `max|ΔE|` vs `np=1` (Ha) | `E_tot_CES` (Ha) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `1` | `81 / 0` | `[1, 2]` | ref | ref | ref | ref | ref | `-320.3328469275` |
| `2` | `81 / 0` | `[1, 2]` | `0.000e+00` (SHA-256 exact) | `0.000e+00` | `0.000e+00` | `0.000e+00` | `6.661e-16` | `-320.3328469275` |
| `4` | `81 / 0` | `[1, 2]` | `5.819e-15` | `4.240e-13` | `2.326e-14` | `2.776e-16` | `2.160e-12` | `-320.3328469275` |

#### B. Short Real Multi-Rank MD Verification (`np = 1, 2, 4`, 300 K NVT + `fix shake`, 20 Equil + 40 Avg, 10 Samples/Iter)
| MPI Ranks | Global Atoms / Duplicates | Sample Timesteps | `mean(ρ_MM)` (e/Bohr³) | `E_QM_emb` (Ha) | `E_MM_grid` (Ha) | `E_MM_pure` (Ha) | `E_disp` (Ha) | `E_tot_CES` (Ha) | `md_s` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `81 / 0` | `[124..160]` (10) | `3.084e-20` | `-321.617956` | `-0.005762` | `-0.042112` | `-0.004600` | `-321.66466823` | `0.448 s` |
| `2` | `81 / 0` | `[124..160]` (10) | `-3.084e-20` | `-321.617956` | `-0.005762` | `-0.042112` | `-0.004600` | `-321.66466823` | `0.454 s` |
| `4` | `81 / 0` | `[124..160]` (10) | `7.710e-20` | `-321.617956` | `-0.005762` | `-0.042112` | `-0.004600` | `-321.66466819` | `0.459 s` |

#### C. Single-Rank Failure Collective Termination Verification (`np = 2, 4`)
- **Automated CI regressions (`ces_cli`)**:
  - `mpi_rank0_qm_failure_terminates_all_ranks_without_deadlock`: forces a rank-0 QM failure at iteration 0 across a 2-rank blocking POSIX FIFO mock Open MPI setup; verifies both ranks exit non-zero (`< 1 s`, zero deadlock) and invoke `MPI_Finalize`.
  - `mpi_rank1_md_callback_error_terminates_all_ranks_without_deadlock`: injects a NULL `x` FFI callback pointer **only on rank 1** on the first production MD step (after all 3 Phase-0 external-energy probe passes succeed across both ranks); verifies both ranks participate in the collective error decision, exit non-zero well under timeout (rank 1 reports FFI input error; rank 0 reports collective termination), and invoke `MPI_Finalize`.
  - `mpi_rank1_script_dir_chdir_failure_aborts_before_lammps_init`: removes `script_dir` solely on rank 1 right after QM broadcasts finish; verifies both ranks agree on the `chdir` failure before entering collective `lammps_open_no_mpi`, exit non-zero well under timeout (neither rank invokes `lammps_open_no_mpi`), and invoke `MPI_Finalize`.
- **Real Open MPI 5.0.8 + `liblammps 2026-09-30` (`dev08`, socket 1)**:
  - Normal path (`80 Ry` PBE `H2O` + `water_tip4p.in`, 2 outer iters): `np = 2` (`rc = 0`, `E_total = -17.74124820 Ha`) and `np = 4` (`rc = 0`, `E_total = -17.74124820 Ha`).
  - Forced rank-0 QM SCF failure (`40 Ry` PBE with hard PseudoDojo `O.upf`) under `timeout 45s mpirun -np {2,4}`: `np = 2` (`rc = 1` in `0 s`) and `np = 4` (`rc = 1` in `1 s`; ranks 1–3 all logged clean termination).
  - Forced rank-1-only MD callback FFI error (`x = NULL` injected solely on rank 1 at timestep 50 via an external `lammps_set_fix_external_callback` proxy linked to real `liblammps 2026-09-30`) under `timeout 60s mpirun -np {2,4}`: `np = 2` (`rc = 1` in `9 s`) and `np = 4` (`rc = 1` in `10 s`; ranks 0, 2, 3 all logged `another MPI rank encountered an MD callback error at timestep 50; terminating rank <r> cleanly`; zero hangs or orphaned processes).

*Scope note: Fixed-frame qualification verifies exact atom-ID force routing (including cross-rank TIP4P water molecules), grid summation, and global energy aggregation to `≤ 2.2e-12 Ha` across `np = 1, 2, 4`. Short live MD verifies synchronized sample timestamps, zero missing/duplicate atoms, charge neutrality (`< 1e-19`), and energy consistency; bit-exact trajectory identity across arbitrary rank counts is not claimed for longer chaotic MD runs due to parallel PPPM/reduction summation order. Currently only Open MPI (qualified on 5.0.8) is supported; non-Open-MPI libraries (MPICH/Intel MPI) fail closed until hardware-qualified. Multi-node distributed MPI and GPU-accelerated LAMMPS packages were not tested.*

### 6.3 Optional ASE CES Backend (`python/baandi/ase_ces.py`)
- **Zero impact on existing LAMMPS inputs/defaults**: Strictly optional Python module requiring `ase` + `numpy`; importing `baandi` without ASE remains unaffected.
- **First supported force fields & scope**: Any periodic 3D ASE `Calculator` providing classical MM energies (eV) and forces (eV/Å), qualified first with `ase.calculators.lj.LennardJones` and `ase.calculators.tip3p.TIP3P` under serial single-process ASE MD (`VelocityVerlet` NVE and seeded `Langevin` NVT), supporting both `dft-ces` (electrostatic) and `dft-ces2` (2nd-order induction + Gaussian-blurred Pauli repulsion) through the exact same typed `CesScalarGrid` / `QmGridExchange` / `MmGridExchange` contract and double-counting-free energy ledger.
- **True closed-loop QM-force coupling during ASE MD**: `CesExternalCalculator(Calculator)` evaluates and adds QM electrostatic/induction/Pauli forces inside ASE's `calculate()` at **every MD step** (verified to `< 1e-5 eV/Å` against central finite differences on a triclinic cell and proven to steer ASE MD trajectories relative to zero-field MD).
- **Qualification (`dev08`, ASE 3.26.0 + real `target/release/baandi run`)**:
  - Unit & closed-loop tests (`python/baandi/tests/test_ase_ces.py`): **4/4 passed** (fail-closed metadata validation, triclinic central-FD forces, active QM-force steering during `VelocityVerlet`, converged closed-loop `TIP3P` + `Langevin` `dft-ces2`).
  - Live `target/release/baandi run` (`80 Ry` PBE `H2O`, PseudoDojo `O.upf`/`H.upf`, `72×72×72` FFT) ↔ `AseCesMdRunner` (`TIP3P`, `rc = 3.0 Å`, 2 waters, `Langevin` 300 K, `10` equil + `20` avg, `10` samples at steps `[12..30]`, 3 outer iterations): `ΔE` contracted `2.63e-3 → 3.32e-4 Ha`, net charge `-6.58e-17 e`, final ledger `E_QM_emb = -17.72988495 Ha`, `E_ces_QM = -0.01669719 Ha`, `E_QM_int = -17.71318776 Ha`, `E_MM_grid = -0.01974450 Ha`, `E_MM_pure = 0.00000000 Ha` (two waters separated by `4.06 Å > 3.0 Å` cutoff), `E_ces_total = -17.72988495 Ha`.
