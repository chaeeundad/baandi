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
| **LAMMPS C Library API** | `https://docs.lammps.org/Library.html` (`lammps/lammps`, `library.h`) | Public C API documentation (2025.07.22 pin) | Public C API documentation only (no LAMMPS headers or code copied) | `GPL-2.0-only` | Runtime `dlopen` only (`dft-lammps`, no bundling, no linking exception; see ADR 0068 §1) |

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
       $$\mathbf{E}_{\mathrm{QM}}(\mathbf{r}_a) = -\nabla\phi_{\mathrm{QM}}^{(k)}(\mathbf{r}_a), \qquad \mathbf{p}_a = \alpha_{b(a)}\,\mathbf{E}_{\mathrm{QM}}(\mathbf{r}_a),$$
       $$U_a^{\mathrm{ind}} = -\frac{1}{2}\,\alpha_{b(a)}\,|\mathbf{E}_{\mathrm{QM}}(\mathbf{r}_a)|^2, \qquad \mathbf{F}_a^{\mathrm{ind}} = +\frac{1}{2}\,\alpha_{b(a)}\,\nabla\!\left(|\mathbf{E}_{\mathrm{QM}}(\mathbf{r}_a)|^2\right).$$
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

### 2.4 Double-Counting-Free Energy Ledger
To avoid double counting the QM–MM interaction energy that appears both inside the embedded QM total energy ($E_{\mathrm{ces}}^{\mathrm{QM}}$) and inside LAMMPS's `fix_modify energy yes` potential energy ($\langle E_{\mathrm{grid}}^{\mathrm{MM}}\rangle$):
$$E_{\mathrm{MM}}^{\mathrm{pure}} = \langle E_{\mathrm{MM}}^{\mathrm{tot}}\rangle - \langle E_{\mathrm{grid}}^{\mathrm{MM}}\rangle,$$
$$E_{\mathrm{tot}}^{\mathrm{CES}} = E_{\mathrm{QM}}^{\mathrm{internal}} + E_{\mathrm{ces}}^{\mathrm{QM}} + E_{\mathrm{MM}}^{\mathrm{pure}} = E_{\mathrm{QM}}^{\mathrm{emb}} + E_{\mathrm{MM}}^{\mathrm{pure}}.$$

---

## 3. LAMMPS Library Resolution & Setup Contract

1. **Resolution precedence**:
   1. Input file `[md.lammps].library_path` (relative to input file directory).
   2. `--config <FILE>` (`[md.lammps].library_path` or `[lammps].library_path`, relative to `<FILE>` directory).
   3. `~/.baandi.conf` (`[md.lammps].library_path` or `[lammps].library_path`, relative to `~`).
   4. BAANDI managed cache (`$XDG_CACHE_HOME/baandi/lammps/<pin>/lib/<lib>` or `~/.cache/baandi/lammps/...`).
2. **Fail-closed semantics**: If an explicit path (tier 1, 2, or 3) fails to open or fails compatibility checks, BAANDI aborts immediately, naming the exact config source, raw/resolved paths, and failure reason — never silently falling through to a lower tier.
3. **Output provenance**: Every run records `library_path`, `library_source`, `version`, `version_code`, and `mpi_mode` (`serial` / `mpi`) in `results.json`.
4. **Execution vs setup**: `baandi ces input.toml` never downloads or compiles `liblammps`. On unconfigured/uncached setups it instructs the user to run `baandi setup lammps` (backed by `registry/lammps.json` and `scripts/fetch_lammps.py` with pinned versions and SHA-256 digests).
