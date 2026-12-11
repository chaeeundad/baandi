# Native Phonon DFPT Linear Response Specification (Issue #228)

**Status:** Frozen Phase 1 mathematical and algorithmic specification for Issue #228  
**ADR:** [ADR 0071](../decisions/0071-phonon-dfpt-linear-response.md)  
**Formal Verification Map:** [phonon-dfpt-formal-map.md](phonon-dfpt-formal-map.md) (`formal/BaandiMath/BaandiMath/PhononDfpt.lean`)  
**Acceptance Protocol:** [phonon-dfpt-acceptance.md](../validation/phonon-dfpt-acceptance.md)  
**Primary Literature Basis:** S. Baroni, S. de Gironcoli, A. Dal Corso, and P. Giannozzi, *Rev. Mod. Phys.* **73**, 515 (2001); X. Gonze, *Phys. Rev. A* **52**, 1096 (1995); J. P. Perdew and A. Zunger, *Phys. Rev. B* **23**, 5048 (1981); J. P. Perdew and Y. Wang, *Phys. Rev. B* **45**, 13244 (1992).  
**Provenance:** Derived strictly from published physics literature and BAANDI's existing source code (`crates/dft-physics`, `crates/dft-basis`, `crates/dft-engine`, `crates/dft-units`, `docs/physics-conventions.md`). No Quantum ESPRESSO source code was read or copied.

---

## 1. Units, Lattice, FFT, and Bloch Ground-State Conventions

Every formula in this specification uses BAANDI's exact internal conventions (`docs/physics-conventions.md`, `crates/dft-units/src/dynamics.rs`, `crates/dft-basis/src/lib.rs`, `crates/dft-physics/src/{hamiltonian,forces,xc,ewald,hartree,density,kinetic}.rs`):

### 1.1 Units
- **Internal system:** Hartree atomic units ($m_e = 1$, $\hbar = 1$, $e = 1$, $4\pi\varepsilon_0 = 1$).
  - Length: Bohr ($a_0$).
  - Energy: Hartree ($E_h$), with exact conversion $1\text{ Ha} = 2\text{ Ry}$.
  - Density: $\text{Bohr}^{-3}$.
  - XC kernel $f_{\text{xc}} = dv_{\text{xc}}/dn$: $\text{Ha}\cdot\text{Bohr}^3$.
  - Force: $\text{Ha}/\text{Bohr}$.
  - Force-constant matrix $C_{\kappa\alpha,\kappa'\beta}(\mathbf{q})$: $\text{Ha}/\text{Bohr}^2$.
  - Atomic mass: electron masses $m_e$, converted from unified atomic mass units (`u` / amu) via `dft_units::dynamics::amu_to_me` (`AMU_IN_ELECTRON_MASS = 1822.888_486_209`, standard IUPAC lookup `standard_atomic_mass_amu` with explicit user override precedence).
  - Mass-weighted dynamical matrix $D_{\kappa\alpha,\kappa'\beta}(\mathbf{q})$ and eigenvalues $\lambda = \omega^2$: $(E_h/\hbar)^2 = \text{a.u.}^{-2}$.
  - Signed frequencies: computed via `dft_units::dynamics::signed_omega_au`, `omega_au_to_thz`, `omega_au_to_cm_inv`, `omega_au_to_mev`. Negative eigenvalues ($\lambda < 0$) are **never clamped or flipped positive**; they are preserved verbatim with `is_imaginary = true` and negative signed frequencies.

### 1.2 Lattice, Reciprocal Space, and FFT Normalization
- Lattice matrix $A = [\mathbf{a}_1, \mathbf{a}_2, \mathbf{a}_3]$ stores primitive lattice vectors as **columns** in Bohr (`cell.lattice_columns_bohr()`), cell volume $\Omega = |\det A| > 0$.
- Reciprocal matrix $B = 2\pi A^{-T} = [\mathbf{b}_1, \mathbf{b}_2, \mathbf{b}_3]$ stores reciprocal vectors as **columns** in $\text{Bohr}^{-1}$ (`cell.reciprocal_columns_inverse_bohr()`), satisfying $\mathbf{a}_i \cdot \mathbf{b}_j = 2\pi\delta_{ij}$.
- Atomic Cartesian position $\boldsymbol{\tau}_\kappa = A \mathbf{s}_\kappa$ (Bohr), using the **exact unwrapped input fractional positions** $\mathbf{s}_\kappa$ (`atom.fractional_position`) in **input atom order** $\kappa = 0, \dots, N_{\text{atom}}-1$ identically across ground-state SCF, `dV_loc`, `dV_NL`, and `C_ewald` (matching `phonon.rs::SupercellMap` and `ewald.rs::dynamical_matrix`; never wrap $\mathbf{s}_\kappa$ into $[0,1)$ in only one component, which would rotate off-diagonal C-type blocks at $\mathbf{q}\ne\mathbf{0}$ by $e^{+i\mathbf{q}\cdot(\mathbf{n}_{\kappa'}-\mathbf{n}_\kappa)}$). Reciprocal vectors $\mathbf{k} = B \mathbf{k}_{\text{frac}}$, $\mathbf{q} = B \mathbf{q}_{\text{frac}}$, $\mathbf{G} = B \mathbf{m}$ ($\mathbf{m} \in \mathbb{Z}^3$).
- FFT grid dimensions $(n_1, n_2, n_3)$, $N_{\text{fft}} = n_1 n_2 n_3$, grid point $\mathbf{r}_{ijk} = \frac{i}{n_1}\mathbf{a}_1 + \frac{j}{n_2}\mathbf{a}_2 + \frac{k}{n_3}\mathbf{a}_3$:
  $$\text{\texttt{to\_real}:}\quad f(\mathbf{r}) = \sum_{\mathbf{G}} f(\mathbf{G}) e^{+i\mathbf{G}\cdot\mathbf{r}}, \qquad \text{\texttt{to\_reciprocal}:}\quad f(\mathbf{G}) = \frac{1}{N_{\text{fft}}} \sum_{\mathbf{r}} f(\mathbf{r}) e^{-i\mathbf{G}\cdot\mathbf{r}}.$$
- Canonical frequency index for axis length $n$: $m \in [-\lfloor n/2 \rfloor, \lfloor (n-1)/2 \rfloor]$, with even-grid Nyquist $n/2$ mapped to $-n/2$.
- Uniform-grid quadrature and Parseval identity:
  $$\int_\Omega f^*(\mathbf{r}) g(\mathbf{r})\,d^3r = \frac{\Omega}{N_{\text{fft}}} \sum_{\mathbf{r}} f^*(\mathbf{r}) g(\mathbf{r}) = \Omega \sum_{\mathbf{G}} f^*(\mathbf{G}) g(\mathbf{G}).$$

### 1.3 Ground-State Bloch Orbitals and Insulating Occupations
- Canonical Bloch wavevector $\mathbf{k}_{\text{frac}} \in [-1/2, 1/2)^3$ via `dft_geometry::kpoints::wrap_fractional`.
- Wavefunction plane-wave basis $\mathcal{G}_{\mathbf{k}} = \left\{ \mathbf{G} : \frac{1}{2}|\mathbf{k}+\mathbf{G}|^2 \le E_{\text{cut}}(1 + 10^{-12}) \right\}$ (`PlaneWaveBasis::at_k`).
- Bloch orbital and periodic cell part:
  $$\psi_{n\mathbf{k}}(\mathbf{r}) = e^{+i\mathbf{k}\cdot\mathbf{r}} u_{n\mathbf{k}}(\mathbf{r}), \qquad u_{n\mathbf{k}}(\mathbf{r}) = \Omega^{-1/2} \sum_{\mathbf{G} \in \mathcal{G}_{\mathbf{k}}} c_{n\mathbf{k}}(\mathbf{G}) e^{+i\mathbf{G}\cdot\mathbf{r}}, \qquad \sum_{\mathbf{G} \in \mathcal{G}_{\mathbf{k}}} |c_{n\mathbf{k}}(\mathbf{G})|^2 = 1.$$
  Note that `to_real(scatter(c))` returns $\sqrt{\Omega}\, u_{n\mathbf{k}}(\mathbf{r})$.
- Spin-unpolarized insulating ground state: even integer electron count $N_{\text{el}} = 2 N_{\text{occ}}$, fixed occupations $f_n = 2$ for $n = 1, \dots, N_{\text{occ}}$ and $f_n = 0$ for $n > N_{\text{occ}}$, and strictly positive sampled indirect gap $\Delta_{\text{gap}} = E_c - E_v > 0$, where
  $$E_{\min} = \min_{\mathbf{k}, \, n \le N_{\text{occ}}} \varepsilon_{n\mathbf{k}}, \qquad E_v = \max_{\mathbf{k}, \, n \le N_{\text{occ}}} \varepsilon_{n\mathbf{k}}, \qquad E_c = \min_{\mathbf{k}, \, m > N_{\text{occ}}} \varepsilon_{m\mathbf{k}}.$$
- Ground-state valence density ($\sum_{\mathbf{k}} w_{\mathbf{k}} = 1$):
  $$n_0(\mathbf{r}) = \sum_{\mathbf{k}} w_{\mathbf{k}} \sum_{n=1}^{N_{\text{occ}}} 2 \, |u_{n\mathbf{k}}(\mathbf{r})|^2, \qquad \frac{\Omega}{N_{\text{fft}}} \sum_{\mathbf{r}} n_0(\mathbf{r}) = N_{\text{el}}.$$

---

## 2. Monochromatic Displacement & C-Type Dynamical Matrix Convention

To match BAANDI's existing finite-displacement phonon engine (`crates/dft-engine/src/phonon.rs::build_dynamical_matrix`) **entry-for-entry** at every commensurate $\mathbf{q}$, DFPT uses the **C-type lattice-periodic displacement convention**:
$$\mathbf{u}_{\mathbf{R}\kappa}(\mathbf{q}) = \mathbf{u}_\kappa(\mathbf{q}) e^{+i\mathbf{q}\cdot\mathbf{R}},$$
where $\mathbf{R}$ is a primitive Bravais lattice vector and $\kappa \in \{0, \dots, N_{\text{atom}}-1\}$ labels atoms in the primitive cell at equilibrium Cartesian coordinates $\boldsymbol{\tau}_\kappa$. A real physical displacement wave is $\Delta \mathbf{u}_{\mathbf{R}\kappa} = \mathbf{u}_\kappa(\mathbf{q}) e^{+i\mathbf{q}\cdot\mathbf{R}} + \mathbf{u}_\kappa^*(\mathbf{q}) e^{-i\mathbf{q}\cdot\mathbf{R}}$.

The interatomic force-constant matrix in reciprocal space (`Ha / Bohr^2`) is:
$$C_{\kappa\alpha,\kappa'\beta}(\mathbf{q}) = \frac{\partial^2 E_{\text{cell}}}{\partial u_{\kappa\alpha}^*(\mathbf{q}) \, \partial u_{\kappa'\beta}(\mathbf{q})} = \sum_{\mathbf{R}} \Phi_{(0,\kappa,\alpha),(\mathbf{R},\kappa',\beta)} \, e^{+i\mathbf{q}\cdot\mathbf{R}},$$
where $\Phi_{(0,\kappa,\alpha),(\mathbf{R},\kappa',\beta)} = \frac{\partial^2 E}{\partial u_{0\kappa\alpha}\,\partial u_{\mathbf{R}\kappa'\beta}} = -\frac{\partial F_{\mathbf{R}\kappa'\beta}}{\partial u_{0\kappa\alpha}}$.

Exact structural properties of the C-type matrix $C(\mathbf{q})$:
1. **Reciprocal periodicity:** $C(\mathbf{q} + \mathbf{G}) = C(\mathbf{q})$ for every $\mathbf{G} \in \Lambda^*$. Consequently, any user-supplied $\mathbf{q}_{\text{frac}}$ is canonicalized to $[-1/2, 1/2)^3$ via `wrap_fractional` before evaluation without changing $C(\mathbf{q})$ or $D(\mathbf{q})$.
2. **Hermiticity:** $C(\mathbf{q}) = C(\mathbf{q})^\dagger$, i.e. $C_{\kappa\alpha,\kappa'\beta}(\mathbf{q}) = C_{\kappa'\beta,\kappa\alpha}^*(\mathbf{q})$.
3. **$\mathbf{q} / -\mathbf{q}$ conjugation:** $C(-\mathbf{q}) = C(\mathbf{q})^*$.
4. **Translational acoustic sum rule (ASR) at $\mathbf{q} = \mathbf{0}$:**
   $$\sum_{\kappa'=0}^{N_{\text{atom}}-1} C_{\kappa\alpha,\kappa'\beta}(\mathbf{0}) = 0, \qquad \sum_{\kappa=0}^{N_{\text{atom}}-1} C_{\kappa\alpha,\kappa'\beta}(\mathbf{0}) = 0 \qquad \forall \, \kappa, \kappa', \alpha, \beta.$$
5. **Mass-weighted dynamical matrix:**
   $$D_{\kappa\alpha,\kappa'\beta}(\mathbf{q}) = \frac{C_{\kappa\alpha,\kappa'\beta}(\mathbf{q})}{\sqrt{M_\kappa M_{\kappa'}}}, \qquad M_\kappa = \text{\texttt{amu\_to\_me}}(m_\kappa^{\text{amu}}),$$
   with flat matrix index $3\kappa + \alpha$ ($\alpha \in \{0, 1, 2\}$ for $x, y, z$), identical to `crates/dft-engine/src/phonon.rs`.
6. **Relation to D-type convention:** $C^{\text{D-type}}_{\kappa\alpha,\kappa'\beta}(\mathbf{q}) = e^{-i\mathbf{q}\cdot\boldsymbol{\tau}_\kappa} C_{\kappa\alpha,\kappa'\beta}(\mathbf{q}) e^{+i\mathbf{q}\cdot\boldsymbol{\tau}_{\kappa'}}$, which is unitarily equivalent and has identical eigenvalues.

---

## 3. Stage 1 Contract: Projected Sternheimer Linear Equation & Bloch Wrapping

### 3.1 Reciprocal-Vector Wrapping for $\mathbf{k} + \mathbf{q}$
Given ground-state Bloch wavevector $\mathbf{k}_{\text{frac}} \in [-1/2, 1/2)^3$ and canonical phonon wavevector $\mathbf{q}_{\text{frac}} \in [-1/2, 1/2)^3$, define the canonical wrapped wavevector and integer umklapp vector:
$$\mathbf{k}'_{\text{frac}} = \text{\texttt{wrap\_fractional}}(\mathbf{k}_{\text{frac}} + \mathbf{q}_{\text{frac}}) \in [-1/2, 1/2)^3, \qquad \mathbf{m}_0 = \operatorname{round}\!\left(\mathbf{k}_{\text{frac}} + \mathbf{q}_{\text{frac}} - \mathbf{k}'_{\text{frac}}\right) \in \{-1, 0, +1\}^3,$$
so that in Cartesian coordinates ($\mathbf{G}_0 = B \mathbf{m}_0$):
$$\mathbf{k} + \mathbf{q} = \mathbf{k}' + \mathbf{G}_0.$$

The unperturbed Hamiltonian $H_{\mathbf{k}'}$ and occupied orbitals $\{c_{m,\mathbf{k}'}\}_{m=1}^{N_{\text{occ}}}$ are represented in the wrapped plane-wave basis $\mathcal{G}_{\mathbf{k}'}$ (`PlaneWaveBasis::at_k(cell, ecut, k'_frac)`):
- If $\mathbf{k}'$ matches a wavevector already in the converged ground-state SCF $\mathbf{k}$-mesh (within fractional tolerance $10^{-12}$ modulo $\mathbb{Z}^3$), its converged SCF orbitals and eigenvalues are reused directly.
- Otherwise (incommensurate $\mathbf{q}$), the converged ground-state density $n_0(\mathbf{r})$ is held fixed and the lowest $N_{\text{occ}}$ (plus at least one conduction band for gap verification) eigenpairs of $H_{\mathbf{k}'}$ are computed via BAANDI's fixed-density NSCF solver (`crates/dft-engine/src/refscf/nscf.rs`) to strict fresh-residual tolerance $\le 10^{-11}\text{ Ha}$.

Every first-order orbital response $|\Delta^{\mathbf{q}}\psi_{n\mathbf{k}}\rangle \in \mathcal{H}_{\mathbf{k}+\mathbf{q}}$ is stored in the **wrapped basis $\mathcal{G}_{\mathbf{k}'}$** as coefficient vector $\Delta^{\mathbf{q}}\tilde{c}_{n,\mathbf{k}+\mathbf{q}}(\mathbf{G}')$ defining:
$$\Delta^{\mathbf{q}}\psi_{n\mathbf{k}}(\mathbf{r}) = e^{+i\mathbf{k}'\cdot\mathbf{r}} \, \Delta^{\mathbf{q}}\tilde{u}_{n,\mathbf{k}+\mathbf{q}}(\mathbf{r}) = e^{+i(\mathbf{k}+\mathbf{q})\cdot\mathbf{r}} \left[ e^{-i\mathbf{G}_0\cdot\mathbf{r}} \, \Delta^{\mathbf{q}}\tilde{u}_{n,\mathbf{k}+\mathbf{q}}(\mathbf{r}) \right],$$
where $\Delta^{\mathbf{q}}\tilde{u}_{n,\mathbf{k}+\mathbf{q}}(\mathbf{r}) = \Omega^{-1/2} \sum_{\mathbf{G}' \in \mathcal{G}_{\mathbf{k}'}} \Delta^{\mathbf{q}}\tilde{c}_{n,\mathbf{k}+\mathbf{q}}(\mathbf{G}') e^{+i\mathbf{G}'\cdot\mathbf{r}}$.

**Exact $\mathbf{G}_0$ phase rules (mutually adjoint):**
1. **Forward local perturbation action ($\mathcal{H}_{\mathbf{k}} \to \mathcal{H}_{\mathbf{k}'}$):** For a periodic local perturbation $\Delta^{\mathbf{q}} v(\mathbf{r})$ (physical operator $e^{+i\mathbf{q}\cdot\mathbf{r}} \Delta^{\mathbf{q}} v(\mathbf{r})$),
   $$e^{+i\mathbf{q}\cdot\mathbf{r}} \Delta^{\mathbf{q}} v(\mathbf{r}) \psi_{n\mathbf{k}}(\mathbf{r}) = e^{+i\mathbf{k}'\cdot\mathbf{r}} \left[ e^{+i\mathbf{G}_0\cdot\mathbf{r}} \, \Delta^{\mathbf{q}} v(\mathbf{r}) \, u_{n\mathbf{k}}(\mathbf{r}) \right].$$
   On the FFT grid, multiply $\Delta^{\mathbf{q}} v(\mathbf{r}_{ijk}) \cdot (\text{\texttt{to\_real}}(\text{\texttt{scatter}}_{\mathbf{k}}(c_{n\mathbf{k}})))_{ijk}$ by $\exp\!\left(+2\pi i \left(\frac{m_{0,1} i}{n_1} + \frac{m_{0,2} j}{n_2} + \frac{m_{0,3} k}{n_3}\right)\right)$, apply `to_reciprocal`, and `gather` onto $\mathcal{G}_{\mathbf{k}'}$. (The $\Omega^{-1/2}$ factors cancel identically.)
2. **Backward induced density contraction ($\mathcal{H}_{\mathbf{k}} \times \mathcal{H}_{\mathbf{k}'} \to \mathbf{q}$):**
   $$\psi_{n\mathbf{k}}^*(\mathbf{r}) \, \Delta^{\mathbf{q}}\psi_{n\mathbf{k}}(\mathbf{r}) = e^{+i\mathbf{q}\cdot\mathbf{r}} \left[ e^{-i\mathbf{G}_0\cdot\mathbf{r}} \, u_{n\mathbf{k}}^*(\mathbf{r}) \, \Delta^{\mathbf{q}}\tilde{u}_{n,\mathbf{k}+\mathbf{q}}(\mathbf{r}) \right].$$
   On the FFT grid, multiply $\overline{(\text{\texttt{to\_real}}(\text{\texttt{scatter}}_{\mathbf{k}}(c_{n\mathbf{k}})))_{ijk}} \cdot (\text{\texttt{to\_real}}(\text{\texttt{scatter}}_{\mathbf{k}'}(\Delta^{\mathbf{q}}\tilde{c}_{n,\mathbf{k}+\mathbf{q}})))_{ijk} / \Omega$ by $\exp\!\left(-2\pi i \left(\frac{m_{0,1} i}{n_1} + \frac{m_{0,2} j}{n_2} + \frac{m_{0,3} k}{n_3}\right)\right)$.
3. **Nonlocal perturbation action ($\mathcal{H}_{\mathbf{k}} \to \mathcal{H}_{\mathbf{k}'}$):** Because $\mathcal{G}_{\mathbf{k}'}$ momenta $\mathbf{k}'+\mathbf{G}_2 = \mathbf{k}+\mathbf{q}+(\mathbf{G}_2-\mathbf{G}_0)$ already encode the exact physical wavevector, the KB projectors $P_{\kappa,j}(\mathbf{k}'+\mathbf{G}_2)$ and $P_{\kappa,j'}(\mathbf{k}+\mathbf{G}_1)$ require **no extra $\mathbf{G}_0$ phase factor** (Section 4.2).

### 3.2 Conduction Projector, Occupied-State Gauge, and Shifted SPD Operator
Define the orthogonal occupied and conduction projectors on $\mathcal{H}_{\mathbf{k}'}$:
$$P_v^{(\mathbf{k}')} = \sum_{m=1}^{N_{\text{occ}}} |c_{m,\mathbf{k}'}\rangle \langle c_{m,\mathbf{k}'}|, \qquad P_c^{(\mathbf{k}')} = I - P_v^{(\mathbf{k}')}.$$
The parallel-transport (occupied-orthogonal) gauge fixes the unitary freedom within the occupied manifold:
$$P_v^{(\mathbf{k}')} |\Delta^{\mathbf{q}}\tilde{c}_{n,\mathbf{k}+\mathbf{q}}\rangle = 0 \quad \Longleftrightarrow \quad \langle c_{m,\mathbf{k}'} | \Delta^{\mathbf{q}}\tilde{c}_{n,\mathbf{k}+\mathbf{q}} \rangle = 0 \quad \forall \, m \in \{1, \dots, N_{\text{occ}}\}.$$

The **projected Sternheimer equation** is (Baroni et al., Eq. (28)/(71)):
$$P_c^{(\mathbf{k}')} \left( H_{\mathbf{k}'} - \varepsilon_{n\mathbf{k}} I \right) P_c^{(\mathbf{k}')} |\Delta^{\mathbf{q}}\tilde{c}_{n,\mathbf{k}+\mathbf{q}}\rangle = - P_c^{(\mathbf{k}')} \Delta^{\mathbf{q}} V_{\text{SCF}} |c_{n\mathbf{k}}\rangle \equiv |b_{n,\mathbf{k},\mathbf{q}}\rangle.$$

Because $H_{\mathbf{k}'}$ commutes with $P_v^{(\mathbf{k}')}$ and $P_c^{(\mathbf{k}')}$ at exact ground-state eigenstates, define the **shifted Sternheimer operator** on the entire plane-wave space $\mathcal{H}_{\mathbf{k}'}$ (Baroni et al., Eq. (29)):
$$A_{n,\mathbf{k},\mathbf{q}} = H_{\mathbf{k}'} + \alpha P_v^{(\mathbf{k}')} - \varepsilon_{n\mathbf{k}} I,$$
with scalar shift $\alpha > E_v - E_{\min}$. Concrete Phase 1 choice:
$$\alpha = \max\!\left( E_c - E_{\min}, \; (E_v - E_{\min}) + \max(1.0\text{ Ha}, \, \Delta_{\text{gap}}) \right).$$
**Exact operator guarantees** (proved formally in `formal/BaandiMath/BaandiMath/PhononDfpt.lean`):
1. $A_{n,\mathbf{k},\mathbf{q}}$ is Hermitian and strictly positive definite (SPD) on all of $\mathcal{H}_{\mathbf{k}'}$ with lower spectral bound
   $$\langle x | A_{n,\mathbf{k},\mathbf{q}} | x \rangle \ge \min(\Delta_{\text{gap}}, \; E_{\min} + \alpha - E_v) \, \|x\|_2^2 > 0.$$
2. On $\operatorname{Range}(P_c^{(\mathbf{k}')})$, $A_{n,\mathbf{k},\mathbf{q}}$ coincides identically with $P_c^{(\mathbf{k}')}(H_{\mathbf{k}'} - \varepsilon_{n\mathbf{k}} I)P_c^{(\mathbf{k}')}$.
3. For $|b\rangle \in \operatorname{Range}(P_c^{(\mathbf{k}')})$, the unique solution $|x^*\rangle = A_{n,\mathbf{k},\mathbf{q}}^{-1} |b\rangle$ satisfies $P_v^{(\mathbf{k}')} |x^*\rangle = 0$ and solves the projected Sternheimer equation.

### 3.3 Preconditioned Conjugate Gradient (PCG) Solver and Residual Metrics
Because $A_{n,\mathbf{k},\mathbf{q}}$ is Hermitian SPD, each linear system $A_{n,\mathbf{k},\mathbf{q}} x = b$ is solved by complex Hermitian Preconditioned Conjugate Gradient (PCG) using a strictly positive diagonal kinetic-energy preconditioner in $\mathcal{G}_{\mathbf{k}'}$:
$$M_{n,\mathbf{k},\mathbf{q}}(\mathbf{G}') = \max\!\left( \frac{1}{2}|\mathbf{k}'+\mathbf{G}'|^2 + \overline{V}_{\text{eff}} - \varepsilon_{n\mathbf{k}}, \; \delta_{\text{pre}} \right), \qquad \delta_{\text{pre}} = \max(\Delta_{\text{gap}}, \, 0.5\text{ Ha}),$$
where $\overline{V}_{\text{eff}} = \frac{1}{N_{\text{fft}}} \sum_{\mathbf{r}} V_{\text{eff}}(\mathbf{r})$ is the cell-average local potential.

To prevent floating-point drift into $\operatorname{Range}(P_v^{(\mathbf{k}')})$ (especially when ground-state eigenresiduals are finite), PCG explicitly maintains conduction-subspace projection:
- Initialize $x_0 = P_c^{(\mathbf{k}')} x_{\text{init}}$ (zero on first DFPT step, previous iteration's solution on warm-started subsequent steps), $b = P_c^{(\mathbf{k}')} b$.
- Residual $r_0 = P_c^{(\mathbf{k}')} (b - A x_0)$; preconditioned direction $z_k = P_c^{(\mathbf{k}')} (M^{-1} r_k)$; explicit final re-projection $x \leftarrow P_c^{(\mathbf{k}')} x$.
- **Monitored convergence & audit metrics** (every Sternheimer solve must report both):
  1. **True projected residual norm:**
     $$r_{\text{proj}} = \left\| P_c^{(\mathbf{k}')} \left( H_{\mathbf{k}'} - \varepsilon_{n\mathbf{k}} I \right) x - b \right\|_2.$$
  2. **Occupied-gauge leakage:**
     $$r_{\text{gauge}} = \left\| P_v^{(\mathbf{k}')} x \right\|_2 = \left( \sum_{m=1}^{N_{\text{occ}}} \left| \langle c_{m,\mathbf{k}'} | x \rangle \right|^2 \right)^{1/2}.$$
  Default stopping criterion: $r_{\text{proj}} \le \tau_{\text{stern}}$ (adaptive during outer DFPT iterations, tightening to $\tau_{\text{stern}}^{\text{final}} \le 10^{-11}$ Ha for final self-consistency) and $r_{\text{gauge}} \le 10^{-12} \max(1, \|x\|_2)$. Failure to converge within `max_cg_iterations` returns a typed `ScfError::Numerical` error (fail-closed).

### 3.4 Stage 1 Independent Dense Linear-Algebra Oracle
On a small plane-wave basis (both $\mathbf{q} = \mathbf{0}$ and $\mathbf{q} \ne \mathbf{0}$, including $\mathbf{G}_0 \ne \mathbf{0}$ wrapping), construct explicit dense matrices $H_{\mathbf{k}'}$ and $A_{\text{dense}} = P_c (H_{\mathbf{k}'} - \varepsilon_{n\mathbf{k}} I) P_c + \alpha P_v$ via `faer`, solve $A_{\text{dense}} x_{\text{dense}} = b$ directly, and assert:
- $\| x_{\text{matrix-free}} - x_{\text{dense}} \|_2 < 10^{-11}$,
- $r_{\text{proj}} < 10^{-11}$,
- $r_{\text{gauge}} < 10^{-13}$.

---

## 4. Bare Ionic Perturbations at Wavevector $\mathbf{q}$ (`crates/dft-physics/src/dfpt_terms.rs`)

### 4.1 Local Ionic Potential: First-Order Perturbation and On-Site Second Derivative
In BAANDI (`dft-upf/src/radial.rs::LocalTransform::at_g`, `dft-physics/src/hamiltonian.rs`), the single-ion radial local form factor for species of atom $\kappa$ at wavenumber $K = |\mathbf{K}| > 0$ **already includes the $1/\Omega$ factor**:
$$v_\kappa^{\text{loc}}(K) = \frac{4\pi}{\Omega}\left[\int_0^{r_{\max}} \left(r^2 V_\kappa^{\text{loc}}(r) + Z_\kappa r \operatorname{erf}(r)\right) j_0(Kr)\,dr - \frac{Z_\kappa e^{-K^2/4}}{K^2}\right] \quad (\text{Ha}).$$
At $\mathbf{u} = \mathbf{0}$, $V_{\text{loc}}(\mathbf{G}) = \sum_\kappa v_\kappa^{\text{loc}}(|\mathbf{G}|) e^{-i\mathbf{G}\cdot\boldsymbol{\tau}_\kappa}$ for $\mathbf{G} \ne \mathbf{0}$, and $V_{\text{loc}}(\mathbf{0}) = \sum_\kappa \alpha_{Z,\kappa}$.

Differentiating $V_{\text{loc}}(\mathbf{r}) = \sum_{\mathbf{R},\kappa} v_\kappa^{\text{loc}}(\mathbf{r} - \mathbf{R} - \boldsymbol{\tau}_\kappa - \mathbf{u}_\kappa e^{+i\mathbf{q}\cdot\mathbf{R}})$ with respect to $u_{\kappa\alpha}(\mathbf{q})$ yields $\partial_{\kappa\alpha}^{\mathbf{q}} V_{\text{loc}}(\mathbf{r}) = e^{+i\mathbf{q}\cdot\mathbf{r}} \sum_{\mathbf{G}} \partial_{\kappa\alpha}^{\mathbf{q}} v_{\text{loc}}(\mathbf{G}) e^{+i\mathbf{G}\cdot\mathbf{r}}$, with periodic Fourier coefficients (`Ha / Bohr`):
$$\partial_{\kappa\alpha}^{\mathbf{q}} v_{\text{loc}}(\mathbf{G}) = \begin{cases} 0, & \text{if } |\mathbf{q}+\mathbf{G}|^2 \le 10^{-24}\text{ Bohr}^{-2}, \\ -i (q_\alpha + G_\alpha) \, v_\kappa^{\text{loc}}(|\mathbf{q}+\mathbf{G}|) \, e^{-i(\mathbf{q}+\mathbf{G})\cdot\boldsymbol{\tau}_\kappa}, & \text{otherwise.} \end{cases}$$
- **Reciprocal support:** evaluated over $\mathbf{G}$ in the $\mathbf{q}$-shifted density sphere `PlaneWaveBasis::at_k(cell, Hartree(4.0 * ecut_ha), q_frac)` ($\frac{1}{2}|\mathbf{q}+\mathbf{G}|^2 \le 4 E_{\text{cut}}(1 + 10^{-12})$, matching the exact supercell density-sphere cutoff $\frac{1}{2}|\mathbf{G}_{\text{sc}}|^2 \le 4 E_{\text{cut}}(1+10^{-12})$ for any commensurate supercell, and identical to `density_basis` at $\mathbf{q}=\mathbf{0}$). Each $\mathbf{G}$ must map cleanly via `FftGridSpec::map_miller(g.miller, dims)` so boundary modes at $|m_a| = M_\Gamma + 1$ never wrap to an incorrect $|\mathbf{q}+\mathbf{G}|$.
- **Conjugation check:** $\left[\partial_{\kappa\alpha}^{\mathbf{q}} v_{\text{loc}}(\mathbf{G})\right]^* = \partial_{\kappa\alpha}^{-\mathbf{q}} v_{\text{loc}}(-\mathbf{G})$, so $\left[\partial_{\kappa\alpha}^{\mathbf{q}} v_{\text{loc}}(\mathbf{r})\right]^* = \partial_{\kappa\alpha}^{-\mathbf{q}} v_{\text{loc}}(\mathbf{r})$.
- **Sign verification against `forces.rs`:** At $\mathbf{q}=\mathbf{0}$, $F_{\kappa\alpha}^{\text{loc}} = -\Omega \sum_{\mathbf{G}} \operatorname{Re}\!\left[ n_0^*(\mathbf{G}) \partial_{\kappa\alpha}^{\mathbf{0}} v_{\text{loc}}(\mathbf{G}) \right] = -\Omega \sum_{\mathbf{G}} G_\alpha v_\kappa^{\text{loc}}(|\mathbf{G}|) \operatorname{Im}\!\left[ n_0^*(\mathbf{G}) e^{-i\mathbf{G}\cdot\boldsymbol{\tau}_\kappa} \right]$, matching `crates/dft-physics/src/forces.rs` lines 91–93 identically.

The **second-order on-site local ionic force-constant matrix** (`Ha / Bohr^2`, strictly diagonal in $\kappa = \kappa'$, real, symmetric in $(\alpha, \beta)$, and independent of $\mathbf{q}$) is:
$$C^{\text{loc,onsite}}_{\kappa\alpha,\kappa'\beta} = -\delta_{\kappa\kappa'} \, \Omega \sum_{\mathbf{G} \in \mathcal{G}_{\text{dens}} \setminus \{\mathbf{0}\}} G_\alpha G_\beta \, v_\kappa^{\text{loc}}(|\mathbf{G}|) \, \operatorname{Re}\!\left[ n_0^*(\mathbf{G}) e^{-i\mathbf{G}\cdot\boldsymbol{\tau}_\kappa} \right],$$
where $n_0(\mathbf{G})$ is the `to_reciprocal` transform of the ground-state density $n_0(\mathbf{r})$.

### 4.2 Nonlocal Kleinman–Bylander Potential: First-Order Perturbation and On-Site Second Derivative
In BAANDI (`crates/dft-physics/src/hamiltonian.rs` lines 999–1067), for any Bloch momentum $\mathbf{p}+\mathbf{G}$ and atom $\kappa$ with channels $j = (i, l, m)$ ($m = -l, \dots, +l$) and real symmetric coupling $D^\kappa_{jj'}$ (Ha):
$$P_{\kappa,j}(\mathbf{p}+\mathbf{G}) = \langle \mathbf{p}+\mathbf{G} | \beta_{\kappa,j} \rangle = \Omega^{-1/2} e^{-i(\mathbf{p}+\mathbf{G})\cdot\boldsymbol{\tau}_\kappa} (-i)^l Y_{lm}(\widehat{\mathbf{p}+\mathbf{G}}) B_{\kappa,i}(|\mathbf{p}+\mathbf{G}|),$$
with $B_{\kappa,i}(K) = 4\pi \int_0^{r_c} r u_{\kappa,i}(r) j_l(Kr)\,dr$ (`pp.projector_transform(i, K)`).

Define the Cartesian atomic-position derivative of the projector column:
$$\partial_\alpha P_{\kappa,j}(\mathbf{p}+\mathbf{G}) \equiv \frac{\partial P_{\kappa,j}(\mathbf{p}+\mathbf{G})}{\partial \tau_{\kappa\alpha}} = -i (p_\alpha + G_\alpha) P_{\kappa,j}(\mathbf{p}+\mathbf{G}),$$
whose complex conjugate is $(\partial_\alpha P_{\kappa,j}(\mathbf{p}+\mathbf{G}))^* = +i (p_\alpha + G_\alpha) P_{\kappa,j}^*(\mathbf{p}+\mathbf{G})$ (matching `forces.rs` line 139).

Under C-type displacement $\mathbf{u}_{\mathbf{R}\kappa} = \mathbf{u}_\kappa e^{+i\mathbf{q}\cdot\mathbf{R}}$, the **first-order nonlocal perturbation operator** $\partial_{\kappa\alpha}^{\mathbf{q}} V_{\text{NL}} : \mathcal{H}_{\mathbf{k}} \to \mathcal{H}_{\mathbf{k}'}$ ($\mathbf{k}' = \operatorname{wrap}(\mathbf{k}+\mathbf{q})$) has matrix elements:
$$\langle \mathbf{k}'+\mathbf{G}_2 | \partial_{\kappa\alpha}^{\mathbf{q}} V_{\text{NL}} | \mathbf{k}+\mathbf{G}_1 \rangle = \sum_{j,j'} D^\kappa_{jj'} \left[ \partial_\alpha P_{\kappa,j}(\mathbf{k}'+\mathbf{G}_2) \, P_{\kappa,j'}^*(\mathbf{k}+\mathbf{G}_1) + P_{\kappa,j}(\mathbf{k}'+\mathbf{G}_2) \, \left(\partial_\alpha P_{\kappa,j'}(\mathbf{k}+\mathbf{G}_1)\right)^* \right].$$
Equivalently, its action on $|c_{n\mathbf{k}}\rangle \in \mathcal{H}_{\mathbf{k}}$ is evaluated in $O(N_{\text{pw}} N_{\text{proj}})$ operations without forming an $N_{\text{pw}} \times N_{\text{pw}}$ matrix:
1. $p_{\kappa,j'}^{n\mathbf{k}} = \sum_{\mathbf{G}_1 \in \mathcal{G}_{\mathbf{k}}} P_{\kappa,j'}^*(\mathbf{k}+\mathbf{G}_1) c_{n\mathbf{k}}(\mathbf{G}_1)$,
2. $\partial_\alpha p_{\kappa,j'}^{n\mathbf{k}} = \sum_{\mathbf{G}_1 \in \mathcal{G}_{\mathbf{k}}} (+i)(k_\alpha + G_{1\alpha}) P_{\kappa,j'}^*(\mathbf{k}+\mathbf{G}_1) c_{n\mathbf{k}}(\mathbf{G}_1)$,
3. $w_{\kappa,j}^{(0)} = \sum_{j'} D^\kappa_{jj'} p_{\kappa,j'}^{n\mathbf{k}}$, $\qquad w_{\kappa,j}^{(1,\alpha)} = \sum_{j'} D^\kappa_{jj'} \partial_\alpha p_{\kappa,j'}^{n\mathbf{k}}$,
4. $(\partial_{\kappa\alpha}^{\mathbf{q}} V_{\text{NL}} c_{n\mathbf{k}})(\mathbf{G}_2) = \sum_{j} P_{\kappa,j}(\mathbf{k}'+\mathbf{G}_2) \left[ -i (k'_\alpha + G_{2\alpha}) w_{\kappa,j}^{(0)} + w_{\kappa,j}^{(1,\alpha)} \right]$.

**Exact $\mathbf{G}_0$ check:** The lattice sum $\frac{1}{N_{\text{cell}}}\sum_{\mathbf{R}} e^{-i(\mathbf{k}'+\mathbf{G}_2)\cdot\mathbf{R}} e^{+i\mathbf{q}\cdot\mathbf{R}} e^{+i(\mathbf{k}+\mathbf{G}_1)\cdot\mathbf{R}} = 1$ holds identically because $\mathbf{k}+\mathbf{q}-\mathbf{k}' = \mathbf{G}_0 \in \Lambda^*$, so **no extra $\mathbf{G}_0$ phase factor** multiplies $P_{\kappa,j}(\mathbf{k}'+\mathbf{G}_2)$.

The **second-order on-site nonlocal force-constant matrix** (`Ha / Bohr^2`, strictly diagonal in $\kappa = \kappa'$, real, symmetric in $(\alpha, \beta)$, independent of $\mathbf{q}$, and exact for off-diagonal $D^\kappa_{jj'}$) is:
$$C^{\text{NL,onsite}}_{\kappa\alpha,\kappa'\beta} = \delta_{\kappa\kappa'} \cdot 2 \sum_{\mathbf{k}} w_{\mathbf{k}} \sum_{n=1}^{N_{\text{occ}}} f_n \operatorname{Re} \sum_{j,j'} D^\kappa_{jj'} \left[ \left(\partial_{\alpha\beta}^2 p_{\kappa,j}^{n\mathbf{k}}\right)^* p_{\kappa,j'}^{n\mathbf{k}} + \left(\partial_\alpha p_{\kappa,j}^{n\mathbf{k}}\right)^* \left(\partial_\beta p_{\kappa,j'}^{n\mathbf{k}}\right) \right],$$
where $f_n = 2$ and
$$\partial_{\alpha\beta}^2 p_{\kappa,j}^{n\mathbf{k}} = -\sum_{\mathbf{G}_1 \in \mathcal{G}_{\mathbf{k}}} (k_\alpha + G_{1\alpha})(k_\beta + G_{1\beta}) \, P_{\kappa,j}^*(\mathbf{k}+\mathbf{G}_1) c_{n\mathbf{k}}(\mathbf{G}_1).$$

---

## 5. Stage 2 Contract: Self-Consistent Induced Density, Hartree, and LDA XC Kernel

### 5.1 Full Inversion-Symmetric $\mathbf{k}$-Mesh & Complex Induced Density $\Delta^{\mathbf{q}} n(\mathbf{r})$
For a real monochromatic displacement $\Delta u_{\mathbf{R}\kappa\alpha} = u e^{+i\mathbf{q}\cdot\mathbf{R}} + u^* e^{-i\mathbf{q}\cdot\mathbf{R}}$, the linear density response coefficient of $u$ is:
$$\delta n(\mathbf{r})\big|_u = 2 \sum_{\mathbf{k} \in \mathcal{K}_{\text{full}}} w_{\mathbf{k}} \sum_{n=1}^{N_{\text{occ}}} \left[ \psi_{n\mathbf{k}}^*(\mathbf{r}) \, \Delta^{\mathbf{q}}\psi_{n\mathbf{k}}(\mathbf{r}) + \left(\Delta^{-\mathbf{q}}\psi_{n\mathbf{k}}(\mathbf{r})\right)^* \psi_{n\mathbf{k}}(\mathbf{r}) \right].$$
For any nonmagnetic, spinless norm-conserving Hamiltonian without spin-orbit coupling, time-reversal symmetry ($\mathcal{T}$: complex conjugation in real space, $\mathbf{k} \mapsto -\mathbf{k}$) gives $\psi_{n,-\mathbf{k}} = \psi_{n\mathbf{k}}^*$, $\varepsilon_{n,-\mathbf{k}} = \varepsilon_{n\mathbf{k}}$, $(\Delta^{\mathbf{q}} V_{\text{SCF}})^* = \Delta^{-\mathbf{q}} V_{\text{SCF}}$, and hence $(\Delta^{-\mathbf{q}}\psi_{n\mathbf{k}})^* = \Delta^{\mathbf{q}}\psi_{n,-\mathbf{k}}$ (Baroni et al., Eq. (72)–(73)).

**Mandatory Phase 1 $\mathbf{k}$-mesh contract:**
- The DFPT $\mathbf{k}$-mesh $\mathcal{K}_{\text{full}}$ must be **inversion-symmetric** modulo $\mathbb{Z}^3$: for every $\mathbf{k} \in \mathcal{K}_{\text{full}}$, $-\mathbf{k} \pmod{\mathbb{Z}^3} \in \mathcal{K}_{\text{full}}$ with identical weight $w_{-\mathbf{k}} = w_{\mathbf{k}}$.
- If the caller supplies a time-reversal-reduced uniform mesh (e.g. from `reduce_time_reversal`), DFPT expands every non-self-inverse point ($2\mathbf{k}_{\text{frac}} \notin \mathbb{Z}^3$) into the pair $\{\mathbf{k}, \operatorname{wrap}(-\mathbf{k})\}$ with halved weights $w_{\mathbf{k}}/2$ before ground-state SCF (or validates inversion symmetry for explicit custom $\mathbf{k}$-lists and rejects asymmetric lists fail-closed).

On $\mathcal{K}_{\text{full}}$, relabeling $\mathbf{k} \to -\mathbf{k}$ makes the second term equal to the first, yielding the **exact complex lattice-periodic induced density** ($\delta n(\mathbf{r}) = e^{+i\mathbf{q}\cdot\mathbf{r}} \Delta^{\mathbf{q}} n(\mathbf{r})$):
$$\Delta^{\mathbf{q}} n(\mathbf{r}) = 4 \sum_{\mathbf{k} \in \mathcal{K}_{\text{full}}} w_{\mathbf{k}} \sum_{n=1}^{N_{\text{occ}}} e^{-i\mathbf{G}_0(\mathbf{k},\mathbf{q})\cdot\mathbf{r}} \, u_{n\mathbf{k}}^*(\mathbf{r}) \, \Delta^{\mathbf{q}}\tilde{u}_{n,\mathbf{k}+\mathbf{q}}(\mathbf{r}).$$
- The prefactor **4** equals $2\text{ (spin)} \times 2\text{ (}\psi^* \Delta^{\mathbf{q}}\psi + (\Delta^{-\mathbf{q}}\psi)^* \psi\text{)}$.
- **Critical $\mathbf{q} \ne \mathbf{0}$ rule:** $\Delta^{\mathbf{q}} n(\mathbf{r})$ is **genuinely complex** whenever $\mathbf{q} \notin \mathbb{Z}^3$; implementations must **never** discard its imaginary part or replace the sum by $\operatorname{Re}[\cdot]$ at $\mathbf{q} \ne \mathbf{0}$. At $\mathbf{q} = \mathbf{0}$, pairwise cancellation of $\mathbf{k}$ and $-\mathbf{k}$ makes $\Delta^{\mathbf{0}} n(\mathbf{r})$ real to machine precision.
- **Real-space FFT scaling (`1/Omega`):** Because BAANDI's `to_real(scatter(c))` returns $\sqrt{\Omega}\, u_{n\mathbf{k}}(\mathbf{r})$ (`crates/dft-physics/src/density.rs` line 32), the grid product $\overline{\text{\texttt{to\_real}}(c_{n\mathbf{k}})} \cdot \text{\texttt{to\_real}}(\Delta^{\mathbf{q}}\tilde{c}_{n,\mathbf{k}+\mathbf{q}})$ MUST be divided by $\Omega$ (`volume_bohr3`).
- **Conjugation symmetry:** $\Delta^{-\mathbf{q}} n(\mathbf{r}) = \left[\Delta^{\mathbf{q}} n(\mathbf{r})\right]^*$, and in reciprocal space $\Delta^{-\mathbf{q}} n(-\mathbf{G}) = \left[\Delta^{\mathbf{q}} n(\mathbf{G})\right]^*$.
- **Charge neutrality at $\mathbf{q} = \mathbf{0}$:** $\int_\Omega \Delta^{\mathbf{0}} n(\mathbf{r})\,d^3r = \Omega \Delta^{\mathbf{0}} n(\mathbf{0}) = 0$ identically by occupied-gauge orthogonality $\langle c_{n\mathbf{k}} | \Delta^{\mathbf{0}} c_{n\mathbf{k}} \rangle = 0$.

### 5.2 Induced Hartree Potential $\Delta^{\mathbf{q}} V_H$
Given complex $\Delta^{\mathbf{q}} n(\mathbf{r})$ on the FFT grid, compute $\Delta^{\mathbf{q}} n(\mathbf{G}) = \text{\texttt{to\_reciprocal}}(\Delta^{\mathbf{q}} n)$ and evaluate on all canonical FFT grid frequencies $\mathbf{G}$ (consistent with `crates/dft-physics/src/hartree.rs`):
$$\Delta^{\mathbf{q}} V_H(\mathbf{G}) = \begin{cases} 0, & \text{if } |\mathbf{q}+\mathbf{G}|^2 \le 10^{-24}\text{ Bohr}^{-2}, \\ \dfrac{4\pi}{|\mathbf{q}+\mathbf{G}|^2} \, \Delta^{\mathbf{q}} n(\mathbf{G}), & \text{otherwise,} \end{cases}$$
and transform back via `to_real`: $\Delta^{\mathbf{q}} V_H(\mathbf{r}) = \sum_{\mathbf{G}} \Delta^{\mathbf{q}} V_H(\mathbf{G}) e^{+i\mathbf{G}\cdot\mathbf{r}}$ (complex).

### 5.3 Analytic LDA XC Kernel $f_{\text{xc}}(n) = dv_{\text{xc}}/dn$ (`crates/dft-physics/src/xc.rs`)
The induced LDA exchange-correlation potential is pointwise in real space:
$$\Delta^{\mathbf{q}} V_{\text{xc}}(\mathbf{r}) = f_{\text{xc}}\!\left(n_0(\mathbf{r})\right) \, \Delta^{\mathbf{q}} n(\mathbf{r}), \qquad f_{\text{xc}}(n) = f_x(n) + f_c(n) \in \mathbb{R} \quad (\text{Ha}\cdot\text{Bohr}^3).$$

Exact rules matching BAANDI's `crates/dft-physics/src/xc.rs` and `spin.rs::unpolarized_pw`:
- **Density validation and threshold:** Reject non-finite $n$ or $n < -\text{\texttt{NEGATIVE\_ROUNDOFF}} = -10^{-14}\text{ Bohr}^{-3}$ (respecting `screen_negative()` where active). For $n \le \text{\texttt{DENSITY\_THRESHOLD}} = 10^{-10}\text{ Bohr}^{-3}$, $f_{\text{xc}}(n) = 0$ identically.
- **Slater exchange ($\alpha = 2/3$, shared by PZ81 and PW92):**
  $$v_x(n) = -\left(\frac{3}{\pi}\right)^{1/3} n^{1/3} \implies f_x(n) = -\frac{1}{3}\left(\frac{3}{\pi}\right)^{1/3} n^{-2/3}.$$
- **General correlation chain rule:** With $r_s = \left(\frac{3}{4\pi n}\right)^{1/3}$, $\frac{dr_s}{dn} = -\frac{r_s}{3n}$, and $v_c(r_s) = \varepsilon_c(r_s) - \frac{r_s}{3}\varepsilon_c'(r_s)$:
  $$f_c(n) = \frac{dv_c}{dn} = \frac{r_s}{9n}\left(r_s \varepsilon_c''(r_s) - 2 \varepsilon_c'(r_s)\right).$$
- **Perdew–Zunger 1981 (`Functional::LdaPz`, exact constants from `xc.rs` lines 54–65):**
  - For $r_s \ge 1.0$: $\gamma = -0.1423$, $\beta_1 = 1.0529$, $\beta_2 = 0.3334$, $d = 1 + \beta_1 \sqrt{r_s} + \beta_2 r_s$, $d' = \frac{\beta_1}{2\sqrt{r_s}} + \beta_2$, $d'' = -\frac{\beta_1}{4 r_s^{3/2}}$:
    $$\varepsilon_c' = -\frac{\gamma d'}{d^2}, \qquad \varepsilon_c'' = \gamma \frac{2 (d')^2 - d \, d''}{d^3}.$$
  - For $r_s < 1.0$: $A = 0.0311$, $B = -0.048$, $C = 0.0020$, $D = -0.0116$:
    $$\varepsilon_c' = \frac{A}{r_s} + C(\ln r_s + 1) + D, \qquad \varepsilon_c'' = -\frac{A}{r_s^2} + \frac{C}{r_s}, \qquad r_s \varepsilon_c'' - 2\varepsilon_c' = -\frac{3A}{r_s} - C(2\ln r_s + 1) - 2D.$$
  - One-sided branch derivatives are used without smoothing across $r_s = 1$, matching `xc.rs` exactly.
- **Perdew–Wang 1992 (`Functional::LdaPw`, exact constants matching `xcx::FunctionalId::LdaCPw` / `spin::unpolarized_pw` and `crates/dft-physics/tests/all/spin_oracles.rs`):**
  $A = 0.031091$ (PRB 45, 13244 Table I; note that `0.0310907` in ADR 0036 applies only to `GgaCPbe`, whereas `xcx::FunctionalId::LdaCPw` uses `0.031091`), $\alpha_1 = 0.21370$, $\beta_1 = 7.5957$, $\beta_2 = 3.5876$, $\beta_3 = 1.6382$, $\beta_4 = 0.49294$:
  $$Q(r_s) = 2A\left(\beta_1 r_s^{1/2} + \beta_2 r_s + \beta_3 r_s^{3/2} + \beta_4 r_s^2\right),$$
  $$Q'(r_s) = 2A\left(\frac{\beta_1}{2 r_s^{1/2}} + \beta_2 + \frac{3}{2}\beta_3 r_s^{1/2} + 2\beta_4 r_s\right), \qquad Q''(r_s) = 2A\left(-\frac{\beta_1}{4 r_s^{3/2}} + \frac{3\beta_3}{4 r_s^{1/2}} + 2\beta_4\right),$$
  $$L = \ln\!\left(1 + \frac{1}{Q}\right), \qquad L' = -\frac{Q'}{Q(Q+1)}, \qquad L'' = -\frac{Q'' Q(Q+1) - (Q')^2(2Q+1)}{Q^2(Q+1)^2},$$
  $$\varepsilon_c' = -2A\left[\alpha_1 L + (1 + \alpha_1 r_s) L'\right], \qquad \varepsilon_c'' = -2A\left[2\alpha_1 L' + (1 + \alpha_1 r_s) L''\right].$$
- Non-LDA functionals (`Functional::Pbe`, etc.) are rejected fail-closed by `lda_fxc_on_grid`.

### 5.4 Self-Consistent DFPT Loop and Stage 2 Displacement-Ladder Oracle
For each perturbation $(\kappa, \alpha)$ at wavevector $\mathbf{q}$:
1. Initialize $\Delta^{\mathbf{q}} V_{\text{Hxc}}^{(0)}(\mathbf{r}) = 0$, so $\Delta^{\mathbf{q}} V_{\text{SCF}}^{(0)} = \partial_{\kappa\alpha}^{\mathbf{q}} V_{\text{loc}} + \partial_{\kappa\alpha}^{\mathbf{q}} V_{\text{NL}}$.
2. At DFPT iteration $t$:
   - Solve the projected Sternheimer equation (Section 3.3) for all $(\mathbf{k} \in \mathcal{K}_{\text{full}}, \, n \in 1..N_{\text{occ}})$ with RHS $-P_c^{(\mathbf{k}')} \Delta^{\mathbf{q}} V_{\text{SCF}}^{(t)} |c_{n\mathbf{k}}\rangle$.
   - Accumulate complex induced density $\Delta^{\mathbf{q}} n_{\text{out}}^{(t)}(\mathbf{r})$ (Section 5.1).
   - Form complex screening potential $\Delta^{\mathbf{q}} V_{\text{Hxc,out}}^{(t)}(\mathbf{r}) = \Delta^{\mathbf{q}} V_H[\Delta^{\mathbf{q}} n_{\text{out}}^{(t)}](\mathbf{r}) + f_{\text{xc}}(n_0(\mathbf{r})) \, \Delta^{\mathbf{q}} n_{\text{out}}^{(t)}(\mathbf{r})$.
   - Compute residual $R^{(t)} = \Delta^{\mathbf{q}} V_{\text{Hxc,out}}^{(t)} - \Delta^{\mathbf{q}} V_{\text{Hxc,in}}^{(t)}$ (and density change metric $\|\Delta^{\mathbf{q}} n_{\text{out}}^{(t)} - \Delta^{\mathbf{q}} n_{\text{in}}^{(t)}\|_{L^2} = \left(\frac{\Omega}{N_{\text{fft}}} \sum_{\mathbf{r}} |R_n(\mathbf{r})|^2\right)^{1/2}$).
   - Mix complex real-space vector (splitting real and imaginary parts into a single $2 N_{\text{fft}}$-length real vector for type-II Anderson / Pulay / Broyden acceleration, default $\beta = 0.5$, history $m = 8$, Gram conditioning cut $10^{-12}\lambda_{\max}$).
   - Converge when both potential residual $\|R^{(t)}\|_{L^2} \le \tau_{\text{dfpt}}$ (default $10^{-10}\text{ Ha}/\text{Bohr}^{1/2}$ equivalent) AND density residual $\le \tau_{\text{dfpt}}$ AND final Sternheimer projected residuals $\le 10^{-11}\text{ Ha}$.
3. **FFT Grid Aliasing Note:** For $\mathbf{q} \in [-1/2, 1/2)^3$ and wavefunctions inside $|\mathbf{k}+\mathbf{G}| \le G_{\text{wfc}}$, the Fourier modes $\mathbf{G}_2 - \mathbf{G}_1 - \mathbf{G}_0$ of $e^{-i\mathbf{G}_0\cdot\mathbf{r}} u_{n\mathbf{k}}^* \Delta\tilde{u}_{n,\mathbf{k}+\mathbf{q}}$ satisfy $|\mathbf{q}+\mathbf{G}| \le 2 G_{\text{wfc}}$, so $|m_a| \le M_a + 1$ where $M_a$ is the unshifted density-sphere extent. DFPT uses the **exact same FFT grid** as the ground-state SCF it linearizes around; when a tight odd grid has $n_a < 2(M_a+1)+1$, modes are wrapped modulo $n_a$ cleanly (or callers may pass an explicit `grid_override` satisfying $n_a \ge 2(M_a+1)+1$ for guaranteed zero-aliasing at every $\mathbf{q}$).
4. **Stage 2 Central-Difference Displacement-Ladder Oracle:** On synthetic norm-conserving local and multi-projector nonlocal fixtures (both $\mathbf{q}=\mathbf{0}$ on a primitive cell and commensurate $\mathbf{q}=(1/2,0,0)$ on a $2\times 1\times 1$ supercell), compare DFPT $\Delta^{\mathbf{q}} n$, $\Delta^{\mathbf{q}} V_{\text{SCF}}$, and $P_c \Delta^{\mathbf{q}}\psi$ against central finite differences $\frac{X(+\delta) - X(-\delta)}{2\delta}$ of tightly converged ground-state SCF runs over a halving ladder $\delta \in \{2\times 10^{-2}, 10^{-2}, 5\times 10^{-3}, 2.5\times 10^{-3}\}$ Bohr, verifying clean quadratic $O(\delta^2)$ error decay (halving $\delta$ reduces error by $\approx 4\times$).

---

## 6. Stage 3 Contract: Dynamical Matrix Assembly, Ewald $C_{\text{ewald}}(\mathbf{q})$, and Raw Diagnostics

### 6.1 Complete Force-Constant Matrix $C_{\kappa\alpha,\kappa'\beta}(\mathbf{q})$
The total $3 N_{\text{atom}} \times 3 N_{\text{atom}}$ complex force-constant matrix in `Ha / Bohr^2` is:
$$C_{\kappa\alpha,\kappa'\beta}(\mathbf{q}) = C^{\text{elec,resp}}_{\kappa\alpha,\kappa'\beta}(\mathbf{q}) + C^{\text{loc,onsite}}_{\kappa\alpha,\kappa'\beta} + C^{\text{NL,onsite}}_{\kappa\alpha,\kappa'\beta} + C^{\text{ewald}}_{\kappa\alpha,\kappa'\beta}(\mathbf{q}).$$

#### Electronic Linear-Response Contribution (Raw Hellmann–Feynman Form)
$$C^{\text{elec,resp}}_{\kappa\alpha,\kappa'\beta}(\mathbf{q}) = \Omega \sum_{\mathbf{G}} \left(\partial_{\kappa\alpha}^{\mathbf{q}} v_{\text{loc}}(\mathbf{G})\right)^* \Delta_{\kappa'\beta}^{\mathbf{q}} n(\mathbf{G}) + 4 \sum_{\mathbf{k} \in \mathcal{K}_{\text{full}}} w_{\mathbf{k}} \sum_{n=1}^{N_{\text{occ}}} \left\langle \partial_{\kappa\alpha}^{\mathbf{q}} V_{\text{NL}} c_{n\mathbf{k}} \middle| \Delta_{\kappa'\beta}^{\mathbf{q}} \tilde{c}_{n,\mathbf{k}+\mathbf{q}} \right\rangle.$$
- **Why raw Hellmann–Feynman is primary:** At exact self-consistency, the Hellmann–Feynman form equals the stationary $2n+1$ variational form (Gonze 1995; Baroni et al., Eq. (32)) and is strictly Hermitian:
  $$C^{\text{elec,resp}}_{\kappa\alpha,\kappa'\beta}(\mathbf{q}) = -4 \sum_{\mathbf{k},n} w_{\mathbf{k}} \langle \Delta_{\kappa\alpha}^{\mathbf{q}}\psi | (H_{\mathbf{k}'} - \varepsilon_{n\mathbf{k}}) | \Delta_{\kappa'\beta}^{\mathbf{q}}\psi \rangle - \langle \Delta_{\kappa\alpha}^{\mathbf{q}} n | \mathcal{K}_{\text{Hxc}}^{\mathbf{q}} | \Delta_{\kappa'\beta}^{\mathbf{q}} n \rangle.$$
  Because the raw Hellmann–Feynman matrix is **not** algebraically symmetrized by construction, its raw Hermiticity defect $\max |C - C^\dagger|$ provides a live, unforgiving diagnostic of Sternheimer and self-consistent response convergence.

### 6.2 Exact Ewald Dynamical Matrix $C^{\text{ewald}}_{\kappa\alpha,\kappa'\beta}(\mathbf{q})$ (`crates/dft-physics/src/ewald.rs`)
In BAANDI's C-type convention (matching `ewald.rs` energy/forces and `C^{\text{loc,resp}}` phases identically):
$$C^{\text{ewald}}_{\kappa\alpha,\kappa'\beta}(\mathbf{q}) = C^{\text{ewald,recip}}_{\kappa\alpha,\kappa'\beta}(\mathbf{q}) + C^{\text{ewald,real}}_{\kappa\alpha,\kappa'\beta}(\mathbf{q}),$$
with splitting parameter $\eta > 0$ (default $\eta = \sqrt{\pi}/\Omega^{1/3}$ from `ewald.rs`, invariant to $\eta$ up to truncation tolerance):

1. **Reciprocal-space contribution:**
   $$C^{\text{ewald,recip}}_{\kappa\alpha,\kappa'\beta}(\mathbf{q}) = \frac{4\pi}{\Omega} Z_\kappa Z_{\kappa'} \sum_{\mathbf{q}+\mathbf{G} \ne \mathbf{0}} \frac{e^{-|\mathbf{q}+\mathbf{G}|^2/(4\eta^2)}}{|\mathbf{q}+\mathbf{G}|^2} (q_\alpha+G_\alpha)(q_\beta+G_\beta) e^{+i(\mathbf{q}+\mathbf{G})\cdot(\boldsymbol{\tau}_\kappa - \boldsymbol{\tau}_{\kappa'})}$$
   $$- \delta_{\kappa\kappa'} \frac{4\pi}{\Omega} Z_\kappa \sum_{\kappa''} Z_{\kappa''} \sum_{\mathbf{G} \ne \mathbf{0}} \frac{e^{-|\mathbf{G}|^2/(4\eta^2)}}{|\mathbf{G}|^2} G_\alpha G_\beta \cos\!\left(\mathbf{G}\cdot(\boldsymbol{\tau}_\kappa - \boldsymbol{\tau}_{\kappa''})\right).$$
   - When $\mathbf{q} \in \mathbb{Z}^3$ ($\Gamma$), the term $\mathbf{q}+\mathbf{G} = \mathbf{0}$ is omitted. When $\mathbf{q} \notin \mathbb{Z}^3$, $|\mathbf{q}+\mathbf{G}| > 0$ for all $\mathbf{G}$ (including $\mathbf{G} = \mathbf{0}$), and the enumeration box covers $|\mathbf{q}+\mathbf{G}| \le G_{\text{cut}}$ with shift margin `+1` (`bounds(&a, g_cut, 1.0)`).
   - **Phase verification:** The phase $e^{+i(\mathbf{q}+\mathbf{G})\cdot(\boldsymbol{\tau}_\kappa - \boldsymbol{\tau}_{\kappa'})}$ matches $(\partial_{\kappa\alpha}^{\mathbf{q}} v_{\text{loc}}(\mathbf{G}))^* \Delta_{\kappa'\beta}^{\mathbf{q}} n(\mathbf{G}) \propto e^{+i(\mathbf{q}+\mathbf{G})\cdot\boldsymbol{\tau}_\kappa} e^{-i(\mathbf{q}+\mathbf{G})\cdot\boldsymbol{\tau}_{\kappa'}}$ identically, ensuring exact cancellation of the $1/q^2$ Coulomb singularity in neutral nonpolar crystals.

2. **Real-space contribution:**
   With $\mathbf{d} = \mathbf{R} + \boldsymbol{\tau}_{\kappa'} - \boldsymbol{\tau}_\kappa$, $r = |\mathbf{d}| > 0$, and positive-definite pair Hessian
   $$H_{\alpha\beta}^{\text{real}}(\mathbf{d}) = \left[\frac{3\operatorname{erfc}(\eta r)}{r^5} + \frac{2\eta}{\sqrt{\pi}}\left(\frac{3}{r^4} + \frac{2\eta^2}{r^2}\right) e^{-\eta^2 r^2}\right] d_\alpha d_\beta - \left[\frac{\operatorname{erfc}(\eta r)}{r^3} + \frac{2\eta}{\sqrt{\pi}}\frac{e^{-\eta^2 r^2}}{r^2}\right] \delta_{\alpha\beta},$$
   $$C^{\text{ewald,real}}_{\kappa\alpha,\kappa'\beta}(\mathbf{q}) = -Z_\kappa Z_{\kappa'} \sum_{\mathbf{R}}' H_{\alpha\beta}^{\text{real}}(\mathbf{R}+\boldsymbol{\tau}_{\kappa'}-\boldsymbol{\tau}_\kappa) e^{+i\mathbf{q}\cdot\mathbf{R}} + \delta_{\kappa\kappa'} \sum_{\kappa''} Z_\kappa Z_{\kappa''} \sum_{\mathbf{R}}' H_{\alpha\beta}^{\text{real}}(\mathbf{R}+\boldsymbol{\tau}_{\kappa''}-\boldsymbol{\tau}_\kappa),$$
   where $\sum_{\mathbf{R}}'$ excludes only $(\kappa'=\kappa, \mathbf{R}=\mathbf{0})$ (resp. $(\kappa''=\kappa, \mathbf{R}=\mathbf{0})$).
   - **Real-space lattice-shift sign note (`ewald.rs`):** Existing `crates/dft-physics/src/ewald.rs` line 880 enumerates $\mathbf{r} = A(\mathbf{s}_\kappa - \mathbf{s}_{\kappa'} + \mathbf{m})$, which corresponds to $\mathbf{m} = -\mathbf{R}$ ($\mathbf{r} = -\mathbf{d}$). When reusing that walker convention, the Bloch phase factor MUST be **$e^{-i\mathbf{q}\cdot\mathbf{m}}$** ($= e^{+i\mathbf{q}\cdot\mathbf{R}}$). Unit tests must verify $\eta$-invariance of $C^{\text{ewald}}(\mathbf{q})$ at a **non-TRIM** wavevector (e.g., $\mathbf{q}_{\text{frac}} = (0.25, 0.15, 0.10)$) where $e^{+i\mathbf{q}\cdot\mathbf{R}} \ne e^{-i\mathbf{q}\cdot\mathbf{R}}$ so any real/reciprocal phase-sign mismatch is immediately caught.

### 6.3 Raw Quality Diagnostics & Pre-ASR vs. Post-ASR Reporting
Discrepancies must **never** be hidden behind symmetrization or ASR enforcement. For every evaluated $\mathbf{q}$, the DFPT result reports:
1. **`raw_hermiticity_max_ha_bohr2`:** $\max_{p,q} |C^{\text{raw}}_{pq}(\mathbf{q}) - (C^{\text{raw}}_{qp}(\mathbf{q}))^*|$ on the unsymmetrized matrix $C^{\text{raw}}(\mathbf{q})$ before Hermitian projection $\frac{1}{2}(C + C^\dagger)$.
2. **`raw_asr_residual_ha_bohr2` (at $\mathbf{q} \in \mathbb{Z}^3$):**
   $$\max_{\kappa, \alpha, \beta} \max\!\left( \left| \sum_{\kappa'} C^{\text{raw}}_{\kappa\alpha,\kappa'\beta}(\mathbf{0}) \right|, \; \left| \sum_{\kappa'} C^{\text{raw}}_{\kappa'\alpha,\kappa\beta}(\mathbf{0}) \right| \right),$$
   recorded **before** any ASR projection.
3. **`q_minus_q_max_diff_ha_bohr2` (when both $\mathbf{q}$ and $-\mathbf{q}$ are evaluated):**
   $$\max_{p,q} \left| D^{\text{raw}}_{pq}(-\mathbf{q}) - \left(D^{\text{raw}}_{pq}(\mathbf{q})\right)^* \right|.$$
4. **Separate `raw` and `asr` `PhononModeSet` outputs:**
   - `raw`: eigenvalues/eigenvectors of Hermitianized pre-ASR $D^{\text{raw}}(\mathbf{q})$ via `phonon::diagonalize_dynamical_matrix`.
   - `asr`: at $\mathbf{q} \in \mathbb{Z}^3$, eigenvalues/eigenvectors after applying `phonon::apply_asr_detailed` (reusing #210's symmetric double-centering / iterative ASR projection) to the real force-constant matrix $\operatorname{Re} C(\mathbf{0})$; at $\mathbf{q} \notin \mathbb{Z}^3$, single-$\mathbf{q}$ translational ASR does not apply (real-space force-constant ASR requires a complete commensurate $\mathbf{q}$-grid Fourier transform, deferred to Phase 2).
   - Imaginary modes ($\lambda = \omega^2 < 0$) are preserved verbatim in both `raw` and `asr` sets (`is_imaginary = true`, negative signed THz / $\text{cm}^{-1}$ / meV).

---

## 7. Fail-Closed Phase 1 Scope Boundaries

`validate_dfpt_scope` must reject all out-of-scope configurations **fail-closed before any SCF or Sternheimer solve** with explicit `ScfError::InvalidInput` messages:

| Feature / Condition | Phase 1 Status | Failure Trigger |
| --- | --- | --- |
| Norm-conserving pure-PW insulators (`LdaPz`, `LdaPw`), serial single-rank CPU | **In scope** | — |
| Metals / partial occupations / Fermi–Dirac or Gaussian smearing | **Rejected** | Non-fixed occupations or sampled indirect gap $\Delta_{\text{gap}} \le \tau_{\text{gap}}$ |
| Collinear or non-collinear spin polarization | **Rejected** | `starting_magnetization.is_some()` or spin policy active |
| USPP or PAW pseudopotentials | **Rejected** | `refscf::uspp::active(potentials)?` |
| Nonlinear core corrections (NLCC) | **Rejected** | Any species with `potential.core_density().is_some()` (requires $\partial n_{\text{core}}$ + $\partial^2 n_{\text{core}}$, Phase 2) |
| Non-LDA exchange-correlation (PBE/GGA, meta-GGA, hybrids) | **Rejected** | `options.functional != Functional::LdaPz && options.functional != Functional::LdaPw` |
| DFT+$U$ (`hubbard`) | **Rejected** | `options.hubbard.is_some()` |
| PW+AO mixed basis | **Rejected** | `options.mixed_basis.is_some()` |
| Implicit solvation / grand-canonical / QM-MM embedding | **Rejected** | `options.solvation.is_some() || options.embedding.is_some()` |
| Dual density grids | **Rejected** | `options.dual_grid_active()` |
| Crystal symmetry reduction (`symmetry != off`) | **Rejected** | `options.crystal_density_group` or symmetry operations supplied |
| Asymmetric custom $\mathbf{k}$-point mesh (missing $-\mathbf{k}$ or $w_{\mathbf{k}} \ne w_{-\mathbf{k}}$) | **Rejected** | Fails inversion-symmetry validation after optional TR expansion |
| Polar nonanalytic LO–TO splitting ($\mathbf{q} \to \mathbf{0}$ macroscopic electric field / $Z^*$, $\varepsilon^\infty$) | **Rejected / Explicit Phase 1 boundary** | Not computed in Phase 1; $\mathbf{q}=\mathbf{0}$ omits $\mathbf{G}=\mathbf{0}$ (analytic $\Gamma$ dynamical matrix only, exact for nonpolar insulators such as diamond Si) |
| MPI distributed execution (`SharedComm::active().is_some()` with `size > 1`) | **Rejected** | Active multi-rank MPI communicator |
| `#21` SCF preconditioning research | **Strictly isolated** | No code, flags, or assumptions shared with `#21` |
| `#210` finite-displacement phonon defaults | **Strictly preserved** | `phonon.rs` defaults and `baandi phonon` behavior remain untouched; DFPT is opt-in |

---

## 8. Frozen Stage 4 Validation Protocol (Diamond Si)

Stage 4 validates the complete native DFPT engine end-to-end against two independent oracles:
1. **Internal oracle:** BAANDI `#210` central finite-difference phonons (`run_fd_phonons`, baseline `main` `27ae0c42`).
2. **External black-box oracle:** Quantum ESPRESSO 7.6 `pw.x` + `ph.x` executed on `dev08` under identical physical parameters.

Exact frozen benchmark system (nonpolar NC LDA-PZ insulator; full pre-registered tolerances and receipts live in [`docs/validation/phonon-dfpt-acceptance.md`](../validation/phonon-dfpt-acceptance.md) and [`tests/reference/phonon_dfpt/`](../../tests/reference/phonon_dfpt/)):
- **Crystal:** Primitive FCC diamond Si, $a = 10.26\text{ Bohr}$, lattice columns $\mathbf{a}_1 = \frac{a}{2}(0,1,1)$, $\mathbf{a}_2 = \frac{a}{2}(1,0,1)$, $\mathbf{a}_3 = \frac{a}{2}(1,1,0)$; 2 atoms at fractional $(0, 0, 0)$ and $(1/4, 1/4, 1/4)$.
- **Atomic mass:** $m_{\text{Si}} = 28.085\text{ u}$ (`dft_units::dynamics::standard_atomic_mass_amu("Si")`), matched bit-for-bit in QE `amass(1)`.
- **Pseudopotential:** `Si.pz-vbc.UPF` (norm-conserving LDA-PZ, no NLCC; SHA-256 `e8d933754cd51c6bb4b2a809151f89e0647e53d878bab88d26e1b5a5d68d5217`; UPF file never committed).
- **Primary cutoff & $\mathbf{k}$-mesh:** $E_{\text{cut}} = 16.0\text{ Ry} = 8.0\text{ Ha}$ ($4 E_{\text{cut}} = 64.0\text{ Ry}$, automatic FFT grid `[20, 20, 20]` for `1x1x1` and `[40, 20, 20]` for `2x1x1`), unshifted Gamma-centered `kgrid = [2, 2, 2]` with `symmetry = off` (`nosym = .true., noinv = .true.` in QE); secondary convergence point $E_{\text{cut}} = 20.0\text{ Ry}$ (`[24, 24, 24]`).
- **Wavevectors:**
  - $\Gamma$: $\mathbf{q}_{\text{frac}} = (0, 0, 0)$ (compared against `#210` FD on `1x1x1` cell with `kgrid = [2, 2, 2]` unshifted and QE `ph.x`).
  - Commensurate zone-boundary point: $\mathbf{q}_{\text{frac}} = (0.5, 0, 0)$ (the primitive FCC **L** point, compared against `#210` FD on `2x1x1` supercell with folded `kgrid = [1, 2, 2]` in `supercell_reciprocal` basis and matched QE `ph.x` at exact Cartesian $\mathbf{q} = B \mathbf{q}_{\text{frac}}$). Additional QE `ph.x` receipts at FCC **X** $\mathbf{q}_{\text{frac}} = (0.5, 0.5, 0)$ and non-TRIM $\pm(0.25, 0, 0)$ exercise general nonzero-$\mathbf{q}$ dispersion and $\mathbf{q}/-\mathbf{q}$ conjugation.
- **Mandatory reported quantities:** raw Hermiticity defect, raw $\Gamma$ ASR residual (before ASR), $\mathbf{q}/-\mathbf{q}$ conjugation defect at nonzero $\mathbf{q}$, pre-ASR and post-ASR signed frequencies ($\text{THz}$, $\text{cm}^{-1}$, $\text{meV}$), eigenvalues ($\text{a.u.}^{-2}$), and degenerate mode subspace overlaps.
