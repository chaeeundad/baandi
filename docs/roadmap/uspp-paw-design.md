# USPP and PAW Technical Design (Stages S0–S4, Scope Decision U12)

- **Status**: **Design (Proposed), 2026-11-30** (Issue #82, stage S0; no Rust code in this change).
- **Decision record**: [ADR 0067](../decisions/0067-uspp-paw.md) (Proposed).
- **Stage tickets**: [`USPP-S1`](../../tickets/USPP-S1.md) (augmented UPF v2 reader, radial transforms up to $L \le 6$, Gaunt tables), [`USPP-S2`](../../tickets/USPP-S2.md) (dual-grid policy, overlap $S$, generalized Davidson, USPP SCF, Lean `L1`–`L3`, QE 7.6 USPP oracle), [`USPP-S3`](../../tickets/USPP-S3.md) (PAW one-centre Hartree/XC on radial×Lebedev grids, joint $\rho_{ij}^I$ mixing, collinear spin & symmetry, Lean `L4`, QE 7.6 & ABINIT PAW oracles), [`USPP-S4`](../../tickets/USPP-S4.md) (USPP & PAW forces and stress, Lean `L5`, FD & QE/ABINIT derivative gates).
- **Parents**: [`uspp-paw-plan.md`](uspp-paw-plan.md) (scope decision U12, `AGENTS.md`, PR #63), [`docs/handoff/gemini-2026-11-30.md`](../handoff/gemini-2026-11-30.md), [`docs/physics-conventions.md`](../physics-conventions.md), [`docs/upf-support.md`](../upf-support.md), [ADR 0033](../decisions/0033-grids-derivative-ledger.md), [ADR 0047](../decisions/0047-reference-driver-single-path.md), [ADR 0066](../decisions/0066-dft-plus-u.md), and `PAW-MEASURE` (Issue #62, PR #79).

**Source policy.** All formulations below derive exclusively from the published literature cited in Section 13, public UPF v2.0.1 / QE / ABINIT documentation, and BAANDI's own codebase. **No source code of Quantum ESPRESSO, ABINIT, or any other DFT code was read for this design.** QE 7.6 and ABINIT 10.8.3 are used strictly as external black-box oracles on `dev08` through input/output files. No UPF or PAW dataset files are committed to git.

---

## 1. What BAANDI Provides Today (Codebase Audit, 2026-11-30)

Inspected directly in `main` (`d84b637d`):

| USPP/PAW Need | Current BAANDI Code | Gap / Design Action |
| --- | --- | --- |
| UPF v2 parsing | `crates/dft-upf/src/parser.rs` wraps vendored `upf = "0.1"` + balanced-markup tag scanner (`scan_tags`, L168–298) | Rejects `is_ultrasoft`, `is_paw`, `pseudo_type != "NC"`, `l > 3`, and all `PP_AUGMENTATION` / `PP_PAW` tags; `upf = "0.1"` hardcodes 3-projector enums. Add native augmentation/PAW parser inside `dft-upf` (zero new crates). |
| Radial math & harmonics | `crates/dft-upf/src/radial.rs` (`RadialMesh`, `spherical_bessel`, `real_spherical_harmonic`, `RadialTransformTable`); `dft-physics/src/stress.rs` (`harmonic(l, m, q)` polynomial evaluator) | `radial.rs` hard-caps `l <= 3` and uses upward Bessel recurrence for `x >= 4.0`. Extend to $L \le 6$ with downward Miller/Taylor $j_L(x)$, $Y_{LM}$, $\nabla Y_{LM}$, and real-harmonic Gaunt tables. |
| Density cutoff & FFT grids | `dft-basis/src/lib.rs`: `PlaneWaveBasis::density_basis` hardcodes `4.0 * cutoff`; `FftGridSpec::new(basis, density, override)` is already decoupled; `dft-solvers/src/distributed_fft.rs` (`DistributedPairFft`) | Parameterize `ecutrho_ha >= 4 * ecutwfc_ha`; add dual smooth (`4 * ecutwfc`) / dense (`ecutrho`) `GridDescriptor` and `GridTransfer` (ADR 0033). |
| Mixing smooth vs dense G-modes | `dft-engine/src/refscf/{density.rs, metric.rs, broyden.rs}`: `DensityPlan::with_fft(dense_ha, smooth_ha)` already flags `smooth[i]`; `Metric` & `Broyden` already mix dense high-G linearly | Reuse directly by passing `(ecutrho_ha, 4.0 * cutoff_hartree)` to `DensityPlan::with_fft`! Add optional PAW $\rho_{ij}^I$ Broyden block in S3. |
| Nonlocal operator & Hamiltonians | `dft-physics/src/{hamiltonian.rs, real_gamma.rs, distributed_real_gamma.rs, distributed_complex.rs}` | `NonlocalOperator` already runs dense `nc × nc` per-atom loops internally, but rejects cross-`l` at build and has immutable `coupling`. Leave NC types untouched; add typed USPP/PAW generalized operators with mutable full-symmetric `D_eff` and overlap `S`. |
| Eigensolvers (`ref_davidson*`) | `dft-solvers/src/{ref_davidson.rs, ref_davidson_complex.rs}` already solve generalized reduced $H_r c = \theta S_r c$ via bordered Cholesky (`lean::extend_factor`, `ComplexOverlapFactor`) | Compute $S_r = V^\dagger V$, residual $Hx - \varepsilon x$, Euclidean norm guard, and (in `ref_davidson_complex.rs:904`) `Q^H X`. Add sibling generalized traits & entry points using $S V$, $r = Hx - \varepsilon Sx$, $h_{\mathrm{diag}} - \varepsilon s_{\mathrm{diag}}$, and $(SQ)^\dagger X$. |
| Kept-HX & RMM | `refscf/{kept_hx.rs, k_kept.rs}` assumes fixed $D_{ij}$; `dft-solvers/src/ref_rmm.rs` assumes $S = I$ | Disable `KeptHx` (report `disabled: uspp_paw`) and reject `REFSCF_RMM` on USPP/PAW in S2–S4; revisit in S6. |
| XC kernels | `dft-physics/src/{xc.rs, gga.rs, pbe_pw92.rs, spin.rs}` (`xcx = "0.3"` + pure-Rust PZ81/PW92) | Kernels already operate on flat slices decoupled from `Array3`; directly reusable for PAW radial×Lebedev one-centre LDA & PBE XC with zero new crates. |
| Energy audit, forces, stress | `dft-engine/src/{energy.rs, forces.rs, stress.rs, force_identity.rs}` | Add `EnergyAudit.paw: Option<PawEnergyLedger>`, additive derivative ledger rows (`uspp_overlap`, `uspp_augmentation`, `paw_one_center`), and extend `PseudoIdentity` + `ModelDescription`. |
| CLI & preflight | `dft-cli/src/{config.rs, pseudo.rs, preflight.rs, driver_select.rs}` | `Basis` lacks `ecutrho_ry` / `smooth_fft_grid`; `pseudo.rs` hardcodes `NC` and `<= 3` projectors. Add additive CLI keys and stage-gated preflight checks; keep USPP/PAW on `Driver::Reference`. |

---

## 2. Augmented UPF v2 Data Model & Native Parser (Stage S1)

### 2.1 Public Types in `dft-upf`

Add typed classification while preserving every existing NC method signature bit-for-bit:

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PseudopotentialClass {
    NormConserving,
    Ultrasoft,
    Paw,
}
```

`Pseudopotential` retains all existing NC fields (`element`, `z_valence`, `functional`, `mesh`, `local`, `projectors`, `atomic_wavefunctions`, `dij`, `core_density`) and adds:

- `class: PseudopotentialClass`
- `augmentation: Option<Box<AugmentationData>>` (`None` iff `NormConserving`)
- `paw: Option<Box<PawData>>` (`Some` iff `Paw`)

### 2.2 Augmentation Data Model (`PP_AUGMENTATION`)

Per the public UPF v2.0.1 specification, `PP_AUGMENTATION` encodes the localized augmentation charges $Q_{ij}(\mathbf{r})$ that restore the charge deficit between all-electron and pseudo partial waves:

```text
Q_{ij}(r) = sum_{L = |l_i - l_j|, step 2}^{l_i + l_j}  sum_{M = -L}^{L}
            G(l_i m_i, l_j m_j; L M)  [ Q_{ij}^L(r) / r^2 ]  Y_{LM}(r_hat)
```

where the UPF radial arrays store $r^2$-weighted functions $Q_{ij}^L(r)$ in $\text{Bohr}^{-1}$ such that the monopole integral is

```text
q_{ij} = delta_{l_i l_j} delta_{m_i m_j}  int_0^{r_max} Q_{ij}^{L=0}(r) dr   (dimensionless)
```

(for $L = 0$, $G(l_i m_i, l_j m_j; 0, 0) = \delta_{l_i l_j}\delta_{m_i m_j}/\sqrt{4\pi}$ and $Y_{00} = 1/\sqrt{4\pi}$, so $\int Q_{ij}(\mathbf{r})\,d^3r = \delta_{l_i l_j}\delta_{m_i m_j} \int Q_{ij}^{L=0}(r)\,dr = q_{ij}$).

`AugmentationData` stores:
- `q_with_l: bool` — whether radial functions are stored $L$-resolved (`PP_QIJL.i.j.L`) or $L$-independent (`PP_QIJ.i.j` with polynomial core replacement inside `PP_RINNER`).
- `nqf: usize` — number of polynomial coefficients (`PP_QFCOEF`) for pseudizing $Q_{ij}^L(r)$ inside $r < r_{\mathrm{inner}}(L)$ (`0` when `q_with_l = true` without inner pseudization, typically `8` in GBRV USPP).
- `nqlc: usize` — number of angular-momentum channels ($2 l_{\max} + 1$; max $L = \text{nqlc} - 1 \le 6$).
- `shape: AugmentationShape` — parsed from `shape` attribute (`Psq` / `Gauss` / `Sinc` / `Bessel` / `None`; unknown values reject).
- `q_integrals: Vec<f64>` — symmetric `np × np` monopole integrals `PP_Q` (dimensionless; checked symmetric to `1e-12`, and zero for $l_i \ne l_j$).
- `r_inner: Vec<f64>` — optional `PP_RINNER` radii (Bohr) of length `nqlc` when `nqf > 0`.
- `qfcoef: Vec<f64>` — optional `PP_QFCOEF` polynomial coefficients of shape `(np, np, nqlc, nqf)` when `nqf > 0`.
- `qfuncl: Vec<AugmentationChannel>` — normalized radial arrays $Q_{ij}^L(r)$ for every unique pair $0 \le i \le j < n_p$ and allowed $L \in \{|l_i - l_j|, |l_i - l_j| + 2, \dots, l_i + l_j\}$, each storing `(i, j, l, values: Vec<f64>, effective_support_index: usize)`.

### 2.3 Unified Handling of `q_with_l = "T"` and `q_with_l = "F"` (`PP_RINNER` / `PP_QFCOEF`)

- **`q_with_l = "T"`** (standard in PSlibrary USPP/PAW and PseudoDojo-PAW): read `<PP_QIJL.i.j.L>` directly for each $i \le j$ and allowed $L$. If `nqf > 0` and `r_inner[L] > 0`, apply the UPF v2 polynomial core replacement $Q_{ij}^L(r) \leftarrow r^{L+2} \sum_{k=0}^{\mathrm{nqf}-1} c_{ijLk}\, r^{2k}$ for $r < r_{\mathrm{inner}}[L]$ at parse time (with the raw unreplaced arrays optionally auditable in unit tests).
- **`q_with_l = "F"`** (used by GBRV USPP): read `<PP_QIJ.i.j>` (one radial array $Q_{ij}(r)$ per pair $i \le j$) and expand into $L$-resolved channels $Q_{ij}^L(r)$ for every allowed $L$ by copying $Q_{ij}(r)$ for $r \ge r_{\mathrm{inner}}[L]$ and evaluating $r^{L+2} \sum_{k=0}^{\mathrm{nqf}-1} c_{ijLk}\, r^{2k}$ for $r < r_{\mathrm{inner}}[L]$ (Vanderbilt 1990; Laasonen et al. 1993). After parsing, downstream physics (`dft-physics`, `dft-engine`) sees **one uniform $L$-resolved representation `qfuncl`** regardless of file dialect!

### 2.4 PAW Data Model (`PP_PAW`, `PP_FULL_WFC`)

For `PseudopotentialClass::Paw`, `PawData` stores:
- `core_energy_ha: f64` — `core_energy` header/PAW attribute converted `Ry -> Ha` (additive constant; tracked explicitly in `PawEnergyLedger` for total-energy comparison against QE/ABINIT).
- `raug_bohr: f64` and `iraug: usize` — PAW augmentation sphere radius and grid index (`mesh.r()[iraug] <= raug`, with $Q_{ij}^L(r) = 0$ and $\phi_i^{\mathrm{AE}}(r) = \phi_i^{\mathrm{PS}}(r)$ for $r > r_{\mathrm{aug}}$ within tolerance).
- `lmax_aug: usize` — maximum augmentation angular momentum ($\le 6$).
- `ae_wfc: Vec<Vec<f64>>` and `ps_wfc: Vec<Vec<f64>>` — all-electron $r\phi_i^{\mathrm{AE}}(r)$ and pseudo $r\tilde{\phi}_i^{\mathrm{PS}}(r)$ partial waves (`PP_AEWFC.i`, `PP_PSWFC.i` under `PP_FULL_WFC`), one per projector $i = 0 \dots n_p - 1$ ($\text{Bohr}^{-1/2}$).
- `ae_core_density: Vec<f64>` and `ps_core_density: Vec<f64>` — $4\pi r^2 n_c^{\mathrm{AE}}(r)$ / $n_c^{\mathrm{AE}}(r)$ (`PP_AE_RHO_ATC`) and `PP_NLCC` / `PP_PS_RHO_ATC` with explicit unit/factor normalization documented and verified against `z_core = Z_nuc - Z_val`!
  - **UPF v2 convention note**: In UPF v2, `PP_AE_RHO_ATC` and `PP_NLCC` store radial densities $n_c(r)$ in $\text{Bohr}^{-3}$ (NOT multiplied by $4\pi r^2$), whereas `PP_RHOATOM` stores $4\pi r^2 n_{\mathrm{atom}}(r)$ in $\text{Bohr}^{-1}$. S1 validates this explicitly on synthetic and real PAW fixtures (checking $4\pi \int r^2 n_c^{\mathrm{AE}}(r)\,dr \approx Z_{\mathrm{nuc}} - Z_{\mathrm{val}}$ for all-electron cores where full core is stored, or reporting the integrated charge cleanly).
- `ae_vloc_ha: Vec<f64>` — `PP_AE_VLOC` (Ry -> Ha), if present.
- `starting_occupations: Vec<f64>` — `PP_OCCUPATIONS` (atomic initial $\rho_{ij}^{(0)}$ diagonal occupations per projector).
- `aug_multipoles: Vec<f64>` — precomputed exact multipole moments $q_{ij}^{L} = \int_0^{r_{\mathrm{aug}}} r^L \bigl[\phi_i^{\mathrm{AE}}(r)\phi_j^{\mathrm{AE}}(r) - \tilde{\phi}_i^{\mathrm{PS}}(r)\tilde{\phi}_j^{\mathrm{PS}}(r)\bigr]\,dr$ and cross-checked against $\int_0^{r_{\mathrm{aug}}} r^L Q_{ij}^L(r)\,dr$.

### 2.5 Parse-Time Validation & Named Rejections

S1 adds a native XML/array parser in `crates/dft-upf/src/upf2.rs` (keeping `raw()` for NC compatibility or optional provenance) and validates:
1. **Header flag consistency**:
   - NC: `pseudo_type == "NC"`, `is_ultrasoft == false`, `is_paw == false`, no `PP_AUGMENTATION`, no `PP_PAW`.
   - USPP: `pseudo_type in {"US", "USPP"}`, `is_ultrasoft == true`, `is_paw == false`, `PP_AUGMENTATION` present, no `PP_PAW`.
   - PAW: `pseudo_type == "PAW"`, `is_paw == true`, `PP_AUGMENTATION` and `PP_PAW` and `PP_FULL_WFC` present.
   - Any contradiction (e.g., `is_paw = true` with `pseudo_type = "NC"`, or `is_ultrasoft = true` without `PP_AUGMENTATION`) fails with `UpfError::Invalid { field, reason }`.
2. **Integral & norm checks**:
   - Symmetry of `PP_DIJ` and `PP_Q` (`<= 1e-12`), zero cross-$l$ bare `PP_DIJ` and `PP_Q`.
   - Monopole consistency: $\bigl|q_{ij} - \int_0^{r_{\max}} Q_{ij}^{L=0}(r)\,dr\bigr| \le 10^{-5}$ for every $l_i = l_j$ pair (exact quadrature check; reported as diagnostic `max_q_integral_defect`).
   - PAW matching beyond $r_{\mathrm{aug}}$: $\max_{r > r_{\mathrm{aug}}} |\phi_i^{\mathrm{AE}}(r) - \tilde{\phi}_i^{\mathrm{PS}}(r)| \le 10^{-5}\,\text{Bohr}^{-1/2}$ and monopole identity $\bigl|\int_0^{r_{\mathrm{aug}}} (\phi_i^{\mathrm{AE}}\phi_j^{\mathrm{AE}} - \tilde{\phi}_i^{\mathrm{PS}}\tilde{\phi}_j^{\mathrm{PS}})\,dr - q_{ij}\bigr| \le 10^{-4}$ (tolerances allow discrete mesh endpoint rounding in real UPF generators; exact synthetic fixtures pass to $10^{-11}$).
3. **Explicit named rejections (`UpfError::Unsupported`)**:
   - UPF version $\notin \{2.0, 2.0.0, 2.0.1\}$ (including UPF v1);
   - `has_so == true`, `relativistic == "full"`, `PP_SPIN_ORB`;
   - `has_gipaw == true`, `paw_as_gipaw == true`, `PP_GIPAW`;
   - `is_coulomb == true`;
   - Projector angular momentum $l > 3$;
   - Unknown augmentation `shape` or explicit non-nominal `units` attribute;
   - Missing required PAW arrays (`PP_AEWFC.*`, `PP_PSWFC.*`, `PP_AE_RHO_ATC`) when `is_paw == true`.

---

## 3. Radial Primitives & Real-Harmonic Gaunt Algebra ($L \le 6$)

To support $l_{\max} \le 3$ projectors ($s, p, d, f$), augmentation charges require $0 \le L \le 2 l_{\max} \le 6$:

1. **Spherical Bessel functions $j_L(x)$ and derivatives $j_L'(x)$ for $L \le 6$**:
   - For $x < L + 4$ (or $x \le 10^{-6}$): use the unconditionally convergent alternating power series
     $$j_L(x) = \frac{x^L}{(2L+1)!!} \sum_{k=0}^{K} \frac{(-x^2/2)^k}{k!\,(2L+3)(2L+5)\cdots(2L+2k+1)}$$
     (or Miller's downward recurrence from $L_{\mathrm{start}} = L + 24$ normalized by $j_0(x) = \sin(x)/x$).
   - For $x \ge L + 4$: upward recurrence is well-conditioned and exact to $< 10^{-14}$.
   - Derivative identity for stress (S4): $j_L'(x) = \frac{L}{x} j_L(x) - j_{L+1}(x)$ (using series at $x \to 0$), requiring $j_7(x)$ as well (`MAX_BESSEL_L = 7`).
   - Verified against `mpmath` / exact closed-form formulas to `< 1e-14` over $x \in [0, 200]$ and $L \in 0..=7$.
2. **Real spherical harmonics $Y_{LM}(\hat{\mathbf{q}})$ and gradients $\nabla_{\mathbf{q}} Y_{LM}$ for $L \le 6$**:
   - Expose and verify the arbitrary-$l$ solid-harmonic polynomial basis (`stress.rs::harmonic`) in `dft-upf::radial` (using the identical Condon–Shortley / real-combination phase of `docs/physics-conventions.md` and ADR 0059), cross-tested bit-for-bit (or `< 1e-15`) against existing `real_spherical_harmonic` for $l \le 3$ and against analytic Legendre formulas for $L = 4, 5, 6$.
3. **Real-harmonic Gaunt coefficients $G(l_1 m_1, l_2 m_2; L M)$**:
   - Defined as $G(l_1 m_1, l_2 m_2; L M) = \int_{S^2} Y_{l_1 m_1}(\hat{\mathbf{r}}) Y_{l_2 m_2}(\hat{\mathbf{r}}) Y_{LM}(\hat{\mathbf{r}})\,d\Omega$ using BAANDI's exact real spherical harmonics.
   - Computed deterministically at startup (or cached in `OnceLock` sparse table for $l_1, l_2 \le 3$, $L \le 6$) via exact Gauss–Legendre × trapezoidal product quadrature of degree $\ge 4 l_{\max} + 2 = 14$ (exact to machine precision for polynomial products of degree $\le 12$!).
   - Selection rules enforced: $G = 0$ unless $|l_1 - l_2| \le L \le l_1 + l_2$ and $l_1 + l_2 + L$ is even; entries with $|G| < 10^{-14}$ pruned to exact zero.
   - Verified by independent Python Wigner-$3j$ complex-to-real transformation oracle to `< 1e-14` for all $(l_1 m_1, l_2 m_2, L M)$ with $l_1, l_2 \le 3, L \le 6$.
4. **Augmentation radial transform $Q_{ij}^{I,L}(q)$ and slope $d Q_{ij}^{I,L}/dq$**:
   $$Q_{ij}^{I,L}(q) = 4\pi \int_0^{r_{\max}} Q_{ij}^{I,L}(r)\, j_L(q r)\, dr, \qquad \frac{d Q_{ij}^{I,L}}{dq}(q) = 4\pi \int_0^{r_{\max}} r\, Q_{ij}^{I,L}(r)\, j_L'(q r)\, dr$$
   Notice there is **no extra $r^2$ factor** because UPF $Q_{ij}^{I,L}(r)$ already contains $r^2$! Evaluated using `RadialTransformTable` (with parity $Q^L(-q) = (-1)^L Q^L(q)$ at $q = 0$) or direct shell-cached quadrature matching BAANDI's `RadialEvenRule`.
   - At $q = 0$: $Q_{ij}^{I,L=0}(0) = 4\pi q_{ij}^I$ and $Q_{ij}^{I,L>0}(0) = 0$.
   - The reciprocal-space augmentation charge for atom $I$ at $\boldsymbol{\tau}_I$ is
     $$Q_{ij}^I(\mathbf{G}) = \frac{1}{\Omega}\, e^{-i \mathbf{G}\cdot\boldsymbol{\tau}_I} \sum_{L,M} (-i)^L\, G(l_i m_i, l_j m_j; L M)\, Q_{ij}^{I,L}(|\mathbf{G}|)\, Y_{LM}(\hat{\mathbf{G}})$$
     so that $Q_{ij}^I(\mathbf{G} = \mathbf{0}) = \frac{1}{\Omega} \frac{1}{\sqrt{4\pi}} (4\pi q_{ij}^I) \frac{1}{\sqrt{4\pi}} = \frac{q_{ij}^I}{\Omega}$, matching BAANDI's Fourier convention $n(\mathbf{r}) = \sum_{\mathbf{G}} n(\mathbf{G}) e^{i\mathbf{G}\cdot\mathbf{r}}$ where $n(\mathbf{0}) = N_e / \Omega$!

---

## 4. Dense / Smooth Dual-Grid Policy & Memory Budget

### 4.1 Cutoff & Grid Rules (`ADR 0033` Compliant)

- Wavefunction cutoff: $E_{\mathrm{cut,wfc}}$ (`[basis] ecutwfc_ry`, converted to Hartree internally).
- Smooth density cutoff: $E_{\mathrm{cut,smooth}} = 4\, E_{\mathrm{cut,wfc}}$ (exact minimal sphere containing all $\mathbf{G}_1 - \mathbf{G}_2$ pairs of wavefunction vectors).
- Dense density cutoff: $E_{\mathrm{cut,\rho}}$ (`[basis] ecutrho_ry` / `ScfOptions::density_cutoff_hartree`).
  - Must satisfy $E_{\mathrm{cut,\rho}} \ge 4\, E_{\mathrm{cut,wfc}}$ (else preflight rejects with `InvalidInput("basis.ecutrho_ry must be >= 4 * basis.ecutwfc_ry")`).
  - Owner decision 2026-12-01 (ADR 0067 Q1, consistency across classes): one key `ecutrho_ry`, same meaning and same default for NC, USPP and PAW: absent means $E_{\mathrm{cut,\rho}} = 4\, E_{\mathrm{cut,wfc}}$ (NC runs bit-identical). For USPP/PAW, `baandi validate` emits a finding when `ecutrho_ry < 8.0 * ecutwfc_ry` (typical USPP/PAW values are $8\text{–}12\times E_{\mathrm{cut,wfc}}$), and the accuracy protocols (intent-to-input block I3) set the value per pseudopotential class. No class-specific requirement or hidden class-specific default.
- Grid dimensions:
  - `grid` (dense): `FftGridSpec::new(&wfc_basis, &dense_basis, options.grid_override)` (2/3/5-smooth automatic or explicit `[basis] fft_grid`).
  - `smooth_grid` (smooth): when $E_{\mathrm{cut,\rho}} == 4\, E_{\mathrm{cut,wfc}}$ and `smooth_fft_grid` is absent, **alias `smooth_grid == grid`** (zero transfer overhead, exact NC identity). Otherwise `FftGridSpec::new(&wfc_basis, &smooth_basis, options.smooth_grid_override)` with `smooth_dims[a] <= dense_dims[a]`.

### 4.2 Fourier Transfer (`GridTransfer`, ADR 0033) & Exact Adjointness

Let $\mathcal{B}_s$ be the smooth density sphere ($4 E_{\mathrm{cut,wfc}}$) and $\mathcal{B}_d \supseteq \mathcal{B}_s$ be the dense density sphere ($E_{\mathrm{cut,\rho}}$):
1. **Density prolongation** ($\tilde{n}_s \mapsto \tilde{n}_d$): transform $\tilde{n}_s(\mathbf{r}_s)$ to $\tilde{n}_s(\mathbf{G})$ on `smooth_grid`, scatter $\mathbf{G} \in \mathcal{B}_s$ into the dense $\mathbf{G}$-array (zeros outside $\mathcal{B}_s$), add $n_{\mathrm{aug}}(\mathbf{G})$ for all $\mathbf{G} \in \mathcal{B}_d$, then inverse-FFT on `dense_grid` to obtain total $n(\mathbf{r}_d)$.
   - Exact charge conservation: $\tilde{n}_d(\mathbf{0}) = \tilde{n}_s(\mathbf{0})$, so $\int_{\Omega} \tilde{n}_d = \int_{\Omega} \tilde{n}_s$ identically, and $\int_{\Omega} n = \int_{\Omega} \tilde{n}_s + \sum_{I,ij} q_{ij}^I \rho_{ij}^I = N_e$.
2. **Potential restriction** ($V_{\mathrm{eff},d} \mapsto V_{\mathrm{eff},s}$): transform $V_{\mathrm{eff},d}(\mathbf{r}_d)$ to $V_{\mathrm{eff},d}(\mathbf{G})$ on `dense_grid`, gather $\mathbf{G} \in \mathcal{B}_s$ into `smooth_grid` (zeroing Nyquist modes on even axes if `smooth_dims[a] < dense_dims[a]` to preserve reality), and inverse-FFT to real space $V_{\mathrm{eff},s}(\mathbf{r}_s)$ for $H|\psi\rangle$.
3. **Exact discrete adjoint identity (ADR 0033)**: under BAANDI's normalization `to_reciprocal = (1/N) sum exp(-i G.r)` and `to_real = sum exp(+i G.r)`,
   $$\frac{\Omega}{N_d} \sum_{\mathbf{r}_d} \tilde{n}_d(\mathbf{r}_d) V_{\mathrm{eff},d}(\mathbf{r}_d) = \Omega \sum_{\mathbf{G} \in \mathcal{B}_s} \tilde{n}_s^*(\mathbf{G}) V_{\mathrm{eff},d}(\mathbf{G}) = \frac{\Omega}{N_s} \sum_{\mathbf{r}_s} \tilde{n}_s(\mathbf{r}_s) V_{\mathrm{eff},s}(\mathbf{r}_s)$$
   holds to floating-point roundoff ($< 10^{-14}$), guaranteeing exact variational consistency between $\langle \psi | V_{\mathrm{eff},s} | \psi \rangle$ and $\int \tilde{n}_d V_{\mathrm{eff},d}$!

### 4.3 MPI Distribution & Memory Budget

- **Single-rank / threads**: `smooth_grid` and `dense_grid` each have their own `FftPlan3d` in `WorkerWorkspace`; memory overhead is one dense grid (`8 * N_d` bytes per real field) vs smooth grid (`8 * N_s` bytes). For typical `ecutrho = 8 * ecutwfc`, $N_d / N_s \approx 2.83$, so keeping $H|\psi\rangle$ band FFTs on `smooth_grid` cuts band-FFT scratch and runtime by $\approx 2.8\times$ compared to running wavefunctions on the dense grid.
- **MPI G-distribution (`DistributedPairFft`)**: `StartFields` owns `dense_fft` on `dense_grid` (`DensityPlan::with_fft(ecutrho_ha, 4.0 * ecutwfc_ha, ...)`), while `DistributedGeneralizedComplexHamiltonian` owns `smooth_fft` on `smooth_grid`. Because `smooth_fft` and `dense_fft` may partition G-sticks differently across ranks, the smooth-to-dense transfer in G-space exchanges only the smooth-sphere G-vector slice once per SCF map (a single `alltoallv` over $|\mathcal{B}_s|$ complex numbers — negligible compared to band FFTs) via a precomputed `SmoothDenseGMap` index table built once at setup!
- **Diagnostic single-grid mode**: `BAANDI_USPP_SINGLE_GRID=on` sets `smooth_grid = dense_grid` (zero transfer, exact same grid for wavefunctions and density), providing an immediate A/B oracle in S2 tests to verify dual-grid transfer error $< 10^{-12}$ Ha.

---

## 5. Overlap Operator $S$ and Positive-Definiteness Contract

### 5.1 Operator Definition

For Bloch wavevector $\mathbf{k}$ with projector matrix $P(\mathbf{k}) \in \mathbb{C}^{N_{\mathrm{pw}} \times N_{\mathrm{proj}}}$ (columns $|\beta_i^I(\mathbf{k})\rangle$ in atom-then-channel order) and block-diagonal real symmetric overlap matrix $Q = \operatorname{blkdiag}(q^1, \dots, q^{N_{\mathrm{at}}}) \in \mathbb{R}^{N_{\mathrm{proj}} \times N_{\mathrm{proj}}}$:

$$S(\mathbf{k}) = I_{N_{\mathrm{pw}}} + P(\mathbf{k})\, Q\, P(\mathbf{k})^\dagger.$$

- Action on a band block $X \in \mathbb{C}^{N_{\mathrm{pw}} \times m}$:
  1. $B = P(\mathbf{k})^\dagger X$ (one `Z^H X` GEMM + `tree_sum` across G-communicator when MPI-distributed — **shared with $V_{\mathrm{nl}} X$!**);
  2. $S X = X + P(\mathbf{k}) (Q B)$ (zero FFTs!).
- Diagonal of $S(\mathbf{k})$ for Davidson preconditioning:
  $$s_{\mathrm{diag}}(\mathbf{G}) = 1 + \sum_{I=1}^{N_{\mathrm{at}}} \sum_{i,j \in I} q_{ij}^I\, \beta_i^{I*}(\mathbf{k}+\mathbf{G})\, \beta_j^I(\mathbf{k}+\mathbf{G}) \in \mathbb{R}$$
  (precomputed once per geometry per $\mathbf{k}$, cost $O(N_{\mathrm{pw}} \sum_I n_I^2)$).

### 5.2 Exact Positive-Definiteness Condition & Runtime Check (Lean `L1`)

Because $S(\mathbf{k}) = I + P Q P^\dagger$ is a finite-rank perturbation of $I$ of rank $\le N_{\mathrm{proj}}$, its non-unit eigenvalues coincide exactly with the eigenvalues of the tiny $N_{\mathrm{proj}} \times N_{\mathrm{proj}}$ matrix $I + G_B^{1/2} Q G_B^{1/2}$ where $G_B(\mathbf{k}) = P(\mathbf{k})^\dagger P(\mathbf{k}) \succeq 0$ is the projector Gram matrix!

**Exact characterization (Lean `L1`)**:
- Every vector $x \in \ker(P^\dagger)$ satisfies $S x = x$ ($\langle x, S x \rangle = \|x\|^2 > 0$).
- On $\operatorname{range}(P)$, let $G_B = U \Sigma U^\dagger$ ($\Sigma \succ 0$ on kept projector subspace of rank $r \le N_{\mathrm{proj}}$). Then
  $$S(\mathbf{k}) \succ 0 \iff M_S(\mathbf{k}) := I_r + \Sigma^{1/2} U^\dagger Q U \Sigma^{1/2} \succ 0,$$
  and $\lambda_{\min}(S(\mathbf{k})) = \min\bigl(1,\; \lambda_{\min}(M_S(\mathbf{k}))\bigr)$.
- Sufficient norm bound when $Q$ has negative eigenvalues: if $\|G_B\|_2 \cdot \max(0, -\lambda_{\min}(Q)) < 1$, then $S(\mathbf{k}) \succ 0$ immediately; the exact $M_S(\mathbf{k})$ EVD/Cholesky check handles even cases where $\|G_B\|_2 |\lambda_{\min}(Q)| \ge 1$ while $S$ remains SPD!
- **Runtime enforcement**: At setup for every $\mathbf{k}$-point, form $G_B(\mathbf{k}) = P(\mathbf{k})^\dagger P(\mathbf{k})$ (small $N_{\mathrm{proj}} \times N_{\mathrm{proj}}$ Hermitian matrix, replicated across G-ranks via `tree_sum`), compute $\lambda_{\min}(S(\mathbf{k})) = \min(1, \lambda_{\min}(M_S(\mathbf{k})))$ using `faer`, record `min_overlap_eigenvalue` in telemetry, and fail closed with `ScfError::NonPositiveOverlap` whenever $\lambda_{\min}(S(\mathbf{k})) \le \tau_S = 10^{-8}$.

---

## 6. Generalized Eigenproblem $H c = \varepsilon S c$ in Reference Solvers

### 6.1 Typed Solver Seams (Bit-Identical NC Preservation)

In `crates/dft-solvers/src/`:
- Leave `DistributedRealOperator`, `DistributedComplexOperator`, `ref_davidson::solve*`, and `ref_davidson_complex::solve*` **completely unmodified**.
- Add sibling generalized traits in `dft-solvers`:
  - `DistributedGeneralizedComplexOperator` (stage S2):
    - `global_len(&self) -> usize`, `local_rows(&self) -> usize`, `worker_pool(&self) -> Option<&WorkerPool>`
    - `apply_h_and_s_block<K: Collective>(&mut self, comm: &K, x: &ComplexMatrix, hx: &mut ComplexMatrix, sx: &mut ComplexMatrix) -> Result<(), SolverError>` (computes $B = P^\dagger X$ once, applies $H X = T X + V_{\mathrm{loc}} X + P (D^{\mathrm{eff}} B)$ and $S X = X + P (Q B)$)
    - `apply_s_block<K: Collective>(&mut self, comm: &K, x: &ComplexMatrix, sx: &mut ComplexMatrix) -> Result<(), SolverError>` (zero FFTs; used during start/repair)
  - `DistributedGeneralizedRealOperator` (stage S6 if Gamma-real USPP fast path is added; see Open Question 3).
- Add dedicated generalized solver module `crates/dft-solvers/src/ref_davidson_generalized.rs` (complex-k in S2) reusing `ComplexOverlapFactor`, `Agreement`, and accounting structs.

### 6.2 Exact $S$-Metric Davidson Algorithm (Lean `L2`)

Maintain basis triplets $(V, H V, S V)$ and Ritz triplets $(X, H X, S X)$ with $X^\dagger (S X) = I_{N_b}$:
1. **Initial basis**: apply `apply_h_and_s_block(V_0 -> HV_0, SV_0)`. Form $S_r = V^\dagger (S V)$ and $H_r = V^\dagger (H V)$ via `Products::border` + `tree_sum`.
2. **Reduced generalized eigenproblem (Lean `L2`)**: factor $S_r = L L^\dagger$ (`ComplexOverlapFactor::factor` / `extend`), let $T = L^{-1}$, form $A = T H_r T^\dagger$, solve Hermitian EVD $A y = \theta y$, recover $c = T^\dagger y$. By construction $c^\dagger S_r c = y^\dagger y = I$, so $X = V c$ satisfies $X^\dagger S X = I$ identically, and $(X, \theta)$ is the exact Rayleigh–Ritz pair of $(H, S)$ on $\operatorname{span}(V)$.
3. **Residuals & convergence**: compute $H X = (H V) c$, $S X = (S V) c$, and band residuals $r_b = (H X)_b - \theta_b (S X)_b$, with residual norm $\|r_b\|_2$ checked against the identical BAANDI band threshold schedule (`band_threshold(ethr, occupied)`).
4. **Preconditioning**: for each unconverged band $b$, compute preconditioned correction
   $$e_b(\mathbf{G}) = \frac{r_b(\mathbf{G})}{d\bigl(h_{\mathrm{diag}}(\mathbf{G}) - \theta_b\, s_{\mathrm{diag}}(\mathbf{G})\bigr)}$$
   using BAANDI's smooth `sqrt_denominator` / TPA denominator on the generalized diagonal shift $h_{\mathrm{diag}}(\mathbf{G}) - \theta_b s_{\mathrm{diag}}(\mathbf{G})$ (where $h_{\mathrm{diag}}(\mathbf{G}) = \frac{1}{2}|\mathbf{k}+\mathbf{G}|^2 + \bar{V}_{\mathrm{eff}} + \sum_{I,ij} D_{ij}^{\mathrm{eff},I} \beta_i^{I*}(\mathbf{G})\beta_j^I(\mathbf{G})$ is refreshed after each SCF update of $D^{\mathrm{eff}}$!).
5. **Subspace expansion**: apply `apply_h_and_s_block(E -> HE, SE)` on the active correction block $E$, border-extend $S_r$ with $V^\dagger (S E)$ and $E^\dagger (S E)$, and $H_r$ with $V^\dagger (H E)$ and $E^\dagger (H E)$.
6. **Contraction & `ideal_reset`**: rotate $(V, HV, SV) \leftarrow (X, HX, SX)$. In `ideal_reset`, `reset_norm_guard` MUST check $\max_b \bigl|\langle X_b | S | X_b \rangle - 1\bigr| \le 10^{-12}$ using `X` and `SX` (NOT Euclidean $\|X_b\|_2^2$!).
7. **Repair (`repair`)**:
   - Whiten all three matrices: $Q = V T^\dagger$, $H Q = (H V) T^\dagger$, $S Q = (S V) T^\dagger$, guaranteeing $Q^\dagger (S Q) = T S_r T^\dagger = I$.
   - Map Ritz coordinates via $C_{\mathrm{new}} = (S Q)^\dagger X$ (NOT $Q^\dagger X$, which fails when $S \ne I$ — matching the existing `T S C` convention of `ref_davidson/workspace.rs:598`).
   - Two-pass $S$-metric DGKS projection of $E$ against $Q$: $\Pi = (S Q)^\dagger E$, $E \leftarrow E - Q \Pi$, $S E \leftarrow S E - (S Q) \Pi$.
   - Two-pass $S$-metric column MGS within $E$: inner product $\langle e_a | S | e_j \rangle = (S e_a)^\dagger e_j$, $S$-norm $\|e_j\|_S = \sqrt{\operatorname{Re}(e_j^\dagger S e_j)}$, maintaining $S e_j$ linearly without extra `apply_s_block` calls! Drop columns with $\|e_j\|_S < \tau_{\mathrm{dep}}$ and refresh $H E$ only for surviving columns.
8. **Post-solve certification**: `Solution` returns `sx: Option<ComplexMatrix>` so `k_map` / `electronic_map` can certify $\max_{a,b} |\langle \psi_a | S | \psi_b \rangle - \delta_{ab}| \le 10^{-12}$ and residual norms $\|H\psi - \varepsilon S\psi\|_2$ without re-applying $S$.

### 6.3 MPI Layout, RMM, and Kept-HX

- **MPI G-distribution & k-pools**: Identical to NC `ref_davidson_complex`: rows of $V, HV, SV$ are distributed across the G-communicator (`local_rows`), `tree_sum_f64` reduces border Gram matrices and projector GEMMs $P^\dagger X$ in ascending rank order, and k-points are distributed across `KPool`.
- **RMM-DIIS (`REFSCF_RMM`)**: Disabled (fail closed in preflight/driver) for USPP/PAW in S2–S4; generalized RMM-DIIS deferred to S6.
- **`KeptHx`**: Bypassed on USPP/PAW in S2–S4 (reported as `disabled: uspp_paw`) because $D_{ij}^{\mathrm{eff}}$ changes every SCF step; S6 may add $\Delta D_{\mathrm{eff}}$-updated `KeptHx` + invariant `SX` caching.

### 6.4 Driver Routing

- Recommended (Open Question 3): in S2–S4, all USPP/PAW runs (including Gamma-only) route through the complex-k reference drivers (`refscf::k_driver` for fixed unpolarized in S2; `refscf::electronic` for Fermi–Dirac and collinear spin in S2/S3). `refscf::driver` (ORC real-Gamma) rejects USPP/PAW until S6 adds `DistributedGeneralizedRealOperator` (or routes Gamma directly to `k_driver` in `driver_select.rs`).

---

## 7. SCF Map, Augmented Density, Energy Ledger & PAW One-Centre Layer

### 7.1 USPP SCF Map (Stage S2)

At each SCF iteration with input total density $n_{\mathrm{in}}(\mathbf{r}_d)$ on the dense grid:
1. **Dense-grid fields**: compute $V_H[n_{\mathrm{in}}]$, $V_{\mathrm{xc}}[n_{\mathrm{in}} + n_{\mathrm{core}}]$, and $V_{\mathrm{eff},d} = V_{\mathrm{loc},d} + V_H + V_{\mathrm{xc}}$ on `dense_grid` (note: if `xc` encounters minor Fourier-ringing negative densities near vacuum/core, apply BAANDI's existing audited screening / `xc_floor` policy — never silent clamping without audit).
2. **Effective nonlocal coupling**: transform $V_{\mathrm{eff},d}(\mathbf{r}_d)$ to $V_{\mathrm{eff},d}(\mathbf{G})$ on `dense_grid` and compute for each atom $I$ and channel pair $(i, j)$:
   $$D_{ij}^{\mathrm{eff},I,s} = D_{ij}^{(0),I} + \Omega \sum_{\mathbf{G} \in \mathcal{B}_d} \operatorname{Re}\!\Bigl[V_{\mathrm{eff},d}^{s*}(\mathbf{G})\, Q_{ij}^I(\mathbf{G})\Bigr] \quad (+ D_{ij}^{\mathrm{PAW},I,s}\text{ in S3}).$$
   Restrict $V_{\mathrm{eff},d}(\mathbf{G})$ to `smooth_grid` $\to V_{\mathrm{eff},s}(\mathbf{r}_s)$ (§4.2). Install $(V_{\mathrm{eff},s}, D^{\mathrm{eff}})$ on the generalized operator and refresh $h_{\mathrm{diag}}$.
3. **Generalized eigensolve**: solve $H \psi_{n\mathbf{k}s} = \varepsilon_{n\mathbf{k}s} S \psi_{n\mathbf{k}s}$ with $\langle \psi_{m\mathbf{k}s} | S | \psi_{n\mathbf{k}s} \rangle = \delta_{mn}$ (§6.2).
4. **Occupations**: fixed or Fermi–Dirac exactly as in NC, using $\varepsilon_{n\mathbf{k}s}$.
5. **Augmentation occupancy (`becsum`) & augmented density**:
   - Accumulate per-atom, per-spin real symmetric $\rho_{ij}^{I,s}$:
     $$\rho_{ij}^{I,s} = \sum_{\mathbf{k}} w_{\mathbf{k}} \sum_{n} f_{n\mathbf{k}s} \operatorname{Re}\!\bigl( p_{i,n\mathbf{k}s}^{I*} \, p_{j,n\mathbf{k}s}^{I} \bigr), \qquad p_{i,n\mathbf{k}s}^{I} = \langle \beta_i^I(\mathbf{k}) | \psi_{n\mathbf{k}s} \rangle$$
     (or complex Hermitian before TR symmetrization; fixed band order, global $\mathbf{k}$-order, ascending-rank `tree_sum` across G-communicator and `KPool`!).
   - Build soft density $\tilde{n}_s(\mathbf{r}_s) = \sum_{\mathbf{k},n} w_{\mathbf{k}} f_{n\mathbf{k}s} |\tilde{\psi}_{n\mathbf{k}s}(\mathbf{r}_s)|^2 / \Omega$ on `smooth_grid`, Fourier-embed into $\mathcal{B}_d$, add
     $$n_{\mathrm{aug}}^s(\mathbf{G}) = \sum_{I=1}^{N_{\mathrm{at}}} \sum_{i,j \in I} \rho_{ij}^{I,s}\, Q_{ij}^I(\mathbf{G}), \qquad \mathbf{G} \in \mathcal{B}_d,$$
     and inverse-FFT to dense real space $n_{\mathrm{out}}^s(\mathbf{r}_d)$.
   - Verify charge conservation: $\bigl|\frac{\Omega}{N_d}\sum_{\mathbf{r}_d} n_{\mathrm{out}}(\mathbf{r}_d) - N_e\bigr| \le 10^{-11}$.
6. **Mixing**: pass total $n_{\mathrm{out}}(\mathbf{G})$ to BAANDI's existing `DensityPlan` + `Metric` + `Broyden` (already mixing smooth modes with Broyden+TF and dense high-$G$ modes linearly!).

### 7.2 USPP Energy Ledger & Exact Double Counting (Lean `L3`)

The USPP total energy functional is:
$$E_{\mathrm{USPP}} = \underbrace{\sum_{\mathbf{k},n,s} w_{\mathbf{k}} f_{n\mathbf{k}s} \langle \tilde{\psi}_{n\mathbf{k}s} | \hat{T} | \tilde{\psi}_{n\mathbf{k}s} \rangle}_{E_{\mathrm{kin}}} + \underbrace{\sum_{I,i,j,s} D_{ij}^{(0),I} \rho_{ij}^{I,s}}_{E_{\mathrm{nl}}^{(0)}} + \underbrace{\int V_{\mathrm{loc}} n_{\mathrm{out}}}_{E_{\mathrm{loc}}} + \underbrace{E_H[n_{\mathrm{out}}]}_{E_H} + \underbrace{E_{\mathrm{xc}}[n_{\mathrm{out}} + n_c]}_{E_{\mathrm{xc}}} + E_{\mathrm{Ewald}}.$$

Because the eigenvalue sum is
$$E_{\mathrm{band}} = \sum_{\mathbf{k},n,s} w_{\mathbf{k}} f_{n\mathbf{k}s} \varepsilon_{n\mathbf{k}s} = E_{\mathrm{kin}} + E_{\mathrm{nl}}^{(0)} + \sum_s \int V_{\mathrm{eff}}^s[n_{\mathrm{in}}]\, \tilde{n}_{\mathrm{out}}^s + \sum_{I,i,j,s} \rho_{ij}^{I,s} \int V_{\mathrm{eff}}^s[n_{\mathrm{in}}]\, Q_{ij}^I = E_{\mathrm{kin}} + E_{\mathrm{nl}}^{(0)} + \sum_s \int V_{\mathrm{eff}}^s[n_{\mathrm{in}}]\, n_{\mathrm{out}}^s,$$
subtracting the exact **total-density** double-counting integral $\sum_s \int (V_H[n_{\mathrm{in}}] + V_{\mathrm{xc}}^s[n_{\mathrm{in}} + n_c])\, n_{\mathrm{out}}^s$ yields:
- **Band form**: $E_{\mathrm{band\_form}} = E_{\mathrm{band}} - \sum_s \int (V_H[n_{\mathrm{in}}] + V_{\mathrm{xc}}^s[n_{\mathrm{in}} + n_c])\, n_{\mathrm{out}}^s + E_H[n_{\mathrm{out}}] + E_{\mathrm{xc}}[n_{\mathrm{out}} + n_c] + E_{\mathrm{Ewald}} = E_{\mathrm{USPP}}$ identically (when $n_{\mathrm{in}} = n_{\mathrm{out}}$; and for any $n_{\mathrm{in}}, n_{\mathrm{out}}$ the band form equals direct $E_{\mathrm{USPP}}$ up to $Q_H + Q_{\mathrm{xc}}$ Bregman remainders on $n_{\mathrm{out}} - n_{\mathrm{in}}$!).
- **Harris–Foulkes**: $E_{\mathrm{HF}} = E_{\mathrm{band}} - E_H[n_{\mathrm{in}}] + E_{\mathrm{xc}}[n_{\mathrm{in}} + n_c] - \sum_s \int V_{\mathrm{xc}}^s[n_{\mathrm{in}} + n_c]\, n_{\mathrm{in}}^s + E_{\mathrm{Ewald}}$; then $E_{\mathrm{USPP}} - E_{\mathrm{HF}} = Q_H[n_{\mathrm{out}}, n_{\mathrm{in}}] + Q_{\mathrm{xc}}[n_{\mathrm{out}}, n_{\mathrm{in}}] + \delta_{\mathrm{eig}}$, preserving BAANDI's exact Bregman audit with **zero double counting** (Lean `L3`)!

### 7.3 PAW One-Centre Layer (Stage S3, Lean `L4`)

In PAW (Blöchl 1994; Kresse & Joubert 1999), the all-electron density is reconstructed inside each atomic augmentation sphere $\Omega_I$ as $n = \tilde{n} + \hat{n} + \sum_I (n_1^I - \tilde{n}_1^I - \hat{n}^I)$, where the compensation charge $\hat{n}^I(\mathbf{r}) = \sum_{i,j,s} \rho_{ij}^{I,s} Q_{ij}^I(\mathbf{r})$ is identical to the USPP augmentation density on the plane-wave dense grid! Therefore:
$$E_{\mathrm{PAW}} = E_{\mathrm{USPP}}[\tilde{\psi}, \tilde{n} + \hat{n}] + \sum_{I=1}^{N_{\mathrm{at}}} \Bigl( E_1^I[\rho^I] - \tilde{E}_1^I[\rho^I] \Bigr) + \sum_{I=1}^{N_{\mathrm{at}}} E_{\mathrm{core}}^I.$$

Inside each atom $I$'s sphere ($r \in [0, r_{\mathrm{aug}}^I]$ on the native UPF `RadialMesh`, angular integration on an embedded Lebedev grid $\{(\hat{\mathbf{u}}_q, w_q)\}_{q=1}^{N_{\mathrm{ang}}}$ with default $N_{\mathrm{ang}} = 194$, exact to degree 23, switchable via `BAANDI_PAW_LEBEDEV` to 110 / 194 / 302):

1. **One-centre radial×angular densities** (per spin channel $s$):
   $$n_1^{I,s}(r, \hat{\mathbf{u}}) = \frac{1}{2} n_{c,1}^I(r) + \sum_{i,j \in I} \rho_{ij}^{I,s}\, \frac{\phi_i^{\mathrm{AE}}(r)\phi_j^{\mathrm{AE}}(r)}{r^2}\, Y_{l_i m_i}(\hat{\mathbf{u}}) Y_{l_j m_j}(\hat{\mathbf{u}}),$$
   $$\tilde{n}_1^{I,s}(r, \hat{\mathbf{u}}) = \frac{1}{2} \tilde{n}_{c,1}^I(r) + \sum_{i,j \in I} \rho_{ij}^{I,s} \left[ \frac{\tilde{\phi}_i^{\mathrm{PS}}(r)\tilde{\phi}_j^{\mathrm{PS}}(r)}{r^2}\, Y_{l_i m_i}(\hat{\mathbf{u}}) Y_{l_j m_j}(\hat{\mathbf{u}}) + \sum_{L,M} G(l_i m_i, l_j m_j; L M)\, \frac{Q_{ij}^{I,L}(r)}{r^2}\, Y_{LM}(\hat{\mathbf{u}}) \right]$$
   (for unpolarized: sum over spins, full core $n_{c,1}^I$, $\tilde{n}_{c,1}^I$).
2. **One-centre Hartree energy & potential** (exact multipole radial integrals — no 3D angular quadrature needed!):
   For each angular channel $(L, M)$, form total valence radial multipole moments $n_{1,LM}^I(r) = \sum_{ij} \rho_{ij}^I G(ij; LM) \phi_i^{\mathrm{AE}}\phi_j^{\mathrm{AE}}$ and $\tilde{n}_{1,LM}^I(r) = \sum_{ij} \rho_{ij}^I G(ij; LM) (\tilde{\phi}_i^{\mathrm{PS}}\tilde{\phi}_j^{\mathrm{PS}} + Q_{ij}^{I,L})$ (with $r^2$-weighting already built in). Solve the 1D radial Poisson equation for each $L$:
   $$v_{H,LM}(r) = \frac{4\pi}{2L + 1} \left[ \frac{1}{r^{L+1}} \int_0^r r'^L n_{LM}(r')\,dr' + r^L \int_r^{r_{\mathrm{aug}}} \frac{n_{LM}(r')}{r'^{L+1}}\,dr' \right]$$
   via cumulative Simpson integration on `RadialMesh`, giving $E_H^1 - \tilde{E}_H^1 = \frac{1}{2} \sum_{L,M} \int_0^{r_{\mathrm{aug}}} \bigl[n_{1,LM} v_{H,LM}^1 - \tilde{n}_{1,LM} \tilde{v}_{H,LM}^1\bigr]\,dr$ and exact derivative $D_{ij}^{H,I} = \sum_{L,M} G(ij; LM) \int_0^{r_{\mathrm{aug}}} \bigl[\phi_i^{\mathrm{AE}}\phi_j^{\mathrm{AE}} v_{H,LM}^1 - (\tilde{\phi}_i^{\mathrm{PS}}\tilde{\phi}_j^{\mathrm{PS}} + Q_{ij}^{I,L}) \tilde{v}_{H,LM}^1\bigr]\,dr$. (The static nuclear/core-valence one-centre terms live in UPF `PP_DIJ` per UPF v2 PAW convention; S1/S3 explicitly verify the exact UPF `PP_DIJ` definition against the QE/ABINIT PAW oracle!)
3. **One-centre XC energy & potential (LDA and PBE)**:
   - Evaluate $n_1^{I,s}(r_p, \hat{\mathbf{u}}_q)$ and $\tilde{n}_1^{I,s}(r_p, \hat{\mathbf{u}}_q)$ on all `(ir, iq)` points.
   - For PBE, compute the spherical gradient vector in local orthonormal spherical coordinates $(\hat{\mathbf{r}}, \hat{\boldsymbol{\theta}}, \hat{\boldsymbol{\phi}})$:
     - radial derivative $\partial_r n$ by high-order finite difference on the logarithmic `RadialMesh` (`dr = rab * di`),
     - angular gradient $\frac{1}{r} \nabla_\Omega Y_{LM}(\hat{\mathbf{u}}_q)$ analytically from exact spherical harmonic derivatives (zero angular finite differences!), giving $|\nabla n|^2 = (\partial_r n)^2 + |\frac{1}{r}\nabla_\Omega n|^2$.
   - Pass flat slices into BAANDI's existing `xc::lda_pz`, `pbe_pw92`, or `xcx::Functional::eval` (`Spin::Unpolarized` / `Spin::Polarized`).
   - Integrate $E_{\mathrm{xc}}^1 - \tilde{E}_{\mathrm{xc}}^1 = 4\pi \sum_q w_q \int_0^{r_{\mathrm{aug}}} r^2 \bigl[n_1 \varepsilon_{\mathrm{xc}}(n_1, \nabla n_1) - \tilde{n}_1 \varepsilon_{\mathrm{xc}}(\tilde{n}_1, \nabla \tilde{n}_1)\bigr]\,dr$.
   - Project the exact variational derivative $D_{ij}^{\mathrm{xc},I,s} = \frac{\partial (E_{\mathrm{xc}}^1 - \tilde{E}_{\mathrm{xc}}^1)}{\partial \rho_{ij}^{I,s}}$ directly (avoiding $\nabla\cdot(\partial E_{\mathrm{xc}}/\partial \nabla n)$ second derivatives by using the exact integration-by-parts / chain-rule identity $\int \bigl[v_\rho \frac{\partial n}{\partial \rho_{ij}} + 2 v_\sigma \nabla n \cdot \nabla \frac{\partial n}{\partial \rho_{ij}}\bigr]\,d^3r$, where $\nabla \frac{\partial n}{\partial \rho_{ij}}$ is already known analytically on the `(ir, iq)` grid!).
4. **PAW Energy Ledger & Double Counting (Lean `L4`)**:
   - Add `EnergyAudit.paw: Option<PawEnergyLedger>` (`one_center_hartree_ha`, `one_center_xc_ha`, `core_energy_ha`, `one_center_total_ha`, `double_counting_ha = sum_{I,ij,s} D_{ij}^{PAW,I,s} rho_{ij}^{I,s}`, `bregman_remainder_ha`).
   - Because the eigenvalue sum $E_{\mathrm{band}}$ already includes $+\sum_{I,ij,s} D_{ij}^{\mathrm{PAW},I,s}[\rho_{\mathrm{in}}]\, \rho_{\mathrm{out},ij}^{I,s}$:
     - In `band_form`: subtract $\sum_{I,ij,s} D_{ij}^{\mathrm{PAW},I,s}[\rho_{\mathrm{in}}]\, \rho_{\mathrm{out},ij}^{I,s}$ and add $\Delta E_{\mathrm{PAW}}[\rho_{\mathrm{out}}] + E_{\mathrm{core}}$.
     - In `harris_foulkes`: $E_{\mathrm{HF,PAW}} = E_{\mathrm{HF,USPP}} + \Delta E_{\mathrm{PAW}}[\rho_{\mathrm{in}}] - \sum_{I,ij,s} D_{ij}^{\mathrm{PAW},I,s}[\rho_{\mathrm{in}}]\, \rho_{\mathrm{in},ij}^{I,s} + E_{\mathrm{core}}$. Combining the $+\sum D^{\mathrm{PAW}}[\rho_{\mathrm{in}}]\rho_{\mathrm{out}}$ already inside $E_{\mathrm{band}}$ with $-\sum D^{\mathrm{PAW}}[\rho_{\mathrm{in}}]\rho_{\mathrm{in}}$ gives the exact first-order expansion $\Delta E_{\mathrm{PAW}}[\rho_{\mathrm{in}}] + \sum_{I,ij,s} D_{ij}^{\mathrm{PAW},I,s}[\rho_{\mathrm{in}}](\rho_{\mathrm{out},ij}^{I,s} - \rho_{\mathrm{in},ij}^{I,s}) + E_{\mathrm{core}}$, cancelling identically at $\rho_{\mathrm{out}} = \rho_{\mathrm{in}}$ with zero double counting.
   - Their difference $E_{\mathrm{PAW}} - E_{\mathrm{HF,PAW}}$ has PAW part $Q_{\mathrm{PAW}}[\rho_{\mathrm{out}}, \rho_{\mathrm{in}}] = \Delta E_{\mathrm{PAW}}[\rho_{\mathrm{out}}] - \Delta E_{\mathrm{PAW}}[\rho_{\mathrm{in}}] - \sum_{I,ij,s} D_{ij}^{\mathrm{PAW},I,s}[\rho_{\mathrm{in}}](\rho_{\mathrm{out},ij}^{I,s} - \rho_{\mathrm{in},ij}^{I,s}) = O(\|\Delta \rho^I\|_F^2)$, which enters `functional_difference_bound` (Lean `L4`).

### 7.4 Symmetrization of $\rho_{ij}^{I,s}$ (Stage S3)

When crystal symmetry is active (`symmetry.mode != "off"`), $\rho_{ij}^{I,s}$ must be symmetrized BEFORE constructing $n_{\mathrm{aug}}(\mathbf{G})$ and BEFORE evaluating nonlinear PAW one-centre energies:
$$\rho_{ij,\mathrm{sym}}^{J,s} = \frac{1}{|G|} \sum_{\mathcal{S} \in G} \sum_{i', j' \in \mathcal{S}^{-1}(J)} \Bigl[D^{(l_i)}(R_{\mathcal{S}})\Bigr]_{m_i m_{i'}}\, \rho_{i' j'}^{\mathcal{S}^{-1}(J), s}\, \Bigl[D^{(l_j)}(R_{\mathcal{S}})\Bigr]_{m_j m_{j'}}$$
(matching the real-harmonic rotation matrices $D^{(l)}(R_c)$ of ADR 0066 §4.4, with TR symmetrization $\rho \leftarrow \operatorname{Re}\rho$ after the group average; spin swaps remain disabled per ADR 0050). Pinned by the full-mesh vs reduced-mesh symmetry gate ($\Delta E \le 10^{-10}$ Ha, $\max|\rho_{\mathrm{full}} - \rho_{\mathrm{sym}}| \le 10^{-9}$).

### 7.5 PAW Mixing of $(n(\mathbf{G}), \rho_{ij}^I)$ (Stage S3)

- For **USPP**: $D_{ij}^{\mathrm{eff},I}$ is a pure functional of $n_{\mathrm{in}}(\mathbf{r}_d)$, so mixing total $n(\mathbf{G})$ alone is exact and closed.
- For **PAW**: $D_{ij}^{\mathrm{PAW},I}$ depends explicitly on $\rho_{ij}^I$. Default to **joint Broyden mixing** of $(n(\mathbf{G}), \rho_{ij}^I)$ (ADR 0067 Open Question 4), adding the independent symmetric entries of $\rho_{ij}^{I,s}$ to the Broyden vector with a positive, scale-matched metric weight (replicated across ranks, counted once on rank 0, mirroring ADR 0066 §6.3), plus a `BAANDI_PAW_MIX_MODE=lagged` A/B switch and an explicit post-convergence verification check on both `dr2` and $\max_{I,s} \|\rho_{\mathrm{out}}^{I,s} - \rho_{\mathrm{in}}^{I,s}\|_F$ + $|\Delta E_{\mathrm{PAW}}|$.

---

## 8. Forces and Stress (Stage S4, Lean `L5`)

All signs follow ADR 0033: force $\mathbf{F}_I = -\partial Q / \partial \boldsymbol{\tau}_I$ (Ha/Bohr) and tensile-positive Cauchy stress $\sigma_{\alpha\beta} = \frac{1}{\Omega} \partial Q / \partial \eta_{\alpha\beta}$ ($\text{Ha/Bohr}^3$) for $A(\eta) = (I + \eta) A$ at fixed fractional coordinates.

### 8.1 Forces: Complete Term Decomposition

At a stationary point of $Q$ ($E$ for fixed occupations, $F = E - TS$ for Fermi–Dirac at fixed $\theta, N_e$), differentiating $Q$ subject to $\langle \psi_{n\mathbf{k}s} | S | \psi_{n\mathbf{k}s} \rangle = 1$ gives:
$$\mathbf{F}_I = \mathbf{F}_I^{\mathrm{Ewald}} + \mathbf{F}_I^{\mathrm{loc}}[n] + \mathbf{F}_I^{\mathrm{core}}[V_{\mathrm{xc}}] + \mathbf{F}_I^{\mathrm{nl+S}} + \mathbf{F}_I^{\mathrm{aug}},$$
where:
1. **Local & NLCC core terms**: BAANDI's existing `forces::local_or_core` evaluated on the dense grid with total $n(\mathbf{G})$ (including $n_{\mathrm{aug}}$) and dense $V_{\mathrm{xc}}(\mathbf{G})$.
2. **Generalized nonlocal + $\varepsilon$-weighted $S$-derivative term (Lean `L5`)**:
   $$\mathbf{F}_I^{\mathrm{nl+S}} = -2 \sum_{\mathbf{k},n,s} w_{\mathbf{k}} f_{n\mathbf{k}s} \sum_{i,j \in I} \Bigl(D_{ij}^{\mathrm{eff},I,s} - \varepsilon_{n\mathbf{k}s}\, q_{ij}^I\Bigr) \operatorname{Re}\!\left[ \left\langle \frac{\partial \beta_i^I(\mathbf{k})}{\partial \boldsymbol{\tau}_I} \,\middle|\, \psi_{n\mathbf{k}s} \right\rangle \langle \psi_{n\mathbf{k}s} | \beta_j^I(\mathbf{k}) \rangle \right].$$
   Here $\partial \beta_i^I(\mathbf{k}+\mathbf{G}) / \partial \boldsymbol{\tau}_I = -i(\mathbf{k}+\mathbf{G}) \beta_i^I(\mathbf{k}+\mathbf{G})$. Note that $D_{ij}^{\mathrm{eff},I,s}$ ALREADY includes $D_{ij}^{(0),I} + \int V_{\mathrm{eff}}^s Q_{ij}^I + D_{ij}^{\mathrm{PAW},I,s}$! Thus the $-\varepsilon_{n\mathbf{k}s} q_{ij}^I$ term is the exact Pulay force from the $\boldsymbol{\tau}_I$-dependence of the overlap constraint $\langle \psi | S | \psi \rangle = 1$.
3. **Augmentation force term**:
   $$\mathbf{F}_I^{\mathrm{aug}} = -\sum_{i,j \in I, s} \rho_{ij}^{I,s} \int_\Omega V_{\mathrm{eff}}^s(\mathbf{r})\, \frac{\partial Q_{ij}^I(\mathbf{r})}{\partial \boldsymbol{\tau}_I}\,d\mathbf{r} = -\Omega \sum_{\mathbf{G} \in \mathcal{B}_d} \mathbf{G} \sum_{i,j \in I, s} \rho_{ij}^{I,s} \operatorname{Im}\!\Bigl[V_{\mathrm{eff},d}^{s*}(\mathbf{G})\, Q_{ij}^I(\mathbf{G})\Bigr]$$
   (since $\partial Q_{ij}^I(\mathbf{G}) / \partial \boldsymbol{\tau}_I = -i\mathbf{G}\, Q_{ij}^I(\mathbf{G})$ and $\operatorname{Re}[V^*\,(-i\mathbf{G})\,Q] = +\mathbf{G}\operatorname{Im}[V^* Q]$, the force $\mathbf{F}_I^{\mathrm{aug}} = -\partial E_{\mathrm{aug}}/\partial\boldsymbol{\tau}_I$ carries the outer minus sign).
4. **PAW one-centre explicit force**: Because the atomic sphere $\Omega_I$, radial grid, and partial waves $(\phi_i^{\mathrm{AE}}, \tilde{\phi}_i^{\mathrm{PS}}, Q_{ij}^I)$ translate rigidly with atom $I$, $\left.\frac{\partial \Delta E_{\mathrm{PAW}}^I}{\partial \boldsymbol{\tau}_I}\right|_{\rho^I} = \mathbf{0}$ identically; the full PAW one-centre force enters strictly through $D_{ij}^{\mathrm{PAW},I,s}$ inside $\mathbf{F}_I^{\mathrm{nl+S}}$ (and through $V_{\mathrm{eff}}$ coupling to $\hat{Q}_{ij}^I$ inside $\mathbf{F}_I^{\mathrm{aug}}$).

### 8.2 Frozen-Miller Stress: Complete Term Decomposition

Under strain $A(\eta) = (I + \eta) A$ at fixed fractional coordinates ($\mathbf{G} \mapsto (I - \eta^\top)\mathbf{G}$, $\Omega \mapsto (1 + \operatorname{Tr}\eta)\Omega$, $\mathbf{G}\cdot\boldsymbol{\tau}_I$ invariant):
$$\sigma_{\alpha\beta} = \sigma_{\alpha\beta}^{\mathrm{kin}} + \sigma_{\alpha\beta}^{\mathrm{Ewald}} + \sigma_{\alpha\beta}^{\mathrm{H}}[n] + \sigma_{\alpha\beta}^{\mathrm{xc}}[n+n_c] + \sigma_{\alpha\beta}^{\mathrm{loc}}[n] + \sigma_{\alpha\beta}^{\mathrm{core}}[V_{\mathrm{xc}}] + \sigma_{\alpha\beta}^{\mathrm{nl+S}} + \sigma_{\alpha\beta}^{\mathrm{aug}},$$
where:
1. **Kinetic, Ewald, Hartree, XC, Local, Core**: BAANDI's existing kernels evaluated on total dense $n(\mathbf{G})$ and dense $V_{\mathrm{xc}}$.
2. **Generalized nonlocal + $\varepsilon$-weighted $S$-derivative stress**: identical to `stress::nonlocal_k_derivatives` (using `projector_transform_slope` and `harmonic` gradient, generalized to full symmetric `nc × nc` blocks without cross-$l$ rejection!) with per-band coupling $(D_{ij}^{\mathrm{eff},I,s} - \varepsilon_{n\mathbf{k}s} q_{ij}^I)$ in place of static $D_{ij}$, including the $-\delta_{\alpha\beta}$ normalization contribution from $\Omega^{-1/2}$ in $|\beta_i^I\rangle$.
3. **Augmentation stress**: differentiating $\Omega \sum_{\mathbf{G} \in \mathcal{B}_d} V_{\mathrm{eff},d}^{s*}(\mathbf{G}) n_{\mathrm{aug}}^s(\mathbf{G})$ at fixed $V_{\mathrm{eff}}(\mathbf{r})$ (keeping $\Omega \cdot \Omega^{-1} = 1$ cancellation exact! Note: $Q_{ij}^I(\mathbf{G})$ carries $\Omega^{-1}$, while $\int V_{\mathrm{eff}}(\mathbf{r}) Q_{ij}^I(\mathbf{r})\,d\mathbf{r} = \sum_{\mathbf{G}} \tilde{V}_{\mathrm{eff}}^*(\mathbf{G}) [\Omega Q_{ij}^I(\mathbf{G})]$ where $\tilde{V}_{\mathrm{eff}}(\mathbf{G}) = \frac{1}{N}\sum V_{\mathrm{eff}}(\mathbf{r}) e^{-i\mathbf{G}\cdot\mathbf{r}}$ is invariant under strain at fixed grid-point values $V_{\mathrm{eff}}(\mathbf{r})$ — check volume prefactor carefully against strain FD!):
   $$\sigma_{\alpha\beta}^{\mathrm{aug}} = -\frac{1}{\Omega} \sum_{I,i,j,s} \rho_{ij}^{I,s} \sum_{\mathbf{G} \in \mathcal{B}_d} \operatorname{Re}\!\left\{ V_{\mathrm{eff},d}^{s*}(\mathbf{G})\, e^{-i\mathbf{G}\cdot\boldsymbol{\tau}_I} \sum_{L,M} (-i)^L G(ij; LM) \left[ \frac{d Q_{ij}^{I,L}}{dG}\, \frac{G_\alpha G_\beta}{G}\, Y_{LM}(\hat{\mathbf{G}}) + Q_{ij}^{I,L}(G)\, G_\alpha \frac{\partial Y_{LM}}{\partial G_\beta}(\hat{\mathbf{G}}) \right] \right\}$$
   (with the $-\delta_{\alpha\beta}$ volume term tracked consistently with the $\int V_{\mathrm{eff}} n_{\mathrm{aug}}$ convention and pinned by term-isolated frozen-orbital strain FD to `<= 1e-8` relative!).
4. **PAW one-centre explicit stress**: $\left.\frac{\partial \Delta E_{\mathrm{PAW}}^I}{\partial \eta_{\alpha\beta}}\right|_{\rho^I} = 0$ identically because the atomic augmentation spheres do not deform with cell strain; all PAW stress contributions enter via $D_{ij}^{\mathrm{PAW},I,s}$ in $\sigma_{\alpha\beta}^{\mathrm{nl+S}}$ and via $\hat{Q}$ in $\sigma_{\alpha\beta}^{\mathrm{aug}}$.

### 8.3 Derivative Ledger & Fail-Closed Progression

Extend `forces::derivative_ledger` with three conditional entries emitted **only** when active (zero change to NC 8-entry ledger):
- `"uspp_overlap"` (active for USPP & PAW): `force_available = stress_available = false` in S1–S3, `true` in S4.
- `"uspp_augmentation"` (active for USPP & PAW): `force_available = stress_available = false` in S1–S3, `true` in S4.
- `"paw_one_center"` (active for PAW only): `force_available = stress_available = false` in S1–S3, `true` in S4.

---

## 9. Interaction with Existing BAANDI Features & Staging Matrix

Every unsupported feature combination fails closed at CLI preflight (`preflight.rs`) and engine entry (`refscf::api`) with a named error:

| Existing Feature | S1 (Reader) | S2 (USPP SCF) | S3 (PAW SCF) | S4 (Forces/Stress) | S5+ Ticket |
| --- | --- | --- | --- | --- | --- |
| Pure NC path (all features) | Bit-identical | Bit-identical | Bit-identical | Bit-identical | Bit-identical |
| Fixed & Fermi–Dirac (unpolarized, $\Gamma$/k) | Reject SCF | **Supported (USPP)** | **Supported (USPP+PAW)** | **Supported** | — |
| Collinear spin (fixed & free moment) | Reject | Reject | **Supported (USPP+PAW)** | **Supported** | — |
| Crystal symmetry & TR reduction | Reject | Reject (use `symmetry=off`) | **Supported** (Wigner-$D^l$ $\rho_{ij}^I$) | **Supported** | — |
| MPI G-dist & k-pools | N/A | **Supported** | **Supported** | **Supported** | S6 tuning |
| Forces, frozen-Miller stress, relax | Reject | Reject (ledger) | Reject (ledger) | **Supported** | — |
| `KeptHx` & `REFSCF_RMM` | Reject | Disabled / Reject | Disabled / Reject | Disabled / Reject | S6 speed |
| Checkpoints v2 (`checkpoint.rs`) | Reject | Reject | Reject | Reject | S5-CHECKPOINT (persist $\rho_{ij}^I$) |
| DFT+U (ADR 0066) | Reject | Reject | Reject | Reject | S5-DFTU ($p = \Phi_H^\dagger S \psi$, ADR 0066 §5.3) |
| Implicit Solvation (ADR 0061) & GC-DFT (ADR 0062) | Reject | Reject | Reject | Reject | S5-SOLV-GC (dense-grid $n_{\mathrm{aug}}$ cavity + $V_{\mathrm{solv}} Q_{ij}$) |
| QM/MM & DFT-CES(2) (ADR 0064) | Reject | Reject | Reject | Reject | S5-EMBED ($V_{\mathrm{ext}}$ enters $D^{\mathrm{eff}}$ via $\int V_{\mathrm{ext}} Q_{ij}$) |
| PW+AO Mixed-Basis (ADR 0065) | Reject | Reject | Reject | Reject | S5-MIXED (or remains NC-only) |
| D3 Dispersion | Reject | Reject | Reject | Reject | S5-D3 (geometry-only passthrough) |
| Bands / DOS / NSCF / RPA / cRPA (ADR 0063) | Reject | Reject | Reject | Reject | S5-POSTSCF & S5-CRPA (augmented pair densities $\tilde{\psi}_i^*\tilde{\psi}_j + \sum \langle\psi_i|\beta\rangle Q \langle\beta|\psi_j\rangle$) |
| `StrictOracle` / legacy `finite_run`/`spin_run` | Reject | Reject | Reject | Reject | Permanently NC-only |

---

## 10. Lean 4 Formal Verification (`formal/BaandiMath/BaandiMath/UsppPaw.lean`)

Audited via `bash scripts/check_lean.sh formal/BaandiMath` (`leanprover/lean4:v4.36.0`, zero `sorry`, zero custom axioms, `#print axioms ⊆ {propext, Classical.choice, Quot.sound}`). Formalizes the exact real/complex finite-dimensional algebra over `Matrix (Fin n) (Fin n) ℂ` and `HasDerivAt` calculus (not IEEE-754 `f64`).

### 10.1 Formal Items `L1`–`L5`

| ID | Stage | Exact Mathematical Statement | Physical / Algorithmic Consequence |
| --- | --- | --- | --- |
| **L1** | S2 | For $P \in \mathbb{C}^{N \times M}$, Hermitian $Q \in \mathbb{C}^{M \times M}$, $S = I_N + P Q P^\dagger$, and projector Gram matrix $G_B = P^\dagger P$: (a) $S$ is Hermitian; (b) if $I_M + G_B^{1/2} Q G_B^{1/2} \succ 0$ (or equivalently $\forall v \in \mathbb{C}^N\setminus\{0\}$, $\|v\|^2 + \langle P^\dagger v, Q P^\dagger v\rangle > 0$, implied by $\|G_B\|_2 \max(0, -\lambda_{\min}(Q)) < 1$), then $S$ is strictly positive definite ($\langle v, S v \rangle > 0$ for all $v \ne 0$). | Certifies the exact runtime SPD check on $S(\mathbf{k})$ using only $M \times M$ projector matrices ($M \ll N$). |
| **L2** | S2 | Let $H$ be Hermitian, $S$ Hermitian positive definite, $V \in \mathbb{C}^{N \times m}$ full-rank, $S_r = V^\dagger S V = L L^\dagger$ (invertible $L$, $T = L^{-1}$), $H_r = V^\dagger H V$, $A = T H_r T^\dagger$. Then $A$ is Hermitian, and $(c, \theta)$ solves $H_r c = \theta S_r c$ with $c^\dagger S_r c = I_k$ iff $y = L^\dagger c$ solves $A y = \theta y$ with $y^\dagger y = I_k$; moreover $X = V c$ satisfies $X^\dagger S X = I_k$ and $X^\dagger H X = \operatorname{diag}(\theta)$, and for any $S$-orthonormal basis $Q = V T^\dagger$, the $S$-orthogonal projection of $X$ onto $\operatorname{span}(Q)$ has coordinates $(S Q)^\dagger X$. | Proves the generalized `ref_davidson` reduced-problem, $S$-orthonormality, and repair-projection contracts. |
| **L3** | S2 | For $n[\psi] = \tilde{n}[\psi] + \sum_{I,ij} \rho_{ij}^I[\psi] Q_{ij}^I$ with $\rho_{ij}^I = \sum_n f_n \langle \psi_n | \beta_i^I \rangle \langle \beta_j^I | \psi_n \rangle$, static $V_{\mathrm{loc}}$, quadratic Hartree $E_H[n] = \frac{1}{2}\langle n, V_H[n]\rangle$, and differentiable $E_{\mathrm{xc}}[n]$: (a) the Gateaux derivative of $E_{\mathrm{USPP}}$ w.r.t. $\langle \psi_n |$ is $f_n \bigl(T + V_{\mathrm{eff}} + \sum_{I,ij} |\beta_i^I\rangle (D_{ij}^{(0),I} + \langle V_{\mathrm{eff}}, Q_{ij}^I\rangle)\langle \beta_j^I|\bigr)|\psi_n\rangle$; (b) band-form double counting cancels identically at fixed point ($E_{\mathrm{band\_form}} = E_{\mathrm{USPP}}$); (c) $E_{\mathrm{USPP}} - E_{\mathrm{HF}} = Q_H[n_{\mathrm{out}}, n_{\mathrm{in}}] + Q_{\mathrm{xc}}[n_{\mathrm{out}}, n_{\mathrm{in}}] + \delta_{\mathrm{eig}}$; (d) setting $Q_{ij}^I = 0$ reduces identically to NC. | Proves $D_{ij}^{\mathrm{eff}} = D_{ij}^{(0)} + \int V_{\mathrm{eff}} Q_{ij}$, zero double counting, Bregman audit exactness, and exact NC reduction. |
| **L4** | S3 | Extending `L3` with an atomic-sphere functional $\Delta E_{\mathrm{PAW}}(\rho) = \sum_I (E_1^I(\rho^I) - \tilde{E}_1^I(\rho^I))$ having derivative $D_{ij}^{\mathrm{PAW},I} = \partial \Delta E_{\mathrm{PAW}}^I / \partial \rho_{ij}^I$: (a) adding $D_{ij}^{\mathrm{PAW},I}$ to $D_{ij}^{\mathrm{eff},I}$ gives the exact Kohn–Sham stationarity condition; (b) subtracting $\sum_{I,ij} D_{ij}^{\mathrm{PAW},I}[\rho_{\mathrm{in}}] \rho_{\mathrm{out},ij}^I$ and adding $\Delta E_{\mathrm{PAW}}[\rho_{\mathrm{out}}] + E_{\mathrm{core}}$ cancels PAW double counting in `band_form` identically at $\rho_{\mathrm{out}} = \rho_{\mathrm{in}}$; (c) defining $E_{\mathrm{HF,PAW}} = E_{\mathrm{HF,USPP}} + \Delta E_{\mathrm{PAW}}[\rho_{\mathrm{in}}] - \sum_{I,ij} D_{ij}^{\mathrm{PAW},I}[\rho_{\mathrm{in}}] \rho_{\mathrm{in},ij}^I + E_{\mathrm{core}}$ cancels the $+\sum D^{\mathrm{PAW}}[\rho_{\mathrm{in}}]\rho_{\mathrm{out}}$ term inside $E_{\mathrm{band}}$ at $\rho_{\mathrm{out}} = \rho_{\mathrm{in}}$ and gives $E_{\mathrm{PAW}} - E_{\mathrm{HF,PAW}} = Q_H + Q_{\mathrm{xc}} + Q_{\mathrm{PAW}}[\rho_{\mathrm{out}}, \rho_{\mathrm{in}}] + \delta_{\mathrm{eig}}$; (d) when $E_1^I = \tilde{E}_1^I$ and $E_{\mathrm{core}} = 0$, $E_{\mathrm{PAW}} = E_{\mathrm{USPP}}$ identically. | Certifies PAW one-centre stationarity, zero double counting in both band-form and Harris–Foulkes, Bregman remainder, and USPP limiting reduction. |
| **L5** | S4 | For differentiable $\lambda \mapsto (H(\lambda), S(\lambda), \psi(\lambda), \varepsilon(\lambda))$ satisfying $H \psi = \varepsilon S \psi$ and $\langle \psi, S \psi \rangle = 1$ (`HasDerivAt`): $\frac{d}{d\lambda} \langle \psi, H \psi \rangle = \langle \psi, H' \psi \rangle - \varepsilon \langle \psi, S' \psi \rangle$. Specializing to $S(\lambda) = I + P(\lambda) Q P(\lambda)^\dagger$ and $H(\lambda) = H_0(\lambda) + P(\lambda) D^{\mathrm{eff}} P(\lambda)^\dagger$ gives the exact combined force/stress sign $-\sum f_n \cdot 2\operatorname{Re}\bigl(\langle \partial\beta_i | \psi_n \rangle (D_{ij}^{\mathrm{eff}} - \varepsilon_n q_{ij}) \langle \psi_n | \beta_j \rangle\bigr)$. | Fixes the sign and $\varepsilon$-weighted form of the USPP/PAW overlap force and stress term. |

### 10.2 Theorem-to-Rust Assumption Mapping

Added to `docs/research/extensible-dft/formal-verification-map.md` in S2–S4:

| Theorem | Formal Hypotheses ($\mathbb{R}/\mathbb{C}$) | Planned Rust Enforcement Site | Numerical Bridge (L2–L4 Tests) |
| --- | --- | --- | --- |
| `L1` | Hermitian $Q$, $I + G_B^{1/2} Q G_B^{1/2} \succ 0$ | `dft_physics::uspp::OverlapOperator::new` (Cholesky/EVD check $\lambda_{\min} > 10^{-8}$) | S2 L2 test: synthetic SPD & deliberately non-SPD $q_{ij}$ rejection |
| `L2` | $S \succ 0$, full-rank $V$, exact Cholesky $S_r = L L^\dagger$ | `dft_solvers::ref_davidson_generalized` (`ComplexOverlapFactor`, `reset_norm_guard`, `repair`) | S2 L2 test: generalized Davidson vs dense $H c = \varepsilon S c$ (`<= 1e-11 Ha`), $\|X^\dagger S X - I\| \le 10^{-12}$ |
| `L3` | Exact Parseval, exact $Q_{ij}(\mathbf{G})$, exact $V_{\mathrm{eff}}$ | `dft_physics::uspp::augmentation`, `dft_engine::refscf::uspp`, `energy.rs` | S2 L2/L3 tests: $Q=0$ NC identity, charge conservation (`1e-11`), orbital FD of $E_{\mathrm{USPP}}$, Bregman bound |
| `L4` | Differentiable $\Delta E_{\mathrm{PAW}}$, exact radial×angular quadrature | `dft_physics::paw::one_center`, `dft_engine::refscf::paw`, `EnergyAudit.paw` | S3 L2/L3 tests: $\partial \Delta E_{\mathrm{PAW}} / \partial \rho_{ij}$ central FD (`<= 1e-10`), independent Python radial oracle, QE/ABINIT PAW |
| `L5` | Stationary $H\psi = \varepsilon S\psi$, $\langle\psi|S|\psi\rangle=1$ | `dft_physics::uspp::derivatives`, `dft_engine::{forces, stress}` | S4 L2/L3 tests: term-isolated & full-SCF central FD forces (`1e-6` syn / `1e-4` real) and frozen-Miller stress (`1e-7` / `1e-5`) |

---

## 11. Pre-Registered Validation Plan & Oracles

### 11.1 Stage S1 (Reader & Radial Primitives — Internal + Independent Python Oracle)

1. **NC bit-identity**: Every existing `dft-upf` NC + NLCC test passes unchanged; `parse_upf` produces bit-identical `Pseudopotential` for all NC files.
2. **Independent Python UPF v2 reader** (`scripts/oracles/parse_uspp_paw_upf.py`, stdlib `xml.etree.ElementTree`, no BAANDI import): cross-checks `z_valence`, `mesh`, `local`, `dij`, `q_integrals`, `qfuncl` (including `q_with_l = F` polynomial core replacement), and PAW `ae_wfc`/`ps_wfc`/`ae_core`/`core_energy` to `<= 1e-14` relative.
3. **Bessel, harmonics & Gaunt oracles**: `spherical_bessel` ($L \le 7$, $x \in [0, 200]$), `real_spherical_harmonic` ($L \le 6$), and Gaunt coefficients ($l_1, l_2 \le 3, L \le 6$) vs independent Python Wigner-$3j$ / `scipy`/`mpmath` reference: `<= 1e-14`.
4. **Real dataset reader gate on `dev08`** (files never committed; SHA-256 recorded): parse all requested elements across **GBRV USPP** (`q_with_l = F`), **PSlibrary USPP** (`q_with_l = T`), **PSlibrary PAW**, and **PseudoDojo-PAW** (10–11 elements from `PAW-MEASURE` PR #79: `Si`, `O`, `Mg`, `Ga`, `N`, `Cu`, `Fe`, `Sr`, `V`, `Ni`, `Al`); verify `q_ij` integral defect `<= 1e-5` and PAW tail matching `<= 1e-5`, and verify every unsupported file (e.g. fully relativistic / SOC / GIPAW / UPF v1) rejects with its named error.

### 11.2 Stage S2 (USPP SCF — Internal + `dev08` QE 7.6 Real Runs)

**Level 1 (internal/synthetic)**:
1. **NC bit-identity**: NC runs unchanged (`|dE| = 0`, `|dF| = 0`, zero USPP keys in `results.json`).
2. **$Q = 0$ USPP $\equiv$ NC reduction**: synthetic USPP with $q_{ij} = 0, Q_{ij}^L \equiv 0$ matches NC SCF to `<= 1e-12 Ha`.
3. **Generalized Davidson vs dense $H c = \varepsilon S c$**: eigenvalues `<= 1e-11 Ha`, residuals `<= 1e-12`, $\max|X^\dagger S X - I| \le 10^{-12}$, non-SPD overlap rejected cleanly.
4. **Dual-grid adjointness & single-grid parity**: $\bigl|\langle P u, v \rangle_d - \langle u, P^\dagger v \rangle_w\bigr| \le 10^{-14}$; dual-grid vs `BAANDI_USPP_SINGLE_GRID=on` SCF energy `<= 1e-11 Ha` on smooth synthetic fixtures.
5. **Variational derivative & audit**: central FD of $E_{\mathrm{USPP}}$ w.r.t. $\tilde{\psi}$ matches $H_{\mathrm{eff}}\tilde{\psi}$ (`<= 1e-9` rel, $h^2$ trend); charge conservation `<= 1e-11 e`; Harris–Foulkes Bregman audit passes; MPI `P = 1, 2, 4` parity `<= 1e-12` rel.

**Level 2 (`dev08` QE 7.6 USPP real runs — priority systems from `PAW-MEASURE` PR #79 + generality set)**:
- Systems: `Si` (diamond, insulator, cubic), `MgO` (rocksalt, hard O 2p, cubic), `GaN` (wurtzite, hexagonal), `Al` (fcc, metal, Fermi–Dirac), `Cu` (fcc, 3d metal, Fermi–Dirac), skewed `Si` cell, and an `Al(100)` or `MgO(100)` slab (`symmetry = off` in S2, Gamma & $\mathbf{k}$-meshes; GBRV and PSlibrary USPP files with SHA-256 recorded).
- Identical conditions: cell, coordinates, UPF SHA-256, XC (LDA-PZ / PBE), `ecutwfc`, `ecutrho` (e.g. `8 * ecutwfc`), identical dense FFT grid (`nr1..nr3`) and smooth FFT grid (`nr1s..nr3s`), identical k-mesh (`nosym = .true., noinv = .true.` in S2), identical `nbnd`, identical smearing (`degauss = 2 * theta_ha`), QE `conv_thr = 1e-12 Ry` vs BAANDI strict class (`1e-10 Ha`).
- Pre-registered gates:
  - Total energy vs QE 7.6 at matched grids: **`<= 1e-6 Ha/atom`** (target `<= 1e-7 Ha/atom`; strictly tighter `<= 1e-10 Ha` on internal convergence class and self-consistency; note small radial-table interpolation differences in `Q_L(G)` between QE and BAANDI typically sit at `1e-7–1e-8 Ha/atom`, while a wrong $Q_{ij}$/Gaunt/$D_{ij}$/double-counting sign shifts energy by `1e-2–1 Ha`!).
  - Occupied eigenvalues (aligned to $G=0$): **`<= 1e-5 Ha`**.
  - Integrated total density: **`|N_e - Q_ion| <= 1e-11 e`**, $\max|X^\dagger S X - I| \le 10^{-12}$.

### 11.3 Stage S3 (PAW SCF — Internal + `dev08` QE 7.6 & ABINIT 10.8.3 PAW Real Runs)

**Level 1 (internal/independent radial oracle)**:
1. **Independent Python one-centre radial×Lebedev oracle** (`scripts/oracles/paw_one_center.py`, no BAANDI import): cross-checks $E_H^1 - \tilde{E}_H^1$, $E_{\mathrm{xc}}^1 - \tilde{E}_{\mathrm{xc}}^1$ (LDA & PBE, unpolarized & collinear spin), and $D_{ij}^{\mathrm{PAW},I,s}$ to `<= 1e-11 Ha`.
2. **One-centre variational derivative FD**: central FD of $\Delta E_{\mathrm{PAW}}^I(\rho + h \Delta)$ along random symmetric $\Delta$ matches $\operatorname{Tr}[D^{\mathrm{PAW},I} \Delta]$ to `<= 1e-10 Ha` (LDA & PBE, spin-polarized).
3. **Lebedev quadrature convergence**: 110 vs 194 vs 302 points differ by `< 1e-9 Ha` on nonspherical $d$/$f$ test densities.
4. **Symmetry**: full mesh vs reduced mesh with Wigner-$D^l(R)$ symmetrization of $\rho_{ij}^I$: `|dE| <= 1e-10 Ha`, `max|rho_full - rho_sym| <= 1e-9`.
5. **USPP limit**: setting $\phi_i^{\mathrm{AE}} = \tilde{\phi}_i^{\mathrm{PS}}$ and $n_{c,1} = \tilde{n}_{c,1}$ reduces PAW to USPP to `<= 1e-13 Ha`.

**Level 2 (`dev08` QE 7.6 PAW + ABINIT 10.8.3 PAW real runs)**:
- Systems (from `PAW-MEASURE` PR #79 + generality set): `Si`, `MgO`, `GaN`, `Al` (metal), `Cu` (3d metal), `Fe` (bcc ferromagnetic, collinear spin), `SrVO3` (cubic 3d metal), `NiO` (AFM-II collinear spin), skewed cell, and a slab — using PSlibrary PAW and PseudoDojo-PAW (and ABINIT JTH / PseudoDojo PAW XML where paired; note `Ce` is absent from NC/GBRV per PR #79, so 4f PAW testing uses a PseudoDojo/PSlibrary lanthanide PAW if present on `dev08` and is documented explicitly).
- Pre-registered gates:
  - Total energy vs QE 7.6 PAW at matched grids & identical UPF: **`<= 1e-5 Ha/atom`** (after verifying exact `core_energy` offset convention; energy differences / EOS across volumes: **`<= 1e-6 Ha/atom`**; ABINIT PAW cross-check via EOS $\Delta$-factor / lattice parameter `<= 0.05%` and bulk modulus `<= 1%` since ABINIT uses XML PAW format rather than UPF).
  - Magnetic moments (`Fe`, `NiO`): **`<= 1e-3 mu_B`** vs QE 7.6.
  - Eigenvalues (aligned): **`<= 1e-5 Ha`**.

### 11.4 Stage S4 (Forces & Stress — Internal FD + `dev08` QE 7.6 & ABINIT)

1. **Term-isolated FD** (frozen orbitals): $\mathbf{F}^{\mathrm{nl+S}}$, $\mathbf{F}^{\mathrm{aug}}$, $\sigma^{\mathrm{nl+S}}$, $\sigma^{\mathrm{aug}}$ vs central FD (`h = 1e-3, 5e-4, 2.5e-4`): `<= 1e-8` relative with $h^2$ convergence.
2. **Full-SCF central FD forces**: synthetic `<= 1e-6 Ha/Bohr`, real USPP & PAW displaced cells (`Si`, `MgO`, `GaN`, `Fe`, `Cu`, skewed cell) `<= 1e-4 Ha/Bohr` (with uncertainty $\le 1/3$ cap), net force `<= 1e-6 Ha/Bohr` on resolved grids.
3. **Full-SCF frozen-Miller strain FD stress**: synthetic `<= 1e-7 Ha/Bohr^3`, real USPP & PAW (diagonal + shear strains) `<= 1e-5 Ha/Bohr^3`, antisymmetric part `<= 1e-10 Ha/Bohr^3`.
4. **QE 7.6 real forces & stress**: displaced `Si`, `MgO`, `GaN`, `Fe` (USPP & PAW) — forces **`<= 1e-4 Ha/Bohr`**, stress **`<= 1e-5 Ha/Bohr^3`** (explicit unit & sign conversion from QE `Ry/Bohr` and `kbar`).

---

## 12. Generality Rule & Failure-Tracing Order

Per `AGENTS.md` (generality rule of 2026-11-03), no default (`ecutrho` warning threshold, Lebedev order, PAW mixing weight, Davidson subspace capacity, or `tau_S`) may be accepted on `Si` alone; every choice must pass across cubic/hexagonal/skewed/slab cells, insulators and metals, nonmagnetic and collinear magnetic (`Fe`, `NiO`), and both `q_with_l = F` (GBRV) and `q_with_l = T` (PSlibrary / PseudoDojo-PAW).

Failure-tracing order whenever an external oracle disagrees:
1. Units (`Ry` vs `Ha` on `PP_LOCAL`, `PP_DIJ`, `core_energy`, `degauss`, forces/stress);
2. `Q_{ij}^L(r)` $r^2$-weighting and `q_with_l = F` `PP_RINNER`/`PP_QFCOEF` inner replacement;
3. Real spherical harmonic & Gaunt sign/phase conventions ($Y_{LM}$, $(-i)^L$);
4. Dual-grid FFT normalization (`Omega^{-1}` in $Q_{ij}(\mathbf{G})$, Nyquist zeroing);
5. Generalized $S$-orthonormality and $(D^{\mathrm{eff}} - \varepsilon q)$ signs;
6. PAW `PP_DIJ` static one-centre core-valence convention & `core_energy` offset;
7. PAW one-centre PBE spherical gradient & XC parameterization (`xcx` vs QE).

---

## 13. References (Published Literature & Public Documentation Only)

- D. Vanderbilt, *Soft self-consistent pseudopotentials in a generalized eigenvalue formalism*, Phys. Rev. B **41**, 7892 (1990).
- K. Laasonen, A. Pasquarello, R. Car, C. Lee, D. Vanderbilt, *Car–Parrinello molecular dynamics with Vanderbilt ultrasoft pseudopotentials*, Phys. Rev. B **47**, 10142 (1993).
- P. E. Blöchl, *Projector augmented-wave method*, Phys. Rev. B **50**, 17953 (1994).
- G. Kresse, D. Joubert, *From ultrasoft pseudopotentials to the projector augmented-wave method*, Phys. Rev. B **59**, 1758 (1999).
- M. Torrent, F. Jollet, F. Bottin, G. Zérah, X. Gonze, *Implementation of the projector augmented-wave method in the ABINIT code*, Comput. Mater. Sci. **42**, 337 (2008).
- V. I. Lebedev, D. N. Laikov, *A quadrature formula for the sphere of the 131st algebraic order of accuracy*, Dokl. Math. **59**, 477 (1999).
- K. F. Garrity, J. W. Bennett, K. M. Rabe, D. Vanderbilt, *Pseudopotentials for high-throughput DFT calculations* (GBRV), Comput. Mater. Sci. **81**, 446 (2014).
- A. Dal Corso, *Pseudopotentials periodic table: From H to Pu* (PSlibrary), Comput. Mater. Sci. **95**, 337 (2014).
- M. J. van Setten et al., *The PseudoDojo: Training and grading a 85 element optimized norm-conserving pseudopotential table* (and PAW extensions), Comput. Phys. Commun. **226**, 39 (2018).
- Public UPF v2.0.1 format specification (`upf-spec.html`) and public Quantum ESPRESSO / ABINIT user input documentation.

---

## 14. Stage Effort Estimates (S1–S4)

- **USPP-S1** (augmented UPF v2 reader, $L \le 6$ radial transforms, Gaunt tables, independent Python reader, `dev08` dataset sweep): **5–7 implementer days**.
- **USPP-S2** (dual smooth/dense grids, overlap $S$, generalized `ref_davidson_complex`, USPP SCF, Lean `L1`–`L3`, QE 7.6 USPP runs): **10–14 implementer days** + 1–2 days `dev08` wall.
- **USPP-S3** (PAW one-centre radial×Lebedev Hartree & LDA/PBE XC, joint $\rho_{ij}^I$ mixing, collinear spin & Wigner-$D^l$ symmetry, Lean `L4`, QE 7.6 & ABINIT PAW runs): **12–16 implementer days** + 2 days `dev08` wall.
- **USPP-S4** (USPP & PAW forces, frozen-Miller stress, relaxation lift, Lean `L5`, FD & QE/ABINIT derivative runs, README validation update): **8–12 implementer days** + 1–2 days `dev08` wall.
