# Transport T1 Validation Report: 3D Bulk CRTA Linearized Boltzmann Transport

- **Base commit:** `0d9c45d9` (`main`, reconciled in `ac921885`; prior validation base `927b6ee8`, originally branched from `96d06ba4`; independent audit in [`docs/research/transport-185-review.md`](../research/transport-185-review.md))
- **Specification:** ADR 0073 ([`docs/decisions/0073-transport-crta-t1.md`](../decisions/0073-transport-crta-t1.md))
- **Scope:** 3D bulk, non-magnetic, norm-conserving (NC), pure plane-wave, serial high-precision NSCF -> CRTA linearized Boltzmann transport (`baandi transport`) on a uniform full-BZ k-mesh.
  - **Default qualified route (`quadrature = "tricubic_hermite"`, `subgrid = 12`):** Unpruned periodic 3D $C^1$ tricubic Hermite k-space quadrature reusing exact NSCF eigenvalues and Hellmann–Feynman velocities; **qualified for tested fixed-$\mu$ bulk bcc Na and n-type rocksalt MgO only** (not general all-material production; independent replay sign-off pending).
  - **Diagnostic opt-in (`quadrature = "direct"`):** Uninterpolated full-BZ nodal sum retained strictly for formula and same-grid reference checks; **unconverged at 300 K on real bulk materials and must not be advertised as supported production accuracy**.
- **Out of scope / unsupported in T1 (enforced fail-closed):** Collinear/non-collinear spin, USPP/PAW, `[mixed_basis]`, `[solvation]`, `[embedding]`, `[hubbard]`, fixed-$\mu$ grand-canonical SCF, unverified pseudopotential radial integration rules (`pseudo.local_mesh != "baandi"`, `pseudo.radial_even_rule != "simpson_3_8"`, `compat.mode = "reference"`), MPI multi-rank execution, band-plot k-paths, symmetry-reduced k-meshes, p-type MgO / transport-significant degeneracies or sub-grid crossings, wide-gap automatic `mu_reference = "fermi"` plateaus, electron–phonon scattering, NEGF, and relaxation-time $\tau$ prediction.

---

## 1. Level-1 Formal Verification (Lean 4)

Module: [`formal/BaandiMath/BaandiMath/Transport.lean`](../../formal/BaandiMath/BaandiMath/Transport.lean) (pinned `leanprover/lean4:v4.36.0`).

| Lean Theorem | Formal Guarantee (over `ℝ`) | Rust Enforcement / Boundary |
| --- | --- | --- |
| `minusDfDe_pos`, `minusDfDe_eq_logistic` | Overflow-safe `t / (kT * (1 + t)^2)` equals `(1/kT) f (1 - f) > 0` for `kT > 0`. | `dft_response::transport::minus_df_de_au`; `f64` underflow clamped to `0` for `|x| > 700`. |
| `moment_symm` | $L_m^T = L_m$ for all $m \in \mathbb{N}$. | `accumulate_moments_from_pairs` accumulates upper triangle and mirrors symmetrically. |
| `moment_even_psd`, `moment_zero_psd`, `sigma_over_tau_psd` | $u^T L_{2k} u \ge 0$ and $\sigma/\tau = e^2 L_0 \succeq 0$ under $\Omega > 0$, $w_i \ge 0$, $(-\partial f/\partial\varepsilon)_i \ge 0$. | Enforced by positive volume/weight guards; audited numerically by `symmetric_eigh`. |
| `moment_zero_quad_eq_zero_iff` | Under strictly positive weights and thermal factors, $u^T L_0 u = 0 \iff \forall i,\, u \cdot v_i = 0$. | Rust enforces $\lambda_{\min}(L_0) / \lambda_{\max}(L_0) > \text{rcond}$ (default `1e-12`). |
| `schur_complement_symm`, `schur_complement_quad_form`, `schur_complement_psd` | Whenever $L_0 X = L_1$, $K = L_2 - L_1 X$ is symmetric and $u^T K u = \frac{2}{\Omega}\sum_i w_i (-\partial f/\partial\varepsilon)_i (\delta_i (u\cdot v_i) - (Xu)\cdot v_i)^2 \ge 0$. | `solve_onsager_from_pairs` solves $L_0 X = L_1$ via `RealCholesky` (never forms $L_0^{-1}$) and accumulates $K = T\kappa_e/\tau$ directly via the Lean squared-sum identity (`accumulate_schur_squared_sum_from_pairs`), avoiding catastrophic cancellation in $L_2 - L_1 X$, while reporting unclamped `schur_min_eigenvalue_au`, `schur_max_asymmetry_au`, and `l0_solve_rel_residual`. |

> **Scope note:** Lean proofs certify exact real-number algebraic identities under explicit hypotheses only (`bash scripts/check_lean.sh formal/BaandiMath` -> `LEAN_CHECK_PASS` on `leanprover/lean4:v4.36.0`, 12 theorems depending only on `[propext, Classical.choice, Quot.sound]`, 0 `sorry`/`admit`/custom `axiom`). They do **not** validate Rust floating-point arithmetic, DFT Hamiltonian construction, k-mesh convergence, or real-material physical accuracy.

---

## 2. Independent Analytic & Anisotropic Matrix Oracles (`dft-response`)

Command:
```bash
cargo test -p dft-response --test transport -- --nocapture
```

### 2.1 Analytic 3D Parabolic Electron Band

Parameters: $m^* = 0.5\,m_e$, $\mu - E_c = 0.2\text{ eV}$, $T = 300\text{ K}$, cubic cell $a = 15.0\text{ Bohr}$, uniform full-BZ $48^3$ mesh (BZ face at $1.194\text{ eV} \approx 38.5\,k_B T$ above $\mu$, aliasing $< 2\times 10^{-17}$). Analytic Fermi–Dirac integrals are evaluated via the $C^\infty$ substitution $x = u^2$ with composite Simpson quadrature (agreeing with `scipy.integrate.quad` to $< 10^{-14}$).

| Quantity | BAANDI CRTA (`48^3`) | Exact Continuum Integral | `48^3` Discretization Error |
| --- | --- | --- | --- |
| $\sigma/\tau$ ($\text{S}/(\text{m}\cdot\text{s})$) | `8.2636877e18` | `8.2636617e18` | `+3.14e-6` |
| Drude identity $n e^2 / m^*$ ($\text{S}/(\text{m}\cdot\text{s})$) | `8.2636877e18` | `8.2636570e18` (from discrete $n$) | `+3.7e-6` |
| Seebeck $S$ ($\mu\text{V/K}$) | `-53.249919` | `-53.247345` | `+4.83e-5` (`-0.00257 uV/K`) |
| $\kappa_e/\tau$ ($\text{W}/(\text{m}\cdot\text{K}\cdot\text{s})$) | `5.7653898e13` | `5.7655005e13` | `-1.92e-5` |

All three diagonal components agree to `< 1e-13` relative and off-diagonals are `< 1e-13` relative. Same-grid Rust vs independent Python direct-sum implementation error on `48^3` is `<= 1.9e-12` (`L_0 X - L_1` residual `<= 2.6e-16`).

### 2.2 Anisotropic 5-Pair Matrix Test (Multiplication Order & Transpose Check)

Inputs (common factor `1`, weights `1`):
$((1,0,0), -1)$, $((1,1,0), 1)$, $((0,1,0), 2)$, $((0,0,1), -1)$, $((0,0,1), 1)$.

- Computed $-e T S = L_0^{-1} L_1 = \frac{1}{3}\begin{pmatrix}-1 & -1 & 0\\ 2 & 5 & 0\\ 0 & 0 & 0\end{pmatrix}$ — max entrywise error `< 1e-14`, confirming non-symmetry $S_{xy} \neq S_{yx}$ and exact solve order $L_0 X = L_1$.
- Computed $T\kappa_e/\tau = L_2 - L_1 X = \frac{1}{3}\begin{pmatrix}4 & -2 & 0\\ -2 & 1 & 0\\ 0 & 0 & 6\end{pmatrix}$ — max entrywise error `< 1e-14`, `l0_solve_rel_residual < 1e-14`, `schur_max_asymmetry_au < 1e-14`.

### 2.3 Guard & Negative Tests

Verified in `dft-response/tests/transport.rs`, `dft-engine/tests/transport.rs`, and `dft-cli/tests/transport_t1.rs`:
- Rejects band-plot k-paths (zero weights, 1D non-uniform equal-weight path, multi-segment $\Gamma \to X \to M$, `[bands]` without `[transport].k_mesh`).
- Rejects time-reversal-reduced k-meshes and weights not summing to 1.
- Rejects spin-polarized densities, USPP/PAW, `[mixed_basis]`, `[solvation]`, `[embedding]`, `[hubbard]`, unverified radial integration rules (`pseudo.local_mesh != "baandi"`, `pseudo.radial_even_rule != "simpson_3_8"`, `compat.mode = "reference"`), invalid `T <= 0` up front before SCF, and MPI `ranks > 1`.
- Reports explicit `insufficient_bands` / `singular_l0` reason with `null` JSON / empty CSV numeric fields instead of numbers (including deep mid-gap insulator points where `max_activity < 1e-30`).
- Aborts with full diagnostic on transport-significant degeneracies while permitting thermally inactive deep-core / high-empty degeneracies (such as Na $2p$ at $-25\text{ eV}$).

---

## 3. Real Material Validation: Bulk bcc Na

### 3.1 Reproducible Input and Provenance

- **Structure:** Primitive bcc Na, $a = 4.225\text{ \AA}$ ($\mathbf{a}_1 = \frac{a}{2}(-1,1,1)$, $\mathbf{a}_2 = \frac{a}{2}(1,-1,1)$, $\mathbf{a}_3 = \frac{a}{2}(1,1,-1)$, $\Omega = 254.509\text{ Bohr}^3$, 1 atom at fractional `(0, 0, 0)`).
- **Pseudopotential:** External PseudoDojo NC scalar-relativistic PBE `Na.upf` (`z_valence = 9`, `core_correction = F`, 4 projectors: $2\times s$, $2\times p$; SHA-256 `9451b6a1be0db8045279837afd86635a030ebbd1499275565df434053fbfbbb5`; never committed).
- **Reproducible `baandi transport` TOML template (`na_n{N}_ecut40ry.toml`, `N in {8, 12, 16, 20, 24}`):**

```toml
[system]
name = "bcc Na primitive"
lattice_unit = "angstrom"
lattice_vectors = [
  [-2.1125,  2.1125,  2.1125],
  [ 2.1125, -2.1125,  2.1125],
  [ 2.1125,  2.1125, -2.1125],
]

[[system.atoms]]
species = "Na"
fractional = [0.0, 0.0, 0.0]

[pseudopotentials]
Na = "/path/to/pseudodojo/Na.upf"

[basis]
ecutwfc_ry = 40.0
kgrid = [8, 8, 8]
kshift = [0.5, 0.5, 0.5]

[xc]
functional = "gga-pbe"

[occupations]
smearing = "fermi-dirac"
degauss_ev = 0.1

[scf]
band_cap = 12

[transport]
k_mesh = [20, 20, 20]          # vary N in {8, 12, 16, 20, 24}
k_shift = [0.0, 0.0, 0.0]
bands = 10
band_solver = "davidson"
eigen_tolerance_ha = 1e-10
temperatures_k = [300.0, 500.0, 700.0]
mu_reference = "fermi"         # or "absolute" with mu_ev = [1.603474, 1.620060]
mu_ev = [-0.2, 0.0, 0.2]
```

- **SCF convergence:**
  - At `ecutwfc_ry = 60.0` (`30 Ha`): $E_{\text{tot}} = -45.7000246545\text{ Ha}$ (7 iterations).
  - At `ecutwfc_ry = 40.0` (`20 Ha`): $E_{\text{tot}} = -45.3186160419\text{ Ha}$ (6 iterations).
- **NSCF:** `bands = 10`, `band_solver = "davidson"`, fresh residual certificate `<= 1e-10 Ha` (observed max residual `<= 9.99e-11 Ha` across all meshes `8^3..24^3`).

### 3.2 Hellmann–Feynman Velocity Verification on Fixed Converged Na Hamiltonian & Identical PW Set

Command:
```bash
DFT_NC_DIR=/path/to/pseudodojo/ex cargo test --release -p dft-engine --test transport bulk_na -- --ignored --nocapture
```

Evaluated at two general k-points (`[0.19, 0.07, -0.13]` and `[0.29, -0.11, 0.23]`) across 14 non-degenerate bands (separation `> 5e-3 Ha`) at steps $h \in \{10^{-4}, 5\times 10^{-5}, 2.5\times 10^{-5}\}\text{ Bohr}^{-1}$ with `assert_eq!(miller(k +- h), miller(k))` enforcing the exact same PW vector set:

| Metric | Measured Value (`60 Ry`) |
| --- | --- |
| Nonlocal commutator velocity share $|v_{\text{NL}}| / |v|$ | `4.524e-2` (`4.52%`) |
| Max relative error: full velocity vs central FD ($h = 2.5\times 10^{-5}\text{ Bohr}^{-1}$) | `6.134e-7` |
| Max relative error: full velocity vs Richardson $O(h^4)$ FD | `7.371e-11` |
| Max relative error: local-only velocity ($k+G$ without $i[V_{\text{NL}}, r]$) vs FD | `4.524e-2` |

(At `40 Ry`, central FD scales strictly as $O(h^2)$: `1.45e-5 -> 3.63e-6 -> 9.09e-7`, Richardson `1.14e-9`.)

### 3.3 Real-Crystal Degeneracy Guard Behavior on Bulk bcc Na

- At $T \in \{300, 500, 700\}\text{ K}$ ($\mu - E_F \in \{-0.2, 0.0, +0.2\}\text{ eV}$): bulk bcc Na's $3s$ Fermi surface lies strictly inside the first BZ with no active degeneracies; deep $2p$ triplets (~$-25\text{ eV}$) and upper BZ-boundary crossings (~$+2.3\text{ eV}$ above $E_F$) have relative thermal activity $< 10^{-11}$ and do not block evaluation.
- At $T = 1000\text{ K}$: the BZ-boundary band 5–6 crossing at `frac = [0.375, 0.375, -0.125]` ($E = 3.9115\text{ eV}$, `max_adjacent_gap = 1.30e-10 Ha`, `offdiag_velocity_norm = 0.418 Ha*Bohr`, `diag_velocity_spread = 0.483 Ha*Bohr`) enters the thermal window tail (`28.44 kBT`, `rel_thermal_activity = 6.84e-10 >= 1e-10`), and `baandi transport` stops cleanly with exit code 4 and full diagnostic rather than silently emitting gauge-dependent individual-band velocities.

### 3.4 Dense Uniform Full-BZ Direct-Sum k-Mesh Convergence (`quadrature = "direct"`, `ecutwfc = 40 Ry`)

Command:
```bash
baandi --no-progress transport na_n{N}_ecut40ry.toml --output-dir out_n{N}_ecut40ry --export-bands bands_n{N}_ecut40ry.json
```

Evaluated at **fixed absolute $\mu = 1.620060\text{ eV}$** (the converged BoltzTraP2 `20^3` $E_F$ on the same BAANDI `G=0` energy zero, $T = 300\text{ K}$, `max_res <= 9.99e-11 Ha`):

| Mesh ($N^3$) | $N_k$ | $\sigma/\tau$ ($\text{S}/(\text{m}\cdot\text{s})$) | $S$ ($\mu\text{V/K}$) | $\kappa_e/\tau$ ($\text{W}/(\text{m}\cdot\text{K}\cdot\text{s})$) |
| --- | --- | --- | --- | --- |
| `8^3` | 512 | `2.395e20` | `+207.86` | `3.682e15` |
| `12^3` | 1,728 | `8.257e20` | `+3.90` | `8.609e15` |
| `16^3` | 4,096 | `8.996e20` | `+28.19` | `3.538e15` |
| `20^3` | 8,000 | `6.605e20` | `+38.26` | `4.455e15` |
| `24^3` | 13,824 | `6.352e20` (`-3.84%` vs `20^3`) | `-12.79` (sign flip) | `5.181e15` (`+16.28%` vs `20^3`) |

At each mesh's own intrinsic $E_F(N^3, 300\text{ K})$ (`mu_reference = "fermi"`): `8^3` (`E_F = 1.741759 eV`): `1.587e21` / `-190.70 uV/K`; `12^3` (`1.566139 eV`): `1.376e21` / `+65.13`; `16^3` (`1.611698 eV`): `9.373e20` / `+13.04`; `20^3` (`1.603474 eV`): `7.212e20` / `+28.48`. Even at `24^3` (`13,824` k-points), uninterpolated direct full-BZ summation has **not** converged on room-temperature metallic Na (and $S$ still flips sign between `20^3` and `24^3` at both 300 K and 700 K).

---

## 4. BoltzTraP2 Comparison, Fixed-$\mu$ 2×2 Table, and Error Separation

The exact BAANDI bulk bcc Na NSCF bands (`ecutwfc = 40 Ry`) were deduplicated to the `spglib` irreducible BZ (`29, 72, 145, 256` IBZ k-points for `8^3, 12^3, 16^3, 20^3`) and passed to `BoltzTraP2` (`sphere.get_equivalences`, `fite.fitde3D`, `fite.getBTPbands`, `bandlib.BTPDOS`, `bandlib.fermiintegrals`, `bandlib.calc_Onsager_coefficients`; training residual `<= 2.1e-6 meV`).

### 4.1 Fixed Absolute $\mu$ 2×2 Comparison at `20^3`, $T = 300\text{ K}$ (Same BAANDI `G = 0` Zero)

To avoid conflating Fermi-level shift (`1.603474` vs `1.620060 eV`) with transport-integral error, both BAANDI direct `20^3` and converged BoltzTraP2 (`256 IBZ -> 5,177,717` interpolated k-points, `lpfac = 5`, `npts = 20000`) are evaluated at the **exact same two absolute $\mu$ values**:

| Method | $\mu = 1.603474\text{ eV}$ (BAANDI `20^3` $E_F$) | $\mu = 1.620060\text{ eV}$ (BoltzTraP2 `20^3` $E_F$) |
| --- | --- | --- |
| **BAANDI direct `20^3`** (`8,000` k-pts, `max_res = 9.99e-11 Ha`) | $\sigma/\tau = 7.2121\times 10^{20}$, $S = +28.48\ \mu\text{V/K}$, $\kappa_e/\tau = 4.5377\times 10^{15}$, $N_e = 9.000000$ | $\sigma/\tau = 6.6052\times 10^{20}$, $S = +38.26\ \mu\text{V/K}$, $\kappa_e/\tau = 4.4554\times 10^{15}$, $N_e = 9.007277$ |
| **BoltzTraP2** (`256 IBZ -> 5.18M` k-pts) | $\sigma/\tau = 7.2838\times 10^{20}$, $S = -3.05\ \mu\text{V/K}$, $\kappa_e/\tau = 5.3421\times 10^{15}$, $N_e = 8.992206$ | $\sigma/\tau = 7.3336\times 10^{20}$, $S = -3.14\ \mu\text{V/K}$, $\kappa_e/\tau = 5.3844\times 10^{15}$, $N_e = 9.000010$ |
| **Difference (BAANDI − BoltzTraP2)** | **`sigma/tau -0.98%`, `S +31.53 uV/K`, `kappa_e/tau -15.06%`** | **`sigma/tau -9.93%`, `S +41.40 uV/K`, `kappa_e/tau -17.25%`** |

(Textbook free-electron reference for bcc Na at $a = 4.225\text{ \AA}$, $n = 2.652\times 10^{28}\text{ m}^{-3}$: $n e^2/m_e = 7.47\times 10^{20}\text{ S}/(\text{m}\cdot\text{s})$, $S_{\text{free}}(300\text{ K}) \approx -3.4\ \mu\text{V/K}$.)

### 4.2 Explicit Separation of Error Sources

| Error Component | Measurement Method | Measured Magnitude |
| --- | --- | --- |
| **1. BAANDI intrinsic solver, velocity & CRTA error** | NSCF fresh residual certificate; Hellmann–Feynman Richardson FD on identical PW set; independent Python direct-sum check on identical `(e, v, w, mu)`. | NSCF residual `<= 9.99e-11 Ha`; velocity Richardson FD rel err `7.37e-11` (`60 Ry`) / `1.14e-9` (`40 Ry`); same-grid CRTA vs independent Python `<= 5.0e-12` ($\sigma/\tau$), `<= 9.0e-13` ($S$), `<= 4.5e-12` ($\kappa_e/\tau$). |
| **2. BAANDI direct-mesh k-discretization error (`quadrature = "direct"`)** | Fixed-$\mu$ `8^3 -> 24^3` refinement vs converged BoltzTraP2 (`5.18M` k-pts), plus unbiased semiconductor control Rocksalt MgO (`a = 4.212 A`, n-type `CBM - 0.05` / `CBM + 0.15 eV`, `300 K`). | **Unconverged on real materials at 300 K without interpolation:** on Na at $\mu = 1.620060\text{ eV}$, $\Delta\varepsilon_k \approx v_F \Delta k \approx 0.75\text{ eV} \approx 29\,k_B T$, giving `-9.93%` ($\sigma/\tau$) / `+41.40 uV/K` ($S$) at `20^3` and still `-3.84%` / $S$ sign flip (`+38.26 -> -12.79 uV/K`) at `24^3`. On MgO, `20^3` places the first non-$\Gamma$ k-shell at `CBM + 0.2094 eV = 8.10 k_B T`, causing `16^3 -> 20^3` $\sigma/\tau$ to jump `22-26x` (while same-grid Rust vs Python agrees to `<= 1.33e-11`). |
| **3. BoltzTraP2 Fourier interpolation error** | Evaluate BoltzTraP2's fitted Fourier series $(\tilde{\varepsilon}, \tilde{\mathbf{v}})$ from `8^3, 12^3, 16^3` IBZ directly against exact BAANDI DFT $(\varepsilon, \mathbf{v})$ on the `20^3` mesh (`3766` k-pts within $\pm 1\text{ eV}$ of $E_F$). | `8^3` fit: $\varepsilon$ RMSE `75.6 meV`, $v$ rel RMSE `20.5%`. `12^3` fit: $\varepsilon$ RMSE `31.5 meV`, $v$ rel RMSE `11.1%`. `16^3` fit: $\varepsilon$ RMSE `13.0 meV`, $v$ rel RMSE `7.0%` (Gibbs ringing at BZ-boundary band 5/6 cusps). |
| **4. BoltzTraP2 DOS-binning & `lpfac` error** | `BTPDOS` `npts` (`5000..80000`) and `lpfac` (`10 -> 20`) scan on `16^3` IBZ at $\mu = 1.620060\text{ eV}$. | `< 0.08%` on $\sigma/\tau$, `< 0.11%` on $\kappa_e/\tau$, `<= 0.24 uV/K` on $S(300\text{ K})$. |

### 4.3 Conclusion & Convergence Path

BAANDI Transport T1's **reference implementation**—NC velocity operator with nonlocal commutator (`7.37e-11` Richardson FD), certified NSCF (`< 1e-10 Ha`), Onsager moment assembly, Cholesky linear solve $L_0 X = L_1$, Lean squared-sum Schur complement kernel (`accumulate_schur_squared_sum_from_pairs`), SI conversions (`< 1e-11` vs independent Python oracle), analytic 3D parabolic band (`< 5e-5` discretization error), anisotropic matrix order/transpose test (`< 1e-14`), Lean 4.36 real-algebra proofs, and fail-closed scope/degeneracy/band-window/singularity guards—is verified cleanly.

Real-material testing on bulk bcc Na (`8^3..24^3`) and Rocksalt MgO (`8^3..24^3`) confirms that uninterpolated `quadrature = "direct"` summation does not converge room-temperature metallic Seebeck or light-effective-mass semiconductor pockets on serial full-BZ meshes. Consequently, `tricubic_hermite` (`subgrid = 12`) is the explicit default qualified route for tested fixed-$\mu$ Na and n-type MgO only, while `direct` is retained strictly as an opt-in diagnostic/same-grid reference mode.

---

## 5. Mode Separation, Fixed-$\mu$ `tricubic_hermite` Verification, and Wide-Gap `fermi` Contract

To prevent conflating uninterpolated formula-reference runs with converged bulk transport—or confusing rounded wide-gap electron counts with a uniquely resolved chemical potential—PR `#185` (Draft) makes defaults, CLI help, schema, and provenance metadata (`sampling.quadrature_qualification`, `sampling.qualified_scope`, `sampling.diagnostic_only`) explicit and fail-closed:

### 5.1 Qualification Separation (Default `tricubic_hermite` vs Diagnostic Opt-In `direct`)

| Mode (`transport.quadrature`) | Provenance Label (`quadrature_qualification`) | `diagnostic_only` | Scope & Current Verification Status (PR `#185` Draft) |
| --- | --- | :---: | --- |
| `tricubic_hermite` (**default**, `subgrid = 12`) | `tricubic_hermite_qualified_tested_na_ntype_mgo_only` | `false` | **Qualified route for tested 3D non-magnetic NC pure-PW fixed-$\mu$ bulk bcc Na and n-type rocksalt MgO only (not general all-material production; independent replay sign-off pending).** Reuses exact NSCF $(\varepsilon_{nk}, \mathbf{v}_{nk})$ on an unpruned periodic $C^1$ tricubic Hermite sub-grid with hierarchical electron-count summation, sub-grid top-band headroom enforcement, and fail-closed nodal + sub-grid thermal-window crossing detection. |
| `direct` (**opt-in diagnostic only**) | `direct_diagnostic_unconverged_unqualified` | `true` | **Diagnostic / formula & same-grid reference only; NOT supported production accuracy for 300 K bulk real-material transport.** Emits explicit stderr warning and `diagnostic_only = true` provenance. On Na (`20^3 -> 24^3`, fixed $\mu = 1.620060\text{ eV}$), $S$ flips sign (`+38.26 -> -12.79 uV/K`); on MgO (`16^3 -> 24^3`), $\sigma/\tau$ remains unconverged (`1.142e16` vs `5.193e16` continuum at `-0.05 eV`). |

### 5.2 Summary of Fixed-$\mu$ Bulk `tricubic_hermite` Results (`300 K`, Same `G = 0` Zero)

Full tables, provenance hashes, and deferred gates are recorded in [`docs/validation/transport-t1-crta-deferred.md`](transport-t1-crta-deferred.md):

- **Rocksalt MgO (`12^3 -> 24^3`, `sub = 12`, `CBM(Gamma) = 12.619627541891022 eV`)**:
  - `20^3 -> 24^3` refinement passes pre-registered `<= 2%` / `<= 1 uV/K` thresholds: `-0.05 eV` (`+1.273% / +1.046% / +0.173 uV/K`), `+0.15 eV` (`+0.858% / +0.670% / +0.438 uV/K`).
  - Against an independent near-$\Gamma$ DFT continuum model (`deg = 3`, max fit error `0.0047 meV`): **`20^3` misses the `<= 3%` gate at `-0.05 eV` (`-3.048%`, `-3.05%`)**, whereas **`24^3` clears all `<= 3%` / `<= 2 uV/K` thresholds** (`-1.814% / -1.245% / -0.929 uV/K` at `-0.05 eV`; `-0.443% / -0.243% / -0.534 uV/K` at `+0.15 eV`). Independent 3D periodic cubic B-spline `24^3` (`sub = 12`, energy-only) agrees within `+0.785% / +0.495% / +0.041 uV/K` (`-0.05 eV`) and `+0.416% / +0.314% / +0.353 uV/K` (`+0.15 eV`).
- **bcc Na (`16^3 -> 20^3 -> 24^3`, `sub = 12`, fixed $\mu = 1.620060\text{ eV}$, matched SCF energy & density SHA-256)**:
  - `20^3 -> 24^3` self-refinement passes `<= 2%` / `<= 1 uV/K` (`-0.162%` $\sigma/\tau$, `-0.168%` $\kappa_e/\tau$, `|ΔS| = 0.061 uV/K`), and held-out `N`-point DFT thermal-window error (`|E - mu| <= 0.25 eV`) drops from `8.381 meV / 8.70%` (`20^3`) to `3.095 meV / 3.54%` (`24^3`).
  - **Offline common-input `BoltzTraP2` Seebeck spread isolation (implementation-side replay on archived `Na 16^3 / 20^3 / 24^3` bands; zero new SCF):** The prior `~3.57–3.63 uV/K` `BoltzTraP2 24^3` swing (`-5.65` vs `-2.03 uV/K`) is isolated to thermal-window FFT grid under-sampling caused by passing `nkpt = lpfac * N_IBZ` (`413` IBZ points -> coarse `65^3`/`81^3` grids, $v_F \Delta k / k_B T = 8.64 / 6.94$) instead of canonical `nkpt = lpfac * N_full_BZ` (`13,824` full-BZ points -> `207^3`, $2.71$). Decoupling the exact same fixed `lpfac_IBZ` Fourier coefficients onto a converged `320^3` FFT grid collapses the `3.575 uV/K` swing to `0.015 uV/K` (`-3.098` vs `-3.113 uV/K`). Under canonical `BoltzTraP2` (`lpfac_full = 2..10`, `M = 256^3..320^3`, `npts >= 100k` or unbinned), `Na 24^3` stabilizes to `-3.116..-3.118 uV/K` (total spread `0.002 uV/K`), agreeing with BAANDI `tricubic_hermite 24^3` (`-3.271 uV/K`) within `+0.308%` ($\sigma/\tau$), `+0.304%` ($\kappa_e/\tau$), and `-0.155 uV/K` ($S$) — and all four common-input interpolants (`tricubic_hermite`, canonical `BoltzTraP2`, periodic cubic B-spline, and exact full-BZ trigonometric FFT) lie inside `[-3.626, -3.116] uV/K`. Preserved failure modes (`lpfac * N_IBZ` under-sampling, `BTPDOS` `npts = None` default bin collapse `+112..-574 uV/K`, and `direct` `20^3 -> 24^3` sign flip), independent-replay attribution boundaries, and next-step budgets are recorded in [`docs/validation/transport-t1-crta-deferred.md`](transport-t1-crta-deferred.md).

### 5.3 Wide-Gap Automatic `mu_reference = "fermi"` & Sub-Grid Crossing Contracts

- **Wide-gap `mu_reference = "fermi"` fail-closed rejection**: On wide-gap insulators (such as Rocksalt MgO, gap `4.28 eV ~= 166 k_B T` at 300 K, or synthetic `+/- 150 k_B T` flat bands), IEEE-754 `f64` rounds $N(\mu, T)$ identically to $N_e$ across an entire mid-gap plateau. Both `direct` and `tricubic_hermite` solvers now return `FermiLevelStatus::UnresolvedGapPlateau`—and fail closed in engine/CLI without writing `transport.json`—whenever $N(\mu \pm 0.05\,k_B T)$ fails to strictly separate outside `1e-12 * max(N_e, 1)`, directing callers to `mu_reference = "vbm"` or `"absolute"`.
- **Continuous Bernstein crossing & top-band headroom certificates (`f6284d92`):** `TricubicHermiteGrid::evaluate_point_au` uses exact 3D cubic Bernstein convex-hull enclosures with adaptive de Casteljau midpoint subdivision and IEEE-754 rounding margins to certify both adjacent-band separation (`certify_band_crossings_with_budget`) and continuous top-band thermal headroom (`certify_top_band_headroom_with_budget`) across every cell in $[0, 1]^3$ — catching active crossings and top-band dips between sample points independent of quadrature subdivisions while preserving `Ok` for thermally inactive deep crossings.

### 5.4 Remaining Blockers & Deferred Scope (PR `#185` Remains Draft)

See [`docs/validation/transport-t1-crta-deferred.md`](transport-t1-crta-deferred.md) for the complete deferred-item specification (owner roles, fixtures, baseline, and entry/exit gates) covering:

1. **Independent replay & independent-DFT boundary for Na $S$**: Implementation-side offline common-input replay now isolates the prior `BoltzTraP2` `~3.57–3.63 uV/K` spread to `lpfac * N_IBZ` FFT under-sampling and achieves `-0.155 uV/K` agreement under canonical `BoltzTraP2` (`nkpt = lpfac * N_full_BZ`), but **independent validator replay** (and optional independent-DFT code parity) has not yet signed off on the archived `Na 24^3` + canonical `BoltzTraP2` matrix.
2. **Deferred Item (A)**: `direct` quadrature convergence before optimization (`direct` remains opt-in diagnostic `direct_diagnostic_unconverged_unqualified` until full-BZ unapproximated direct sums meet all Na/MgO gates).
3. **Deferred Item (B)**: p-type MgO / O 2p degenerate manifolds (basis-invariant degenerate-subspace velocity treatment verified for unitary rotation invariance and independent near-VBM reference agreement before relaxing the T1 degeneracy guard).

---

## 6. Post-Main-Sync Live Verification Receipt (`ac921885`)

After reconciling Draft PR `#185` (`f6284d92`) with `main` (`0d9c45d9`, including `#231` DFPT, `#223` NEGF Phase 1, `#217` phonon `--timings`, `#226` USPP/PAW symmetry) in fast-forward-compatible merge commit `ac921885` (ADR renamed `0071 -> 0073`, schema regenerated, independent audit in [`docs/research/transport-185-review.md`](../research/transport-185-review.md)), the full verification stack was re-executed live:

- **Lean 4 (`dev08`, `leanprover/lean4:v4.36.0`):** `LEAN_CHECK_PASS toolchain=leanprover/lean4:v4.36.0 project=/scr/mino/boltz-185-lean.SCxogk/formal/BaandiMath axioms_checked=183 exit_code=0` (11 `.lean` files including both `BaandiMath.PhononDfpt` and `BaandiMath.Transport`; `[propext, Classical.choice, Quot.sound]` only, zero `sorry`/`admit`/custom axioms).
- **Full EC2 Linux suite (`rustc 1.99.1`, `~/baandi-validation/work/boltz-185-v1`, `taskset -c 2-3`, `logs/reconcile_v1.log`, exit `0`):** `cargo fmt --all -- --check`, default and `--no-default-features` `clippy -D warnings`, `dft-units` (`3/3`), `dft-numerics` (`59/59`), `dft-response` (`transport` `15/15`, `hermite_cert_counterexamples` `9/9`, `hermite_top_headroom_counterexamples` `8/8`), `dft-engine` (`transport` `1/1`, `phonon_dfpt` `7/7`, `phonon_fd` `12/12`), `dft-cli` (`transport_t1` `7/7`, `schema` `11/11`, `phonon_cli` `6/6`, `phonon_dfpt_cli` `3/3`, `reference_runtime` `6/6`), `dft-negf` (`22/22`), and all 4 CI Python regressions (`test_qmmm_oracles.py` `5/5`, `check_readme_translations.py` `5/5`, `test_readme_translations.py` `7/7`, `test_readme_figures.py ReadmeEvidence` `12/12`).
- **External PseudoDojo NC-SR-04 PBE UPFs (read-only on EC2; never committed):**
  - `Na.upf` SHA-256 `9451b6a1be0db8045279837afd86635a030ebbd1499275565df434053fbfbbb5`
  - `Mg.upf` SHA-256 `15cdd9380687a47a1f4bc4ab5fe1f0c6d9c50891350fd8534c8f292b3ce0be14`
  - `O.upf` SHA-256 `2a543889f6522e2a1f94e2c2ff1477e61cb89f25c67b27c54940e8263ec6fb11`

### 6.1 Live `bulk_na` (`60 Ry`, `--release`, EC2 `/tmp/bci-boltz-real.Zhkpub`)

Command: `DFT_NC_DIR=<read-only-upf-dir> cargo test --release -p dft-engine --test transport bulk_na -- --ignored --nocapture` (`exit 0`, `1 passed`):
- SCF: `E_tot = -45.7000246545 Ha` (`7` iterations).
- Hellmann–Feynman velocity FD (14 non-degenerate bands, identical PW Miller set): `nl_share = 4.524e-2`, central FD `6.133e-7`, Richardson $O(h^4)$ `6.141e-11`, local-only `4.524e-2`.
- `tricubic_hermite` (`300 K`, intrinsic $E_F$): `8^3` (`Ef = 1.648054 eV`, `max_res = 9.94e-11 Ha`): `7.791575e20 / -4.1867 uV/K / 5.684305e15`; `12^3` (`1.621701 eV`, `9.99e-11 Ha`): `7.395484e20 / -3.6953 uV/K / 5.419350e15`; `16^3` (`1.618560 eV`, `9.99e-11 Ha`): `7.271393e20 / -3.4300 uV/K / 5.329475e15`.

### 6.2 Live `40 Ry` bcc Na & Rocksalt MgO Refinement (`baandi --no-progress transport`, `300 K`)

- **bcc Na** (`a = 4.225 A`, `40 Ry` PBE, `8^3` shifted SCF `mode = "fermi_dirac"`, `smearing_ev = 0.1`, `band_cap = 12`, `bands = 10`, `davidson`, `eigen_tol = 1e-10 Ha`, $\Omega = 254.475951\text{ Bohr}^3$, bit-identical `E_scf = -45.31861604189171 Ha` and `scf_density_sha256 = 60baaf49084986368ae3acc24435a82e1f99a6b7b639840e0f7c0b45a46fa124` across all meshes, `max_res <= 9.999e-11 Ha`, fixed absolute $\mu = 1.620060\text{ eV}$).
- **Rocksalt MgO** (`a = 4.212 A`, `40 Ry` PBE, `6^3` shifted SCF, `bands = 12`, `dense`, `eigen_tol = 1e-10 Ha`, $\Omega = 126.067081\text{ Bohr}^3$, bit-identical `E_scf = -75.37021019343676 Ha` and `scf_density_sha256 = fa9acacfbe128784dc1b96785688da2a1ae15660e2a09f65089a03a3da4edede` across all meshes, `max_res <= 5.045e-14 Ha`, `CBM(Gamma) = 12.619627541890964 eV`, fixed absolute $\mu = \text{CBM} - 0.05 / +0.15\text{ eV}$).

| System & Fixed $\mu$ (`300 K`) | `16^3` (`hermite`, `sub=12`) $\sigma/\tau$ / $S$ / $\kappa_e/\tau$ | `20^3` (`hermite`, `sub=12`) $\sigma/\tau$ / $S$ / $\kappa_e/\tau$ | `24^3` (`hermite`, `sub=12`) $\sigma/\tau$ / $S$ / $\kappa_e/\tau$ | `20^3 -> 24^3` Refinement (Gate `<= 2%`, `<= 1 uV/K`) | `20^3` `direct` (Diagnostic) |
| --- | --- | --- | --- | --- | --- |
| **bcc Na** (`1.620060 eV`) | `7.426715e20 / -3.4661 / 5.444664e15` | `7.392901e20 / -3.3322 / 5.418114e15` | `7.380950e20 / -3.2713 / 5.408993e15` | **`-0.162% / -0.168% / +0.061 uV/K`** (PASS) | `6.605215e20 / +38.2564 / 4.455443e15` |
| **MgO** (`CBM - 0.05 eV`) | `4.937328e16 / -387.7519 / 2.772659e11` | `5.034991e16 / -387.7709 / 2.826080e11` | `5.099070e16 / -387.5979 / 2.855644e11` | **`+1.273% / +1.046% / +0.173 uV/K`** (PASS) | `2.282730e15 / -879.6844 / 2.156312e09` |
| **MgO** (`CBM + 0.15 eV`) | `3.933966e18 / -69.4709 / 2.675215e13` | `4.012178e18 / -69.2571 / 2.721954e13` | `4.046622e18 / -68.8195 / 2.740204e13` | **`+0.858% / +0.670% / +0.438 uV/K`** (PASS) | `4.372974e18 / -215.6771 / 4.804892e12` |

All live `20^3`, `24^3`, and `direct` numbers reproduce [`docs/validation/transport-t1-crta-deferred.md`](transport-t1-crta-deferred.md) to all 7 printed digits.

### 6.3 Independent Python (`numpy 1.21.1`) Fixed-`T`/`mu`/Norm Integral Replay (`20^3`)

Evaluated independently from exported `bands_na_20.json` and `bands_mgo_20.json` using SI 2019 CODATA constants, exact cell volume $\Omega$, verified uniform weight normalization (`math.fsum(w) == 1.0`), squared-sum Schur complement, and an independent pure-`numpy` 64-term periodic $C^1$ tricubic Hermite (`sub = 12`) evaluator:

| Dataset & Mode (`20^3`, `300 K`) | Max Rel Diff $\sigma/\tau$ | Max Rel Diff $S$ | Max Rel Diff $\kappa_e/\tau$ |
| --- | ---: | ---: | ---: |
| **bcc Na** (`1.620060 eV`, `direct`) | `9.327e-15` | `8.325e-15` | `5.274e-15` |
| **bcc Na** (`1.620060 eV`, `tricubic_hermite`, `sub=12`) | `3.987e-12` | `3.363e-12` | `4.943e-12` |
| **MgO** (`CBM - 0.05 eV`, `direct`) | `4.778e-16` | `6.162e-16` | `6.634e-16` |
| **MgO** (`CBM + 0.15 eV`, `direct`) | `2.342e-16` | `7.540e-16` | `6.097e-16` |
| **MgO** (`CBM - 0.05 eV`, `tricubic_hermite`, `sub=12`) | `1.452e-13` | `3.551e-14` | `2.453e-13` |
| **MgO** (`CBM + 0.15 eV`, `tricubic_hermite`, `sub=12`) | `1.499e-13` | `1.100e-13` | `1.504e-13` |
