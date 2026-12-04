# Transport T1 Validation Report: 3D Bulk CRTA Linearized Boltzmann Transport

- **Base commit:** `96d06ba4` (`main`)
- **Specification:** ADR 0071 ([`docs/decisions/0071-transport-crta-t1.md`](../decisions/0071-transport-crta-t1.md))
- **Scope:** Non-magnetic, norm-conserving (NC), pure plane-wave, serial high-precision NSCF -> CRTA linearized Boltzmann transport (`baandi transport`).
- **Out of scope / unsupported in T1:** Collinear/non-collinear spin, USPP/PAW, `[mixed_basis]`, `[solvation]`, `[embedding]`, `[hubbard]`, fixed-$\mu$ grand-canonical SCF, MPI multi-rank execution, band-plot k-paths, symmetry-reduced k-meshes, transport-significant degeneracies/near-degeneracies, Fourier/Wannier interpolation, electron–phonon scattering, NEGF, and relaxation-time $\tau$ prediction.

---

## 1. Level-1 Formal Verification (Lean 4)

Module: [`formal/BaandiMath/BaandiMath/Transport.lean`](../../formal/BaandiMath/BaandiMath/Transport.lean) (pinned `leanprover/lean4:v4.36.0`).

| Lean Theorem | Formal Guarantee (over `ℝ`) | Rust Enforcement / Boundary |
| --- | --- | --- |
| `minusDfDe_pos`, `minusDfDe_eq_logistic` | Overflow-safe `t / (kT * (1 + t)^2)` equals `(1/kT) f (1 - f) > 0` for `kT > 0`. | `dft_response::transport::minus_df_de_au`; `f64` underflow clamped to `0` for `|x| > 700`. |
| `moment_symm` | $L_m^T = L_m$ for all $m \in \mathbb{N}$. | `accumulate_moments_from_pairs` accumulates upper triangle and mirrors symmetrically. |
| `moment_even_psd`, `moment_zero_psd`, `sigma_over_tau_psd` | $u^T L_{2k} u \ge 0$ and $\sigma/\tau = e^2 L_0 \succeq 0$ under $\Omega > 0$, $w_i \ge 0$, $(-\partial f/\partial\varepsilon)_i \ge 0$. | Enforced by positive volume/weight guards; audited numerically by `symmetric_eigh`. |
| `moment_zero_quad_eq_zero_iff` | Under strictly positive weights and thermal factors, $u^T L_0 u = 0 \iff \forall i,\, u \cdot v_i = 0$. | Rust enforces $\lambda_{\min}(L_0) / \lambda_{\max}(L_0) > \text{rcond}$ (default `1e-12`). |
| `schur_complement_symm`, `schur_complement_quad_form`, `schur_complement_psd` | Whenever $L_0 X = L_1$, $K = L_2 - L_1 X$ is symmetric and $u^T K u = \frac{2}{\Omega}\sum_i w_i (-\partial f/\partial\varepsilon)_i (\delta_i (u\cdot v_i) - (Xu)\cdot v_i)^2 \ge 0$. | `solve_onsager_moments` solves $L_0 X = L_1$ via `RealCholesky` (never forms $L_0^{-1}$) and reports `l0_solve_rel_residual` and `schur_max_asymmetry_au`. |

> **Scope note:** Lean proofs certify exact real-number algebraic identities under explicit hypotheses only. They do **not** validate Rust floating-point arithmetic, DFT Hamiltonian construction, k-mesh convergence, or material results. Static scan passed (`bash scripts/check_lean.sh` `[static-scan] OK`, 0 `sorry`/`admit`/custom `axiom`); full `lake build` + `#print axioms` audit is executed in GitHub Actions CI (`baandi-pr-checks.yml`, `lean` job) since `elan`/`lake` is not installed on the local Mac host.

---

## 2. Independent Analytic & Anisotropic Matrix Oracles (`dft-response`)

Command:
```bash
cargo test -p dft-response --test transport -- --nocapture
```

### 2.1 Analytic 3D Parabolic Electron Band

Parameters: $m^* = 0.5\,m_e$, $\mu - E_c = 0.2\text{ eV}$, $T = 300\text{ K}$, cubic cell $a = 15.0\text{ Bohr}$, uniform full-BZ $48^3$ mesh (BZ face at $1.194\text{ eV} \approx 38.5\,k_B T$ above $\mu$, aliasing $< 2\times 10^{-17}$).

| Quantity | BAANDI CRTA (`48^3`) | Analytic Fermi–Dirac Integral | Relative Error |
| --- | --- | --- | --- |
| $\sigma/\tau$ ($\text{S}/(\text{m}\cdot\text{s})$) | `8.263688e18` | `8.263654e18` | `+4.1e-6` |
| Drude identity $n e^2 / m^*$ ($\text{S}/(\text{m}\cdot\text{s})$) | `8.263688e18` | `8.263657e18` (from discrete $n$) | `+3.8e-6` |
| Seebeck $S$ ($\mu\text{V/K}$) | `-53.249919` | `-53.248057` | `+3.5e-5` (`-0.0019 uV/K`) |
| $\kappa_e/\tau$ ($\text{W}/(\text{m}\cdot\text{K}\cdot\text{s})$) | `5.765390e13` | `5.765373e13` | `+3.0e-6` |

All three diagonal components agree to `< 1e-13` relative and off-diagonals are `< 1e-13` relative.

### 2.2 Anisotropic 5-Pair Matrix Test (Multiplication Order & Transpose Check)

Inputs (common factor `1`, weights `1`):
$((1,0,0), -1)$, $((1,1,0), 1)$, $((0,1,0), 2)$, $((0,0,1), -1)$, $((0,0,1), 1)$.

- Computed $-e T S = L_0^{-1} L_1 = \frac{1}{3}\begin{pmatrix}-1 & -1 & 0\\ 2 & 5 & 0\\ 0 & 0 & 0\end{pmatrix}$ — max entrywise error `< 1e-14`, confirming non-symmetry $S_{xy} \neq S_{yx}$ and exact solve order $L_0 X = L_1$.
- Computed $T\kappa_e/\tau = L_2 - L_1 X = \frac{1}{3}\begin{pmatrix}4 & -2 & 0\\ -2 & 1 & 0\\ 0 & 0 & 6\end{pmatrix}$ — max entrywise error `< 1e-14`, `l0_solve_rel_residual < 1e-14`, `schur_max_asymmetry_au < 1e-14`.

### 2.3 Guard & Negative Tests

Verified in `dft-response/tests/transport.rs`, `dft-engine/tests/transport.rs`, and `dft-cli/tests/transport_t1.rs`:
- Rejects band-plot k-paths (zero weights, 1D non-uniform equal-weight path, multi-segment $\Gamma \to X \to M$, `[bands]` without `[transport].k_mesh`).
- Rejects time-reversal-reduced k-meshes and weights not summing to 1.
- Rejects spin-polarized densities, USPP/PAW, `[mixed_basis]`, `[solvation]`, `[embedding]`, `[hubbard]`, and MPI `ranks > 1`.
- Reports explicit `insufficient_bands` / `singular_l0` reason with `null` JSON / empty CSV numeric fields instead of numbers.
- Aborts with full diagnostic on transport-significant degeneracies while permitting thermally inactive deep-core / high-empty degeneracies (such as Na $2p$ at $-25\text{ eV}$).

---

## 3. Real Material Validation: Bulk bcc Na

### 3.1 Input and Provenance

- **Structure:** Primitive bcc Na, $a = 4.225\text{ \AA}$ ($\mathbf{a}_1 = \frac{a}{2}(-1,1,1)$, $\mathbf{a}_2 = \frac{a}{2}(1,-1,1)$, $\mathbf{a}_3 = \frac{a}{2}(1,1,-1)$, $\Omega = 254.509\text{ Bohr}^3$, 1 atom at fractional `(0, 0, 0)`).
- **Pseudopotential:** PseudoDojo NC scalar-relativistic PBE `Na.upf` (`z_valence = 9`, `core_correction = F`, 4 projectors: $2\times s$, $2\times p$; SHA-256 `9451b6a1be0db8045279837afd86635a030ebbd1499275565df434053fbfbbb5`; external, never committed).
- **SCF:** PBE, `kgrid = [8, 8, 8]`, `kshift = [0.5, 0.5, 0.5]` (time-reversal reduced), Fermi–Dirac smearing `0.1 eV`, `band_cap = 12`.
  - At `ecutwfc = 30 Ha` (`60 Ry`): $E_{\text{tot}} = -45.7000246545\text{ Ha}$ (7 iterations).
  - At `ecutwfc = 20 Ha` (`40 Ry`): $E_{\text{tot}} = -45.3186160419\text{ Ha}$ (6 iterations).
- **NSCF:** `bands = 10`, `band_solver = "davidson"`, fresh residual certificate `<= 1e-10 Ha` (observed max residual `<= 9.99e-11 Ha` across all meshes).

### 3.2 Hellmann–Feynman Velocity Verification on Fixed Converged Na Hamiltonian & Identical PW Set

Command:
```bash
DFT_NC_DIR=/path/to/pseudodojo/ex cargo test --release -p dft-engine --test transport bulk_na -- --ignored --nocapture
```

Evaluated at two general k-points (`[0.19, 0.07, -0.13]` and `[0.29, -0.11, 0.23]`) across 14 non-degenerate bands (separation `> 5e-3 Ha`) at steps $h \in \{10^{-4}, 5\times 10^{-5}, 2.5\times 10^{-5}\}\text{ Bohr}^{-1}$ with `assert_eq!(miller(k +- h), miller(k))` enforcing the exact same PW vector set:

| Metric | Measured Value |
| --- | --- |
| Nonlocal commutator velocity share $|v_{\text{NL}}| / |v|$ | `4.524e-2` (`4.52%`) |
| Max relative error: full velocity vs central FD ($h = 2.5\times 10^{-5}\text{ Bohr}^{-1}$) | `6.134e-7` |
| Max relative error: full velocity vs Richardson $O(h^4)$ FD | `7.371e-11` |
| Max relative error: local-only velocity ($k+G$ without $i[V_{\text{NL}}, r]$) vs FD | `4.524e-2` |

### 3.3 Real-Crystal Degeneracy Guard Behavior on Bulk bcc Na

- At $T \in \{300, 500, 700\}\text{ K}$ ($\mu - E_F \in \{-0.2, 0.0, +0.2\}\text{ eV}$): bulk bcc Na's $3s$ Fermi surface lies strictly inside the first BZ with no active degeneracies; deep $2p$ triplets (~$-25\text{ eV}$) and upper BZ-boundary crossings (~$+2.3\text{ eV}$ above $E_F$) have relative thermal activity $< 10^{-11}$ and do not block evaluation.
- At $T = 1000\text{ K}$: the BZ-boundary band 5–6 crossing at `frac = [0.375, 0.375, -0.125]` ($E = 3.9115\text{ eV}$, `max_adjacent_gap = 1.30e-10 Ha`, `offdiag_velocity_norm = 0.418 Ha*Bohr`, `diag_velocity_spread = 0.483 Ha*Bohr`) enters the thermal window tail (`28.44 kBT`, `rel_thermal_activity = 6.84e-10 >= 1e-10`), and `baandi transport` stops cleanly with exit code 4 and full diagnostic rather than silently emitting gauge-dependent individual-band velocities.

### 3.4 Dense Uniform Full-BZ k-Mesh Convergence (`baandi transport`, `ecutwfc = 40 Ry`)

Command:
```bash
baandi --no-progress transport na_n{N}_ecut40ry.toml --output-dir out_n{N}_ecut40ry --export-bands bands_n{N}_ecut40ry.json
```

| Mesh ($N^3$) | $N_k$ | Max NSCF Residual (Ha) | $T$ (K) | $E_F$ (eV) | $\sigma/\tau$ ($\text{S}/(\text{m}\cdot\text{s})$) | $S$ ($\mu\text{V/K}$) | $\kappa_e/\tau$ ($\text{W}/(\text{m}\cdot\text{K}\cdot\text{s})$) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `8^3` | 512 | `9.98e-11` | 300 | `1.741759` | `1.587041e21` | `-190.70` | `4.950470e14` |
| `12^3` | 1728 | `9.95e-11` | 300 | `1.566139` | `1.375607e21` | `+65.13` | `4.828371e15` |
| `16^3` | 4096 | `9.98e-11` | 300 | `1.611698` | `9.372666e20` | `+13.04` | `3.338487e15` |
| `20^3` | 8000 | `9.99e-11` | 300 | `1.603474` | `7.212118e20` | `+28.48` | `4.537731e15` |
| `8^3` | 512 | `9.98e-11` | 700 | `1.682387` | `1.039722e21` | `-98.28` | `1.585525e16` |
| `12^3` | 1728 | `9.95e-11` | 700 | `1.579681` | `9.958257e20` | `+20.43` | `1.010936e16` |
| `16^3` | 4096 | `9.98e-11` | 700 | `1.615299` | `7.196394e20` | `+0.20` | `1.189705e16` |
| `20^3` | 8000 | `9.99e-11` | 700 | `1.613761` | `6.920887e20` | `+10.54` | `1.296974e16` |

(Also verified at `ecutwfc = 60 Ry` (`30 Ha`): `16^3` at 300 K gives `sigma/tau = 9.0228e20`, `S = +13.28 uV/K`, `kappa_e/tau = 3.3063e15`, showing identical k-mesh behavior.)

---

## 4. BoltzTraP2 (`v26.3.1`) Comparison and Error Separation

The exact BAANDI bulk bcc Na NSCF bands (`ecutwfc = 40 Ry`) were deduplicated to the `spglib` irreducible BZ (`29, 72, 145, 256` IBZ k-points for `8^3, 12^3, 16^3, 20^3`) and passed to `BoltzTraP2 26.3.1` (`sphere.get_equivalences`, `fite.fitde3D`, `fite.getBTPbands`, `bandlib.BTPDOS`, `bandlib.fermiintegrals`, `bandlib.calc_Onsager_coefficients`; training residual `<= 2.1e-6 meV`).

### 4.1 BoltzTraP2 Convergence vs Input k-Mesh and `lpfac` (`npts = 20000`)

| Input Mesh (IBZ) | `lpfac` (`interp_k`) | $T$ (K) | $E_F$ (eV) | $\sigma/\tau$ ($\text{S}/(\text{m}\cdot\text{s})$) | $S$ ($\mu\text{V/K}$) | $\kappa_e/\tau$ ($\text{W}/(\text{m}\cdot\text{K}\cdot\text{s})$) |
| --- | --- | --- | --- | --- | --- | --- |
| `8^3` (29) | 10 (`658,503`) | 300 | `1.636090` | `8.299741e20` | `-4.5933` | `6.173276e15` |
| `12^3` (72) | 10 (`2,248,091`) | 300 | `1.613117` | `7.555220e20` | `-4.1433` | `5.518738e15` |
| `16^3` (145) | 10 (`5,359,375`) | 300 | `1.617892` | `7.352142e20` | `-3.6867` | `5.393325e15` |
| `16^3` (145) | 20 (`10,503,459`) | 300 | `1.617895` | `7.353540e20` | `-3.6804` | `5.392368e15` |
| `20^3` (256) | 5 (`5,177,717`) | 300 | `1.620060` | `7.334895e20` | `-3.3106` | `5.383090e15` |
| `16^3` (145) | 10 (`5,359,375`) | 700 | `1.617173` | `7.361912e20` | `-8.5202` | `1.262255e16` |
| `20^3` (256) | 5 (`5,177,717`) | 700 | `1.619251` | `7.344777e20` | `-7.7187` | `1.259146e16` |

(Textbook free-electron reference for bcc Na at $a = 4.225\text{ \AA}$, $n = 2.652\times 10^{28}\text{ m}^{-3}$: $n e^2/m_e = 7.47\times 10^{20}\text{ S}/(\text{m}\cdot\text{s})$, $S_{\text{free}}(300\text{ K}) \approx -3.4\ \mu\text{V/K}$.)

### 4.2 Explicit Separation of Error Sources

| Error Component | Measurement Method | Measured Magnitude |
| --- | --- | --- |
| **1. BAANDI intrinsic solver & velocity error** | NSCF fresh residual certificate; Hellmann–Feynman Richardson FD on identical PW set; independent Python direct-sum check on BAANDI bands. | NSCF residual `<= 9.99e-11 Ha`; velocity Richardson FD rel err `7.37e-11`; CRTA moment/Cholesky/SI check vs Python `<= 2.1e-15` ($\sigma/\tau$), `<= 1.4e-13` ($S$), `<= 4.0e-14` ($\kappa_e/\tau$). |
| **2. BAANDI direct-mesh k-discretization error (no interpolation in T1)** | Direct full-BZ mesh convergence (`8^3 -> 20^3`) vs converged BoltzTraP2 `20^3` (`5.18M` k-pts). | At 300 K on `20^3`, $\Delta\varepsilon_k \approx v_F \Delta k \approx 0.75\text{ eV} \approx 29\,k_B T$: $\sigma/\tau$ agrees within `-1.67%` (`7.212e20` vs `7.335e20`), $\kappa_e/\tau$ within `-15.7%`, while the small odd moment $S$ (`-3.31 uV/K`) still oscillates (`+28.5 uV/K` at 300 K, `+10.5 uV/K` at 700 K) because direct-sum metal Seebeck at 300 K requires $\Delta\varepsilon_k \lesssim k_B T$. |
| **3. BoltzTraP2 Fourier interpolation error** | Evaluate BoltzTraP2's fitted Fourier series $(\tilde{\varepsilon}, \tilde{\mathbf{v}})$ from `8^3, 12^3, 16^3` IBZ directly against exact BAANDI DFT $(\varepsilon, \mathbf{v})$ on the `20^3` mesh (`3766` k-pts within $\pm 1\text{ eV}$ of $E_F$) and compute direct CRTA on the SAME `20^3` grid. | `8^3` fit: $\varepsilon$ RMSE `75.57 meV` (max `283.45 meV`), $v$ rel RMSE `20.5%`, shifting BoltzTraP2 $\sigma/\tau(300\text{ K})$ by `+13.2%`. `12^3` fit: $\varepsilon$ RMSE `31.42 meV`, $v$ rel RMSE `11.1%` (`+3.0%` on $\sigma/\tau$). `16^3` fit: $\varepsilon$ RMSE `12.98 meV` (max `48.68 meV`), $v$ rel RMSE `7.0%`; pure interpolation CRTA shift on the same `20^3` grid at 700 K is `-1.82%` ($\sigma/\tau$), `-0.70 uV/K` ($S$), `-1.61%` ($\kappa_e/\tau$). Driven by Gibbs ringing across BZ-boundary band 5/6 cusps. |
| **4. BoltzTraP2 DOS-binning error** | `BTPDOS` `npts` scan (`5000 -> 20000 -> 80000`) on `16^3` IBZ (`lpfac = 10`). | `< 0.02%` on $\sigma/\tau$, `< 0.05%` on $\kappa_e/\tau$, `0.09 uV/K` on $S(300\text{ K})$ (`-3.607 -> -3.687 -> -3.697 uV/K`). |

### 4.3 Conclusion for T1

BAANDI Transport T1's intrinsic physics and numerics—velocity operator with nonlocal commutator (`7.37e-11` Richardson FD), certified NSCF (`< 1e-10 Ha`), Onsager moment assembly, Cholesky linear solve $L_0 X = L_1$, SI conversions (`< 1e-13`), analytic 3D parabolic band (`< 4e-5`), anisotropic matrix order/transpose test (`< 1e-14`), and fail-closed degeneracy/band-window/singularity guards—are verified cleanly. On bulk bcc Na, direct full-BZ summation without interpolation converges $\sigma/\tau$ to within `1.7%` of BoltzTraP2 at `20^3`, while also demonstrating quantitatively why sharp room-temperature metallic Fermi surfaces require either very dense direct k-meshes ($\Delta\varepsilon_k \lesssim k_B T$) or future Wannier/Fourier interpolation (out of scope for T1) to converge the small odd Seebeck moment $S$.
