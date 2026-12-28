# NEGF Stage 4A + 4B-1 Design Specification: Non-Orthogonal Overlap $S(\mathbf{R}) \ne I$ & Collinear Spin-Resolved Transport / TMR (Issue `#222`)

- **Status:** Frozen pre-run design specification (frozen BEFORE viewing any Stage 4A/4B-1 solver output).
- **Written by:** `negf-spec-lean` (Antigravity, Lane A specification & Lean 4 formal verification).
- **Relates to:** Issue `#222`, Phase 1 (`docs/research/negf-phase1-design.md`, `#223`), P2a (`docs/research/negf-phase2-design.md`, ADR 0072), P2b (`docs/research/negf-phase2b-design.md`), P3 (`docs/research/negf-phase3-design.md`, `#237`), Stage 4C+4D-1D (`docs/research/negf-phase4-keldysh-scf-design.md`), Phase 4 roadmap (`docs/research/negf-phase4-roadmap.md`).
- **Worktree / Branch:** `/Volumes/990-2TB/Develop/baandi-negf-p4ab-nonortho-spin` (`feat/negf-phase4ab-nonortho-spin`, stacked on `39dd1496`).

---

## 1. Honest Scope & Architecture Boundary (ADR 0017)

### 1.1 Mandatory Model Provenance Tags
- **Stage 4A (`crates/dft-negf/src/nonortho.rs`):**
  ```rust
  pub const NONORTHO_MODEL_TAG: &str = "nonorthogonal_fixed_h_caroli_negf";
  ```
  Implements generalized non-orthogonal ($S(\mathbf{R}) \ne I$) two-terminal coherent Caroli transmission, real-space periodic $(H(\mathbf{R}), S(\mathbf{R}))$ principal-layer packing with single $1/g(\mathbf{R})$ degeneracy weighting, Bloch SPD overlap validation, generalized surface decimation with Dyson residual certification, and Löwdin congruence reduction.
- **Stage 4B-1 (`crates/dft-negf/src/collinear_spin.rs`):**
  ```rust
  pub const COLLINEAR_SPIN_MODEL_TAG: &str = "collinear_spin_no_soc_no_spin_flip";
  ```
  Implements collinear spin-resolved $(\uparrow, \downarrow)$ transport with strict $g_s = 1$ per spin channel across bulk (P2a), verified device junctions (P2b), and fixed-$H$ finite-bias Landauer $I(V)$ (P3), including spin polarizations $P_T(E), P_I(V)$ and Parallel/Antiparallel tunnel magnetoresistance ($\text{TMR}_{\text{opt}}, \text{TMR}_{\text{pess}}$).

### 1.2 Explicit Non-Claims
- **NOT non-collinear / SOC 2-spinor transport:** Spin-flip scattering, spin-orbit coupling, and $2N \times 2N$ spinor Hamiltonians remain explicitly deferred to Stage 4B-2 per [`docs/research/negf-phase4-roadmap.md`](negf-phase4-roadmap.md).
- **NOT self-consistent magnetic SCF / spin-torque:** Stage 4B-1 evaluates fixed-$H$ collinear spin channels (`fixed_h_landauer_non_self_consistent` per channel).
- **Crate boundary (ADR 0017):** Both `nonortho.rs` and `collinear_spin.rs` live inside `crates/dft-negf/src/` with zero file I/O, zero `serde`, zero CLI, and zero logging. Phase 1 `crates/dft-negf/src/greens.rs` and `crates/dft-negf/src/two_terminal.rs` remain completely **unchanged**.

---

## 2. Stage 4A — Non-Orthogonal Overlap $S(\mathbf{R}) \ne I$ Mathematical Contract

### 2.1 Data Structures & Fail-Closed Validation
1. **Non-orthogonal semi-infinite lead (`NonOrthoLead`):**
   - Hermitian on-site blocks $H_{00}, S_{00} \in \mathbb{C}^{n \times n}$ ($H_{00}^\dagger = H_{00}$, $S_{00}^\dagger = S_{00}$, $S_{00} \succ \tau_S I$).
   - Rightward inter-cell blocks $H_{01} = \langle m | H | m+1 \rangle$, $S_{01} = \langle m | S | m+1 \rangle \in \mathbb{C}^{n \times n}$.
   - **Fail-closed Bloch SPD validation:** On a uniform 1D Bloch sampling grid $k_t \in [0, 2\pi)$ (default $N_k = 64$ points, plus exact $k_t \in \{0, \pi\}$), every Bloch overlap matrix
     $$S(k_t) = S_{00} + S_{01} e^{+i k_t} + S_{01}^\dagger e^{-i k_t}$$
     must satisfy $\lambda_{\min}(S(k_t)) > \tau_S$ (default $\tau_S = 10^{-8}$); otherwise fail closed with `NonOrthoError::OverlapNotPositiveDefinite`.
2. **Non-orthogonal two-terminal system (`NonOrthoSystem`):**
   - `device_h`, `device_s` ($N_D \times N_D$, both Hermitian, $\lambda_{\min}(S_D) > \tau_S$).
   - `left: NonOrthoLead`, `v_ld_h`, `v_ld_s` ($n_L \times N_D$, representing $\langle -1 | H | D \rangle$, $\langle -1 | S | D \rangle$).
   - `right: NonOrthoLead`, `v_dr_h`, `v_dr_s` ($N_D \times n_R$, representing $\langle D | H | 1 \rangle$, $\langle D | S | 1 \rangle$).
3. **Periodic real-space pair (`NonOrthoRealSpaceHamiltonian`):**
   - Shares the exact ADR 0059 / ADR 0060 / P2a convention: Bloch phase $e^{+i 2\pi \mathbf{k}\cdot\mathbf{R}}$, single $1/g(\mathbf{R})$ degeneracy weight applied ONCE to **both** $H(\mathbf{R})$ and $S(\mathbf{R})$, fail-closed Hermiticity $H(-\mathbf{R}) = H(\mathbf{R})^\dagger$, $S(-\mathbf{R}) = S(\mathbf{R})^\dagger$, symmetric $g(-\mathbf{R}) = g(\mathbf{R})$, and exact principal-layer packing $n_{\text{PL}} = \max(1, \max |R_t|)$ (taking the union of hopping ranges of $H$ and $S$ so zero terms are dropped by default!).
   - Transverse folding at $\mathbf{k}_\perp$:
     $$H_{1\text{D}}(R_t; \mathbf{k}_\perp) = \sum_{\mathbf{R}_\perp} \frac{1}{g(R_t, \mathbf{R}_\perp)} H(R_t, \mathbf{R}_\perp)\,e^{+i 2\pi \mathbf{k}_\perp\cdot\mathbf{R}_\perp}, \qquad S_{1\text{D}}(R_t; \mathbf{k}_\perp) = \sum_{\mathbf{R}_\perp} \frac{1}{g(R_t, \mathbf{R}_\perp)} S(R_t, \mathbf{R}_\perp)\,e^{+i 2\pi \mathbf{k}_\perp\cdot\mathbf{R}_\perp}.$$
   - Generalized folded-band eigenvalue gate: eigenvalues of $(H_{\text{PL}}(n_{\text{PL}} k_t), S_{\text{PL}}(n_{\text{PL}} k_t))$ match direct generalized Fourier eigenvalues of $(H(\mathbf{R}), S(\mathbf{R}))$ at $k_t + 2\pi m / n_{\text{PL}}$ ($m = 0, \dots, n_{\text{PL}} - 1$) to $\le 10^{-10}$.

### 2.2 Critical Sign Contract: Asymmetric $K(z) = z S - H$ Surface Decimation
**CRITICAL:** For complex retarded energy $z = E + i\eta$ ($\eta > 0$), the block-tridiagonal operator $K(z) = z S - H$ has blocks:
$$K_{00}(z) = z S_{00} - H_{00}, \qquad K_{01}(z) = z S_{01} - H_{01}, \qquad K_{10}(z) = z S_{01}^\dagger - H_{01}^\dagger.$$
Notice that when $S_{01} \ne 0$ and $\eta > 0$, $K_{10}(z) \ne K_{01}(z)^\dagger$ (because $K_{01}(z)^\dagger = \bar{z} S_{01}^\dagger - H_{01}^\dagger$ flips the sign of $i\eta S_{01}^\dagger$!). Therefore, non-orthogonal surface decimation MUST treat `alpha` and `beta` as **independent non-adjoint matrices** (never setting `beta = adjoint(alpha)`!):

- **Right lead** (surface cell `1`, outward `1 -> 2`):
  `eps_s = K_00(z)`, `eps = K_00(z)`, `alpha = K_01(z) = z S_R01 - H_R01`, `beta = K_10(z) = z S_R01^H - H_R01^H`.
- **Left lead** (surface cell `-1`, outward `-1 -> -2`):
  `eps_s = K_00(z)`, `eps = K_00(z)`, `alpha = K_10(z) = z S_L01^H - H_L01^H`, `beta = K_01(z) = z S_L01 - H_L01`.
- **Exact generalized Lopez Sancho–Rubio iteration** (eliminating odd cells from $K(z)$ directly):
  At each step:
  $$g_b = \varepsilon^{-1}, \qquad a_g = \alpha\,g_b, \qquad b_g = \beta\,g_b,$$
  $$\varepsilon_s \leftarrow \varepsilon_s - a_g\,\beta, \qquad \varepsilon \leftarrow \varepsilon - a_g\,\beta - b_g\,\alpha,$$
  $$\alpha \leftarrow -a_g\,\alpha, \qquad \beta \leftarrow -b_g\,\beta.$$
  (Check at $S_{00} = I, S_{01} = 0$: reproduces Phase 1 `greens::surface_green` identically!)
  Converged when $\max(\|\alpha\|_F, \|\beta\|_F) / \max(\|\alpha_0\|_F, \|\beta_0\|_F, \text{MIN\_POSITIVE}) < \text{tol}$, yielding $g = \varepsilon_s^{-1}$.
- **Fail-closed generalized surface Dyson residual gate:**
  $$r_{\text{Dyson}} = \frac{\big\|\big(K_{00}(z) - K_{\text{out}}(z)\,g\,K_{\text{in}}(z)\big) g - I\big\|_F}{\sqrt{n}} \le \text{dyson\_tol} \quad (\text{default } 10^{-8}).$$

### 2.3 Generalized Self-Energies, Resolvent, Ward Identity & Caroli Transmission
- **Lead self-energies** (using $+z$ on both coupling blocks):
  $$\Sigma_L(z) = (z S_{LD}^\dagger - V_{LD}^\dagger)\,g_L(z)\,(z S_{LD} - V_{LD}), \qquad \Sigma_R(z) = (z S_{DR} - V_{DR})\,g_R(z)\,(z S_{DR}^\dagger - V_{DR}^\dagger).$$
  (Check at $S_{LD} = 0, S_{DR} = 0$: reduces to $+V_{LD}^\dagger g_L V_{LD}$ and $+V_{DR} g_R V_{DR}^\dagger$ matching Phase 1 `two_terminal.rs` 1:1!)
- **Broadenings:** $\Gamma_L(z) = i(\Sigma_L(z) - \Sigma_L(z)^\dagger)$, $\Gamma_R(z) = i(\Sigma_R(z) - \Sigma_R(z)^\dagger)$.
- **Retarded device Green function:**
  $$G^R(z) = \big(z S_D - H_D - \Sigma_L(z) - \Sigma_R(z)\big)^{-1}, \qquad G^A(z) = (G^R(z))^\dagger.$$
- **Exact generalized Ward identity** (at arbitrary $\eta \in \mathbb{R}$):
  $$A(z) := i\big(G^R(z) - G^A(z)\big) = G^R(z)\,\big(\Gamma_L(z) + \Gamma_R(z) + 2\eta S_D\big)\,G^A(z).$$
- **Generalized Caroli transmission** (identical trace formula with NO extra $S_D$ factors!):
  $$T(E) = \operatorname{Re}\operatorname{Tr}\!\big[\Gamma_L(z)\,G^R(z)\,\Gamma_R(z)\,G^A(z)\big].$$
- **Exact congruence / Löwdin invariance:** For ANY invertible matrices $P_D, P_L, P_R$ (including Löwdin $P_X = S_{X,00}^{-1/2}$ when inter-cell overlap vanishes, or arbitrary non-unitary invertible basis changes even when $S_{01}, S_{LD}, S_{DR} \ne 0$!), transforming $M \mapsto P^\dagger M P$ preserves $T(E)$ **identically** (proved in Lean 4 `BaandiMath.NegfNonOrthoSpin` Section N1).

---

## 3. Stage 4B-1 — Collinear Spin-Resolved Transport & TMR Contract

### 3.1 Core Types & Strict Single-Spin Convention (`g_s = 1`)
- `SpinResolved<T> { pub up: T, pub down: T }` — generic container for paired spin-up / spin-down inputs (`RealSpaceHamiltonian`, `DeviceJunctionSpec`, `TwoTerminalSystem`, or `NonOrthoSystem`) and outputs.
- **No double-counting invariant:** Every spin-resolved P3 Landauer I–V or conductance call internally forces `spin_degeneracy = 1` on BOTH `up` and `down` channels (if a caller passes a `LandauerIvConfig` with `spin_degeneracy != 1` to a spin-resolved API, fail closed with `CollinearSpinError::InvalidSpinDegeneracy` rather than silently overwriting or double-counting!).
- **Observables:**
  - Transmission at energy $E$:
    $$T_{\text{tot}}(E) = T_\uparrow(E) + T_\downarrow(E), \qquad P_T(E) = \begin{cases}\dfrac{T_\uparrow(E) - T_\downarrow(E)}{T_\uparrow(E) + T_\downarrow(E)} & \text{if } T_\uparrow + T_\downarrow > \tau_{\text{pol}}, \\ \text{None} & \text{otherwise.}\end{cases}$$
  - Fixed-$H$ Landauer current & differential conductance at bias $V$:
    $$I_{\text{tot}}(V) = I_\uparrow(V) + I_\downarrow(V), \qquad G_{\text{tot}}(V) = G_\uparrow(V) + G_\downarrow(V), \qquad P_I(V) = \begin{cases}\dfrac{I_\uparrow(V) - I_\downarrow(V)}{I_\uparrow(V) + I_\downarrow(V)} & \text{if } |I_\uparrow + I_\downarrow| > \tau_{\text{pol}}, \\ \text{None} & \text{otherwise.}\end{cases}$$
  - **Magnetic Tunnel Junction TMR** (`compute_tmr`, `mtj_landauer_tmr`):
    Given paired Parallel (`P`) and Antiparallel (`AP`) spin-resolved currents $(I_P, I_{AP})$ (or linear-response zero-bias conductances $(G_P, G_{AP})$):
    $$\text{TMR}_{\text{opt}} = \frac{I_P - I_{AP}}{I_{AP}} \quad (\text{fail closed if } |I_{AP}| \le \tau_{\text{tmr}}), \qquad \text{TMR}_{\text{pess}} = \frac{I_P - I_{AP}}{I_P + I_{AP}} \quad (\text{fail closed if } |I_P + I_{AP}| \le \tau_{\text{tmr}}).$$
    For curve outputs that include $V = 0$ (where $I_P(0) = I_{AP}(0) = 0$), finite-bias points report `Option` / typed `TmrPoint` alongside the well-defined zero-bias **linear-response conductance TMR** from $(G_P(T), G_{AP}(T))$, while the standalone `compute_tmr(i_p, i_ap, tol)` helper fails closed with `CollinearSpinError::ZeroDenominator` whenever the denominator is at or below `tol`!

---

## 4. Frozen Verification Plan: Dev Gates 1–5 & Separate Frozen Holdouts P4AB-A / P4AB-B

All tolerances below are **frozen before implementation or execution**. Dev tests (`dev1_`..`dev5_`) must pass 100% BEFORE executing holdout tests (`holdout_p4ab_`).

### 4.1 Dev Gates (`crates/dft-negf/tests/nonortho_spin.rs`)

| Gate | Test System & Parameters | Exact Oracle / Invariant | Frozen Tolerance |
| --- | --- | --- | --- |
| **Dev 1** | **Exact 1D non-orthogonal chain & barrier ($S_{01} = s \ne 0$, $S_{DD} = s_D \ne 1$):** $\varepsilon_0 = 0.2$, $t = -1.0$, $s = 0.25$ ($|s| < 1/2$), bulk band $E(k) = (\varepsilon_0 + 2t\cos k)/(1 + 2s\cos k) \in [-1.2, 4.4]$; tested pristine ($U = 0, s_D = 1$) AND with barrier ($U = 0.7, s_D = 1.15$), $\eta = 10^{-10}$. | Pristine: $T(E) = 1$ inside band, $T(E) = 0$ outside band. Impurity: exact analytic wave-matching oracle $T_{\text{exact}}(E) = \frac{4(t - E s)^2 \sin^2 k}{4(t - E s)^2 \sin^2 k + (U + E(1 - s_D))^2}$ across 7 interior energies! | Pristine $\le 10^{-8}$; analytic impurity oracle $\le 10^{-9}$ |
| **Dev 2** | **Gold-standard Löwdin orthogonalization & general congruence invariance:** (a) 2-orbital 3-site device with full off-diagonal SPD $S_D \ne I$, $S_{L,00}, S_{R,00} \ne I$ ($S_{01} = 0$) compared against Phase 1 orthonormal `TwoTerminalSystem` via $\tilde{H} = S^{-1/2} H S^{-1/2}$; (b) 2-orbital system WITH nonzero $S_{01}, S_{LD}, S_{DR} \ne 0$ compared before and after a non-unitary invertible basis transform $P_D, P_L, P_R$. | Identical Caroli transmission $T(E)$ between `NonOrthoSystem` and Löwdin orthonormal Phase 1 `TwoTerminalSystem`, and under arbitrary invertible congruence $P_D, P_L, P_R$; generalized Ward residual check. | $|T_{\text{nonortho}} - T_{\text{Lowdin}}| \le 10^{-10}$, $|T(P) - T(I)| \le 10^{-10}$, `ward <= 1e-8` |
| **Dev 3** | **Real-space periodic `(H(R), S(R))` packing + folded-band gate + fail-closed SPD:** 2-orbital 1D chain with $|R_t| \le 2$ ($n_{\text{PL}} = 2$), single $1/g(R)$, nonzero $S(R)$ up to $|R_t| = 2$; plus negative controls (non-SPD $S(k)$ with $|s| = 0.6 > 1/2$, non-Hermitian $S(R)$, asymmetric $g(R)$). | Folded generalized eigenvalues of $(H_{\text{PL}}(2 k_t), S_{\text{PL}}(2 k_t))$ match direct $(H(R), S(R))$ eigenvalues at $k_t, k_t + \pi$; bulk $T(E)$ matches exact integer channel count; all 3 negative controls fail closed. | Folded bands $\le 10^{-10}$, bulk $T(E)$ $\le 10^{-8}$, 3/3 negative controls `Err` |
| **Dev 4** | **Collinear spin non-magnetic reduction & fail-closed guards:** Identical $H_\uparrow = H_\downarrow$ on a 5-site barrier junction (P2b/P3) at $k_B T = 0.03$, $V \in \{-0.4, 0.0, 0.4\}$, $\alpha_V = 0.5$. | $T_{\text{tot}} = 2 T_\uparrow$, $I_{\text{tot}}(V) = I_{g_s=2}^{\text{P3}}(V)$, $G_{\text{tot}}(V) = G_{g_s=2}^{\text{P3}}(V)$, $P_T = P_I = 0$, $\text{TMR}_{\text{opt}} = \text{TMR}_{\text{pess}} = 0$; fail-closed `InvalidSpinDegeneracy` when `g_s = 2` passed to spin API, and `ZeroDenominator` on `compute_tmr(1.0, 0.0)`. | Reduction $\le 10^{-13}$, $|P|, |\text{TMR}| \le 10^{-13}$, fail-closed guards `Err` |
| **Dev 5** | **Stoner-split ferromagnetic MTJ (`P` vs `AP`):** 1D leads with exchange splitting $\Delta_{\text{ex}} = 1.4$ ($\varepsilon_\uparrow = -0.7, \varepsilon_\downarrow = +0.7$, $t = -1.0$) separated by a 3-site tunnel barrier ($U_B = 2.0$), `P` (L=$\uparrow/\downarrow$, R=$\uparrow/\downarrow$) vs `AP` (L=$\uparrow/\downarrow$, R=$\downarrow/\uparrow$), $E_F = 0.0$, $k_B T = 0.03$, $V \in \{-0.3, 0.0, +0.3\}$, $\alpha_V = 0.5$. | Exact positive TMR ($\text{TMR}_{\text{opt}} > 0$, $\text{TMR}_{\text{pess}} = \frac{\text{TMR}_{\text{opt}}}{2 + \text{TMR}_{\text{opt}}}$), exact `P` and `AP` current antisymmetry $|I_X(-V) + I_X(V)| \le 10^{-12}$, $|P_T| \le 1$, $|P_I| \le 1$, and exact half-metal channel-count check in the band-gap energy window ($T_\downarrow = 0 \implies P_T = +1$ in bulk lead!). | Antisymmetry $\le 10^{-12}$, TMR algebraic identity $\le 10^{-13}$, positive TMR & $|P| \le 1$ |

### 4.2 Frozen Holdouts (`holdout_p4ab_*` in `crates/dft-negf/tests/nonortho_spin.rs`)

| Holdout | Test System & Parameters | Frozen Pass Criteria |
| --- | --- | --- |
| **Holdout P4AB-A** | **2D transverse-folded non-orthogonal lattice (`H(R), S(R)`) with `4x4` $\mathbf{k}_\perp$ mesh + 2-orbital basis:** 2-orbital square-lattice tight-binding + non-orthogonal overlap ($S_{00} \ne I$, nearest-neighbor $S_x, S_y \ne 0$ along both transport and transverse axes, strictly SPD at all $\mathbf{k}$), verified via folded generalized bands AND Löwdin Bloch diagonalization at every $\mathbf{k}_\perp$ plus pristine $\mathbf{k}_\perp$-averaged bulk transmission $T_{\text{avg}}(E)$. | Folded generalized bands vs direct Fourier $(H(\mathbf{R}), S(\mathbf{R}))$ $\le 10^{-10}$ across all 16 $\mathbf{k}_\perp$ points; Löwdin Bloch eigenvalues $\tilde{H}(\mathbf{k}) = S(\mathbf{k})^{-1/2} H(\mathbf{k}) S(\mathbf{k})^{-1/2}$ match to $\le 10^{-10}$; `T_avg(E)` matches exact $\mathbf{k}_\perp$-averaged propagating channel count from Bloch dispersion to $\le 10^{-7}$ and satisfies `0 <= T_avg <= max_k N_ch`. |
| **Holdout P4AB-B** | **Asymmetric Stoner-split Fe-like MTJ with bias-dependent TMR & non-orthogonal barrier:** Asymmetric 4-site barrier ($[1.8, 2.2, 2.0, 1.6]$), exchange-split leads ($\Delta_L = 1.6, \Delta_R = 1.2$), $E_F = 0.1$, $k_B T = 0.04$ (with explicit lead band-edge quadrature breakpoints `[-1.4, -1.2, 1.2, 1.4]`), $V \in \{-0.4, -0.2, 0.0, +0.2, +0.4\}$, $\alpha_V = 0.5$, comparing `P` vs `AP` finite-bias I–V and linear-response conductance TMR. | Exact antisymmetry $|I_P(-V) + I_P(V)| \le 10^{-12}$ and $|I_{AP}(-V) + I_{AP}(V)| \le 10^{-12}$; $V \cdot I_P(V) \ge 0$, $V \cdot I_{AP}(V) \ge 0$; $|P_I(V)| \le 1$; $\text{TMR}_{\text{opt}}(V) > 0$ and $\text{TMR}_{\text{pess}}(V) = \frac{\text{TMR}_{\text{opt}}(V)}{2 + \text{TMR}_{\text{opt}}(V)}$ to $\le 10^{-13}$; zero-bias $I(V)/V \to G(T)$ matching conductance $\text{TMR}_{\text{opt}}(G)$ to $\le 10^{-7}$ as $V \to 0$. |

---

## 5. Level-1 Lean 4 Formal Verification Scope (`BaandiMath.NegfNonOrthoSpin`)

The companion Lean 4 module [`formal/BaandiMath/BaandiMath/NegfNonOrthoSpin.lean`](../../formal/BaandiMath/BaandiMath/NegfNonOrthoSpin.lean) proves the core algebraic, spectral, congruence, and spin-transport theorems (zero `sorry`, zero `admit`, zero custom axioms, `{propext, Classical.choice, Quot.sound}` only):
- **Section N1 (Non-Orthogonal Congruence & Löwdin Invariance):** Exact generalized resolvent congruence $(z (P^\dagger S P) - P^\dagger H P - P^\dagger \Sigma P)^{-1} = P^{-1} (z S - H - \Sigma)^{-1} (P^\dagger)^{-1}$, exact broadening congruence $\tilde{\Gamma}_X = P^\dagger \Gamma_X P$, exact generalized Caroli transmission invariance $\operatorname{Tr}[\tilde{\Gamma}_L \tilde{G}^R \tilde{\Gamma}_R \tilde{G}^A] = \operatorname{Tr}[\Gamma_L G^R \Gamma_R G^A]$ for ANY invertible $P$ (including Löwdin $P = S^{-1/2}$!), and exact generalized Ward identity $A = G^R(\Gamma_L + \Gamma_R + 2\eta S_D)G^A$.
- **Section N2 (1D Non-Orthogonal Bloch Overlap SPD & Dispersion Boundedness):** For $|s| < 1/2$, $1 + 2s\cos k \ge 1 - 2|s| > 0$ for all $k \in \mathbb{R}$, hence $E(k) = (\varepsilon_0 + 2t\cos k)/(1 + 2s\cos k)$ is everywhere finite and bounded by $|E(k)| \le (|\varepsilon_0| + 2|t|)/(1 - 2|s|)$; and Bloch overlap $S(k) = S_{00} + S_{01} e^{ik} + S_{01}^\dagger e^{-ik}$ is Hermitian for Hermitian $S_{00}$.
- **Section N3 (Collinear Spin Additivity, Non-Magnetic Reduction, Polarization Bounds & TMR Identities):** Exact additivity $I_{\text{tot}} = I_\uparrow + I_\downarrow$, non-magnetic reduction ($T_\uparrow = T_\downarrow \implies T_{\text{tot}} = 2 T_\uparrow, P_T = 0$), exact polarization bound $|P| \le 1$ whenever both channels share a sign ($a, b \ge 0$ or $a, b \le 0$ with $a + b \ne 0$), bias-reversal parity of $P_I(-V) = P_I(V)$ when $I_\sigma(-V) = -I_\sigma(V)$, exact Jullière identity $\text{TMR}_{\text{pess}} = \text{TMR}_{\text{opt}} / (2 + \text{TMR}_{\text{opt}})$, and non-magnetic TMR vanishing ($I_P = I_{AP} \implies \text{TMR}_{\text{opt}} = \text{TMR}_{\text{pess}} = 0$).

---

## 6. Post-Run Amendments Log

*(None — frozen specification.)*
