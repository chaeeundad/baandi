# NEGF Phase 3: Fixed-Hamiltonian Finite-Bias Landauer–Büttiker Current $I(V)$ and Differential Conductance $dI/dV$

- **Status:** Frozen design specification for BAANDI Issue `#222` Stage **P3** (branch `feat/negf-phase3-finite-bias`, stacked on P2b commit `16481763`), written and locked **before** running any P3 numerical code.
- **Written by:** `negf-spec-lean` (Antigravity, Lane A specification & Lean 4 formal verification).
- **Relates to:** [`docs/research/negf-phase1-design.md`](negf-phase1-design.md) (Phase 1 solver), [`docs/research/negf-phase2-design.md`](negf-phase2-design.md) (P2a bulk transport), [`docs/research/negf-phase2b-design.md`](negf-phase2b-design.md) (P2b device junction), [`docs/research/negf-phase3-formal-map.md`](negf-phase3-formal-map.md) (Level-1 Lean 4 proofs in `NegfLandauerIV.lean`), and [`docs/research/negf-phase4-roadmap.md`](negf-phase4-roadmap.md) (deferred Phase 4 self-consistent electrostatics, non-orthogonal overlap, spin/SOC roadmap).
- **Freeze rule:** Every item marked **frozen** below is locked prior to inspecting any P3 solver outputs. Changing a frozen convention, tolerance, or holdout definition requires a dated entry in Section 7 (**Amendments**) with exact before/after numbers.

---

## 1. Scientific Scope & Explicit Non-Self-Consistency Boundary (**frozen**)

Stage P3 implements **fixed-Hamiltonian (non-self-consistent) coherent Landauer–Büttiker finite-bias current $I(V, T_L, T_R)$ and differential conductance $dI/dV$** by integrating an energy-resolved transmission function $T(E)$ (from P2a bulk leads, P2b verified supercell junctions, or an arbitrary caller-provided `Fn(f64) -> Result<f64, _>`) against the Fermi–Dirac occupation difference $f_L(E) - f_R(E)$.

**Mandatory scientific honesty boundary (frozen):**
- P3 assumes $T(E)$ is **independent of bias voltage $V$** (rigid-band / fixed-Hamiltonian approximation: no bias-induced Hartree electrostatic potential drop across the scattering region, no nonequilibrium charge redistribution $\delta\rho_{\text{neq}}$, no open-boundary DFT self-consistency).
- Every P3 output record (Rust struct metadata and CLI JSON/CSV headers) MUST carry the explicit provenance tag:
  `model = "fixed_h_landauer_non_self_consistent"`.
- Self-consistent Poisson–NEGF electrostatics, open-boundary DFT, non-orthogonal basis $S(\mathbf{R}) \ne I$, and non-collinear spin/SOC are explicitly out of scope for P3 and architected for future Phase 4 in [`docs/research/negf-phase4-roadmap.md`](negf-phase4-roadmap.md).

### Crate boundaries (ADR 0017)

| Crate | P3 Responsibility | Forbidden |
|---|---|---|
| `crates/dft-negf` | Pure numerical module `landauer_iv` (`pub mod landauer_iv;` in `lib.rs`): overflow-safe cancellation-free `fermi_dirac`, `fermi_diff`, `neg_fermi_deriv`, adaptive Gauss–Legendre quadrature ($T = 0$, $T > 0$, mixed $T_L / T_R$), error-estimate & budget fail-closed guards, linear-response $G(T)$ & finite-bias $dI/dV$, and wrappers integrating P2a `bulk_transmission` and P2b `device_transmission`. Unit-agnostic internally (computes energy-unit integral $\mathcal{J}$ and dimensionless $d\mathcal{J}/d\Delta\mu$, plus exact SI constants from 2019 SI definitions when converting Ha/eV). Phase 1 `greens.rs` and `two_terminal.rs` untouched. | Zero file I/O, zero `serde`, zero logging, zero new external crates (`deps = []` in `ownership.toml`). |
| `crates/dft-cli` | `baandi negf-iv` subcommand in `crates/dft-cli/src/negf.rs`: loads verified P2b `*_hr.dat` inputs (`eV` $\to$ `Ha` via `dft_units`), runs `landauer_iv` over a caller-specified bias grid (`--bias-ev` / sweep), converts to SI Amperes / Siemens and atomic units via `dft_units::dynamics`, and writes `negf_iv.json` + `negf_iv.csv` with `model = "fixed_h_landauer_non_self_consistent"`. | No quadrature or NEGF solver logic outside `dft-negf`. |

---

## 2. Mathematical Conventions & Physical Constants (**frozen**)

### 2.1 Chemical potentials, bias split, and sign convention

Given equilibrium Fermi energy $E_F$, applied energy bias $\Delta\mu = e V$ (in the energy unit of $E$), dimensionless bias-split parameter $\alpha_V \in [0, 1]$ (default symmetric $\alpha_V = 1/2$), and lead thermal energies $k_B T_L \ge 0$, $k_B T_R \ge 0$ (in the same energy unit):
$$
\mu_L = E_F + \alpha_V \Delta\mu, \qquad \mu_R = E_F - (1 - \alpha_V)\Delta\mu, \qquad \mu_L - \mu_R = \Delta\mu = e V.
$$
- **Positive-conductance Landauer sign convention (frozen):** Positive bias $\Delta\mu = \mu_L - \mu_R = e V > 0$ drives net electron particle flow $L \to R$ ($f_L(E) > f_R(E)$). Following the standard Landauer–Büttiker convention (Datta, TBtrans, Kwant), the reported electrical current $I(V)$ is positive for $V > 0$ so that $G = dI/dV \ge 0$ and power dissipation $V \cdot I(V) \ge 0$ whenever $T_L = T_R$ and $T(E) \ge 0$:
  $$
  \mathcal{J}(\Delta\mu, k_B T_L, k_B T_R) = \int_{-\infty}^{\infty} T(E)\,\big[f_L(E) - f_R(E)\big]\,dE,
  $$
  $$
  I(V, T_L, T_R) = \frac{g_s e}{h}\, \mathcal{J}_{\text{Joule}},
  \qquad
  \frac{dI}{dV}(V, T_L, T_R) = \frac{g_s e^2}{h} \, \frac{\partial \mathcal{J}}{\partial(\Delta\mu)}.
  $$
- **Spin-degeneracy factor $g_s \in \{1, 2\}$:** Explicit caller parameter, default `2` (spin-unpolarized); `1` for a single collinear spin channel (fail-closed if $g_s = 0$ or $g_s > 2$? Reject $g_s = 0$ fail-closed; accept any $g_s \in \{1, 2\}$).

### 2.2 Exact SI and Hartree atomic-unit conversions (matching `crates/dft-units/src/dynamics.rs`)

Using the exact 2019 SI constants in `dft_units::dynamics`:
- $e = 1.602\,176\,634 \times 10^{-19}\text{ C}$ (exact),
- $h = 6.626\,070\,15 \times 10^{-34}\text{ J}\cdot\text{s}$ (exact),
- $k_B = 1.380\,649 \times 10^{-23}\text{ J/K}$ (exact),
- $E_h / e = \text{HARTREE\_IN\_EV} = 27.211386245988\text{ V}$ (CODATA 2018 via `dft-units`),
- $k_B / E_h = \text{KB\_HA\_PER\_K} \approx 3.166\,811\,563\,455\,6 \times 10^{-6}\text{ Ha/K}$.

Derived conductance and current conversion factors:
- Single-spin conductance quantum: $G_{0,1} = \frac{e^2}{h} \approx 3.874\,045\,864\,932 \times 10^{-5}\text{ S}$ ($G_0 = \frac{2e^2}{h} \approx 7.748\,091\,729\,864 \times 10^{-5}\text{ S}$ for $g_s = 2$, computed directly in code as `ELEMENTARY_CHARGE_C * ELEMENTARY_CHARGE_C / PLANCK_H_J_S`).
- Atomic-unit current (from $\mathcal{J}$ in Ha, $\hbar = e = 1 \implies h = 2\pi$): $I_{\text{au}} = \frac{g_s}{2\pi} \mathcal{J}_{\text{Ha}}$.
- SI current (Amperes):
  - From $\mathcal{J}_{\text{Ha}}$ (Ha): $I_{\text{SI}} = g_s \left(\frac{e^2}{h}\right) \text{HARTREE\_IN\_EV} \cdot \mathcal{J}_{\text{Ha}}$ [A].
  - From $\mathcal{J}_{\text{eV}}$ (eV): $I_{\text{SI}} = g_s \left(\frac{e^2}{h}\right) \mathcal{J}_{\text{eV}}$ [A].
- Differential conductance:
  - Dimensionless (in units of $e^2/h$): $g_{\text{dimless}} = g_s \frac{\partial \mathcal{J}}{\partial(\Delta\mu)}$.
  - Atomic units ($e^2/\hbar = 1$): $G_{\text{au}} = \frac{g_s}{2\pi} \frac{\partial \mathcal{J}}{\partial(\Delta\mu)}$.
  - SI Siemens: $G_{\text{SI}} = g_s \left(\frac{e^2}{h}\right) \frac{\partial \mathcal{J}}{\partial(\Delta\mu)}$ [S].

### 2.3 Overflow-safe, cancellation-free Fermi kernels (**frozen**)

For $k_B T > 0$ and $x = (E - \mu) / (k_B T)$:
- **Single Fermi–Dirac occupation:**
  $$
  f(x) = \begin{cases} \dfrac{e^{-x}}{1 + e^{-x}} & x \ge 0, \\[6pt] \dfrac{1}{1 + e^{x}} & x < 0. \end{cases}
  $$
  At $k_B T = 0$: $f(E; \mu, 0) = 1$ if $E < \mu$, $0$ if $E > \mu$, $1/2$ if $E = \mu$.
- **Cancellation-free difference `fermi_diff(E, mu_L, kT_L, mu_R, kT_R)`** ($k_B T_L, k_B T_R > 0$):
  With $x_L = (E - \mu_L)/(k_B T_L)$, $x_R = (E - \mu_R)/(k_B T_R)$, $x_{\min} = \min(x_L, x_R)$, $x_{\max} = \max(x_L, x_R)$, $d = x_{\max} - x_{\min} \ge 0$, and $s = +1$ if $x_L \le x_R$ else $-1$:
  $$
  f(x_L) - f(x_R) = s \cdot \begin{cases}
  \dfrac{e^{x_{\max}}(-\operatorname{expm1}(-d))}{(1 + e^{x_{\min}})(1 + e^{x_{\max}})} & x_{\max} \le 0, \\[8pt]
  \dfrac{e^{-x_{\min}}(-\operatorname{expm1}(-d))}{(1 + e^{-x_{\min}})(1 + e^{-x_{\max}})} & x_{\min} \ge 0, \\[8pt]
  \dfrac{-\operatorname{expm1}(-d)}{(1 + e^{x_{\min}})(1 + e^{-x_{\max}})} & x_{\min} < 0 < x_{\max}.
  \end{cases}
  $$
  Every exponential argument is $\le 0$ (zero overflow for arbitrarily large $|x|$) and `expm1(-d)` preserves full 53-bit precision as $V \to 0$ ($d \to 0$).
- **Negative energy derivative (conductance broadening kernel):**
  $$
  -\frac{\partial f}{\partial E}(E; \mu, k_B T) = \frac{e^{-|x|}}{k_B T \,(1 + e^{-|x|})^2} \ge 0.
  $$
- **Fixed-$H$ analytic differential conductance:**
  - For $k_B T_L > 0, k_B T_R > 0$:
    $$
    \frac{\partial \mathcal{J}}{\partial(\Delta\mu)} = \int_{-\infty}^{\infty} T(E)\,\left[\alpha_V \left(-\frac{\partial f_L}{\partial E}\right) + (1 - \alpha_V)\left(-\frac{\partial f_R}{\partial E}\right)\right] dE.
    $$
    At $\Delta\mu = 0$ and $T_L = T_R = T > 0$, this reduces identically to the linear-response conductance $\int T(E)(-\partial_E f(E - E_F))\,dE$, **strictly independent of $\alpha_V \in \mathbb{R}$** (proved in Lean 4!).
  - For $k_B T_L = k_B T_R = 0$: $\frac{\partial \mathcal{J}}{\partial(\Delta\mu)} = \alpha_V T(\mu_L) + (1 - \alpha_V) T(\mu_R)$ (evaluating $T$ directly at the Fermi steps; at $\Delta\mu = 0$, $T(E_F)$).
  - For mixed $T_L = 0, T_R > 0$ (or vice versa): combines the boundary point term $\alpha_V T(\mu_L)$ with the thermal integral $(1 - \alpha_V) \int T(E)(-\partial_E f_R)\,dE$.

### 2.4 Adaptive Gauss–Legendre quadrature & fail-closed budget (**frozen**)

- **Integration window:**
  - $T_L = T_R = 0$: exact finite window $[E_{\min}, E_{\max}] = [\min(\mu_L, \mu_R), \max(\mu_L, \mu_R)]$ (if $\mu_L = \mu_R$, $\mathcal{J} = 0$ identically without evaluating $T$).
  - $\max(k_B T_L, k_B T_R) > 0$: truncated window
    $$
    [E_{\text{lo}}, E_{\text{hi}}] = \big[\min(\mu_L, \mu_R) - W k_B T_{\max},\; \max(\mu_L, \mu_R) + W k_B T_{\max}\big],
    $$
    with default tail multiplier $W = 40.0$ (since $e^{-40} \approx 4.25 \times 10^{-18} < \varepsilon_{\text{mach}}$, tail truncation is below `f64` machine precision; caller-configurable with fail-closed guard $W \ge 10.0$).
  - **Mandatory internal breakpoints:** Split the initial interval at $\mu_L$ and $\mu_R$ (and any optional caller-supplied `breakpoints`, e.g., known band edges or resonance peaks) so step discontinuities at $T = 0$ and thermal peaks at $\mu_L, \mu_R$ always lie on subinterval endpoints, never inside a smooth panel!
- **Adaptive rule & convergence certificate:**
  - Composite adaptive Gauss–Legendre (e.g., 16-point vs 32-point embedded/subdivided panel comparison, or 16-point parent vs two 16-point child halves) refining the panel with the largest error estimate until:
    $$
    \text{err}_{\text{est}} \le \max\!\left(\text{abs\_tol},\; \text{rel\_tol} \cdot |\text{val}|\right)
    $$
    (frozen defaults: `abs_tol = 1e-12`, `rel_tol = 1e-10`, `max_evaluations = 4096` or `max_subdivisions = 256`).
  - **Fail-closed budget guard:** If `max_evaluations` / `max_subdivisions` is exhausted before meeting the tolerance, return a typed `LandauerIvError::QuadratureNotConverged { estimate, error_estimate, tolerance, evaluations }` — NEVER silently return an unconverged integral!
  - **Fail-closed input validation:** Reject non-finite $E_F, \Delta\mu, k_B T_L, k_B T_R, \alpha_V$, negative $k_B T_L < 0$ or $k_B T_R < 0$, $\alpha_V \notin [0, 1]$, $g_s \notin \{1, 2\}$, non-positive or non-finite tolerances, $W < 10.0$, non-finite or negative transmission $T(E) < -10^{-9}$ returned by the callback.

---

## 3. Verification Oracles, Dev Fixtures & Frozen Holdouts (**frozen**)

### Global P3 Gate Tolerances (**frozen**)

| Gate | Frozen Bound |
|---|---|
| Constant-$T_0$ Ohmic limit ($T = 0$ and $T > 0$, $T_L = T_R$ and $T_L \ne T_R$) | $|\mathcal{J} - T_0 \Delta\mu| \le 10^{-12} \max(|T_0 \Delta\mu|, 1)$ |
| Breit–Wigner Lorentzian resonance ($T = 0$ exact $\arctan$; $T > 0$ independent high-order tanh-sinh / composite Simpson) | $|\Delta \mathcal{J}| \le 10^{-10}$ |
| Step/boxcar barrier $T(E) = \mathbf{1}_{[a, b]}(E)$ vs exact closed-form $F(b) - F(a)$ at ANY $T_L, T_R > 0$ (incl. thermoelectric $V = 0, T_L \ne T_R$) | $|\Delta \mathcal{J}| \le 10^{-11}$ |
| Differential conductance $dI/dV$ vs central FD $(I(V+h) - I(V-h))/(2h)$ | relative error $\le 10^{-8}$ |
| Zero-bias limit $I(V)/V \to G(T)$ as $V \to 0$ & $\alpha_V$-independence of $G(T)$ | relative error $\le 10^{-9}$ |
| Bias antisymmetry ($\alpha_V = 1/2$, $T_L = T_R$, fixed $T(E)$): $|I(-V) + I(V)|$ | $\le 10^{-12} \max(|I(V)|, 1)$ |
| Electrical dissipation ($T_L = T_R$, $T \ge 0$): $V \cdot I(V) \ge 0$ | exact on every point |
| Fail-closed guards | negative $T$, NaN inputs, $\alpha_V \notin [0, 1]$, $g_s \notin \{1, 2\}$, budget cap exceeded, negative $T(E)$ callback $\to$ typed `Err(...)` |

### Development Fixtures (Gates 1–4)

1. **P3-Dev-1 (Analytic constant-$T_0$ Ohmic & cancellation-free tiny-bias stress):**
   - $T(E) = 2.0$, $E_F = 0.0$, $\Delta\mu \in \{0.0, 10^{-12}, 10^{-6}, 0.1, 0.5, -0.5\}$, $k_B T \in \{0.0, 0.025, 0.1\}$, $\alpha_V \in \{0.0, 0.5, 1.0\}$, plus $T_L = 0.025, T_R = 0.05$ (verifying constant-$T_0$ Seebeck current $= 0$ and $\mathcal{J} = T_0 \Delta\mu$ to $\le 10^{-12}$!).
2. **P3-Dev-2 (Breit–Wigner single-level Lorentzian resonance):**
   - $T(E) = \frac{\Gamma^2}{(E - E_0)^2 + \Gamma^2}$ with $E_0 = 0.15, \Gamma = 0.04$, $E_F = 0.0$, $\Delta\mu \in \{0.1, 0.3, 0.6, -0.3\}$:
     - At $T = 0$: compare against exact closed form $\Gamma\big[\arctan((\mu_L - E_0)/\Gamma) - \arctan((\mu_R - E_0)/\Gamma)\big]$ ($\le 10^{-10}$).
     - At $k_B T_L = k_B T_R = 0.025$: compare against independent 4096-panel composite Simpson reference ($\le 10^{-10}$), plus verify $dI/dV$ vs central FD ($\le 10^{-8}$) and $V \to 0$ linear-response conductance limit $G(T)$ ($\le 10^{-9}$)!
3. **P3-Dev-3 (Boxcar band-edge threshold & thermoelectric Seebeck current at $V = 0, T_L \ne T_R$):**
   - $T(E) = \mathbf{1}_{[0.05, 0.80]}(E)$ (breakpoints `[0.05, 0.80]` supplied), $E_F = 0.0$:
     - Finite-bias $\Delta\mu \in \{0.2, 0.5, -0.2\}$ at $k_B T_L = k_B T_R = 0.03$: match exact closed-form $F(b) - F(a)$ to $\le 10^{-11}$!
     - Pure thermoelectric Seebeck regime ($\Delta\mu = 0.0$, $k_B T_L = 0.05$, $k_B T_R = 0.01$): nonzero Seebeck current matches exact closed-form $\big[F_L(b) - F_L(a)\big] - \big[F_R(b) - F_R(a)\big]$ to $\le 10^{-11}$!
4. **P3-Dev-4 (End-to-end P2b verified junctions & CLI `baandi negf-iv`):**
   - P2b single-site $U = 2$ barrier (shifted supercell, energy unit `"t"`, common open band $(-2, +2)$) at $E_F = 0.0$, $k_B T \in \{0.0, 0.02\}$, $\Delta\mu \in \{-0.6, 0.0, +0.3, +0.6\}$ (window $[-1.1, +1.1] \subset (-2, +2)$) and P2b asymmetric heterojunction (`H_L != H_R`, `Delta E_L != Delta E_R`, common open band $(-1.05, +1.75)$) at $E_F = +0.35$, $k_B T \in \{0.0, 0.02\}$, $\Delta\mu \in \{-0.4, 0.0, +0.4\}$ (window $[-0.65, +1.35] \subset (-1.05, +1.75)$): verify $I(-V) = -I(V)$ at $\alpha_V = 1/2$ ($\le 10^{-12}$), $V \cdot I(V) \ge 0$, $dI/dV$ vs central FD ($\le 10^{-8}$), $V \to 0$ limit matching $G(T)$, and analytic `U = 2` current integral at $T = 0$!
   - CLI `baandi negf-iv`: reads verified P2b `*_hr.dat` files (converted `eV` $\to$ `Ha` internally, thermal energy `KB_HA_PER_K * T_K` in Ha), writes `negf_iv.json` (containing `model = "fixed_h_landauer_non_self_consistent"`, SI amperes/Siemens, atomic units, quadrature residual) and `negf_iv.csv`, verified against in-memory `landauer_iv` and fail-closed on invalid args/broken P2b interface!

### Frozen Holdouts (evaluated ONCE after Dev Gates 1–4 pass) (**frozen**)

1. **Holdout P3-A (Multi-Lorentzian resonant tunneling double barrier at finite $T_L \ne T_R$):**
   - $T(E) = \frac{0.6\,\Gamma_1^2}{(E - E_1)^2 + \Gamma_1^2} + \frac{0.4\,\Gamma_2^2}{(E - E_2)^2 + \Gamma_2^2}$ with $E_1 = -0.18, \Gamma_1 = 0.025, E_2 = +0.27, \Gamma_2 = 0.035$, $E_F = 0.05$, asymmetric split $\alpha_V = 0.35$, thermoelectric temperatures $k_B T_L = 0.04, k_B T_R = 0.015$, biases $\Delta\mu \in \{-0.40, 0.0, +0.25, +0.55\}$.
   - Gates: match independent 8192-panel composite Simpson oracle to $\le 10^{-10}$, and $dI/dV$ vs central FD to $\le 10^{-8}$.
2. **Holdout P3-B (P2b AGNR holdout width $W = 7$, $t_{\text{long}} = -0.05\text{ eV}$, 5-PL edge-impurity supercell finite-bias $I(V)$ & $dI/dV$):**
   - Verified P2b Holdout B supercell ($N_{\text{sc}} = 140$, shifted $\Delta E = -0.29\text{ Ha}$, `EnergyFrame::LeftLead`, $\eta = 10^{-10}\text{ Ha}$ per P2b Amendment 1, $g_s = 2$, $\alpha_V = 1/2$), centered inside the smooth 2-channel conduction interior $[+0.037425, +0.080442]\text{ Ha}$: $E_F = +0.058\text{ Ha}$ (bulk frame), $T = 100\text{ K}$ ($k_B T = \text{KB\_HA\_PER\_K} \times 100 \approx 3.1668 \times 10^{-4}\text{ Ha}$, $40 k_B T \approx 0.01267\text{ Ha}$).
   - Holdout biases (in Hartree): $\Delta\mu \in \{-0.012, 0.0, +0.006, +0.012\}$ Ha (full $40\,k_B T$ window $[+0.0393, +0.0767]\text{ Ha}$, strictly inside the smooth 2-channel subband with nontrivial edge-impurity scattering).
   - Gates: bias antisymmetry $|I(-0.012) + I(+0.012)| \le 10^{-12} \max(|I|, 1)$, $V \cdot I(V) \ge 0$, $I(0) = 0$, $dI/dV$ vs central FD $\le 10^{-8}$, and $V \to 0$ limit matching linear-response $G(100\text{ K})$ to $\le 10^{-8}$!

---

## 4. Level-1 Formal Verification (Lean 4)

Machine-checked Lean 4 + Mathlib proofs live in [`formal/BaandiMath/BaandiMath/NegfLandauerIV.lean`](../../formal/BaandiMath/BaandiMath/NegfLandauerIV.lean) and are mapped to Rust in [`docs/research/negf-phase3-formal-map.md`](negf-phase3-formal-map.md):
1. **Fermi difference algebraic identity, monotonicity & antisymmetry:** Exact equivalence of the overflow-safe `expm1` form to $f(x_L) - f(x_R)$, strict sign monotonicity ($\mu_L > \mu_R \implies f_L(E) > f_R(E)$ at equal $T > 0$), zero-bias vanishing ($f_L = f_R \implies I = 0$), and exact bias-reversal antisymmetry $I(-V) = -I(V)$ for fixed $T(E)$ at $T_L = T_R$ (and $\alpha_V = 1/2$, or for any $\alpha_V$ when $T(E)$ is evaluated over the shifted window — specifically proved for $\alpha_V = 1/2$ and general symmetric swap!).
2. **Exact antiderivative & constant-transmission Landauer identity:** Exact derivative $\frac{d}{dE} F(E; \mu, k_B T) = f(E; \mu, k_B T)$ for $F(E) = -k_B T \ln(1 + e^{-(E-\mu)/(k_B T)})$, proving the boxcar oracle $\int_a^b f(E)\,dE = F(b) - F(a)$ AND the full-line constant-transmission identity $\lim_{R \to \infty} \int_{-R}^{R} [f_L(E) - f_R(E)]\,dE = \mu_L - \mu_R$ (holding even for $T_L \ne T_R$!) plus the exact $T = 0$ Ohmic limit $I = g_s (e^2/h) T_0 V$, $dI/dV = g_s (e^2/h) T_0$.
3. **Exact zero-bias conductance derivative & $\alpha_V$-independence:** $\left.\frac{d}{d(\Delta\mu)}\big[f(E - E_F - \alpha_V \Delta\mu) - f(E - E_F + (1 - \alpha_V)\Delta\mu)\big]\right|_{\Delta\mu = 0} = -\partial_E f(E - E_F)$ identically for every $\alpha_V \in \mathbb{R}$!
4. **Non-negativity of electrical power dissipation:** For $T_L = T_R > 0$ and $T(E) \ge 0$, $\Delta\mu \cdot T(E)\,[f_L(E) - f_R(E)] \ge 0$ pointwise everywhere, hence $V \cdot I(V) \ge 0$ for every quadrature rule with positive weights and for exact integration!

---

## 5. Amendments

*(None — initial frozen P3 specification prior to any P3 numerical runs.)*
