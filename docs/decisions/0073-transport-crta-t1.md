# ADR 0073: 3D Bulk Linearized Boltzmann Electronic Transport in CRTA (Transport T1)

- **Status:** Accepted (Transport T1; Draft PR `#185` scope amendment)
- **Date:** 2026-12-04 (updated 2026-12-10 for explicit mode qualification and fail-closed radial-rule / wide-gap contracts)
- **Scope:** 3D bulk, non-magnetic, norm-conserving (NC), pure plane-wave, serial high-precision NSCF -> CRTA transport (`baandi transport` / `[transport]` / `task.type = "transport"`). Default `quadrature = "tricubic_hermite"` (`subgrid = 12`) is the qualified route for tested fixed-$\mu$ bulk bcc Na and n-type rocksalt MgO only; `quadrature = "direct"` is opt-in diagnostic/unconverged only and must not be advertised as supported production accuracy.

## 1. Context and Scope Boundary

Transport T1 provides the first bulk electronic transport capability in BAANDI from verified NSCF eigenstates under the **constant relaxation time approximation (CRTA)** of the linearized Boltzmann transport equation. NEGF, electron-phonon scattering, energy-dependent $\tau_{n\mathbf{k}}$, and absolute relaxation-time prediction are explicitly out of scope for T1.

The following restrictions are enforced fail-closed at both the engine (`dft_engine::transport`) and CLI (`baandi transport`) boundaries:

- **Spin:** Non-magnetic (spin-unpolarized) densities only; collinear spin is rejected.
- **Pseudopotentials and radial integration rules:** Norm-conserving (NC) UPF only; USPP and PAW are rejected. Unverified radial integration rules (`pseudo.local_mesh != "baandi"`, `pseudo.radial_even_rule != "simpson_3_8"`, and `compat.mode = "reference"`) are rejected fail-closed at config validation, CLI, and engine boundaries because `projector_k_gradient` uses default radial quadrature.
- **Basis and modifiers:** Pure plane-wave only; `[mixed_basis]`, `[solvation]`, `[embedding]`, `[hubbard]`, and fixed-$\mu$ grand-canonical SCF are rejected.
- **Parallelism:** Serial execution only (`ranks == 1`); MPI multi-rank execution is rejected.
- **k-point sampling and quadrature qualification:** Uniform full Brillouin-zone (BZ) 3D mesh with equal positive weights summing to 1 (within `1e-14`); band-plot k-paths, symmetry-reduced meshes, and unnormalized k-lists are rejected.
  - **`quadrature = "tricubic_hermite"` (default, `subgrid = 12`, requires `k_mesh >= 2` per axis):** Unpruned periodic $C^1$ 3D tricubic Hermite quadrature reusing exact NSCF eigenvalues and Hellmann-Feynman velocities. Qualified for tested 3D non-magnetic NC pure-PW fixed-$\mu$ bulk bcc Na and n-type rocksalt MgO only (not general all-material production; independent replay sign-off pending).
  - **`quadrature = "direct"` (opt-in diagnostic only; `subgrid` disallowed):** Uninterpolated nodal full-BZ sum retained strictly for formula and same-grid reference checks. Unconverged at 300 K on real bulk materials (bcc Na Seebeck sign flip between `20^3` and `24^3`; rocksalt MgO `24^3` unconverged) and **never** supported production accuracy. Every `direct` run emits explicit diagnostic provenance (`direct_diagnostic_unconverged_unqualified`, `diagnostic_only = true`) and a runtime stderr warning.
- **Relaxation time $\tau$:** Never assumed or invented. Conductivity tensors are strictly reported as $\sigma/\tau$ ($\text{S}/(\text{m}\cdot\text{s})$) and $\kappa_e/\tau$ ($\text{W}/(\text{m}\cdot\text{K}\cdot\text{s})$), alongside the Seebeck tensor $S$ ($\text{V}/\text{K}$).

## 2. Mathematical Formulation and Sign Conventions

For a non-magnetic 3D crystal of primitive cell volume $\Omega$:

$$L_m(\mu, T) = \frac{2}{\Omega} \sum_{\mathbf{k}, n} w_{\mathbf{k}} \, (\mathbf{v}_{n\mathbf{k}} \otimes \mathbf{v}_{n\mathbf{k}}) \, (\varepsilon_{n\mathbf{k}} - \mu)^m \left(-\frac{\partial f}{\partial \varepsilon}\right), \qquad m \in \{0, 1, 2\}$$

with spin factor $2$ applied once, $\sum_{\mathbf{k}} w_{\mathbf{k}} = 1$, and overflow-safe Fermi-Dirac derivative $-\partial f/\partial \varepsilon = \frac{1}{k_B T} \frac{e^{-|x|}}{(1 + e^{-|x|})^2}$ where $x = (\varepsilon - \mu) / (k_B T)$.

Group velocities reuse the existing NC velocity operator `dft_response::velocity::velocity`, combining kinetic $(k + G)_\alpha$ and nonlocal projector $k$-gradient $\partial V_{\mathrm{NL}}(\mathbf{k}) / \partial k_\alpha = i[V_{\mathrm{NL}}, r_\alpha]$ via `dft_physics::stress::projector_k_gradient`.

With $e > 0$ and the open-circuit convention $\mathbf{E} = S \nabla T$ (so $S < 0$ for an n-type electron parabolic band):

- $\sigma / \tau = e^2 L_0$
- $S = -\frac{1}{e T} L_0^{-1} L_1$, computed by solving the real SPD linear system $L_0 X = L_1$ via Cholesky factorization (`dft_numerics::linalg::real_cholesky`, backed by `faer`) without explicitly forming $L_0^{-1}$. Note that $S$ is not symmetric in general anisotropic crystals.
- $\kappa_e / \tau = \frac{1}{T} (L_2 - L_1 X)$, accumulated directly via the Lean-verified squared-sum identity $\frac{2}{\Omega T}\sum_i w_i (-\partial f/\partial\varepsilon)_i (\mathbf{r}_i \otimes \mathbf{r}_i)$ with $\mathbf{r}_i = (\varepsilon_i - \mu)\mathbf{v}_i - X^T\mathbf{v}_i$ reusing $X$ to avoid catastrophic subtraction cancellation, while reporting unclamped minimum eigenvalues and asymmetry diagnostics.

## 3. Fail-Closed Numerical Diagnostics

1. **Degenerate and near-degenerate states (including p-type MgO / degenerate VBM):** Adjacent bands at the same $\mathbf{k}$ with $\varepsilon_{n+1} - \varepsilon_n \le \Delta_{\text{deg}}$ (default `1e-5` Ha) form a degenerate cluster, and `tricubic_hermite` additionally checks active interpolated sub-grid cells for internal adjacent-band crossings or near-touching. If any such state carries transport-significant thermal activity ($(1 + x^2)\operatorname{sech}^2(x/2) \ge 10^{-10} \cdot \max (1 + x'^2)\operatorname{sech}^2(x'/2)$), individual-band diagonal velocities are gauge-dependent and out of scope for T1. Execution stops with a full diagnostic rather than silently emitting gauge-dependent values. Deep-core or high-empty degeneracies outside the thermal window do not trigger false aborts.
2. **Wide-gap automatic `mu_reference = "fermi"` plateaus:** When `mu_reference = "fermi"` hits a wide-gap IEEE-754 `f64` plateau where $N(\mu \pm 0.05\,k_B T)$ fails to strictly separate outside `1e-12 * max(N_e, 1)`, solving fails closed (`UnresolvedGapPlateau`) without writing `transport.json` and directs callers to explicit `mu_reference = "vbm"` or `"absolute"`.
3. **Band-window sufficiency:** Every k point (and interpolated sub-grid top-band minimum under `tricubic_hermite`) must satisfy $\varepsilon_{\text{top}}(\mathbf{k}) \ge \mu + W k_B T$ (default $W = 20$). Otherwise the point is marked unavailable with an explicit reason instead of numbers.
4. **Singular or ill-conditioned $L_0$:** Eigenvalues $\lambda_{\min} \le \lambda_{\max}$ of $L_0$ are audited via `symmetric_eigh`. If $\lambda_{\max} \le 0$, $\lambda_{\min} \le 0$, $\lambda_{\min}/\lambda_{\max} \le \text{rcond}_{\min}$ (default `1e-12`), or Cholesky fails, the point is marked unavailable with an explicit reason instead of numbers.

## 4. Formal Verification (Level 1)

`formal/BaandiMath/BaandiMath/Transport.lean` formalizes the exact algebraic properties under stated hypotheses: overflow-safe Fermi-Dirac derivative equivalence and positivity, symmetry of $L_m$ for all $m$, positive semidefiniteness of $L_0$ and all even moments, and symmetry plus positive semidefiniteness of the Schur complement $L_2 - L_1 X$ whenever $L_0 X = L_1$. Lean proofs certify exact mathematical identities only and do not validate Rust floating-point numerics or material results.

## Proposed T2 extension for the MgO O 2p export

The [opt-in Wannier path](../research/transport-t2-wannier-subspace.md)
accepts an explicit, independently qualified subspace export. It keeps
cluster velocities as matrices across warped crossings. The T1
single-band guards, defaults, accuracy limits and supported scope are
unchanged. Only the original MgO export pair carries the required
isolation and finer-mesh evidence in this revision.
