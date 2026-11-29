# Track B Phase B2 (Gate 1–3): Grand Canonical DFT (GC-DFT) Theory, Algorithms & Architecture

- **Program**: Extensible Electronic Structure and Multiscale Simulation Engine (Track B Phase B2 — Grand Canonical DFT; Roadmap Sequence `B -> C -> A` approved 2026-11-29)
- **Phases Covered**: Gate 1 (Theory & Variational Formulation), Gate 2 (Algorithm & Sloshing Analysis), Gate 3 (Architecture & Pre-Declared L1–L5 Verification Plan)
- **Date**: 2026-11-29
- **Baseline**: `main` at `ec1d5b82` (includes Track B Phase B1 Accepted ADR 0061)
- **Proposed ADR**: [ADR 0062: Grand Canonical DFT Seam](../../decisions/0062-grand-canonical-dft-seam.md) (Draft — pending Gate 5 acceptance)
- **Companion Documents**: [Implicit Solvation Theory](implicit-solvation-theory.md), [Gate 4 SCF Report](gate4-scf-report.md), [Formal Verification Map](formal-verification-map.md), [Decision Log](decision-log.md) (`D-001`–`D-017`)

---

## 1. Problem Definition & Verified Primary References

Phase B1 (`ADR 0061`) established typed electrostatics (`dft-units`) and MPI-native GP/LPB implicit solvation (`dft-physics::solvation`) with $\phi_{\mathrm{bulk}} = 0$ at $\kappa > 0$. Phase B2 adds **constant-chemical-potential Grand Canonical DFT (GC-DFT)** minimizing the grand potential $\Omega(\mu_e, T, \{\boldsymbol{\tau}_I\}) = F - \mu_e N_e$ directly in the presence of a mobile continuum electrolyte ($\kappa > 0$).

All primary references below were verified via primary lookup:
- N. D. Mermin (1965), *Thermal Properties of the Inhomogeneous Electron Gas*, *Phys. Rev.* **137**, A1441. DOI: `10.1103/PhysRev.137.A1441`
- S. Trasatti (1986), *The absolute electrode potential: an explanatory note*, *Pure Appl. Chem.* **58**(7), 955–966. DOI: `10.1351/pac198658070955`
- A. Y. Lozovoi, A. Alavi, J. Kohanoff, and R. M. Lynden-Bell (2001), *J. Chem. Phys.* **115**, 1661. DOI: `10.1063/1.1379327`
- M. Otani and O. Sugino (2006), *Phys. Rev. B* **73**, 115407. DOI: `10.1103/PhysRevB.73.115407`
- N. Bonnet, T. Morishita, O. Sugino, and M. Otani (2012), *Phys. Rev. Lett.* **109**, 266101. DOI: `10.1103/PhysRevLett.109.266101`
- R. Sundararaman, W. A. Goddard III, and T. A. Arias (2017), *J. Chem. Phys.* **146**, 114104. DOI: `10.1063/1.4978411`
- M. M. Melander, M. J. Kuisma, T. E. K. Christensen, and K. Honkala (2019), *J. Chem. Phys.* **150**, 041706. DOI: `10.1063/1.5047829`
- N. G. Hörmann, O. Andreussi, and N. Marzari (2019), *J. Chem. Phys.* **150**, 041730. DOI: `10.1063/1.5054580`
- K. Mathew, V. S. C. Kolluru, S. Mula, S. N. Steinmann, and R. G. Hennig (2019), *J. Chem. Phys.* **151**, 234101. DOI: `10.1063/1.5132354`

---

## 2. Exact Variational Formulation in BAANDI Conventions

### 2.1 Grand Potential & Exact Charged-Cell ($N_e \neq Q_{\mathrm{ion}}$) $G = 0$ Reconciliation
In Hartree atomic units ($T \equiv \theta_{\mathrm{Ha}} > 0$, $Q_{\mathrm{ion}} = \sum_I Z_I$, variable $N_e = \sum_{s,\mathbf{k},i} w_{\mathbf{k}} f_{s\mathbf{k}i}$, $Q_{\mathrm{net}} = Q_{\mathrm{ion}} - N_e$):
$$\Omega[\{\psi\}, \{f\}, \phi_{\mathrm{solv}}, \phi_{\mathrm{vac}}; \mu_e, T, \{\boldsymbol{\tau}_I\}] = E_{\mathrm{tot}}[n, \{\psi\}, \{f\}, \phi_{\mathrm{solv}}, \phi_{\mathrm{vac}}] - T S[\{f\}] - \mu_e N_e[\{f\}].$$
Direct audit of BAANDI's `hartree.rs`, `ewald.rs`, `electronic_map.rs`, and `solvation/poisson.rs` proves that **zero additional $Q_{\mathrm{net}}$ Ewald or background terms are required**:
- `ewald.rs:653-657` uses $Q_{\mathrm{ion}}$ exclusively (`background = -pi * Q_ion^2 / (2 * Omega * eta^2)`), giving $E_{\mathrm{ewald}} = U_{\mathrm{Gaussian}} - (S - P) - Q_{\mathrm{ion}}\sum_I\alpha_{Z,I}^{\mathrm{sm}}$.
- `electronic_map.rs:974-978` evaluates `local = dv * sum_r n_out * V_ion` on the actual $n_{\mathrm{out}}$ (integrating to $N_e$, contributing $+N_e\sum_I\alpha_{Z,I}^{\mathrm{sm}}$; audit diagnostic `local_zero_mode` at L1149 is updated from `electrons * integral[3]` to `n_out * integral[3]`).
- `solvation/poisson.rs:2159, 2202, 2272-2274, 2331, 2355` dynamically integrates $N_e$, retains $4\pi\bar{\rho}_{\mathrm{sol}}$ in `b_pol_g[G=0]` when $\kappa > 0$, adds $E_{\mathrm{bg,corr}} = (Q_{\mathrm{ion}} - N_e)\sum_I\alpha_{Z,I}^{\mathrm{sm}}$, and includes $-\sum_I\alpha_{Z,I}^{\mathrm{sm}}$ in `v_es_planes`.
- Summing yields $E_H + E_{\mathrm{loc}} + E_{\mathrm{ewald}} + \Delta E_{\mathrm{es}} + E_{\mathrm{bg,corr}} = E_{\mathrm{es}}^{\mathrm{solv}}[\rho_{\mathrm{sol}}] - (S - P) + E_{\mathrm{loc}}^{\mathrm{short}}[n]$ **identically** for arbitrary $N_e \neq Q_{\mathrm{ion}}$, with strict Gaussian width invariance (`Solvation.lean::full_electrostatic_width_invariance`) and exact bulk alignment $V_{\mathrm{eff}}(\mathbf{r}_{\mathrm{bulk}}) = -\phi_{\mathrm{solv}}(\mathbf{r}_{\mathrm{bulk}}) \to 0$.

### 2.2 Fixed-$\mu$ Fermi–Dirac Stationarity, Maxwell Relation & $\kappa > 0$ Requirement
1. **Unique global minimum**: With $f_{s\mathbf{k}i} = w_s (1 + \exp((\epsilon_{s\mathbf{k}i} - \mu_e)/T))^{-1}$ ($w_s \in \{2, 1\}$), $\partial\Omega/\partial f_{s\mathbf{k}i} = 0$ identically via `occupations::fraction_entropy` (zero bisection root-finding).
2. **Maxwell relation & global concavity**: At SCF stationarity, $(\partial\Omega/\partial\mu_e)_{T,\boldsymbol{\tau}} = -N_e$, $(\partial\Omega/\partial T)_{\mu_e,\boldsymbol{\tau}} = -S$, and $\partial^2\Omega/\partial\mu_e^2 = -C_{\mathrm{diff}} \le 0$ ($C_{\mathrm{diff}} = \partial N_e/\partial\mu_e \ge 0$).
3. **Fail-closed $\kappa > 0$ requirement**: Taking $\langle\mathbf{1}, A\phi_{\mathrm{solv}}\rangle = 4\pi Q_{\mathrm{net}}$ proves that $\kappa > 0$ is required both for counterion neutralization ($\int\rho_{\mathrm{mob}} = -Q_{\mathrm{net}}$) and for uniquely pinning $\phi_{\mathrm{bulk}} = 0$. When $\kappa = 0$, $Q_{\mathrm{net}} \neq 0$ has no periodic solution and $Q_{\mathrm{net}} = 0$ has arbitrary constant-potential gauge ambiguity. GC-DFT therefore fails closed whenever `[solvation]` is absent or `kappa_inv_bohr <= 0.0`.
4. **Electrode potential conversion (boundary/I/O only)**: Core engine takes $\mu_e$ in Hartree relative to $\phi_{\mathrm{bulk}} = 0$; $U_{\mathrm{SHE}} = -\mu_{e,\mathrm{Ha}}\cdot\texttt{HARTREE\_IN\_EV} - \Phi_{\mathrm{SHE}}$.
5. **Exact Hellmann–Feynman ionic forces**: Because $\partial\Omega/\partial f_a = 0$ even when $\partial N_e/\partial\boldsymbol{\tau}_I \neq 0$, $\mathbf{F}_I^{\mathrm{GC}} = -(\partial\Omega/\partial\boldsymbol{\tau}_I)_{\mu_e,T}$ reuses BAANDI's exact five force kernels (`ewald + local + nonlocal + core + solvation`) unmodified.

---

## 3. SCF Algorithm & Triple $G = 0$ Stabilization

### 3.1 Capacitance-Limited $G = 0$ Sloshing
For a fixed-$\mu$ $G=0$ linear update $N_{\mathrm{next}} = N_{\mathrm{in}} + \beta_0(N_{\mathrm{out}} - N_{\mathrm{in}})$, the eigenvalue is $g_0 = 1 - \beta_0(1 + D(\mu_e)/C_{\mathrm{eff}})$ where $D(\mu_e) = (\partial N_e/\partial\mu_e)_{V_{\mathrm{eff}}} \ge 0$ (`fd_number_slope_e_per_ha`). Contraction requires $0 < \beta_0 < 2/(1 + D/C_{\mathrm{eff}})$.

### 3.2 Production Primary Algorithm: Direct Inner-SCF Fixed-$\mu$ in `refscf/electronic.rs`
1. **Unpin $G = 0$ (`electronic.rs:transform`)**: Preserve actual $n(\mathbf{0}) = N_e/\Omega$ when `policy.fixed_mu().is_some()` (never overwrite with `Q_ion / Omega`).
2. **Positive electrolyte-screened `Metric` $G = 0$ weight (`metric.rs`)**: Set charge $G=0$ weight to $w_{\mathrm{GC}}(\mathbf{0}) = \frac{4\pi\Omega}{\min(\epsilon_b\kappa^2, G_{\min}^2)}$ (half-sphere unpaired factor $4\pi$, matching `Metric::spin`), making `dr2`, verification `base_error`, and Broyden's Gram matrix sensitive to $\Delta N_e$.
3. **Uniform real-space-local `Broyden` charge screening & full-vector trust region (`broyden.rs`, `electronic.rs`)**: Enforce uniform `screening[G] = 1.0` across all charge modes (including `G = 0`, even when `Preconditioning::ThomasFermi` is selected) and enable `mixer.condition_history()`. Non-uniform `G = 0` screening (`s(0) != s(G)`) or `G = 0`-only clamping injects a uniform real-space ghost density `(s(0) - s(G)) * Delta N / Omega` across the bulk solvent cavity that can exceed VASPsol's switching threshold `n_c ~ 3.7e-4 Bohr^-3` and collapse the cavity. Keeping `screening[G] = 1.0` preserves exact real-space affine combinations of localized KS densities while the LPB-weighted `Metric` enables Broyden's secant model to learn the `1 + D / C` capacitance Jacobian. Whenever `|Delta N_in| > min(0.25 * Q_ion, 0.5 e)`, scale the *entire* displacement `next - x` uniformly across all `G` modes by an MPI-consistent factor `alpha = max_step / |Delta N_in|`.
4. **Neutral-canonical cavity-formation pre-conditioning (`electronic.rs`, `completed == 0` only)**: Crude initial atomic or uniform starting densities have unconverged potentials (shifted by `~0.5–1.0 Ha`) and unformed VASPsol cavities; evaluating fixed-$\mu_e$ Fermi–Dirac occupations directly on step 1 can trigger immediate anodic cavity collapse or cathodic flooding. Before entering the pure fixed-$\mu_e$ GC-DFT SCF loop at `completed == 0`, run at most 8 loose neutral-canonical steps (`ethr = 1e-2`, `solv_tol = max(1e-4, tol)`, stopping once `dr2 < 1e-2 Ry`), then release `G = 0` with a fresh GC-DFT Broyden history. Canonical policies never invoke this path, and checkpoint/restart of GC-DFT is unaffected.
5. **Two-tier automatic band growth (`electronic.rs`)**: Eagerly invoke `grow()` on *any* ordinary GC map where `edge_max_fraction > 1e-4` (preventing artificial $N_e$ saturation at high $\mu_e$), while enforcing strict `edge_max_fraction <= 1e-8` and `edge_electrons <= 1e-10 * max(N_out, 1.0)` at stop and verification.
6. **Fixed-$\mu$ convergence & verification (`electronic.rs`)**:
   - `valid_map` validates `|sum(step.charges) - evaluation.electron_count| <= 1e-10 * max(N_out, 1.0)` and `N_out >= 0.0` (never compares to fixed `Q_ion`).
   - Verification compares **grand potential** `|Omega(step) - Omega(fresh)| <= energy_tolerance` (since $F$ is non-stationary at fixed $\mu_e$).
   - XC screening passes `None` for the total-electron budget so `xc::finish_screening` uses actual integrated $N_e$.

### 3.3 Zero Hot-Path Intrusion & Architectural Boundaries
- **Zero changes** to `ownership.toml`, workspace `Cargo.toml`, `driver.rs`, `k_driver.rs`, `k_map.rs`, `density.rs`, `refstart.rs`, `ewald.rs`, `apply_block`, `ref_davidson*`, `oracle/`, or `ScfOptions`.
- GC-DFT routes exclusively through `refscf/electronic.rs` via `Policy::GrandCanonical` / `Policy::SpinGrandCanonical` (plus optional fixed fractional electron count `target_electrons: Option<f64>` at $\kappa > 0$ for independent canonical cross-verification).
- `forces.rs` adds an active `"chemical_potential"` ledger entry (`energy_ha: Some(-mu_e * N_e)`, `included_in: "correction"`, `force_available: true`, `stress_available: false`) ONLY when fixed-$\mu$ is active, preserving bit-identical off-path pure-PW and Phase B1 `results.json`.
- `stress.rs` fails closed for both solvation and fixed-$\mu$ runs.
- `dft-cli`: additive `[occupations]` keys `chemical_potential_ha` / `chemical_potential_ev` (mutually exclusive, `#[serde(deny_unknown_fields)]`), rejected cleanly on `mode = "fixed"`, `kappa == 0`, legacy `oracle` / `finite_run` / `spin_run`, and `FixedMoment`; additive `grand_potential_ha`, `chemical_potential_ha`, `electron_count`, `excess_electrons`, `net_charge` fields in `results.json` ONLY when GC-DFT is active.

---

## 4. Pre-Declared Verification Plan (Levels 1–5)

All tolerances are locked before coding (zero post-hoc relaxation):

| Level | Test / Oracle | Pre-Declared Pass Criterion |
| --- | --- | --- |
| **L1 — Lean 4 Formal Proofs** | `formal/BaandiMath/BaandiMath/GrandCanonical.lean` + `scripts/check_lean.sh` | Zero `sorry`, zero custom `axiom`, `#print axioms ⊆ {propext, Classical.choice, Quot.sound}` covering electrolyte neutrality & $\kappa=0$ obstruction, exact `fraction_entropy`, FD grand-potential stationarity/KL global minimum, Maxwell relation & global concavity, charged-cell bulk alignment, and capacitance sloshing stability |
| **L1 — Occupations Unit** | `FermiDirac::evaluate_fixed_mu` in `dft-physics` | Exact logistic & entropy `< 1e-13`, canonical round-trip `< 1e-13 Ha`, handles extreme $|x| \le 1000$ without overflow/NaN |
| **L2/L3-1 — Off-Path Bit Identity** | Pure-PW & Phase B1 fixed-$N_e$ runs | Bit-identical (`0.0` diff) energy, forces, `derivative_ledger`, and `results.json` |
| **L3-2 — Fail-Closed Guards** | Missing `[solvation]`, `kappa == 0`, `FixedMoment` + fixed-$\mu$, `stress = true`, `ModelDescription` mismatch | Deterministic `Err(ScfError::InvalidInput(..))` |
| **L3-3 — Fixed-$\mu$ vs Fixed-$N_e$ Equivalence** | Converge GC-DFT at $\mu_e \to (\Omega_{\mathrm{GC}}, N_e^*)$, then run canonical fixed-$N_e$ SCF at $N_e = N_e^*$ | $|\Omega_{\mathrm{GC}} - (F_{\mathrm{can}} - \mu_e N_e^*)| < 10^{-10}$ Ha; $|\mu^{\mathrm{can}} - \mu_e| < 10^{-9}$ Ha; $\|n_{\mathrm{GC}} - n_{\mathrm{can}}\|_\infty < 10^{-8}\,\mathrm{Bohr}^{-3}$ |
| **L3-4 — Exact Maxwell Relation & Capacitance** | Central FD $\frac{\Omega(\mu_e+\delta\mu) - \Omega(\mu_e-\delta\mu)}{2\delta\mu}$ vs $-N_e(\mu_e)$ ($\delta\mu = 5\times 10^{-5}$ Ha); $C_{\mathrm{diff}} = \frac{dN_e}{d\mu_e} = -\frac{d^2\Omega}{d\mu_e^2}$ | $|\frac{d\Omega}{d\mu_e}^{\mathrm{FD}} + N_e(\mu_e)| < 10^{-7}\,e$; $C_{\mathrm{diff}} > 0$ and 1st/2nd derivative relative agreement `< 1e-4` |
| **L3-5 — Charged Fixed-$\mu$ Hellmann–Feynman Forces** | Central FD $-\frac{\Omega(\boldsymbol{\tau}_I+h;\mu_e) - \Omega(\boldsymbol{\tau}_I-h;\mu_e)}{2h}$ vs `forces::forces` at $|Q_{\mathrm{net}}| \ge 0.15\,e$ | $\max_{I,\alpha} |F_{I,\alpha}^{\mathrm{ana}} - F_{I,\alpha}^{\mathrm{FD}}| < 10^{-6}$ Ha/Bohr |
| **L3-6 — Grand-Canonical Bregman & Width Invariance** | Charged GC-DFT Bregman audit + $r_c$ sweep at $|Q_{\mathrm{net}}| \ge 0.15\,e$ | $|\Omega_{\mathrm{dir}} - \Omega_{\mathrm{HF}}| < 10^{-9}$ Ha and $\le \mathrm{bound}$; $|\Delta\Omega(r_c)| < 10^{-6}$ Ha, $|\Delta N_e(r_c)| < 10^{-6}\,e$ |
| **L3-7 — Collinear Spin, Dynamic Band Growth & MPI Parity** | Free-moment collinear GC-DFT, reducing $\mu_e$ triggering automatic band growth, and `dft_mpi::simulate` $P \in \{1,2,4\}$ | Spin & band-grown runs converge cleanly (`|Delta Omega| < 1e-10 Ha` vs large fixed bands); MPI parity `|Delta Omega| < 1e-10 Ha`, `|Delta N_e| < 1e-10 e` |
| **L4/L5 — Real UPF Electrochemical Benchmarks (`dev08`)** | Real PseudoDojo PBE metallic slab/cluster ($\text{Al}$ / $\text{H}_2\text{O}$) across $\mu_e$ sweep (PZC, cathodic/anodic charging, $C_{\mathrm{diff}}(\kappa)$, real FD force `< 5e-6 Ha/Bohr`, off-path zero regression `<= 1.01x`) | Full `dev08` `gate.sh` (`check_rc=0 hard=0 known_platform=0 new=0`) + `scripts/check_lean.sh` (`exit 0`) |
