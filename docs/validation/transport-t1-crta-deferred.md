# PR #185 Transport T1 — Sanitized Bulk Verification Summary & Deferred Items (A & B)

- **PR**: `#185` (`feat/transport-crta-t1`) — **Draft**
- **Scope**: 3D bulk, non-magnetic, norm-conserving (NC), pure plane-wave, serial CRTA linearized Boltzmann transport (`sigma/tau`, `S`, `kappa_e/tau`).
- **Pre-registered thresholds (unchanged)**:
  - Consecutive NSCF mesh refinement (fixed $\mu$, common energy zero, `300 K`): $|\Delta(\sigma/\tau)| \le 2\%$, $|\Delta(\kappa_e/\tau)| \le 2\%$, $|\Delta S| \le 1\ \mu\text{V/K}$.
  - Matched-$\mu$ independent reference comparison: $|\Delta(\sigma/\tau)| \le 3\%$, $|\Delta(\kappa_e/\tau)| \le 3\%$, $|\Delta S| \le 2\ \mu\text{V/K}$.

---

## 1. Preserved MgO (`20^3` vs `24^3`), Auto-Fermi, and Regression Summary

1. **Rocksalt MgO fixed-$\mu$ `tricubic_hermite` (`sub = 12`, `300 K`, `40 Ry` PBE, `CBM(Gamma) = 12.619627541891022 eV`)**:
   - **Mesh refinement (`20^3 -> 24^3`)**:
     - `CBM - 0.05 eV` (`12.569628 eV`): $\sigma/\tau = 5.034991\times 10^{16} \to 5.099070\times 10^{16}\ \text{S/(m}\cdot\text{s)}$ (`+1.273%`), $S = -387.771 \to -387.598\ \mu\text{V/K}$ (`+0.173 uV/K`), $\kappa_e/\tau = 2.826080\times 10^{11} \to 2.855644\times 10^{11}\ \text{W/(m}\cdot\text{K}\cdot\text{s)}$ (`+1.046%`) — clears `<= 2%`, `<= 1 uV/K`.
     - `CBM + 0.15 eV` (`12.769628 eV`): $\sigma/\tau = 4.012178\times 10^{18} \to 4.046622\times 10^{18}$ (`+0.858%`), $S = -69.257 \to -68.820\ \mu\text{V/K}$ (`+0.438 uV/K`), $\kappa_e/\tau = 2.721954\times 10^{13} \to 2.740204\times 10^{13}$ (`+0.670%`) — clears `<= 2%`, `<= 1 uV/K`.
   - **Preserved `20^3` `-3.05%` miss vs `24^3` clearance (independent near-$\Gamma$ DFT continuum, `deg = 3`, max fit error `0.0047 meV`)**:
     - `MgO 20^3` (`sub = 12`, `-0.05 eV`): $\sigma/\tau$ differs by **`-3.048%` (`-3.05%`)**, missing the `<= 3%` independent continuum gate ($\kappa_e/\tau = -2.267\%$, $\Delta S = -1.102\ \mu\text{V/K}$).
     - `MgO 24^3` (`sub = 12`): clears all `<= 3%` / `<= 2 uV/K` gates (`-0.05 eV`: `-1.814% / -1.245% / -0.929 uV/K`; `+0.15 eV`: `-0.443% / -0.243% / -0.534 uV/K`).
     - Independent 3D periodic cubic B-spline `24^3` (`sub = 12`, energy-only): agrees with `tricubic_hermite 24^3` within `+0.785% / +0.495% / +0.041 uV/K` (`-0.05 eV`) and `+0.416% / +0.314% / +0.353 uV/K` (`+0.15 eV`).
   - **Direct mode (`MgO 24^3`)**: remains unconverged (`-0.05 eV`: `1.142e16`, `-680.20 uV/K`; `+0.15 eV`: `7.697e18`, `-45.62 uV/K`).
2. **Wide-gap automatic `mu_reference = "fermi"` & `vbm` / `absolute` behavior**:
   - Wide-gap `f64` plateaus (including Rocksalt MgO `4.28 eV` and symmetric `+/- 150 k_B T` flat bands) return `FermiLevelStatus::UnresolvedGapPlateau` and fail closed in engine/CLI without writing `transport.json`, directing callers to `mu_reference = "vbm"` or `"absolute"`.
   - Explicit `mu_reference = "vbm"` and `"absolute"` succeed cleanly on the same wide-gap inputs, and narrow-gap symmetric `+/- 10 k_B T` bands resolve uniquely (`|mu| <= 1e-10 Ha`, `|N - 16| <= 1e-12`).
3. **Additional T1 code guards & regressions**:
   - Non-default `pseudo.radial_even_rule != "simpson_3_8"` and `[compat] mode = "reference"` are rejected up front across config validation, `baandi validate`, single-entry `baandi -i`, and `baandi transport`.
   - `TricubicHermiteGrid` uses hierarchical cell-to-band electron-count summation, enforces sub-grid top-band thermal headroom, and fails closed with `PointStatus::DegenerateStates` before producing transport on thermally active sub-grid adjacent-band crossings/near-touching while preserving `Ok` on thermally inactive deep crossings.
   - Independent off-grid held-out `(E, v)` convergence (`8^3 -> 16^3` triclinic multi-harmonic band, 64 off-grid fractional points) verifies `16^3` energy RMSE `< 1e-5 Ha`, relative velocity RMSE `< 1e-3`, `> 12x` energy and `> 6x` velocity error reduction.

---

## 2. Bulk bcc Na (`20^3 -> 24^3`, `300 K`, Fixed $\mu = 1.620060\text{ eV}$) — Self-Refinement vs External Parity

- **Matched SCF provenance (`40 Ry` PBE, `Na.upf` SHA-256 `9451b6a1be0db8045279837afd86635a030ebbd1499275565df434053fbfbbb5`, `8^3` shifted `kgrid`, `bands = 10`, `davidson`, `eigen_tol = 1e-10 Ha`, `G = 0` energy zero)**:
  - `Na 20^3` and `Na 24^3` share bit-for-bit identical `scf_energy_hartree = -45.31861604189174 Ha` (`6` iterations), identical `scf_density_sha256 = fe84daae7089c3ec411fad01c9fa5933da24955de0e438993e36d14c430e948a`, identical $\Gamma$-point eigenvalues (bands `0..5`), and NSCF `max_residual_hartree <= 9.993e-11 Ha`.

| Evaluation / Reference | $\sigma/\tau$ ($\text{S}/(\text{m}\cdot\text{s})$) | $S$ ($\mu\text{V/K}$) | $\kappa_e/\tau$ ($\text{W}/(\text{m}\cdot\text{K}\cdot\text{s})$) | Gate Comparison |
| --- | ---: | ---: | ---: | --- |
| `Na 20^3` `tricubic_hermite` (`sub = 12`) | `7.392901e20` | `-3.3322` | `5.418114e15` | baseline (`sub = 8`: `7.394033e20 / -3.2890 / 5.416572e15`) |
| `Na 24^3` `tricubic_hermite` (`sub = 12`) | `7.380950e20` | `-3.2713` | `5.408993e15` | `20^3 -> 24^3`: `-0.162% / -0.168% / |ΔS| = 0.061 uV/K` (clears `<= 2%`, `<= 1 uV/K`; `sub 8 -> 12`: `+0.006% / -0.005% / 0.007 uV/K`) |
| `Na 24^3` `fermi` mode (`N_e = 9.0`, `sub = 12`) | `7.383389e20` | `-3.2707` | `5.410783e15` | `mu_0 = 1.620800520 eV`, `|N - 9| = 5.33e-15`, `dN/dmu = 12.74 Ha^-1` |
| Independent 3D periodic B-spline `Na 24^3` (`sub = 8`, energy-only) | `7.376741e20` | `-3.4565` | `5.408015e15` | Hermite `24^3` vs B-spline: `+0.057% / +0.018% / +0.185 uV/K` |
| `BoltzTraP2` (`20^3` IBZ, `lpfac = 5`) | `7.333558e20` | `-3.1406` | `5.384408e15` | Hermite `24^3` vs BTP2 `20^3`: `+0.646% / +0.457% / -0.131 uV/K` |
| `BoltzTraP2` (`24^3` IBZ, `lpfac = 10`, `npts = 100k`) | `7.384150e20` | `-2.0275` | `5.363075e15` | Hermite `24^3` vs BTP2 `24^3 (lpfac=10)`: `-0.043% / +0.856% / -1.244 uV/K` |
| `BoltzTraP2` (`24^3` IBZ, `lpfac = 5`, `npts = 100k`) | `7.321180e20` | `-5.6533` | `5.426319e15` | Hermite `24^3` vs BTP2 `24^3 (lpfac=5)`: `+0.816% / -0.319% / +2.382 uV/K` |
| `Na 24^3` `direct` (`mu = 1.620060 eV`) | `6.351614e20` | `-12.7941` | `5.180970e15` | **FAIL (diagnostic only)**: `20^3 -> 24^3` $S$ flips `+38.26 -> -12.79 uV/K` |

- **Held-out `N`-point DFT (`432` k-points around BZ `N` avoided crossing; thermal window `|E - mu| <= 0.25 eV`, `n = 138`)**: `Na 20^3` `e_rmse = 8.381 meV`, `v_rel = 8.699%` -> `Na 24^3` `e_rmse = 3.095 meV`, `v_rel = 3.541%`.
- **Verdict for Na external parity**:
  - $\sigma/\tau$ and $\kappa_e/\tau$: agree within `<= 0.9%` across all references (`<= 3%` gate).
  - **Seebeck $S$ external parity: INCONCLUSIVE.** Although `tricubic_hermite` `20^3 -> 24^3` self-refinement is stable (`|ΔS| = 0.061 uV/K`) and agrees with independent 3D periodic B-spline (`+0.185 uV/K`), the saved `BoltzTraP2` (`24^3`) references themselves vary by **`~3.57–3.63 uV/K`** across `lpfac` (`-5.65` vs `-2.03 uV/K`, exceeding the `2 uV/K` external parity gate due to Fourier-star ringing at BZ-boundary cusps). External parity for Na $S$ is therefore left **INCONCLUSIVE**, not passed.

---

## 3. Deferred Item (A): `direct` Quadrature Convergence Before Optimization

- **Owner**: Transport T1/T2 implementation owner (with independent replay verification before any qualification promotion).
- **Fixtures**: Bulk bcc Na (`40 Ry` PBE, `300 K`, $\mu = 1.620060\text{ eV}$) and rocksalt MgO (`40 Ry` PBE, `300 K`, $\mu = \text{CBM} - 0.05 / +0.15\text{ eV}$).
- **Baseline & Root-Cause Diagnosis**:
  - `quadrature = "direct"` is explicitly labeled `direct_unqualified_real_material` (diagnostic / same-grid formula reference only).
  - **Na (`300 K`, $v_F \approx 0.485\text{ au}$)**:

| Mesh | $N_k$ | Active pts (`|de|<=4 kBT`) | Active pts (`|de|<=8 kBT`) | Unique shells (`|de|<=8 kBT`) | $\Delta k$ (`Bohr^-1`) | $v_F \Delta k / (k_B T)$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `8^3` | 512 | 24 | 96 | 3 | `0.13912` | `71.84` |
| `12^3` | 1,728 | 144 | 192 | 6 | `0.09274` | `46.99` |
| `16^3` | 4,096 | 162 | 378 | 12 | `0.06956` | `35.44` |
| `20^3` | 8,000 | 384 | 762 | 22 | `0.05565` | `28.22` |
| `24^3` | 13,824 | 552 | 1,296 | 33 | `0.04637` | `23.68` |

    Reducing $v_F \Delta k / (k_B T)$ to `<= 2` requires $N_{\text{req}} \sim 280$ ($\sim 2.2\times 10^7$ full-BZ k-points).
  - **MgO (`300 K`, light CBM pocket $m^* = 0.289\,m_e$)**:

| Mesh | $N_k$ | First non-$\Gamma$ shell $E_1 - \text{CBM}$ | $E_1 / (k_B T)$ | Active pts `|de|<=8 kBT` (`-0.05 / +0.15 eV`) | Shell-1 share of direct $L_0$ (`-0.05 eV`) |
| --- | ---: | ---: | ---: | :---: | ---: |
| `12^3` | 1,728 | `0.53758 eV` | `20.79` | `1 / 1` | `99.84%` |
| `16^3` | 4,096 | `0.31869 eV` | `12.33` | `1 / 9` | `98.10%` |
| `20^3` | 8,000 | `0.20942 eV` | `8.10` | `1 / 15` | `93.36%` |
| `24^3` | 13,824 | `0.14761 eV` | `5.71` | `9 / 15` | `86.77%` |

    Pushing $E_1 \le 0.01\text{ eV}$ (`~0.4 k_B T`) requires $N_{\text{req}} \sim 92$ ($\sim 7.8\times 10^5$ full-BZ k-points).
- **Entry Gates**:
  1. Any frozen-density restart, MPI k-point parallelism, or IBZ symmetry reduction added to reach $N_{\text{req}}$ must first pass bit/tolerance equivalence on full-BZ `8^3..24^3` direct reference datasets.
  2. Convergence must be demonstrated on unapproximated direct sums **before** any performance pruning or lossy optimization.
- **Exit Gates (keep `direct` diagnostic until ALL pass)**:
  1. Consecutive NSCF mesh refinement on both Na and MgO at fixed $\mu$ (`300 K`, common energy zero): $|\Delta(\sigma/\tau)| \le 2\%$, $|\Delta(\kappa_e/\tau)| \le 2\%$, $|\Delta S| \le 1\ \mu\text{V/K}$.
  2. Matched-$\mu$ independent reference comparison on both Na and MgO: $|\Delta(\sigma/\tau)| \le 3\%$, $|\Delta(\kappa_e/\tau)| \le 3\%$, $|\Delta S| \le 2\ \mu\text{V/K}$.
  3. Independent replay sign-off before changing `qualification_label` from `direct_unqualified_real_material`.

---

## 4. Deferred Item (B): p-Type MgO / O 2p Degenerate Manifolds (Basis-Invariant Subspace Treatment)

- **Owner**: Transport T2 physics/engine owner (with independent near-VBM verification before removing or relaxing the degeneracy guard).
- **Fixtures**:
  - Synthetic unitary-rotation fixture: arbitrary $U \in U(d)$ ($d = 2, 3$) applied to degenerate eigenvectors $|\psi_m\rangle \mapsto \sum_n U_{nm}|\psi_n\rangle$ inside the active thermal window.
  - Real-material rocksalt MgO p-type near-VBM (`O 2p` 3-fold manifold, bands `5, 6, 7`; `40 Ry` PBE, `300 K`, explicit `mu_reference = "vbm"` offsets, plus a near-$\Gamma$ valence-band DFT slice).
- **Baseline & Manifold Audit (`MgO 24^3`)**:
  - T1 fail-closed `DegenerateStates` guard aborts before emitting transport on any thermally active nodal cluster (`gap <= degeneracy_tolerance_ha`) or sub-grid crossing/near-touching.
  - In `MgO 24^3` (`VBM = 0.3063547812 Ha = 8.336338 eV`), **`51` of `495` k-points (> 10%) within `0.25 eV` of VBM** have exact/near-degeneracies (`<= 1e-5 Ha`) among bands `5, 6, 7`: at $\Gamma$ (`[8.334544, 8.334635, 8.334635] eV`), along `[111]` (`k = (1/24, 1/24, 1/24)`: exact `0.0000 meV` 2-fold degeneracy with camel-back VBM `+1.70 meV` above $\Gamma$), and along `[100]` (`k = (1/24, 0, 0)`: `0.0819 meV = 3.0e-6 Ha`). Skipping $\Gamma$ alone is therefore invalid.
- **Target Basis-Invariant Subspace Formulation (T2)**:
  1. Assemble the full $d \times d$ Hermitian subspace velocity matrix $V^{(\mathcal{C})}_{\alpha, mn}(\mathbf{k}) = \langle\psi_m(\mathbf{k}) | i[H(\mathbf{k}), r_\alpha] | \psi_n(\mathbf{k})\rangle$ ($m, n \in \mathcal{C}$).
  2. Replace gauge-dependent diagonal sums $\sum_m (V_\alpha)_{mm}(V_\beta)_{mm}$ with the strictly unitary-invariant Hermitian trace $W^{(\mathcal{C})}_{\alpha\beta}(\mathbf{k}) = \mathrm{Re}\,\mathrm{Tr}[V^{(\mathcal{C})}_\alpha V^{(\mathcal{C})}_\beta]$ (invariant under $V_\alpha \mapsto U^\dagger V_\alpha U$ for all $U \in U(d)$), paired with Hamiltonian/Wannier-space interpolation or adaptive dense-pocket evaluation across warped crossings.
- **Entry Gates**:
  1. Add Lean 4 formal proof of unitary invariance $\mathrm{Tr}((U^\dagger V_\alpha U)(U^\dagger V_\beta U)) = \mathrm{Tr}(V_\alpha V_\beta)$ and PSD $u^T W^{(\mathcal{C})} u = \mathrm{Tr}((u\cdot V)^2) \ge 0$ in `formal/BaandiMath/BaandiMath/Transport.lean`.
  2. Keep the T1 fail-closed degeneracy guard active by default on every path without verified subspace assembly.
- **Exit Gates (must ALL pass before removing or relaxing the degeneracy guard)**:
  1. **Basis-rotation invariance**: Under random unitary rotations $U \in U(d)$ ($d = 2, 3$) within degenerate subspaces, assembled $L_0, L_1, L_2$, $\sigma/\tau$, $S$, and $\kappa_e/\tau$ are invariant to $\le 10^{-12}$ relative error.
  2. **Independent near-VBM reference on p-type MgO**: Match an independent near-VBM multi-band reference (built independently of BAANDI's subspace routine) at explicit `mu_reference = "vbm"` offsets within $|\Delta(\sigma/\tau)| \le 3\%$, $|\Delta(\kappa_e/\tau)| \le 3\%$, $|\Delta S| \le 2\ \mu\text{V/K}$, and consecutive mesh refinement within $\le 2\%$ and $\le 1\ \mu\text{V/K}$.
  3. **Zero T1 regressions**: All T1 non-degenerate Na/MgO checks, thermally inactive degeneracy preservation, and unsafe unguarded-crossing rejections remain green under independent replay.
