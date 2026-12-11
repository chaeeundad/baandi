# PR #185 Transport T1 — Sanitized Bulk Verification Summary & Deferred Items (A & B)

- **PR**: `#185` (`feat/transport-crta-t1`) — **Draft**
- **Merged base**: `927b6ee8` (`main`, including `#199`, `#209`, `#210`; originally branched from `96d06ba4`)
- **Scope**: 3D bulk, non-magnetic, norm-conserving (NC), pure plane-wave, serial CRTA linearized Boltzmann transport (`sigma/tau`, `S`, `kappa_e/tau`). Default `quadrature = "tricubic_hermite"` (`subgrid = 12`) is the qualified route for tested fixed-$\mu$ bulk bcc Na and n-type rocksalt MgO only; `quadrature = "direct"` is opt-in diagnostic/unconverged only (never supported production accuracy); p-type MgO / degenerate VBM and unverified radial integration rules (`pseudo.local_mesh != "baandi"`, `pseudo.radial_even_rule != "simpson_3_8"`, `compat.mode = "reference"`) remain fail-closed.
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
   - Unverified radial integration rules (`pseudo.local_mesh != "baandi"`, `pseudo.radial_even_rule != "simpson_3_8"`, and `[compat] mode = "reference"`) are rejected fail-closed up front across config validation, `baandi validate`, single-entry `baandi -i`, `baandi transport`, and `dft_engine::transport`.
   - `TricubicHermiteGrid` uses hierarchical cell-to-band electron-count summation, enforces sub-grid top-band thermal headroom, and fails closed with `PointStatus::DegenerateStates` before producing transport on thermally active sub-grid adjacent-band crossings/near-touching while preserving `Ok` on thermally inactive deep crossings.
   - Independent off-grid held-out `(E, v)` convergence (`8^3 -> 16^3` triclinic multi-harmonic band, 64 off-grid fractional points) verifies `16^3` energy RMSE `< 1e-5 Ha`, relative velocity RMSE `< 1e-3`, `> 12x` energy and `> 6x` velocity error reduction.

---

## 2. Bulk bcc Na (`16^3 -> 20^3 -> 24^3`, `300 K`, Fixed $\mu = 1.620060\text{ eV}$) — Grid Convergence, `BoltzTraP2` Spread Isolation, and Cross-Method Parity

- **Matched SCF provenance (`40 Ry` PBE, `Na.upf` SHA-256 `9451b6a1be0db8045279837afd86635a030ebbd1499275565df434053fbfbbb5`, `8^3` shifted `kgrid`, `bands = 10`, `davidson`, `eigen_tol = 1e-10 Ha`, `G = 0` energy zero)**:
  - `Na 20^3` and `Na 24^3` share bit-for-bit identical `scf_energy_hartree = -45.31861604189174 Ha` (`6` iterations), identical `scf_density_sha256 = fe84daae7089c3ec411fad01c9fa5933da24955de0e438993e36d14c430e948a`, identical $\Gamma$-point eigenvalues (bands `0..5`), and NSCF `max_residual_hartree <= 9.993e-11 Ha` (cubic symmetry orbit spread on band 4 `<= 1.133e-10 Ha` across `16^3, 20^3, 24^3`).
- **Archived common-input band hashes (read-only; zero new SCF/NSCF)**:
  - `bands_n16_ecut40ry.json`: `d242f1814533c92808f87cb6edf7c94480324426ce8619aa2aa21f9ad835ccbe` (`145` IBZ / `4,096` full-BZ)
  - `bands_n20_ecut40ry.json`: `253b72d622621d24ee3314b9652fe2687287faedf3f43fd70b95f3e29a081f91` (`256` IBZ / `8,000` full-BZ)
  - `bands_n24_ecut40ry.json`: `9fb171d95c92feca70b1f268356c6252d26747cd87e340c50ecbc348c616cf84` (`413` IBZ / `13,824` full-BZ)
  - `na_npoint_heldout_nscf.json`: `86d2056e8f899199eedadbbf65d7c35b203869e45da5cd9ae0d1d88e95e1fd60` (`432` held-out k-points around BZ `N` avoided crossing; `138` states in `|E - mu| <= 0.25 eV`)
- **Offline sensitivity toolchain & attribution**:
  - Executed by the PR `#185` implementation session (read-only CPU post-processing on archived BAANDI bands, `BoltzTraP2 26.11.5`, `spglib 2.8.0`, `numpy 2.5.5`, `scipy 1.18.1`; **not** independent validator sign-off and **not** an independent-DFT code comparison).

### 2.1 Root-Cause Isolation of the Prior `~3.57–3.63 uV/K` `BoltzTraP2` Seebeck Spread

The prior `Na 24^3` `BoltzTraP2` comparison (`-5.6533 uV/K` at `lpfac = 5` vs `-2.0275 uV/K` at `lpfac = 10`) called `sphere.get_equivalences(atoms, None, lpfac * N_IBZ)` using the **IBZ count** (`413`) instead of the **full-BZ count** (`N_full = 24^3 = 13,824`, BoltzTraP2's canonical `btp2 interpolate -m lpfac` convention). Because cubic $O_h$ bcc Na has `N_full / N_IBZ = 33.5x`, passing `lpfac * N_IBZ` shrank `fite.getBTPbands`'s FFT integration grid to an under-sampled `65^3` (`lpfac_IBZ = 5`, $v_F \Delta k / k_B T = 8.64$) and `81^3` (`lpfac_IBZ = 10`, $v_F \Delta k / k_B T = 6.94$).

**Direct decoupling test (fixed `Na 24^3` Fourier coefficients re-evaluated across FFT grid sizes $M^3$, `300 K`, $\mu = 1.620060\text{ eV}$, unbinned thermal-window sum, `x_cut = 40 k_B T`):**

| Fixed `Na 24^3` Fit (`coeffs`) | Held-out `N`-pt (`e_rmse / v_rel`) | Native `M` (`v_F dk/k_B T`) | Native $S$ ($\mu\text{V/K}$) | `M = 96^3` (`5.85`) | `M = 128^3` (`4.39`) | `M = 173^3` (`3.25`) | `M = 256^3` (`2.19`) | `M = 320^3` (`1.75`) |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior `lpfac_IBZ = 5` (`2,478` stars) | `4.691 meV / 3.10%` | `65^3` (`8.64`) | **`-5.6325`** (`BTPDOS 100k`: `-5.6364`, 10-band: `-5.6533`) | `-2.3508` | `-3.0814` | `-3.1317` | `-3.0965` | **`-3.0980`** |
| Prior `lpfac_IBZ = 10` (`4,777` stars) | `4.612 meV / 3.00%` | `81^3` (`6.94`) | **`-2.0580`** (`BTPDOS 100k`: `-2.0556`, 10-band: `-2.0275`) | `-2.3712` | `-3.0950` | `-3.1465` | `-3.1112` | **`-3.1127`** |
| **Difference (`lpfac_IBZ 5 - 10`)** | `0.079 meV` | — | **`-3.5745 uV/K`** | `+0.0204` | `+0.0136` | `+0.0148` | `+0.0147` | **`+0.0147 uV/K`** |

- **Finding:** Re-evaluating the exact same fixed Fourier coefficients on a converged thermal-window FFT grid (`M = 256^3..320^3`) collapses the **`3.575 uV/K`** spread to **`0.015 uV/K`**. The prior spread was FFT grid under-sampling (shell aliasing at $v_F \Delta k / k_B T \approx 7\text{--}9$), **not** Fourier-star ringing.

### 2.2 Common-Input Sensitivity Matrix Across All Three Axes (All Settings & Failures Preserved)

1. **Interpolation axis — canonical `BoltzTraP2` (`nkpt = lpfac * N_full_BZ`, band 4; `coeffs` match 10-band fit to `<= 2.1e-13`)**:

| Mesh | `lpfac_full` | Stars | Native `M^3` (`v_F dk/k_B T`) | Native `BTPDOS 100k` $S$ ($\mu\text{V/K}$) | Converged `M^3` Unbinned $\sigma/\tau$ / $S$ / $\kappa_e/\tau$ (`1.620060 eV`) | Aux `1.603474 eV` $S$ ($\mu\text{V/K}$) | Held-out `N`-pt (`e_rmse / v_rel`) |
| --- | ---: | ---: | :---: | ---: | --- | ---: | :---: |
| `Na 16^3` | `2 / 3 / 5 / 10` | `9,204 .. 43,853` | `103^3 .. 175^3` (`5.46 .. 3.22`) | `-3.740 / -3.568 / -3.592 / -3.693` | `M = 256^3`: `7.3605e20` / **`-3.681 .. -3.682`** (spread **`0.001`**) / `5.3983e15` | — | `10.362 meV / 8.17%` |
| `Na 20^3` | `2 / 3 / 5 / 10` | `17,569 .. 84,537` | `127^3 .. 219^3` (`4.42 .. 2.57`) | `-3.322 / -3.420 / -3.318 / -3.266` | `M = 256^3`: `7.3367e20` / **`-3.2710 .. -3.2722`** (spread **`0.0012`**) / `5.3805e15` | `-3.2619 .. -3.2630` | `7.324..7.330 meV / 4.16%` |
| `Na 24^3` | `2` | `29,910` | `153^3` (`3.67`) | `-3.162` | `M = 256^3`: `7.3584e20` / **`-3.1159`** / `5.3927e15` | `-3.1301` | `4.603 meV / 2.96%` |
| `Na 24^3` | `3` | `44,409` | `175^3` (`3.21`) | `-3.149` | `M = 256^3`: `7.3583e20` / **`-3.1162`** / `5.3927e15` | `-3.1303` | `4.603 meV / 2.96%` |
| `Na 24^3` | `5` | `73,233` | `207^3` (`2.71`) | **`-3.121`** | `M = 256^3`: **`7.3583e20` / `-3.1164` / `5.3926e15`** | **`-3.1304`** | `4.602 meV / 2.96%` |
| `Na 24^3` | `10` | `144,736` | *(skipped > `225^3` RAM guard)* | *(evaluated via exact FFT)* | `M = 320^3`: `7.3583e20` / **`-3.1180`** (spread **`0.0021`**) / `5.3926e15` | `-3.1295` | `4.601 meV / 2.96%` |

2. **Thermal-window sampling & cutoff axis**:
   - **Under-sampled failure mode (`nkpt = lpfac * N_IBZ` preserved)**: Across `lpfac_IBZ` $\in \{3, 5, 8, 10, 15, 20\}$ on `Na 24^3` (`M = 55^3..103^3`), unbinned $S$ swings across **`+0.227, -5.632, -2.408, -2.058, -3.671, -3.018 uV/K`** (and on `Na 20^3`: `+0.195, -0.282, -6.481, -5.718, -2.041, -3.526 uV/K`) even though held-out `N`-point RMSE is nearly constant (`4.61..4.70 meV`).
   - **Window cutoff `x_cut` (`|de / k_B T| <= 12, 20, 30, 40`)**: `x_cut = 12` shifts $S$ by `0.0016 uV/K` (`0.067%` on $\kappa_e/\tau$); `x_cut = 20` agrees with `x_cut = 40` to `< 1e-5 uV/K` (`< 6e-7` on $\kappa_e/\tau$); `x_cut = 30` matches `x_cut = 40` to machine precision (`kappa` subtraction vs squared-sum diff `<= 1.45e-16`).
3. **DOS binning axis (`BTPDOS` `npts` & `erange`, preserving default-bin failure modes)**:
   - **Catastrophic failure preserved (`BTPDOS` `npts = None` default on all 10 bands, `~79 eV` span including Na `2s/2p` core states):** `BTPDOS` picks only `129–190` bins (`dE = 384–566 meV = 15–22 k_B T`), emitting corrupted Seebeck values (`+112.84`, `+401.95`, `-574.46`, `-420.92 uV/K`).
   - **Moderate failure preserved (`BTPDOS` `npts = None` default on band 4 alone, `~7.8 eV` span):** `BTPDOS` picks `117–395` bins (`dE = 20–67 meV = 0.77–2.58 k_B T`), biasing $S$ by `0.16–1.76 uV/K` (e.g. `Na 24^3 lpfac_full = 5`: `-2.764` vs `-3.121 uV/K`).
   - **Converged binning**: Full 10-band `npts = 20k` (`dE ~ 3.9 meV`) drifts `0.05–0.17 uV/K` vs unbinned, `100k` (`0.79 meV`) `0.02–0.06 uV/K`, `400k` `<= 0.006 uV/K`. Band-4-only `npts = 100k` (`0.08 meV`) agrees with unbinned to `<= 0.004 uV/K`, and restricted `erange = mu +/- 0.5 eV`, `npts = 50k` (`0.02 meV`) agrees to `<= 0.002 uV/K`.

### 2.3 Grid Convergence vs Common-Input Cross-Method Parity (Unchanged Gates)

| Method (Common Archived Na Bands, `300 K`, $\mu = 1.620060\text{ eV}$) | `Na 20^3` $\sigma/\tau$ / $S$ / $\kappa_e/\tau$ | `Na 24^3` $\sigma/\tau$ / $S$ / $\kappa_e/\tau$ | `20^3 -> 24^3` Grid Convergence (Gate `<= 2%`, `<= 1 uV/K`) | `Na 24^3` Parity vs BAANDI Hermite (Gate `<= 3%`, `<= 2 uV/K`) | `Na 24^3` Held-out `N`-pt (`e_rmse / v_rel`) |
| --- | --- | --- | --- | --- | :---: |
| **BAANDI `tricubic_hermite`** (`sub = 12`, DFT `E + v`) | `7.392901e20 / -3.3322 / 5.418114e15` | **`7.380950e20 / -3.2713 / 5.408993e15`** (`fermi`: `7.3834e20 / -3.2707`, `mu_0 = 1.620801 eV`) | **`-0.162% / -0.168% / +0.061 uV/K`** (PASS; `sub 8->12`: `+0.006% / -0.005% / 0.007 uV/K`) | baseline | **`3.095 meV / 3.54%`** |
| **Canonical `BoltzTraP2`** (`lpfac_full = 5`, `M = 256^3`, IBZ `E` only) | `7.336742e20 / -3.2719 / 5.380532e15` | **`7.358315e20 / -3.1164 / 5.392638e15`** (native `207^3`, `100k`: `-3.121`) | **`+0.294% / +0.225% / +0.156 uV/K`** (PASS) | **`+0.308% / +0.304% / -0.155 uV/K`** (PASS, common-input) | **`4.602 meV / 2.96%`** |
| **Indep. 3D Periodic Cubic B-Spline** (`sub = 12`, full-BZ `E` only) | `7.429847e20 / -3.5344 / 5.444000e15` | **`7.377045e20 / -3.4625 / 5.407537e15`** | **`-0.711% / -0.670% / +0.072 uV/K`** (PASS) | **`+0.054% / +0.028% / +0.191 uV/K`** (PASS, common-input) | `11.867 meV / 11.30%` |
| **Indep. Exact Full-BZ Trig FFT** (`240^3`, zero `lpfac`, `E` only) | `7.510837e20 / -3.6294 / 5.496624e15` | **`7.377001e20 / -3.6255 / 5.409756e15`** | **`-1.781% / -1.579% / +0.003 uV/K`** (PASS) | **`+0.054% / -0.015% / +0.355 uV/K`** (PASS, common-input) | `21.420 meV / 16.12%` |
| **BAANDI `direct`** (opt-in uninterpolated diagnostic) | `6.605215e20 / +38.2564 / 4.455443e15` | `6.351614e20 / -12.7941 / 5.180970e15` | `-3.84% / +16.28% / -51.05 uV/K` (**FAIL**, diagnostic only) | **FAIL** (`direct_diagnostic_unconverged_unqualified`) | N/A |

- **Separation of claims & smallest next verification steps (not launched):**
  1. **Grid convergence (cleared on archived `20^3 -> 24^3`):** All four smooth interpolants clear `<= 2%` and `<= 1 uV/K` on `20^3 -> 24^3`, while `direct` remains unconverged (`FAIL`).
  2. **Common-input cross-method agreement (cleared on implementation-side replay):** On identical archived `Na 24^3` bands, `tricubic_hermite` agrees with canonical `BoltzTraP2` (`-0.155 uV/K`), periodic cubic B-spline (`+0.191 uV/K`), and exact full-BZ trigonometric FFT (`+0.355 uV/K`) well inside `<= 3%` and `<= 2 uV/K` (4-method envelope `[-3.626, -3.116] uV/K`).
  3. **Smallest next step for independent validator sign-off (not launched):** Independent read-only replay of archived `Na 24^3` (`tricubic_hermite` + canonical `BoltzTraP2` `nkpt = lpfac * N_full_BZ`, `lpfac = 5`, `npts >= 100k` / unbinned) — **estimated budget**: CPU-only, ~3–5 min wall time, `< 12 GB` RAM, zero SCF/NSCF.
  4. **Smallest next step if independent-DFT code parity is required (not launched):** One Quantum ESPRESSO `pw.x` SCF (`8^3` shifted) + `24^3` NSCF on the same primitive bcc Na (`a = 4.225 A`, same `Na.upf`, PBE `40 Ry`, matched energy reference) followed by canonical `BoltzTraP2` (`lpfac_full = 5`, `npts = 100k`) — **estimated budget**: ~3–8 min on 16–32 CPU cores, `< 4 GB` RAM, zero GPU.

---

## 3. Deferred Item (A): `direct` Quadrature Convergence Before Optimization

- **Owner**: Transport T1/T2 implementation owner (with independent replay verification before any qualification promotion).
- **Fixtures**: Bulk bcc Na (`40 Ry` PBE, `300 K`, $\mu = 1.620060\text{ eV}$) and rocksalt MgO (`40 Ry` PBE, `300 K`, $\mu = \text{CBM} - 0.05 / +0.15\text{ eV}$).
- **Baseline & Root-Cause Diagnosis**:
  - `quadrature = "direct"` is opt-in only and explicitly labeled `direct_diagnostic_unconverged_unqualified` (`diagnostic_only = true`; formula / same-grid reference only, never supported production accuracy).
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
  3. Independent replay sign-off before changing `qualification_label` from `direct_diagnostic_unconverged_unqualified`.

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
  1. **[PASSED — 2026-12-12, `feat/transport-t2-subspace`]** Added Lean 4 formal proofs of unitary invariance $\mathrm{Tr}((U^\dagger V_\alpha U)(U^\dagger V_\beta U)) = \mathrm{Tr}(V_\alpha V_\beta)$, Hermitian reality & symmetry, Frobenius-norm-squared PSD $u^T W^{(\mathcal{C})} u = \mathrm{Tr}((u\cdot V)^2) \ge 0$, diagonal reduction, degenerate-subspace Schur-complement Second Law ($\kappa_e/\tau \succeq 0$), and continuous cubic Bernstein/Hermite/de Casteljau certification soundness in `formal/BaandiMath/BaandiMath/Transport.lean`. Verified on `dev08`: `LEAN_CHECK_PASS toolchain=leanprover/lean4:v4.36.0 project=/scr/mino/boltz-t2-lean3.6EFB40/formal/BaandiMath axioms_checked=211 exit_code=0` (zero `sorry`/`admit`/custom axioms; theorem-to-Rust map in `docs/research/transport-t1-formal-map.md`, T2 design in `docs/research/transport-t2-subspace-design.md`).
  2. **[ENFORCED]** Keep the T1 fail-closed `DegenerateStates` degeneracy guard active by default on every existing path (`evaluate_transport_point_au` and `TricubicHermiteGrid::evaluate_point_au`) until Exit Gates 2 and 3 pass.
- **Exit Gates (must ALL pass before removing or relaxing the degeneracy guard)**:
  1. **[PASSED — 2026-12-12, `feat/transport-t2-subspace`] Basis-rotation invariance**: Implemented standalone opt-in `subspace_velocity_trace_tensor` / `subspace_velocity_trace_tensor_detailed` / `accumulate_subspace_onsager` / `solve_subspace_crta` in `crates/dft-response/src/transport.rs` and verified under random Haar-like unitary rotations $U \in U(d)$ ($d = 2, 3, 4$) and a 3-band warped Luttinger–Kohn `p`-manifold (`crates/dft-response/tests/transport_t2_subspace.rs`): assembled $W$, $L_0, L_1, L_2$, $\sigma/\tau$, $S$, and $\kappa_e/\tau$ are invariant to $\le 10^{-12}$ relative error (EC2 `rustc 1.99.1`, `/tmp/bci-boltz-t2-v3.WDLVBX/src`: `FMT=0 CLIPPY=0 TEST=0`, 39/39 `dft-response` transport tests passing).
  2. **[OPEN — Next T2 Stage] Independent near-VBM reference on p-type MgO**: Match an independent near-VBM multi-band reference (built independently of BAANDI's subspace routine) at explicit `mu_reference = "vbm"` offsets within $|\Delta(\sigma/\tau)| \le 3\%$, $|\Delta(\kappa_e/\tau)| \le 3\%$, $|\Delta S| \le 2\ \mu\text{V/K}$, and consecutive mesh refinement within $\le 2\%$ and $\le 1\ \mu\text{V/K}$.
  3. **[OPEN — Gated with Exit Gate 2] Zero T1 regressions**: All T1 non-degenerate Na/MgO checks, thermally inactive degeneracy preservation, and unsafe unguarded-crossing rejections remain green under independent replay; T1 `DegenerateStates` default guards remain strictly active until Exit Gates 2 and 3 pass.
