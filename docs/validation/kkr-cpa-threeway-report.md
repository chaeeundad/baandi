# BAANDI KKR-CPA Three-Way Cross-Code Validation Report (Issue #221)

This report summarizes the clean-room, three-way cross-code validation of BAANDI's spherical ASA KKR / KKR-CPA implementation (`crates/dft-physics/src/kkr/`, `crates/dft-cli/src/kkr*`) against two independently built external KKR codes (`JuKKR` and `MuST`), together with controlled causal A/B experiments, fail-closed robustness audits, and negative controls.

All aggregate numbers are mirrored in machine-readable form in [aggregate_summary.json](kkr_cpa_threeway/aggregate_summary.json).

---

## 1. Frozen Commits, External Tools, and Comparison Contract

### Software Provenance
- **BAANDI integrated code**: verified KKR-CPA production physics tip `46bc662f` plus clean-room JuKKR ASA interchange `a36296c8`, integrated cleanly onto `origin/main` `44e9f977`. This PR introduces the experimental KKR-CPA subsystem onto `main` with no new production solver behavior relative to the verified KKR-CPA candidate `46bc662f`, and zero third-party solver code or external potential files are bundled.
- **External reference tools** (separately built and invoked outside the repository; never copied, linked, or redistributed):
  - **JuKKR `v3.6`** (MIT, pinned commit `112a9e46921fcdbcdab16dd2cc11bffac2250272`)
  - **MuST** (BSD-3-Clause, pinned commit `fb8e6be56d079fa1314ce95f83b73f2ef6f6ce4b`)

### Comparison Conventions (Strictly Enforced)
- **Broadening**: `eta = 0.005 Ha = 0.010 Ry` across all DOS comparisons.
- **Zero fitted energy shift**: `energy_shift_ha = 0.0` (no post-hoc alignment or shift fitting).
- **Units & DOS normalization**: Hartree atomic units internally (`1 Ha = 27.211386245988 eV`, `1 Ry = 13.605693122994 eV`, CODATA 2018); nonmagnetic spin-summed DOS in `states / (Ha * atom)`.
- **Normalized `L1` metric (sampled-knot trapezoidal)**: pointwise `|D_A - D_B|` integrated with the trapezoidal rule over sampled energy knots on the common overlap window (`sampled_knot_trapezoidal`, no interior crossing subdivision). Historical three-way pure-`Ag`, alloy, and `ChargeCorr` A/B tables use dense uniform sampled grids (`801`/`1601` knots) normalized by reference area `trapz(|D_A|)`; the negative-control cross-code audit (`2001` knots) and `scripts/compare_kkr_threeway_dos.py` (union of sample knots) use symmetric average-area normalization `0.5 * (trapz(|D_A|) + trapz(|D_B|))`. Historical aggregate values are preserved verbatim without alteration.
- **JuKKR DOS separation**: raw finite-`eta` `complex.dos` is strictly separated from interpolated real-axis `dos.atom*` files (never mixed).
- **Raw total energy policy**: raw total energies are labeled `NOT_DIRECTLY_COMPARABLE_ACROSS_FORMULATIONS` (core/kinetic/ASA double-counting, XC variant, and energy-zero conventions differ across codes).

---

## 2. Explicit Separation of the Three Comparison Regimes

### Regime (a) — Matched-Hamiltonian (Fixed-Potential) Interoperability
Evaluated on **ONE fixed absolute energy zero** (`matched_h_fixed_zero`, zero `E_F` recentering, zero shift) using a single frozen spherical ASA potential for fcc `Ag` (`a = 7.5967 Bohr`, `R_WS = 2.96876 Bohr`, `lmax = 4`, `20^3` k-mesh, `eta = 0.005 Ha`, `25` complex energy points on `[-0.80, +0.40] Ha`):

| Check (Pure fcc `Ag`, Fixed Potential) | Result | Status / Notes |
|---|---|---|
| BAANDI internal mesh transfer (`IRWS = 349` vs `501` pts) | `max_rel_t = 1.007e-6`, `max_ddelta = 2.89e-6 rad` | Pass (`< 1e-5`) |
| Single-site `tmat` (BAANDI vs JuKKR, `125` `(E, l)` pts) | `t_JuKKR(Ry) / t_BAANDI(Ha) = +2.0000`, `max_rel_t = 2.927e-5` (worst `l = 1, E = -0.80 Ha`; `l0: 9.66e-6`, `l1: 2.93e-5`, `l2: 1.89e-5`, `l3: 8.60e-7`, `l4: 8.44e-8`), `max_ddelta = 3.501e-5 rad` | Strict `< 1e-5` gate: **`false`** (cross-code radial solver + `IRWS = 349` vs `501` grid + JuKKR finite nuclear radius vs BAANDI point-nucleus Frobenius; relativistic exterior `kappa_rel` parity verified, NR exterior degrades `30x` to `9.03e-4`) |
| Raw `complex.dos` (`25` pts, `[-0.80, +0.40] Ha`) | Total `L1 = 0.0168%` (`0.00206` states/atom), `4d (l = 2) L1 = 0.0201%` (`l0: 0.0049%`, `l1: 0.0060%`, `l3: 0.0042%`, `l4: 0.0125%`); `DOS(E_F)`: `7.4530` vs `7.4523 /Ha`; `4d` center `-4.462` vs `-4.462 eV` | Raw finite-`eta` DOS parity at `0.02%` level |
| Binary alloys fixed-potential export (`Cu50Ni50`, `Ag50Pd50`, `Ni90Cr10`) | `UNAVAILABLE_EXPORTER_SINGLE_COMPONENT_ONLY` | BAANDI's pure-metal JuKKR ASA exporter fails closed on `components.len() != 1`; not bypassed and pure metal not substituted |

### Regime (b) — Independent Self-Consistent SCF + DOS (`independent_scf_own_ef`)
Each code runs its own self-consistent ASA SCF (`lmax = 4`, `20^3` k-mesh, nonmagnetic VWN5 LDA, scalar-relativistic valence) and finite-`eta` (`0.005 Ha`) DOS, compared on the exact common overlap window of each code's own `E - E_F` with **zero fitted shift**. Physical `V_avg(R_WS) = 0` sensitivity (still zero fitted shift) is reported separately.

#### Pairwise `L1` DOS Comparison (`E - E_F`, `eta = 0.005 Ha`, Zero Shift)

| System (`a` in Bohr) | Window (`E - E_F`, Ha) | BAANDI vs JuKKR | BAANDI vs MuST (`CC = 1`) | JuKKR vs MuST (`CC = 1`) | BA vs JK `V_avg(R_WS) = 0` Sensitivity |
|---|---|---:|---:|---:|---:|
| **Pure `Ag`** (`7.5967`) | Full overlap (`[-1.77, +0.63]` / `[-1.58, +0.63]`) | **`1.823%`** (`4d: 2.015%`) | `15.674%` | `16.594%` | `ΔE_F = +1.165 mHa` |
| **`Cu50Ni50`** (`6.7274`) | Full (`[-1.82, +0.57]` / `[-1.62, +0.58]`) | **`0.751%`** (`Cu 0.932%`, `Ni 0.831%`) | `3.970%` (`Cu 5.084%`, `Ni 3.167%`) | `3.708%` (`Cu 4.575%`, `Ni 3.020%`) | **`0.399%`** (`ΔE_F = -0.464 mHa`) |
| **`Cu50Ni50`** | `3d` core `[-0.25, +0.05]` | **`0.610%`** (`Cu 0.877%`, `Ni 0.727%`) | `2.401%` (`Cu 4.045%`, `Ni 1.156%`) | `2.009%` (`Cu 3.280%`, `Ni 0.950%`) | — |
| **`Ag50Pd50`** (`7.5967`, seeded) | Full (`[-1.74, +0.65]` / `[-1.55, +0.66]`) | **`0.670%`** (`Ag 0.860%`, `Pd 0.785%`) | `7.301%` (`Ag 10.595%`, `Pd 5.641%`) | `7.016%` (`Ag 10.147%`, `Pd 5.328%`) | **`0.403%`** (`ΔE_F = -0.380 mHa`) |
| **`Ag50Pd50`** (seeded) | `4d` core `[-0.25, +0.05]` | **`0.567%`** (`Ag 0.891%`, `Pd 0.738%`) | `5.770%` (`Ag 11.035%`, `Pd 2.954%`) | `5.291%` (`Ag 10.239%`, `Pd 2.445%`) | — |
| **`Ni90Cr10`** (`6.6934`) | **Valence canonical `[-1.000, +0.555]`** | **`0.761%`** (`Ni 0.809%`, `Cr 0.669%`) | `3.002%` (`Ni 3.105%`, `Cr 3.917%`) | `2.918%` (`Ni 2.940%`, `Cr 3.866%`) | **`0.523%`** (`ΔE_F = -0.378 mHa`) |
| **`Ni90Cr10`** | `3d` core `[-0.250, +0.100]` | **`0.724%`** (`Ni 0.787%`, `Cr 0.605%`) | `1.530%` (`Ni 1.679%`, `Cr 2.510%`) | `1.399%` (`Ni 1.427%`, `Cr 2.474%`) | — |
| **`Ni90Cr10`** | **`Cr 3p` semicore `[-1.640, -1.000]` (separate)** | `3.422%` (`Cr 3.542%`) | `32.803%` (`Cr 33.960%`) | `34.431%` (`Cr 35.635%`) | Kept strictly separate from valence |

- **BAANDI vs JuKKR `l`-resolved parity (`l = 0..4`)**:
  - `Cu50Ni50`: `l0 1.197%`, `l1 1.049%`, `l2 (3d) 0.731%`, `l3 1.022%`, `l4 0.922%`
  - `Ag50Pd50`: `l0 1.030%`, `l1 0.834%`, `l2 (4d) 0.655%`, `l3 1.117%`, `l4 0.830%`
  - `Ni90Cr10` (valence): `l0 1.122%`, `l1 0.892%`, `l2 (3d) 0.784%`, `l3 0.728%`, `l4 0.873%`
- **`Ni90Cr10` `Cr 3p` semicore eigenvalues (strictly separated from valence)**: BAANDI 4-component Dirac live core (`Cr 3p3/2 = -1.224627 Ha`, `3p1/2 = -1.263328 Ha` rel `V_MTZ`) compared with MuST Dirac semicore (`Cr 3p3/2 = -1.224161 Ha`, `3p1/2 = -1.262385 Ha`) differs by **`-0.466 mHa`** on `Cr 3p3/2` (`|Δ| = 0.466 mHa`) and **`-0.943 mHa`** on `Cr 3p1/2` (`|Δ| = 0.943 mHa`) (`JuKKR` scalar-relativistic `Cr 3p = -1.2300 Ha`). Because all three DOS grids sweep below `-1.23 Ha` and pick up the sharp `eta = 0.005 Ha` `Cr 3p` resonance, evaluating `Cr 3p` in a separate semicore window avoids conflating a narrow semicore shift with valence `3d` alloy accuracy.

#### Self-Consistent Observables Summary

| System | Code | `E_F - V_avg(R_WS)` (Ha) | `dQ` (`e-`, species A / B) | `DOS(E_F)` (`/Ha`, tot / A / B) | `d`-Band Center `l = 2` (`eV` rel `E_F`) | BAANDI Inner CPA (`cpa_dual_start_check = true`) |
|---|---|---:|---|---|---|---|
| **Pure `Ag`** | BAANDI / JuKKR / MuST | `+0.26877` / `+0.26760` / `+0.28292` | `0` | `7.913` / `7.908` / `7.357` | `-4.251` / `-4.225` / `-4.629*` | Pure element |
| **`Cu50Ni50`** | BAANDI (`elec="none"`) | `+0.31790` | `-0.00456 / +0.00456` | `38.194 / 14.038 / 62.349` | `Cu -2.544`, `Ni -1.487` | `94/94` iters (`max_t_res = 9.90e-9`) |
| **`Cu50Ni50`** | JuKKR / MuST (`CC = 1`) | `+0.31836` / `+0.32087` | `∓0.00466` / `∓0.00971` | `37.423` / `37.205` | `Cu -2.558`, `Ni -1.497` (JK) | Genuine CPA audited on all 3 codes |
| **`Ag50Pd50`** | BAANDI (seeded) | `+0.24120` | `-0.02182 / +0.02182` | `24.501 / 8.347 / 40.654` | `Ag -3.622`, `Pd -1.880` | `155/155` iters (`max_t_res = 9.85e-9`) |
| **`Ag50Pd50`** | JuKKR / MuST (`CC = 1`) | `+0.24158` / `+0.24958` | `∓0.02183` / `∓0.04375` | `23.695` / `22.196` | `Ag -3.637`, `Pd -1.893` (JK) | Genuine CPA audited on all 3 codes |
| **`Ni90Cr10`** | BAANDI (`-0.65 Ha`) | `+0.33729` | `+0.02379 / -0.21406` | `54.911 / 55.593 / 48.773` | `Ni -1.690`, `Cr -1.074` | `40/40` iters (`max_t_res = 9.82e-9`) |
| **`Ni90Cr10`** | JuKKR / MuST (`CC = 1`) | `+0.33766` / `+0.33986` | `+0.02372 / -0.21352` (JK); `+0.03782 / -0.34036` (MuST) | `53.849` / `54.069` | `Ni -1.701`, `Cr -1.072` (JK) | Genuine CPA audited on all 3 codes |

`*` MuST `4d` center uses total DOS proxy (`l`-resolved `DOS` channels not emitted by default in that run). Note also that BAANDI's `screened_impurity_asa` (`beta_scr = 0.7`) on `Cu50Ni50` failed closed at `iter 2 -> 3` (`t_diff_inf = 1.325e-1 > 1e-6`), preserved verbatim as an unrelaxed dual-start gate check.

### Regime (c) — Same-Code External Reproducibility
Same-code external tool reproducibility checks (verifying that an independently built external binary reproduces matched-input expectations under identical settings) are strictly separated from cross-code validation. No private or held-out external reference numbers or external potential files are disclosed in this repository.

---

## 3. MuST `Include CPA/SRO Charge Correction` (`1` vs `0`) Causal A/B Experiment

To isolate the causal effect of MuST's `Include CPA/SRO Charge Correction` flag (`Vmad`), controlled paired runs with an **exact 1-line input diff** (`1` vs `0`, `0` inner CPA warnings across all arms, `eta = 0.005 Ha`, zero shift) were executed on all three binary alloys and audited against unchanged BAANDI `46bc662f` and JuKKR `v3.6` outputs:

| Alloy (Window) | `dQ` (`CC = 1 -> 0`) vs BA / JK | `Vmad` (`CC = 1 -> 0`, Ry) | Direct `CC = 1 vs 0` `L1` | BA vs MuST (`CC = 1 -> 0`) | JK vs MuST (`CC = 1 -> 0`) | `E_F - V_avg(R_WS)` (`CC = 1 -> 0`, Ha) |
|---|---|---|---:|---|---|---|
| **`Ag50Pd50`** (full) | `Ag`: `-0.0438 -> -0.0288` (`-0.0218`) | `±0.01629 -> 0` | `1.223%` (`Ag 2.10%`) | `7.287% -> 7.957%` (`4d`: `5.77% -> 6.96%`) | `7.016% -> 7.695%` | `0.24958 -> 0.25017` |
| **`Ni90Cr10`** (valence) | `Cr`: `-0.3404 -> -0.2130` (`-0.2141 / -0.2135`) | `+0.14383 -> 0` | `0.372%` (`Cr 2.30%`) | `3.002% -> 2.953%` (`Cr 3.92% -> 3.03%`) | `2.918% -> 2.925%` | `0.33986 -> 0.33954` |
| **`Ni90Cr10`** (`3d` core) | `BA-MuST V_Cr(R_WS)`: `-26.63 -> -0.54 mHa` (`49x`) | — | `0.350%` (`Cr 2.50%`) | `1.530% -> 1.384%` (**`Cr 2.51% -> 1.36%`**) | `1.399% -> 1.325%` (**`Cr 2.47% -> 1.47%`**) | — |
| **`Ni90Cr10`** (`Cr 3p` sep) | `BA-MuST V_Cr(0.5)`: `+3.02 -> -3.61 mHa` | — | `17.133%` | `32.78% -> 48.99%` | `34.42% -> 50.23%` | — |
| **`Cu50Ni50`** (full) | `Cu`: `-0.0097 -> -0.0064` (`-0.0046 / -0.0047`) | `±0.00408 -> 0` | `0.176%` (`Cu 0.40%`) | `3.965% -> 4.092%` (`3d`: `2.40% -> 2.60%`) | `3.708% -> 3.818%` | `0.32087 -> 0.32096` |

**Explicit Causal Scope & Caveat**:
- Turning `Charge Correction` off (`1 -> 0`) causally reduces `|dQ|` by **`34%–37%`** across all three alloys (bringing `Ni90Cr10` `dQ_Cr` within `0.0005–0.0011 e-` of BAANDI/JuKKR), collapses `Ni90Cr10` boundary `V_Cr(R_WS)` offset `49x`, and cuts `Ni90Cr10` `Cr 3d` virtual-bound-state `L1` nearly in half (`2.51% -> 1.36%`).
- However, it **does NOT explain** the residual `Ag50Pd50` (`7.3% -> 8.0%`), `Cu50Ni50` (`3.8% -> 4.1%`), `Ni90Cr10` valence (`3.0%`), or `Cr 3p` semicore (`32.8% -> 49.0%`) differences, and **does NOT prove a unique physical cause** for the remaining cross-code differences (which also appear in pure fcc `Ag` where `dQ = 0` and CPA/CC are absent; any attribution to specific ASA/MT potential or boundary-condition details remains a hypothesis).

---

## 4. `Ag50Pd50` Seeding Limits and Fail-Closed Behavior

- **Qualified BAANDI-native pure-component start (production)**: initializing `Ag50Pd50` from BAANDI's own converged pure-`Ag` and pure-`Pd` checkpoints passes `cpa_dual_start_check = true` (`dual_start_tol = 1e-6`, unmixed `cpa_res < 1e-8`) on **`155/155`** SCF iterations (`32/32` contour nodes) and reproduces JuKKR `v3.6` to **`0.670%`** (`4d: 0.567%`).
- **Raw Thomas-Fermi atomic start (preserved fail-closed limit)**: both raw atomic start and pure-component start pass **`32/32`** contour nodes at `iter 0`. During early unscreened SCF iterations, transient inter-species potential overshoot (`ΔV(R_WS) = -101.9 mHa` under Anderson `beta = 0.1` at `iter 2 -> 3`, `-45.3 mHa` under Linear `beta = 0.03` at `iter 9 -> 10`, vs `-10.1 mHa` converged) triggers a fail-closed dual-start halt at a **single contour node — Node 31** (`Im(z) ~ 0.002 Ha`; nodes `0..30` all pass `<= 1.53e-8`):
  - **Anderson (`beta = 0.1`, `iter 2 -> 3` `[eval 1]`, `E_F = 0.06108 Ha`)**: `Re(t_Ag) * Re(t_Pd) < 0` in `l = 0, 1, 4` creates harmonic-mean VCA cancellation (`rho_1 = 0.0699`, **`|t_VCA / t_ATA| = 203.9x`**), kicking VCA to an unphysical advanced root (`max Im(tau_ii) = +0.1578`, `t_diff = 3.668e-1`).
  - **Linear (`beta = 0.03`, `iter 9 -> 10` `[eval 3]`, `E_F = 0.13858 Ha`)**: `Pd s/p` Ramsauer zero-crossing yields positive `init Im(t_VCA) = +3.649e-3`, kicking VCA to an advanced root (`max Im(tau_ii) = +0.1060`, `t_diff = 9.949e-2`).
- **Offline diagnostic analysis (production fail-closed behavior preserved unchanged)**:
  - On raw endpoints at Node 31, real-space ASA `DOS_c` stays positive even on the unphysical VCA root (`+188.99` / `+6.58 /Ha`), whereas `max Im(tau_ii) <= 0` cleanly separates VCA (`+0.158`, `+0.106`) from ATA (`-1.84e-8`, `-2.38e-7`).
  - Both `Im(z)` analytic continuation (`0.50 -> eta_31`, ATA- and VCA-anchored chains agreeing to `<= 1.49e-8` and selecting direct ATA) and sequential contour-adjacent warm-starting (`t_eff(z_{k-1}) -> z_k` vs `ATA`) pass **`32/32`** nodes (`tol = 1e-6`, `max <= 1.70e-8`) across all tested failing and converged states, while **`9/9`** adversarial `Im(t_init) > 0` negative controls are caught fail-closed by both `dual_start_tol = 1e-6` and `Im(tau_ii) <= 0`. These results are documented strictly as offline diagnostics; production `baandi kkr` retains the unrelaxed fail-closed dual-start gate.

---

## 5. Independent Negative Controls

Two compact 1-line-diff negative controls confirm that the cross-code DOS validation is sensitive to genuine CPA self-consistency and scalar-relativistic valence physics:

1. **`Ni90Cr10` MuST `Maximum Effective Medium Iterations = 0` (ATA-only) Fixed-Potential Control**:
   - Sole 1-line diff (`1000 -> 0`) on identical converged potentials (`0` inner CPA blocks vs `261` blocks / `1358` iter lines in genuine CPA; single-site `SS_DOS` bit-identical).
   - Direct ATA vs CPA separation: `3d` core Total `L1 = 2.335%`, Ni `2.778%`, **`Cr L1 = 5.287%` (`Linf = 21.611%`)**; canonical valence Total `1.924%`, Cr `3.964%`.
   - `DOS_Cr(E_F)` collapses **`-14.68%`** (`49.17 -> 41.95 /Ha`, vs BAANDI `48.77` and JuKKR `49.14`), degrading `3d` core agreement against both BAANDI (`Total 1.531% -> 3.267%`, `Cr 2.509% -> 6.415%`) and JuKKR (`Total 1.399% -> 3.282%`, `Cr 2.475% -> 6.548%`).
2. **Pure `Ag` MuST `Val. Electron Rel = 0` (Non-Relativistic Valence) Control**:
   - Sole 1-line diff (`Val. Electron Rel :: 1 -> 0`, keeping `Core Electron Rel :: 1`), converged in `31` SCF iterations.
   - Turning valence relativity off shifts `E_F` by **`+0.01595 Ry (+0.2170 eV)`** and shifts the `4d` band center `-79.6 meV` deeper (`-4.442 -> -4.522 eV`), producing a direct NR vs SR `4d` `L1 = 7.510%` (`Linf = 16.009%`, valence `6.131%`) and widening the `4d` gap against both BAANDI SR (`19.606% -> 24.006%`) and JuKKR SR (`21.027% -> 25.381%`).

---

## 6. Public-Safe Reproducible Commands

```bash
# 1. Generate independent neutral Wigner-Seitz Thomas-Fermi + VWN5 starting potentials
python3 -I scripts/gen_kkr_atomic_start_potential.py \
  --z-atom 47 --fcc-a-bohr 7.5967 \
  --output-csv work/ag_atomic_start.csv \
  --receipt-out work/ag_atomic_start_receipt.json

# 2. Validate and run a BAANDI KKR / KKR-CPA calculation
baandi kkr work/kkr_input.toml --validate-only
baandi kkr work/kkr_input.toml --output-dir work/results

# 3. Fail-closed compatibility preflight audit on an external deck directory (local user data)
baandi kkr-preflight path/to/deck_dir \
  --output work/preflight_audit.json \
  --spin-policy reject_split \
  --resampling-policy reject_deficit \
  --vwn-variant vwn5

# 4. Clean-room conversion of user-supplied MuST ASA ASCII potential files to native BAANDI CSV
baandi kkr-import-must path/to/species_a_pot path/to/species_b_pot \
  --output-dir work/imported_pots \
  --source-unit rydberg \
  --source-quantity r_times_v_total_ry

# 5. Run the source-coded fail-closed three-way DOS comparator and its fixture test suite
python3 -I scripts/compare_kkr_threeway_dos.py \
  --config path/to/comparison_spec.json \
  --out-json work/compare_report.json \
  --out-md work/compare_report.md

python3 -I scripts/tests/test_compare_kkr_threeway_dos.py -v
```
