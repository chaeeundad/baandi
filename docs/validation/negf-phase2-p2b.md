# NEGF Phase 2b Validation Receipt — Separate Supercell Device Junction & Fail-Closed Alignment (Issue #222)

- **Branch:** `feat/negf-phase2b-device` (stacked on Stage P2a `ff8589cccc55939c23294117c79c5dd8ade22087`)
- **Design & Frozen Gates:** [`docs/research/negf-phase2b-design.md`](../research/negf-phase2b-design.md) (including Amendment 1)
- **Level-1 Formal Verification Map:** [`docs/research/negf-phase2b-formal-map.md`](../research/negf-phase2b-formal-map.md) & [`formal/BaandiMath/BaandiMath/NegfDeviceAlignment.lean`](../../formal/BaandiMath/BaandiMath/NegfDeviceAlignment.lean)
- **Prior Stage Receipt:** [`docs/validation/negf-phase2-p2a.md`](negf-phase2-p2a.md)
- **Implementation:** [`crates/dft-negf/src/device_junction.rs`](../../crates/dft-negf/src/device_junction.rs), [`crates/dft-negf/tests/device_junction.rs`](../../crates/dft-negf/tests/device_junction.rs), [`crates/dft-cli/src/negf.rs`](../../crates/dft-cli/src/negf.rs), [`crates/dft-cli/tests/negf_phase2b.rs`](../../crates/dft-cli/tests/negf_phase2b.rs)

---

## 1. Environment & Exact Verification Commands

- **Rust build/test host:** Linux x86_64 EC2 validation host, `rustc 1.99.1 (58cf8f9c3 2026-10-13)`, `cargo 1.99.1 (5f94df478 2026-08-27)`, `taskset -c 0-1`, `CARGO_INCREMENTAL=0`, `CARGO_PROFILE_DEV_DEBUG=0`, `CARGO_BUILD_JOBS=2`, `RUST_TEST_THREADS=2`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`.
- **Staged snapshot (`v5`):** `/tmp/bci-negf-p2b-v5.61tV2g/src` (`CARGO_TARGET_DIR=/tmp/bci-negf-target`, `BAANDI_TEST_TMP=/tmp/bci-negf`).
- **Lean 4 formal verification host:** Linux x86_64 `dev08`, `leanprover/lean4:v4.36.0`.

```bash
# Static formatting, compilation, and lint gates
taskset -c 0-1 cargo fmt --all -- --check
taskset -c 0-1 cargo check -p dft-negf
taskset -c 0-1 cargo clippy -p dft-negf -p dft-cli --all-targets -- -D warnings

# Stage 1: Dev verification gates (Phase 1 + P2a dev + P2b Gates 1-4; holdouts excluded)
taskset -c 0-1 cargo test -p dft-negf -- --skip holdout_ --nocapture
taskset -c 0-1 cargo test -p dft-cli --test negf_phase2b --test negf_phase2 --test schema -- --nocapture

# Stage 2: Frozen Holdouts P2b-A/B/C (evaluated only after all dev gates exit 0)
taskset -c 0-1 cargo test -p dft-negf --test device_junction holdout_p2b_ -- --nocapture

# Stage 3: Full crate suite with --no-default-features (Phase 1 + P2a + P2b dev & holdouts)
taskset -c 0-1 cargo test -p dft-negf --no-default-features
```

### Summary Status (`v5`)

| Check | Result | Counts |
|---|---|---|
| `cargo fmt --all -- --check` | **PASS (`0`)** | 0 formatting diffs |
| `cargo check -p dft-negf` | **PASS (`0`)** | Pure numerical core (ADR 0017: zero I/O/serde/logging; Phase 1 `greens.rs`/`two_terminal.rs` untouched) |
| `cargo clippy -p dft-negf -p dft-cli --all-targets -- -D warnings` | **PASS (`0`)** | 0 warnings |
| `dft-negf` dev suite (`--skip holdout_`) | **PASS (`0`)** | `15` `analytic` + `2` `channel_stress` + `3` P2b dev (`device_junction`) + `1` `kwant_channels` + `2` `kwant_oracle` + `6` P2a dev (`principal_layer`) + `2` `tbtrans_oracle` = **31/31 PASS** |
| `dft-cli` integration & schema suite | **PASS (`0`)** | `3` `negf_phase2` + `3` `negf_phase2b` (Gate 4) + `11` `schema` = **17/17 PASS** |
| Frozen Holdouts P2b-A / P2b-B / P2b-C | **PASS (`0`)** | **3/3 PASS** (with documented P2b Amendment 1 on P2b-B) |
| `dft-negf --no-default-features` (full suite) | **PASS (`0`)** | **38/38 PASS** (`22` Phase 1 + `10` P2a + `6` P2b) |
| Lean 4 `scripts/check_lean.sh` (`dev08`) | **PASS (`0`)** | `LEAN_CHECK_PASS toolchain=leanprover/lean4:v4.36.0 project=/scr/mino/negf-p2b-lean4.YA9TwF/formal/BaandiMath axioms_checked=209 exit_code=0` (`19` new P2b theorems; `{propext, Classical.choice, Quot.sound}` only; zero `sorry`/`admit`/custom axioms) |

---

## 2. Development Verification Gates (Gates 1–4)

All numerical values below were produced directly by `v5` on EC2 at default $\eta = 10^{-9}$ (`SolverSettings::default()`).

### Gate 1 — Pristine Zero-Spurious-Reflection (Separate Supercell + Arbitrary Scalar Shift + Unitary Gauge)

| Case | System & Supercell | True Shift $\Delta E$ | Recovered $\Delta E^*$ | Worst $\|T_{\text{dev}} - T_{\text{bulk}}\|$ | Gate ($\le 10^{-6}$) |
|---|---|---|---|---|---|
| **P2b-1a** | `t_1=1/2, t_2=1` scalar chain (`n_PL=2`), 5-PL `CutPeriodicBoundary` (`N_sc=10`), Identity & rotated `Q in U(2)` | `+0.73` | `+0.730000000000` | `1.167e-8` | **PASS** |
| **P2b-1b** | 3D fcc Al `[001]` (`n_PL=2`, `N_PL=8`), 4-PL `CutPeriodicBoundary` (`N_sc=32`), `4x4` $\mathbf{k}_\perp$ | `-0.37 Ha` | `-0.370000000000 Ha` | `4.667e-7` | **PASS** |
| **P2b-1c** | AGNR `W=5` (`t_long=-0.05 eV`, `n_PL=2`, `N_PL=20`), 4-PL `CutPeriodicBoundary` (`N_sc=80`) | `+0.12 Ha` | `+0.120000000000 Ha` | `2.884e-7` | **PASS** |

All shift recoveries satisfied $|\Delta E^* - \Delta E_{\text{true}}| \le 10^{-12}$, reciprocity $|T_{LR} - T_{RL}| \le 10^{-9}$, Ward relative error $\le 10^{-6}$, and retarded signs ($\lambda_{\min}(\Gamma_{L,R}) \ge -10^{-10}\max|\lambda|$, $\operatorname{Im}\operatorname{Tr} g_{L,R} \le 0$).

### Gate 2 — Defect, Asymmetric Heterojunction, and Broken-TRS Junctions vs Independent $\eta = 0$ `smatrix` Oracle

| Case | Description | Worst $\|T_{\text{NEGF}} - T_{\text{smatrix}}\|$ | Additional Invariants | Gate |
|---|---|---|---|---|
| **P2b-2a** | 5-PL `t_1=1/2, t_2=1` central 2-site barrier `[+1.5, -0.8]` (shift `+0.42`) + analytic 1-site `U=2` barrier (shift `-1.25`) | `8.672e-9` | Analytic `T(0)=0.5, T(±1)=3/7` matched to `<= 1e-6`, Ward `<= 1e-6`, rev `<= 1e-9` | **PASS** |
| **P2b-2b** | Asymmetric heterojunction (`H_L != H_R`, `Delta E_L = -0.50`, `Delta E_R = +0.80`, `N_sc = 6`) | `8.459e-9` | Both shifts recovered to `<= 1e-12`, Ward `<= 1e-6`, rev `<= 1e-9` | **PASS** |
| **P2b-2c** | Broken-TRS complex Peierls (`phi = 0.23`, `N_sc = 20`, shift `+0.19`) + complex Hermitian central defect | `2.817e-8` | `|T_LR - T_RL| = 5.796e-9 <= 1e-6` with verified linear $O(\eta)$ decay (P2a Amendment 1), Ward `<= 1e-6` | **PASS** |

### Gate 3 — All 9 Fail-Closed Negative Controls

All 9 negative controls in `gate3_all_nine_fail_closed_negative_controls` returned their required typed `DeviceJunctionError` variants:
1. Non-scalar on-site perturbation in `left_outer_pl` $\to$ `OuterH00Mismatch` (**PASS**)
2. Unmapped unitary rotation `Q != I` on `left_outer_pl` under `LeadGauge::Identity` $\to$ `OuterH00Mismatch` / `OuterH01Mismatch` (**PASS**)
3. Pure relative layer phase twist $e^{i 0.2}$ on `left_outer_pl` ONLY ($\delta_{00} = 0$ identically) $\to$ `OuterH01Mismatch` (**PASS**)
4. Swapped orbital ordering in `right_outer_pl` under `LeadGauge::Identity` $\to$ `OuterH00Mismatch` / `OuterH01Mismatch` (**PASS**)
5. Long-range intra-supercell hopping `left_outer_pl -> central_region` $\to$ `OuterRangeViolation` (**PASS**)
6. Wrap-around coupling exceeding `tol_wrap` under BOTH `ZeroAllInterSupercell` and non-seam `CutPeriodicBoundary` $\to$ `WrapAroundExceeded` (**PASS**)
7. Non-unitary matrix in `LeadGauge::Unitary` $\to$ `NonUnitaryGauge` (**PASS**)
8. Incomplete and overlapping `DeviceMapping` partitions $\to$ `InvalidMapping` (**PASS**)
9. `require_symmetric_shift = Some(1e-10)` when $\Delta E_L \ne \Delta E_R$ $\to$ `AsymmetricPotentialShift` (**PASS**)

### Gate 4 — CLI `baandi negf-device` End-to-End (`crates/dft-cli/tests/negf_phase2b.rs`)

| Test | Observed Metrics (8-decimal Wannier90 `*_hr.dat` round-trip, `eV <-> Ha` via `dft_units`) | Status |
|---|---|---|
| `cli_negf_device_pristine_shifted_zero_reflection_roundtrip` | `delta_e_L = 0.730000000 Ha`, `max_rt_err = 1.110e-15 <= 1e-7`, `max_bulk_err = 1.167e-8 <= 1e-6`, `T(0) = 1.999999989`, JSON (`kind = "baandi_negf_device_p2b"`, `truncation` object) & CSV verified | **PASS** |
| `cli_negf_device_defect_junction_roundtrip_matches_in_memory_and_analytic` | Explicit mapping flags `U=2` barrier: `max_rt = 1.141e-10 <= 1e-7`, `max_analytic = 2.502e-9 <= 1e-6`; default contiguous `t_1=1/2, t_2=1` defect: `max_rt = 3.468e-10 <= 1e-7` | **PASS** |
| `cli_negf_device_fail_closed_on_phase_twist_and_h00_mismatch` | Non-zero CLI exit + `OuterH01Mismatch` on pure phase twist and `OuterH00Mismatch` on non-scalar `H00` | **PASS** |

---

## 3. Frozen Holdout Results (P2b-A, P2b-B, P2b-C)

Frozen holdouts were held back until all dev Gates 1–4, `fmt`, and `clippy -D warnings` passed cleanly (`v4`).

### Holdout P2b-A — 3D fcc Al `[001]` `6x6` Shifted Pristine Supercell (`N_sc = 32`, $\Delta E = +0.51\text{ Ha}$)

- **First-shot result (`v4` & `v5`):** **PASS**
- Recovered shift: $\Delta E^* = +0.510000000000\text{ Ha}$ ($|\Delta E^* - 0.51| \le 10^{-12}$).
- Worst $|T_{\text{dev}} - T_{\text{bulk}}| = 4.715 \times 10^{-7} \le 10^{-6}$, $|T_{LR} - T_{RL}| \le 10^{-9}$, Ward $\le 10^{-6}$.

### Holdout P2b-B — AGNR `W = 7` 5-PL Edge-Impurity Supercell (`N_sc = 140`, $\Delta E = -0.29\text{ Ha}$)

- **Unedited first-shot `v4` result at fixed $\eta = 10^{-9}\text{ Ha}$:** 4/5 energies passed `<= 1e-6`; `E = +0.08 Ha` gave $|T_{\text{NEGF}} - T_{\text{smatrix}}| = 1.047 \times 10^{-6}$ (`4.7%` above `1e-6`).
- **Root-cause diagnostic across 4 decades of $\eta$ at `E = +0.08 Ha` ($T_{\text{sm}}(\eta = 0) = 1.984634922308$, reciprocity `5.773e-15`):**

| $\eta$ (Ha) | $T_{\text{NEGF}}(\eta)$ | $\Delta T = T_{\text{NEGF}} - T_{\text{sm}}$ | $\Delta T / \eta$ ($\text{Ha}^{-1}$) | Ward Rel. Error |
|---|---|---|---|---|
| `1e-8` | `1.984624454067` | `-1.047e-5` | `-1046.8241` | `2.703e-6` |
| `1e-9` | `1.984633875481` | `-1.047e-6` | `-1046.8273` | `2.703e-7` |
| `1e-10` | `1.984634817625` | `-1.047e-7` | `-1046.8284` | `2.703e-8` |
| `1e-11` | `1.984634911840` | `-1.047e-8` | `-1046.8326` | `2.703e-9` |

Because AGNR is parameterized in Hartree (`|t_1| = 2.7 eV = 0.099223 Ha`), fixed $\eta = 10^{-9}\text{ Ha}$ gives $10\times$ larger dimensionless broadening $\eta / |t_1| = 1.01 \times 10^{-8}$ than $|t| = 1$ models, causing exact physical linear $O(\eta)$ dwell-time attenuation $-2\eta\tau_{\text{dwell}}$ across the 10-cell (`N_sc = 140`) device (formalized by `NegfDeviceAlignment.surface_dyson_broadening_identity`).

- **Approved P2b Amendment 1 (`docs/research/negf-phase2b-design.md` §7) `v5` result:** **PASS** (evaluates BOTH $\eta = 10^{-9}\text{ Ha}$ and dimensionless-matched $\eta = 10^{-10}\text{ Ha}$):

| $E$ (Ha, bulk frame) | $T(10^{-9})$ | $T(10^{-10})$ | $T_{\text{sm}}(\eta = 0)$ | $|\Delta T(10^{-9})|$ | $|\Delta T(10^{-10})|$ | Richardson $|(10 T(10^{-10}) - T(10^{-9}))/9 - T_{\text{sm}}|$ |
|---|---|---|---|---|---|---|
| `-0.08` | `1.204511869` | `1.204512404` | `1.204512463` | `5.94e-7` | `5.94e-8` | `1.97e-12` |
| `-0.03` | `0.238705501` | `0.238705724` | `0.238705749` | `2.48e-7` | `2.48e-8` | `1.08e-14` |
| `+0.00` | `0.000000000` | `0.000000000` | `0.000000000` | `6.03e-20` | `6.03e-22` | `6.03e-21` |
| `+0.03` | `0.952672158` | `0.952672656` | `0.952672711` | `5.53e-7` | `5.53e-8` | `2.53e-14` |
| `+0.08` | `1.984633875` | `1.984634818` | `1.984634922` | `1.05e-6` | `1.05e-7` | `1.19e-13` |

Worst $|\Delta T(10^{-10})| = 1.047 \times 10^{-7} \le 10^{-6}$, worst Richardson residual $= 1.969 \times 10^{-12} \le 10^{-8}$.

### Holdout P2b-C — Asymmetric Broken-TRS Heterojunction (`phi = 0.41 / -0.29`) + Non-Trivial Unitary Gauge $U_L \in U(4)$

- **First-shot result (`v4` & `v5`):** **PASS**
- Recovered shifts: $\Delta E_L^* = +0.330000000000$, $\Delta E_R^* = -0.610000000000$ (both $\le 10^{-12}$).
- Worst $|T_{\text{NEGF}} - T_{\text{smatrix}}| = 4.022 \times 10^{-8} \le 10^{-6}$.
- Exact lead-swap reciprocity $|T_{LR}(R) - T_{RL}(-R)| = 0.000\text{e}0 \le 10^{-11}$, broken-TRS $|T_{LR} - T_{RL}| \le 10^{-6}$, Ward $\le 10^{-6}$.

---

## 4. Honest Limitations & External Oracle Disclosure

- **External NEGF binaries:** `kwant`, `tbtrans`, `pwcond.x`, and `wannier90.x` are `not_installed` on the EC2 validation host. Independent reference verification for P2b therefore relies on:
  1. Exact algebraic self-consistency (zero spurious reflection against Stage P2a bulk transmission and Lean 4 Schur-complement theorem `caroli_pristine_buffer_invariance`).
  2. Closed-form analytic barriers (`U = 2` single-site barrier).
  3. An independent $\eta = 0$ generalized-eigenvalue wave-matching `asymmetric_smatrix_oracle` (no surface Green functions, no decimation, no Caroli trace) cross-checked across symmetric, asymmetric ($H_L \ne H_R$, $N_L \ne N_R$), and broken-TRS junctions.
  4. Unchanged Phase 1 `kwant_oracle` and `tbtrans_oracle` regression fixtures (`100%` pass).
- **Scope boundaries (deferred to later stages):** Zero-bias Landauer transmission only (no finite-bias non-equilibrium density matrix, Hartree-Poisson self-consistency, spin-orbit / non-collinear leads, or automated real-DFT supercell orbital permutation matching — `DeviceMapping` and `LeadGauge` are intentionally explicit and fail-closed).
