# NEGF Stage 4C + 4D-1D Validation Receipt — Keldysh Nonequilibrium Density Matrix & 1D Self-Consistent Open-Boundary Poisson–NEGF (Issue #222)

- **Branch:** `feat/negf-phase4-keldysh-scf` (stacked on Stage P3 `782ac2e6`, Draft PR `#237`)
- **Model Provenance Tag:** `model = "tight_binding_poisson_negf_1d_model"` (1D discrete open-boundary Poisson–NEGF tight-binding model; explicitly NOT full 3D plane-wave open-boundary Kohn–Sham DFT)
- **Design & Frozen Gates:** [`docs/research/negf-phase4-keldysh-scf-design.md`](../research/negf-phase4-keldysh-scf-design.md)
- **Level-1 Formal Verification Map:** [`docs/research/negf-phase4-keldysh-scf-formal-map.md`](../research/negf-phase4-keldysh-scf-formal-map.md) & [`formal/BaandiMath/BaandiMath/NegfKeldyshScf.lean`](../../formal/BaandiMath/BaandiMath/NegfKeldyshScf.lean)
- **Deferred Phase 4 Roadmap (Stage 4D-3D):** [`docs/research/negf-phase4-roadmap.md`](../research/negf-phase4-roadmap.md)
- **Prior Stage Receipts:** [`docs/validation/negf-phase2-p2a.md`](negf-phase2-p2a.md), [`docs/validation/negf-phase2-p2b.md`](negf-phase2-p2b.md), [`docs/validation/negf-phase3-iv.md`](negf-phase3-iv.md)
- **Implementation:** [`crates/dft-negf/src/keldysh_scf.rs`](../../crates/dft-negf/src/keldysh_scf.rs), [`crates/dft-negf/tests/keldysh_scf.rs`](../../crates/dft-negf/tests/keldysh_scf.rs)

---

## 1. Environment & Exact Verification Commands

- **Rust build/test host:** Linux x86_64 EC2 validation host, `rustc 1.99.1 (58cf8f9c3 2026-10-13)`, `cargo 1.99.1 (5f94df478 2026-08-27)`, `taskset -c 0-1`, `CARGO_INCREMENTAL=0`, `CARGO_PROFILE_DEV_DEBUG=0`, `CARGO_BUILD_JOBS=2`, `RUST_TEST_THREADS=2`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`.
- **Staged snapshot (`v2`):** `/tmp/bci-negf-p4-v2.gnq21O/src` (`CARGO_TARGET_DIR=/tmp/bci-negf-target`, `BAANDI_TEST_TMP=/tmp/bci-negf`).
- **Lean 4 formal verification host:** Linux x86_64 `dev08`, `leanprover/lean4:v4.36.0`.

```bash
# Static formatting, compilation, and lint gates
taskset -c 0-1 cargo fmt --all -- --check
taskset -c 0-1 cargo check -p dft-negf
taskset -c 0-1 cargo clippy -p dft-negf -p dft-cli --all-targets -- -D warnings

# Stage 1: Dev verification gates (Phase 1 + P2a/P2b/P3/P4 dev; holdouts excluded)
taskset -c 0-1 cargo test -p dft-negf -- --skip holdout_ --nocapture

# Stage 2: Frozen Holdouts P4-A & P4-B (evaluated only after all dev gates exit 0)
taskset -c 0-1 cargo test -p dft-negf --test keldysh_scf holdout_p4_ -- --nocapture

# Stage 3: --no-default-features suite + CLI schema/doc-link check
taskset -c 0-1 cargo test -p dft-negf --no-default-features -- --skip holdout_p3_b
taskset -c 0-1 cargo test -p dft-cli --test schema
```

### Summary Status (`v2`)

| Check | Result | Counts |
|---|---|---|
| `cargo fmt --all -- --check` | **PASS (`0`)** | 0 formatting diffs |
| `cargo check -p dft-negf` | **PASS (`0`)** | Pure numerical core (ADR 0017: zero I/O/serde/logging; Phase 1 `greens.rs`/`two_terminal.rs` untouched) |
| `cargo clippy -p dft-negf -p dft-cli --all-targets -- -D warnings` | **PASS (`0`)** | 0 warnings |
| `dft-negf` dev suite (`--skip holdout_`) | **PASS (`0`)** | `2` unit tests (`gk15` + `ozaki_64_poles`) + `15` `analytic` + `2` `channel_stress` + `3` P2b dev + `4` P4 dev (`keldysh_scf`) + `1` `kwant_channels` + `2` `kwant_oracle` + `4` P3 dev + `6` P2a dev + `2` `tbtrans_oracle` = **41/41 PASS** |
| Frozen Holdouts P4-A & P4-B | **PASS (`0`)** | **2/2 FIRST-SHOT PASS** (2.38 s total, zero amendments) |
| `dft-negf --no-default-features` (`--skip holdout_p3_b`) | **PASS (`0`)** | **51/51 PASS** (all `6/6` `keldysh_scf`, `22/22` Phase 1, `10/10` P2a, `6/6` P2b, `5/5` P3 dev+P3-A, `2/2` unit; `holdout_p3_b` unchanged since P3 `#237`) |
| `dft-cli --test schema` (`doc_links_resolve`, etc.) | **PASS (`0`)** | **11/11 PASS** |
| Lean 4 `scripts/check_lean.sh` (`dev08`) | **PASS (`0`)** | `LEAN_CHECK_PASS toolchain=leanprover/lean4:v4.36.0 project=/scr/mino/negf-p4-lean3.NMMQIZ/formal/BaandiMath axioms_checked=256 exit_code=0` (`24` new P4 theorems; `{propext, Classical.choice, Quot.sound}` only; zero `sorry`/`admit`/custom axioms) |

---

## 2. Development Verification Gates (Dev Gates 1–4)

All numerical values below were produced directly by `v2` on EC2 (all 4 P4 dev gates completed in `2.16 s`).

| Gate | System & Oracle | Observed Metric | Frozen Bound | Status |
|---|---|---|---|---|
| **Dev 1a** | Single-site `WideBandSystem` ($E_0 = 0.25, \Gamma_L = 0.30, \Gamma_R = 0.10$, $V \in \{0, 0.6\}$, $\alpha_V = 0.4$): $T=0$ exact $\arctan$; finite-$T$ ($k_B T = 0.05$ and unequal $0.04/0.08$) via cutoff-free tangent G7-K15 vs 8192-panel Simpson; dual-anchor parity | $T=0$: `1.110e-16`; finite-$T$: `6.470e-14`; `anchor_diff`: `6.661e-16` | $\le 10^{-10}$ | **PASS** |
| **Dev 1b** | 5-site `TwoTerminalSystem` ($[0, 0.3, 0.7, 0.2, 0]$, $E_F = 0.1, V = 0.5, k_B T = 0.05, \eta = 10^{-11}$, Ozaki $M = 64$): dual-anchor parity, Hermiticity, $\delta\rho_{\text{neq}}^{(R)} \succeq 0$, spectrum $\in [0, 1]$, $V=0$ $\operatorname{Tr}(\rho)$ vs exact Van-Hove-free $E=-2\cos u$ DOS integral | `anchor_diff`: `7.955e-12`; $\lambda_{\min}(\delta\rho_{\text{neq}})$: `+2.214e-11`; $\|\rho - \rho^\dagger\|_F \le 10^{-12}$; $|\operatorname{Tr}(\rho) - N_{\text{DOS}}|$: `2.674e-11` | `anchor <= 1e-10`, DOS `<= 1e-9` | **PASS** |
| **Dev 2** | `solve_poisson_1d_dirichlet` ($N \in \{1, 5, 20\}$, exact linear-ramp superposition + $O(N)$ Thomas): vacuum ramp, discrete sine eigenfunction, constant boundary shift, residual | vac: `0.000e0`; sine: `1.599e-14`; shift: `1.554e-15`; res: `7.550e-15` | vac/shift $\le 10^{-14}$, sine/res $\le 10^{-13}$ | **PASS** |
| **Dev 3** | **Gold-standard bias-gauge invariance:** Asymmetric 5-site `TwoTerminalSystem` ($[0, 0.6, 0.1, -0.2, 0]$, $\kappa = 0.5, E_F = 0.1, k_B T = 0.05, V = 0.6, \eta = 10^{-11}, g_s = 2$) across $\alpha_V \in \{0, 0.3, 0.5, 1.0\}$ vs Phase 3 fixed-$H$ contrast | $I_{\text{SCF}} = 1.163581704$ (`dI = 6.66e-16`, `dn = 2.22e-16`, `dv = 3.33e-16`, 10 Anderson iters); fixed-$H$ drift = `1.185e-2` | $\le 10^{-9}$ (fixed-$H$ drift $> 10^{-2}$) | **PASS** |
| **Dev 4** | Single-level Hartree charging (`WideBandSystem`, $E_0 = 0.2, \Gamma_L = 0.25, \Gamma_R = 0.15, n_0 = 0.5, U = 0.8 \implies \kappa = 1.6, V = 0.7, k_B T = 0.04$, $\alpha_V \in \{0.5, 0.2\}$) vs independent 1D bisection + 5 fail-closed negative controls | `worst_nd`: `2.237e-14`; `worst_I`: `5.540e-14`; `5/5` fail-closed errors (`kappa < 0`, `max_iterations = 1`, `max_ozaki_poles = 2`, `bias = NaN`, non-Hermitian $H_D$) | $\le 10^{-10}$, all 5 `Err(...)` | **PASS** |

---

## 3. Frozen Holdout Results (First-Shot Pass)

Frozen holdouts were held back until all dev gates, `fmt`, and `clippy -D warnings` passed cleanly. Both holdouts passed on the very first run (`2.38 s` total) with zero amendments.

### Holdout P4-A — Asymmetric 7-Site Double-Barrier Resonant Tunneling Junction ($\kappa = 0.45$, $\alpha_V = 0.25$ vs $0.75$)

| Bias $V$ | $I_{\text{SCF}}$ ($e/h$) | $|I(0.25) - I(0.75)|$ | $\|n^*(0.25) - n^*(0.75)\|_\infty$ | $\|(v^*(0.75) - v^*(0.25)) - 0.5 V\mathbf{1}\|_\infty$ | $\|v^* - v_{\text{ramp}}\|_\infty$ (Charging) | `anchor_diff_frob` | SCF Iters |
|---|---|---|---|---|---|---|---|
| `0.0` | `0.000000000` | `<= 1e-12` | — | `\|v*\| <= 1e-12` | `0.0` | `0.00e0` | `0` |
| `0.4` | `0.660392349` | `1.11e-16` | `2.22e-16` | `1.67e-16` | `2.7572e-2` | `1.25e-11` | `(12, 12)` |
| `0.8` | `1.337307142` | `2.22e-16` | `3.33e-16` | `2.22e-16` | `6.1641e-2` | `2.51e-11` | `(14, 14)` |

### Holdout P4-B — 15-Site Uniform Metallic Screening Decay ($H_D^{(0)} = 0$, $V = 0.2$, $\kappa = 0.0$ vs $0.8$, $\alpha_V = 0.5$ vs $0.2$)

- **Bare capacitor ($\kappa = 0.0$):** $\|v^* - v_{\text{ramp}}\|_\infty \le 10^{-14}$.
- **Screened metal ($\kappa = 0.8$, 13 Anderson iterations):**
  - Interior electric field ratio $|v_9^* - v_8^*| / (V / 16) = \mathbf{0.1589}$ (84.1% Thomas–Fermi screening below bare capacitor ramp, gate $< 0.5$).
  - Screening dipole: $\delta n_1^* = -0.017858 < 0 < +0.017858 = \delta n_{15}^*$.
  - Spatial antisymmetry at $\alpha_V = 0.5$: $\max_i |v_{16-i}^* + v_i^*| = 1.44 \times 10^{-11} \le 10^{-9}$.
  - Dual-anchor audit: `anchor_diff_frob` $= 2.62 \times 10^{-11} \le 10^{-10}$.
  - Bias-gauge invariance ($\alpha_V = 0.5$ vs $0.2$): `dI = 1.67e-16`, `dn = 2.22e-16`, `dv = 4.44e-16` (all $\le 10^{-9}$).

---

## 4. Honest Limitations & Deferred Scope

- **1D model electrostatics (`tight_binding_poisson_negf_1d_model`):** Stage 4C + 4D-1D validates the exact Keldysh density-matrix machinery (Ozaki poles, imaginary-axis $T=0$ quadrature, dual-anchor audit, bias-gauge-invariant self-consistent Poisson–NEGF coupling) on 1D discrete tight-binding and wide-band models. Full 3D plane-wave open-boundary Kohn–Sham DFT (3D mixed-BC Hartree + $V_{\text{xc}}[\rho(\mathbf{r})]$ + ionic cores), non-orthogonal overlap $S(\mathbf{R}) \ne I$, and spin-orbit / non-collinear channels remain explicitly deferred per [`docs/research/negf-phase4-roadmap.md`](../research/negf-phase4-roadmap.md).
- **External NEGF binaries:** `kwant`, `tbtrans`, `pwcond.x`, and `wannier90.x` remain `not_installed` on the EC2 host; verification relies on exact closed-form analytical solutions ($T=0$ wide-band $\arctan$, 1D discrete sine Poisson eigenfunctions, vacuum linear ramp), independent 4096/8192-panel composite Simpson + scalar bisection charging oracles, exact dual-anchor Ward parity, exact bias-gauge invariance, and 24 machine-checked Lean 4 theorems in `NegfKeldyshScf.lean`.
