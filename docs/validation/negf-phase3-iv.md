# NEGF Phase 3 Validation Receipt — Fixed-H Finite-Bias Landauer–Büttiker Current $I(V)$ and Differential Conductance $dI/dV$ (Issue #222)

- **Branch:** `feat/negf-phase3-finite-bias` (stacked on Stage P2b `16481763`)
- **Model Provenance Tag:** `model = "fixed_h_landauer_non_self_consistent"` (rigid-band / equilibrium-Hamiltonian coherent Landauer–Büttiker integration; NOT self-consistent Poisson–NEGF electrostatics)
- **Design & Frozen Gates:** [`docs/research/negf-phase3-design.md`](../research/negf-phase3-design.md)
- **Level-1 Formal Verification Map:** [`docs/research/negf-phase3-formal-map.md`](../research/negf-phase3-formal-map.md) & [`formal/BaandiMath/BaandiMath/NegfLandauerIV.lean`](../../formal/BaandiMath/BaandiMath/NegfLandauerIV.lean)
- **Deferred Phase 4 Roadmap:** [`docs/research/negf-phase4-roadmap.md`](../research/negf-phase4-roadmap.md)
- **Prior Stage Receipts:** [`docs/validation/negf-phase2-p2a.md`](negf-phase2-p2a.md), [`docs/validation/negf-phase2-p2b.md`](negf-phase2-p2b.md)
- **Implementation:** [`crates/dft-negf/src/landauer_iv.rs`](../../crates/dft-negf/src/landauer_iv.rs), [`crates/dft-negf/tests/landauer_iv.rs`](../../crates/dft-negf/tests/landauer_iv.rs), [`crates/dft-cli/src/negf.rs`](../../crates/dft-cli/src/negf.rs), [`crates/dft-cli/tests/negf_phase3.rs`](../../crates/dft-cli/tests/negf_phase3.rs)

---

## 1. Environment & Exact Verification Commands

- **Rust build/test host:** Linux x86_64 EC2 validation host, `rustc 1.99.1 (58cf8f9c3 2026-10-13)`, `cargo 1.99.1 (5f94df478 2026-08-27)`, `taskset -c 0-1`, `CARGO_INCREMENTAL=0`, `CARGO_PROFILE_DEV_DEBUG=0`, `CARGO_BUILD_JOBS=2`, `RUST_TEST_THREADS=2`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`.
- **Staged snapshot (`v5`):** `/tmp/bci-negf-p3-v5.4APjFe/src` (`CARGO_TARGET_DIR=/tmp/bci-negf-target`, `BAANDI_TEST_TMP=/tmp/bci-negf`).
- **Lean 4 formal verification host:** Linux x86_64 `dev08`, `leanprover/lean4:v4.36.0`.

```bash
# Static formatting, compilation, and lint gates
taskset -c 0-1 cargo fmt --all -- --check
taskset -c 0-1 cargo check -p dft-negf
taskset -c 0-1 cargo clippy -p dft-negf -p dft-cli --all-targets -- -D warnings

# Stage 1: Dev verification gates (Phase 1 + P2a/P2b/P3 dev; holdouts excluded)
taskset -c 0-1 cargo test -p dft-negf -- --skip holdout_ --nocapture
taskset -c 0-1 cargo test -p dft-cli --test negf_phase3 --test negf_phase2b --test negf_phase2 --test schema -- --nocapture

# Stage 2: Frozen Holdouts P3-A & P3-B (evaluated only after all dev gates exit 0)
taskset -c 0-1 cargo test -p dft-negf --test landauer_iv holdout_p3_ -- --nocapture

# Stage 3: Full crate suite with --no-default-features (Phase 1 + P2a + P2b + P3 dev & holdouts)
taskset -c 0-1 cargo test -p dft-negf --no-default-features
```

### Summary Status (`v5`)

| Check | Result | Counts |
|---|---|---|
| `cargo fmt --all -- --check` | **PASS (`0`)** | 0 formatting diffs |
| `cargo check -p dft-negf` | **PASS (`0`)** | Pure numerical core (ADR 0017: zero I/O/serde/logging; Phase 1 `greens.rs`/`two_terminal.rs` untouched) |
| `cargo clippy -p dft-negf -p dft-cli --all-targets -- -D warnings` | **PASS (`0`)** | 0 warnings |
| `dft-negf` dev suite (`--skip holdout_`) | **PASS (`0`)** | `1` unit test (`gk15` exact to degree 23) + `15` `analytic` + `2` `channel_stress` + `3` P2b dev + `1` `kwant_channels` + `2` `kwant_oracle` + `4` P3 dev (`landauer_iv`) + `6` P2a dev + `2` `tbtrans_oracle` = **36/36 PASS** |
| `dft-cli` integration & schema suite | **PASS (`0`)** | `2` `negf_phase3` (`baandi negf-iv`) + `3` `negf_phase2b` + `3` `negf_phase2` + `11` `schema` = **19/19 PASS** |
| Frozen Holdouts P3-A & P3-B | **PASS (`0`)** | **2/2 FIRST-SHOT PASS** (zero amendments required) |
| `dft-negf --no-default-features` (full suite) | **PASS (`0`)** | **45/45 PASS** (`1` unit + `22` Phase 1 + `10` P2a + `6` P2b + `6` P3) |
| Lean 4 `scripts/check_lean.sh` (`dev08`) | **PASS (`0`)** | `LEAN_CHECK_PASS toolchain=leanprover/lean4:v4.36.0 project=/scr/mino/negf-p3-lean5.nRmgAS/formal/BaandiMath axioms_checked=232 exit_code=0` (`23` new P3 theorems; `{propext, Classical.choice, Quot.sound}` only; zero `sorry`/`admit`/custom axioms) |

---

## 2. Development Verification Gates (Gates 1–4)

All numerical values below were produced directly by `v5` on EC2 using adaptive embedded QUADPACK 15-point Gauss–Kronrod (`G7-K15`, exact to polynomial degree 23, `abs_tol = 1e-12`, `rel_tol = 1e-10`, tail multiplier $W = 40$).

| Gate | Fixture & Checks | Observed Worst Error | Frozen Bound | Status |
|---|---|---|---|---|
| **P3-Dev-1** | Constant $T_0 = 2.0$ Ohmic across $k_B T \in \{0, 0.025, 0.1\}$, $\alpha_V \in \{0, 0.5, 1\}$, $\Delta\mu \in \{0, 10^{-12}, 10^{-6}, \pm 0.5\}$, unequal $T_L \ne T_R$ (Seebeck $= 0$), mixed $T=0/T>0$, extreme $|x|=10^3$, tiny $\Delta\mu = 10^{-14}$ | `2.220e-16` | $\le 10^{-12}$ | **PASS** |
| **P3-Dev-2** | Breit–Wigner Lorentzian ($E_0 = 0.15, \Gamma = 0.04$): $T=0$ exact $\arctan$, $k_B T = 0.025$ vs 4096-panel Simpson, $dI/dV$ vs central FD, $V \to 0$ vs $G(T)$, $\alpha_V$-independence, bias antisymmetry | $T=0$: `5.551e-17`; Simpson: `3.331e-16`; FD: `4.420e-11`; $V\to 0$: `4.011e-10`; anti: `0.000e0` | $\le 10^{-10}$ / $10^{-8}$ / $10^{-9}$ / $10^{-12}$ | **PASS** |
| **P3-Dev-3** | Boxcar $T(E) = \mathbf{1}_{[0.05, 0.80]}(E)$ vs exact $F(b) - F(a)$ at finite bias & pure thermoelectric Seebeck ($V = 0, k_B T_L = 0.05 \ne k_B T_R = 0.01$) | Bias: `1.388e-17`; Seebeck $\mathcal{J} = 0.015595925$ (`err = 1.735e-18`) | $\le 10^{-11}$ | **PASS** |
| **P3-Dev-4** | Verified P2b `U = 2` barrier ($T = 0$ exact $\ln$ antiderivative & $k_B T = 0.02$), P2b asymmetric heterojunction ($k_B T = 0.01$, common band `(-0.25, 1.50)`), P2a `bulk_landauer_iv`, and all 10 fail-closed guards (incl. `QuadratureNotConverged`, `NegativeTransmission`, `NonFiniteTransmission`, `InvalidSpinDegeneracy`, `InvalidBiasSplit`) | `U=2`: FD `3.370e-12`, $V\to 0$ `1.267e-12`; Heterojunction: FD `9.108e-12`, $V\to 0$ `8.184e-11` | FD $\le 10^{-8}$, $V\to 0 \le 10^{-9}$ | **PASS** |
| **CLI `baandi negf-iv`** | `U = 2 eV` barrier shifted `-1.25 eV` through 8-decimal `*_hr.dat` at `300 K`, $g_s = 2$: exact 2019 SI Amperes & Siemens, `model = "fixed_h_landauer_non_self_consistent"`, ADR 0072 §3 `truncation` object, bias antisymmetry, + 3 fail-closed CLI exits | $I(+0.6\text{ V}) = 2.314997 \times 10^{-5}\text{ A}$, $G(0) = 3.872980 \times 10^{-5}\text{ S}$, `max_rel_I = 0.00e0`, `max_rel_G = 0.00e0` | $\le 10^{-7}$ round-trip | **PASS** |

---

## 3. Frozen Holdout Results (First-Shot Pass)

Frozen holdouts were held back until all dev gates, `fmt`, and `clippy -D warnings` passed cleanly. Both holdouts passed on the very first evaluation with zero amendments.

### Holdout P3-A — Multi-Lorentzian Resonant Tunneling Double Barrier ($T_L \ne T_R$, $\alpha_V = 0.35$)

Parameters: $E_1 = -0.18, \Gamma_1 = 0.025, w_1 = 0.6$; $E_2 = +0.27, \Gamma_2 = 0.035, w_2 = 0.4$; $E_F = 0.05$, $\alpha_V = 0.35$, $k_B T_L = 0.04$, $k_B T_R = 0.015$.

| $\Delta\mu$ | $\mathcal{J}$ | $\partial\mathcal{J}/\partial(\Delta\mu)$ | $|\mathcal{J} - \mathcal{J}_{\text{Simpson, 8192}}|$ | Central FD Rel. Err. | Evals ($\mathcal{J}$, $d\mathcal{J}/d\Delta\mu$) |
|---|---|---|---|---|---|
| `-0.40` | `-0.038235777304` | `0.165448692` | `3.05e-16` | `1.04e-10` | `(675, 705)` |
| `+0.00` (Seebeck) | `+0.000084004372` | `0.021788714` | `8.54e-19` | `2.39e-12` | `(630, 720)` |
| `+0.25` | `+0.009154618588` | `0.090947086` | `6.07e-17` | `1.33e-11` | `(645, 705)` |
| `+0.55` | `+0.059373677582` | `0.078634335` | `2.22e-16` | `1.25e-10` | `(615, 705)` |

- **Result:** **PASS** — worst Simpson error `3.053e-16` ($\le 10^{-10}$), worst FD error `1.251e-10` ($\le 10^{-8}$).

### Holdout P3-B — Verified P2b AGNR $W = 7$ 5-PL Edge-Impurity Junction ($N_{\text{sc}} = 140$, $T = 100\text{ K}$, $E_F = +0.058\text{ Ha}$, $\eta = 10^{-10}\text{ Ha}$, $g_s = 2$)

| $\Delta\mu$ (Ha) | $\mathcal{J}$ (Ha) | $I_{\text{au}}$ ($e E_h / \hbar$) | $\partial\mathcal{J}/\partial(\Delta\mu)$ | $G$ ($e^2/h$) | Evals ($\mathcal{J}$, $d\mathcal{J}/d\Delta\mu$) |
|---|---|---|---|---|---|
| `-0.0120` | `-0.023200795083` | `-0.007385042` | `1.929185861` | `3.858371721` | `(435, 615)` |
| `+0.0000` | `+0.000000000000` | `+0.000000000` | `1.935417421` | `3.870834842` | `(0, 360)` |
| `+0.0060` | `+0.011609574017` | `+0.003695442` | `1.933941891` | `3.867883782` | `(405, 525)` |
| `+0.0120` | `+0.023200795083` | `+0.007385042` | `1.929185861` | `3.858371721` | `(435, 615)` |

- **Result:** **PASS** — bias antisymmetry $|I(-0.012) + I(+0.012)| = 0.000\text{e}0$ ($\le 10^{-12}$), $V \cdot I(V) \ge 0$ everywhere, $dI/dV$ central FD relative error `1.969e-11` ($\le 10^{-8}$), $V \to 0$ linear-response limit relative error `2.901e-11` ($\le 10^{-8}$).

---

## 4. Honest Limitations & Future Phase 4 Scope

- **Fixed-Hamiltonian (non-self-consistent) model:** All Stage P3 results assume $T(E)$ is frozen at the equilibrium Hamiltonian (`model = "fixed_h_landauer_non_self_consistent"`). Bias-dependent electrostatic potential drops, nonequilibrium Keldysh density matrices $\delta\rho_{\text{neq}}$, self-consistent Hartree–Poisson / open-boundary DFT, non-orthogonal overlap matrices $S(\mathbf{R}) \ne I$, and spin-orbit / non-collinear leads are deferred to Phase 4 ([`docs/research/negf-phase4-roadmap.md`](../research/negf-phase4-roadmap.md)).
- **External NEGF binaries:** `kwant`, `tbtrans`, `pwcond.x`, and `wannier90.x` remain `not_installed` on the EC2 host; P3 is independently validated against exact closed-form analytical integrals (constant-$T_0$, $\arctan$ Breit–Wigner, $\ln$ boxcar & thermoelectric Seebeck, $\ln$ $U=2$ barrier), independent 4096/8192-panel composite Simpson quadrature, central finite-difference $dI/dV$, and Lean 4 machine-checked proofs in `NegfLandauerIV.lean`.
- **Performance note:** `holdout_p3_b_agnr_w7_edge_impurity_iv` integrates a 140-orbital AGNR supercell across 7 bias points at `abs_tol = 1e-12, rel_tol = 1e-10` in debug-dev profile (~542 s in `dev` profile on 2 cores; smooth physical convergence in `~405–615` evaluations per bias point). Future Phase 4 production runs on large DFT supercells can reuse `--release` builds and/or coarser caller-supplied tolerances or parallel energy-node evaluation.
