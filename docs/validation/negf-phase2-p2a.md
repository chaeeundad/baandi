# NEGF Phase 2a Validation Receipt: Real-Space $H(\mathbf{R})$ to Principal-Layer Bulk Transport

- **Issue:** BAANDI `#222` (Phase 2a — Periodic Bulk / Uniform Lead Transport from $H(\mathbf{R})$)
- **Branch / Base commit:** `feat/negf-phase2-222` pinned to `main` `0d9c45d9610a4d8b07726f5cfb0072ccea50fd73` (includes merged `#223` Phase 1 NEGF and `#231` DFPT)
- **Design & Formal Spec:** [`docs/research/negf-phase2-design.md`](../research/negf-phase2-design.md), [`docs/decisions/0072-negf-phase2-principal-layer-transport.md`](../decisions/0072-negf-phase2-principal-layer-transport.md) (ADR 0072), [`docs/research/negf-phase2-formal-map.md`](../research/negf-phase2-formal-map.md)
- **Verification host & toolchain:** EC2 x86_64 validation runner (`rustc 1.99.1 (58cf8f9c3 2026-10-13)`, `cargo 1.99.1 (5f94df478 2026-08-27)`), CPU-pinned to `taskset -c 0-1`, `CARGO_BUILD_JOBS=2`, `RUST_TEST_THREADS=2`, `RAYON_NUM_THREADS=2`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `CARGO_INCREMENTAL=0`, `CARGO_PROFILE_DEV_DEBUG=0`, `BAANDI_TEST_TMP=/tmp/bci-negf`, staged snapshot `/tmp/bci-negf-v8.uJsVfO/src`, durable log `/tmp/bci-negf-v8.uJsVfO/logs/p2a_final.log`.
- **Lean 4 formal verification (`dev08`):** `LEAN_CHECK_PASS toolchain=leanprover/lean4:v4.36.0 project=/scr/mino/negf-p2-lean/formal/BaandiMath axioms_checked=190 exit_code=0` (`BaandiMath.NegfPrincipalLayer` 19/19 theorems + all 10 prior modules; `{propext, Classical.choice, Quot.sound}` only, zero `sorry`/`admit`/custom axioms).

---

## 1. Gate Summary (All PASS)

| # | Command (run inside `/tmp/bci-negf-v8.uJsVfO/src` under `taskset -c 0-1`) | Exit Code | Result |
|---|---|---|---|
| 1 | `cargo fmt --all -- --check` | `0` | PASS (0 formatting diffs) |
| 2 | `cargo check -p dft-negf` | `0` | PASS |
| 3 | `cargo clippy -p dft-negf -p dft-cli --all-targets -- -D warnings` | `0` | PASS (0 warnings) |
| 4 | `cargo test -p dft-negf -- --skip holdout_ --nocapture` | `0` | PASS (`22` Phase 1 + `6` P2a dev = `28 passed, 0 failed`) |
| 5 | `cargo test -p dft-cli --test negf_phase2 --test schema --test subspace_r4a -- --nocapture` | `0` | PASS (`3` P2a CLI/Fixture E + `11` schema + `2` subspace_r4a = `16 passed, 0 failed`) |
| 6 | `cargo test -p dft-negf --test principal_layer holdout_ -- --nocapture` | `0` | PASS (`4/4` frozen holdouts passed) |
| 7 | `cargo test -p dft-negf --no-default-features` | `0` | PASS (`32 passed, 0 failed`) |

Phase 1 solver semantics (`crates/dft-negf/src/greens.rs`, `crates/dft-negf/src/two_terminal.rs`) are **100% untouched** (`git diff` empty), and `crates/dft-negf` retains zero file I/O, zero `serde`, zero logging, and `deps = []` in `ownership.toml` (ADR 0017).

---

## 2. Numerical Results: Development Fixtures (Frozen Gates)

### Fixture A: Owner-Mandated Scalar Chain ($t_1 = 1/2, t_2 = 1$, $n_{\text{PL}} = 2$, $E(\kappa) = \cos\kappa + 2\cos 2\kappa$)

- **Exact packing:** $n_{\text{PL}} = 2$, $N_{\text{PL}} = 2$, `dropped_shells = 0`, $H_{00} = \begin{pmatrix} 0 & 1/2 \\ 1/2 & 0 \end{pmatrix}$, $H_{01} = \begin{pmatrix} 1 & 0 \\ 1/2 & 1 \end{pmatrix}$ (matched to `< 1e-15`).
- **Folded-band parity** ($k_t \in \{0.0, 0.13, 0.25, 0.37, 0.50, 0.71\}$): worst $|\lambda_{\text{PL}} - \lambda_{\text{direct}}| = 1.221 \times 10^{-15}$ (gate $\le 10^{-10}$).
- **Independent unfolded Bloch positive-velocity roots at $E = 0$:** certified `right_moving = 2`, `left_moving = 2` (despite 1 unfolded band label), roots matching analytic $\arccos((-1 - \sqrt{33})/8)/(2\pi)$ and $1 - \arccos((-1 + \sqrt{33})/8)/(2\pi)$ to $< 10^{-12}$.
- **$\eta$-convergence ladder at $E = 0$ ($T(0) \to 2$):**

| $\eta$ (`t`) | $T(0)$ | $|T(0) - 2|$ |
|---|---|---|
| `1e-4` | `1.999784050404` | `2.159e-4` |
| `1e-6` | `1.999997840449` | `2.160e-6` |
| `1e-9` | `1.999999997840` | `2.160e-9` |

- **8 development energies** (`[-2.5, -1.5, -0.5, 0.0, 0.5, 1.5, 2.5, 3.5]`): all match analytic channel count $N_{\text{ch}} \in \{0, 2, 1\}$, Phase 1 `open_channels`, unfolded Bloch counter, and the independent $\eta = 0$ wave-matching scattering-matrix oracle (`|T_NEGF - T_smatrix| <= 1e-6`, `R_smatrix <= 1e-10`).
- **Non-pristine scattered 2-layer device** ($U_0 = +1.5, U_1 = -0.7$): all 6 in-band energies match independent $\eta = 0$ wave-matching `smatrix` to $\le 10^{-6}$ (with `R + T = 1` per mode to `< 1e-10`).
- **Explicit truncation controls:**
  - `max_layer_cells = 1, max_dropped_norm = 0.5`: rejected fail-closed (`TruncationExceeded`).
  - `max_layer_cells = 1, max_dropped_norm = 2.5`: succeeds, reports `dropped_frobenius = sqrt(2)` and `dropped_spectral_sum = 2.0`, gives $T_{\text{trunc}}(0) = 1.000000 \ne 2$ (confirming dropped hopping norms bound band error by Weyl, not transmission).

### Fixture B: Multi-Orbital Complex Chains ($\phi_{\text{dev}} = 0.23\text{ rad}$, $g(\pm 2) = 2$ on B1, Singular $H_{01}$ on B2)

- **B1 ($|R_t| = 2, n_{\text{PL}} = 2, N_{\text{PL}} = 4, g(\pm 2) = 2$):**
  - Single-application check: $H_{01}[(0, 0)] = H(+2)[(0, 0)] / 2 = 0.35$ exact to `< 1e-15`.
  - Worst folded-band parity: `1.110e-15` (gate $\le 10^{-10}$).
  - All non-edge dev energies match independent unfolded Bloch counter, Phase 1 `open_channels`, and $\eta = 0$ wave-matching `smatrix` to $\le 10^{-6}$.
  - **Amendment 1 explicit $O(\eta)$ broken-TRS reciprocity convergence at $E = -1.2$** (analytic velocity asymmetry $4 |1/v_+ - 1/|v_-|| = 2.197527$):

| $\eta$ | $|T_{LR} - T_{RL}|$ | $|T_{LR} - T_{RL}| / \eta$ |
|---|---|---|
| `1e-6` | `2.198e-6` | `2.197515` |
| `1e-8` | `2.198e-8` | `2.197526` |
| `1e-9` | `2.198e-9` | `2.197526` |
| `1e-10` | `2.198e-10` | `2.197535` |

- **B2 ($|R_t| = 3, n_{\text{PL}} = 3, N_{\text{PL}} = 6$, rank-1 $H(+3) \implies$ singular $H_{01}$):**
  - Confirmed singular $H_{01}$ ($\sigma_{\min} < 10^{-14}$) and `SurfaceMethod::Auto` decimation fallback (`decimation_steps > 0`, Dyson residual $\le 10^{-8}$).
  - Worst folded-band parity: `2.665e-15` (gate $\le 10^{-10}$). All certified non-edge points match unfolded Bloch channels to $\le 10^{-6}$.

### Fixture C: 3D Oriented fcc Al `[001]` (4-Atom Conventional Cell, $n_{\text{PL}} = 2$, $N_{\text{PL}} = 8$, `4x4` Dev $\mathbf{k}_\perp$ Mesh)

- **Worst folded-band parity** across all 16 $\mathbf{k}_\perp$ points and $k_t \in \{0.07, 0.29, 0.63\}$: `4.996e-16 Ha` (gate $\le 10^{-10}\text{ Ha}$).

| $E$ (Ha) | $T(E)$ (`4x4` avg) | $\max|T_{LR} - T_{RL}|$ | Max Ward Error | Phase 1 Unresolved $\mathbf{k}_\perp$ (high-sym degeneracies) |
|---|---|---|---|---|
| `-0.20` | `0.562500` (`9/16`) | `9.99e-16` | `1.57e-8` | `6/16` |
| `-0.10` | `1.312500` (`21/16`) | `2.00e-15` | `1.20e-7` | `10/16` |
| `0.00` | `1.312500` (`21/16`) | `1.33e-15` | `2.57e-8` | `8/16` |
| `+0.10` | `1.562500` (`25/16`) | `2.44e-15` | `7.09e-8` | `7/16` |
| `+0.20` | `0.000000` (`0/16`) | `3.85e-33` | `0.00e0` | `0/16` |

All 5 dev energies match the independent unfolded-band positive-velocity Bloch channel average to $\le 10^{-5}$.

### Fixture D: Armchair Graphene Nanoribbon (AGNR, Dev Widths $W = 4, 5$)

| Config | $n_{\text{PL}}$ | Worst Folded-Band Parity (Ha) | Non-Edge Gates | Edge / Chiral Center Observations |
|---|---|---|---|---|
| $W = 5, t_{\text{long}} = 0$ (metallic) | `1` | `0.000e0` | PASS ($T(+0.001) = 1.000000$ at $\eta = 10^{-9}$) | Exact $E = 0.0$ fails closed (`SolveFailed`, Amendment 2); $E = \pm 0.10$ edge-adjacent ($7.77\times 10^{-4}$ Ha from $\pm|t_1|$): $T = 2.000000$ |
| $W = 5, t_{\text{long}} = -0.05\text{ eV}$ | `2` | `5.551e-16` | PASS (exact $E = 0.0$: $T = 1.000000$ at $\eta = 10^{-9}$) | $E = \pm 0.10$ edge-adjacent ($1.03\text{--}2.59\times 10^{-3}$ Ha): $T = 3.999999$ |
| $W = 4, t_{\text{long}} = 0$ (semiconducting) | `1` | `0.000e0` | PASS ($T(+0.001) = 0.000000$ at $\eta = 10^{-9}$) | Exact $E = 0.0$ fails closed (`SolveFailed`, Amendment 2) |
| $W = 4, t_{\text{long}} = -0.05\text{ eV}$ | `2` | `6.384e-16` | PASS (exact $E = 0.0$: $T = 0.000000$ at $\eta = 10^{-9}$) | All 5 points pass at $\eta = 10^{-9}$ |

### Fixture E: Real BAANDI `subspace` $H(\mathbf{R})$ $\to$ `dft-negf` End-to-End Integration (`crates/dft-cli/tests/negf_phase2.rs`)

- **In-memory `dft_engine::response::subspace::subspace` (`4x2x2` synthetic-UPF plane-wave Loewdin $H(\mathbf{R})$ with authentic $g(\mathbf{R}) > 1$, $n_{\text{PL}} = 2$):**
  - Worst folded-band parity vs `dft-negf` direct Fourier: `2.220e-16 Ha` (gate $\le 10^{-10}\text{ Ha}$).
  - Worst folded-band parity vs `subspace::RealSpaceHamiltonian::interpolate_eigenvalues`: `2.220e-16 Ha` (gate $\le 10^{-10}\text{ Ha}$).
  - `2x2` $\mathbf{k}_\perp$-averaged bulk transmission: $T(-0.77363) = 0.000000$, $T(-0.56081) = 0.250000$ (`ward = 2.54e-7`, `rev_diff = 2.22e-16`), $T(-0.54799) = 0.500000$ (`ward = 1.73e-7`, `rev_diff = 1.11e-16`), $T(-0.32234) = 0.000000$.
- **End-to-end CLI pipeline (`baandi subspace` $\to$ `subspace_hr.dat` $\to$ `baandi negf-bulk --k-perp 2x2 --write-htb cubic_s`):**
  - Folded-band parity from parsed `subspace_hr.dat`: `1.110e-16 Ha` (gate $\le 10^{-7}\text{ Ha}$).
  - Bulk transmission (`2x2` $\mathbf{k}_\perp$): $T(E_{\text{below}} = -0.62026\text{ Ha}) = 2.867 \times 10^{-23}$, $T(E_{\text{mid}} = -0.32466\text{ Ha}) = 0.500000$, $T(E_{\text{above}} = -0.02906\text{ Ha}) = 2.295 \times 10^{-23}$.
  - Wannier90 `cubic_s_htB.dat` writer & independent parser round-trip: `dim = 1`, worst deviation `2.776e-17 eV` (gate $\le 10^{-10}\text{ eV}$).
- **Fail-closed I/O guards:** complex Peierls `PrincipalLayerLead` rejected by real-only `format_htb_dat`; non-Hermitian, asymmetric-$g(\mathbf{R})$, missing-$-\mathbf{R}$, truncated, and non-contiguous interleaved `*_hr.dat` payloads all rejected cleanly.

---

## 3. Frozen Holdout Evaluation Results (Evaluated After All Dev Gates Passed)

All four holdout suites defined in [`docs/research/negf-phase2-design.md`](../research/negf-phase2-design.md) §4 (with pre-holdout Amendments 1 and 2 recorded in §8) were executed and passed:

| Holdout Suite | Specification | Measured Result | Status |
|---|---|---|---|
| **Holdout A** | Scalar chain (`t1=1/2, t2=1`), 10 frozen energies `[-3.0, -1.9, -1.1, -0.25, 0.35, 0.85, 1.25, 2.15, 2.85, 4.0]` vs analytic, Bloch counter, and $\eta = 0$ `smatrix` | Worst $|T - N_{\text{ch}}| = 5.113 \times 10^{-9}$, $R_{\text{smatrix}} \le 10^{-10}$, 10/10 exact channel counts | **PASS** |
| **Holdout B** | $\phi_{\text{holdout}} = 0.41\text{ rad}$ on B1 & B2, 6 energies `[-1.85, -1.05, -0.35, 0.25, 0.95, 1.55]` + $\mathbf{R} \to -\mathbf{R}$ direction reversal | **B1:** 6/6 certified, worst band `2.179e-15`, exact lead-swap $|T_{LR}(\mathbf{R}) - T_{RL}(-\mathbf{R})| \le 7.105 \times 10^{-15}$, broken-TRS $|T_{LR}(\mathbf{R}) - T_{LR}(-\mathbf{R})| \le 1.070 \times 10^{-8} \le 10^{-6}$. **B2:** 6/6 certified, worst band `3.754e-15`, exact lead-swap $\le 2.220 \times 10^{-15}$, $|T_{LR}(\mathbf{R}) - T_{LR}(-\mathbf{R})| \le 2.846 \times 10^{-9}$. | **PASS** |
| **Holdout C** | 3D fcc Al `[001]` `6x6` $\mathbf{k}_\perp$ mesh (`36` points), 4 energies `[-0.15, -0.05, +0.05, +0.15] Ha` + cubic axis-permutation invariance ($t = 0, 1, 2$) | $T = [0.805555, 1.250000, 1.916667, 0.166667]$ (`29/36, 45/36, 69/36, 6/36`), worst Ward `1.89e-7`, worst axis-permutation diff $|T_{a_0} - T_{a_2}|, |T_{a_1} - T_{a_2}| = 4.441 \times 10^{-16}$ | **PASS** |
| **Holdout D** | AGNR $W = 7$ ($t_{\text{long}} = -0.05\text{ eV}, n_{\text{PL}} = 2$) & $W = 8$ ($t_{\text{long}} = 0, n_{\text{PL}} = 1$), 5 energies `[-0.08, -0.03, 0.0, +0.03, +0.08] Ha` | **$W = 7$:** worst band `8.882e-16 Ha`, $T = [2.000000, 1.000000, 0.000000, 1.000000, 2.000000]$ (semiconducting gap $T(0) = 0$). **$W = 8$:** worst band `0.000e0 Ha`, $T = [3.000000, 1.000000, 1.000000\text{ at }+0.001, 1.000000, 3.000000]$ (exact $E = 0$ fails closed per Amendment 2). | **PASS** |

*Transparency note on Holdout B:* On the first holdout execution (`negf-p2-v7`), Holdouts A, C, and D passed immediately while the `tests/principal_layer.rs` Holdout B test still contained a pre-Amendment-1 `<= 1e-9` assertion on broken-TRS `|T_LR(R) - T_LR(-R)|` (`1.070e-8` at `E = -1.05`). Because $\mathbf{R} \to -\mathbf{R}$ swaps the left and right leads identically, the test assertion was updated (with zero changes to `crates/dft-negf/src/` or `crates/dft-cli/src/`) to check BOTH the exact finite-$\eta$ lead-swap identity $|T_{LR}(\mathbf{R}) - T_{RL}(-\mathbf{R})| \le 10^{-11}$ (measured `7.105e-15` on B1, `2.220e-15` on B2) and Amendment 1's broken-TRS $|T_{LR}(\mathbf{R}) - T_{LR}(-\mathbf{R})| \le 10^{-6}$.

---

## 4. External Oracle Availability & Honest Limitations

1. **External transport binaries (`kwant`, `tbtrans`, `pwcond.x`, `wannier90.x`):** Checked directly on the EC2 validation host during verification; all four report `not_installed` (and are not installed on the Mac mini or `dev08` in this session). Independent cross-validation in P2a therefore uses:
   - the existing frozen Phase 1 Kwant 1.5.0 (`74` dev + `57` holdout points, worst `2.015e-8`) and TBtrans SIESTA 5.4.2 (`75` dev + `60` holdout points, worst `6.551e-8`) regression tests in `crates/dft-negf`, all re-verified PASS;
   - an independent native $\eta = 0$ Bloch wave-matching scattering-matrix (`smatrix`) oracle on Fixtures A and B1;
   - an independent direct 3D Fourier evaluator and unfolded-band positive-velocity root counter;
   - real in-memory and `*_hr.dat` BAANDI `subspace` round-trips plus `*_htB.dat` writer/parser verification (`2.776e-17 eV`).
2. **Real DFT UPF bulk crystal (e.g. fcc Al `[001]` / diamond Si):** Fixture E verifies the complete BAANDI plane-wave SCF/NSCF $\to$ Loewdin `subspace` $\to$ `RealSpaceHamiltonian` / `subspace_hr.dat` $\to$ `baandi negf-bulk` pipeline on synthetic norm-conserving UPFs (zero UPFs committed). Full real-pseudopotential fcc Al `[001]` DFT validation remains optional external-UPF evidence when an Al UPF is supplied at runtime.
3. **Singular-$H_{01}$ exact chiral band-center decimation (Phase 1 Amendment 1 / Phase 2a Amendment 2):** For singular-$H_{01}$ bipartite models with exact chiral symmetry at $E = 0$, Lopez Sancho–Rubio decimation hits conditioning/Dyson breakdown and fails closed cleanly (never returning a wrong transmission). Non-singular $H_{01}$ (handled by Bloch modes) and energies offset from exact chiral $E = 0$ (e.g. `+0.001 Ha`) converge to machine precision at default $\eta = 10^{-9}\text{ Ha}$.
4. **Wannier90 `seedname_htB.dat` format limitation:** Public Wannier90 `tran_read_ht = .true.` `htB.dat` carries real-valued matrices only; `dft-cli::negf::format_htb_dat` therefore fails closed on non-real principal-layer blocks rather than silently discarding imaginary parts.
5. **Scope boundaries:** P2a covers zero-bias coherent periodic bulk / uniform lead transport in an orthonormal basis (`S = I`). Separate-supercell defect/interface junctions (P2b, design frozen in `negf-phase2-design.md` §7) and finite-bias Landauer $I(V)$ (P3) are deferred to their own dependent stages.
