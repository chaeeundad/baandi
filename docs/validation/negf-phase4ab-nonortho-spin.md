# NEGF Stage 4A + 4B-1 Validation Receipt: Non-Orthogonal Overlap $S(\mathbf{R}) \neq I$ & Collinear Spin-Resolved Transport / TMR (Issue `#222`)

- **Branch / Base Commit:** `feat/negf-phase4ab-nonortho-spin` stacked on `39dd1496` (Phase 4C + 4D-1D Keldysh density matrix & 1D Poisson–NEGF SCF)
- **Frozen Design Specification:** [`docs/research/negf-phase4ab-design.md`](../research/negf-phase4ab-design.md) (zero post-run amendments; zero tolerance relaxations)
- **Level-1 Lean 4 Formalization:** [`formal/BaandiMath/BaandiMath/NegfNonOrthoSpin.lean`](../../formal/BaandiMath/BaandiMath/NegfNonOrthoSpin.lean) & [`docs/research/negf-phase4ab-formal-map.md`](../research/negf-phase4ab-formal-map.md)
- **Implemented Modules (pure numerical core, ADR 0017 — zero file I/O, zero `serde`, zero logging; Phase 1 `greens.rs` & `two_terminal.rs` untouched):**
  - [`crates/dft-negf/src/nonortho.rs`](../../crates/dft-negf/src/nonortho.rs) (`NONORTHO_MODEL_TAG = "nonorthogonal_fixed_h_caroli_negf"`)
  - [`crates/dft-negf/src/collinear_spin.rs`](../../crates/dft-negf/src/collinear_spin.rs) (`COLLINEAR_SPIN_MODEL_TAG = "collinear_spin_no_soc_no_spin_flip"`)
  - [`crates/dft-negf/src/lib.rs`](../../crates/dft-negf/src/lib.rs) (module exports)
  - [`crates/dft-negf/tests/nonortho_spin.rs`](../../crates/dft-negf/tests/nonortho_spin.rs) (Dev Gates 1–5 + separate Frozen Holdouts P4AB-A & P4AB-B)

---

## 1. Execution Environment & Exact Verification Receipts

### 1.1 Remote EC2 Rust Build & Test Receipt (`v3`, `SUMMARY_P4AB_V3`)
- **Host / Toolchain:** EC2 Linux (`rustc 1.99.1 (58cf8f9c3 2026-10-13)`, `cargo 1.99.1 (5f94df478 2026-08-27)`)
- **Resource & Isolation Pinning:** `taskset -c 0-1`, `CARGO_BUILD_JOBS=2`, `RUST_TEST_THREADS=2`, `RAYON_NUM_THREADS=2`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `CARGO_INCREMENTAL=0`, `CARGO_PROFILE_DEV_DEBUG=0`, `tmpfs` target & scratch (`/tmp/bci-negf-target`, `/tmp/bci-negf-p4ab-v3.mzUhuF/src`, zero writes to `/`).
- **Exact Commands & Exit Codes (strict dev-before-holdout order):**
  1. `taskset -c 0-1 cargo fmt --all -- --check` -> **`FMT=0`**
  2. `taskset -c 0-1 cargo check -p dft-negf` -> **`CHK=0`** (`0.53 s`)
  3. `taskset -c 0-1 cargo clippy -p dft-negf --all-targets -- -D warnings` -> **`CLP=0`** (`0.90 s`)
  4. `taskset -c 0-1 cargo test -p dft-negf -- --skip holdout_ --nocapture` -> **`DEV=0`** (`tests/nonortho_spin.rs`: `5 passed; 0 failed; 2 filtered out` in `4.11 s`; all Phase 1–4D-1D dev suites green)
  5. **One-Shot Frozen Holdouts (executed ONLY after steps 1–4 exited `0`):**
     `taskset -c 0-1 cargo test -p dft-negf --test nonortho_spin holdout_p4ab_ -- --nocapture` -> **`HOLDOUT=0`** (`2 passed; 0 failed; 5 filtered out` in `1.04 s`)
  6. `taskset -c 0-1 cargo test -p dft-negf --no-default-features -- --skip holdout_p3_b` -> **`NODEF=0`** (`58 passed; 0 failed; 1 filtered out` across all 11 test binaries, including `7/7` in `tests/nonortho_spin.rs`)
  7. `taskset -c 0-1 cargo test -p dft-cli --test schema` -> **`SCHEMA=0`** (`11 passed; 0 failed` in `0.48 s`, including `doc_links_resolve`)
- **Summary Receipt:** `SUMMARY_P4AB_V3: FMT=0 CHK=0 CLP=0 DEV=0 HOLDOUT=0 NODEF=0 SCHEMA=0`

### 1.2 Level-1 Lean 4 Formal Proof Receipt (`dev08`)
- **Verified Command:** `scripts/check_lean.sh` on `dev08` (`leanprover/lean4:v4.36.0`)
- **Receipt:** `LEAN_CHECK_PASS toolchain=leanprover/lean4:v4.36.0 project=/scr/mino/negf-p4ab-lean.pH68SO/formal/BaandiMath axioms_checked=276 exit_code=0`
- **Scope:** 20/20 new non-orthogonal & collinear-spin theorems (`N1`–`N3`) + all 256 prior theorems; standard axioms `{propext, Classical.choice, Quot.sound}` only; zero `sorry`, zero `admit`, zero custom axioms.

---

## 2. Numerical Results: Dev Gates 1–5

| Gate | Test & Scope | Measured Result | Frozen Tolerance | Status |
| --- | --- | --- | --- | --- |
| **Dev 1** | Exact 1D non-orthogonal chain ($\varepsilon_0=0.2, t=-1, s=0.25$) pristine & barrier ($U=0.7, s_D=1.15$, $\eta=10^{-10}$, 7 interior energies including exact band center $E=\varepsilon_0$) | Pristine in-band `1.601e-10`, out-of-band `7.805e-21`; analytic barrier oracle `1.976e-10`; `Modes` vs `Decimation` diff `1.665e-15`; Ward `1.292e-16` | Pristine $\le 10^{-8}$; barrier oracle $\le 10^{-9}$; Ward $\le 10^{-8}$ | **PASS** |
| **Dev 2** | 2-orbital 3-site device: (a) Löwdin reduction vs Phase 1 `TwoTerminalSystem`; (b) general nonzero $S_{01}, S_{LD}, S_{DR} \neq 0$ under non-unitary complex congruences $P_L, P_D, P_R$ | `|T_nonortho - T_Lowdin| = 1.554e-15`; `|T(P) - T(I)| = 1.332e-15`; Ward `4.034e-16` (a) / `5.043e-16` (b); finite-block Löwdin fails closed (`UnsupportedOperation`) on `s01 != 0` | Congruence/Löwdin $\le 10^{-10}$; Ward $\le 10^{-8}$ | **PASS** |
| **Dev 3** | Real-space 2-orbital `(H(R), S(R))` ($|R_t| \le 2$, $n_{\text{PL}}=2$, $g(\pm 2)=2$) folded bands, bulk `T(E)` vs generalized Bloch channels, and 3 fail-closed negative controls | Folded generalized bands `3.997e-15`; bulk `T(E)` vs integer channels `1.465e-9` ($\eta=10^{-10}$); `min_bloch_s_eig = 0.796945`; non-SPD `s=0.6`, non-Hermitian `S(R)`, and asymmetric `g(R)` `3/3 Err` | Folded bands $\le 10^{-10}$; bulk `T` $\le 10^{-8}$; `3/3 Err` | **PASS** |
| **Dev 4** | Collinear spin non-magnetic reduction ($H_\uparrow = H_\downarrow$, 5-site P2b barrier junction, $k_B T=0.03$, $V \in \{-0.4, 0, +0.4\}$) + fail-closed guards | `i_err = 0.000e0`, `g_err = 0.000e0`, `t_err = 0.000e0`, `max_pol = 0.000e0`, `max_tmr = 0.000e0`; `spin_degeneracy=2` (2x) and `compute_tmr` zero-denominator (2x) `4/4 Err` | Reduction $\le 10^{-13}$; `|P|, |TMR| <= 1e-13`; `4/4 Err` | **PASS** |
| **Dev 5** | Stoner-split ferromagnetic MTJ ($\Delta_{\text{ex}}=1.4$, 3-site barrier $U_B=2.0$, $E_F=0$, $k_B T=0.03$, $V \in \{-0.3, 0, +0.3\}$) + half-metal bulk channel check | `TMR_opt(0.3) = +0.206061`, `TMR_pess(0.3) = +0.093407`, `lin_TMR_opt = +0.207530`; antisymmetry `anti_p = 0.000e0`, `anti_ap = 0.000e0`; Jullière identity `id_err = 0.000e0`; half-metal $P_T = \pm 1$ verified | Antisymmetry $\le 10^{-12}$; identity $\le 10^{-13}$; `TMR_opt > 0`, `|P| <= 1` | **PASS** |

---

## 3. Numerical Results: One-Shot Frozen Holdouts (P4AB-A & P4AB-B)

Both frozen holdouts passed on their **first and only execution**, with zero post-run edits or tolerance adjustments:

| Holdout | Test System | Measured Result | Frozen Pass Criterion | Status |
| --- | --- | --- | --- | --- |
| **Holdout P4AB-A** | 2-orbital 3D non-orthogonal lattice (`H(R), S(R)`, $n_{\text{PL}}=2$, `4x4` $\mathbf{k}_\perp$ mesh = 16 points) folded bands, Löwdin Bloch diagonalization, and $\mathbf{k}_\perp$-averaged bulk transmission | `min_s_eig = 0.651739`; folded generalized bands `6.661e-15`; Löwdin Bloch `0.000e0`; `|T_avg - N_ch_avg| = 7.488e-9`; `max_ward = 2.495e-8`; `0 <= T_avg <= max_k N_ch` | Folded & Löwdin $\le 10^{-10}$; `T_avg` $\le 10^{-7}$ | **FIRST-SHOT PASS** |
| **Holdout P4AB-B** | Asymmetric 4-site non-orthogonal barrier (`[1.8, 2.2, 2.0, 1.6]`, $S_D \neq I$, $S_{LD}, S_{DR} \neq 0$) + asymmetric Stoner leads ($\Delta_L=1.6, \Delta_R=1.2$), $E_F=0.1, k_B T=0.04, V \in \{-0.4, -0.2, 0, +0.2, +0.4\}$ | `lin_TMR_opt = +0.178755`, `TMR_opt(0.2) = +0.166567`, `TMR_opt(0.4) = +0.139024`; `max_anti = 0.000e0`; `V * I >= 0`; `|P_I| <= 1`; Jullière `id_err = 0.000e0`; zero-bias `|TMR_opt(I(V->0)) - TMR_opt(G)| = 3.233e-9` | Antisymmetry $\le 10^{-12}$; identity $\le 10^{-13}$; `V->0` TMR $\le 10^{-7}$; `TMR_opt > 0` | **FIRST-SHOT PASS** |

---

## 4. Honest Scope & Limitations

1. **External Oracle Availability:** Third-party transport codes (`kwant`, `tbtrans`, `pwcond.x`, `wannier90.x`) are `not_installed` on the EC2 validation host; all Stage 4A + 4B-1 gates are certified against exact analytic formulas, Phase 1 Löwdin congruence reduction, exact unfolded generalized Bloch dispersion, and Level-1 Lean 4 proofs (`NegfNonOrthoSpin.lean`).
2. **Collinear Spin Only (No SOC / No Spin-Flip):** Stage 4B-1 (`collinear_spin_no_soc_no_spin_flip`) models two independent collinear spin channels ($\uparrow, \downarrow$) with strict $g_s = 1$ per channel. Non-collinear magnetism, spin-orbit coupling, and $2N \times 2N$ spinor spin-flip scattering are explicitly deferred to Stage 4B-2 per [`docs/research/negf-phase4-roadmap.md`](../research/negf-phase4-roadmap.md).
3. **Fixed-Hamiltonian Non-Orthogonal & Spin Transport:** Stage 4A (`nonorthogonal_fixed_h_caroli_negf`) and Stage 4B-1 evaluate fixed-Hamiltonian coherent transport (`fixed_h_landauer_non_self_consistent` per channel). Coupling non-orthogonal $S \neq I$ and spin-resolved densities into full 3D self-consistent Poisson–NEGF / magnetic SCF remains future work.
4. **Surface Green Function Strategy:** `NonOrthoSurfaceMethod::Auto` (default) uses generalized $2n \times 2n$ companion-matrix Bloch modes when $K_{\text{out}}(z) = z S_{\text{out}} - H_{\text{out}}$ is invertible (eliminating classic Sancho–Rubio band-center cancellation when $K_{00}(z) = i\eta S_{00}$) and falls back automatically to asymmetric generalized Lopez Sancho–Rubio decimation when $K_{\text{out}}(z)$ is singular or ill-conditioned; both paths enforce the identical fail-closed generalized Dyson residual gate ($\le 10^{-8}$).
