# Integrated NEGF Stack Verification Receipt (`#235` – `#240`, Issue `#222`)

- **Date**: 2026-12-12 (KST)
- **Scope**: End-to-end coherent stack verification across the five stacked NEGF Draft PRs (`#235 -> #236 -> #237 -> #238 -> #240`), parent `#235` verification, compiled Linux `baandi` CLI entry-point checks, unskipped AGNR `W = 7` holdout replay (`holdout_p3_b`), and decoupled-level Keldysh `AnchorMismatch` fail-closed verification with paired finite-coupled controls.
- **Scientific Honesty Qualification**:
  - Stages P2a (`#235`), P2b (`#236`), and P3 (`#237`) implement **orthonormal fixed-$H$ tight-binding / localized-basis Caroli–Landauer NEGF** (`fixed_h_landauer_non_self_consistent`).
  - Stage P4C + 4D-1D (`#238`) implements the **1D tight-binding Keldysh + discrete Dirichlet Poisson–NEGF model** (`tight_binding_poisson_negf_1d_model`), explicitly distinct from 3D plane-wave open-boundary Kohn–Sham DFT.
  - Stage P4A + 4B-1 (`#240`) implements **fixed-$H$ non-orthogonal Caroli NEGF** (`nonorthogonal_fixed_h_caroli_negf`) and **collinear spin-resolved transport without SOC or spin-flip** (`collinear_spin_no_soc_no_spin_flip`).
  - None of these stages claim full 3D self-consistent open-boundary KS-DFT. External transport packages (`kwant`, `tbtrans`, `pwcond.x`, `wannier90.x`) are not installed on the verification host and are not fabricated.

## 1. Exact Commits Verified

| Stage | Draft PR | Branch | Exact Verified Commit |
| :--- | :--- | :--- | :--- |
| P2a (Principal-layer bulk $H(\mathbf{R})$) | `#235` | `feat/negf-phase2-222` | `ff8589cccc55939c23294117c79c5dd8ade22087` |
| P2b (Mapped two-terminal device junction) | `#236` | `feat/negf-phase2b-device` | `164817631ac7f05c60c8a4bb64f76fe4b3a29f6d` |
| P3 (Fixed-$H$ finite-bias Landauer I–V) | `#237` | `feat/negf-phase3-finite-bias` | `782ac2e680083a280af0bb647539e3adbe3eeffc` |
| P4C + 4D-1D (Keldysh + 1D Poisson–NEGF + `AnchorMismatch`) | `#238` | `feat/negf-phase4-keldysh-scf` | `746adc3b9b1fa98ab266c967d8157ab43f1f23d2` (parent `39dd1496`) |
| P4A + 4B-1 (Non-orthogonal $S(\mathbf{R})$ + collinear spin/TMR, coherent stack head) | `#240` | `feat/negf-phase4ab-nonortho-spin` | `e8b24d4a494749a5f13184c767c8afcba7` -> merged `589700b2da7596f55e4fd52760bbf8ac0a74ab34` |

## 2. Linux EC2 Verification Receipts (`rustc 1.99.1`, `taskset -c 0-3`)

Host admission before runs: `/` 68 GB free (73% used), `/tmp` (`tmpfs`) 53 GB free (15% used), load `1.33` on 32 physical cores. All builds executed under `CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0` in unique `mktemp -d /tmp/bci-p1-stack.eT4vLG`.

### 2.1 Parent `#235` (`ff8589cccc55939c23294117c79c5dd8ade22087`)
- GitHub CI on `ff8589cc`: `Rust and Python regressions` **SUCCESS**, `Lean proof and axiom audit` **SUCCESS**, `Validate roadmap records and preview` **SUCCESS**; PR status `MERGEABLE` against `origin/main` (`da501d8a`).
- Linux EC2 replay (`/tmp/bci-p1-stack.eT4vLG/p235`):
  - `cargo test -p dft-negf`: **32 passed, 0 failed** (`P235_NEGF=0`).
  - `cargo test -p dft-cli --test negf_phase2`: **3 passed, 0 failed** (`P235_CLI=0`), exercising real in-memory and CLI `baandi subspace -> baandi negf-bulk` end-to-end execution.

### 2.2 Coherent Integrated Stack Head (`e8b24d4a494749a5f13184c767c8afcba7`) — Unskipped Full Replay
Summary: `SUMMARY_P1_STACK_E8B24D4A: FMT=0 CLP=0 NEGF_FULL=0 NEGF_NODEF=0 CLI_NEGF=0 CLI_BUILD=0 HB=0 HD=0 HI=0`

- `cargo fmt --all -- --check`: **PASS** (`FMT=0`).
- `cargo clippy -p dft-negf -p dft-cli --all-targets -- -D warnings`: **PASS** (`CLP=0`).
- `cargo test -p dft-negf -- --nocapture` (**ZERO skipped tests**): **59 passed, 0 failed, 0 ignored** (`NEGF_FULL=0`).
- `cargo test -p dft-negf --no-default-features -- --nocapture` (**ZERO skipped tests**): **59 passed, 0 failed, 0 ignored** (`NEGF_NODEF=0`).
- **Inherited AGNR `W = 7` Holdout Replay (`holdout_p3_b_agnr_w7_edge_impurity_iv`) at Exact Coherent Stack Head**:
  - `dmu = -0.0120 Ha`: `J = -0.023200795083 Ha`, `I_au = -0.007385042`, `dJ/ddmu = 1.929185861`, `G = 3.858371721 e^2/h`, `evals = (435, 615)`
  - `dmu = +0.0000 Ha`: `J = +0.000000000000 Ha`, `I_au = +0.000000000`, `dJ/ddmu = 1.935417421`, `G = 3.870834842 e^2/h`, `evals = (0, 360)`
  - `dmu = +0.0060 Ha`: `J = +0.011609574017 Ha`, `I_au = +0.003695442`, `dJ/ddmu = 1.933941891`, `G = 3.867883782 e^2/h`, `evals = (405, 525)`
  - `dmu = +0.0120 Ha`: `J = +0.023200795083 Ha`, `I_au = +0.007385042`, `dJ/ddmu = 1.929185861`, `G = 3.858371721 e^2/h`, `evals = (435, 615)`
  - Gate result (both default & `--no-default-features`): `anti = 0.000e0`, `FD_rel = 1.969e-11`, `V->0_rel = 2.901e-11` — **PASS** (`539.19 s` / `539.22 s`).
- `cargo test -p dft-cli --test negf_phase2 --test negf_phase2b --test negf_phase3 --test schema --test subspace_r4a`: **21 passed, 0 failed** (`negf_phase2` 3/3, `negf_phase2b` 3/3, `negf_phase3` 2/2, `schema` 11/11, `subspace_r4a` 2/2; `CLI_NEGF=0`).
- Compiled `baandi` Linux binary (`CLI_BUILD=0`): `baandi negf-bulk --help` (`HB=0`), `baandi negf-device --help` (`HD=0`), `baandi negf-iv --help` (`HI=0`).

### 2.3 Decoupled-Level Keldysh `AnchorMismatch` + Finite-Coupled Control (`746adc3b`, Merged into `#240` `589700b2`)
Summary: `SUMMARY_P1_ANCHOR_V3: A_FMT=0 A_CLP=0 A_KELD=0 A_NODEF=0`

- **Code Hardening**:
  - `crates/dft-negf/src/keldysh_scf.rs`: added shift/scale-invariant Chebyshev observability Gramian $W_{\text{cheb}} = \sum_{k=0}^{n-1} T_k(\hat{H}_D) \tilde{\Gamma} T_k(\hat{H}_D)$ (`decompose_wideband_decoupled_subspace`) so decoupled levels in `WideBandSystem` at $k_B T > 0$ contribute exact $Q_{\text{dec}} f(Q_{\text{dec}}^\dagger H_D Q_{\text{dec}}; \mu, k_B T) Q_{\text{dec}}^\dagger$ rather than vanishing under `G^R Gamma_tot G^A`, while coupled systems take the zero-perturbation fast path.
  - Set `KeldyshConfig::new` default `anchor_tol: Some(DEFAULT_ANCHOR_TOL)` (`1e-9`), matching `PoissonNegfConfig::symmetric` so decoupled bias-window levels fail closed by default.
- **Measured `dev5_decoupled_level_anchor_mismatch_and_finite_coupled_control` Results**:
  - **Decoupled levels (fail closed with `Err(KeldyshScfError::AnchorMismatch)`)**:
    - 3-site `TwoTerminalSystem` (`t_mid = 0`): `kT > 0` (`anchor_diff_frob = 0.999`), `kT = 0` (`1.000`), and `solve_poisson_negf_1d` (`> 0.5`).
    - 3-site `WideBandSystem` (`t_mid = 0`): `kT > 0` (`0.999`), `kT = 0` (`1.000`), `solve_poisson_negf_1d` (`> 0.5`), and 2-fold degenerate rotated dark state (`> 0.9`).
  - **Matched finite-coupled controls (`t_mid = 0.25`, pass cleanly)**:
    - `TwoTerminalSystem`: `anchor_diff_frob = 9.76e-11` (`kT > 0`), `9.84e-11` (`kT = 0`), `9.63e-11` (`SCF`).
    - `WideBandSystem`: `anchor_diff_frob = 2.89e-16` (`kT > 0`), `1.84e-16` (`kT = 0`), `4.03e-16` (`SCF`).
    - 18-site coupled `WideBandSystem` chain (leads on sites `0` and `17` only): `anchor_diff_frob = 1.49e-11` (confirms Chebyshev Gramian does not falsely decouple distant interior sites).

## 3. Lean 4 Formal Audit (`dev08`)
- `scripts/check_lean.sh` on coherent stack head (`/scr/mino/negf-p4ab-lean.pH68SO`): `axioms_checked = 276`, `exit_code = 0`, standard axioms `{propext, Classical.choice, Quot.sound}` only, zero `sorry`/`admit`.
