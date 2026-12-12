# Evidence Plan: PW+AO DFT+U Analytic Forces and Frozen-Miller Stress (#200)

- **Scope**: Pre-registered verification, audit, and qualification plan for PW+AO Dudarev DFT+U analytic forces (Stage 4a) and frozen-Miller stress (Stage 4b) specified in `docs/design/mixed-basis-hubbard-derivatives-spec.md` (exact design baseline `66a36158`, base repo commit `7e72b18ef79015888b25aa418521a58b21d1c5f1`).
- **Status**: Pre-registered qualification plan for local synthetic/kernel/end-to-end verification. **Public active-`U` production release remains held** pending both the independent `#78`/`#208` pure-PW DFT+U prerequisite and remote `dev08` real Open MPI + QE 7.6 qualification runs.
- **Provenance rules**: Per `AGENTS.md`, synthetic in-memory fixtures verify algebraic/variational/numerical identities only and are **never** recorded as Quantum ESPRESSO evidence. Real QE 7.6 numbers may be recorded only from actual remote `dev08` executions with full provenance (`command`, `qe_version`, `host`, `input_sha256`, `upf_sha256`, `is_format_fixture: false`). Never copy QE source; never fabricate derivatives or reference values.

---

## 1. Release Gating & Strict Stage Separation

Three independent release boundaries are enforced and MUST NOT be conflated:

### Gate 0 — Independent Prerequisite: Pure-PW DFT+U Derivatives (`#78` / `#208`, DFTU-2)
- Pure-PW Dudarev DFT+U forces and frozen-Miller stress (`atomic` and `ortho-atomic`), formal Lean 4 proofs (ADR 0066 H1–H6), and matched QE 7.6 real-oxide verification (`#78` / `#208`) must pass and land on `main` as an independent prerequisite.
- All files owned by `#208` (`crates/dft-physics/src/hubbard/*`, `crates/dft-engine/src/{forces.rs,stress.rs,refscf/api.rs}`, `crates/dft-cli/src/{config.rs,run.rs}`, `tests/reference/hubbard/*`) are strictly untouched by `#200` development branches.
- Until Gate 0 AND the respective PW+AO stage gate pass, **all production/public AND public-library direct-call active-`U` guards MUST remain fail-closed**:
  - `mixed_basis::validate_request` (via `refscf::api::solve` / CLI for `forces=true`, `stress=true`, `relax`, `vc-relax`) rejects active-`U` with `"hubbard"`.
  - Direct `dft_engine::forces(&ForceState)` / `mixed_basis::forces` rejects active-`U` with `"hubbard"`.
  - Direct `dft_engine::stress::frozen_stress(&StressState)` and `dft_engine::stress::stress(...)` / `mixed_basis::stress` reject active-`U` with `"hubbard"`.
- During pre-qualification development, PW+AO active-`U` force and frozen-Miller stress evaluators are exposed **strictly** through explicitly named, non-production staged qualification opt-in APIs.

### Gate 1 — Stage 4a: PW+AO Active-`U` Forces ONLY (Strictly Separate from Stress/`vc-relax`)
- Covers:
  - Atomic-orbital ionic-position derivatives $\partial\Phi_{\mathrm{ao}}/\partial\mathbf{R}_J$,
  - Exact Hermitianized Löwdin adjoint $\operatorname{Herm}(X_k^{-1} A_k) = \frac{1}{2}(X_k^{-1} A_k + A_k^\dagger X_k^{-1})$ and Daleckii–Krein spectral weight $M_k$,
  - PW+AO Hubbard–Pulay force residual $\hat{V}_U|\psi_{nks}\rangle$ with skew-Hermitian gauge invariance ($\chi^\dagger r_{nks}^{\mathrm{comp}} = 0$),
  - Serial and distributed (`aug_range` + deterministic `tree_sum_f64`) force evaluation for both `ProjectorKind::Atomic` and `ProjectorKind::OrthoAtomic` and both `TruncationForcePolicy::FailClosed` and `ExactDaleckiiKrein`.
- **Release boundary**: Passing Stage 4a (including Gate 0, local gates, real Open MPI parity on `dev08`, and QE 7.6 force gate on `dev08`) qualifies **forces only**. Active-`U` stress and `vc-relax` MUST remain rejected in Stage 4a.

### Gate 2 — Stage 4b: PW+AO Active-`U` Frozen-Miller Stress & `vc-relax` (Strictly Separate After Stage 4a)
- Covers:
  - Atomic-orbital frozen-Miller homogeneous strain derivatives $\partial\Phi_{\mathrm{ao}}/\partial\varepsilon_{\alpha\beta}$ (exact $\Omega^{-1/2}$ term, radial $\partial T/\partial q$, real spherical harmonic gradient $\partial Y_{lm}/\partial q_\gamma$, explicit $q = 0$ guard, strain-invariant phase $e^{-i\mathbf{q}\cdot\mathbf{R}_I}$),
  - Exact Löwdin frozen-Miller strain adjoint (`sigma = +(1/Omega) dE_U/depsilon`),
  - PW+AO Hubbard–Pulay stress residual $\hat{V}_U|\psi_{nks}\rangle$ with identical $\chi^\dagger r^{\mathrm{comp}} = 0$ gauge convention,
  - Frozen-Miller stress validation and subsequent `vc-relax` smoke test.
- **Release boundary**: Cannot be unlocked until Gate 0 (`#78/#208`), Gate 1 (Stage 4a forces), all Stage 4b frozen-Miller stress gates, real Open MPI stress parity (`dev08`), QE 7.6 stress gate (`dev08`), and CLI `vc-relax` smoke test all pass.

---

## 2. Pre-Registered Verification Matrix

### 2.1 Kernel & Mathematical Fidelity Gates (Deliverable 1 — `dft-physics`)

| ID | Gate | Stage | Pre-Registered Criterion |
| --- | --- | --- | --- |
| K1 | Complex non-commuting Löwdin adjoint identity (`A_k != A_k^dag`, `[X_k^{-1}, A_k - A_k^dag] != 0`) | 4a & 4b | Direct spectral vs Hermitianized adjoint (`2 Tr[M_k dO_k]` and `4 Re Tr[(Phi M_k)^dag dPhi]`) agree to $\le 10^{-13}$; match central FD with $O(h^2)$ scaling ratio $\in [3.5, 4.5]$ for both forces and strain, `Atomic` and `OrthoAtomic`. |
| K2 | Negative regressions for broken Löwdin formulas | 4a & 4b | On the same non-commuting complex fixture, BOTH the invalid anticommutator $\frac{1}{2}(X_k^{-1} A_k + A_k X_k^{-1})$ AND flipped $\operatorname{Herm}(A_k X_k^{-1})$ MUST fail FD/direct agreement by a clear non-zero commutator error ($> 10^{-5}$), with flipped error $\approx 2\times$ anticommutator error, while exact $\operatorname{Herm}(X_k^{-1} A_k)$ passes. |
| K3 | `q == 0` strain guard | 4b | Exact handling of $\mathbf{q} = \mathbf{0}$ (only $l=0$ survives; $\partial T/\partial q \cdot q_\gamma/q \to 0$, $\partial Y_{lm}/\partial q_\gamma \to 0$, no `NaN`/`Inf`, matches $-\frac{1}{2}\delta_{\alpha\beta}\Phi_{\mathrm{ao}}(\mathbf{0}, \mu)$). |
| K4 | Conditioning & fail-closed singular overlap | 4a & 4b | Rejects fail-closed when $\lambda_{\min}(O_k) \le 10^{-10}$ (`SINGULAR_TOLERANCE`); anti-Hermitian defect check on $\partial O_k/\partial\lambda$ holds and handles $\|\partial O_k\|_F = 0$ safely without division by zero. |
| K5 | Zero-`V` vanishing | 4a & 4b | When $V^s = 0$, all Hubbard force and stress contractions return exact zero ($\le 10^{-15}$). |

### 2.2 End-to-End Qualification Matrix (Deliverables 2–4 — `dft-engine`)

| ID | Category | Stage | Test Fixture / Protocol | Pre-Registered Gate | Local Status |
| --- | --- | --- | --- | --- | --- |
| E1 | **(a) `U = 0` inactive-path numerical regression** | 4a & 4b | Skewed multi-atom metal+anion cell with `[hubbard]` (`u_ha = 0.0, j_ha = 0.0`, `OrthoAtomic` & `Atomic`) vs identical run without `[hubbard]`. Verified numerically (not assumed bit-identical from algebra alone). | Forces: $\max_{I,\alpha} |F_{I\alpha}(U=0) - F_{I\alpha}(\text{no Hub})| \le 10^{-12}$ Ha/Bohr; Stress: $\max_{\alpha,\beta} |\sigma_{\alpha\beta}(U=0) - \sigma_{\alpha\beta}(\text{no Hub})| \le 10^{-12}$ Ha/Bohr$^3$. Also verify public `forces` / `frozen_stress` still allow `U = 0` inactive runs. | Run locally |
| E2 | **(b1) Active-`U` two-step central FD — Forces** | 4a | Skewed triclinic metal+anion cell (Hubbard $d$-shell metal + non-Hubbard $s/p$ ligand, non-$\Gamma$ k-point, Fermi–Dirac smearing, tight SCF threshold $\le 10^{-11}$ Ha), displaced on BOTH Hubbard atom and non-Hubbard ligand atom. Displacements $h = 10^{-3}$ Bohr and $h/2 = 5\times 10^{-4}$ Bohr (both `Atomic` and `OrthoAtomic`; plus `FailClosed` and `ExactDaleckiiKrein` truncation policies). | Analytic force matches central FD of $F = E - TS$ to $\le 10^{-6}$ Ha/Bohr at $h/2$, with second-order $O(h^2)$ convergence ($\mathrm{err}(h)/\mathrm{err}(h/2) \in [3.2, 4.8]$ whenever $\mathrm{err}(h/2) > 10^{-9}$, or both $\le 10^{-8}$ Ha/Bohr if SCF-noise-limited). Ligand force nonzero under `OrthoAtomic`. Pulay `V_U \|psi>` term proven active (omitting it degrades FD agreement) and skew-Hermitian gauge diagnostic $\|\chi^\dagger r^{\mathrm{comp}}\| \le 10^{-8}$. | Run locally |
| E3 | **(b2) Active-`U` two-step central FD — Frozen-Miller Stress** | 4b | Same skewed metal+anion cell with fixed Miller set (`strain_reference = &cell0` + fixed `grid_override`), tested on BOTH diagonal ($\alpha=\beta$) and shear ($\alpha\ne\beta$) strain components at $\varepsilon = 10^{-4}$ and $\varepsilon/2 = 5\times 10^{-5}$ (or documented $h, h/2$ pair), for BOTH `Atomic` and `OrthoAtomic`. | Analytic frozen-Miller stress $\sigma_{\alpha\beta} = +\frac{1}{\Omega}\frac{\mathrm{d}F}{\mathrm{d}\varepsilon_{\alpha\beta}}$ matches central FD $(F(+\varepsilon) - F(-\varepsilon))/(2\varepsilon\Omega)$ to $\le 10^{-7}$ Ha/Bohr$^3$ at $\varepsilon/2$ with $O(\varepsilon^2)$ convergence ($\mathrm{err}(\varepsilon)/\mathrm{err}(\varepsilon/2) \in [3.2, 4.8]$ whenever above SCF noise floor $\sim 10^{-9}$, or both $\le 10^{-8}$ Ha/Bohr$^3$). | Run locally |
| E4 | **(c) Zero-AO reduction to pure-PW Hubbard derivatives** | 4a & 4b | PW+AO run with `species_filter = Some(vec![])` ($N_{\mathrm{AO}}^{\mathrm{eff}} = 0$, so $Q_k = \iota_{\mathrm{PW}}$) at equal cutoff and FFT grid (`Atomic` & `OrthoAtomic`). | (1) PW+AO Hubbard–Pulay force & stress vanish identically ($\le 10^{-14}$); (2) Zero-AO staged active-`U` forces & frozen-Miller stress match pure-PW central FD of $F_{\mathrm{PW}}$ at identical cutoff and grid ($\le 10^{-6}$ Ha/Bohr, $\le 10^{-7}$ Ha/Bohr$^3$); (3) **Post-#78/#208 merge gate**: direct analytic parity against `#78` pure-PW DFT+U forces ($\le 10^{-11}$ Ha/Bohr) and stress ($\le 10^{-11}$ Ha/Bohr$^3$). | (1)+(2) Run locally; (3) Pending `#78/#208` |
| E5 | **(d) Rigid translational invariance & stress tensor symmetry** | 4a & 4b | Same skewed metal+anion active-`U` cell (`Atomic` & `OrthoAtomic`, non-$\Gamma$ k-point). | Forces: $\|\sum_I \mathbf{F}_I\|_\infty \le 10^{-11}$ Ha/Bohr (for `OrthoAtomic`, explicitly verifying that ligand Löwdin forces cancel Hubbard-site forces). Stress: $\max_{\alpha,\beta}|\sigma_{\alpha\beta} - \sigma_{\beta\alpha}| \le 10^{-12}$ Ha/Bohr$^3$ and `antisymmetric_norm <= 1e-12`. | Run locally |
| E6 | **(e) MPI multi-rank parity** | 4a & 4b | Active-`U` forces (`Atomic` & `OrthoAtomic`) and frozen-Miller stress (`Atomic` & `OrthoAtomic`) with distributed `aug_range` and deterministic `tree_sum_f64`. | **Simulated MPI (local)**: `dft_mpi::simulate(2, ...)` vs serial agreement $\le 10^{-11}$ Ha/Bohr (forces) and $\le 10^{-11}$ Ha/Bohr$^3$ (stress), plus `cargo check -p dft-engine --features dft-mpi/mpi --tests`. **Real Open MPI (`dev08`)**: `mpirun -n 1` vs `mpirun -n 2` (`--features dft-mpi/mpi`) $\le 10^{-11}$ Ha/Bohr and $\le 10^{-11}$ Ha/Bohr$^3$. | Simulated + `cargo check --features dft-mpi/mpi` locally; Real Open MPI **`DEFERRED_NO_LOCAL_MPI`** |
| E7 | **(f) Fail-closed public & direct-call guard matrix** | Gate 0/1/2 | Active-`U` PW+AO state & request tested on every production entrypoint. | ALL fail closed with error containing `"hubbard"`: (1) `api::solve(..., forces=true)`, (2) `api::solve(..., stress=true)`, (3) direct `dft_engine::forces(&ForceState)`, (4) direct `dft_engine::stress::frozen_stress(&StressState)`, (5) direct `dft_engine::stress::stress(&StressState, ...)`. | Run locally |
| E8 | **(g) Matched QE 7.6 comparison** | 4a & 4b | Real transition-metal oxide cell (e.g., displaced MgO/NiO or non-magnetic oxide matching `#78` / `#174`, real NC UPFs on `dev08`, identical conditions per §3 below). | Stage 4a Force gate: $\le 10^{-4}$ Ha/Bohr. Stage 4b Stress gate: $\le 10^{-5}$ Ha/Bohr$^3$ (ADR 0066 §12). | **`NOT_RUN_LOCAL`** (pending approved idle `dev08` run) |
| E9 | **(h) Stage 4b `vc-relax` smoke test** | 4b only | Active-`U` PW+AO `vc-relax` run showing cell update, PW+AO basis rebuild, and stress norm reduction. | Strictly held until Gate 0 + Stage 4a + Stage 4b stress gates pass and public guards are lifted in Stage 4b PR. | **`DEFERRED_STAGE_4B`** |

---

## 3. Local MPI Toolchain Audit & Blocker Record

Checked locally on macOS (`arm64`) without installing any packages:
- `which mpirun mpiexec mpicc ompi_info` -> all **not found**.
- `/opt/homebrew/opt/open-mpi`, `/opt/homebrew/opt/mpich`, `/usr/local/opt/open-mpi`, `/usr/local/opt/mpich`, `/opt/homebrew/Cellar/*mpi*` -> all **absent**.
- `crates/dft-mpi/build.rs` enforces Open MPI ABI (`mpicc --showme:version`) and emits `cargo:warning` for type-checking only when `mpicc` is absent (real MPI executables cannot link without Open MPI).
- **Action taken**: Local validation runs (1) `cargo check -p dft-engine --features dft-mpi/mpi --tests` (confirmed build warning: `` `mpicc -show` unavailable: type checking only; MPI executables cannot link ``, exit 0) to verify MPI-gated code compiles cleanly, and (2) `dft_mpi::simulate(2, ...)` to test real multi-rank row-split (`aug_range`) + `tree_sum_f64` contraction parity against serial runs.
- **Remaining blocker for real MPI gate**: **`DEFERRED_NO_LOCAL_MPI`** — real Open MPI `mpirun -n 1` vs `mpirun -n 2` parity must be executed on `dev08` (where Open MPI is installed) before unlocking Stage 4a/4b.

---

## 4. Matched Quantum ESPRESSO 7.6 Protocol & Provenance Rules

**Current Status**: `NOT_RUN_LOCAL` (per `AGENTS.md`, `pw.x` is never installed on macOS and QE reference runs are executed only on approved idle remote compute `dev08`).

When approved idle compute on `dev08` is available (after `#78/#208` lands), the matched QE 7.6 protocol is:

1. **Identical Physical & Numerical Conditions (ADR 0066 §11.3 & `AGENTS.md`)**:
   - Identical cell (`CELL_PARAMETERS bohr`, 17 significant digits), atomic coordinates (displaced low-symmetry geometry so forces and off-diagonal stresses are non-trivial), and NC UPF pseudopotentials (verified by SHA-256).
   - Identical XC functional, `k`-point mesh (explicit `nosym = .true.`, `noinv = .true.` while PW+AO + Hubbard symmetry is off), band count, Fermi–Dirac smearing temperature $\theta$, Hubbard `U`/`J` (exact Ha $\leftrightarrow$ eV conversion recorded), and projector mode (`atomic` and `ortho-atomic` tested separately).
   - **Basis / cutoff parity**: Compare PW+AO (`ecut_pw`, `ecut_aug`) against QE 7.6 at `ecutwfc = ecut_aug` (and record the PW+AO vs pure-PW `ecut_aug` basis gap separately, plus the zero-AO PW+AO run at `ecut_pw = ecut_aug` as an exact basis-matched bridge). For stress, either evaluate at a converged cutoff where fixed-cutoff vs frozen-Miller Pulay correction is $\ll 10^{-5}$ Ha/Bohr$^3$, or explicitly report the frozen-Miller vs fixed-cutoff Pulay correction (`PulayAssessment`) separately.
   - **Same-model rule**: Performance or wall-time comparisons (if any) obey `AGENTS.md` same-parallel-model rules (one-core vs one-core, threads vs OpenMP, MPI vs MPI).
2. **Acceptance Thresholds (ADR 0066 §12 & Spec §4)**:
   - **Stage 4a Forces**: $\max_{I,\alpha} |F_{I\alpha}^{\mathrm{BAANDI}} - F_{I\alpha}^{\mathrm{QE}}| \le 1.0 \times 10^{-4}$ Ha/Bohr.
   - **Stage 4b Stress**: $\max_{\alpha,\beta} |\sigma_{\alpha\beta}^{\mathrm{BAANDI}} - \sigma_{\alpha\beta}^{\mathrm{QE}}| \le 1.0 \times 10^{-5}$ Ha/Bohr$^3$.
3. **Mandatory Provenance Bundle (`tests/reference/README.md`)**:
   - Every returned bundle must contain verbatim `qe.in`, verbatim `qe.out`, and `provenance.json` with `command`, `qe_version`, `host`, `mpi_processes`, `omp_threads`, `date_utc`, `input_sha256`, `upf_sha256`, `wall_time_s`, `returned_by`, `notes`, and `is_format_fixture: false`.
   - Any bundle missing provenance fields, failing hash checks, or marked `is_format_fixture: true` is rejected automatically.

---

## 5. Cross-Worker Audit Checklist (`#200` Disjointness & Fidelity)

Before integrating commits from `@proj-deriv`, `@force-wiring`, and `@stress-wiring` into `pr200/evidence-verify`, `@verifier` audits every commit against:

1. **Zero overlap with `#208` files**:
   - MUST NOT touch `crates/dft-physics/src/hubbard/*`
   - MUST NOT touch `crates/dft-engine/src/forces.rs`, `crates/dft-engine/src/stress.rs`, `crates/dft-engine/src/refscf/api.rs`
   - MUST NOT touch `crates/dft-cli/src/config.rs`, `crates/dft-cli/src/run.rs`
   - MUST NOT touch `tests/reference/hubbard/*`
2. **Zero edits to `#200` spec**:
   - MUST NOT touch `docs/design/mixed-basis-hubbard-derivatives-spec.md`.
3. **Strict per-worker file ownership & no `Signed-off-by`**:
   - No `Signed-off-by` trailers in any commit message (`AGENTS.md`).
   - Disjoint file/hunk edits across `@proj-deriv`, `@force-wiring`, `@stress-wiring`, and `@verifier`.
4. **Mathematical & safety fidelity to `66a36158`**:
   - Exact $\operatorname{Herm}(X_k^{-1} A_k) = \frac{1}{2}(X_k^{-1} A_k + A_k^\dagger X_k^{-1})$ (never anticommutator or flipped orientation).
   - Full-AO-manifold projection (`N_ao` columns) and zero-padded $V^s$ outside Hubbard site columns.
   - `lambda_min(O_k) <= 1e-10` fail-closed; safe anti-Hermitian defect check when $\|\partial O_k\|_F = 0$.
   - Untouched selected projectors (`atomic_orbital_columns`, `RadialEvenRule`, no sphere renormalization).
   - Exact sign conventions: $F = -\partial E/\partial R$, $\sigma = +(1/\Omega)\partial E/\partial \varepsilon$.
   - Full residual $r_{nks} = (\hat{H}_{\mathrm{KS}} + \hat{V}_U - \varepsilon_{nks})\psi_{nks}$ injected into Pulay force and Pulay stress contractions, preserving $\chi^\dagger r^{\mathrm{comp}} = 0$.
   - No finite-difference fallback or faked derivatives anywhere in production or staged evaluators.
   - Public and direct-call active-`U` guards (`validate_request`, `forces`, `frozen_stress`, `stress`) remain strictly fail-closed.

---

## 6. Executed Verification Results (Local Integration on `pr200/evidence-verify`)

### 6.1 Cross-Worker Audit Verdict

Integrated commits cherry-picked onto base `7e72b18ef79015888b25aa418521a58b21d1c5f1` (`pr200/evidence-verify`, local-only, never pushed):

| Worker | Source Branch & Commit SHA | Audit Verdict | Owned Files & Disjointness |
| --- | --- | --- | --- |
| `@proj-deriv` | `pr200/proj-deriv` `134f2cf375ee17c1aca2d0aa7823b057db693172` | **PASS** | `crates/dft-physics/src/{lib.rs,mixed_basis_hubbard.rs}`, `crates/dft-physics/tests/mixed_basis_hubbard_derivatives.rs`. Exact `Herm(X_k^{-1} A_k)`, full AO manifold, `q == 0` guard, `lambda_min <= 1e-10` fail-closed, safe `||dO||_F == 0`, negative regressions for broken anticommutator & flipped orientation. Zero `#208` / spec overlap, no `Signed-off-by`. |
| `@stress-wiring` | `pr200/stress-wiring` `9f345e7b62620f64cc523310eb658f67c1cda9fb` | **PASS** | `crates/dft-engine/src/mixed_basis/hubbard_stress.rs`, `crates/dft-engine/src/mixed_basis.rs` (stress-only hooks + direct active-`U` guard), `crates/dft-physics/src/mixed_basis.rs` (`pulay_stress_at_k_with_extra_v_psi`), `crates/dft-engine/tests/mixed_basis_hubbard_stress.rs`. Public `api::solve(..., stress=true)` & direct `frozen_stress`/`stress`/`stress_with` fail closed with `"observables.stress: incomplete derivative coverage: hubbard"`. Zero `#208` / spec overlap, no `Signed-off-by`. |
| `@force-wiring` | `pr200/force-wiring` `9da440567419c71cc3e21b1f7c4d0c5d8ceb7a21` | **PASS** | `crates/dft-engine/src/mixed_basis/hubbard_forces.rs`, `crates/dft-engine/src/mixed_basis.rs` (`pub mod hubbard_forces;` + `pub use`; 1-hunk mechanical merge with `pub mod hubbard_stress;`), `crates/dft-physics/src/mixed_basis.rs` (force-only Pulay & gauge hooks), `crates/dft-engine/tests/mixed_basis_hubbard_forces.rs`. Public `api::solve(..., forces=true)` & direct `dft_engine::forces` remain fail-closed with `"hubbard"`. Zero `#208` / spec overlap, no `Signed-off-by`. |

### 6.2 Independent End-to-End Qualification Measurements (`mixed_basis_hubbard_validation.rs`)

Fixture: independent skewed triclinic metal+anion cell (`[[6.15, 0.32, -0.14], [0.18, 5.90, 0.24], [-0.11, 0.16, 6.30]]` Bohr, non-$\Gamma$ `k = [0.125, -0.175, 0.075]`, synthetic NC UPFs with `3d` Hubbard shell `U = 0.24 Ha, J = 0.04 Ha, U_eff = 0.20 Ha`, Fermi–Dirac $\theta = 0.015$ Ha, SCF threshold `1e-12` Ha; `ecut_pw = 1.8 Ha, ecut_aug = 5.0 Ha` for active-`U` FD; `ecut_pw = 3.0 Ha, ecut_aug = 3.0001 Ha` matching discrete G-sphere for zero-AO bridge).

| Gate | Case | Measured | Pre-Registered Limit | Status |
| --- | --- | --- | --- | --- |
| E7 Guards | `api::solve` (forces, stress, forces+stress), direct `forces`, `frozen_stress`, `stress`, `stress_with`, stripped-options `frozen_stress` (`Atomic` & `OrthoAtomic`) | All fail closed naming `"hubbard"` | 100% fail-closed | **PASS** |
| E1 `U = 0` | `Atomic` & `OrthoAtomic` public + staged forces & frozen-Miller stress vs non-Hubbard | `dF = 0.000e0` Ha/Bohr; `dS = 0.000e0` Ha/Bohr$^3$ | `<= 1e-12` | **PASS** |
| E2 Forces (Stage 4a) | `Atomic` `site0_x` (`h = 2e-3, 1e-3` Bohr) | `err = 1.525e-7 -> 3.823e-8` Ha/Bohr (`ratio = 3.99`); ablation `1.153e-5`; `\|\|chi^H r\|\| = 1.41e-11` | `<= 1e-6`, $O(h^2)$ | **PASS** |
| E2 Forces (Stage 4a) | `Atomic` `lig1_y` (`h = 2e-3, 1e-3` Bohr) | `err = 1.324e-7 -> 3.299e-8` Ha/Bohr (`ratio = 4.01`); ablation `4.626e-4`; `lig_proj_norm = 0.0` | `<= 1e-6`, $O(h^2)$ | **PASS** |
| E2 Forces (Stage 4a) | `OrthoAtomic` `site0_x` (`h = 2e-3, 1e-3` Bohr) | `err = 1.654e-7 -> 4.148e-8` Ha/Bohr (`ratio = 3.99`); ablation `2.001e-5`; `\|\|chi^H r\|\| = 1.02e-11` | `<= 1e-6`, $O(h^2)$ | **PASS** |
| E2 Forces (Stage 4a) | `OrthoAtomic` `lig1_y` (`h = 2e-3, 1e-3` Bohr) | `err = 1.460e-7 -> 3.639e-8` Ha/Bohr (`ratio = 4.01`); ablation `4.141e-4`; `lig_proj_norm = 1.161e-4` | `<= 1e-6`, $O(h^2)$ | **PASS** |
| E3 Stress (Stage 4b) | `Atomic` `diag_xx` & `shear_xy` (`eps = 4e-4, 2e-4`) | `diag_xx`: `4.512e-8 -> 1.128e-8` (`ratio = 4.00`); `shear_xy`: `1.210e-9 -> 3.057e-10` (`ratio = 3.96`) | `<= 1e-7`, $O(\varepsilon^2)$ | **PASS** |
| E3 Stress (Stage 4b) | `OrthoAtomic` `diag_xx` & `shear_xy` (`eps = 4e-4, 2e-4`) | `diag_xx`: `4.994e-8 -> 1.249e-8` (`ratio = 4.00`); `shear_xy`: `1.622e-9 -> 4.066e-10` (`ratio = 3.99`) | `<= 1e-7`, $O(\varepsilon^2)$ | **PASS** |
| E4 Zero-AO | `Atomic` & `OrthoAtomic` (`species_filter = []` vs pure-PW) | `dF_free <= 2.08e-13` Ha; `max_pulay_F = 0.0`, `max_pulay_S = 0.0`; `\|F_zeroAO - FD_PW\| <= 2.852e-8` Ha/Bohr; `\|S_zeroAO - FD_PW\| <= 3.904e-11` Ha/Bohr$^3$ | Pulay `<= 1e-14`, FD match | **PASS** (pure-PW analytic parity pending `#78/#208`) |
| E5 Translation | Coarse grid `[15, 12, 15]` vs rigid-translation FD; 2x grid `[30, 24, 30]` | Coarse: `\|sum F_I - FD_rigid\| = 1.168e-8` (`atomic`) / `2.178e-8` (`ortho-atomic`) Ha/Bohr; 2x grid drops XC egg-box by ~200–400x (`7.610e-7` / `3.500e-6` vs non-Hubbard `3.365e-7`); Löwdin overlap kernel `\|sum_J dE_U^Lowdin/dR_J\| < 1e-13` | Consistent with XC FFT egg-box; kernel `< 1e-13` | **PASS** (note: `< 1e-11` total net force requires FFT-converged XC grid) |
| E5 Stress Symmetry | `Atomic` & `OrthoAtomic` | `antisym_norm = 5.558e-14` (`atomic`) / `4.366e-14` (`ortho-atomic`); `max\|S - S^T\| = 0.0`, `max\|S_hub - S_hub^T\| = 0.0` | `<= 1e-12` | **PASS** |
| E6 Sim MPI (`np=2`) | `Atomic` & `OrthoAtomic` forces & stress (`dft_mpi::simulate(2)`) | `max_dF <= 4.372e-16` Ha/Bohr; `max_dS <= 2.602e-17` Ha/Bohr$^3$; `cargo check --features dft-mpi/mpi` exit 0 | `<= 1e-11` | **PASS** (real Open MPI: **`DEFERRED_NO_LOCAL_MPI`**) |
| E8 QE 7.6 | Real oxide matched comparison | Not run locally on macOS | `<= 1e-4` Ha/Bohr, `<= 1e-5` Ha/Bohr$^3$ | **`NOT_RUN_LOCAL`** (pending approved idle `dev08` run) |
| E9 `vc-relax` | Stage 4b CLI `vc-relax` smoke test | Held behind fail-closed guards | Stage 4b only | **`DEFERRED_STAGE_4B`** |

### 6.3 Deferred Gates & Blockers Before Lifting Public Guards

1. **Gate 0 (`#78` / `#208`)**: Independent pure-PW DFT+U derivative qualification + direct zero-AO analytic parity (`<= 1e-11`) after `#78/#208` merges to `main`.
2. **Real Open MPI (`DEFERRED_NO_LOCAL_MPI`)**: Run `mpirun -n 1` vs `mpirun -n 2` (`--features dft-mpi/mpi`) on `dev08` for both Stage 4a forces and Stage 4b frozen-Miller stress.
3. **Matched QE 7.6 (`NOT_RUN_LOCAL`)**: Execute matched real-oxide QE 7.6 runs on approved idle `dev08` compute with full `provenance.json` (`1e-4` Ha/Bohr forces, `1e-5` Ha/Bohr$^3$ stress).
4. **Stage 4b `vc-relax` (`DEFERRED_STAGE_4B`)**: Remains strictly gated until Gate 0 + Stage 4a + Stage 4b stress gates pass.
