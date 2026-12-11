# Independent Implementation & Numerical Review: Native Phonon DFPT (Issue #228)

**Reviewer:** `num-reviewer` (Track 4: Independent Implementation & Numerical Review)  
**Worktree:** `/Volumes/990-2TB/Develop/baandi-dfpt-228` (base `main` `27ae0c42f0863e95e04ce0f7c34f9c4f4a343352`; pinned candidate `d0750fa55417e6e4b1a8eec61b7b56684d73450a`)  
**Scope Audited:** Tracks 1–3 across Level 1 (Lean 4), Stages 1–5 (`dft-physics`, `dft-engine::dfpt`, `dft-cli` `[phonon] method = "dfpt"`, ADR 0071, specification, formal map, CLI docs/schema, independent QE 7.6 `ph.x` + BAANDI `#210` FD acceptance package), and Pre-Merge-Readiness Gates on exact pinned `d0750fa5` (matched `20 Ry` raw `D(q)`/`C(q)` + single-variable cutoff/$k$-mesh ladders, full repository `scripts/check.sh full` + CI Python regressions, fresh `scripts/check_lean.sh`).  
**Review Verdict (Level 1 + Stages 1–5 + Pre-Merge-Readiness Gates):** **PASS — Approved for Integration** (zero open mathematical, sign, normalization, scope-guard, isolation, CLI, CI, or formal-verification defects; all review-caught bugs were fixed and re-verified on EC2 and `dev08`).

---

## 1. Executive Summary

An independent first-principles mathematical, static-code, scope-isolation, formal-proof, and numerical-evidence audit was conducted across all Issue #228 deliverables against Baroni et al., *Rev. Mod. Phys.* **73**, 515 (2001) and BAANDI's existing ground-state operators (`crates/dft-physics/src/{hamiltonian.rs,forces.rs,xc.rs,ewald.rs,hartree.rs,density.rs}`, `crates/dft-basis/src/lib.rs`, `crates/dft-engine/src/phonon.rs`, `docs/physics-conventions.md`).

- **Phase A (Conventions & First-Principles Math):** Every sign, phase factor, C-type dynamical-matrix alignment, spin/time-reversal factor of 4, `1/Omega` FFT scaling, `k + q = k' + G_0` Umklapp phase, KB nonlocal derivative, on-site 2nd derivative, `q+G=0` exclusion, Ewald real/reciprocal phase, and analytic LDA `f_xc` derivative was independently derived and verified 1:1 against the specification and Rust implementations.
- **Phase B (Defects Caught & Verified Fixed):** Static review caught **6 real defects** before and during EC2 verification—including **3 critical physics bugs** (unwrapped vs. wrapped atomic coordinates at `q != 0`, species-grouped atom permutation in `NonlocalOperator`, and `q_frac = +0.5` vs. `q_wrapped = -0.5` Umklapp `G_0` mismatch at zone-boundary `L`/`X`), **2 compile-time defects** (`DfptSettings` `PartialEq` derive on `Profile`, 3 `FftGridSpec::scatter/gather` 2-arg test calls), and **2 edge-case/alignment defects** (`fractional_k_matches` modulo-1 boundary wrap, `LdaPw` `A = 0.031091` spec alignment). Every single defect was fixed by its owning worker and verified in `dfpt-228-v6`.
- **Phase B (Scope & Isolation):** Confirmed zero edits to `Cargo.toml`, `ownership.toml`, `README*.md`, `crates/dft-engine/src/phonon.rs` (`#210` FD defaults), `crates/dft-cli/tests/phonon_cli.rs`, `#21` SCF preconditioning code, or `#217` files; zero UPF files committed; zero QE source read; and complete fail-closed enforcement for all Phase 1 out-of-scope electronic/pseudopotential modes at both engine and CLI boundaries.
- **Phase C (Formal & Numerical Evidence):**
  - **Level 1 (Lean 4):** `formal/BaandiMath/BaandiMath/PhononDfpt.lean` (36 theorems across D1–D4) passed `scripts/check_lean.sh` on `dev08` (`exit_code = 0`, `leanprover/lean4:v4.36.0`, `axioms_checked = 171`, zero `sorry`/`admit`/custom axioms).
  - **Stages 1–3 (`dfpt-228-v6`):** `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `--no-default-features`, `dft-physics` DFPT tests (8/8), `phonon_dfpt` Stages 1–3 (7/7 default + 7/7 `--no-default-features`), and `#210` `phonon_fd` non-regression (11/11) all passed with `exit_code = 0`.
  - **Stage 4 (Blind Diamond Si Benchmark, `16.0 Ry`, `2x2x2`):** Native BAANDI DFPT agrees with independent black-box QE 7.6 `ph.x` to **$\le 0.018\ \text{cm}^{-1}$ at $\Gamma$** (`0.000 cm^-1` raw optical), **$\le 0.002\ \text{cm}^{-1}$ at $L = (0.5, 0, 0)$**, **$\le 0.004\ \text{cm}^{-1}$ at $X = (0.5, 0.5, 0)$**, and **$\le 0.001\ \text{cm}^{-1}$ at non-TRIM $\pm(0.25, 0, 0)$**—100×–1000× tighter than the pre-frozen $2.0\ \text{cm}^{-1}$ gate—with full `6x6` complex `max |C_DFPT(q) - C_QE(q)| <= 2.73e-6 Ha/Bohr^2`, **17/17 QE degenerate-mode subspace overlaps $\ge 0.99999897$** and **6/6 BAANDI `#210` FD overlaps $\ge 0.99999999$** (gate $\ge 0.9999$), imaginary TA modes preserved verbatim, and raw Hermiticity ($\le 2.1 \times 10^{-10}\ \text{Ha/Bohr}^2$), raw $\Gamma$ ASR ($2.154 \times 10^{-5}\ \text{Ha/Bohr}^2$, matching QE's $2.20 \times 10^{-5}$), and $q/-q$ conjugation ($1.61 \times 10^{-11}\ \text{Ha/Bohr}^2$) reported transparently.
  - **Stage 5 (CLI Wiring & End-to-End `baandi phonon`, `dfpt-228-v7-cli`):** Opt-in `[phonon] method = "dfpt"` wired cleanly while keeping `method = "finite_difference"` untouched (`schema` 11/11, `phonon_cli` 3/3, `phonon_dfpt_cli` 3/3, `lib phonon` 1/1, `fmt`, `clippy -D warnings` all PASS), and the compiled `--release` `baandi phonon` binary reproduced all 5 diamond Si $q$-points identically (`22.32 s`, `max_occ_leak = 2.055e-16`) with full JSON/CSV diagnostics.
  - **Pre-Merge-Readiness Gates on exact pinned `d0750fa5`:**
    - **Part 1 (Matched `20 Ry` + Cutoff/$k$-Mesh Ladders):** Across all 20 `(ecut, kgrid, q)` points (`16/20/30 Ry` at `k=[2,2,2]` and `20 Ry` at `k=[4,4,4]`; 120 modes, 720 complex entries, 68 multiplets), raw `max |C_B - C_Q| <= 4.52e-6 Ha/Bohr^2`, `max |D_B - D_Q| <= 8.83e-11 a.u.^-2`, `min_ov >= 0.99999897`, non-$\Gamma$ `max |dnu| <= 0.0081 cm^-1` (`<= 0.0038 cm^-1` at `20 Ry, 4x4x4`); empirically proved `2x2x2` $L$/$X$ imaginary TA modes persist under cutoff refinement alone (`16 -> 20 -> 30 Ry`) and vanish completely under $k$-mesh refinement alone (`k=[4,4,4]`, `+104.25` and `+138.00 cm^-1`).
    - **Part 2A (Full Repo CI `scripts/check.sh full` + 4 Python CI Regressions):** `build`, `fmt`, `clippy`, `production-check`, `production-clippy` all PASS; `207/207` test binaries (`1646/1646` tests, 0 code failures; the sole initial failure in `reference_runtime` under a 56-char `BAANDI_TEST_TMP` was independently verified as Linux's 108-byte `SUN_LEN` Unix-socket limit and passed `6/6` under short `/tmp/bci`); all 4 Python CI suites PASS (`exit_code = 0`).
    - **Part 2B (Fresh Lean 4 on `d0750fa5`):** `scripts/check_lean.sh` on fresh `git archive` export passed (`LEAN_CHECK_PASS`, `leanprover/lean4:v4.36.0`, `axioms_checked = 171`, `exit_code = 0`).

---

## 2. Phase A — First-Principles Mathematical & Convention Audit

All formulas in [`docs/research/phonon-dfpt-spec.md`](phonon-dfpt-spec.md), [`crates/dft-physics/src/{xc.rs,ewald.rs,dfpt_terms.rs}`](../../crates/dft-physics/src/), and [`crates/dft-engine/src/dfpt/`](../../crates/dft-engine/src/dfpt/) were checked line by line against independent derivations in BAANDI's Hartree atomic-unit convention:

| Component | Exact Audited Relation (BAANDI Convention) | Implementation Site | Status |
| --- | --- | --- | --- |
| **FFT & Parseval** | `to_real`: $\sum_G f(G) e^{+iG\cdot r}$; `to_reciprocal`: $\frac{1}{N}\sum_r f(r) e^{-iG\cdot r}$; $\int_\Omega f^* g = \Omega\sum_G f^*(G)g(G)$ | `response.rs`, `dynmat.rs` | Verified exact |
| **C-type displacement & $D(q)$** | $u_{R\kappa}(q) = u_\kappa(q)e^{+iq\cdot R}$, $C_{\kappa\alpha,\kappa'\beta}(q) = \sum_R \Phi_{(0\kappa\alpha),(R\kappa'\beta)}e^{+iq\cdot R}$; matches `phonon.rs` & QE `.dyn` ($C_{\text{Ha}} = \frac{1}{2}C_{\text{Ry}}$) | `dfpt_terms.rs`, `ewald.rs`, `dynmat.rs` | Verified exact |
| **Umklapp $\mathbf{k}+\mathbf{q} = \mathbf{k}'+\mathbf{G}_0$** | Canonicalize $\mathbf{q}_{\text{wrapped}} = \operatorname{wrap}(\mathbf{q})$ *first*; forward local action carries $e^{+i\mathbf{G}_0\cdot\mathbf{r}}$; backward $\Delta^{\mathbf{q}} n$ carries $e^{-i\mathbf{G}_0\cdot\mathbf{r}}$; nonlocal carries zero extra $\mathbf{G}_0$ phase | `kmap.rs:746-753`, `response.rs:223-238,467-480,545-558` | Verified exact (after Fix #4) |
| **First-order local $\partial_{\kappa\alpha}^{\mathbf{q}} V_{\text{loc}}$** | $-i(q_\alpha+G_\alpha) v_\kappa^{\text{loc}}(|\mathbf{q}+\mathbf{G}|) e^{-i(\mathbf{q}+\mathbf{G})\cdot\boldsymbol{\tau}_\kappa}$ (`LocalTransform::at_g` already contains $1/\Omega$); zero for $|\mathbf{q}+\mathbf{G}|^2 \le 10^{-24}$; evaluated on $\mathbf{q}$-shifted sphere $0.5|\mathbf{q}+\mathbf{G}|^2 \le 4E_{\text{cut}}(1+10^{-12})$ | `dfpt_terms.rs:75-211` | Verified exact |
| **On-site local $C_{\text{loc,onsite}}$** | $-\delta_{\kappa\kappa'}\Omega \sum_{G\ne 0} G_\alpha G_\beta v_\kappa^{\text{loc}}(|G|)\operatorname{Re}[n_0^*(G)e^{-iG\cdot\tau_\kappa}]$; matches $-\partial F_{\text{loc}}/\partial\tau$ of `forces.rs:90-94` | `dfpt_terms.rs:226-292` | Verified exact |
| **Nonlocal $\partial_{\kappa\alpha}^{\mathbf{q}} V_{\text{NL}}$** | $\sum_{\mu\nu} D^\kappa_{\mu\nu}[(-i(k'+G_2)_\alpha) P_{\kappa\mu}(k'+G_2)\langle\beta_{\kappa\nu}|c\rangle + P_{\kappa\mu}(k'+G_2)\langle\partial_\alpha\beta_{\kappa\nu}|c\rangle]$ with $\langle\partial_\alpha\beta|c\rangle = \sum (+i(k+G_1)_\alpha)P^*c$; matches `forces.rs:135-149` | `dfpt_terms.rs:418-506` | Verified exact |
| **On-site nonlocal $C_{\text{NL,onsite}}$** | $2\delta_{\kappa\kappa'}\sum_k w_k \sum_n f_n \operatorname{Re}\sum_{\mu\nu} D^\kappa_{\mu\nu}[(\partial_{\alpha\beta}^2 p_\mu)^* p_\nu + (\partial_\alpha p_\mu)^*(\partial_\beta p_\nu)]$, $f_n=2$, $\partial_{\alpha\beta}^2 p = -\sum K_\alpha K_\beta P^* c$ | `dfpt_terms.rs:565-646`, `dynmat.rs:81-97` | Verified exact |
| **Complex induced density $\Delta^{\mathbf{q}} n(\mathbf{r})$** | $\frac{4}{\Omega}\sum_{k\in\mathcal{K}_{\text{full}}} w_k \sum_{n=1}^{N_{\text{occ}}} e^{-iG_0\cdot r} u_{nk,\text{fft}}^*(r)\Delta\tilde{u}_{nk',\text{fft}}(r)$ on inversion-symmetric $\mathcal{K}_{\text{full}}$; factor $4 = 2\text{ (spin)}\times 2\text{ (TR pairing)}$; $1/\Omega$ accounts for `to_real` returning $\sqrt{\Omega}u$; **never** truncated to `.re` at $\mathbf{q}\ne 0$ | `response.rs:461,545-558` | Verified exact |
| **Induced Hartree $\Delta^{\mathbf{q}} V_H(\mathbf{G})$** | $4\pi \Delta^{\mathbf{q}} n(\mathbf{G}) / |\mathbf{q}+\mathbf{G}|^2$ for $|\mathbf{q}+\mathbf{G}|^2 > 10^{-24}$, else $0$; correctly retains $\mathbf{G}=0$ when $\mathbf{q}\ne 0$ | `response.rs:188-205,253-287` | Verified exact |
| **Analytic LDA $f_{\text{xc}}(n)$** | $0$ for $n \le 10^{-10}$; Slater $f_x = -(3/\pi)^{1/3} n^{1/3}/(3n)$; $f_c = \frac{r_s}{9n}(r_s\varepsilon_c'' - 2\varepsilon_c')$ for PZ81 (both branches $r_s \ge 1, < 1$) and PW92 ($A = 0.031091$, matching `spin::unpolarized_pw`/`xcx::LdaCPw` to $< 10^{-9}$) | `xc.rs:361-464` | Verified exact |
| **Ewald $C_{\text{ewald}}(\mathbf{q})$** | Real: $-Z_i Z_j \sum_L' H_{\alpha\beta}(\tau_i-\tau_j+L)e^{-i 2\pi q\cdot L}$ with $L = m + n_j - n_i = -R$ (unwrapped coords!); Recip: $\frac{4\pi}{\Omega} Z_i Z_j \sum_{q+G\ne 0} \frac{e^{-|q+G|^2/4\eta^2}}{|q+G|^2}(q+G)_\alpha(q+G)_\beta e^{+i(q+G)\cdot(\tau_i-\tau_j)}$; exact $\mathbf{q}=0$ diagonal ASR subtraction in both sums | `ewald.rs:939-1128` | Verified exact |
| **Electronic $C_{\text{elec,resp}}(\mathbf{q})$** | Raw Hellmann–Feynman: $\Omega\sum_G (\partial_{\kappa\alpha}^{\mathbf{q}} v_{\text{loc}}(G))^*\Delta_{\kappa'\beta}^{\mathbf{q}} n(G) + 4\sum_k w_k \sum_n \langle\partial_{\kappa\alpha}^{\mathbf{q}} V_{\text{NL}} c_{nk} | \Delta_{\kappa'\beta}^{\mathbf{q}}\tilde{c}_{nk'}\rangle$; phase matches Ewald $e^{+i(q+G)\cdot(\tau_\kappa-\tau_{\kappa'})}$ identically | `dynmat.rs:331-361` | Verified exact |
| **Shifted Sternheimer & PCG** | $A = H_{k'} + \alpha P_v^{(k')} - \varepsilon_{nk}I$, $\alpha = (E_c - E_{\min}) + \max(E_c - \varepsilon_{nk}, 0.5) > E_c - E_{\min}$ (strictly satisfies Lean coercivity & SPD hypotheses); 2-pass CGS conduction projection; fresh projected residual + gauge leakage audits | `sternheimer.rs:139-176,412-615` | Verified exact |

---

## 3. Defects Identified During Review & Verification of Fixes

All defects found during Phase A/B review were reported on the board (`#12`, `#19`, `#27`) and verified fixed in the final worktree and EC2 `dfpt-228-v6` run:

| # | Severity | Location | Defect Description | Resolution & Verification |
| --- | --- | --- | --- | --- |
| 1 | **Critical (Physics)** | `crates/dft-engine/src/dfpt/kmap.rs` (`build_kq_mapping:738` vs `response.rs:159`) | `build_kq_mapping` computed Umklapp `G_0` from **unwrapped** `q_frac` while `ResponseWorkspace` evaluated `dV_loc(q+G)` and `dV_H(q+G)` at **wrapped** `q_wrapped = wrap_fractional(q_frac)`. At `q = (0.5, 0, 0)` (`L`) or `(0.5, 0.5, 0)` (`X`), `G_0` was off by `(+1, 0, 0)`, shifting `dV_loc`/`dV_H` by a full reciprocal lattice vector `b_1` relative to `dV_NL` and `u_{nk}`. | Fixed in `kmap.rs:746-753` (wrap `q_frac -> q_wrapped` before `wrap_k_plus_q`) and `tests/phonon_dfpt.rs:614` (use `resp.q_wrapped[0]` in supercell phase reconstruction). Verified by Stage 2 `2x1x1` complex `dn_q` $O(\delta^2)$ ladder and Stage 4 diamond Si `L`/`X` matching QE to `0.002–0.004 cm^-1`. |
| 2 | **Critical (Physics)** | `crates/dft-engine/src/dfpt/kmap.rs` (`species_positions`) | Grouping atoms by `potentials` order when constructing `NonlocalOperator` permuted `op.atoms()` relative to input `atoms` for interleaved multi-species structures (e.g., `[A, B, A]`), misindexing `atom_index` in `apply_nonlocal_derivative` and `nonlocal_onsite_force_constants`. | Fixed via `per_atom_species` (one `Species` entry per input atom, matching `forces.rs:453-469`). Verified by Stage 3 test `stage3_interleaved_multispecies_unwrapped_and_ldapw_vs_fd` (`[Aa, Bb, Aa]`). |
| 3 | **Critical (Physics)** | `crates/dft-engine/src/dfpt/kmap.rs:209` vs `ewald.rs:972` | `kmap.rs` wrapped atomic fractional coordinates via `rem_euclid(1.0)` while `ewald::dynamical_matrix` preserved unwrapped coordinates. At `q != 0`, a lattice-vector wrap rotates off-diagonal C-type blocks by $e^{-i\mathbf{q}\cdot\mathbf{R}}$, breaking $1/q^2$ cancellation between $C_{\text{elec}}(q)$ and $C_{\text{ewald}}(q)$. | Unified on unwrapped `atom.fractional_position` across `kmap`, `dV_loc`, `dV_NL`, `local/nonlocal_onsite`, and `ewald_dynamical_matrix` (documented in `phonon-dfpt-spec.md` §1.2). Verified by Stage 3 test with `[-0.15, 1.12, 0.0]`. |
| 4 | **High (Compile)** | `crates/dft-physics/src/dfpt_terms.rs:790,865,915` | Test calls passed 2 arguments (`&mut dst`) to `FftGridSpec::scatter` and `FftGridSpec::gather`, which take 1 argument and return `Result<Array3/Vec, BasisError>`. | Fixed in `dfpt_terms.rs` (plus `E0689`/`E0596`, empty `<PP_DIJ>`, and 4th-order FD stencil upgrade). Verified 8/8 `dft-physics` DFPT tests pass with 0 clippy warnings. |
| 5 | **High (Compile)** | `crates/dft-engine/src/dfpt/mod.rs:70` | `#[derive(PartialEq)]` on `DfptSettings` failed because `refscf::profile::Profile` does not implement `PartialEq`. | Removed `PartialEq` from `DfptSettings` without touching `profile.rs`. Verified clean compile under default and `--no-default-features`. |
| 6 | **Medium (Alignment / Edge)** | `phonon-dfpt-spec.md:225` vs `xc.rs:406`; `kmap.rs:78-80`; `sternheimer.rs:588` | (a) Spec wrote PW92 `A = 0.0310907` (GGA-PBE value) whereas `xcx::FunctionalId::LdaCPw` / `spin::unpolarized_pw` uses `A = 0.031091` (confirmed from `spin_oracles.rs:48` and `xc::fxc_tests` `< 1e-9` rel). (b) `fractional_k_matches` used raw difference instead of modulo-1. (c) `solve_sternheimer_cg` pre-set `converged = true` on `rz_new == 0.0` before fresh residual check. | All three fixed cleanly (`spec.md` aligned to `0.031091`, modulo-1 `fractional_k_matches`, fresh `projected_residual <= eff_tol` sole truth in CG). |

---

## 4. Phase B — Scope Isolation & Fail-Closed Guard Audit

### 4.1 Worktree Isolation Verification (`git status --short` & `git diff --stat`)
- **Modified existing files (11 files, strictly additive module/CLI/schema wiring + `xc.rs`/`ewald.rs` extensions):**
  - `crates/dft-engine/src/lib.rs` (`+1`: `pub mod dfpt;`)
  - `crates/dft-physics/src/lib.rs` (`+1`: `pub mod dfpt_terms;`)
  - `crates/dft-physics/src/xc.rs` (`+231`: `XcFunctional`, `lda_pz_fxc`, `lda_pw_fxc`, `lda_fxc_on_grid`, `fxc_tests`)
  - `crates/dft-physics/src/ewald.rs` (`+472/-1`: `Atom` import, `dynamical_matrix`, `ewald_dynamical_matrix`, `dfpt_tests`)
  - `crates/dft-cli/src/config.rs` (`+1`: `phonon.validate_config(self, &cell)`)
  - `crates/dft-cli/src/phonon.rs` (opt-in `PhononMethod::Dfpt`, `q_grid`, `dfpt_*` keys, `execute_dfpt`, DFPT JSON/CSV writers; `finite_difference` path untouched)
  - `crates/dft-cli/src/schema.rs` (schema annotations for `phonon.method`, `phonon.q_grid`, `phonon.dfpt_*`)
  - `docs/cli.md` (Phase 1 `[phonon] method = "dfpt"` user documentation)
  - `docs/reference/input-keys.md` & `docs/reference/input-schema.json` (generated schema reference docs synced with `schema.rs`)
  - `formal/BaandiMath/BaandiMath.lean` (`+1`: `import BaandiMath.PhononDfpt`)
- **Zero edits** to `Cargo.toml`, `ownership.toml`, `README*.md`, `crates/dft-engine/src/phonon.rs` (`#210` FD defaults), `crates/dft-cli/tests/phonon_cli.rs`, `#21` SCF preconditioning files, or `#217` files.
- **Zero UPF files** in the worktree (`tests/reference/phonon_dfpt/` contains only `README.md`, `si_qe_phx_receipt.json` (`99 KB`), `si_baandi_fd_receipt.json` (`196 KB`), and `si_ladder_receipt.json` (`45 KB`), all with `"is_format_fixture": false` and full SHA-256 provenance).

### 4.2 Fail-Closed Phase 1 Scope Guards (`dfpt/mod.rs:239-396`, `kmap.rs:665,775`)
Verified explicit fail-closed rejections (`ScfError::InvalidInput` / `ScfError::NonFinite`) for every out-of-scope mode:
- Multi-rank MPI (`SharedComm::active().is_some_and(|c| c.size() > 1)`) — **Guarded**
- Metals / smearing / zero-gap (`odd electrons`, `bands < n_occ + 1`, `indirect_gap_ha <= min_insulating_gap_ha` across both `{k}` and `{k+q}`) — **Guarded**
- Spin polarization (`starting_magnetization.is_some()`) — **Guarded**
- USPP / PAW (`refscf::uspp::active(potentials)?`) — **Guarded**
- Nonlinear core correction NLCC (`potential.core_density().is_some()`) — **Guarded**
- Non-LDA XC (`!matches!(options.functional, Functional::LdaPz | Functional::LdaPw)`, plus `pw92_prefactor != Modified`) — **Guarded**
- DFT+$U$ (`options.hubbard.is_some()`) — **Guarded**
- PW+AO mixed basis (`options.mixed_basis.is_some()`) — **Guarded**
- Implicit solvation (`options.solvation.is_some()`) & QM/MM / CES embedding (`options.embedding.is_some()`) — **Guarded**
- Dual density grid (`options.dual_grid_active()`) & frozen-Miller strain reference (`options.strain_reference.is_some()`) — **Guarded**
- Crystal symmetry (`options.crystal_density_group`) & non-inversion-symmetric k-meshes (`!is_time_reversal_symmetric(k_points)`) — **Guarded**
- Polar nonanalytic LO–TO splitting: not exposed in Phase 1 `DfptSettings` or CLI (`q = 0` omits `G = 0` cleanly; explicitly documented in `results.json` `conventions.nonpolar_scope` and `docs/cli.md`).

---

## 5. Phase C — Formal Verification & Numerical Evidence Audit

### 5.1 Level 1 Formal Verification (Lean 4 + Mathlib)
Audited [`formal/BaandiMath/BaandiMath/PhononDfpt.lean`](../../formal/BaandiMath/BaandiMath/PhononDfpt.lean) (1,109 lines, 36 theorems across D1–D4) and [`docs/research/phonon-dfpt-formal-map.md`](phonon-dfpt-formal-map.md):
- **Substantive scope:** Proves projector Hermiticity/idempotence/unitary-gauge invariance/parallel-transport equivalence (D1), projected & shifted Sternheimer self-adjointness, $\Delta$-coercivity, whole-space SPD for $\alpha > E_v - E_{\min}$, and automatic parallel-transport gauge preservation (D2), Wigner $2n+1$ Hylleraas stationarity and quadratic error bounds (D3), and dynamical-matrix Hermiticity, $D(-\mathbf{q}) = \overline{D(\mathbf{q})}$ spectral invariance, and ASR 3D mass-weighted translational zero modes (D4).
- **Axiom & build receipt (`dev08`, `/scr/mino/dfpt-228-lean`):** `bash scripts/check_lean.sh` exited **`0`** on `leanprover/lean4:v4.36.0` (`[static-scan] OK`, zero `sorry`/`admit`/custom axioms, `axioms_checked=171`, strictly `{propext, Classical.choice, Quot.sound}`).
- **Honest formal-to-Rust boundary:** `phonon-dfpt-formal-map.md` links all 36 theorem names 1:1 to exact Rust sites and explicitly delineates floating-point `f64` rounding, finite ground-state eigenresidual commutator defect $\|[H, P_v]\| = O(\tau_{\text{eig}})$, FFT egg-box error, and self-consistent Hxc screening bridged by Stages 1–4.

### 5.2 Stages 1–3 Verification Gates (`dfpt-228-v6`, EC2 `taskset -c 0-3`)
All automated verification gates exited **`0`**:
- `cargo fmt --all -- --check`: **PASS** (0 diffs)
- `cargo clippy -p dft-physics -p dft-engine --all-targets -- -D warnings`: **PASS** (0 warnings)
- `cargo check -p dft-engine --no-default-features`: **PASS**
- `cargo test -p dft-physics --lib -- xc::fxc_tests ewald::dfpt_tests dfpt_terms::tests`: **8/8 PASS** (`0.24s`)
- `cargo test -p dft-engine --test phonon_dfpt -- --nocapture`: **7/7 PASS** (`1.34s`, 1 ignored) — dense `faer` Sternheimer oracle ($< 10^{-11}$, gauge $< 10^{-13}$), Stage 2 $\Gamma$ & nonzero-$\mathbf{q}$ $O(\delta^2)$ ladders (halving ratios in $[3.7, 4.3]$), Stage 3 synthetic FD equivalence at $\Gamma$ and $\mathbf{q}=(0.5,0,0)$, non-TRIM $\pm(0.25, 0.15, 0)$ conjugation ($< 10^{-8}$), and interleaved multi-species + unwrapped coords + `LdaPw`.
- `cargo test -p dft-engine --no-default-features --test phonon_dfpt`: **7/7 PASS** (`1.36s`)
- `cargo test -p dft-engine --test phonon_fd`: **11/11 PASS** (`0.39s`, `#210` non-regression)

### 5.3 Stage 4 Blind Diamond Si Comparison vs. Pre-Frozen Acceptance Gates
System: Primitive FCC diamond Si, $a = 10.26\ \text{Bohr}$, $m_{\text{Si}} = 28.085\ \text{amu}$, `Si.pz-vbc.UPF` (SHA-256 `e8d93375...5217`, NC LDA-PZ, no NLCC), `ecutwfc = 16.0 Ry` (`[20,20,20]` auto FFT grid; `[40,20,20]` for `2x1x1`), `kgrid = [2,2,2]` unshifted, `symmetry = off`. Pre-registered gates frozen blind in [`docs/validation/phonon-dfpt-acceptance.md`](../validation/phonon-dfpt-acceptance.md).

| Metric / Mode | BAANDI DFPT | QE 7.6 `ph.x` | BAANDI `#210` FD (`d=0.005`) | $\Delta$ vs. QE | $\Delta$ vs. FD | Frozen Gate | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ground-state $E_{\text{SCF}}$ (Ha) | `-7.8243195282` | `-7.8243220800` | `-7.8243195282` | `+2.55e-6 Ha` | `< 1e-10 Ha` | $\le 1\times 10^{-5}\ \text{Ha}$ | **PASS** |
| $\Gamma$ raw Hermiticity ($\text{Ha/Bohr}^2$) | `4.078e-12` | — | `1.70e-12` (asym) | — | — | $< 1\times 10^{-8}$ | **PASS** |
| $\Gamma$ raw ASR before ASR ($\text{Ha/Bohr}^2$) | `2.153e-5` | `2.20e-5` | `1.67e-5` | matches egg-box | matches egg-box | consistent finite grid | **PASS** |
| $\Gamma$ raw acoustic ($\text{cm}^{-1}$) | `4.500 (x3)` | `4.535..4.543` | `3.961..4.883` | `-0.04 cm^-1` | within `0.5` | $\le 0.5\ \text{cm}^{-1}$ | **PASS** |
| $\Gamma$ raw optical $T_{2g}$ ($\text{cm}^{-1}$) | `581.898 (x3)` | `581.898 (x3)` | — | **`0.000 cm^-1`** | — | $\le 2.0\ \text{cm}^{-1}$ | **PASS** |
| $\Gamma$ post-ASR acoustic ($\text{cm}^{-1}$) | `0.000 (x3)` | `0.000 (x3)` | `0.000 (x3)` | `0.000` | `0.000` | $\le 1\times 10^{-4}$ | **PASS** |
| $\Gamma$ post-ASR optical $T_{2g}$ ($\text{cm}^{-1}$) | `581.898 (x3)` | `581.880 (x3)` | `581.946 (x3)` | **`+0.018 cm^-1`**\* | **`-0.048 cm^-1`** | $\le 2.0$ (QE) / $\le 0.1$ (FD) | **PASS** |
| $L = (0.5,0,0)$ TA (2-fold **imaginary**) | `-59.950 (x2)` | `-59.948 (x2)` | `-59.816 (x2)` | **`-0.002 cm^-1`** | `-0.134 cm^-1` | $\le 2.0$ / $\le 0.5$ | **PASS** |
| $L = (0.5,0,0)$ LA (1-fold) | `355.262` | `355.264` | `355.614` | **`-0.002 cm^-1`** | `-0.352 cm^-1` | $\le 2.0$ / $\le 0.5$ | **PASS** |
| $L = (0.5,0,0)$ LO (1-fold) | `421.938` | `421.936` | `421.931` | **`+0.002 cm^-1`** | `+0.007 cm^-1` | $\le 2.0$ / $\le 0.5$ | **PASS** |
| $L = (0.5,0,0)$ TO (2-fold) | `470.515 (x2)` | `470.513 (x2)` | `470.555 (x2)` | **`+0.002 cm^-1`** | `-0.040 cm^-1` | $\le 2.0$ / $\le 0.5$ | **PASS** |
| $X = (0.5,0.5,0)$ TA (2-fold **imaginary**) | `-179.952 (x2)` | `-179.955 (x2)` | — | **`+0.003 cm^-1`** | — | $\le 2.0\ \text{cm}^{-1}$ | **PASS** |
| $X = (0.5,0.5,0)$ LA/LO (2-fold) | `356.049 (x2)` | `356.047 (x2)` | — | **`+0.002 cm^-1`** | — | $\le 2.0\ \text{cm}^{-1}$ | **PASS** |
| $X = (0.5,0.5,0)$ TO (2-fold) | `411.244 (x2)` | `411.240 / 411.242` | — | **`+0.004 cm^-1`** | — | $\le 2.0\ \text{cm}^{-1}$ | **PASS** |
| $\pm 0.5 L = \pm(0.25,0,0)$ TA/LA/LO/TO | `116.108, 278.834, 469.418, 533.442` | `116.107, 278.833, 469.417, 533.442` | — | **`\le 0.001 cm^-1`** | — | $\le 2.0\ \text{cm}^{-1}$ | **PASS** |
| $\pm(0.25,0,0)$ $q/-q$ conjugation | `1.610e-11` | `0.00e+00` | — | — | — | $< 1\times 10^{-8}$ | **PASS** |
| $\operatorname{Im} C_{0,3}(+0.25,0,0)$ ($\text{Ha/Bohr}^2$) | `+0.0249946341` | `+0.0249948050` | — | `-1.71e-7` (`6.8 ppm`) | — | exact C-type sign | **PASS** |
| Full `6x6` $\max\|C_{\text{DFPT}} - C_{\text{QE}}\|$ ($\text{Ha/Bohr}^2$) | `2.49e-7` ($\Gamma$), `1.03e-6` ($L$), `2.73e-6` ($X$), `4.14e-7` ($\pm\frac{1}{2}L$) | ref | — | $\le 2.73\times 10^{-6}$ | — | all 36 complex entries | **PASS** |
| Subspace overlap $\min\sigma_i(U_{\text{DFPT}}^\dagger U_{\text{ref}})$ | `>= 0.99999897` (17/17 QE) / `>= 0.99999999` (6/6 FD) | ref | ref | 17/17 PASS | 6/6 PASS | $\ge 0.9999$ | **PASS** |

\* **Analytic explanation of the $+0.018\ \text{cm}^{-1}$ $\Gamma$ post-ASR difference vs. QE:** Raw optical frequencies match QE to **`0.000 cm^-1`** (`581.898` vs `581.898`). For a symmetric 2-atom equal-mass cell ($C_{00}=C_{11}$, $C_{01}=C_{10}$), BAANDI's symmetric double-centering ASR (`phonon.rs:647-678`) subtracts $\frac{1}{2}(C_{00}+C_{01})$ equally from both $C_{00}$ and $C_{01}$, leaving the optical eigenvalue $\propto (C_{00}-C_{01})$ identically unchanged (`581.898`), whereas QE's `asr = 'simple'` absorbs the entire $2.20\times 10^{-5}\ \text{Ha/Bohr}^2$ egg-box sum into the diagonal $C_{00}$ alone, shifting the optical mode by $-0.018\ \text{cm}^{-1}$.

### 5.4 Stage 5 CLI Entry Point & End-to-End Verification Audit
Audited [`crates/dft-cli/src/phonon.rs`](../../crates/dft-cli/src/phonon.rs), [`crates/dft-cli/src/config.rs`](../../crates/dft-cli/src/config.rs), [`crates/dft-cli/src/schema.rs`](../../crates/dft-cli/src/schema.rs), [`crates/dft-cli/tests/phonon_dfpt_cli.rs`](../../crates/dft-cli/tests/phonon_dfpt_cli.rs), and [`docs/cli.md`](../cli.md):
- **Default preservation:** `[phonon] method` defaults strictly to `"finite_difference"` (`#210`); `phonon.q_grid` and all `phonon.dfpt_*` keys are rejected fail-closed under `"finite_difference"`, and existing `phonon_cli` integration tests (`3/3`) pass unmodified.
- **Fail-closed pre-SCF / zero-output enforcement:** `execute_dfpt` validates single-rank MPI, `validate_config` (supercell `[1,1,1]`, `symmetry = off`, no smearing/spin/non-LDA/original-PW92/dispersion/DFT+$U$/solvation/embedding/mixed-basis/dual-grid/`negative_density="abs"`/research-pseudo, TR-symmetric `k`-mesh), USPP/PAW, NLCC, `scf.verify == FixedPoint`, and `validate_dfpt_scope` **before** any SCF solve or `fs::create_dir_all(out)`. Uniform `[basis] kgrid` inputs expand via `config.basis.unreduced_kpoints()` so full TR-symmetric meshes work out of the box, and omitting `scf.standard_threshold_ha` automatically tightens ground-state SCF to `1e-12 Ry`.
- **Transparent raw + post-ASR outputs:** `results.json`, `dynamical_matrices.json`, `phonon_bands.csv`, and `phonon_gamma.csv` record raw Hermiticity, raw $\Gamma$ ASR residual, raw $\Gamma$ imaginary defect, $q/-q$ conjugation defect, worst Sternheimer/SCF/occupied-gauge residuals, and verbatim negative signed imaginary frequencies (`is_imaginary = true`). `build_dfpt_dynamical_matrices_json` reproduces `dynmat.rs:414-425`'s exact `apply_asr_detailed(&phi_real, result.settings.asr, true)` + `mass_weight_dynamical_matrix` pipeline at $\Gamma$ and emits `null` for single-$q$ ASR at non-$\Gamma$ points.
- **EC2 Stage 5 Verification Gates (`dfpt-228-v7-cli`, Rust 1.99.1, `taskset -c 0-3`):**
  - `cargo fmt --all -- --check`: **PASS**
  - `cargo clippy -p dft-cli --all-targets -- -D warnings`: **PASS** (0 warnings)
  - `cargo test -p dft-cli --test schema`: **11/11 PASS** (`0.00s`)
  - `cargo test -p dft-cli --test phonon_cli`: **3/3 PASS** (`1.12s`, `#210` FD non-regression)
  - `cargo test -p dft-cli --test phonon_dfpt_cli -- --nocapture`: **3/3 PASS** (`1.66s`, Gamma + non-Gamma `q_points`/`q_grid` vs `#210` FD, `baandi -i` parity, 17 fail-closed rejection cases with zero output files)
  - `cargo test -p dft-cli --lib phonon`: **1/1 PASS**
  - **Compiled `--release` `baandi phonon` real diamond Si run:** `baandi` SHA-256 `c27819d9...9f8f`, input `ce32858a...f1b6`, `Si.pz-vbc.UPF` `e8d93375...5217`, `exit_code = 0`, wall `22.32 s`, `max_occ_leak = 2.055e-16`; reproduced all 5 $q$-points (`Gamma`, `L`, `X`, `±0.5*L`), raw diagnostics, full `6x6` complex `C(q)` matrices, and 17/17 QE + 6/6 FD degenerate subspace overlaps recorded in [`docs/validation/phonon-dfpt-acceptance.md`](../validation/phonon-dfpt-acceptance.md) §4.

### 5.5 Pre-Merge-Readiness Verification Audit (Pinned Candidate `d0750fa5`)
Audited all three pre-merge-readiness gates executed on the exact pinned candidate commit `d0750fa55417e6e4b1a8eec61b7b56684d73450a` (confirmed via `git rev-parse HEAD` and `git status --short`: zero Rust/Cargo edits since `d0750fa5`):

1. **Part 1 — Matched `20 Ry` Raw `D(q)`/`C(q)` Audit & Single-Variable Cutoff / $k$-Mesh Refinement Ladders (`#52`):**
   Audited [`tests/reference/phonon_dfpt/si_ladder_receipt.json`](../../tests/reference/phonon_dfpt/si_ladder_receipt.json), [`tests/reference/phonon_dfpt/README.md`](../../tests/reference/phonon_dfpt/README.md), and [`docs/validation/phonon-dfpt-acceptance.md`](../validation/phonon-dfpt-acceptance.md) §5 (pre-registered §§1–4 untouched verbatim):
   - **Parameter & binary lock:** Identical `d0750fa5` `--release` `baandi` (`c27819d9...9f8f`, EC2 `taskset -c 0-1`) vs black-box QE 7.6 `pw.x`/`ph.x`/`dynmat.x` (`dev08`, serial 1-rank, `tr2_ph = 1e-16`), fixed `Si.pz-vbc.UPF` (`e8d93375...5217`), `a = 10.26 Bohr`, `m_Si = 28.085 amu`, `lda-pz`, `symmetry = off`, and matched FFT grids (`[20]^3` at `16 Ry`, `[24]^3` at `20 Ry`, explicit alias-free `[27]^3` at `30 Ry`).
   - **Raw/pre-ASR matrix-level parity (20 `(ecut, kgrid, q)` points, 120 modes, 720 complex entries, 68 multiplets):**
     - `20 Ry, [24]^3, k=[2,2,2]`: `max |C_B - C_Q|` = `2.98e-7` ($\Gamma$), `1.17e-6` ($L$), `2.75e-6` ($X$), `1.05e-6` ($\pm\frac{1}{2}L$) `Ha/Bohr^2`; `max |D_B - D_Q|` = `5.82e-12`, `2.28e-11`, `5.38e-11`, `2.05e-11` `a.u.^-2` (independently verified consistent with $m_{\text{Si}} = 51195.823\,m_e$); raw Hermiticity $\le 2.93 \times 10^{-10}$; raw $\Gamma$ ASR `1.597e-5` vs QE `1.628e-5`; `q/-q = 2.33e-10`; non-$\Gamma$ `max |dnu| = 0.0046 cm^-1`; `min_ov = 0.99999929`.
     - `30 Ry, [27]^3, k=[2,2,2]`: `max |C_B - C_Q| <= 4.52e-6 Ha/Bohr^2`, `max |D_B - D_Q| <= 8.83e-11 a.u.^-2`, raw Hermiticity $\le 1.72 \times 10^{-10}$, `q/-q = 9.87e-12`, non-$\Gamma$ `max |dnu| = 0.0081 cm^-1`, `min_ov = 0.99999954`.
     - `20 Ry, [24]^3, k=[4,4,4]` (64 $k$-points): `max |C_B - C_Q|` = `2.69e-7` ($\Gamma$), `7.51e-7` ($L$), `1.02e-6` ($X$), `4.30e-7` ($\pm\frac{1}{2}L$) `Ha/Bohr^2`; `max |D_B - D_Q| <= 1.99e-11 a.u.^-2`; `q/-q = 3.86e-11`; non-$\Gamma$ `max |dnu| = 0.0038 cm^-1`; `min_ov = 0.99999942`; complex `C[0][3](±0.25,0,0)` matches QE to `4e-7 Ha/Bohr^2` in both real and imaginary parts (`-0.10253338 ± 0.03118268i` vs QE `-0.10253324 ± 0.03118308i`).
   - **Empirical diagnosis of `2x2x2` imaginary modes:** Cutoff refinement alone (`16 -> 20 -> 30 Ry` at fixed `k=[2,2,2]`) reduces the raw $\Gamma$ egg-box ASR monotonically (`2.154e-5 -> 1.597e-5 -> 7.840e-6 Ha/Bohr^2`, matching QE `2.199e-5 -> 1.628e-5 -> 7.855e-6`) while keeping $L$/$X$ TA imaginary (`-59.95 -> -72.73 -> -69.59` and `-179.95 -> -189.41 -> -185.80 cm^-1`) in both codes. Refining only the $k$-mesh (`k=[2,2,2] -> [4,4,4]` at fixed `20 Ry`) eliminates **all** imaginary modes at $L$ (`+104.252` vs QE `+104.253 cm^-1`) and $X$ (`+138.003` vs QE `+138.002 cm^-1`), proving empirically that the coarse `2x2x2` imaginary TA doublets are strictly a Brillouin-zone sampling artifact.

2. **Part 2A — Full Repository CI-Equivalent Gate (`scripts/check.sh full` + 4 Python CI Suites on `d0750fa5`, `#53`):**
   - Staged cleanly via `git archive d0750fa5` on EC2 (`~/baandi-validation/work/dfpt-228-v8-ci`, log `logs/ci-d0750fa5.log`, Rust `1.99.1`, Python `3.9.25`).
   - `scripts/check.sh full`: `PASS build`, `PASS fmt`, `PASS clippy`, `PASS production-check`, `PASS production-clippy` (`41 s`); workspace test suite passed `206/207` binaries (`1645/1646` tests, `284` ignored) under the 56-character `BAANDI_TEST_TMP`.
   - **Independent verification of sole `SUN_LEN` test failure:** Inspected [`crates/dft-cli/tests/reference_runtime.rs`](../../crates/dft-cli/tests/reference_runtime.rs#L385-L405) — the test binds a Unix domain socket under `<BAANDI_TEST_TMP>/.../agent/`, so a 56-character `BAANDI_TEST_TMP` exceeds Linux's 108-byte `sun_path` (`SUN_LEN`) limit (unrelated to DFPT). Direct re-run with short `BAANDI_TEST_TMP=/tmp/bci` (matching GitHub Actions `${{ runner.temp }}/baandi-tests`) passed **`6/6` (`0.15 s`, `exit_code = 0`)** — combined workspace coverage **`207/207` binaries, `1646/1646` tests PASS, `0` code failures**.
   - All 4 CI Python regressions from `.github/workflows/baandi-pr-checks.yml` exited **`0`**: `test_qmmm_oracles.py` (`5/5`), `check_readme_translations.py` (`ko/ja/zh/es/pt: ok`), `test_readme_translations.py` (`7/7`), `test_readme_figures.py ReadmeEvidence` (`12/12`).

3. **Part 2B — Fresh Lean 4 Audit on Pinned Commit `d0750fa5` (`#51`):**
   - Exported exact `d0750fa5` via `git archive` to fresh `/scr/mino/dfpt-228-lean-d0750fa5` on `dev08` (`PhononDfpt.lean` SHA-256 `97bb8419...6d44`); `bash scripts/check_lean.sh` exited **`0`** (`LEAN_CHECK_PASS toolchain=leanprover/lean4:v4.36.0 axioms_checked=171`, `36/36` `BaandiMath.PhononDfpt.*` theorems audited strictly within `{propext, Classical.choice, Quot.sound}`).

---

## 6. Non-Blocking Observations & Phase 2 Roadmap

1. **Previously noted Stage 4/5 items — ALL RESOLVED:**
   - Explicit Stage 4/5 degenerate-mode subspace overlaps (`>= 0.9999`) and full `6x6` complex `C(q)` matrix diffs verified directly from the Stage 5 `--release` CLI outputs (`17/17` QE multiplets `>= 0.99999897`, `6/6` FD multiplets `>= 0.99999999`, `max |C_DFPT - C_QE| <= 2.73e-6 Ha/Bohr^2`).
   - Stage 5 CLI fail-closed boundaries implemented and verified by `phonon_dfpt_cli` (17 rejection cases, zero output files created).
   - EC2 hostname typo in `docs/validation/phonon-dfpt-acceptance.md:165` corrected to `ip-172-31-11-202`.
2. **Two minor non-blocking CLI polish observations (non-safety, no physics impact):**
   - `crates/dft-cli/src/phonon.rs` checks `scf.verify == "off"` inside `execute_dfpt` (lines `761–766`, before SCF and before creating any output directory) rather than inside `validate_dfpt_config_scope` (used by parse-only `baandi validate`). Moving or mirroring that check in `validate_dfpt_config_scope` would make `baandi validate` reject `scf.verify = "off"` identically to `baandi phonon`.
   - `docs/cli.md:153-156` lists "metallic/zero-gap systems" under the "before any SCF run" rejection list; strictly speaking, finite-temperature smearing is rejected before SCF whereas fixed-occupation zero-gap systems are detected immediately after ground-state SCF (still before any DFPT solve and with zero output files created).
3. **Phase 2 roadmap items (explicitly out of Phase 1 scope):** Nonlinear core corrections (NLCC $\partial n_{\text{core}}$, $\partial^2 n_{\text{core}}$), GGA/PBE $f_{\text{xc}}$, polar nonanalytic LO–TO ($Z^*$, $\varepsilon^\infty$), crystal symmetry reduction of `q`-stars/irreps, metallic smearing, spin, USPP/PAW, and MPI parallelization.
