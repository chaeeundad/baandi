# Independent Cross-Lane Review: NEGF Phase 2a (`#222`)

- **Reviewer:** `transport-reviewer` (Independent Cross-Lane Numerical, Mathematical & Code Reviewer)
- **Date:** 2026-12-12
- **Worktree / Branch Audited:** `/Volumes/990-2TB/Develop/baandi-negf-p2-222` (`feat/negf-phase2-222`, based on `origin/main` `0d9c45d9610a4d8b07726f5cfb0072ccea50fd73`)
- **Scope:** Phase A (frozen conventions, holdouts, P2b design), Phase B (Rust implementation, CLI/I/O boundary, Lean 4 formal verification), Phase C (EC2 numerical dev + frozen holdout + Fixture E receipts, Amendments 1 & 2, publication hygiene)
- **Overall Verdict:** **PASS (`[p2a-approved]`, zero blocking defects)**

---

## 1. Phase A Audit: Conventions, Algebra, Holdouts & P2b Design (Pre-Run)

Audited [`docs/research/negf-phase2-design.md`](negf-phase2-design.md) and [`docs/decisions/0072-negf-phase2-principal-layer-transport.md`](../decisions/0072-negf-phase2-principal-layer-transport.md) (ADR 0072) **before** inspecting any Phase 2 solver outputs:

| Requirement | Audit Result | Notes |
| --- | :---: | --- |
| Single application of `1/g(R)` | **PASS** | Raw $H(\mathbf{R})$ and $g(\mathbf{R})$ stored separately; `1/g(R)` applied strictly once in transverse folding (`fold_transverse`) and direct 3D Fourier (`bloch_hamiltonian`). Never pre-divided in `*_hr.dat` parser or `from_subspace_real_space`. |
| Bloch Fourier phase sign vs ADR 0059/0060 & Phase 1 | **PASS** | $H_{\text{direct}}(\mathbf{k}) = \sum_{\mathbf{R}} g(\mathbf{R})^{-1} e^{+i 2\pi \mathbf{k}\cdot\mathbf{R}} H(\mathbf{R})$ matches `crates/dft-response/src/subspace.rs:508-518` 1:1; $H_{01} = \langle P | H | P + 1 \rangle$ matches Phase 1 `Lead::h01` and velocity operator $i(l H_{01} - l^* H_{01}^\dagger)$ in `two_terminal.rs:455`. |
| Energy unit boundaries | **PASS** | `dft-negf` remains unit-agnostic internally (`Hartree` a.u. from BAANDI); `dft-cli` performs all `eV <-> Ha` conversions via `dft_units` (`HARTREE_IN_EV = 27.211386245988`). |
| Fail-closed input validation | **PASS** | Rejects `num_wann == 0`, empty blocks, duplicate `R`, `i32::MIN` negation overflow, `g(R) == 0`, missing `-R`, `g(R) != g(-R)`, non-finite entries, shape mismatches, and scale-invariant `H(R) != H(-R)^H`. |
| Exact `n_PL` packing & opt-in fail-closed truncation | **PASS** | Exact default $n_{\text{PL}} = \max(1, \max \{|R_t| : \|H(\mathbf{R})\|_F > 0\})$ with zero dropped terms. Opt-in `PackingPolicy::Truncated` reports dropped Frobenius norm and Weyl spectral-norm sum $\sum_{|R_t| > n_{\text{PL}}} \|H_{1\text{D}}(R_t)\|_2$, fails closed above `max_dropped_norm`, and explicitly documents that dropped-hopping norm bounds band error (Weyl) and does **not** bound transmission error. |
| Owner-mandated `t_1 = 1/2, t_2 = 1` scalar chain algebra | **PASS** | Independently verified $E(\kappa) = \cos\kappa + 2\cos 2\kappa = 4\cos^2\kappa + \cos\kappa - 2$, global bounds $[-33/16, 3]$, $E = 0$ roots $\cos\kappa = (-1 \pm \sqrt{33})/8$, two distinct right-moving ($v > 0$) roots in $(-\pi, \pi]$ despite 1 unfolded band label, exact $n_{\text{PL}} = 2$ blocks $H_{00} = \begin{pmatrix}0 & 1/2\\1/2 & 0\end{pmatrix}, H_{01} = \begin{pmatrix}1 & 0\\1/2 & 1\end{pmatrix}$, and folded branches $2\cos(2\kappa) \pm \cos\kappa = E(\kappa), E(\kappa+\pi)$. |
| Pre-run Fixture C/D review catch (resolved before solver runs) | **PASS** | Reviewer caught that literal geometric carbon NNN in a $2W$-atom AGNR cell ($3 a_{CC}$ period) has $|\Delta x| \le \frac{3}{2}a_{CC} \implies |R_0| = 1$ ($n_{\text{PL}} = 1$) and shifts $W = 7$ valence edge to $-0.044\text{ eV}$ near $E = 0$. Resolved pre-run (`#68`) via explicit longitudinal $R_0 = \pm 2$ term $H_{\text{long}}(\pm 2) = t_{\text{long}} I_{2W}$ ($t_{\text{long}} = -0.05\text{ eV}$). Also noted high-symmetry $\mathbf{k}_\perp$ degeneracies in Fixture C (`open_channels = None` per Phase 1 Amendment 7). |
| P2b separate-supercell design (`negf-phase2-design.md` §7) | **PASS** | Freezes single global $\mathbf{k}_\perp$-independent scalar alignment $\Delta E_X$, outer-layer verification on **both** $H_{00}$ (`delta_00`) and $H_{01}$ (`delta_01`, requiring $N_{\text{buf}, X} \ge 2$) plus wrap-around (`delta_wrap`), explicit statement that identical trial orbitals do not prove bases match, mandatory pristine-supercell zero-reflection gate, and 5 fail-closed negative controls (including single-layer phase twist caught exclusively by `delta_01`). |

---

## 2. Phase B Audit: Code, ADR 0017 Boundaries & Lean 4 Formal Verification

### 2.1 Code Review & Resolution of All 3 Reviewer-Identified Defects (`#71`)

All 3 defects caught during static review of `crates/dft-negf/src/principal_layer.rs` and `crates/dft-cli/src/negf.rs` were fixed and independently verified in the final tree:
1. **`TransverseMesh` validation inside `bulk_transmission` (`principal_layer.rs:1391`):** Added `TransverseMesh::validate()` enforcing non-empty, finite coordinates, strictly positive weights, and `|sum w - 1| <= 1e-12`, called up front in `bulk_transmission` so mutated/struct-literal meshes cannot bypass ADR 0072 §2.7.
2. **Scale-invariant Hermiticity in folding & Bloch evaluators (`principal_layer.rs:391-404, 457-470, 528-550`):** Replaced inconsistent `.max(1.0)` / `||hk||_F.max(1.0)` denominators with `source_scale = summary.max_block_frobenius` (fallback `1.0`) and summation-weight bounds (`sum_inv_g`, `sum_weight`, `shell_weight`), avoiding both spurious failures when $H(k)$ cancels near zero and weakened checks at small energy scales.
3. **Frozen `seedname_htB.dat` precision & contiguous `*_hr.dat` binding (`negf.rs:191-235, 334-340`, `negf_phase2.rs:417`):** Upgraded `write_htb_block` from `{val:>16.8}` to `{val:>20.12}` (valid list-directed Fortran `htB.dat`) and tightened `negf_phase2.rs` to assert the frozen `<= 1e-10 eV` round-trip gate directly (measured `2.776e-17 eV`). Added contiguous-`R` validation in `parse_hr_dat` so interleaved/corrupted rows cannot mis-bind `degeneracies[irpt]`.

### 2.2 Architecture & Crate Hygiene (ADR 0017)

- **`crates/dft-negf`:** `grep` audit confirms zero `std::fs`, zero `std::io`, zero `serde`, zero `log::`, zero `println!`/`eprintln!` anywhere in `crates/dft-negf/src/`. Phase 1 `greens.rs` and `two_terminal.rs` have **zero diff** vs `0d9c45d9`. `deps = []` preserved in `ownership.toml`.
- **`crates/dft-cli`:** Added workspace-only dependency `dft-negf = { path = "../dft-negf" }` (zero new external crates, zero root `Cargo.toml` or `README*.md` diffs). `parse_hr_dat` column-major `(m-1, n-1)` layout verified 1:1 against `crates/dft-cli/src/subspace.rs::format_hr_dat_from_real_space`. Real-only `format_htb_dat` fails closed on non-real complex principal-layer blocks (AGENTS.md output formats policy).

### 2.3 Level-1 Lean 4 Formal Verification (`NegfPrincipalLayer.lean`)

Audited all 971 lines of [`formal/BaandiMath/BaandiMath/NegfPrincipalLayer.lean`](../../formal/BaandiMath/BaandiMath/NegfPrincipalLayer.lean) and [`docs/research/negf-phase2-formal-map.md`](negf-phase2-formal-map.md):
- **19 theorems across P1–P4:** transverse-folded & principal-layer Hermiticity + zero $|s| \ge 2$ coupling (P1), full two-sided unitarity `Uᴴ U = I` / `U Uᴴ = I` + single `1/g(R)` 3D-to-1D factorization + exact unitary Bloch-folding block-diagonalization + norm-preserving eigenpair lifting (P2), normalized/uniform $\mathbf{k}_\perp$-averaging bounds & constant channel preservation (P3), and exact `t_1 = 1/2, t_2 = 1` dispersion bounds, derivative, and two distinct right-moving roots at $E = 0$ (P4).
- **`dev08` machine-checked receipt:** `LEAN_CHECK_PASS toolchain=leanprover/lean4:v4.36.0 project=/scr/mino/negf-p2-lean/formal/BaandiMath axioms_checked=190 exit_code=0` — `{propext, Classical.choice, Quot.sound}` only, zero `sorry`, zero `admit`, zero custom axioms.

---

## 3. Phase C Audit: Pre-Holdout Amendments, EC2 Results & Holdouts

### 3.1 Independent Audit of Amendments 1 & 2 (`negf-phase2-design.md` §8)

Both amendments were derived from first principles before holdout sign-off, leave frozen transmission (`|T - N_ch| <= 1e-6`), folded-band (`<= 1e-10`), and default `eta = 1e-9` gates strictly unchanged, and are documented transparently with exact before/after numbers:
1. **Amendment 1 (broken-TRS finite-$\eta$ reciprocity):** In a broken-TRS system ($|v_+| \neq |v_-|$), uniform absorptive broadening $+i\eta$ across an $L = n_{\text{PL}}$ device yields exact analytic attenuation difference $|T_{LR} - T_{RL}| = 2 n_{\text{PL}} |1/|v_+| - 1/|v_-|| \eta$. On B1 ($E = -1.2$), analytic $4 |1/0.628755 - 1/0.960558| = 2.197527$ matches EC2 across $\eta \in [10^{-10}, 10^{-6}]$ to 6 digits (`2.197515..2.197535`). TRS-preserving systems stay gated at `<= 1e-9`; broken-TRS systems gate `<= 1e-6` plus explicit $O(\eta)$ convergence (and exact lead-swap identity $|T_{LR}(\mathbf{R}) - T_{RL}(-\mathbf{R})| \le 10^{-11}$, measured $\le 7.105 \times 10^{-15}$).
2. **Amendment 2 (singular-$H_{01}$ chiral band-center decimation):** On bipartite chiral-symmetric $t_{\text{long}} = 0$ AGNR ($W = 4, 5, 8$), singular $H_{01}$ triggers Phase 1 `Auto` fallback to Lopez Sancho–Rubio decimation, which reproduces Phase 1 Amendment 1's exact $E = 0$ band-center instability (`SolveFailed` at $\eta = 10^{-9}$ and `2.689e-6 > 1e-8` Dyson residual at $\eta = 2 \times 10^{-8}$). Retaining fail-closed `SolveFailed` at exact $E = 0$ and gating the Dirac/gap plateau at $E = +0.001\text{ Ha}$ ($\approx 27\text{ meV}$) at **default $\eta = 10^{-9}\text{ Ha}$** preserves all frozen tolerances without relaxation (while invertible-$H_{01}$ $t_{\text{long}} = -0.05\text{ eV}$ still passes at exact $E = 0.0\text{ Ha}, \eta = 10^{-9}\text{ Ha}$).

### 3.2 Final EC2 Verification Receipt (`negf-p2-v8`, `rustc 1.99.1`)

Verified against [`docs/validation/negf-phase2-p2a.md`](../validation/negf-phase2-p2a.md) (`FMT=0 CHECK=0 CLIPPY=0 DEV=0 CLI=0 HOLDOUT=0 NODEF=0`):
- **Phase 1 preservation:** 22/22 `dft-negf` Phase 1 tests pass (including Kwant 1.5.0 and TBtrans SIESTA 5.4.2 reference tests), plus `cargo test -p dft-negf --no-default-features` (32/32).
- **Folded-band parity (gate `<= 1e-10` in-memory, `<= 1e-7 Ha` `hr.dat`):** Fixture A `1.221e-15`, B1 `1.110e-15`, B2 `2.665e-15`, C `4.996e-16 Ha`, D `<= 6.384e-16 Ha`, Fixture E in-memory `2.220e-16 Ha` (vs both `dft-negf` direct Fourier and `subspace::interpolate_eigenvalues`), Fixture E `subspace_hr.dat` `1.110e-16 Ha`, `htB.dat` round-trip `2.776e-17 eV` (gate `<= 1e-10 eV`).
- **Owner-mandated scalar chain `T(0) -> 2`:** monotonic $\eta$-convergence `2.159e-4 -> 2.160e-6 -> 2.160e-9` (`T(0) = 1.999999997840` at $\eta = 10^{-9}$), certified 2 positive-velocity roots despite 1 band label, matches independent $\eta = 0$ wave-matching `smatrix` on both pristine and scattered devices, and explicit truncation controls pass.
- **Frozen Holdouts (4/4 PASS):** Holdout A (`5.113e-9`), Holdout B (6/6 certified, exact lead-swap `<= 7.105e-15`, broken-TRS `<= 1.070e-8`; transparent note on updating the Holdout B test assertion to match Amendment 1 without touching library code), Holdout C (`6x6`, cubic axis-permutation invariance `4.441e-16`), Holdout D ($W = 7, 8$, parity `<= 8.882e-16 Ha`).
- **Publication & oracle hygiene:** Zero UPF files committed, zero QE source, `git diff --check` clean, and `kwant`/`tbtrans`/`pwcond.x`/`wannier90.x` honestly reported as `not_installed` on EC2.

---

## 4. Final Sign-Off

**Lane A NEGF Phase 2a (`#222`) is APPROVED (`[p2a-approved]`)** for commit and Draft PR publication, and ready to serve as the verified base for stacked Stage P2b.
