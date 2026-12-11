# Independent Numerical, Mathematical & Reconciliation Review: Bulk Boltzmann Transport `#185`

- **Reviewer:** `transport-reviewer` (Independent Cross-Lane Numerical, Mathematical & Code Reviewer)
- **Date:** 2026-12-12
- **Worktree / Branch / Commit Audited:** `/Volumes/990-2TB/Develop/baandi-boltz-185` (`feat/transport-crta-t1-main-sync`, commit `ac921885acd6078320af66ab56966cd2cb0bcfb5`)
- **Parents:** Parent 1 `f6284d92669fb7662d5809ecb3607e081f9f39bc` (Draft `#185`), Parent 2 `0d9c45d9610a4d8b07726f5cfb0072ccea50fd73` (`origin/main`)
- **Overall Verdict (T1 `#185` Reconciliation, Preservation & Bernstein Numerical Audit):** **PASS (zero blocking defects)**

---

## 1. Rebase, Fast-Forward Topology & Preservation Audit (`ac921885`)

| Check | Result | Evidence |
| --- | :---: | --- |
| Fast-forward compatibility onto Draft `#185` | **PASS** | Merge commit `ac921885` has first parent `f6284d92` (`origin/feat/transport-crta-t1`) and second parent `0d9c45d9` (`origin/main`); `git push origin HEAD:feat/transport-crta-t1` is a pure fast-forward. |
| Working tree & conflict hygiene | **PASS** | Clean working tree, `git diff --check 0d9c45d9..ac921885` clean, zero conflict markers, `Agent-Author: boltz-reconcile (Antigravity Gemini swarm worker)` trailer only (no `Signed-off-by`), zero committed UPFs, zero diff on `Cargo.toml`, `ownership.toml`, `README*.md`. |
| Preservation of merged `main` (`#231`, `#223`, `#217`, `#226`) | **PASS** | Zero diff vs `0d9c45d9` on `crates/dft-engine/src/dfpt/`, `crates/dft-cli/src/phonon.rs`, `crates/dft-negf/`, `crates/dft-physics/src/uspp/symmetry.rs`, and `crates/dft-engine/tests/paw_scf.rs`; `main.rs` preserves `--timings` (`#217`); `dft-engine/src/lib.rs` preserves `pub mod dfpt;` (`#231`). |
| Preservation of Draft `#185` (`f6284d92`) | **PASS** | Zero diff vs `f6284d92` on `crates/dft-response/src/transport.rs`, `crates/dft-engine/src/transport.rs`, and `crates/dft-cli/src/bands.rs`; only the 1-line ADR doc comment update (`0071 -> 0073`) in `crates/dft-cli/src/transport.rs`. |
| ADR collision resolution (`0071 -> 0073`) | **PASS** | `#231`'s `docs/decisions/0071-phonon-dfpt-linear-response.md` preserved; `#185`'s ADR cleanly renamed to `docs/decisions/0073-transport-crta-t1.md` (leaving `0072` reserved for NEGF Phase 2). `git grep` confirms zero stale `0071-transport` references across `docs/`, `crates/`, and `formal/`. |
| Regenerated input schema & docs | **PASS** | `docs/reference/input-schema.json` and `docs/reference/input-keys.md` regenerated via compiled `baandi schema` on EC2; verified to contain both `#231` (`phonon.dfpt_scf_tol`, etc.) and `#185` (`transport.quadrature`, etc.) linked to `docs/decisions/0073-transport-crta-t1.md`. |
| Lean 4 combined module audit (`dev08`) | **PASS** | `formal/BaandiMath/BaandiMath.lean` imports both `BaandiMath.PhononDfpt` and `BaandiMath.Transport`. Verified on `dev08`: `LEAN_CHECK_PASS toolchain=leanprover/lean4:v4.36.0 project=/scr/mino/boltz-185-lean.SCxogk/formal/BaandiMath axioms_checked=183 exit_code=0` (11 `.lean` files, `{propext, Classical.choice, Quot.sound}` only, zero `sorry`/`admit`/custom axioms). |
| Full EC2 Linux regression suite (`rustc 1.99.1`) | **PASS** | `boltz-185-v1` (`logs/reconcile_v1.log`): `cargo fmt --check`, default & `--no-default-features` `clippy -D warnings`, `dft-units` (3/3), `dft-numerics` (59/59), `dft-response` (`transport` 15/15, `hermite_cert_counterexamples` 9/9, `hermite_top_headroom_counterexamples` 8/8), `dft-engine` (`transport` 1/1, `phonon_dfpt` 7/7, `phonon_fd` 12/12), `dft-cli` (`transport_t1` 7/7, `schema` 11/11, `phonon_cli` 6/6, `phonon_dfpt_cli` 3/3, `reference_runtime` 6/6), `dft-negf` (22/22), and all 4 CI Python regressions (`test_qmmm_oracles`, `check_readme_translations`, `test_readme_translations`, `test_readme_figures`) passed with exit `0`. |

---

## 2. First-Principles Numerical Audit of `f6284d92` Bernstein Certificates

Independently audited `TricubicHermiteGrid::{certify_band_crossings_with_budget, certify_top_band_headroom_with_budget, certify_deep_gap_or_find_activity}` and all helper routines in `crates/dft-response/src/transport.rs` (IEEE-754 binary64 unit roundoff $u = 2^{-53}$, `f64::MIN_POSITIVE` $= 2^{-1022} = 2^{52}\eta_{\text{sub}}$):

### 2.1 Floating-Point Rounding Margins

| Routine / Bound | Exact Worst-Case Derivation | Code Bound | Verdict |
| --- | --- | --- | :---: |
| `hermite_to_bernstein_3d` | Exact 1D basis conversion $[f_0, f_0 + d_0/3, f_1 - d_1/3, f_1]$ has $\|T_1\|_\infty = 4/3$ and 1D rounding $\le \frac{5}{3} u M$. Tensor application across 3 axes yields propagated + local rounding $\le \frac{80}{9} u M \approx 8.89 u M$ (+ $O(10)\eta_{\text{sub}}$). | `32.0 * u * max_c + f64::MIN_POSITIVE` | **PASS** (>3.5x margin) |
| `gap_bernstein_3d` | Forming `c_gap = c_hi - c_lo` adds $\le u(M_{\text{lo}} + M_{\text{hi}})$, amplified by $\|T_3\|_\infty = (4/3)^3 = 64/27 \approx 2.37$, plus conversion error $\frac{80}{9} u (M_{\text{lo}} + M_{\text{hi}})$, total $\frac{304}{27} u (M_{\text{lo}} + M_{\text{hi}}) \approx 11.26 u (M_{\text{lo}} + M_{\text{hi}})$. | `64.0 * u * (max_c_lo + max_c_hi) + f64::MIN_POSITIVE` | **PASS** (>5.6x margin) |
| `de_casteljau_mid_1d` | Multiplication by `0.5` is exact in normal binary64 (`0.5 * a + 0.5 * b` avoids overflow); 3 averaging stages accumulate $\le 3 u M_k$ (+ $6\eta_{\text{sub}}$). Any addition-absorption rounding of `bx.err + 4u M_k` over `max_depth = 30` is $O(u^2 M_0) \ll 23 u M_0$ initial slack. | `bx.err + 4.0 * u * max_abs + f64::MIN_POSITIVE` | **PASS** |
| `eval_cell_local_energy` | For $t \in [0, 1]$, $\sum_{k=0}^3 |H_k(t)| = 1 + t(1-t) \le 1.25$, basis rounding $\sum |\delta H_k| \le 34 u$, nested 3D contraction error $\le 182.8 u M$. | `256.0 * u * max_c + f64::MIN_POSITIVE` | **PASS** |
| Gap exclusion `d_min - err_gap > tol_upper` | By Sterbenz's lemma near cancellation and $(1+u)$ relative bound away from cancellation, `fl(d_min - err_gap) > tol + 4u|tol| + MIN_POSITIVE` guarantees exact `d_min - err_gap > tol` even when `tol == 0.0`. | `tol_upper = tol + 4u|tol| + MIN_POSITIVE` | **PASS** |
| `thermal_activity_lower_bound` | $A(a) = (1+a^2)\operatorname{sech}^2(a/2)$ is strictly quasiconcave on $[0, \infty)$ (unique maximum at $a^* \approx 2.18535$), so $\min_{[a_{\text{lo}}, a_{\text{hi}}]} A = \min(A(a_{\text{lo}}), A(a_{\text{hi}}))$; outward `de_lo`/`de_hi` and `(1 ± 8u)` / `(1 - 16u)` margins bound all operations soundly. | `eval_a(a_lo).min(eval_a(a_hi)) * (1 - 16u) - MIN_POSITIVE` | **PASS** |
| `thermal_activity_upper_bound` | Envelope $E(s) = 4(1+s^2)e^{-s} \ge A(s)$ satisfies $E'(s) = -4(s-1)^2 e^{-s} \le 0$ globally on $[0, \infty)$; outward interval padding `lo`, `hi`, `dist_ha`, `s_lo` and `s_lo > 701.0` cutoff strictly guarantee `fl(|e - mu|/kBT) > 700.0` where `thermal_activity` and `minus_df_de_au` vanish. | `4*(1+s_lo^2)*exp(-s_lo)*(1+16u) + MIN_POSITIVE` | **PASS** |

### 2.2 Edge Cases, Inter-Sample Crossings & Subtle Guarantees

- **Active crossings between sample points (not just midpoints):** Verified both analytically and in the regression suites (`hermite_cert_counterexamples.rs`, `hermite_top_headroom_counterexamples.rs`): off-center non-dyadic interior crossings (`t* ≈ 0.289`), face-only crossings, 3D interior crossings (all 6 faces separated), periodic wrap cells on shifted Monkhorst–Pack meshes, near-face crossings (`t* ≈ 6.7e-4`), spectator-less steep hidden crossings (verified NOT to misclassify as deep-gap `SingularL0`), and off-center non-dyadic / 3D face top-band dips all fail closed independent of quadrature subdivisions.
- **Zero-derivative saddle points & tangential touches:** Because Bernstein nets enclose the exact continuous polynomial range over every sub-box, any saddle point or tangential touch with $g(t^*) \le \text{tol}$ (or $e_{\text{top}}(t^*) < \mu + W k_B T$) can never satisfy the pruning predicate (`d_min - err_gap > tol_upper` or `bx_lo >= req_upper`); it either confirms a concrete witness or exhausts budget/variation and fails closed with `UncertifiedBandCrossing` / `UncertifiedTopBandHeadroom`.
- **Non-adjacent band crossings:** By induction and the Intermediate Value Theorem starting from sorted nodal eigenvalues $e_0(k_{\text{node}}) \le \dots \le e_{B-1}(k_{\text{node}})$, certifying every adjacent pair $(b, b+1)$ separated or mutually thermally inactive across $[0, 1]^3$ guarantees that no non-adjacent pair $(b_1, b_2)$ can cross or approach within `tol` inside the thermally active window.
- **Reference activity soundness:** `ref_act_lo` is updated exclusively from certified lower bounds `thermal_activity_lower_bound` at concrete points in $[0, 1]^3$, ensuring `active_thresh <= thermal_activity_rel_tol * true_max_activity` throughout execution (never over-pruning).

---

## 3. Non-Default `radial_even_rule` / `local_mesh` / `compat.mode` Preflight Audit

Verified fail-closed rejection of `pseudo.radial_even_rule = "simpson_quadratic_end"`, `pseudo.local_mesh != "baandi"`, and `compat.mode = "reference"` (expanded prior to `Config::validate()`) across **every** entry point before SCF:
1. `Config::validate()` (`crates/dft-cli/src/config.rs:2481-2597`): covers `baandi validate`, `baandi preflight` (`preflight::check` calls `config.validate()`), single-entry `baandi -i <file>` (`[task] type = "transport"`), and MCP `inspect`/`plan_job`.
2. `crates/dft-cli/src/transport.rs:323-339`: rejects before SCF even when `baandi transport` is invoked on a TOML file with no `[transport]` or `[task]` table (under both default `tricubic_hermite` and `--quadrature direct`).
3. `crates/dft-engine/src/transport.rs:386-395`: rejects before NSCF for direct Rust library callers.
4. Covered by end-to-end CLI/engine tests in `crates/dft-cli/tests/transport_t1.rs` and `crates/dft-engine/tests/transport.rs`.

---

## 4. Non-Blocking Notes & Deferred T2 Audit Scope

1. **Minor API defense-in-depth (for T2 branch):** `TricubicHermiteGrid::from_uniform_mesh` currently relies on `from_band_data` / `extract_band_velocities` to enforce ascending nodal eigenvalues (`e[b] <= e[b+1]`, required by the IVT non-adjacent separation argument above). Adding an explicit ascending check inside `from_uniform_mesh` in the T2 branch closes raw `KBandVelocities` struct-literal callers as well.
2. **Minor doc refresh opportunity (non-blocking):** `docs/validation/transport-t1-crta.md` line 3 still lists pre-reconciliation `Base commit: 927b6ee8` and line 225 describes the earlier sub-grid crossing check rather than `f6284d92`'s continuous Bernstein crossing & top-band headroom certificates.
3. **Transport T2 Formal & Subspace Kernel Audit (pending separate dependent branch per `#63`):** Lean 4 Bernstein convex-hull / Hermite-to-Bernstein / de Casteljau / unitary-invariance proofs and the Deferred Item B `subspace_velocity_trace_tensor` kernel will be audited once `@boltz-t2-formal` lands them on the dedicated stacked T2 worktree.
