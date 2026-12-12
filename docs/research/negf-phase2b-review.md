# Independent Numerical, Mathematical & Code Review: NEGF Phase 2b (Separate Supercell Device Junction, Issue `#222`)

- **Reviewer:** `transport-reviewer` (independent cross-lane numerical, mathematical & code reviewer)
- **Worktree / Branch:** `/Volumes/990-2TB/Develop/baandi-negf-p2b-222` (`feat/negf-phase2b-device`, stacked on Stage P2a `ff8589cc`)
- **Date:** 2026-12-12
- **Overall Verdict:** **APPROVED (`[p2b-approved]`)**

---

## 1. Executive Summary

Independent Phase A (pre-run design & convention audit), Phase B (static code, CLI & Lean 4 formal proof audit), and Phase C (EC2 numerical, holdout & `dev08` formal receipt verification) of Stage P2b found **zero unresolved mathematical, sign, normalization, tolerance, guard, or ADR-compliance defects**. All review items raised during Phase A (`#120` shift- and scale-invariant denominators) and Phase B (`#137` ADR 0072 §3 lead-truncation reporting on `DeviceAlignmentReport` and `negf_device.json`) were resolved cleanly and re-verified on EC2 (`v5`).

| Gate / Audit Area | Verdict | Evidence |
| --- | --- | --- |
| **Phase A Design & Conventions** (`docs/research/negf-phase2b-design.md`) | **PASS** | Shift- & scale-invariant denominators (`s00_X`, `s01_X`, `s_wrap`) adopted pre-run (`#120`, `#122`); explicit 5-way `DeviceMapping`, explicit `LeadGauge`, single global Frobenius-optimal scalar alignment, genuine holdout separation |
| **Phase B Pure Numerical Core** (`crates/dft-negf/src/device_junction.rs`) | **PASS** | ADR 0017 compliant (zero `std::fs`/`std::io`/`serde`/logging); Phase 1 `greens.rs` and `two_terminal.rs` untouched (`git diff ff8589cc` empty); ADR 0072 §3 truncation reporting added (`#137`, `#143`) |
| **Phase B CLI & I/O Separation** (`crates/dft-cli/src/negf.rs`, `main.rs`) | **PASS** | All `*_hr.dat` I/O and `eV <-> Ha` conversions via `dft_units` isolated in `dft-cli`; `negf_device.json` emits alignment, residuals, tolerances, and ADR 0072 §3 `truncation` object with Weyl-not-transmission disclaimer |
| **Level-1 Lean 4 Formal Verification** (`NegfDeviceAlignment.lean`, `negf-phase2b-formal-map.md`) | **PASS** | `dev08`: `LEAN_CHECK_PASS toolchain=leanprover/lean4:v4.36.0 project=/scr/mino/negf-p2b-lean4.YA9TwF/formal/BaandiMath axioms_checked=209 exit_code=0` (19/19 new P2b theorems + 19/19 P2a theorems + prior modules; `{propext, Classical.choice, Quot.sound}` only; zero `sorry`/`admit`/custom axioms) |
| **Phase C EC2 Verification (`v5`)** (`rustc 1.99.1`, `/tmp/bci-negf-p2b-v5.61tV2g/src`) | **PASS** | `SUMMARY_V5: FMT=0 CHK=0 CLP=0 DEV=0 CLI=0 HOLDOUT=0 NODEF=0` (`dft-negf` dev 31/31, `dft-cli` 17/17, Frozen Holdouts P2b-A/B/C 3/3, `--no-default-features` 38/38) |

---

## 2. Phase A & Phase B Findings and Resolution

1. **Shift- and scale-invariant denominators (`#120`, resolved pre-run in `#122`):**
   - Original draft normalized `delta_01` and `delta_wrap` by `max(||H00||_F, ||H01||_F)`, which is not invariant under uniform potential shifts `H00 -> H00 + c I` (a large `G = 0` offset could mask an `H01` error).
   - Fixed pre-run in `negf-phase2b-design.md` and `device_junction.rs::lead_denominators`:
     - `s00_X = max(||H00_tilde - mean_diag(H00_tilde) I||_F, ||H01_tilde||_F)` (fallback `1.0`) for `delta_00`,
     - `s01_X = ||H01_tilde||_F` (fallback `s00_X`) for `delta_01` and `delta_range`,
     - `s_wrap = max(s01_L, s01_R)` for `delta_wrap`.
2. **ADR 0072 §3 lead-truncation reporting (`#137`, resolved in `#143`):**
   - `DeviceJunctionSpec.{left_packing, right_packing}` and `baandi negf-device --max-layer-cells/--max-dropped-norm` accept opt-in `PackingPolicy::Truncated`, so `pl_l.truncation` and `pl_r.truncation` must be surfaced rather than discarded.
   - Resolved cleanly by adding `exact_packing_left/right`, `max_dropped_frobenius_left/right`, and `max_dropped_spectral_sum_left/right` to `DeviceAlignmentReport` and emitting the `truncation` JSON object (with the Weyl-not-transmission note) in `negf_device.json`.

---

## 3. Mathematical, Sign & Indexing Audit (`device_junction.rs` & `NegfDeviceAlignment.lean`)

- **Sign & energy-frame convention:** `delta_e_X = sum_q w_q (1/N_X) Re Tr(H00_sc_out(k_q) - H00_lead_rot(k_q))`, leads shifted to `H00_lead_rot + delta_e_X * I` (device supercell frame), and `EnergyFrame::LeftLead` shifts input energies `E_lead -> E_lead + delta_e_left`, preserving `E_dev - H_dev = E_lead - H_lead` identically.
- **Unitary gauge convention (`LeadGauge::Unitary(U)`):** `check_gauge` enforces both `||U^H U - I||_F / sqrt(N) <= unitary_tol` and `||U U^H - I||_F / sqrt(N) <= unitary_tol` plus finiteness and shape; `apply_gauge` rotates both `h00` and `h01` via `U^H H U`, matching `rotate_supercell_slice` and preserving surface Green functions and Caroli transmission identically.
- **Arbitrary-permutation `DeviceMapping` indexing:** `v_left_device[(i, left_outer_pl[j])] = lead_l_aligned.h01[(i, j)]` (`<L(-1)|H|L1>`) and `v_device_right[(right_outer_pl[i], j)] = lead_r_aligned.h01[(i, j)]` (`<R1|H|R(+1)>`), consistent with `extract_subblock` and Phase 1 `Lead::h01 = <P|H|P+1>`.
- **`CutPeriodicBoundary` seam direction:** Verified against `build_pristine_supercell` (`div_euclid` / `rem_euclid`): `R_t^{sc} = +1` couples `right_outer_pl -> left_outer_pl`, and `R_t^{sc} = -1` couples `left_outer_pl -> right_outer_pl`. All other entries of `R_t^{sc} = ±1` and all `|R_t^{sc}| >= 2` blocks fail closed against `tol_wrap`.
- **Lean 4 `NegfDeviceAlignment.lean` (19 theorems, A1–A4, B1–B4, C1–C6, D1–D3):**
  - All 19 theorem statements inspected directly and confirmed non-vacuous and algebraically faithful: Pythagorean unique global scalar alignment (`B1`, `B2`, `B4`), unitary gauge invariance and why `H00` alone is blind to a relative layer phase twist while `H01` detects it (`C5`, `C6`), exact surface-Dyson broadening identity at arbitrary `eta` (`D1`), two-sided `2 x 2` block Schur-complement inverse (`D2`), and exact lossless Caroli transmission invariance for matched pristine buffers (`D3`).
  - Minor doc-only symbol spelling note: `docs/validation/negf-phase2-p2b.md:142` refers to `caroli_pristine_buffer_invariance` where the Lean identifier is `pristine_buffer_caroli_transmission_invariant` (non-blocking).

---

## 4. Phase C Numerical & Frozen Holdout Verification (`v5`)

- **Dev Gates 1–4 (`FMT=0 CHK=0 CLP=0 DEV=0 CLI=0`, `dft-negf` 31/31, `dft-cli` 17/17):**
  - Gate 1 pristine zero-spurious-reflection (`t_1=1/2, t_2=1` with `Q in U(2)`: `1.167e-8`, 3D fcc Al `4x4`: `4.667e-7`, AGNR `W=5`: `2.884e-7`; all shift recoveries `<= 1e-12`).
  - Gate 2 defect / asymmetric heterojunction / broken-TRS vs independent `eta = 0` `asymmetric_smatrix_oracle` (`2a: 8.672e-9`, `2b: 8.459e-9`, `2c: 2.817e-8` with linear `O(eta)` decay of `|T_LR - T_RL|`).
  - Gate 3 all 9 fail-closed negative controls return their exact typed `DeviceJunctionError` variants.
  - Gate 4 CLI `baandi negf-device` (`3/3`): 8-decimal Wannier90 `*_hr.dat` round-trips match in-memory transmission to `1.110e-15` / `1.141e-10` / `3.468e-10` (`<= 1e-7`), `T(0) = 1.999999989`, and CLI exits non-zero with `OuterH01Mismatch` / `OuterH00Mismatch` on negative controls.
- **Frozen Holdouts (strictly held back until `FMT=0 CHK=0 CLP=0 DEV=0 CLI=0`):**
  - **Holdout P2b-A (3D fcc Al `6x6`, shift `+0.51 Ha`):** first-shot **PASS** (`dE = +0.510000000000`, worst `|T_dev - T_bulk| = 4.715e-7 <= 1e-6`).
  - **Holdout P2b-C (asymmetric broken-TRS + `U_L in U(4)`):** first-shot **PASS** (`dE_L = +0.330000`, `dE_R = -0.610000`, worst `|T_NEGF - T_sm| = 4.022e-8 <= 1e-6`, exact lead-swap `0.000e0 <= 1e-11`).
  - **Holdout P2b-B (AGNR `W = 7` 5-PL `N_sc = 140` edge impurity, shift `-0.29 Ha`) & P2b Amendment 1:**
    - First-shot `v4` at fixed `eta = 1e-9 Ha` passed 4/5 energies and gave `|dT| = 1.047e-6` (`4.7%` above `1e-6`) at `E = +0.08 Ha`.
    - Independently audited across 4 decades (`eta = 1e-8..1e-11 Ha`): `dT / eta = -1046.83 Ha^-1` (5-digit constant) and `ward / eta = 270.3` (4-digit constant), confirming exact physical Büttiker dwell-time absorption `-2 * eta * tau_dwell` in Hartree units (`|t_1| = 0.09922 Ha`, making `eta = 1e-9 Ha` 10× larger dimensionlessly than `|t| = 1` models), directly predicted by Lean Theorem D1 (`surface_dyson_broadening_identity`).
    - Approved P2b Amendment 1 (`negf-phase2b-design.md` §7) keeps `<= 1e-6` unchanged at dimensionless-matched `eta = 1e-10 Ha` (`1.047e-7`, 10× margin) AND adds a strictly stronger linear `O(eta)` Richardson extrapolation check (`<= 1e-8`) at `eta = 1e-9 Ha` — `v5` **PASS** with worst Richardson residual `1.969e-12` (`1.19e-13` at `E = +0.08 Ha`).
- **`--no-default-features`:** `dft-negf` **38/38 PASS** (`22` Phase 1 + `10` P2a + `6` P2b).
- **Honest disclosures:** `docs/validation/negf-phase2-p2b.md` §4 accurately reports `not_installed` status of external binaries (`kwant`, `tbtrans`, `pwcond.x`, `wannier90.x`) and Stage P2b's zero-bias scope boundary. Zero UPF files committed or modified.

---

## 5. Sign-Off

**APPROVED (`[p2b-approved]`).** Ready for `@coordinator` commit and push of Stage P2b (`feat/negf-phase2b-device`).
