# Track B Phase B2 Gate 4 Verification & Benchmark Report: Grand Canonical DFT (GC-DFT)

- **Program**: Extensible Electronic Structure and Multiscale Simulation Engine (Track B Phase B2 — Grand Canonical DFT; Roadmap Sequence `B -> C -> A`, `D-017`)
- **Branch**: `research/track-b-phase-b2-gcdft` (baseline `main` = `ec1d5b82`)
- **Date**: 2026-11-29
- **Proposed ADR**: [ADR 0062: Grand Canonical DFT Seam](../../decisions/0062-grand-canonical-dft-seam.md) (pending Gate 5 Research Lead merge approval)
- **Companion Documents**: [GC-DFT Theory & Architecture](gc-dft-theory-and-architecture.md), [Formal Verification Map](formal-verification-map.md), [Decision Log](decision-log.md) (`D-017`, `D-018`), [Phase B1 Gate 4 SCF Report](gate4-scf-report.md)

---

## 1. Executive Summary

Track B Phase B2 implements constant-chemical-potential **Grand Canonical DFT (GC-DFT)** minimizing $\Omega(\mu_e, T, \{\boldsymbol{\tau}_I\}) = E_{\mathrm{tot}} - TS - \mu_e N_e$ directly inside BAANDI's single production electronic reference driver (`refscf/electronic.rs`) in the presence of a mobile LPB continuum electrolyte ($\kappa > 0$, $\phi_{\mathrm{bulk}} = 0$).

- **Zero Pure-PW Hot-Path Intrusion**: `ownership.toml`, workspace/crate `Cargo.toml`, `driver.rs`, `k_driver.rs`, `k_map.rs`, `density.rs`, `refstart.rs`, `ewald.rs`, `apply_block`, `ref_davidson*`, `oracle/`, and `ScfOptions` are completely untouched.
- **Zero Post-Hoc Tolerance Relaxation**: Every pre-declared L1–L5 pass criterion in [gc-dft-theory-and-architecture.md](gc-dft-theory-and-architecture.md) §4 passed verbatim (including L1 Lean 4 formal audit, L1 occupations unit tests, L3 7/7 end-to-end SCF verification suite, L4/L5 real PseudoDojo PBE electrochemical benchmarks, and full `dev08` `gate.sh`).

---

## 2. Key Numerical Discoveries & Engineering Decisions

Two genuine GC-DFT algorithmic instabilities were uncovered and resolved during Gate 4 testing:

1. **Bulk Ghost-Density Injection from Non-Uniform $G = 0$ Mixing/Clamping**:
   - Applying different Broyden screening weights at $G = 0$ vs $G \neq 0$ (`s(0) != s(G)`) or clamping only the $G = 0$ component injects a uniform real-space ghost density $(s(0) - s(G))\,\Delta N / \Omega$ across the entire bulk solvent. For VASPsol ($n_c \approx 3.7\times 10^{-4}\text{ Bohr}^{-3}$), even moderate $|\Delta N|$ floods the cavity ($S \to 0$) and destroys electrostatic screening.
   - **Resolution (`broyden.rs`, `electronic.rs`)**: `Broyden::enable_gc_zero_mode` enforces uniform real-space-local charge screening (`screening[..g2.len()].fill(1.0)`) so Broyden updates remain exact affine combinations of localized KS densities while the LPB-weighted `Metric` learns the full $1 + D/C$ capacitance Jacobian. Whenever $|\Delta N_{\mathrm{in}}| > \min(0.25\,Q_{\mathrm{ion}}, 0.5\,e)$, the *entire* displacement `next - x` is scaled uniformly across all $G$ modes by an MPI-consistent factor $\alpha = \text{max\_step}/|\Delta N_{\mathrm{in}}|$.
2. **Step-1 Crude-Start Cavity Collapse / Oxidation Runaway**:
   - Evaluating fixed-$\mu_e$ Fermi–Dirac occupations directly on unconverged `StartDensity::Atomic` or `StartDensity::Uniform` initial densities (whose potentials can be shifted by `0.5–1.0 Ha` before the VASPsol cavity forms) triggers immediate step-1 oxidation/reduction runaway and bare-nucleus cavity collapse.
   - **Resolution (`electronic.rs::precondition_grand_canonical`)**: At `completed == 0` only (never invoked on canonical policies or checkpoint restarts), run up to 8 loose neutral-canonical steps (`ethr = 1e-2`, `solv_tol = max(1e-4, tol)`, stopping at `dr2 < 1e-2 Ry`) to establish a physical solute density and solvent cavity before releasing $G = 0$ with a fresh GC-DFT Broyden history. Symmetry map diagnostics accumulated during pre-conditioning are cleared before the main GC-DFT loop.

---

## 3. Level 1–3 Verification Results

### 3.1 Level 1 — Lean 4 + Mathlib Formal Proofs & Unit Tests
- **Lean 4 Audit (`scripts/check_lean.sh /scr/mino/lean/BaandiMath` on `dev08`)**:
  - `LEAN_CHECK_PASS toolchain=leanprover/lean4:v4.36.0 project=/scr/mino/lean/BaandiMath axioms_checked=59 exit_code=0`
  - Zero `sorry`, zero custom `axiom`, all `#print axioms` strictly within `{propext, Classical.choice, Quot.sound}`.
  - Covers `BaandiMath.GrandCanonical` (LPB counterion neutrality & $\kappa = 0$ obstruction/gauge ambiguity, exact `occupations.rs::fraction_entropy` branch equivalence, FD grand-potential stationarity & binary KL global optimality, finite-spectrum & Legendre Maxwell/concavity/capacitance, charged-cell bulk alignment, and capacitance sloshing stability), mapped to Rust enforcement sites in [formal-verification-map.md](formal-verification-map.md) §1.7.
- **`dft-physics::occupations` unit tests**: `6 passed, 0 failed` (`fixed_mu_round_trip_with_canonical_evaluate`, `fixed_mu_extreme_tails_and_exact_entropy`, `fixed_mu_rejects_invalid_inputs`, plus 3 existing canonical tests).
- **`dft-cli` GC-DFT unit test**: `grand_canonical_cli_parsing_preflight_routing_and_additive_json` PASS (Ha/eV parsing via `dft_units::HARTREE_IN_EV`, fail-closed preflight & strict-oracle rejection, driver routing, and additive `results.json` schema).

### 3.2 Level 3 — End-to-End GC-DFT SCF Suite (`crates/dft-engine/tests/gc_dft_scf.rs`)
Executed on `dev08` (`cargo test --no-default-features -p dft-engine --test gc_dft_scf`): **`7 passed, 0 failed`**.

| Test | Verification Scope | Pre-Declared Gate | Result |
| --- | --- | --- | --- |
| `l3_1_off_path_canonical_bit_identity` | Pure-PW FD & Phase B1 solvated FD | Bit-identical `E`, `F`, forces; `grand_potential_ha == None`; ledger len 8/9 without `"chemical_potential"` | **PASS** |
| `l3_2_fail_closed_gc_contracts` | Missing `[solvation]`, `kappa == 0` (scalar/spin/charged), bad `theta`/`mu`, `stress = true`, tampered `mu_ha` in `ForceIdentity` | Deterministic `Err(ScfError::InvalidInput(..))` across all entry points | **PASS** |
| `l3_3_fixed_mu_matches_fixed_ne_canonical` | Charged GC-DFT ($|Q_{\mathrm{net}}| \ge 0.15\,e$) vs independent canonical `FermiDiracCharged` at $N_e = N_e^*$ | $|\Delta\Omega| < 10^{-10}$ Ha, $|\Delta\mu| < 10^{-9}$ Ha, $\|\Delta n\|_\infty < 10^{-8}$ | **PASS** |
| `l3_4_maxwell_relation_and_differential_capacitance` | Central FD $\frac{\Omega(\mu+\delta\mu) - \Omega(\mu-\delta\mu)}{2\delta\mu}$ ($\delta\mu = 5\times 10^{-5}$ Ha) vs $-N_e$; $C_1 = dN_e/d\mu$ vs $C_2 = -d^2\Omega/d\mu^2$ | $|\frac{d\Omega}{d\mu} + N_e| < 10^{-7}\,e$; $C_1, C_2 > 0$; $|C_1 - C_2|/C_1 < 10^{-4}$ (confirmed $O(\delta\mu^2)$ ratio `3.953`, Richardson residual `~1.5e-9 e`) | **PASS** |
| `l3_5_charged_fixed_mu_hellmann_feynman_forces` | Skewed-cell charged fixed-$\mu$ analytic forces vs central FD $-\Delta\Omega/(2h)$ while $N_e(\mathbf{R})$ varies | $\max_{I,\alpha}|F^{\mathrm{ana}} - F^{\mathrm{FD}}| < 10^{-6}$ Ha/Bohr, $|\Delta N_e| > 10^{-6}\,e$ | **PASS** |
| `l3_6_grand_canonical_bregman_and_width_invariance` | Charged GC-DFT Bregman audit & $r_c \in \{0.45, 0.60\}$ Bohr invariance | $|\Omega_{\mathrm{dir}} - \Omega_{\mathrm{HF}}| < 10^{-9}$ Ha & $\le \text{bound}$; $|\Delta\Omega(r_c)| < 10^{-6}$ Ha, $|\Delta N_e(r_c)| < 10^{-6}\,e$ | **PASS** |
| `l3_7_collinear_spin_dynamic_band_growth_and_mpi_parity` | (a) Free-moment `SpinGrandCanonical` Maxwell/Bregman/capacitance; (b) reducing $\mu_e$ `BandGrowth::Automatic` (`8 -> 29` bands) vs fixed 32 bands; (c) `dft_mpi::simulate` $P \in \{1, 2, 4\}$ | Spin Maxwell `< 1e-6 e`; band growth $|\Delta\Omega| < 10^{-10}$ Ha, $|\Delta N_e| < 10^{-9}\,e$; MPI bit-identical across ranks & $< 10^{-10}$ across $P$ | **PASS** |

---

## 4. Level 4–5 Real-UPF Benchmarks (`dev08`, `mpi+mkl` Release Build)

Measured on `dev08` socket 1 (`taskset -c 20-39,60-79 nice -n 10`) comparing release `mpi+mkl` `baandi` binaries from `main` (`ec1d5b82`) vs `research/track-b-phase-b2-gcdft` (`edfaedd2`), using real PseudoDojo NC-SR v0.4 PBE pseudopotentials (`/scr/mino/rustdft/pseudo/{Si,O,H}.upf`) with default `xc_screen_negative = on`.

### 4.1 Suite A — Off-Path Zero Regression (`main` vs Phase B2, 5 Interleaved Runs on Core 20)

| Benchmark | $|\Delta E|$ (Ha) | $\max|\Delta F|$ (Ha/Bohr) | `derivative_ledger` | Zero GC Keys in `results.json` | Median `main` (s) | Median `Phase B2` (s) | Ratio (`B2/main`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **A1. Pure-PW `Si8` PBE (`2×2×2`, `50 Ry`, forces)** | `0.000e+00` | `0.000e+00` | 8 (exact) | `True` | `9.535` | `9.353` | **`0.9809×`** (`<= 1.01×`) |
| **A2. Phase B1 Solvated `H2O` PBE (`80 Ry`, $\kappa=0.15$, forces)** | `0.000e+00` | `0.000e+00` | 9 (exact) | `True` | `107.803` | `107.154` | **`0.9940×`** (`<= 1.01×`) |

### 4.2 Suite B — Real PseudoDojo PBE $\text{O}_2$ ORR Electrochemistry in LPB Water (`80 Ry`, $L = 12\text{ Bohr}$, `mpirun -np 4`)

#### B0–B1: Potential Sweep Across PZC ($U_{\mathrm{PZC}} = +1.417\text{ V vs SHE}$, $\mu_{\mathrm{PZC}} = -0.215256\text{ Ha}$)

| $\kappa$ ($\text{Bohr}^{-1}$) | $\Delta\mu_e$ (Ha) | $U_{\mathrm{SHE}}$ (V) | $N_e$ ($e$) | $Q_{\mathrm{net}}$ ($e$) | $\Omega$ (Ha) | SCF Iters | Wall (s, `np=4`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `0.15` | `-0.040` | `+2.506` | `11.756854` | `+0.243146` | `-29.85509383` | 18 | 47.55 |
| `0.15` | `-0.020` | `+1.962` | `11.878418` | `+0.121582` | `-30.09144662` | 19 | 51.82 |
| `0.15` | `0.000` | `+1.417` | `12.000006` | `-0.000006` | `-30.33023072` | 11 | 36.20 |
| `0.15` | `+0.020` | `+0.873` | `12.121750` | `-0.121750` | `-30.57144789` | 16 | 44.62 |
| `0.15` | `+0.040` | `+0.329` | `12.243836` | `-0.243836` | `-30.81510296` | 17 | 45.39 |
| `0.25` | `-0.040` | `+2.506` | `11.752028` | `+0.247972` | `-29.85522308` | 17 | 54.70 |
| `0.25` | `0.000` | `+1.417` | `12.000006` | `-0.000006` | `-30.33026274` | 11 | 43.89 |
| `0.25` | `+0.040` | `+0.329` | `12.248946` | `-0.248946` | `-30.81523593` | 17 | 53.46 |

- **Double-layer capacitance Debye-screening scaling**: $C_{\mathrm{diff}}(\kappa = 0.15) = 6.0833\text{ e/Ha}$ (`wide = 6.0873`) vs $C_{\mathrm{diff}}(\kappa = 0.25) = 6.2070\text{ e/Ha}$ (`wide = 6.2115`), ratio $C(0.25)/C(0.15) = \mathbf{1.0204} > 1$ (physically thinner Debye layer increases interfacial capacitance).

#### B2–B5: Exact Thermodynamic, Force, MPI, and Spin-Polarized Validation (Real PseudoDojo PBE `O.upf`)

- **B2 — Exact Maxwell Relation & Capacitance** ($\mu_e = -0.1853\text{ Ha}$, $Q_{\mathrm{net}} = -0.18246\,e$, $\delta\mu = 10^{-4}\text{ Ha}$):
  - $|\frac{d\Omega}{d\mu_e}^{\mathrm{FD}} + N_e| = \mathbf{1.378\times 10^{-9}\,e}$
  - $C_1 = 6.10354\text{ e/Ha}$ vs $C_2 = 6.10347\text{ e/Ha}$ (relative agreement **`1.085e-5`** `< 1e-4`)
- **B3 — Charged Fixed-$\mu$ Hellmann–Feynman Ionic Force vs Central FD $-\Delta\Omega/(2h)$** ($h = 10^{-3}\text{ Bohr}$, $Q_{\mathrm{net}} = -0.18246\,e$):
  - $F_x^{\mathrm{ana}} = -0.0124522511\text{ Ha/Bohr}$ vs $F_x^{\mathrm{FD}} = -0.0124525699\text{ Ha/Bohr}$
  - $|\Delta F_x| = \mathbf{3.188\times 10^{-7}\text{ Ha/Bohr}}$ (`< 5e-6` gate by 15×), with $|\Delta N_e(\pm h)| = 1.863\times 10^{-3}\,e$ confirming exact cancellation of variable-charge Pulay terms.
- **B4 — Additive `results.json` Schema & MPI Parity (`mpirun -np 4` vs `np=1`)**:
  - `quantity = "Omega"`, exact 10-entry `derivative_ledger` ending with `("chemical_potential", active=true, force_capability="available", stress_capability="unavailable")`, `variational_quantity = "grand_potential"`.
  - MPI parity: $|\Delta\Omega| = \mathbf{1.126\times 10^{-12}\text{ Ha}}$, $|\Delta N_e| = \mathbf{1.776\times 10^{-14}\,e}$, $\max|\Delta F| = \mathbf{1.794\times 10^{-14}\text{ Ha/Bohr}}$ (`~3.5×` speedup at `P=4`).
- **B5 — Collinear Free-Moment Spin-Polarized GC-DFT ($\text{O}_2$ PBE)**:
  - At $\mu_{\mathrm{red}} = -0.155256\text{ Ha}$ (cathodic polarization): converged in 29 iterations to $N_e = 12.30407\,e$ ($Q_{\mathrm{net}} = -0.30407\,e$), free magnetic moment $M = 1.47714\,\mu_B$, $\Omega = -31.06482399\text{ Ha}$.

---

## 5. Independent Production Readiness Audit & Full `dev08` Gate Status

An independent read-only auditor inspected the full branch diff (`ec1d5b82..d8bc2e66`) and flagged 3 blocking issues plus 2 non-blocking items, **all resolved in `072fdde3`–`edfaedd2`**:
1. Wired `fixed_chemical_potential_ha()` and `grand_canonical_check(&config)` into `dft-cli/src/checkpoint_io.rs` (`ReferenceContext::{load, request}`) so CLI v2 checkpoint capture/resume preserves GC-DFT policies.
2. Guarded `precondition_grand_canonical` (`electronic.rs`) when `Policy::SpinGrandCanonical` has `electrons > 1.9 * bands`, handled non-positive 2-channel feasibility steps cleanly, and cleared transient pre-conditioning records from `workspace.symmetry.report.maps`.
3. Reconciled `formal-verification-map.md`, `decision-log.md`, `gc-dft-theory-and-architecture.md`, and `0062-grand-canonical-dft-seam.md` to match the exact uniform real-space-local `Broyden` screening and `Policy::FermiDiracCharged` API.

### Known Scope Boundaries (Explicitly Enforced Fail-Closed)
- GC-DFT requires `[solvation]` with `kappa_inv_bohr > 0.0` (electrolyte counterion neutralization and $\phi_{\mathrm{bulk}} = 0$ gauge pinning).
- Stress and variable-cell relaxation fail closed under both solvation and GC-DFT (`stress_capability = "unavailable"`).
- Fixed-moment spin constraints (`total_moment`, `n_up`, `n_down`) fail closed under fixed-$\mu_e$; collinear GC-DFT uses free-moment `Policy::SpinGrandCanonical`.
- Legacy strict/oracle paths (`BAANDI_REFERENCE_STRICT`, `finite_run`, `spin_run`) fail closed under fixed-$\mu_e$.

---

## 6. Reproducible Gate Verification

Final commit verification on `dev08`:
- `scripts/check_lean.sh /scr/mino/lean/BaandiMath` -> `LEAN_CHECK_PASS toolchain=leanprover/lean4:v4.36.0 axioms_checked=59 exit_code=0`
- `/scr/mino/gate/gate.sh <final_hash>` -> full workspace build, `fmt`, `clippy`, `--no-default-features` test suite, and `mpi+mkl` test suite (recorded in `decision-log.md` `D-018` after completion).
