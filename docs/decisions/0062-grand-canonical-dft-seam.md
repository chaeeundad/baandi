# ADR 0062: Grand Canonical DFT Seam (Track B Phase B2)

- Status: **Accepted** (Gate 5 Research Lead approval 2026-11-30; merged into `main` after full `dev08` `gate.sh d49de6b5` `GATE_DONE check_rc=0 hard=0 known_platform=0 new=0`, `scripts/check_lean.sh` `LEAN_CHECK_PASS axioms_checked=59`, independent production audit, and L1–L5 real PseudoDojo PBE verification).
- Scope: `dft-physics::occupations`, `dft-engine` (`model::spin::ThermodynamicLedger`, `refscf/{electronic,electronic_map,map,metric,broyden,checkpoint}`, `force_identity`, `forces`, `stress`), `dft-cli` (`[occupations]` fixed-$\mu$ TOML input, `preflight`, `driver_select`, additive `results.json` grand-potential output).
- Relates to: [ADR 0061 (Accepted)](0061-typed-electrostatics-and-solvation-seam.md), [ADR 0032](0032-occupations-scf-certificate.md), [ADR 0033](0033-grids-derivative-ledger.md), [ADR 0047](0047-reference-driver-single-path.md), [gc-dft-theory-and-architecture.md](../research/extensible-dft/gc-dft-theory-and-architecture.md), [decision-log.md](../research/extensible-dft/decision-log.md) (`D-017`).

## Context

Track B Phase B1 (`ADR 0061`) established typed electrostatics and LPB implicit solvation ($\kappa > 0$) with an absolute bulk electrostatic reference $\phi_{\mathrm{bulk}} = 0$ and exact charged-cell $G=0$ reconciliation. Electrochemical simulations at controlled electrode potential require Grand Canonical DFT (GC-DFT) minimizing $\Omega = E_{\mathrm{tot}} - TS - \mu_e N_e$ at fixed $(\mu_e, T)$ with variable electron count $N_e \neq Q_{\mathrm{ion}}$.

## Decision

### 1. Fixed-$\mu$ Fermi–Dirac Evaluation (`dft-physics::occupations`)
Add `FermiDirac::evaluate_fixed_mu(layout, energies, mu_ha, output)` reusing `fraction_entropy` directly (zero root-finding bisection), returning exact `electron_count`, `entropy_term_ha`, and edge occupation diagnostics.

### 2. Direct Inner-SCF Fixed-$\mu$ in `refscf/electronic.rs`
- Extend `electronic::Policy` with fixed-$\mu$ grand-canonical variants (`GrandCanonical` and `SpinGrandCanonical`) and a charged canonical variant `FermiDiracCharged { target_electrons, theta_ha, band_cap }` (requiring $\kappa > 0$ when $N_e \neq Q_{\mathrm{ion}}$).
- **Triple $G=0$ release & stabilization**:
  1. Do not pin `n(G=0) = Q_ion / Omega` in `electronic::transform` when fixed-$\mu$ is active.
  2. Assign a positive electrolyte-screened charge $G=0$ weight $w_{\mathrm{GC}}(\mathbf{0}) = \frac{4\pi\Omega}{\min(\epsilon_b\kappa^2, G_{\min}^2)}$ in `Metric` (half-sphere unpaired factor $4\pi$).
  3. Enforce uniform real-space-local charge screening (`Broyden::screening[G] = 1.0` for all charge modes, preventing bulk ghost-density injection `(s(0) - s(G)) * Delta N / Omega` into the VASPsol cavity), enable `mixer.condition_history()`, and apply MPI-consistent full-vector trust-region scaling when `|Delta N_in| > min(0.25 * Q_ion, 0.5 e)`.
  4. At `completed == 0`, run a brief neutral-canonical cavity-formation pre-relaxation (at most 8 loose steps, stopping at `dr2 < 1e-2 Ry`) before releasing `G = 0` with a fresh GC-DFT Broyden history, preventing step-1 cavity collapse or runaway from crude atomic/uniform initial guesses.
- **Dynamic band growth**: Trigger eager `grow()` whenever `edge_max_fraction > 1e-4` on ordinary GC maps, and enforce strict `1e-8` / `1e-10 * max(N_out, 1)` coverage at stop and verification.
- **Variational verification & audit**: Validate `|sum(charges) - eval.electron_count|`, verify grand potential `|Omega(step) - Omega(fresh)| <= energy_tolerance`, compute `local_zero_mode` from `n_out` rather than `Q_ion`, and extend `ThermodynamicLedger` with additive `chemical_potential_ha`, `electron_count`, and `grand_potential_ha`.

### 3. Fail-Closed Contracts & Forces
- Reject GC-DFT at preflight and engine entry whenever `[solvation]` is absent or `kappa_inv_bohr <= 0.0`.
- `forces.rs` evaluates $-(\partial\Omega/\partial\boldsymbol{\tau}_I)_{\mu_e, T}$ with BAANDI's existing five force kernels, sets `ForceResult::quantity = "Omega"`, records `fixed_mu_ha` in `OccupationIdentity`, and appends an additive `"chemical_potential"` ledger entry (`force_available = true`, `stress_available = false`) ONLY when fixed-$\mu$ is active.
- `stress.rs` fails closed for both solvation and fixed-$\mu$ states.

### 4. Additive CLI Input & Output (`dft-cli`)
- Add optional `chemical_potential_ha` / `chemical_potential_ev` fields to `[occupations]` (`#[serde(deny_unknown_fields)]`), rejecting conflicting units, `mode = "fixed"`, `kappa == 0`, `FixedMoment`, and legacy `oracle` paths.
- Emit grand-potential fields in `results.json` (`thermodynamics`, `occupations`, `energy_audit`) ONLY when fixed-$\mu$ is active.

## Consequences

- Zero changes to `ownership.toml`, workspace `Cargo.toml`, `driver.rs`, `k_driver.rs`, `k_map.rs`, `density.rs`, `refstart.rs`, `ewald.rs`, `apply_block`, `ref_davidson*`, `oracle/`, or `ScfOptions`.
- Bit-identical pure-PW and Phase B1 fixed-$N_e$ behavior and `results.json` when fixed-$\mu$ is absent.
- Core Level-1 GC-DFT mathematical guarantees formalized in `formal/BaandiMath/BaandiMath/GrandCanonical.lean` and audited via `bash scripts/check_lean.sh`.
