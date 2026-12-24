# USPP and PAW plan (scope decision U12, 2026-11-30)

For merged scope and open qualification work see the [current roadmap](README.md). The dated baseline below records the original plan.

Status: **plan, 2026-11-30**. This predates implementation. Owner decision U12 (AGENTS.md): BAANDI
supports the three pseudopotential classes Quantum ESPRESSO supports:
norm-conserving (NC, present), ultrasoft (USPP) and projector augmented wave (PAW).
This page fixes the order, the gates and the oracles before any design or code.
The detailed physics design goes into a new ADR (next free number, reserved on
board issue #31 first) and `docs/roadmap/uspp-paw-design.md`, both written before
stage S1 starts.

## Principles

- The NC path stays bit-identical (energies, densities, timings within noise) at
  every stage; the augmented path is a typed variant, not a branch inside NC hot loops.
- USPP first, then PAW: PAW reuses all USPP machinery (overlap operator S,
  augmentation charges, generalized eigenproblem, D_ij from the local potential)
  and adds the one-centre terms. USPP alone is already a complete method.
- Each stage has pre-registered oracles and accuracy classes (strict 1e-10 Ha
  where the method allows a unique comparison, otherwise stated per gate), Lean
  items, and a dev08 QE 7.6 real run with command, version, input and dataset SHA-256.
- No QE source, no PAW/USPP dataset in git (same rule as UPF), no tolerance tuning
  to one material (generality rule: cells, atom counts, k meshes, magnetism).
- The measurement ticket `tickets/PAW-MEASURE.md` (Codex C5, issue #62) now sets the
  priority systems and the speed targets, not the go/no-go.

## Stages

| Stage | Content | Oracles | Exit gate |
|---|---|---|---|
| S0 design | ADR + design page: data model for augmented UPF (Q_ij(r), q_ij, l-resolved augmentation, PAW AE/PS partial waves, core densities, shape function), dense/smooth grid policy (ecutrho > 4 ecutwfc), S operator, generalized Davidson/RMM contract, becsum, D_ij, energy ledger, derivative list | literature, QE/ABINIT documentation (public), Lean items listed | owner review of the ADR |
| S1 UPF reader | parse USPP and PAW UPF v2 (reject what is not covered with a named error), round-trip and integral checks (q_ij = integral of Q_ij, PAW AE/PS norms) | analytic integrals, an independent Python reader | reader gates on GBRV, PSlibrary, PseudoDojo-PAW files (on dev08, not committed) |
| S2 USPP SCF Gamma/k, spin-unpolarized | S = 1 + sum |beta_i> q_ij <beta_j|; generalized eigenproblem with S-orthonormal bands; augmented density on the dense grid; D_ij = D_ij^0 + integral V_eff Q_ij; total energy | QE 7.6 USPP real runs (Si, Al, Cu, MgO, GaN; Gamma and k meshes; cubic, skewed, slab) | strict/standard energy classes vs QE at matched grids; eigenvalues; density integral; S-orthonormality <= 1e-12 |
| S3 PAW SCF | one-centre AE and PS Hartree and XC (LDA, PBE) on radial grids, compensation charges, D_ij^1, PAW total energy and double counting, spin | QE 7.6 PAW and ABINIT PAW real runs | same classes; one-centre energies vs an independent radial oracle |
| S4 forces and stress | dQ_ij/dR and dbeta/dR terms, S-derivative (eps-weighted) term, PAW one-centre forces, stress incl. augmentation | finite differences of the own energy, QE forces/stress | FD classes as for NC (ADR for forces/stress) |
| S5 feature extension | collinear spin, smearing, symmetry, MPI pools/G distribution, relaxation, DFT+U projectors with S, D3, solvation, RPA/cRPA pair densities with augmentation | per-feature oracles | one ticket per feature; NC results unchanged |
| S6 speed | generalized Davidson cost, augmentation on the dense grid, real-space Q_ij option | QE best configuration, same parallel model | adoption rule (AGENTS.md) |

## Lean items (formal/BaandiMath)

- L1: S is Hermitian positive definite when the q-matrix satisfies the stated
  bound on the projector Gram matrix (exact condition, mapped to a runtime check).
- L2: Rayleigh-Ritz on (H, S) in an S-orthonormal basis equals the standard
  problem in that basis (the solver contract).
- L3: variational derivative of the augmented density energy gives D_ij =
  D_ij^0 + integral V_eff Q_ij (no double counting).
- L4: PAW energy decomposition: the double-counting terms cancel exactly for the
  completeness assumption stated in the design.
- L5: force S-derivative term sign and the eps-weighted form.

Each item gets a theorem-to-Rust mapping row (AGENTS.md formal verification policy).

## Ownership and order

Main session writes S0 (design, ADR) and reviews; implementation by Codex or Claude
subagents per stage ticket; dev08 runs the QE/ABINIT oracles. Rough size from the
master plan: 40-80+ agent-days for one class with derivatives; PAW adds the
one-centre layer. Starts after the S0 ADR is approved by the owner.
