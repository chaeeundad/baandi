# Native Molecular Dynamics and Phonon Workflows Roadmap

Status: Phase 1 in active implementation (`dft-md-phonons`, single-owner AGY swarm).

## Scope Separation: Phase 1 vs Follow-Up Phases

### Phase 1 (Current Target — Separate MD and Phonon PR Drafts)
Coupled strictly to BAANDI's native norm-conserving (NC) pure plane-wave SCF
and analytic Hellmann-Feynman force path (`dft_engine::ionic::NcPurePwEvaluator`,
`symmetry.mode = "off"`, fixed cell, single-rank / threads-only verified first):

1. **Shared Foundation (`dft-units::dynamics`, `dft-engine::ionic`):**
   - Exact CODATA atomic-unit <-> SI/spectroscopic conversions (`fs`, `amu`,
     `Bohr/a.u.`, `Angstrom/fs`, `K`, `THz`, `cm^-1`, `meV`) and IUPAC atomic
     weight table with explicit per-species overrides.
   - `ForceEvaluator` trait and `NcPurePwEvaluator` wrapping `refscf::api::solve`
     with fail-closed convergence/verification enforcement and transactional
     no-mutation behavior on SCF failure.
2. **Phase 1A — Fixed-Cell Born-Oppenheimer MD (separate PR draft `feat/native-bomd-nve`):**
   - Microcanonical (`NVE`) symplectic Velocity Verlet integrator at fixed cell.
   - Initial velocity specification (explicit or deterministic seeded
     Maxwell-Boltzmann with optional COM momentum removal).
   - Kinetic energy, potential energy, total energy, instantaneous temperature,
     COM drift, trajectory (`trajectory.extxyz`, `md.csv`, `results.json`), and
     identity-checked exact restart (`restart.json`).
   - VDD gates: analytic harmonic oscillator, time-reversibility, `dt` halving
     `O(dt^2)` error scaling, SCF-failure state immutability, exact restart
     identity, and small physical NC pure-PW BOMD conservation check.
3. **Phase 1B — Central Finite-Difference Phonons (separate PR draft `feat/native-fd-phonons`):**
   - `symmetry = off` central finite-difference Cartesian displacements (`+-delta`)
     producing raw force constants `Phi_ij = -(F_j(+d_i) - F_j(-d_i)) / (2 delta)`.
   - Mass-weighted dynamical matrix `D(q)` at `Gamma` (`1x1x1`) and verified
     supercells (`N1 x N2 x N3`) with Wigner-Seitz minimum-image Fourier
     interpolation along explicit `q`-points or high-symmetry `q`-paths.
   - Explicit reporting of pre-ASR and post-ASR force constants, symmetrization
     asymmetry norm, acoustic sum rule residuals, signed eigenvalues `omega^2`,
     and faithful preservation of imaginary modes (`omega^2 < 0`, negative
     signed frequency + `is_imaginary = true`; never clamped positive).
   - VDD gates: force-constant sign/unit/analytic dispersion checks, ASR
     before/after comparison, saddle-point imaginary-mode preservation,
     displacement `delta` and supercell convergence, and representative NC
     pure-PW system checked against an independent energy-curvature / external
     diagonalization oracle.

### Phase 2+ (Explicitly Deferred — Tracked Separately After Phase 1 Lands)
- **Thermostats & Barostats:** `NVT` (Bussi-Donadio-Parrinello CSVR, Nosé-Hoover
  chains, Langevin) and `NPT` variable-cell dynamics.
- **DFPT (Density Functional Perturbation Theory):** linear-response Sternheimer
  equations for arbitrary `q` without supercells and LO-TO Born effective
  charges / dielectric coupling.
- **Multi-Rank MPI Orchestration:** parallel evaluation across independent
  displacements / multi-rank SCF communicators and distributed trajectory I/O.
- **Additional Physics Combinations:** USPP/PAW, collinear spin, Fermi-Dirac
  metals, DFT+U (post-#78), DFT-D3 dispersion, implicit solvation, QM/MM
  embedding, and crystal-symmetry-reduced displacement generation.
- **Formal Lean 4 Proofs:** Velocity Verlet symplecticity / time-reversibility
  and dynamical-matrix Hermiticity / ASR zero-mode theorems in `formal/BaandiMath/`.
