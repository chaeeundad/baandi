# Native Molecular Dynamics and Phonon Workflows Roadmap

Phase 1 merged in #209 and #210. #217 adds FD timing and #231 adds [restricted DFPT](../reference/agent-capabilities.md#phonons-and-md). See the [Si receipts](../../tests/reference/phonon_dfpt/) and [current roadmap](README.md).

## Scope Separation: Phase 1 vs Follow-Up Phases

### Phase 1 (Merged scope)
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
     identity-checked nuclear-only restart (`restart.json`).
   - **Phase 1A nuclear-only restart contract:** `restart.json` / `MdRestart`
     persists nuclear state (`r`, `v`, `F`, masses, conserved observables, and
     frame history) only; the electronic `IonicSeed` is not persisted across
     process restarts. With the default `warm_start = true`, resuming via
     `--resume` / `MdDriver::from_restart` executes a fresh (cold) SCF on the
     first resumed step and then re-acquires the electronic seed for subsequent
     steps (continuing within SCF-accuracy budgets). Bit-exact split-resume
     continuity across process restarts is reserved strictly for qualified
     `warm_start = false` fixtures (or in-memory
     `MdDriver::from_restart_with_seed`).
   - **Phase 1A full-history `restart.json` scaling and bound (not qualified for
     long MD runs):** Phase 1A rewrites the full frame history into
     `restart.json` on each step, incurring `O(steps^2 * N_atoms)` cumulative
     write I/O and ~21x `serde_json::Value` DOM RSS amplification on reopen.
     Both writer and reader enforce a fail-closed `512 MiB`
     (`MAX_RESTART_BYTES`) bound on the serialized envelope **before** atomic
     replacement so an oversized step preserves the last readable checkpoint
     and derived outputs intact. Consequently, long production MD runs are
     **not** qualified under the Phase 1A full-history JSON restart format and
     await the Phase 2+ bounded-checkpoint design below.
   - VDD gates: analytic harmonic oscillator, time-reversibility, `dt` halving
     `O(dt^2)` error scaling, SCF-failure state immutability, separate cold-start
     bit-exact (`warm_start = false`) and default nuclear-only (`warm_start = true`)
     split-resume checks, pre-write `512 MiB` bound preservation, and small
     physical NC pure-PW BOMD conservation check.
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

### Phase 2+ (Follow-ups, including drafts #212 and #213)
- **Bounded-Checkpoint & Streamed-Output Design (MD scaling):** replace Phase 1A's
  full-history JSON `restart.json` rewrite with a constant-size `O(N_atoms)`
  latest-state checkpoint, an optional binary electronic `IonicSeed` sidecar
  (enabling warm-start preservation across process restarts without JSON bloat),
  and append-only / streamed `md.csv` and `trajectory.extxyz` writers to remove
  `O(steps^2 * N_atoms)` cumulative I/O and DOM RSS amplification for long MD runs.
- **Thermostats & Barostats:** `NVT` (Bussi-Donadio-Parrinello CSVR, Nosé-Hoover
  chains, Langevin) and `NPT` variable-cell dynamics.
- **DFPT (Density Functional Perturbation Theory):** extend the merged Sternheimer path to polar LO–TO corrections with Born effective charges and dielectric coupling.
- **Multi-Rank MPI Orchestration:** parallel evaluation across independent
  displacements / multi-rank SCF communicators and distributed trajectory I/O.
- **Additional Physics Combinations:** USPP/PAW, collinear spin, Fermi-Dirac
  metals, DFT+U (post-#78), DFT-D3 dispersion, implicit solvation, QM/MM
  embedding, and crystal-symmetry-reduced displacement generation.
- **Formal Lean 4 Proofs:** Velocity Verlet symplecticity / time-reversibility
  and dynamical-matrix Hermiticity / ASR zero-mode theorems in `formal/BaandiMath/`.
