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
2. **Phase 1A — Fixed-Cell Born-Oppenheimer MD (#209):**
   - Microcanonical (`NVE`) symplectic Velocity Verlet integrator at fixed cell.
   - Initial velocity specification (explicit or deterministic seeded
     Maxwell-Boltzmann with optional COM momentum removal).
   - Kinetic energy, potential energy, total energy, instantaneous temperature,
     COM drift, trajectory (`trajectory.extxyz`, `md.csv`, `results.json`), and
     identity-checked nuclear-only restart (`restart.json`).
   - **Nuclear-only restart contract:** `restart.json` (`v2`) / `MdRestart`
     persists latest nuclear state (`r`, `v`, `F`, masses, conserved observables,
     running summary statistics, and stream watermarks) only; the electronic
     `IonicSeed` is not persisted across process restarts. With the default `warm_start = true`, resuming via
     `--resume` / `MdDriver::from_restart` executes a fresh (cold) SCF on the
     first resumed step and then re-acquires the electronic seed for subsequent
     steps (continuing within SCF-accuracy budgets). Bit-exact split-resume
     continuity across process restarts is reserved strictly for qualified
     `warm_start = false` fixtures (or in-memory
     `MdDriver::from_restart_with_seed`).
   - **Stage A — Bounded `O(N_atoms)` Checkpoint (`v2`) & Append-Only Streamed Outputs
     (branch `feat/md-bounded-checkpoint-v2`):**
     Replaces Phase 1A's full-history JSON rewrite with constant-size `O(N_atoms)`
     per-step persistence and `O(1)` memory overhead:
     - `dft_engine::md::MdSummaryAccumulator` maintains exact running conservation
       and thermal summary statistics incrementally without holding frame history in RAM.
     - `restart.json` (`MD_CLI_RESTART_VERSION = 2`) stores only the latest accepted
       nuclear state, `running_stats`, and `(bytes, sha256)` stream watermarks using
       direct lossless binary64 serialization (zero `serde_json::Value` DOM explosion),
       still bounded at `MAX_RESTART_BYTES` (`512 MiB`) before atomic replacement.
     - **Explicit fail-closed rejection of legacy `v1` checkpoints:** `load_restart_with_limit`
       rejects legacy `version 1` full-history `restart.json` files fail-closed with an
       explicit `version 1` vs `version 2` migration error and never silently mutates
       or rewrites legacy files. Keep existing v1 runs and their original
       executable if continuation is needed; use a separate output directory for
       new v2 runs. No converter is provided. Consumers of the old embedded
       trajectory must read `md.csv` and `trajectory.extxyz` instead; v2
       `results.json` exposes summary, latest-frame and stream metadata only.
     - `md.csv` and `trajectory.extxyz` are written append-only with incremental
       `sha2::Sha256` hashing (`O(N_atoms)` per step, `O(1)` RAM) using a strict
       two-phase commit order (`stream append + flush/sync` -> bounded atomic
       `restart.json` -> lightweight `results.json` `schema_version = 2` with
       `summary`, `latest_frame`, and `streams` metadata, rolling back streams if
       `restart.json` write fails).
     - Fail-closed `--resume` recovery verifies both streams exist as regular
       non-symlink, non-hardlinked files, checks `actual_len >= watermark_bytes`,
       stream-hashes `[0..watermark_bytes]` in `64 KiB` chunks for both files before
       mutating anything, and only after both prefix hashes pass truncates any torn
       uncommitted trailing bytes strictly to the watermark.
     - Optional binary electronic `IonicSeed` sidecar (for warm-start preservation
       across process restarts) remains deferred to a follow-up stage.
   - VDD gates: analytic harmonic oscillator, time-reversibility, `dt` halving
     `O(dt^2)` error scaling, SCF-failure state immutability, separate cold-start
     bit-exact (`warm_start = false`) and default nuclear-only (`warm_start = true`)
     split-resume checks on `v2` checkpoints + streamed outputs, 10,000-step 32-atom
     flat-size & flat-RSS streaming gate, forced-stop / torn-append / corruption /
     oversize-rollback / legacy-`v1`-rejection fail-closed matrix, and small
     physical NC pure-PW BOMD conservation check.
3. **Phase 1B — Central Finite-Difference Phonons (#210):**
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

### Phase 2+ (Follow-ups, including draft #213)
- **Electronic `IonicSeed` Binary Sidecar:** optional binary sidecar for warm-start
  preservation across process restarts without JSON bloat (complementing Stage A's
  `v2` bounded `O(N_atoms)` checkpoint and append-only streamed outputs).
- **Stage B — Thermostats & Barostats:** `NVT` (Bussi-Donadio-Parrinello CSVR,
  Nosé-Hoover chains, Langevin) and `NPT` variable-cell dynamics.
- **DFPT (Density Functional Perturbation Theory):** extend the merged Sternheimer path to polar LO–TO corrections with Born effective charges and dielectric coupling.
- **Multi-Rank MPI Orchestration:** parallel evaluation across independent
  displacements / multi-rank SCF communicators and distributed trajectory I/O.
- **Additional Physics Combinations:** USPP/PAW, collinear spin, Fermi-Dirac
  metals, DFT+U (post-#78), DFT-D3 dispersion, implicit solvation, QM/MM
  embedding, and crystal-symmetry-reduced displacement generation.
- **Formal Lean 4 Proofs:** Velocity Verlet symplecticity / time-reversibility
  and dynamical-matrix Hermiticity / ASR zero-mode theorems in `formal/BaandiMath/`.
