# Shared TOML Workflows & Stage Adapter Contract

Status: **Implemented (Demonstrator v1: `SCF -> Bands` and `DOS`)**, 2026-12-12.

This document specifies:
1. The shared positional TOML entry (`baandi FILE.toml`),
2. The typed, explicit multi-stage workflow engine (`[task] type = "workflow"`, `[workflow]`, `baandi workflow`),
3. The source-grounded inventory of all currently supported multi-stage task families (**Implemented vs Planned**), and
4. The generic stage adapter contract (`WorkflowStageAdapter` / `StageRegistry`) shared between the core workflow dispatcher and external task-family sessions (specifically session `%4` for NEGF transport).

---

## 1. Entry-Point Equivalence (`baandi FILE.toml`)

All single-entry invocations resolve through `crates/dft-cli/src/task.rs` and `crates/dft-cli/src/main.rs::single_entry`:

| Invocation | Behavior |
|---|---|
| `baandi` | Reads `input.toml` in the working directory and runs `[task] type` (default `"scf"`), or attaches to a running job's live view (`watch`). |
| `baandi -i FILE.toml` / `baandi --input FILE.toml` | Reads `FILE.toml` and runs `[task] type`. |
| `baandi FILE.toml` | Positional alias of `baandi -i FILE.toml`. Fail-closed: rejects combining positional `FILE.toml` with `-i/--input`, rejects combining with subcommands, and rejects unrecognized non-`.toml` non-file arguments (preventing mistyped subcommands from being silently treated as inputs). |
| `baandi <subcommand> FILE.toml ...` | Explicit alias subcommand (`run`, `bands`, `dos`, `workflow`, `relax`, `md`, `phonon`, etc.); ignores `[task]` and uses the same underlying engine. |

All existing `[task] type = "bands"` and `type = "dos"` inputs, overrides, defaults, and units remain unchanged.

---

## 2. Typed Multi-Stage Workflow Demonstrator v1 (`SCF -> Bands` and `DOS`)

### 2.1 Normalized Plan Parity (TOML == CLI)

Both `[task] type = "workflow"` + `[workflow]` in TOML and `baandi workflow INPUT.toml --stages scf,bands,dos` produce the **same** `NormalizedWorkflowPlan` (`schema_version = 1`, `kind = "baandi_workflow_plan_v1"`) and execute through the **same** single engine functions (`dft_cli::bands::execute_with_scf`, `dft_cli::dos::execute_with_scf`):

- **No duplicate numerical engines**: standalone `baandi bands` / `baandi dos` and workflow `bands` / `dos` stages call the identical `execute_with_scf(&ctx, &scf)` functions.
- **Zero-compute preflight**:
  - `baandi validate workflow.toml --json` validates the base config, `[task]` consistency, DAG acyclicity, every stage override, every named sample, and unsupported-combination guards without running SCF or NSCF, embedding `workflow_plan` in the JSON report.
  - `baandi workflow INPUT.toml [--stages scf,bands,dos] --plan-only [--json]` prints the exact `NormalizedWorkflowPlan` with zero compute.
- **Conflict guard**: CLI `--stages` cannot be combined with an existing `[workflow]` table in the input TOML (fail-closed exit 1).

### 2.2 Deterministic IDs, Immutable Certified SCF Cache, and Distinct Outputs

- **SCF Physics Fingerprint (`scf_id = "scf_<sha256[..16]>"`)**: SHA-256 of canonical JSON containing IEEE-754 `u64` bit patterns of the lattice, atoms, sorted UPF SHA-256 + functional, `ecutwfc_ha`, `ecutrho_ha`, `fft_grid`, resolved SCF k-points & weights, `[symmetry]`, `[xc]`, `[compat]`, `[pseudo]`, `[scf]` thresholds/mixing/profile, driver, backend (`mkl`/`faer`), and crate version. Post-SCF tables (`[bands]`, `[dos]`, `[output]`, `[workflow]`), `system.name`, timestamps, and hostnames are excluded.
  - Identical SCF physics across stages (`bands` + `dos`) or across post-SCF named samples (`dos_sigma_ev`) yield the **same `scf_id`** and execute SCF **once**.
  - Differing `ecutwfc_ry`, `kgrid`/k-SCF, UPF bytes, structure, XC, or SCF tolerance produce a **distinct `scf_id`** and never reuse a mismatched cache entry.
- **Immutable Content-Addressed Cache (`<cache_dir>/<scf_id>/`, default `<output.directory>/.workflow-cache`)**:
  - Commits `density.bin` first, then `scf_state.json` (`kind = "baandi_workflow_scf_state_v1"`, `certified = true`) via atomic temp + `fsync` + `rename`. Refuses symlinks, hard links, and conflicting overwrites.
  - On reuse (`workflow.cache = "reuse"`), verifies non-symlink regular files, strict JSON schema, `scf_id`, `scf_fingerprint_sha256`, `certified == true`, exact `density.bin` byte length, finiteness of all values, and `sha256(density.bin) == density_sha256`. Any corruption or mismatch **fails closed** (exit 5); corrupted entries are never silently ignored or recomputed over.
  - `workflow.cache = "off"` still deduplicates identical `scf_id` states in memory within one run without reading or writing `cache_dir`.
- **Explicit Named Samples (No Implicit Cartesian Expansion)**:
  - Each `[[workflow.samples]]` entry executes once into `<output.directory>/samples/<sample.id>/stages/<stage.id>/` (or `samples/<sample.id>/<output_subdir>/`).
  - Supported typed overrides preserve exact top-level units: `ecutwfc_ry` (Ry), `kgrid`, `bands_nbands`, `bands_points_per_segment`, `dos_kgrid`, `dos_sigma_ev` (eV), `dos_spacing_ev` (eV), `dos_nbands`.
  - Override precedence is explicit and deterministic: `base TOML < sample override < stage override`.
  - All output paths are checked globally unique and disjoint from `cache_dir` before compute starts.

### 2.3 Qualified Scope & Fail-Closed Exclusions (Workflow v1)

Workflow v1 is qualified **strictly** for single-rank, fixed-occupation, nonmagnetic, pure plane-wave reference SCF → `bands` and `dos`. The following fail closed during preflight and execution (no unqualified claims):

- Multi-rank MPI (`world_size > 1`)
- `[hubbard]` (active or declared DFT+U)
- Collinear spin (`[spin] mode = "collinear"`; use standalone `baandi bands` / `baandi dos` for fixed-occupation collinear spin)
- Fermi–Dirac smearing or grand-canonical fixed chemical potential
- `[embedding]`, `[solvation]`, `[mixed_basis]`, and `strict_oracle` driver
- Duplicate stage/sample IDs, missing/unknown/cyclic `depends_on`, stage-specific overrides on wrong stage kinds, path traversal in `output_subdir`, or overlapping `cache_dir`/stage outputs

---

## 3. Source-Grounded Inventory of Multi-Stage Task Families

Audited against `crates/dft-cli/src/{task.rs,config.rs,bands.rs,dos.rs,nscf.rs,dielectric.rs,rpa.rs,subspace.rs,wannier.rs,crpa.rs,relax.rs,md.rs,phonon.rs,ces.rs,workflow.rs}` on `origin/main` (`da501d8a`):

| Family | `[task] type` / CLI alias | Underlying stages & upstream dependency | Qualification / scope notes | Shared `[workflow]` status |
|---|---|---|---|---|
| Ground-state SCF | `scf` / `baandi run` | Single-stage SCF | NC, USPP/PAW, spin, FD, opt-in PW+AO, solvation, embedding, GC-DFT (per capability matrix) | **Implemented** (`kind = "scf"`, v1 single-rank fixed-occ nonmagnetic PW) |
| Band structure | `bands` / `baandi bands` | `Context::load_postscf` → `scf()` → fixed-density path NSCF (`bands::execute_with_scf`) | Fixed occupations, NC/USPP/PAW + nonmagnetic `[mixed_basis]`; rejects FD & `[embedding]` | **Implemented** (`kind = "bands"`, shares certified SCF) |
| Density of states | `dos` / `baandi dos` | `Context::load_postscf` → `scf()` → fixed-density weighted MP NSCF (`dos::execute_with_scf`) | Fixed occupations, NC/USPP/PAW + nonmagnetic `[mixed_basis]`; rejects FD & `[embedding]` | **Implemented** (`kind = "dos"`, shares certified SCF) |
| Many-band NSCF (R1) | `nscf` / `baandi nscf` | `Context::load_postscf` → `scf()` → `refscf::nscf::nscf_bands` + `nscf_bands_v1` per-k checkpoints | Reference driver, fixed occupations | **Planned** (not yet a `workflow.stages` kind) |
| Dielectric (R2) & RPA (R3) | `dielectric`, `rpa` | `Context::load` → `scf()` → `dft_engine::response` / `response::rpa` (+ `rpa_q_v1` checkpoints) | Fixed occupations, reference driver; rejects `[mixed_basis]` & `[embedding]` | **Planned** |
| Subspace / Wannier90 / cRPA (R4) | `subspace`, `wannier-export`, `crpa` | `Context::load_finite` (`subspace`/`crpa`) or `Context::load` (`wannier-export`) → `scf()` → Loewdin projection / `.win/.eig/.amn/.mmn` / screened U | `subspace` & `crpa` admit fixed or FD; `crpa` experimental, not automatic Hubbard input | **Planned** |
| Ionic / cell relaxation | `relax`, `cell-relax` / `baandi relax` | Iterative SCF + forces/stress loop with `restart.json` | Outer nuclear loop; not a fixed-density post-SCF DAG stage | **Planned** (outer-loop family) |
| Born–Oppenheimer MD | `md` / `baandi md` | Iterative fixed-cell NVE velocity-Verlet SCF + forces + nuclear-only `restart.json` | Phase 1A NC pure-PW, symmetry off, NVE only | **Planned** (outer-loop family) |
| Harmonic phonons | `phonon` / `baandi phonon` | Central FD supercell forces (default) or opt-in primitive-cell DFPT (`method = "dfpt"`) | NC pure-PW, fixed occupations, symmetry off | **Planned** (outer-loop family) |
| DFT-CES / DFT-CES2 | `baandi ces` (not a `[task] type`) | Coupled QM↔LAMMPS grid exchange (`[ces]` + `[md.lammps]`) | Experimental serial `liblammps` coupling | **Out of scope** (separate coupled driver) |
| NEGF quantum transport | `dft-negf` library (Phase 1 `#223`; CLI/adapter owned by `%4`) | Planned upstream `SCF -> Subspace/Wannier -> NEGF` or fixed-Hamiltonian transmission | Currently Rust library only; no released CLI/MCP end-to-end transport yet | **Planned — External Adapter Contract (§4)** |

---

## 4. Generic Stage Adapter Contract (`%4` NEGF Integration Boundary)

To prevent concurrent conflicts in `main.rs`, `schema.rs`, and `workflow.rs`:

- **Shared Workflow Owner (this lane)** owns:
  - `baandi FILE.toml` positional alias and `Command::Workflow` dispatch (`crates/dft-cli/src/main.rs`, `task.rs`)
  - Shared `NormalizedWorkflowPlan`, `WorkflowResult`, deterministic fingerprinting, explicit sample fan-out, immutable cache verification, and `WorkflowStageAdapter` / `StageRegistry` (`crates/dft-cli/src/workflow.rs`)
  - Shared `[workflow]` schema annotations and zero-compute preflight hook (`schema.rs`, `preflight.rs`)
- **NEGF Transport Owner (session `%4`)** owns:
  - Its NEGF-specific config struct/table (`[negf]`) and NEGF numerical adapter (`negf_adapter.rs`) implementing `WorkflowStageAdapter`
  - Declaring its required upstream artifact kind (`UpstreamArtifactKind`, extensible enum for e.g. `SubspaceHr` / `WannierHr` when R4 artifacts are standardized)
  - Validating NEGF-specific options fail-closed inside `WorkflowStageAdapter::validate_stage` and returning canonical stage parameters for `stage_fingerprint_sha256`
  - Executing into `StageExecutionContext::output_dir` without modifying shared cache or dispatcher code
  - Registering its adapter into `StageRegistry` at integration time (one explicit registration line + enum variant addition, coordinated after both branches pass independent CI)
