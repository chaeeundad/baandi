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

- **SCF Physics + Producer Fingerprint (`scf_id = "scf_<sha256[..16]>"`)**: SHA-256 of canonical JSON containing IEEE-754 `u64` bit patterns of the lattice, atoms, sorted UPF SHA-256 + functional, `ecutwfc_ha`, `ecutrho_ha`, `grid_override`, `smooth_grid_override`, resolved SCF k-points & weights, `[symmetry]`, `[xc]`, `[compat]`, `[pseudo]`, `[scf]` thresholds/mixing/profile/initial guesses, driver, and the full [`ProducerIdentity`](#24-strict-producer-identity-policy) (`producer` + `producer_fingerprint_sha256`, **not** `CARGO_PKG_VERSION` alone). Post-SCF tables (`[bands]`, `[dos]`, `[output]`, `[workflow]`), `system.name`, timestamps, and hostnames are excluded.
  - Identical SCF physics and **identical compiled binary** across stages (`bands` + `dos`) or across post-SCF named samples (`dos_sigma_ev`) yield the **same `scf_id`** and execute SCF **once**.
  - Differing `ecutwfc_ry`, `kgrid`/k-SCF, UPF bytes, structure, XC, SCF tolerance, or **different solver builds** (even with the same `CARGO_PKG_VERSION`) produce a **distinct `scf_id`** and never silently reuse a mismatched cache entry.
- **Immutable Content-Addressed Cache (`<cache_dir>/<scf_id>/`, default `<output.directory>/.workflow-cache`)**:
  - Commits `density.bin` first, then `scf_state.json` (`schema_version = 2`, `kind = "baandi_workflow_scf_state_v2"`, `producer`, `producer_fingerprint_sha256`, `certified = true`) via atomic temp + `fsync` + `rename`. Refuses symlinks, hard links, and conflicting overwrites.
  - On reuse (`workflow.cache = "reuse"`), checks schema version/kind **before** strict deserialization (so legacy `baandi_workflow_scf_state_v1` `code_version`-only manifests fail closed with an actionable upgrade diagnostic), then verifies non-symlink regular files, strict JSON schema (`deny_unknown_fields`), `producer_fingerprint_sha256`, exact same-build `ProducerIdentity` equality, `scf_id`, `scf_fingerprint_sha256`, `certified == true`, exact `density.bin` byte length, finiteness of all values, and `sha256(density.bin) == density_sha256`. Any corruption, legacy schema, unknown provenance, or producer mismatch **fails closed** (exit 5); entries are never silently ignored or recomputed over.
  - `workflow.cache = "off"` still deduplicates identical `scf_id` states in memory within one run without reading or writing `cache_dir` (and remains usable on source-archive builds without `.git` metadata).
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

### 2.4 Strict Producer Identity Policy

Same semver (`CARGO_PKG_VERSION`) can span different commits, dirty edits, compile-time Cargo features, numerical backends, or compiler builds. Persistent cross-run caching therefore never keys on `CARGO_PKG_VERSION` alone; instead every plan, result, and cached artifact embeds `dft_cli::workflow::ProducerIdentity` (`producer_schema_version = 1`):

| Field | Source | Purpose |
|---|---|---|
| `package_name`, `package_version` | `CARGO_PKG_NAME`, `CARGO_PKG_VERSION` | Package & semver baseline |
| `git_commit` | `build.rs` `DFT_GIT_COMMIT` (40 lowercase hex) | Exact source commit |
| `source_tree_state` | `build.rs` `DFT_GIT_STATE` (`"clean"` \| `"dirty"` \| `"unknown"`) | Clean commit vs modified working tree vs detached archive |
| `features` | `build.rs` `DFT_CARGO_FEATURES` (canonical sorted non-default features) | Compile-time feature isolation (`dgemm-timers`, `dftd3`, `mkl`, `mpi`, etc.) |
| `backend` | `dft_numerics::MKL_BACKEND` (`"mkl"` \| `"faer"`) | Dense linear-algebra backend |
| `target`, `profile`, `rustc_version` | `build.rs` `TARGET`, `PROFILE`, `DFT_RUSTC_VERSION` | Target triple, build profile, toolchain |
| `executable_sha256` | Live streaming SHA-256 of `std::env::current_exe()` (no sidecar trust) | Strict **same-build** binary binding |

**Clean commit, dirty tree, feature, external-runtime, and unknown-provenance rules:**

1. **Same-build reuse (verified pure-Rust `faer` builds)**: A cached artifact at `<cache_dir>/<scf_id>/` is reusable **only** when every field of `manifest.producer` matches the running binary (`validate_same_producer`), `producer_fingerprint_sha256` matches `producer.fingerprint_sha256()`, and the build links no unverified external dynamic numerical/parallel runtime. Two distinct builds running identical TOML + UPF against the same `--cache-dir` compute distinct `scf_id`s and never silently reuse each other's SCF.
2. **Unverified external dynamic runtimes (`mkl` / `dgemm-timers` / `mpi`)**: Builds compiled with optional dynamic Intel MKL (`libmkl_*.so` via `dft-mkl/build.rs`) or dynamic Open MPI (`libmpi.so` via `dft-mpi/build.rs`) resolve external numerical/parallel shared libraries at load time outside `executable_sha256`. Cross-invocation persistent SCF caching is conservatively **disabled** even for the exact same executable/hash:
   - In-memory SCF sharing within a single invocation (`SCF -> Bands + DOS` and same-physics samples) remains enabled (1 SCF per invocation).
   - No `<cache_dir>/<scf_id>/` entry is written, an explicit warning is printed to `stderr`, `persistent_cache_disabled_reason` is recorded in `workflow_plan.json` / `workflow_result.json`, and a second identical invocation runs SCF fresh.
   - Any **pre-existing** entry at `<cache_dir>/<scf_id>/` (including a crafted entry with the same `executable_sha256`) **fails closed** (exit 5); it is neither reused nor overwritten.
3. **Scope boundary (no full dynamic-dependency-graph claim)**: This is a minimal conservative gate for BAANDI's optional external numerical/parallel runtimes (`mkl`, `mpi`), **not** a sweeping fingerprint of the OS, `libc`, `libm`, or dynamic loader graph. Default pure-Rust `faer` builds (`backend = "faer"`, no `mkl`/`mpi`) remain eligible for same-build cross-invocation reuse.
4. **Clean commit (`source_tree_state = "clean"`)**: Qualified for same-build cross-run cache reuse on pure-Rust `faer` builds. Never loads artifacts produced by a dirty build, a different commit, or a different Cargo feature set.
5. **Dirty working tree (`source_tree_state = "dirty"`)**: Strictly isolated by both `source_tree_state = "dirty"` and `executable_sha256`. A dirty pure-Rust `faer` binary may reuse only its **own exact compiled executable** (marked `"source_tree_state": "dirty"` in manifests), and can neither reuse a clean build's artifact nor be reused by a clean build or a subsequent dirty rebuild.
6. **Unknown provenance (`git_commit = "unknown"` or `source_tree_state = "unknown"`)**: Rejected **fail-closed** (exit 5) for persistent cross-run cache (`workflow.cache = "reuse"`), both when reading/writing on disk and before SCF execution. Builds outside git remain usable for zero-compute `validate` / `--plan-only` and in-memory sharing (`workflow.cache = "off"`).
7. **Legacy v1 / tampered artifacts**: Legacy `baandi_workflow_scf_state_v1` (`code_version`-only without `producer`), unknown fields (`deny_unknown_fields`), or tampered `producer` / `producer_fingerprint_sha256` values fail closed (exit 5).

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
  - **Producer Identity Compatibility (shared policy for `%4`)**: Downstream adapters receive `&ProducerIdentity` on both `StageValidationContext::producer` and `StageExecutionContext::producer`, and `StageArtifactRef::producer_fingerprint_sha256` on every upstream artifact. Any persistent cache or handoff manifest authored by `%4` (e.g. Subspace/Wannier/NEGF artifacts) **must** stamp the shared `dft_cli::workflow::ProducerIdentity` + `producer_fingerprint_sha256` and gate cross-run reuse through `dft_cli::workflow::validate_same_producer` (never `CARGO_PKG_VERSION` alone), preserving the same clean/dirty/feature/unknown fail-closed policy across all workflow stages.
  - Registering its adapter into `StageRegistry` at integration time (one explicit registration line + enum variant addition, coordinated after both branches pass independent CI)
