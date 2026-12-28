# First-Class NEGF TOML Workflow Design Specification (`[task] type = "negf"` + `[negf]`)

- **Status:** Frozen design specification (stacked directly on `#235 -> #236 -> #237`, commit `782ac2e6`).
- **Written by:** `negf-spec-lean` (Antigravity, Lane A specification & documentation).
- **Relates to:** Issue `#222`, ADR `0017`, ADR `0053` (single-entry `baandi`), ADR `0059` (subspace projection), ADR `0060` (Wannier90 interface), ADR `0072` (principal-layer NEGF), Phase 2a (`#235`), Phase 2b (`#236`), Phase 3 (`#237`).
- **Worktree / Branch:** `/Volumes/990-2TB/Develop/baandi-negf-toml-workflow` (`feat/negf-toml-workflow`).

---

## 1. Honest Scope, Ownership Boundary & Two-Commit Architecture

### 1.1 Physical Scope (Qualified Orthonormal Fixed-$H$ Stack Only)
This workflow orchestrates **only** BAANDI's qualified orthonormal fixed-Hamiltonian NEGF stack (`#235 -> #236 -> #237`):
- Native **in-process** plane-wave SCF (requiring certified, converged SCF) + atomic-orbital Löwdin `subspace` projection (`dft-engine`) producing exact-precision `RealSpaceHamiltonian` $H(\mathbf{R})$ (Hartree a.u.) and Wannier90 `*_hr.dat` interop files (eV);
- Verified two-terminal separate-supercell junction assembly (`dft-negf` Phase 2b: Frobenius-optimal global scalar alignment, fail-closed $H_{00} / H_{01} / \text{range} / \text{wrap}$ verification);
- Explicit named postprocessing runs (`[[negf.runs]]`) computing either zero-bias coherent Caroli transmission $T(E)$ (`kind = "transmission"`, Phase 2b) OR fixed-Hamiltonian finite-bias Landauer–Büttiker current $I(V)$ and differential conductance $dI/dV$ (`kind = "iv"`, Phase 3, `model = "fixed_h_landauer_non_self_consistent"`).

Explicit non-claims (NOT implemented or depended on here):
- Self-consistent 1D or 3D Poisson–NEGF electrostatics (`#238` / Stage 4D);
- Non-orthogonal overlap $S(\mathbf{R}) \ne I$ or collinear/non-collinear/SOC spin transport (`#240` / Stage 4A–4B);
- Bulk Boltzmann transport (`#185` / `#239` — note: flat `[transport]` is strictly reserved for Boltzmann and is **never** repurposed by NEGF!);
- Any non-NEGF multistep workflow (`SCF -> bands + DOS`, etc. — documented strictly as a future roadmap in §5, NOT rewritten or claimed here).

### 1.2 Shared Dispatcher Ownership Boundary & Two-Commit Split
Shared CLI dispatcher and single-cell schema files (`main.rs`, `config.rs`, `task.rs`, `schema.rs`, `docs/cli.md`, `docs/reference/input-schema.json`, `docs/reference/input-keys.md`, `docs/reference/agent-capabilities.md`) are owned by the shared dispatcher effort (Agent `%7`). To guarantee zero merge conflict and trivial rebase:
- **Commit 1 (Core NEGF driver + tests + NEGF-only docs — ZERO edits to shared dispatcher/schema/CLI docs):**
  - `crates/dft-cli/src/negf_workflow.rs` (sharing P2b/P3 execution kernels with `negf.rs`; `baandi negf-bulk`, `baandi negf-device`, `baandi negf-iv` stay 100% preserved)
  - `crates/dft-cli/src/lib.rs` (single `pub mod negf_workflow;` export)
  - `crates/dft-cli/tests/negf_workflow.rs`
  - `docs/research/negf-toml-workflow-design.md` and `docs/reference/negf-workflow.md`
- **Commit 2 (Isolated minimal local wiring commit — trivially droppable/rebasable once shared dispatcher lands):**
  - `crates/dft-cli/src/subspace.rs`: `pub(crate) fn run_in_process_for_negf` (native in-process SCF + subspace execution, zero recursive subprocess shell-out)
  - `crates/dft-cli/src/main.rs`: accept optional positional `input_file: Option<PathBuf>` as alias of `-i`/`--input` (rejecting conflicting `-i` + positional via singular-source validation), preserve default `input.toml` and `baandi -i FILE`, and route **explicitly** on `[task] type = "negf"` (never guessing from table presence!) to `dft_cli::negf_workflow::execute_from_toml`. All other tasks remain 100% untouched.

Primary user invocation is therefore BAANDI's uniform TOML-driven single-entry pattern:
```sh
baandi transport-gnr.toml          # positional TOML alias of -i
baandi -i transport-gnr.toml       # explicit -i flag
baandi                             # default input.toml in cwd
```
Passing both `-i FILE` and a positional `FILE` fails closed with a singular-source error.

### 1.3 Narrow Adapter API for Shared Dispatcher Integration (`negf_workflow.rs`)
`crates/dft-cli/src/negf_workflow.rs` exposes a minimal, stable boundary so the shared dispatcher (`%7`) can plug in with zero coupling to NEGF internals:
```rust
pub fn parse_task_type(toml_text: &str) -> Result<Option<String>, WorkflowError>;
pub fn validate_workflow_file(path: &Path) -> Result<ValidatedWorkflow, WorkflowError>;
pub fn execute_from_toml(
    path: &Path,
    provider: &mut dyn SubspaceProvider,
) -> Result<WorkflowInvocationReport, WorkflowError>;
pub fn negf_workflow_json_schema() -> serde_json::Value;
```
- `parse_task_type` inspects **only** explicit `[task].type` (never guessing from presence of `[negf]` or any other table).
- `SubspaceProvider` enables both native in-process production execution (`InProcessSubspaceProvider`, zero subprocess shell-out) and deterministic mock/counting providers in unit tests (proving `provider_calls == 0` under `mode = "reuse"`).

---

## 2. Strictly Typed Disjoint TOML Schema (`[task] type = "negf"` + `[negf]`)

Top-level document structure (every struct and nested table enforces `#[serde(deny_unknown_fields)]`):
```rust
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NegfWorkflowDocument {
    pub task: NegfTaskHeader,   // requires task.type == "negf"
    pub negf: NegfSpec,         // #[serde(tag = "mode", rename_all = "snake_case")]
}

#[derive(Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum NegfSpec {
    Run(NegfRunSpec),
    Reuse(NegfReuseSpec),
}
```
Flat `[transport]` is **never** accepted at top level (reserved for Boltzmann `#185`). All physical transport controls are **explicit and required** (zero silent physical defaults for `eta`, `k_perp`, `energy_unit`, `spin_degeneracy`, `axis`, `wrap_around`, `alignment`, `energy_frame`, or `symmetric_leads`). Relative file and directory paths resolve against the workflow TOML's parent directory.

### 2.1 `[task]` Header (`NegfTaskHeader`)
- `type = "negf"` (required; any other value fails closed before touching NEGF logic).

### 2.2 `[negf]` with `mode = "run"` (`NegfRunSpec`)

| Table / Key | Type | Required | Semantics & Fail-Closed Rules |
| --- | --- | --- | --- |
| `negf.mode` | `"run"` | Yes | Selects DFT-backed + cache-producing workflow. |
| `negf.work_dir` | `PathBuf` | Yes | Workflow root directory holding `.negf.lock`, `cache/`, and `runs/`. |
| `negf.dft.left` | `PathBuf` | Yes | Path to left-lead BAANDI DFT + `[subspace]` TOML. |
| `negf.dft.right` | `Option<PathBuf>` | Conditional | If `symmetric_leads = false`: **required** (else fail closed). If `symmetric_leads = true` and omitted: reuses `left` with zero duplicate SCF. If `symmetric_leads = true` and present: verifies identical canonical DFT TOML + UPF content hashes to `left` (reusing `left` only when identities match; otherwise fails closed!). |
| `negf.dft.symmetric_leads` | `bool` | Yes | Explicit lead symmetry declaration. |
| `negf.dft.device` | `PathBuf` | Yes | Path to device-supercell BAANDI DFT + `[subspace]` TOML. |
| `[negf.junction]` | `JunctionConfig` | Yes | See §2.4. |
| `[[negf.runs]]` | `Vec<NamedTransportRun>` | Yes (non-empty) | Explicit list of named postprocessing runs / sweep cases (see §2.5). **NO implicit Cartesian expansion!** |

### 2.3 `[negf]` with `mode = "reuse"` (`NegfReuseSpec`)

| Table / Key | Type | Required | Semantics & Fail-Closed Rules |
| --- | --- | --- | --- |
| `negf.mode` | `"reuse"` | Yes | Selects strictly DFT-free transport re-run (`dft_invoked` is structurally `false`). |
| `negf.work_dir` | `PathBuf` | Yes | Existing workflow root containing verified `cache/`. |
| `negf.cache_key` | `Option<String>` | No | Explicit 64-hex SHA-256 cache key; when omitted, resolves verified `<work_dir>/cache/active.json` (fails closed if missing, corrupt, or ambiguous). |
| `[negf.junction]` | `JunctionConfig` | Yes | Validated against cached `H(R)` dimensions and projected basis metadata. |
| `[[negf.runs]]` | `Vec<NamedTransportRun>` | Yes (non-empty) | Explicit named runs reusing the common verified upstream `H(R)`. |
| `[negf.dft]` | **FORBIDDEN** | — | Structurally absent from `NegfReuseSpec`; rejected fail-closed by `deny_unknown_fields`. |

### 2.4 `[negf.junction]` (`JunctionConfig`)

| Key | Type / Allowed Values | Required | Semantics |
| --- | --- | --- | --- |
| `axis` | `"a0" \| "a1" \| "a2"` | Yes | Primitive lattice transport axis (`TransportAxis::A0/A1/A2`). |
| `wrap_around` | `"cut_periodic_boundary" \| "zero_all_inter_supercell"` | Yes | Maps to `WrapAroundPolicy::CutPeriodicBoundary` / `ZeroAllInterSupercell`. |
| `alignment` | `"shift_device_to_leads" \| "none"` | Yes | `"shift_device_to_leads"` -> `AlignmentMode::AutoScalar`; `"none"` -> `AlignmentMode::FixedScalar { delta_e_left: 0.0, delta_e_right: 0.0 }`. |
| `energy_frame` | `"left_lead" \| "device"` | Yes | Maps to `EnergyFrame::LeftLead` / `EnergyFrame::DeviceSupercell`. |
| `require_symmetric_shift_ha` | `Option<f64>` | No | Optional fail-closed guard `|Delta E_L - Delta E_R| <= tol` in Ha (valid only with `alignment = "shift_device_to_leads"`). |
| `[negf.junction.packing]` | `{ max_layer_cells: usize, max_dropped_norm_ha: f64 }` | No | Opt-in principal-layer truncation; omitted -> `PackingPolicy::Exact` (zero dropped terms). |
| `[negf.junction.mapping]` | `{ left_outer, left_inner, central, right_inner, right_outer: Vec<usize> }` | No | Explicit 0-based 5-block orbital partition; omitted -> `DeviceMapping::contiguous_from_lead_dims`. |
| `[negf.junction.tolerances]` | `{ preset?: "dft" \| "exact", tol_h00?, tol_h01?, tol_range?, tol_wrap?, hermiticity_tol? }` | No | Defaults to `InterfaceTolerances::dft_default()` with optional overrides. |

### 2.5 `[[negf.runs]]` — Explicit Named Runs & Stable Case Identities
Every entry in `[[negf.runs]]` is an explicit, self-contained transport case (no implicit Cartesian products across parameters):
- **Common required fields on every run:**
  - `name: String`: Unique within the file; safe single path segment (`^[A-Za-z0-9][A-Za-z0-9._-]*$`; rejects `.`, `..`, `/`, `\`, empty).
  - `energy_unit: "ev" | "ha"`: Explicit energy unit governing all energies, biases, `eta`, and energy tolerances in this run (converted internally to Hartree a.u. via `dft_units::HARTREE_IN_EV`).
  - `eta: f64`: Retarded broadening (`> 0.0`, finite, in `energy_unit`).
  - `k_perp: [usize; 2]`: Uniform Gamma-centered transverse mesh (`>= 1` each).
  - `spin_degeneracy: u8`: Explicit `1` or `2`.
- **Disjoint transport variant (`kind`):**
  - **`kind = "transmission"`:** Exactly ONE of `energies: Vec<f64>` (non-empty) OR `energy_grid = { min, max, count }` (`count >= 1`, `min <= max`).
  - **`kind = "iv"`:**
    - `fermi_energy: f64` (in `energy_unit`, in `negf.junction.energy_frame`)
    - Temperature: `temperature_k: f64` (`>= 0.0`) XOR (`temperature_left_k: f64` + `temperature_right_k: f64`, both `>= 0.0`)
    - Biases ($\Delta\mu = e V$ in `energy_unit`): `biases: Vec<f64>` (non-empty) XOR `bias_grid = { min, max, count }` (`count >= 1`, `min <= max`)
    - `bias_split: f64` ($\alpha_V \in [0.0, 1.0]$)
    - Optional quadrature controls: `abs_tol` (in `energy_unit`, default `1e-12 Ha`), `rel_tol` (default `1e-10`), `tail_multiplier` (`>= 10.0`, default `40.0`), `max_evaluations` (default `8192`), `breakpoints: Vec<f64>`.
- **Stable deterministic `case_id`:**
  $$\text{case\_id} = \operatorname{SHA256}\big(\text{cache\_key},\, \text{canonical\_junction},\, \text{name},\, \text{canonical\_transport}\big).$$
- **Honest per-run isolation & partial-failure accounting:**
  - Each run writes atomically into `<work_dir>/runs/<name>/` and refuses to overwrite any pre-existing `<work_dir>/runs/<name>/`.
  - Runs execute sequentially in declared order. If run 1 succeeds and run 2 fails (e.g., solver failure, interface tolerance rejection, or pre-existing `<work_dir>/runs/<name2>/` collision):
    - Run 1's committed atomic output directory is **preserved untouched**;
    - Run 2 is recorded in `WorkflowInvocationReport` with `"status": "failed"` and exact error message (leaving no partial temp files in `runs/<name2>/`);
    - The overall invocation report records `"status": "partial_failure"` (or `"failed"` if 0 runs succeeded; `"ok"` **only** when every run succeeded), and the CLI exits **non-zero**!

---

## 3. Immutable Content-Addressed Cache, Provenance & Atomic Locking

### 3.1 On-Disk Layout
```text
<work_dir>/
├── .negf.lock                          # Exclusive O_CREAT | O_EXCL RAII lock
├── cache/
│   ├── active.json                     # Verified pointer { cache_schema_version, producer_identity, producer_fingerprint_sha256, cache_key, bundle_sha256 }
│   └── <cache_key>/                    # Immutable content-addressed Hamiltonian bundle
│       ├── bundle.json                 # Provenance, producer_identity, producer_fingerprint_sha256, certified_scf, cell, orbitals, SHA-256 digests
│       ├── left_hr.json                # Exact-precision 17-digit f64 RealSpaceHamiltonian (Ha)
│       ├── left_hr.dat                 # Wannier90 eV interop file (for baandi negf-device / negf-iv)
│       ├── right_hr.json
│       ├── right_hr.dat
│       ├── device_hr.json
│       └── device_hr.dat
└── runs/
    └── <run_name>/                     # Immutable per-run output directory (one per [[negf.runs]] entry)
        ├── run_summary.json            # case_id, name, status, dft_invoked, producer_identity, producer_fingerprint_sha256, cache_key, bundle_sha256, alignment, outputs
        ├── negf_device.json            # (kind = "transmission")
        ├── negf_device_transmission.csv
        ├── negf_iv.json                # (kind = "iv", model = "fixed_h_landauer_non_self_consistent")
        └── negf_iv.csv
```

### 3.2 Cache Key Provenance Binding (`SHA-256`, `baandi_negf_cache_v2`, `#244`-Aligned Exact-Byte Producer Key)
`cache_key` is the lowercase 64-hex SHA-256 of the canonical JSON object binding:
- `cache_schema_version`: `"baandi_negf_cache_v2"` (legacy `v1` bundles/pointers lacking `producer_identity` or `producer_fingerprint_sha256` are rejected fail-closed with zero stale reuse and zero DFT in `mode = "reuse"`).
- `producer_identity` (`ProducerIdentity`, aligned 1:1 with PR `#244` §4, embedded in `bundle.json`, `active.json`, and `run_summary.json`) plus `producer_fingerprint_sha256 = SHA-256(serde_json::to_vec(&producer_identity))` hashed into `compute_cache_key` and `recompute_bundle_cache_key`:
  - `producer_schema_version`: `1` (`u32`)
  - `package_name`: `env!("CARGO_PKG_NAME")`
  - `package_version`: `env!("CARGO_PKG_VERSION")`
  - `git_commit`: 40-char lowercase hex (`env!("DFT_GIT_COMMIT")`)
  - `source_tree_state`: `"clean" | "dirty" | "unknown"` (`SourceTreeState`, from `env!("DFT_GIT_STATE")` emitted by `crates/dft-cli/build.rs`, tracking both tracked changes and untracked `.rs`/`Cargo.toml`/`Cargo.lock` under `crates/`)
  - `features`: strictly sorted, deduplicated non-default Cargo features (`env!("DFT_CARGO_FEATURES")`), explicitly including transitive `dft_numerics::MKL_BACKEND` (`"mkl"`) and `dft_mpi::MPI_ENABLED` (`"mpi"`) to match merged `#244` (`8be2b3a9`) 1:1
  - `backend`: `"mkl" | "faer"` (`dft_numerics::MKL_BACKEND`)
  - `target`: `env!("DFT_TARGET")`
  - `profile`: `"debug" | "release"` (`env!("DFT_PROFILE")`)
  - `rustc_version`: `env!("DFT_RUSTC_VERSION")`
  - `executable_sha256`: **unconditional** 64-char lowercase hex streaming SHA-256 of `std::env::current_exe()` for **every** build (clean OR dirty — preventing two clean builds of the same commit with different flags, dependencies, or binaries from ever colliding!)
- **Fail-closed `Unknown` provenance & unverified dynamic external runtime gates (`#244` §2.4 & commit `8be2b3a9`):**
  - If `source_tree_state == "unknown"`, `!is_lowercase_hex(git_commit, 40)`, or `!is_lowercase_hex(executable_sha256, 64)`, persistent cross-run caching fails closed **before lock or SCF** in **both** `mode = "run"` and `mode = "reuse"`.
  - **Unverified external dynamic runtimes (`mkl` / `dgemm-timers` / `mpi`):** Cross-run persistent caching is supported **only** for the verified pure-Rust `faer` numerical runtime (`backend == "faer"`, no `mkl`, `dgemm-timers`, or `mpi`). Any build linking unverified dynamically loaded external numerical/communication runtimes (`backend == "mkl"`, or `features` containing `"mkl"`, `"dgemm-timers"`, or `"mpi"`) — as well as any pre-existing cache bundle or pointer stamped with those runtimes — **fails closed before lock or SCF** in **both** `mode = "run"` and `mode = "reuse"` with zero DFT calls (`unverified_external_runtimes()` / `persistent_cache_runtime_block_reason()`).
  - **Honest dynamic-loader boundary:** `executable_sha256` certifies exact executable bytes for the pure-Rust `faer` binary, not full OS / `libc` / `ld.so` system-library hashing; dynamic external math/MPI libraries (`libmkl_*`, `libmpi*`) are excluded fail-closed rather than silently assumed identical across runs.
- `symmetric_leads`: `bool`
- For each component (`left`, `right`, `device`): raw DFT TOML SHA-256, canonical parsed DFT+`[subspace]` config SHA-256, and sorted `{ species, resolved_path, sha256 }` for **every referenced UPF pseudopotential file**.

### 3.3 `bundle.json` Per-Component Verification Record
Records top-level `cache_schema_version`, `cache_key`, `producer_identity`, `producer_fingerprint_sha256`, `symmetric_leads`, and for each of `left`, `right`, `device`:
- `certified_scf: bool` (**must be `true`** on write and on every read)
- `scf_summary` (`converged`, `iterations`, `total_energy_ha`, `verification_status`)
- `projector_fingerprint`, `gauge_kind`, `reference_kind`, `reference_energy_ha`
- `lattice_vectors_bohr` (3×3 cell rows in Bohr)
- `orbitals`: ordered array of `{ index, atom_index, species, position_fractional, orbital_name, l_values, channel_labels }` (cell/axis-independent projected basis metadata & ordering)
- `wigner_seitz_points`, `hr_hermiticity_defect_ha`
- `source_toml_path`, `source_toml_sha256`, `pseudopotentials: [{ species, path, sha256 }]`
- `hr_json_file`, `hr_json_sha256`, `hr_dat_file`, `hr_dat_sha256`

### 3.4 Strict Verification & Zero Stale-Cache Fallback
On **both** `mode = "run"` cache hits AND `mode = "reuse"` loads (whether resolved via `active.json` or an explicit `cache_key`):
1. Verify `expected_producer` itself has valid persistent-cache provenance (`source_tree_state != "unknown"`, 40-hex `git_commit`, 64-hex `executable_sha256`) and carries **no** unverified external dynamic runtimes (`mkl`, `dgemm-timers`, `mpi`).
2. Verify `cache_schema_version == "baandi_negf_cache_v2"` (rejecting legacy `v1` stamps fail-closed).
3. Verify `bundle.producer_identity` (and `pointer.producer_identity` when using `active.json`) carries no unverified external dynamic runtimes (`mkl`/`dgemm-timers`/`mpi`), matches `expected_producer` field-by-field, and matches `producer_fingerprint_sha256`.
4. Verify `bundle.json` SHA-256 against `active.json` (when using `active.json`), internal `bundle.cache_key == cache_key`, and recomputed `recompute_bundle_cache_key(&bundle) == cache_key`.
5. Verify `certified_scf == true` on `left`, `right`, and `device`.
6. Verify SHA-256 of every cached `*_hr.json` and `*_hr.dat` matches `bundle.json`.
7. Verify every recorded source DFT TOML and every recorded UPF file still exists and matches its recorded SHA-256.

Changing the producer build (different executable bytes `executable_sha256`, git commit, source-tree state, active feature/backend set, target, profile, or `rustc` version) or modifying any DFT TOML or UPF file causes `mode = "run"` to fork a **new** `cache_key` (fresh in-process DFT; leaving prior cache entries intact) and causes `mode = "reuse"` to **fail closed** with zero new DFT. Any unverified dynamic runtime (`mkl`/`dgemm-timers`/`mpi`), `Unknown` provenance, legacy `v1` stamp, tampered `producer_fingerprint_sha256`, corrupted/truncated file, `certified_scf = false`, missing cache, or existing `<work_dir>/runs/<name>/` fails closed cleanly with zero DFT in `mode = "reuse"`.

### 3.5 Exclusive Lock & Atomic Staging
- `<work_dir>/.negf.lock` opened via `create_new(true)` (`O_CREAT | O_EXCL`) with RAII `Drop`.
- New cache entries (`cache/.tmp-*`) and new run directories (`runs/.tmp-*`) write all files, `sync_all()` each file, and atomically `rename()` into place. `active.json` is written atomically via temp file + `sync_all()` + `rename()`.
- `mode = "reuse"` never mutates `<work_dir>/cache/` (passes under `chmod -R a-w <work_dir>/cache`).

---

## 4. Verification Contract (`crates/dft-cli/tests/negf_workflow.rs`)

1. **Commit 1 (library + provider-counted + schema tests):**
   - `parse_task_type` explicit routing (`[task] type = "negf"` only; never guesses from `[negf]` block without `[task]`).
   - `negf_workflow_json_schema()` emits valid JSON Schema Draft 2020-12.
   - Full `mode = "run"` -> `mode = "reuse"` with multiple explicit named `[[negf.runs]]` (both `transmission` and `iv`), verifying `provider_calls == 0` in `reuse`, read-only `cache/`, exact old-CLI parity (`negf-device` / `negf-iv`), stable `case_id`, and byte-for-byte preservation of prior runs.
   - Honest partial failure: 2-run config where run 1 succeeds and run 2 fails -> run 1 preserved atomically, run 2 marked `"failed"`, overall status `"partial_failure"`.
   - All fail-closed checks: DFT TOML mutation, UPF mutation, `*_hr.json` & `bundle.json` tamper, `certified_scf = false`, missing cache in `reuse`, duplicate `name`, `reuse` + `[negf.dft]`, flat `[transport]` rejection, unknown fields, missing explicit `eta`/`energy_unit`/`k_perp`, `symmetric_leads = true` with mismatched `right`.
2. **Commit 2 (compiled `baandi` CLI binary end-to-end tests):**
   - Real plane-wave SCF + NSCF + Löwdin `subspace` (synthetic UPF) invoked via `baandi workflow.toml`, `baandi -i transport-alt.toml`, and default `input.toml` in cwd.
   - Singular-source conflict rejection (`baandi -i a.toml b.toml` fails closed).
   - Non-zero CLI exit code on `"partial_failure"` while preserving succeeded run 1 outputs.

---

## 5. General Multistep DAG / Reuse / Named-Sweep Roadmap (Future Work — NOT Implemented Here)

> **Honesty boundary:** This PR implements **ONLY** `[task] type = "negf"` (`crates/dft-cli/src/negf_workflow.rs`). It does **NOT** rewrite `baandi run`, `bands`, `dos`, `nscf`, `dielectric`, `rpa`, `subspace`, `phonon`, or Boltzmann tasks, and makes **zero** claim that other multistep tasks support DAG reuse today.

The architecture established here is intentionally designed as a reusable pattern for future multistep BAANDI workflows (such as `SCF -> bands + DOS`, `SCF -> NSCF -> dielectric / RPA`, or `SCF -> subspace -> cRPA`):
1. **Explicit task dispatch (`[task] type = "<workflow>"`):** Every multistep workflow opts in via an explicit `[task].type` discriminator owned by the shared dispatcher (`%7`), never by inferring intent from table presence.
2. **Disjoint `mode = "run"` vs `mode = "reuse"`:** Separating upstream-producing (`run`) from upstream-consuming (`reuse`) schemas at the type level guarantees that postprocessing sweeps (`bands`, `dos`, `transport`) structurally cannot trigger accidental re-SCF.
3. **Immutable content-addressed upstream cache (`<work_dir>/cache/<cache_key>/`):** Binding `engine_version`, schema version, canonical input TOMLs, UPF SHA-256s, and `certified_scf == true` prevents silent stale-checkpoint reuse across code or pseudopotential changes.
4. **Explicit named `[[<task>.runs]]` with stable `case_id` and honest partial failure:** Instead of opaque implicit Cartesian grids that overwrite a single `results/` folder, each postprocessing target (e.g. `[[electronic.runs]]` with `name = "bands_hse_path"` and `name = "dos_dense_tetra"`) gets an explicit name, deterministic `case_id`, atomic isolated output directory `<work_dir>/runs/<name>/`, and explicit `"ok" | "partial_failure" | "failed"` status accounting.
5. **Narrow adapter interface:** Every future workflow crate/module plugs into the shared dispatcher via the same four-function adapter (`parse_task_type`, `validate_workflow_file`, `execute_from_toml`, `*_json_schema`), keeping single-cell `Config` and existing CLI subcommands cleanly decoupled.
