# NEGF TOML Workflow Reference (`[task] type = "negf"` + `[negf]`)

BAANDI's TOML-driven NEGF workflow orchestrates the qualified **orthonormal fixed-Hamiltonian NEGF transport stack** (Phases 2a, 2b, and 3; Issue `#222`, [ADR 0072](../decisions/0072-negf-phase2-principal-layer-transport.md)) using explicit `[task] type = "negf"` dispatch and strictly disjoint `mode = "run"` / `mode = "reuse"` schemas:

1. **`mode = "run"`**: Executes certified native **in-process** plane-wave SCF + atomic-orbital Löwdin `subspace` projection (zero recursive subprocess shell-out), commits the verified real-space Hamiltonians $H(\mathbf{R})$ into an immutable content-addressed cache `<work_dir>/cache/<cache_key>/`, and executes every explicit named run in `[[negf.runs]]`.
2. **`mode = "reuse"`**: Structurally forbids `[negf.dft]` (`dft_invoked = false`, zero calls to `dft-engine`), verifies the cached bundle and source provenance fail-closed, and executes new explicit named runs in `[[negf.runs]]` into fresh `<work_dir>/runs/<name>/` directories while preserving prior runs byte-for-byte.

> **Physical & Workflow Scope:**
> - Runs **only** the qualified orthonormal fixed-Hamiltonian Caroli/Landauer stack (`fixed_h_landauer_non_self_consistent` for `kind = "iv"`). It does **not** perform self-consistent 1D/3D Poisson–NEGF electrostatics, non-orthogonal overlap $S(\mathbf{R}) \ne I$, spin-orbit coupling, or Boltzmann bulk transport.
> - Implements **only** `[task] type = "negf"` (flat `[transport]` is reserved for Boltzmann and rejected here). Unrelated BAANDI tasks and low-level `baandi negf-bulk` / `baandi negf-device` / `baandi negf-iv` subcommands remain unchanged.

---

## Invocation

```sh
baandi transport-gnr.toml          # positional TOML file (alias of -i)
baandi -i transport-gnr.toml       # explicit -i flag
baandi                             # default input.toml in current directory
```

Input validation only: `baandi validate transport-gnr.toml --json` checks the workflow input; it does not execute DFT, transport or cache reuse.

Passing both `-i FILE` and a positional `FILE` fails closed (singular input source).

---

## Minimal Runnable Example 1: `workflow.toml` (`mode = "run"`)

Every physical control (`symmetric_leads`, `axis`, `wrap_around`, `alignment`, `energy_frame`, `energy_unit`, `eta`, `k_perp`, `spin_degeneracy`) is explicit. Relative paths resolve against the workflow TOML's parent directory.

```toml
[task]
type = "negf"

[negf]
mode = "run"
work_dir = "negf_work"

[negf.dft]
left = "lead.toml"                 # BAANDI DFT + [subspace] TOML for bulk lead
symmetric_leads = true             # Reuses left lead (zero duplicate SCF); omit `right`
device = "device_supercell.toml"   # BAANDI DFT + [subspace] TOML for device supercell

[negf.junction]
axis = "a2"                        # "a0" | "a1" | "a2"
wrap_around = "cut_periodic_boundary"   # or "zero_all_inter_supercell"
alignment = "shift_device_to_leads"     # or "none"
energy_frame = "left_lead"              # or "device"

[[negf.runs]]
name = "baseline_transmission"
kind = "transmission"
energy_unit = "ev"                 # "ev" | "ha"
eta = 1e-7                         # Retarded broadening (> 0) in energy_unit
k_perp = [1, 1]                    # Uniform Gamma-centered transverse mesh [n0, n1]
spin_degeneracy = 2                # 1 or 2
energy_grid = { min = -1.0, max = 1.0, count = 21 }
# Or specify explicit energies instead of energy_grid:
# energies = [-0.5, 0.0, 0.5]
```

For asymmetric leads, set `symmetric_leads = false` and provide `right = "right_lead.toml"`. If `symmetric_leads = true` and `right` is also specified, BAANDI verifies identical canonical DFT TOML and UPF content hashes to `left` and fails closed on any mismatch.

---

## Minimal Runnable Example 2: `transport-alt.toml` (`mode = "reuse"`)

Reuses the verified Hamiltonian cache in the same `work_dir` to run two explicit named postprocessing cases (refined `k_perp` transmission + finite-bias 300 K fixed-$H$ $I(V)$) with **zero DFT** and **zero modification** to `negf_work/runs/baseline_transmission/` or `negf_work/cache/`:

```toml
[task]
type = "negf"

[negf]
mode = "reuse"
work_dir = "negf_work"
# cache_key = "<64-hex-sha256>"    # Optional; defaults to verified negf_work/cache/active.json

[negf.junction]
axis = "a2"
wrap_around = "cut_periodic_boundary"
alignment = "shift_device_to_leads"
energy_frame = "left_lead"

[[negf.runs]]
name = "transmission_dense_k"
kind = "transmission"
energy_unit = "ev"
eta = 1e-7
k_perp = [2, 2]
spin_degeneracy = 2
energies = [-0.5, -0.25, 0.0, 0.25, 0.5]

[[negf.runs]]
name = "iv_300k_dense_k"
kind = "iv"
energy_unit = "ev"
eta = 1e-7
k_perp = [2, 2]
spin_degeneracy = 2
fermi_energy = 0.0                 # In energy_unit, in negf.junction.energy_frame
temperature_k = 300.0              # Or use temperature_left_k + temperature_right_k
bias_split = 0.5                   # Symmetric voltage drop alpha_V in [0, 1]
biases = [-0.4, -0.2, 0.0, 0.2, 0.4]
# Or specify a uniform sweep instead of biases:
# bias_grid = { min = -0.4, max = 0.4, count = 5 }
```

Including `[negf.dft]` in a `mode = "reuse"` file or using flat `[transport]` is a **hard schema error** (`deny_unknown_fields`).

---

## Optional `[negf.junction]` Sub-Tables & `[[negf.runs]]` Overrides

### Optional `[negf.junction]` keys
- `require_symmetric_shift_ha = 1e-3`: Fail closed if $|\Delta E_L - \Delta E_R|$ exceeds tolerance (valid only with `alignment = "shift_device_to_leads"`).
- `[negf.junction.packing]`: Opt-in principal-layer truncation (omitted -> exact packing, zero dropped terms):
  ```toml
  [negf.junction.packing]
  max_layer_cells = 2
  max_dropped_norm_ha = 1e-4
  ```
- `[negf.junction.mapping]`: Explicit 0-based 5-block orbital partition (omitted -> contiguous partition from lead dimensions):
  ```toml
  [negf.junction.mapping]
  left_outer = [0, 1]
  left_inner = [2, 3]
  central = [4, 5]
  right_inner = [6, 7]
  right_outer = [8, 9]
  ```
- `[negf.junction.tolerances]`: Override Phase 2b interface tolerances (default `preset = "dft"`):
  ```toml
  [negf.junction.tolerances]
  preset = "dft"                   # "dft" | "exact"
  tol_h00 = 1e-3
  tol_h01 = 1e-3
  tol_range = 1e-4
  tol_wrap = 1e-4
  hermiticity_tol = 1e-12
  ```

### Optional `[[negf.runs]]` keys (`kind = "iv"`)
- `abs_tol` (in `energy_unit`, default `1e-12 Ha`)
- `rel_tol` (default `1e-10`)
- `tail_multiplier` (`>= 10.0`, default `40.0`)
- `max_evaluations` (default `8192`)
- `breakpoints` (optional explicit energy breakpoints in `energy_unit`)

---

## Output & Cache Directory Layout

```text
<work_dir>/
├── .negf.lock                          # Exclusive O_CREAT | O_EXCL RAII lock
├── cache/
│   ├── active.json                     # Verified pointer { cache_schema_version, producer_identity, producer_fingerprint_sha256, cache_key, bundle_sha256 }
│   └── <cache_key>/                    # Immutable content-addressed Hamiltonian bundle
│       ├── bundle.json                 # Provenance, producer_identity, producer_fingerprint_sha256, certified_scf, cell, orbitals, SHA-256 digests
│       ├── left_hr.json                # Exact 17-digit f64 RealSpaceHamiltonian (Hartree)
│       ├── left_hr.dat                 # Wannier90 eV interop file (for baandi negf-device / negf-iv)
│       ├── right_hr.json
│       ├── right_hr.dat
│       ├── device_hr.json
│       └── device_hr.dat
└── runs/
    └── <name>/                         # One immutable output directory per [[negf.runs]] entry
        ├── run_summary.json            # case_id, name, status, dft_invoked, producer_identity, producer_fingerprint_sha256, cache_key, bundle_sha256, alignment, outputs
        ├── negf_device.json            # (kind = "transmission")
        ├── negf_device_transmission.csv
        ├── negf_iv.json                # (kind = "iv", model = "fixed_h_landauer_non_self_consistent")
        └── negf_iv.csv
```

---

## Fail-Closed Provenance, Isolation & Partial-Failure Guarantees

- **Strict exact-byte cache key & producer identity binding (`baandi_negf_cache_v2`, aligned with merged `#244` / `8be2b3a9`):** `cache_key` hashes `cache_schema_version` (`"baandi_negf_cache_v2"`), full `producer_identity` (`producer_schema_version = 1`, `package_name`, `package_version`, 40-hex `git_commit`, `source_tree_state` `"clean" | "dirty" | "unknown"`, sorted non-default `features` including transitive `mkl`/`mpi`, `backend` `"mkl" | "faer"`, `target`, `profile`, `rustc_version`, and **unconditional** 64-hex `executable_sha256` of `std::env::current_exe()` for clean and dirty builds alike) + `producer_fingerprint_sha256`, `symmetric_leads`, raw and canonical parsed DFT+`[subspace]` TOMLs for `left`/`right`/`device`, and the SHA-256 of **every referenced UPF pseudopotential file**.
- **Verified pure-Rust `faer` runtime boundary (unverified dynamic `mkl`/`dgemm-timers`/`mpi` fail-closed):**
  - Persistent cross-run caching is enabled **only** for the pure-Rust `faer` numerical runtime. Any build linking unverified dynamic external runtimes (`backend == "mkl"`, or `features` containing `"mkl"`, `"dgemm-timers"`, or `"mpi"`) — and any pre-existing cache entry stamped with those runtimes — **fails closed before lock or SCF** in **both** `mode = "run"` and `mode = "reuse"` with zero DFT calls.
  - Scope honesty: `executable_sha256` binds exact executable bytes of the pure-Rust `faer` binary and makes **no** claim of full OS/`libc` dynamic-loader hashing.
- **Zero stale-cache or cross-build fallback:**
  - Any producer mismatch (different executable bytes, git commit, source-tree state, feature/backend set, target, profile, or `rustc` version) or any modified DFT TOML / UPF file causes `mode = "run"` to compute a **new** `cache_key` (fresh in-process DFT, preserving prior cache entries) and causes `mode = "reuse"` to **fail closed** with zero new DFT.
  - `source_tree_state == "unknown"` (or invalid `git_commit` / `executable_sha256`) fails closed for persistent caching in **both** `mode = "run"` and `mode = "reuse"`.
  - Legacy `baandi_negf_cache_v1` stamps, tampered `producer_fingerprint_sha256`, missing/corrupt/truncated/tampered `bundle.json`/`active.json`/`*_hr.json`/`*_hr.dat`, any `certified_scf != true` record, or any missing cache in `mode = "reuse"` **fail closed** with zero new DFT.
- **Per-run isolation & honest partial failure:**
  - Every `[[negf.runs]]` entry receives a deterministic `case_id = SHA-256(cache_key, canonical_junction, name, canonical_transport)` and its own atomic `<work_dir>/runs/<name>/` directory (existing directories are never overwritten).
  - If run 1 succeeds and run 2 fails, run 1's atomic output is preserved untouched, run 2 is reported as `"failed"` with its exact error, the overall invocation status is `"partial_failure"`, and `baandi` exits non-zero.
- **Full architecture & multistep roadmap:** See [negf-toml-workflow-design.md](../research/negf-toml-workflow-design.md).
