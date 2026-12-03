# ADR 0068: Independent Rust DFT-CES / DFT-CES2 Driver and Runtime LAMMPS Library Loading

- Status: **Proposed** (implements owner development directive 2026-12-01 on branch `trackc/rust-ces-lammps`).
- Scope:
  - Pure-physics DFT-CES / DFT-CES2 coupling operators in `crates/dft-physics/src/ces.rs` (plus provenance comments in `crates/dft-physics/src/embedding.rs`).
  - Runtime LAMMPS shared-library adapter and 4-tier configuration resolver in `crates/dft-lammps` (`src/resolve.rs`, `src/ffi.rs`, `src/registry.rs`, `src/lib.rs`).
  - Pinned LAMMPS release registry (`registry/lammps.json`) and standalone fetcher (`scripts/fetch_lammps.py`).
  - CLI entry points `baandi ces <INPUT> [--config <FILE>]` and `baandi setup lammps` in `crates/dft-cli` (`[md.lammps]` and `[ces]` TOML tables, schema regeneration in `docs/reference/`).
- Relates to: [ADR 0017 (Coupling Commitments)](0017-coupling-commitments.md), [ADR 0048 (Runtime D3 Loading)](0048-dftd3-dispersion.md), [ADR 0064 (QM/MM & DFT-CES Seam)](0064-qmmm-dft-ces-and-subtractive-embedding-seam.md), [dft-ces-provenance-and-lammps-contract.md](../research/extensible-dft/dft-ces-provenance-and-lammps-contract.md), [docs/legal/license-transition-2026-12.md](../legal/license-transition-2026-12.md).

## Context

Track C (ADR 0064) established BAANDI's periodic QM/MM and DFT-CES(2) 3D grid coupling operators inside `dft-physics::embedding` and `dft-engine`, with an outer Python driver in `python/baandi/qmmm.py`. Users running production mean-field solid–liquid interface calculations need:

1. A verified, clean-room **Rust DFT-CES / DFT-CES2** execution path (`baandi ces input.toml`) with explicit source provenance and strict compliance with BAANDI's `AGENTS.md` QE source rules and `GPL-3.0-or-later` license policy.
2. Deterministic, fail-closed **LAMMPS shared library (`liblammps`)** path resolution across project inputs, external config files, user config (`~/.baandi.conf`), and a BAANDI-managed cache, recording the actually loaded path, LAMMPS version, and MPI mode in outputs.
3. Strict **separation of execution and installation**: `baandi ces` never downloads or compiles anything; when no library is configured or cached, it directs the user to `baandi setup lammps`, which prepares a version- and SHA-256-pinned shared library.

## Decision

### 1. Provenance, Clean-Room Implementation, and License Boundary
- **Original references audited** (full details in [dft-ces-provenance-and-lammps-contract.md](../research/extensible-dft/dft-ces-provenance-and-lammps-contract.md)):
  - **DFT-CES (2016)**: Lim, Lee, Kim, *J. Chem. Theory Comput.* **2016**, 12(10), 5088–5099 (`doi:10.1021/acs.jctc.6b00469`); repository `SeungJay/DFT-CES` (`main` @ `08f2242106c0eb4af90c40228c1c986b27353b3e`). Its `License` files state "GNU General Public License" without version or SPDX identifier.
  - **DFT-CES2 (2025)**: Jang, Shin, Lim, Goddard, Kim, *JACS Au* **2025**, 5(4), 2047–2058 (`doi:10.1021/jacsau.5c00176`); repository `dft-ces/dft-ces2` (`main` @ `71b163934b0ba4218f7425fb406e86652504e76d`). No `LICENSE` file is present (`license: null`).
  - Per `AGENTS.md`, Quantum ESPRESSO source and QE `.patch`/`.f90` files were **not read or copied**. Because neither upstream repository carries a verified `GPL-3.0-or-later`-compatible SPDX license declaration, **zero source code is copied or translated**; all Rust modules (`dft-physics::ces`, `dft-physics::embedding`, `dft-lammps`, `dft-cli::ces`) are **independent clean-room implementations** derived solely from the published equations and workflow specifications, with full citations in both docs and module doc comments.
- **Upstream LAMMPS license boundary (`GPL-2.0-only`)**:
  - Upstream `lammps/lammps` is distributed under **`GPL-2.0-only`**, which is incompatible with `GPL-3.0-or-later` for combined binary distribution without a linking exception.
  - Consistent with `docs/legal/license-transition-2026-12.md` §6 (Intel oneMKL) and `AGENTS.md` ("Do not add a linking exception"): BAANDI remains source-only, commits zero LAMMPS binaries or headers, links zero LAMMPS symbols at compile time, and opens the user-supplied `liblammps` at runtime via `libloading` (`ISC`) in isolated crate `crates/dft-lammps` (`unsafe` confined strictly to `src/ffi.rs`). Any future official binary distribution bundling `liblammps` would require separate legal review or process-level IPC isolation.
- **Standard upstream `liblammps` C API (`fix external pf/callback`)**:
  - Rather than requiring custom-patched LAMMPS (`fix_gridforce`, `pair_bjdisp`), BAANDI drives unmodified upstream `liblammps` through its documented `library.h` C API (`lammps_set_fix_external_callback` + `lammps_fix_external_set_energy_global`). The pure-Rust callback evaluates periodic trilinear grid forces ($-q_a \nabla\phi_{\mathrm{QM}}$, 2nd-order induction $+\frac{1}{2}\alpha_b\nabla|\mathbf{E}_{\mathrm{QM}}|^2$, and DFT-CES2 Pauli repulsion $-a_b \nabla\hat{\rho}_{\mathrm{QM}}(\sigma_b)$), TIP4P virtual M-site variational chain-rule force redistribution (`[md.lammps.tip4p]`), Becke–Johnson damped $C_6$ QM–MM dispersion (`[[ces.bj_dispersion]]`), and exact Cloud-In-Cell (CIC) time-averaged MM charge density $\langle\rho_{\mathrm{MM}}\rangle$ (with optional 1D periodic slab dipole correction `[ces.dipole_correction]`), induced polarization density $\langle\mathbf{P}\rangle$, and species number densities $\langle n_b^{\mathrm{MM}}\rangle$ directly on the QM FFT grid, plus optional outer-loop QM ionic relaxation (`ces.qm_relax = true`).
- **Self-contained upstream source pin (`stable_30Sep2026_update1`)**:
  - `registry/lammps.json` and `scripts/fetch_lammps.py` pin the official upstream LAMMPS `stable_30Sep2026_update1` source tarball (`SHA-256: 60e648992f6edf3c47e2093a1c0a0bcce42fb89b7ac4370f15ab56abc0b0eea6`) and build a self-contained `liblammps` (`make serial mode=shared` with `MOLECULE`, `KSPACE`, `RIGID`) with zero third-party dynamic library dependencies beyond standard OS C/C++ runtimes (verified via `otool -L` on macOS arm64).

### 2. Four-Tier `library_path` Resolution and Fail-Closed Policy (`dft-lammps`)
`library_path` is resolved in strict priority order:
1. Input file `[md.lammps].library_path` (relative paths resolved against the input file's parent directory).
2. External config file `--config <FILE>` (`[md.lammps].library_path` or `[lammps].library_path`; relative paths resolved against `<FILE>`'s parent directory).
3. User configuration `~/.baandi.conf` (`[md.lammps].library_path` or `[lammps].library_path`; relative paths resolved against the directory containing `~/.baandi.conf`).
4. BAANDI managed cache (`$XDG_CACHE_HOME/baandi/lammps/<pin_id>/lib/<liblammps>` or `~/.cache/baandi/lammps/...`, verified via `manifest.json`).

**Strict no-silent-fallback contract**:
- The first tier (1, 2, or 3) that declares `library_path` is authoritative. If that path does not exist, fails `dlopen`, misses required `library.h` symbols, or has an incompatible MPI mode, BAANDI **fails immediately** without probing lower tiers, reporting both the exact configuration source (tier, file path, raw value) and the underlying error reason.
- On every successful run, BAANDI records `library_path` (resolved canonical path), `library_source`, `version` / `version_code` (`lammps_version`), and `mpi_mode` (`serial` / `mpi`, from `lammps_config_has_mpi_support`) in `results.json`.

### 3. Separation of Execution (`baandi ces`) and Setup (`baandi setup lammps`)
- `baandi ces input.toml [--config FILE] [--output-dir DIR]` executes the coupled QM↔MD DFT-CES / DFT-CES2 workflow. It **never** performs network downloads or compilation.
- If no `library_path` is configured and no verified library exists in the BAANDI managed cache, `baandi ces` exits with a clear error pointing the user to `baandi setup lammps` (and listing alternative configuration options).
- `baandi setup lammps [--mpi | --serial] [--cache-dir DIR] [--verify-only] [--offline] [--yes]` reads the pinned, SHA-256-checked release table (`registry/lammps.json`, mirroring `registry/pseudopotentials.json` and `scripts/fetch_dftd3.py`), prints the `GPL-2.0-only` notice and pinned checksums, and populates/verifies the managed cache only when explicitly invoked by the user.

## Consequences

- `Cargo.toml` and `ownership.toml` register `crates/dft-lammps` (reusing `libloading = "0.8"` already locked for `dft-dispersion`; zero new third-party Rust crates added).
- `dft-engine` and all non-CES `baandi` subcommands remain completely unaffected (`dft-engine` does not depend on `dft-lammps`).
- `docs/reference/input-schema.json` and `docs/reference/input-keys.md` are regenerated with the optional `[md]` and `[ces]` tables so `tests/schema.rs` passes cleanly.
