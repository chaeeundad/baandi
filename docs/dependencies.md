# Dependency inventory

Versions are resolved package versions from [Cargo.lock](../Cargo.lock), checked
against workspace manifests and `cargo metadata --offline --format-version 1`.
License expressions below are metadata declarations, not a legal determination.
The toolchain is Rust 1.99.1, edition 2024, workspace resolver 3.

## Direct production dependencies

| Package | Locked version | Declared license | Consumers |
| --- | --- | --- | --- |
| clap | 4.6.7 | MIT OR Apache-2.0 | dft-cli |
| exmex | 0.21.0 | MIT OR Apache-2.0 | dft-units (all features off) |
| faer | 0.24.4 | MIT | dft-numerics |
| libm | 0.2.16 | MIT | dft-physics, dft-upf |
| libloading | 0.8.9 | ISC | dft-dispersion (optional, feature `dftd3`; ADR 0048), dft-lammps (runtime `dlopen` of user-supplied `liblammps`; ADR 0068) |
| nalgebra | 0.35.0 | Apache-2.0 | dft-basis, dft-geometry, dft-physics |
| ndarray | 0.17.2 | MIT OR Apache-2.0 | dft-basis, dft-numerics, dft-physics |
| ndrustfft | 0.6.2 | MIT | dft-numerics (dev-dependency, test oracle) |
| num-complex | 0.4.6 | MIT OR Apache-2.0 | dft-basis, dft-numerics, dft-physics, dft-solvers |
| pulp | 0.22.3 | MIT | dft-numerics (P48B promotion from transitive, default features off) |
| ratatui | 0.30.2 | MIT | dft-cli (UX1 `baandi watch` terminal UI; default features off, `crossterm` backend; ADR 0053) |
| rayon | 1.12.0 | MIT OR Apache-2.0 | dft-numerics (P10J promotion from transitive) |
| rustfft | 6.4.1 | MIT OR Apache-2.0 | dft-numerics |
| serde | 1.0.229 | MIT OR Apache-2.0 | dft-cli |
| serde_json | 1.0.154 | MIT OR Apache-2.0 | dft-cli |
| sha2 | 0.10.9 | MIT OR Apache-2.0 | dft-cli |
| thiserror | 2.0.21 | MIT OR Apache-2.0 | dft-basis, dft-cli, dft-geometry, dft-numerics, dft-physics, dft-solvers, dft-upf |
| toml | 1.1.8+spec-1.1.0 | MIT OR Apache-2.0 | dft-cli |
| uom | 0.38.0 | Apache-2.0 OR MIT | dft-units (runtime and build) |
| upf | 0.1.1 | MIT OR Apache-2.0 | dft-upf |
| xcx | 0.3.1 | (MIT OR Apache-2.0) AND MPL-2.0 | dft-physics |

`xcx` 0.3.1 is a user-approved normal dependency of `dft-physics` for PBE.
It also cross-checks LDA exchange and provides a loose PW92 correlation sanity
check in tests, not a PZ81 oracle. Its MPL-2.0 component is file-level copyleft
derived from libxc and is now linked into released binaries.
[ADR 0018](decisions/0018-pbe-via-xcx.md) supersedes the dev-only restriction
of ADR 0007. The production LDA-PZ path remains in-tree in `dft-physics`.
Direct external dev-only packages are listed under "Direct dev-only dependencies".

dft-units also uses uom as a build-dependency to preserve its public constant API.
The CLI build script uses std only.
Workspace dev edges additionally include `dft-basis -> dft-numerics` and
`dft-cli -> dft-physics`; all workspace edges are in
[architecture](architecture.md). `dft-units` uses uom with default features disabled and `f64`, `si`, `std` enabled.

## Direct dev-only dependencies

| Package | Locked version | Declared license | Consumers |
| --- | --- | --- | --- |
| jsonschema | 0.63.2 | MIT | dft-cli (dev-dependency, `default-features = false`; INTENT-I1 `tests/schema.rs` validates `examples/**/*.toml` against the generated `docs/reference/input-schema.json`) |

`jsonschema` (Stranger6667/jsonschema, actively maintained, pure Rust, builds on
Apple Silicon) was added on 2026-11-30 as an independent JSON Schema draft
2020-12 validator; the generated schema is not checked by the code that wrote
it. Default features are off, so no HTTP client, TLS or file resolver is built.
It is a test-only edge and is not linked into release binaries. It added 24
package/version entries to the lock file, all with GPL-3.0-or-later compatible
declarations (MIT, MIT OR Apache-2.0, Apache-2.0, MIT-0; `r-efi` 6.0.0 again as
`MIT OR Apache-2.0 OR LGPL-2.1-or-later`), and raised the shared `regex`
1.13.1 -> 1.13.2, `regex-automata` 0.4.18 -> 0.4.19 and `regex-syntax`
0.8.11 -> 0.8.12 (patch releases, required by `jsonschema`). The counts in the
next section predate this addition.

## Transitive inventory and licenses

The unfiltered offline metadata graph contains **343 external package/version
entries** plus nine workspace crates: 17 direct production packages, no direct
external dev-only package, and **326 additional transitive entries**. This includes
development and target-specific resolution, not just libraries linked into a
host release binary. Multiple versions of one crate count separately. In
particular, direct nalgebra is 0.35.0 and direct thiserror is 2.0.21; older
versions in the graph are transitive.

Declared license families are MIT, Apache-2.0, BSD-2-Clause, Zlib, Unlicense,
Unicode-3.0, MPL-2.0 and LGPL-2.1-or-later, with LLVM-exception on some Apache
alternatives. Metadata also contains legacy slash-separated MIT/Apache and
Unlicense/MIT spellings. Unicode appears both alone and in AND expressions.
There are no missing license fields in this graph. The complete list of
copyleft-containing expressions is:

| Package | Expression | Introduced through |
| --- | --- | --- |
| xcx 0.3.1 | `(MIT OR Apache-2.0) AND MPL-2.0` | dft-physics normal dependency |
| r-efi 5.3.0 | `MIT OR Apache-2.0 OR LGPL-2.1-or-later` | dft-numerics -> faer 0.24.4 -> rand 0.9.5 -> rand_core 0.9.5 -> getrandom 0.3.4 -> r-efi |

The r-efi expression offers permissive alternatives; it is not LGPL-only.
The xcx expression includes MPL with AND, rather than offering it as an OR
choice. No GPL-only or LGPL-only expression appears in this metadata snapshot.

## Adoption and offline sources

[ADR 0003](decisions/0003-prefer-general-purpose-libraries.md) requires license,
maintenance and Apple Silicon checks before adopting a numerical library.
[ADR 0004](decisions/0004-backend-libraries.md) selects faer and ndrustfft/rustfft;
[ADR 0005](decisions/0005-small-utility-crates.md) covers geometry and utilities,
[ADR 0007](decisions/0007-xc-and-special-functions.md) XC/special functions,
[ADR 0008](decisions/0008-upf-and-radial-math.md) UPF, and
[ADR 0010](decisions/0010-cli-output-crates.md) checksums and JSON.
The exact metadata license for libm 0.2.16 is MIT; ADR 0007's broader
MIT OR Apache-2.0 description is historical and differs from this package.
The former native adapter was removed; current workspace manifests declare no
LAPACK or Accelerate source-selector crates. The
[backend spike](backend-spike-results.md) is historical evidence, not a current
production dependency list or a general performance guarantee.

Per ADR 0004, Claude fetched and vendored the crates for offline Codex use.
The shared vendored directory is untracked; `vendor/` is ignored in
[.gitignore](../.gitignore). This worktree's local `.cargo/config.toml` replaces
crates.io with `../rust-dft-vendor`, and
[scripts/delegate.sh](../scripts/delegate.sh) configures that shared source for
new worktrees when available. Existing records establish this workflow, but do
not give the original exact vendoring command; none is reconstructed here.
No dependencies or vendor contents were changed for this documentation refresh.

The Python tooling under `scripts/` uses only the standard library and sibling
modules; comparison tools support Python 3.9+ and are invoked with `python3 -I`.
No pip dependency is required. Shell verification uses Cargo; the macOS benchmark
helper uses `/usr/bin/time -l` as documented in [CLI documentation](cli.md).

The project's own license is GPL-3.0-or-later (see `LICENSE` and `NOTICE`;
decided by the user on 2026-11-30). From 2026-11-03 up to commit `998952ca` it
was MIT (notice kept in `LICENSES/MIT.txt`). Dated entries below that call
BAANDI, its crates or its adapters "MIT" describe the state when they were
written; the GPL-3.0-or-later compatibility of every dependency and external
library was re-checked in
[legal/license-transition-2026-12.md](legal/license-transition-2026-12.md).
New dependencies must be GPL-3.0-or-later compatible.

P7A-KPOINTS (ADR 0011): no new dependencies or manifest changes. Bloch sampling
and weighted SCF use the existing geometry, FFT, complex-array and Davidson APIs.


P7U adds uom 0.38.0, already fetched and license-reviewed by Claude. Its enabled
features are `f64`, `si`, `std` (no default features); no serialization or other
storage types are enabled. Its transitive crates are num-traits 0.2.19 and
typenum 1.20.1 (both MIT OR Apache-2.0), plus num-traits' build dependency
autocfg 1.5.1 (MIT OR Apache-2.0). These transitive packages were already present.
The pure-Rust implementation needs no system library or FFI; offline host gates
exercise Apple Silicon support. See ADR 0012 for adoption and precision checks.


P7E adds exmex 0.21.0 with default features disabled and no optional features;
`cargo metadata --offline --format-version 1` confirms its resolved feature list
is empty. The regex dependencies retain their own features. License declarations
and versions below come from that metadata and agree with Cargo.lock:

| Transitive package | Version | License | Present before exmex adoption |
| --- | --- | --- | --- |
| regex | 1.13.1 | MIT OR Apache-2.0 | yes |
| regex-automata | 0.4.18 | MIT OR Apache-2.0 | yes |
| regex-syntax | 0.8.11 | MIT OR Apache-2.0 | yes |
| aho-corasick | 1.1.5 | Unlicense OR MIT | yes |
| memchr | 2.8.3 | Unlicense OR MIT | yes |
| smallvec | 1.16.4 | MIT OR Apache-2.0 | yes |

The exmex direct edges are regex and smallvec; the remaining packages are regex
transitives. The older regex-syntax 0.6.29 elsewhere in the graph is not an
exmex transitive. All six versions above were already in the parent lockfile
before adoption commit 7ba4c04; only exmex itself was added by that commit.
The supplied pure-Rust source builds offline on Apple Silicon without FFI.
ADR 0014 records API restrictions, maintenance-review limits and validation.

P7P1-FFT-ALLOC uses rustfft directly for production 3D axis passes with persistent
plans, scratch and a strided lane buffer. ndrustfft is now a dev-dependency of dft-numerics (manifest changed by Claude after O1 merged) and is used only by the historical FFT test oracle. No dependency versions
or features changed.

### P7B linked PBE component

Per accepted ADR 0018, xcx 0.3.1 is a normal dft-physics dependency, used in production
behind the spin-unpolarized PBE grid adapter. License: `(MIT OR Apache-2.0)
AND MPL-2.0`; linked releases must retain the MPL notices and source availability
for the covered library files. No xcx source is modified. Pure Rust, edition
2021, MSRV 1.87; no native/FFI dependency added by this ticket. The independent
closed-form oracle and discrete variational tests constrain replacement of this
young, single-author dependency. Existing LDA-PZ code is unchanged.

### P10B optional Intel oneMKL adapter

Accepted by ADR 0019. oneMKL 2026.1 is a user-installed proprietary Intel library
(Intel Simplified Software License), not a Cargo-fetched, vendored or redistributed
component. Default builds retain only the existing Rust dependencies and require
no Intel runtime. `dft-numerics/mkl` enables the local `dft-mkl` adapter, linked
against LP64 and sequential libraries under MKLROOT. Supported execution target:
Linux x86-64 (dev08); Apple Silicon supports declaration/type checking only.
The repository's MIT license is unchanged. No third-party Rust dependency is
introduced: num-complex and the benchmark's ndarray are existing approved crates.
Maintenance is Intel's responsibility; compatibility is explicitly tested against
2026.1 on dev08, pending the protocol in `docs/howto-mkl.md`.

### P11F minimal MCP adapter

`baandi-mcp` uses only `dft-engine`, serde 1.0.229 and serde_json 1.0.154.
Both external crates are already adopted, license MIT OR Apache-2.0; no new
third-party package or feature is introduced. The unused skeleton thiserror edge
was removed. Per the architect's 2026-11-04 decision, no MCP SDK or async runtime
is adopted. The adapter adds only standard-library I/O and synchronous ownership;
no new native ABI or platform library is required. Existing vendored serialization
versions are reused; no independent current upstream-maintenance claim is made.
The project owns protocol maintenance and tests. Apple Silicon support is checked
by the host build/test/fmt/clippy gates, with actual outcomes in the crate's
validation record. See ADR 0029 for scope and deferred SDK adoption.

### P11G PyO3 (decision by architect, 2026-11-04)

`baandi-py` adds `pyo3` 0.30.1 (crates.io, published 2026-10-14; license MIT OR Apache-2.0; MSRV 1.85, workspace uses 1.99; supports CPython 3.9 and later; about 1.3 million downloads; actively maintained). It is used only in the new `baandi-py` crate, outside the numerical core; nothing in `dft-*` depends on it. Build and wheel packaging use `maturin` 1.16.0 (Python build tool, not a Rust dependency); ASE 3.26.0 is an optional Python dependency, never required by the Rust build. Apple Silicon: host build, test, fmt and clippy gates pass on this Mac (aarch64); `scripts/check.sh baandi-py` run by the architect before the ticket. `unsafe` stays inside PyO3's generated code; any own `unsafe` in the adapter needs documented preconditions and tests (workspace lint `undocumented_unsafe_blocks = deny`). See ADR 0030.

### D3-DISPERSION optional simple-dftd3 adapter (ADR 0048)

The `dftd3` Cargo feature (dft-cli, forwarded to the new `dft-dispersion`
crate) adds one Rust package, `libloading` 0.8.9 (license **ISC**, a permissive
MIT-equivalent licence; the ticket assumed MIT/Apache and this is the actual
metadata declaration). Its own dependencies `cfg-if` 1.0.5 and `windows-link`
0.2.1 (both MIT OR Apache-2.0) were already in the lockfile. libloading is the
standard maintained crate for `dlopen`/`LoadLibrary` (crates.io on 2026-11-26:
latest 0.9.1, crate updated 2026-11-13, 669 million downloads; 0.8.9 is the
newest 0.8 release and is used to keep the MSRV/API stable); it has no native dependency and
builds on Apple Silicon (host build, tests and clippy of this ticket). The
default build does not compile it: Cargo.lock gains the entries, the default
binary is unchanged. It was fetched by Claude into the shared Cargo registry;
the offline Codex vendor tree (`../rust-dft-vendor`) does not yet contain it.

Runtime library, not a Cargo dependency: simple-dftd3 1.7.0 (Grimme group,
<https://github.com/dftd3/simple-dftd3>, LGPL-3.0-or-later), the conda-forge
binary build `osx-arm64/simple-dftd3-1.7.0-gfortran_h643d65c_0.conda` with its
runtime libraries mctc-lib 0.7.0, toml-f 0.5.2, jonquil 0.3.2 (Apache-2.0/MIT),
libgfortran 15.3.0, libgcc 15.3.0 (GPL-3.0 with the GCC runtime library
exception) and llvm-openmp 23.1.6 (Apache-2.0 WITH LLVM-exception).
`scripts/fetch_dftd3.py` downloads exactly these files, checks their SHA-256 and
extracts them outside the repository (default
`/Volumes/990-2TB/Develop/rust-dft-wt/vendor/dftd3`, manifest with every URL and
hash, licence files under `licenses/`). Nothing of it is committed, linked or
redistributed; BAANDI opens it at run time through its own MIT adapter, which is
the reason the LGPL `dftd3` Rust crate is not used. The same package provides the
`s-dftd3` program used as the independent oracle. Apple Silicon: the conda-forge
arm64 build loads and passes the adapter tests on this Mac (install names use
`@rpath` with `@loader_path/../lib`, so no `DYLD_*` variable is needed). Linux
(dev08) needs a pinned linux-64 table in the fetch script before use.

## P10J persistent executor

Rayon 1.12.0 is now a direct dependency of dft-numerics (already present in
Cargo.lock and the offline vendor tree via faer). The vendored manifest declares
MIT OR Apache-2.0, Rust >=1.80, and rayon-core 1.13.0. No new package is fetched.
This is the ticket-authorized library choice: owned ThreadPool, scoped join,
and panic-safe borrowed jobs avoid custom unsafe lifetime erasure or a bespoke
condition-variable scheduler. Local build/test evidence checks Apple Silicon
support; online release/download statistics were not re-audited in this offline
run. The manifest and lockfile change only promote the existing dependency;
workspace versions and default numerical backends are unchanged.

Architect acceptance (2026-11-05): Rayon is pinned to `=1.12.0` in
`dft-numerics/Cargo.toml`; both Rayon and rayon-core were already in the lockfile
before this ticket. Maintenance evidence available offline: vendored
`rayon/RELEASES.md` records Rayon 1.12.0 on 2026-04-13 (bug fix and new slice API),
and Rayon 1.11.0 / rayon-core 1.13.0 on 2025-08-12. This establishes recent
maintenance from the supplied package, without inventing download statistics.
License is MIT OR Apache-2.0. The arm64 macOS build, tests and Clippy passed;
no native runtime or platform-specific binding is required. All executor,
borrowed output splitting and pool integration code written here is safe Rust;
no `unsafe` block is introduced in our code. Unsafe implementation details stay
inside the existing reviewed dependencies.

## P48B pulp (packed pure-Rust GEMM)

pulp 0.22.3 (MIT, by the faer author; already in Cargo.lock through faer-traits and
gemm-common) is now a direct dependency of dft-numerics, pinned `=0.22.3` with
`default-features = false, features = ["std"]`. No new package is fetched. It is
used for two things only: the safe NEON wrappers (`pulp::aarch64::Neon`, whose
token proves the target feature, so `vfmaq_n_f64` is called without our own
`unsafe`) and the re-exported `bytemuck` value casts between `[f64; 8]` and
NEON vectors. Default features stay off so that the feature set seen by faer is
unchanged: enabling pulp's `x86-v4` would switch faer's own x86 dispatch to
AVX-512 and change the rounding of the default path on dev08. Apple Silicon:
build, tests and Clippy pass on this Mac (aarch64). x86_64 does not use pulp at
run time (the packed kernel there is faer's matmul), but it compiles there.


## Workstation-side structure conversion (baandi-convert, 2026-11-26)

`python/baandi-convert` is a standalone Python 3.9+ tool that writes the explicit
`[system]` TOML from structure files or Materials Project ids
([Converting structures](cli.md#converting-structures)). Its Python packages are
optional, installed by the user on a workstation, and are **not** linked into,
built with, or needed by any Rust crate, the `baandi`/`dft-cli` executable or a
compute node. Nothing is vendored; the repository CI needs none of them (the
ASE-dependent tests skip).

| Package | License | Role | Needed for |
| --- | --- | --- | --- |
| ASE (`ase`) | LGPL-2.1-or-later | structure file reader (`ase.io.read`), used as an external package | file conversion with the default reader |
| pymatgen | MIT | alternative file reader (`--reader pymatgen`); dependency of mp-api | optional |
| mp-api | BSD-style (LBNL modified BSD; check the installed version) | Materials Project client, used when installed | optional; `--mp` otherwise uses the standard library over HTTPS |

The converter itself uses only the Python standard library. BAANDI is MIT
licensed; calling an LGPL package from a separate Python process or module does
not link it into BAANDI, and no ASE, pymatgen or mp-api source is copied.
Materials Project data carry their own terms of use (see the Materials Project
website; not re-audited offline); a converted input records the `mp_id` and database version for
attribution.

## UX1: ratatui terminal UI (ADR 0053, 2026-11-27)

`dft-cli` depends on ratatui 0.30.2 (MIT, maintained by the ratatui
organisation, pure Rust, no system library) with default features off and
only the `crossterm` backend enabled; crossterm 0.29.0 (MIT) comes through
ratatui-crossterm 0.1.2 and is used through the `ratatui::crossterm`
re-export, so there is one crossterm version. Only the monitor
(`baandi watch`, `crates/dft-cli/src/monitor/`) uses it; the numerical crates
and the job path do not. Apple Silicon: built and tested on the Mac host
(aarch64-apple-darwin); the full-screen view is exercised on ratatui's test
backend in `cargo test`. Claude fetched the crates from crates.io
(`cargo fetch`); offline worktrees that use `../rust-dft-vendor` need the
vendor directory refreshed by the orchestrator before they build this
change.

The lock file gained 47 package entries with these declared licenses (cargo metadata, 2026-11-27): MIT (ratatui,
ratatui-core, ratatui-widgets, ratatui-crossterm, crossterm, crossterm_winapi,
castaway, compact_str, convert_case, derive_more, derive_more-impl,
instability, lru, mio, redox_syscall, strum 0.28.0, strum_macros 0.28.0;
strum 0.27.2 was already present); MIT OR Apache-2.0 (allocator-api2, by_address,
document-features, errno, indoc, itertools 0.14.0, kasuari, line-clipping,
litrs, num_threads, palette, palette_derive, palette_math, parking_lot,
parking_lot_core, signal-hook-mio, signal-hook-registry, static_assertions,
unicode-segmentation, unicode-truncate, unicode-width; legacy spelling
MIT/Apache-2.0 for signal-hook, winapi and its two target shims);
Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT (linux-raw-sys, rustix,
wasi); Apache-2.0 OR BSL-1.0 (ryu); Zlib (foldhash). No copyleft expression
is added. Several entries are target-specific (Windows, Linux, WASI) and are
not linked into a macOS binary.
