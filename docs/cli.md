# Command-line SCF

> The command is `baandi` (`target/release/baandi`). The Cargo package is still `dft-cli` (`cargo build -p dft-cli`), and a `dft-cli` binary of the same program remains as a deprecated alias for existing scripts; it will be removed in a later release. Result files keep `"tool": {"name": "dft-cli"}` for schema stability.

```sh
cargo run --offline -p dft-cli -- run input.toml [--output-dir DIR]
```

`run` uses the production **reference driver**: real Gamma or complex k points,
NC LDA-PZ/LDA-PW/PBE, optional NLCC, fixed occupations or eligible collinear/FD
models. The pure-PW automatic oracle exception is free-moment collinear FD PBE
(G4D); `BAANDI_REFERENCE_STRICT=on` explicitly selects StrictOracle with precedence.
See [ADR 0047](decisions/0047-reference-driver-single-path.md) for the accepted
contract and [UPF support](upf-support.md) for parser/functional restrictions.
Supported UPF v2 ultrasoft and PAW files use the [augmented path](reference/agent-capabilities.md#electronic-scf).
For `baandi bands`, `baandi dos` or `baandi nscf` with these files, use
unpolarized insulating fixed occupations, Davidson and symmetry off. Keep the
SCF density and frozen PAW occupation matrix together. Both single and dual
grids are supported. Omit `nscf --checkpoint-dir` on this path. No pseudopotentials are shipped in the repository.

Use the schema in [si_lda.toml](../examples/si_lda.toml), the reference input
of the explicit `[system]` form (the other examples use the compact
`[structure]` form below). Each input
`system.lattice_vectors` row is a vector; it is transposed to matrix columns
internally. `lattice_unit` is `bohr` or `angstrom`. Atoms have a species label
and fractional coordinates. Relative pseudopotential paths resolve against the
input file's directory. All structured tables reject unknown fields, except the
free-form `[system.provenance]` table described under
[Converting structures](#converting-structures). The structure can also be
written in the compact `[structure]` form or read from a POSCAR or extended XYZ
file, and pseudopotentials can be looked up in a directory; see
[Structure input](#structure-input).

## Input key reference

`baandi schema` lists every input key with its type, unit, effective default,
allowed values and cross-key rules; `--section NAME` restricts it to one table,
`--json` prints a JSON Schema (draft 2020-12, one `x-baandi` annotation object
per key) and `--markdown` the reference page. Both are generated from the
parser and committed as [input-keys.md](reference/input-keys.md) and
[input-schema.json](reference/input-schema.json);
`crates/dft-cli/tests/schema.rs` checks that every key the parser accepts is in
the schema and vice versa, that every example validates and that the committed
files are current.

## Structure input

(SI1, user decision 2026-11-27.) Three equivalent ways to give the structure;
an input uses exactly one of `[system]` and `[structure]` (both: error).

1. `[system]` with `lattice_vectors` and `[[system.atoms]]` (above): unchanged.
2. Compact form, one atom per line:

```toml
[structure]
name = "Si slab"                 # optional; default the formula, e.g. "Si2"
lattice_unit = "angstrom"        # or "bohr" (required, P7U explicit units)
lattice = [[0.0, 2.715, 2.715], [2.715, 0.0, 2.715], [2.715, 2.715, 0.0]]  # rows = vectors
coordinates = "fractional"       # or "cartesian" (Cartesian in lattice_unit); required
atoms = '''
Si  0.00 0.00 0.00
Si  0.25 0.25 0.25  fixed=xyz  magmom=0.5   # comment
'''
```

   Each line: species label, three coordinates, then optional `key=value`
   flags separated by spaces; `#` starts a comment, blank lines are skipped.
   Coordinates and lattice entries accept the expression syntax of the
   explicit form (`1/3`, recorded in `input_expressions`). Flags:
   - `fixed` = `x`, `y`, `z`, `xy`, `xz`, `yz`, `xyz` (any order) or `true`
     (= `xyz`) or `false`: Cartesian components frozen by `baandi relax`, the
     same meaning as `[relax] fixed = [{atom = i, components = [...]}]`.
     Giving both per-atom flags and `relax.fixed` is an error. Other commands
     ignore the flags (they are recorded in `results.json`).
   - `magmom` = initial collinear moment in Bohr magnetons. The engine starts
     from a uniform polarization, so only the sum of the moments is used: it
     becomes `spin.initial_moment_seed` (a start value, not a constraint; the
     sector still comes from `n_up`/`n_down` or `total_moment`). Nonzero
     moments need `[spin] mode = "collinear"`; giving them together with
     `spin.initial_moment_seed` is an error. All-zero moments are recorded and
     need no `[spin]` table.
   `[structure.provenance]` is accepted and copied like `[system.provenance]`.
   Unknown keys, flags and coordinate modes are errors.
3. A structure file, read by the executable itself (Rust readers, no Python,
   ASE or network):

```toml
[structure]
file = "POSCAR"          # relative to the input file
# format = "poscar"      # or "extxyz"; default from the name: POSCAR*, CONTCAR*,
#                        # *.vasp, *.poscar -> poscar; *.extxyz, *.xyz -> extxyz
# frame = -1             # extended XYZ only: zero-based frame, negative from the end (default last)
# name = "..."           # default the formula
```

   With `file`, the keys `lattice`, `lattice_unit`, `coordinates` and `atoms`
   are errors (the file supplies them). Supported formats, implemented from
   their public descriptions:
   - **VASP POSCAR/CONTCAR**, VASP 5 layout with the species line (a VASP 4
     file without it is rejected); scale factor: one positive number, a
     negative number = target cell volume in Å^3, or three positive factors of
     the Cartesian x, y, z components; `Direct` or `Cartesian` (also scaled);
     `Selective dynamics` flags (`T` free, `F` frozen along a lattice
     direction) become `fixed` flags. A frozen lattice direction i restricts
     moves to b_i . d = 0; this is a Cartesian component only if the
     reciprocal direction b_i is parallel to an axis, otherwise the file is
     rejected (freezing all three directions always works). A species name
     `Si/hash` (VASP 6) is read as `Si`. Lengths are Å. Velocities after the
     positions are ignored.
   - **Extended XYZ**: `Lattice="a1 a2 a3"` (rows, Å) required;
     `Properties=` (default `species:S:1:pos:R:3`) with `species`, `pos`
     (Cartesian Å), optional `move_mask` (`L:1` for the whole atom or `L:3`
     per Cartesian component, `T` = movable) and `initial_magmoms` or
     `magmoms` (`R:1`, Bohr magnetons, mapped as `magmom`); other columns are
     skipped. `pbc` must be `T T T` (default when a lattice is present); keys
     are matched ignoring case; quoted values may contain spaces.
   CIF (symmetry expansion), XSF and other formats are converted with
   `baandi-convert` (next section).

The structure is converted to the explicit `[system]` form before anything
else (Cartesian positions through the same code as explicit `cartesian`
atoms), so a run from any of the three forms with the same numbers is
bit-identical (`tests/all/structure_input.rs`, synthetic potential).
For `[structure]` inputs, `results.json` (run, bands, dos and relax outputs)
records the following block (inputs with an explicit `[system]` table keep
their results schema unchanged; the table is its own record):

```text
"structure": {
  "schema": "baandi-structure-1",
  "lattice_rows_bohr": [[...], [...], [...]],
  "species": ["Si", "Si"],
  "fractional": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
  "fixed": [[true, true, true], null],            // only when flags were given
  "source": {"kind": "file",                       // "system", "compact" or "file"
             "coordinates": "fractional",
             "file": {"path": "POSCAR", "resolved_path": "/abs/POSCAR",
                      "sha256": "...", "format": "poscar"},
             "magmoms_mu_b": [...], "initial_moment_seed_from_magmoms": 0.5}
}
```

The fractional positions are those the run used (after a `symmetry.mode =
"auto"` projection, if any); for `relax` they are the start structure.

### Pseudopotential directory

```toml
[pseudopotentials]
dir = "/path/to/upf"        # relative paths resolve against the input file
O = "special/O.pbe-v2.upf"  # an explicit per-species entry always wins
```

Every species used by the atoms without an explicit entry is looked up in
`dir`, first by its label, then by the element symbol at the start of the
label (`Fe1` -> `Fe`). For each name the first rule that matches decides:
(1) the exact file `<name>.upf`, (2) the exact file `<name>.UPF`, (3) the
only file called `<name>.upf` ignoring case, (4) the only `*.upf` file
(ignoring case) whose name starts with `<name>.`, `<name>_` or `<name>-`
ignoring case (for example `Si.pz-vbc.UPF`). Matching uses the directory
listing, so it behaves the same on case-insensitive file systems. Several
candidates at one rule, or none at all, are errors that ask for an explicit
entry. The resolved file is then read, checked and recorded (path and
SHA-256) exactly as an explicit entry; `results.json` adds
`pseudopotential_lookup` with the directory, the path chosen for each species
and the rule that chose it.

## Running and monitoring

One program, VASP-style ([ADR 0053](decisions/0053-single-entry-and-progress-stream.md)).
In a directory with `input.toml`:

```sh
baandi                 # runs the job of [task] in input.toml
baandi other.toml      # positional alias of `baandi -i other.toml`
baandi -i other.toml   # explicit single-entry input flag
baandi                 # again, while it runs: shows its live state
baandi watch [DIR]     # live or final state of a job (DIR: output dir or a dir with input.toml)
baandi watch --plain   # text view (automatic when stdout is not a terminal); --once prints once
```

The `[task]` table selects the job; it is the only selector:

| `type` | runs (alias) | requires |
| --- | --- | --- |
| `"scf"` (default without `[task]`) | `baandi run` | no `[relax]`, `[md.bomd]`, `[phonon]`, `[workflow]`, `[negf_poisson_3d_model]` or `[negf]` table |
| `"relax"` | `baandi relax` (fixed cell) | `[relax]`, `mode` absent or `"ions"` |
| `"cell-relax"` | `baandi relax` (variable cell) | `[relax]` with `mode = "cell"` or `"ions_cell"` |
| `"md"` | `baandi md` | `[md.bomd]` |
| `"phonon"` | `baandi phonon` | `[phonon]` |
| `"bands"` | `baandi bands` | `[bands]` |
| `"dos"` | `baandi dos` | |
| `"nscf"` | `baandi nscf` | `[nscf]` |
| `"dielectric"` | `baandi dielectric` | `[response]` (R2, ADR 0054) |
| `"rpa"` | `baandi rpa` | `[response]`, optional `[rpa]` (R3, ADR 0055) |
| `"subspace"` | `baandi subspace` | `[subspace]` (R4a, ADR 0059) |
| `"wannier-export"` | `baandi wannier-export` | `[subspace]` (R4b, ADR 0060) |
| `"crpa"` | `baandi crpa` | `[subspace]` and `[crpa]` (R4B-CRPA, ADR 0063) |
| `"transport"` | `baandi transport` | `[transport]` (bulk CRTA) |
| `"workflow"` | `baandi workflow` | `[workflow]` ([shared TOML workflows](architecture/shared-toml-workflows.md)) |
| `"negf-poisson-3d-model"` | `baandi negf-poisson-3d-model` | `[negf_poisson_3d_model]` ([model-only 3D Poisson-NEGF](#model-only-3d-poisson-negf-negf_poisson_3d_model), separate from plane-wave DFT) |
| `"negf"` | `baandi transport-gnr.toml` | `[negf]` ([fixed-H workflow](reference/negf-workflow.md)) |

Optional keys: `resume = true` (relax, cell-relax, md; continue from
`restart.json`) and `checkpoint_dir = "DIR"` (nscf, rpa). A `[relax]`,
`[md.bomd]`, `[phonon]`, `[workflow]`, `[negf_poisson_3d_model]` or `[negf]` table never selects its task by itself,
and every inconsistent combination is an input error (exit 1). Passing a
positional `baandi FILE.toml` is an exact alias of `baandi -i FILE.toml`;
combining `-i/--input` with a positional path, or passing an unrecognized
non-`.toml` non-file token, fails closed (exit 1). Output goes to `[output]
directory` (default `results`, relative to the working directory). The
subcommands stay as aliases with their own arguments (an explicit subcommand
ignores `[task]`), and the utilities (`validate`, `grid`, `convert`, `eval`,
`explain`, `status`, `inspect-upf`, `pseudo`, `checkpoint`, `restart`,
`preflight-review`) are unchanged. [`negf-bulk`](#zero-bias-bulk-transmission) takes a hopping file outside this task table.

### Shared multi-stage TOML workflows (`baandi workflow`)

Demonstrator v1 chains `scf -> bands` and `scf -> dos` in one normalized plan
sharing a single certified ground-state SCF artifact across stages, explicit
named samples (`[[workflow.samples]]`, no implicit Cartesian expansion), and
subsequent runs. TOML and CLI produce the exact same `NormalizedWorkflowPlan`
and call the identical underlying `bands` / `dos` engines (no duplicate
numerical code):

```sh
baandi validate workflow.toml --json                  # zero-compute preflight + workflow_plan
baandi workflow workflow.toml --plan-only --json      # zero-compute normalized plan
baandi workflow.toml                                  # positional alias ([task] type = "workflow")
baandi -i workflow.toml                               # equivalent flag form
baandi workflow plain.toml --stages scf,bands,dos \
  --output-dir results/wf --cache reuse               # explicit CLI form on a plain TOML input
```

Outputs are written distinctly under `<output_dir>/workflow_plan.json`,
`<output_dir>/workflow_result.json` (`results.json`), and
`stages/<stage_id>/` (or `samples/<sample_id>/stages/<stage_id>/`). Certified
SCF artifacts live immutably under `<cache_dir>/<scf_id>/` (default
`<output_dir>/.workflow-cache`) using schema `baandi_workflow_scf_state_v2`.
Cross-run reuse requires the **exact same build** (`ProducerIdentity`: git
commit, clean/dirty state, enabled Cargo features, backend, target, profile,
rustc version, and live executable SHA-256) on the pure-Rust `faer` numerical
path plus SHA-256 and fingerprint verification; legacy `v1` (`code_version`-only),
unknown-provenance, corrupted, or tampered cache entries fail closed (exit 5).
Builds linking optional dynamic external runtimes (`--features mkl`,
`dgemm-timers`, or `mpi`) conservatively disable cross-invocation persistent
SCF caching with an explicit warning (keeping in-memory SCF sharing for
`bands` + `dos`, running fresh on subsequent invocations, and failing closed on
pre-existing entries); BAANDI does not claim to hash the entire OS/libc dynamic
dependency graph. Use `--cache off` for in-memory sharing on builds without git
metadata.

Workflow v1 scope (strict fail-closed): single-rank, fixed-occupation,
nonmagnetic, pure plane-wave reference SCF → `bands` and `dos`. Multi-rank MPI,
`[hubbard]`, collinear spin, Fermi–Dirac smearing, grand-canonical fixed
chemical potential, `[embedding]`, `[solvation]`, `[mixed_basis]`, and
`strict_oracle` fail closed in preflight. See
[shared TOML workflows](architecture/shared-toml-workflows.md) for the full
multi-stage task-family inventory (implemented vs planned) and the generic
`WorkflowStageAdapter` contract, and [example 20](../examples/20-workflow-bands-dos/)
for a runnable tutorial.

Every job (bare entry or alias) writes, in its output directory:

- `progress.jsonl`: schema `baandi-progress-1`, one JSON line per boundary
  (`start` with a system summary, `phase`, `scf_start`, `scf_map` with
  energy, dE, dr2 (Ry), threshold and map time, `scf_end`, `relax_step` with
  energy, max force, step length and pressure, `warning`, `end` with status
  and exit code). Field list and versioning rule: ADR 0053. Records are
  written between maps only and by MPI rank 0 only; the stream does not
  change any number (tested bit for bit). A previous stream is kept as
  `progress.prev.jsonl`.
- `baandi.lock` while the job runs. A second job in the same directory is
  refused (exit 5) while the lock's process is alive (or the lock comes from
  another host); a lock left by a dead process is replaced with a warning.

`--no-progress` (any job command) writes neither file.

The monitor reads only these files. On a terminal it is a full-screen view:

```text
┌ BAANDI  relax  RUNNING pid 4242   results  elapsed 00:12:31 ──────────────────┐
│H2 (relaxation oracle) | 2 atoms | 1 k point | 4 bands | 3 Ry | 1 rank(s)      │
│Phase: SCF 4 (relax step 3), map 4 [verification]                              │
└───────────────────────────────────────────────────────────────────────────────┘
 Overview │ SCF maps │ Relaxation │ Events
┌SCF 4 convergence (log10)──────────────┐┌Relaxation: log10 max|F| [Ha/Bohr]────┐
│ dr2 and |dE| per map, threshold line  ││ per step, force tolerance line       │
│                                       │├Relaxation: energy [Ha]───────────────┤
└───────────────────────────────────────┘└──────────────────────────────────────┘
┌SCF 4 of 4 maps (stop dr2 < 1.00e-8 Ry)┐┌Events and warnings───────────────────┐
│map kind  energy (Ha)  dE  dr2  time s ││ verification/retry maps, SCF ends,   │
│                                       ││ relax steps, warnings, final status  │
└───────────────────────────────────────┘└──────────────────────────────────────┘
 q quit   Tab/Shift-Tab or 1-4 switch panel
```

`q` (or Esc) leaves the monitor; the job continues. Per-map records come
from the reference driver (`run`, `relax`, `bands`, `dos`, `nscf`, and
`run --observe/--agent`); the strict-oracle drivers report start, phases,
relaxation steps and the end only.

## Converting structures

The CLI reads the explicit and compact forms and, natively, POSCAR and extended
XYZ files ([Structure input](#structure-input)). It never opens CIF or other
structure files and never contacts a database: compute and MPI nodes may have
no Python, ASE or network, and a run must not depend on them. Other formats are
converted in a separate, workstation-side step by `baandi-convert`
([`python/baandi-convert`](../python/baandi-convert/baandi_convert.py), Python 3.9+):

```sh
# run in place, or `pip install ./python/baandi-convert[ase]` for a `baandi-convert` command
python3 python/baandi-convert/baandi_convert.py Si.cif -o si.toml
python3 python/baandi-convert/baandi_convert.py --mp mp-149 -o si.toml
python3 python/baandi-convert/baandi_convert.py POSCAR --skeleton --units bohr -o si.toml
```

| Option | Meaning |
| --- | --- |
| `--format F` | ASE format name (`cif`, `vasp`, `extxyz`, `xsf`, ...); default: ASE detection |
| `--index I` | image of a multi-structure file; default -1 (the last) |
| `--reader ase\|pymatgen` | file reader; default ASE |
| `--compact` | write the compact `[structure]` form (one atom per line, `[structure.provenance]`); ASE constraints (`FixAtoms`, `FixCartesian`, `FixScaled` along an axis) and nonzero initial moments become `fixed=`/`magmom=` flags |
| `--skeleton` | also write placeholder `[pseudopotentials]`, `[basis]`, `[xc]` and `[scf]` sections with comments |
| `--units angstrom\|bohr` | lattice unit written; default `angstrom` keeps the file's numbers; `bohr` divides by 0.529177210903 Å (CODATA 2018) |
| `--name NAME` | `system.name`; default the formula, for example `Si8` |
| `--assume-periodic` | accept a file whose periodic flags are not all true, using its full cell as a periodic box |
| `--refresh`, `--cache-dir DIR` | refetch a cached Materials Project record; cache root |
| `-o FILE`, `--force` | output file (default standard output); overwrite an existing file |

Output: `[system]` with `lattice_unit`, the three lattice rows and one
`[[system.atoms]]` entry per site (element symbol as species label, fractional
coordinates as read, not wrapped), every number written with 17 significant
digits so it reads back to the same double. Species labels are element symbols;
rename them in the TOML if you need two labels for one element.

Rejected, with a message naming the cause: partial site occupancy or more than
one species on a site (CIF `_atom_site_occupancy` < 1, ASE occupancy records,
pymatgen/Materials Project disordered sites); two sites closer than 0.5 Å
(duplicated or disordered sites); no three-dimensional cell (volume below
1e-6 Å^3, or a record without a lattice); non-element site labels; files whose
periodic flags are not all true unless `--assume-periodic`. A missing ASE gives
`pip install ase`.

Materials Project (`--mp ID`, ids `mp-N` or `mvc-N`): the `mp-api` client is used
when installed, otherwise plain HTTPS to the public API (summary endpoint, plus
`/heartbeat` for the database version) with the standard library. The key comes
from `MP_API_KEY` or from `~/.config/baandi/mp_api_key` (the bare key); it is sent
only as the request header, never printed, logged or written, and is replaced by
`***` in error messages. The fetched record (pymatgen structure dictionary,
`mp_id`, `database_version`, retrieval time, client and version) is cached as
`$BAANDI_CACHE_DIR/mp/ID.json` (default `~/.cache/baandi/mp/ID.json`); later
conversions of the same id are offline and need no key. A missing cache without
a key is an error that names both key locations.

Provenance: the converter writes a `[system.provenance]` table, for example

```toml
[system.provenance]
source_kind = "file"            # or "materials_project"
source = "Si.cif"               # as given; source_path is the absolute path
source_sha256 = "..."           # of the file, or of the cached MP record
source_format = "cif"
reader = "ase"                  # ase, pymatgen, mp-api or urllib
reader_version = "3.26.0"
converter = "baandi-convert"
converted_utc = "2026-11-26T00:00:00Z"
```

with `mp_id`, `database_version` and `retrieved_utc` for Materials Project
records. The CLI accepts this table in any input, allows only strings, numbers,
booleans and arrays of them (TOML dates are read as strings), never uses it for
the physics, and copies it unchanged into `results.json` as the top-level
`structure_provenance` object (run, bands, dos and relax outputs). Inputs
without the table produce no such key. Example:
[14-structure-file](../examples/14-structure-file/). Tests:
`python3 -I python/baandi-convert/tests/test_baandi_convert.py -v` (ASE reader
tests skip with a note when ASE is missing; no test uses the network) and
`cargo test -p dft-cli --test all structure_convert`.

Why a converter and not structure sources in the input: an earlier design let
the TOML name `file(...)` or `mp(...)` and resolved them at startup. It was
replaced (user decision, 2026-11-26) because it would make every run, on every
MPI rank, depend on Python, ASE and possibly network. The native POSCAR and
extended XYZ readers (SI1, 2026-11-27) keep that property: they are plain Rust
in the executable, and `results.json` records the file's SHA-256 and the
resolved structure, so the run stays reproducible. Formats that need symmetry
expansion or a database stay in the converter.

Optional SCF fields and defaults:

| Key | Default | Meaning |
| --- | --- | --- |
| `max_iterations` | 200 | positive integer budget |
| `mixing` | `"broyden"` | `"plain"`, `"broyden"`, or alias `"pulay"`; history 8 |
| `mixing_beta` | 0.7 | finite coefficient in (0, 1] |
| `nbands` | omitted | occupied + `extra_bands`; explicit value takes precedence |
| `extra_bands` | 4 | unoccupied bands when `nbands` is omitted |
| `seed` | 2026 | unsigned 64-bit deterministic initialization seed |

Reference accuracy is `scf.standard_threshold_ha` (default 5e-9 Ha;
5e-11 Ha for stress/variable-cell inputs), with `scf.verify = "fixed_point"`
by default. The reference mixer is Broyden, beta 0.7, history 8 (`1..=25`);
`plain` selects its plain update and `pulay` is an alias for Broyden. Fixed
unpolarized occupations require an even valence electron count; spin sectors
and FD occupations have their own number/moment contracts. The stop estimator
and independent verification are distinct from the frozen oracle's density,
energy and eigen-residual certificate. A threshold is not a proof of true error.

Removed keys/values and the oracle ladder compatibility pin are listed under
[single-path controls](#single-scf-path-and-fixed-point-verification-adr-0043-default-since-2026-11-16).

`[output] directory = "results"` is the default. Relative output directories
resolve against the working directory, including `--output-dir`, which overrides
the TOML value. Directories are created. Previous `results.json`, `density.json`
and `density.bin` are overwritten; other files are untouched. Before computing,
the CLI rejects any output destination that aliases the input TOML or any UPF,
including symlinks and (on Unix) hard links. Do not modify input files or output
links concurrently with a run. A failed run before output leaves prior outputs
intact, so always check the process exit code. Writes are not a multi-file atomic
transaction; an I/O failure may leave partial output.

`scf.threads` sets the thread budget (default 1); MPI is an optional build
feature. Reference Gamma and complex-k/spin/FD paths use distributed numerical
work under MPI. Inspect recorded driver/backend/parallel metadata rather than
inferring the model from rank count. Strict-oracle replication limits do not
describe production reference execution. Formatting and I/O occur outside maps.

## Current result records

`run` writes `results.json`, density metadata/binary and requested standard-format
outputs. Inspect `scf.driver`, `driver_reason`, `driver_source`, `single_path`,
`execution`, verification and the `reference_scf` block. Scalar reference records
include per-map dr2/ethr (Ry), estimator/energy (Ha), solve work and map-boundary
clocks. Electronic spin/FD output uses schema version 2,
`output_profile = "reference_spin_fd_v1"` and `reference_scf.schema =
"reference-spin-fd-1"`; it lacks the scalar map-boundary clock fields. Missing
clocks mean unavailable measurements. The old scalar schema below is retained
as a legacy/oracle field reference, not a complete reference-output schema.
Preflight and executed start-fallback reason text can disagree (dev08 gen27);
prefer the executed start record when explaining what ran.

## Checkpoint/restart v2

```sh
baandi checkpoint input.toml boundary.cp --iteration 3 --kind exact
baandi restart input.toml boundary.cp result.cp
dft-cli status result.cp
baandi checkpoint input.toml evaluated.cp --kind result
```

These default to the reference stepper and v2. `restart` writes a ResultExport
**container**, not a results directory; `<output>.results.json` carries routing
metadata only. Export summaries contain energy, convergence, counts and hashes,
not normal scientific output arrays. Exact restart requires identical input bytes,
UPFs, build/backend/platform, threads, ranks and partition. Warm v2 import and
terminal exact capture reject. v1 is legacy/oracle only, with no automatic v2
conversion. See [format, safe points and limits](checkpoint-format.md).

## Exit status

| Code | Meaning |
| --- | --- |
| 0 | engine-certified convergence and successful output writes |
| 1 | invalid TOML, configuration, geometry, electron/band count |
| 2 | malformed/unsupported UPF, invalid UPF encoding, incompatible functional |
| 3 | SCF budget exhausted; final evaluated state and history written, `converged=false` |
| 4 | diagonalization/numerical error or divergence |
| 5 | filesystem/I/O failure, including missing UPF or protected-input collision |

All run failures emit their cause on stderr. Missing UPF is code 5 because it is
an access failure, not a judgment about file content. Numerical failures do not
produce new result files. These codes describe `run`; legacy commands retain
success/failure status. Clap's usage errors follow clap conventions.

## Legacy/oracle results.json schema version 1

This section describes the historical scalar serializer. Its option fields are
output provenance, not accepted current TOML keys. Ladder/Pulay diagnostic
fields below describe legacy artifacts; the legacy experiments were removed
in R10/R11, see git history. Use the current result records above for production.

Pretty JSON uses the following top-level keys:

| Key | Contents |
| --- | --- |
| `schema_version` | integer 1 |
| `tool` | `name`, `version`, `git_commit`, `rustc_version`; std-only build script captures the last two, with `unknown` fallback |
| `timestamp` | UTC RFC 3339, whole seconds |
| `input_sha256` | lowercase hex SHA-256 of original TOML bytes |
| `species` | ordered by name: `name`, canonical absolute `path`, byte `sha256`, `z_valence`, original `functional`, `n_projectors` |
| `cell` | `lattice_columns_bohr`, `volume_bohr3`, `reciprocal_columns_inverse_bohr` |
| `atoms` | `species`, original `fractional`, corresponding `cartesian_bohr` |
| `cutoff` | `ecutwfc_ry`, `ecutwfc_ha` |
| `basis` | `n_plane_waves`, `n_density_g`, `fft_grid`, `fft_grid_overridden` |
| `dual_density_grid` | only when `[basis] ecutrho_ry > 4 * ecutwfc_ry` or `smooth_fft_grid` is set (USPP-S2a): `ecutwfc_ry`, `ecutrho_ry`, `smooth_fft_grid`, `dense_fft_grid`, role and transfer notes; `basis.fft_grid` and `density.json` then describe the dense grid, and `scf` adds `density_cutoff_hartree` and `smooth_grid_override` |
| `electrons`, `bands`, `occupations`, `xc` | electron count, actual band count, electron occupations, `lda-pz` |
| `scf` | all actual engine option values, described below |
| `convergence` | `converged`, `iterations`, `last_iteration`, full `history`; each mixed history entry has `pulay` (SCF-TRAJECTORY diagnostic, never feeds back): `differences`, `kept`, `gram_condition` (null = singular), `coefficients` (oldest difference first), `residual_l2_sum`, `predicted_ratio` (fit-metric norm of R - dR gamma over that of R), `step_l2_sum`, `coulomb_predicted_ratio` and `coulomb_refit` (`BAANDI_MIX_COULOMB_GUARD`); `work.cutoff_ladder.coarse_history` holds the coarse-stage maps in the same format (energies at the coarse cutoff) |
| `effective_start` | the start each stage actually used: with a used cutoff ladder `[{"stage":"coarse","density":"atomic"/"uniform","wavefunctions",...,"atomic_orbitals_used","atomic_start_h_applications","atomic_fallback_reason"}, {"stage":"fine","density":"prolonged coarse density","wavefunctions":"prolonged coarse orbitals"}]`, otherwise one `"stage":"single"` entry. The requested `start_density`/`start_wavefunctions` act on the FIRST stage; the top-level `atomic_start` block is the full-cutoff session's and reads "supplied initial vectors retained" under the ladder by design |
| `energies` | all audit terms, each `{ha, ry}` |
| `eigenvalues` | arrays `ha`, `ev` in band order |
| `timings` | `phases`, `setup_s`, `engine_setup_s`, `engine_total_s`, `total_s`, `fft_hpsi` availability note; P48F additive blocks: `certificate` (blocks, wall_s, screen_s, phases_s already inside `phases`, outside_phases_s), `atomic_start_s` (inside `phases.potential_s`), `steps_s` (wall of the SCF steps), `ladder_coarse` (null without a used cutoff ladder; setup_s, session_s, prolong_s, total_s, coarse phases, atomic_start_s, steps_s, certificate_s) and `closure` (total = setup + phases + certificate outside phases + step overhead + ladder coarse + remainder) |
| `threading` | `threads=1`, backend description |
| `memory_estimate` | array payload bytes and unavailable peak-RSS note |
| `units` | units summary |

Matrix arrays are row-indexed matrices with vectors in **columns**,
`A[row][column]`; reciprocal vectors include 2*pi. Atomic positions in output
are unwrapped input positions; the engine uses periodically equivalent wrapped
positions. `scf` records `cutoff_hartree`, `nbands` (null means automatic),
`extra_bands`, `grid_override`, `mixing` (`method`, `beta`, and Pulay `history`),
`density_residual_tolerance`, `energy_tolerance_ha`, `eigen_tolerance`,
`initial_eigen_tolerance` (1e-5 Ha), `eigen_tolerance_decay` (0.5),
`max_iterations`, `davidson_max_iterations` (400), `davidson_subspace` (48),
`seed`, `divergence_factor` (20), `divergence_patience` (3). The top-level
`bands` is the resolved band count. The scheduled eigen tolerance has a floor
of 0.1 times `eigen_tolerance`.

`scf.switches` (also in the failure record of a diverged or unconverged run)
is the switch manifest: one object per `BAANDI_*` environment switch with
`value` (effective value: string, number, boolean, or null), `source`
(`default`, `env`, `invalid -> default`, `invalid -> off` for `BAANDI_ORTHO`,
`invalid -> error` for input overrides), `default`, `allowed` and `meaning`.
The table lives in `crates/dft-numerics/src/switches.rs`; every switch is read
once per process there and nowhere else.

Each history/last-iteration record has `iteration`, `energies`,
`delta_energy_ha` (null initially), `density_residual`,
`max_eigen_residual_ha`, `requested_eigen_tolerance_ha`, `davidson_iterations`,
`relative_charge_error`, `relative_input_charge_error`,
`min_density_electrons_per_bohr3`, `mixing_fraction`, `mixer_reset`, `timings`,
and `fixed_point_certificate` (null if not attempted). Certificates contain
`density_residual`, `occupied_eigenvalue_change_ha`, `davidson_iterations`,
and `timings`. A certificate can be present on an unsuccessful candidate;
only the top-level convergence Boolean indicates certified completion.

Energy keys are `kinetic`, `local`, `nonlocal`, `hartree`, `xc`, `ewald`,
`total`, and diagnostics `local_zero_mode`, `band_sum`, `double_counting`,
`band_form`, `harris_foulkes`, `functional_difference_bound`. Only the first
six terms sum to `total`; diagnostics must not be added again.

All phase objects have `potential_s`, `diagonalization_s`, `density_s`,
`total_energy_s`, `mixing_s`. Aggregate phases include certificate work.
FFT and H-psi are included in enclosing phases and not separately measured.
CLI setup includes input reading and engine construction; engine setup is a
subset, not another additive term. Total is measured through report preparation,
excluding console/file writes. Engine total includes engine setup and SCF.

Memory keys are `basis_bytes`, `density_basis_bytes` (vector payload sizes),
`density_grid_bytes` (8*Ngrid), `one_complex_grid_bytes` (16*Ngrid),
`orbital_bytes` (16*Npw*Nbands), `peak_rss_bytes` (null), and `note`.
They exclude scratch arrays, projectors and allocator overhead, and are **not**
a measured working-set peak. Use the measurement helper below for peak RSS.

Units not explicit in key names: `density_residual` and its tolerance are
Bohr^(-3/2); `eigen_tolerance`, `initial_eigen_tolerance`, `cutoff_hartree` are
Ha; `z_valence`, `electrons`, occupations and normalization integrals are electron
counts; counts/indices/fractions, seed, relative errors, beta and decay factors
are dimensionless. Timings are seconds; memory is bytes. Ha-to-eV uses the
uom-derived dft-units CODATA 2018 factor. Fractional coordinates are dimensionless.

Determinism comparisons remove `timestamp` and every `timings` object recursively
(including last-iteration and certificate copies), then compare pretty-serialized
JSON bytes. No numerical or convergence keys are excluded. Density bytes match
exactly. Cross-build/platform bitwise equality is not promised. Git metadata
identifies HEAD, not whether the source tree had uncommitted changes.

## Density interchange

`density.bin` contains headerless IEEE-754 f64, little-endian, C order:
`flat=(i*n2+j)*n3+k`. **k, the last index, varies fastest**. There are exactly
`n1*n2*n3` samples in electrons/Bohr^3, representing the final evaluated output
density, even on budget exhaustion.

`density.json` contains `schema_version=1`, `fft_grid`, `lattice_columns_bohr`,
`volume_bohr3`, `units`, `ordering`, `endianness`, `dtype=f64`, `normalization`
(`expected_electrons`, `integral_electrons`), and SHA-256 `sha256` of the binary.
The integral is `sum(samples)*volume/Ngrid` and equals N_e to numerical roundoff.

## Verification and measurements

```sh
export PATH=/opt/homebrew/opt/rustup/bin:$PATH
export RUSTUP_HOME=/private/tmp/p0c-rustup  # this sandbox's offline toolchain
scripts/check.sh
cargo test --offline -p dft-cli --test all run:: -- --nocapture
cargo test --offline --release -p dft-cli --test all run:: -- --ignored --nocapture
```

The fast suite covers a small synthetic cell, option/date conversion, all exit
classes, path overrides, overwrite protection, checksums, independent density
reading, direct-engine comparison and deterministic outputs. The ignored release
test covers a two-atom fcc cell, synthetic Z=4 Gaussian UPF with two s and one p projector,
8 Ry. It performs two CLI runs and a direct engine run. Energy sum and direct
comparison tolerance: absolute 1e-12 Ha. Relative charge error: <1e-8. Independent
density integral tolerance: relative 1e-10. Selected density samples and hashes
are exact comparisons. Tests print measured errors; no tolerances are relaxed.
The synthetic fixture is not a physical Si pseudopotential or a QE reference.

```sh
scripts/benchmark.sh input.toml [output-directory]
```

This macOS helper wraps the release cargo invocation with `/usr/bin/time -l`,
records stderr, exit code, wall time and peak RSS in a unique `benchmark.*` text
report next to outputs. It explicitly overrides the TOML output directory with
the second argument (default `results`). It includes cargo startup/build overhead;
use a warm build for runtime measurements. Peak RSS is bytes on macOS. It is a
measurement helper, not a gate, and is not a portable Linux timing script.
In this restricted sandbox, `/usr/bin/time -l` fails with
`sysctl kern.clockrate: Operation not permitted` after running the command;
its report contains elapsed time but no peak RSS, and the helper returns 1.
Run it in a normal macOS terminal to obtain the missing RSS measurement.

The additive engine `run_outcome()` API returns `{converged, result}` on either
certified completion or exhausted budget. Existing `run()` retains its original
success-only result/error behavior and existing mixing checks. The final state
on budget exhaustion is returned before the unused final mixing proposal.
No existing numerical algorithms, tolerances or public signatures were changed.

## Explicit boundary units (P7U)

Retained numeric TOML fields accept the following units. Removed D4 keys and
their unit aliases stay invalid. The unit-aware `Config::parse` entry
point additionally accepts these alternatives (direct serde deserialization
continues to use the legacy structs):

| Section | Unit-string form | Legacy form it replaces |
| --- | --- | --- |
| `basis` | `cutoff = "30 Ry"` | `ecutwfc_ry = 30.0` |
| `system` | `lattice_vectors_with_units` (3×3 strings, one vector per row) | both `lattice_vectors` and `lattice_unit` |

For example, a general cell can use:

```toml
[system]
name = "example"
lattice_vectors_with_units = [
  ["5.43 Angstrom", "0 Bohr", "0 Bohr"],
  ["0 Bohr", "0.543 nm", "0 Bohr"],
  ["0 Bohr", "0 Bohr", "543 pm"],
]
# Supply atoms and the other required tables as before.
```

Both forms together are rejected, even if equal; the lattice string matrix
conflicts with either legacy lattice key. Cutoff and lattice remain required.
Omitted tolerances retain their existing defaults; finite-positive validation
is unchanged. Density residual tolerance keeps its existing Bohr^(-3/2) numeric
form: it is neither an energy nor a length. Fractional coordinates are unchanged.

The closed alias lists below are ASCII case-insensitive. No plurals or other
spellings are inferred. In particular `meV` (including `MeV`) always means
millielectronvolt; megaelectronvolt is unsupported.

| Dimension | Accepted aliases, grouped by unit |
| --- | --- |
| Energy | `ha`, `hartree`; `ry`, `rydberg`; `ev`, `electronvolt`; `mev`, `millielectronvolt`; `j`, `joule` |
| Length | `bohr`, `a0`; `angstrom`, `ang`, `a`; `nm`, `nanometer`; `pm`, `picometer`; `m`, `meter` |
| Pressure | `ha/bohr^3`; `ry/bohr^3`; `ev/angstrom^3`; `gpa`; `kbar`; `pa` |

Strings accept decimal/scientific numbers with or without whitespace before the
unit (`30 Ry`, `30Ry`, `408.2 eV`). Empty input, missing/unknown units, NaN,
infinity and extra tokens are errors that quote the offending input. Pressure
is available for explicit conversion. See P22A below for supported stress calculations.

```sh
cargo run --offline -p dft-cli -- convert 30 Ry Ha
# 1.50000000000000e1
cargo run --offline -p dft-cli -- convert 1 Ha/Bohr^3 GPa
```

`convert` prints one value in scientific notation with 15 significant digits.
Success is exit 0; usage/conversion errors (including incompatible dimensions
and nonfinite results) are exit 2. Unit-string TOML errors use the existing
configuration error status 1. Tested normal-range round trips have relative
error <1e-14; f64 underflow/overflow is outside that bound.

The additive results.json schema-version-1 key `total_energy` contains
`{ "ha": value, "ry": value, "ev": value }`, with all three derived from the
same final Hartree total through dft-units. `energies.total` and every other old
field remain. Energy conversion now uses uom's CODATA 2018 definitions; final
roundoff of eV output can differ from the historical rounded constant.

## K-point sampling (P7A2)

Under `[basis]`, legacy `kpoints = [[0,0,0]]` keeps its existing engine behavior
and exact JSON structure. New inputs use either:

```toml
kgrid = [2, 2, 2]
kshift = [0.5, 0.5, 0.5] # default [0,0,0]; each 0 or 0.5 in grid steps
ktime_reversal = true     # grid default
```

or:

```toml
kpoints = [[0.25, 0, 0, 0.5], [-0.25, 0, 0, 0.5]]
ktime_reversal = false    # explicit-list default
```

Grid dimensions are positive integers. The Gamma-centered convention is
`(m+s)/n` wrapped to `[-1/2,1/2)`; a half-shifted grid has no Gamma point.
Weights must be positive, finite and sum to one within 1e-14; no normalization
is performed. Explicit true applies time reversal to an explicit list. No space
group is consulted. The only allowed list/grid combination is an exact legacy
Gamma placeholder alongside a grid, which takes precedence. `kshift` requires a
grid. Invalid shapes, nonfinite coordinates and ambiguous combinations fail.

New forms require an empty band and the engine's sampled insulating gap
certificate (minimum 1e-7 Ha and greater than twice eigen tolerance). Failure
reports the engine cause with exit 4. Legacy Gamma keeps occupied-only support.

New forms add a `kpoints` JSON block: `grid`, `shift` (null for explicit lists),
`explicit`, `count`, `time_reversal`, and `points`. Each point contains
`fractional`, `weight`, `eigenvalues: {ha, ev}`, and `occupations`. The old
flat eigenvalue fields and basis plane-wave count describe the first k point.
Memory estimates cover one orbital block. Density files are unchanged.
Console tables show all k points up to 10, otherwise the first and last three;
results.json always contains all points. Direct and indirect HOMO/LUMO gaps
include k labels (one-based JSON order). Unconverged gaps are diagnostics.

See [ADR 0013](decisions/0013-kpoint-input.md) for the full schema, compatibility
rules and QE symmetry flags. `make_qe_input.py` emits automatic grid/shift cards
or explicit crystal lists, with `expected_kpoints` in its metadata and an
importable `compare_kpoints` helper for weighted-set verification. The existing
Gamma-only verifier remains limited to Gamma. See
[si_lda_kgrid.toml](../examples/si_lda_kgrid.toml) for an input template.

## Expression inputs (P7E2)

`Config::parse`, `validate`, `grid` and `run` accept expression strings in the
following explicit fields. Arrays may mix TOML numbers and strings. Plain
numbers retain their existing behavior; all existing physical constraints apply.

| TOML key path (indices are zero-based) | String resolution / value unit |
| --- | --- |
| `system.lattice_vectors[i][j]` | float expression, `lattice_unit` |
| `system.lattice_vectors_with_units[i][j]` | expression plus length unit, resolved Bohr; every entry requires a unit string |
| `system.atoms[i].fractional[j]` | float expression, dimensionless |
| `system.atoms[i].cartesian[j]` | float expression, `lattice_unit` (Bohr with unit-bearing lattice) |
| `basis.ecutwfc_ry` | float expression, Ry |
| `basis.cutoff` | expression plus energy unit, resolved Ry |
| `basis.kshift[i]` | float expression, grid steps; still restricted to 0 or 0.5 |
| `basis.kpoints[i][j]` | float expression, fractional coordinate or dimensionless weight |
| `basis.kgrid[i]`, `basis.fft_grid[i]` | integer expression, count |
| `scf.max_iterations`, `scf.nbands`, `scf.extra_bands`, `scf.seed` | integer expression, count/seed |
| `scf.mixing_beta` | float expression, dimensionless |

`cartesian` is an alternative to `fractional`; specifying both is an error.
Names, species labels, paths, enums and booleans are not evaluated. Their existing
validation remains in force; paths and descriptive names are literal strings.
Integer expressions use `eval_expr_integer` from ADR 0014 (integrality tolerance
`1e-12*abs(value)`, exact zero, i64 range), then existing consumer constraints;
`"8/2"` is accepted, `"7/2"` is rejected. Numeric TOML integer ranges are unchanged.

Expressions support `+ - * / ^`, parentheses, unary minus, constants `pi`, `e`,
and `sqrt abs sin cos tan asin acos atan exp ln log10`. Trigonometric arguments
are radians. Names such as `a` are unsupported: write `"5.43/2"`, not `"a/2"`.
There is no implicit multiplication. Powers associate left (`2^3^2 = 64`),
and unary minus binds tighter than power (`-2^2 = 4`). Nonfinite results fail.
For quantity expressions, separate the final unit token with whitespace:
`"0.5*30 Ry"`, `"5.43/2 Angstrom"`. Legacy `"30Ry"` still works.
See [ADR 0014](decisions/0014-expression-inputs.md) for the evaluator contract and
[si_lda_expr.toml](../examples/si_lda_expr.toml) for a complete template (compact
`[structure]` form: lattice strings such as `"5.43/2"` and unquoted `1/4` in the
atom lines; `results.json` records them under `structure.lattice[i][j]` and
`structure.atoms line N coordinate M`).

```sh
dft-cli eval 'atan(0.5*pi)'
dft-cli eval '1/4'                  # 2.50000000000000e-1
dft-cli convert '1/4*30' Ry Ha      # 3.75000000000000e0
```

`eval` requires no units and rejects unit tokens. `convert` requires source and
target units even for expressions. Both print 15 significant digits in scientific
notation, return 0 on success and 2 on expression/usage/conversion errors.
Configuration evaluation errors retain status 1 and include the key path and
quoted original string, for example `system.atoms[1].fractional[2]` and `"1/0"`.

`validate` echoes every resolved string as `key_path: "original text" = value`.
`results.json` optionally adds `input_expressions`, an array of
`{"key_path":"system.atoms[1].fractional[0]","text":"1/4","value":0.25}`.
All numeric-field strings are recorded, including legacy quantity strings and
plain numeric strings; numeric TOML values are not recorded. Units follow the
table above. Cartesian records precede conversion to fractional coordinates.
Integer record values are f64 representations of accepted integers; typed
integer controls retain their integer precision. The block is absent for
plain-number inputs; schema version and all legacy output fields stay unchanged.
No expression evaluation or provenance recording occurs inside numerical loops.

### PBE selection and explicit pseudopotential override (P7B)

The required `[xc] functional` accepts exactly `"lda-pz"` or `"pbe"`.
PBE accepts UPF labels `PBE`, `SLA PW PBX PBC` and the older `SLA PW PBE PBE` (case/whitespace normalized).
A mismatching label is rejected unless `[xc] allow_functional_override = true`.
The default override is false. The original UPF label remains in species
provenance; PBE and override-enabled results.json records `xc`, `allow_functional_override`, and
`functional_override_applied`. Console output records the same selection and
both override flags. Legacy LDA without override retains its existing JSON schema
(absent flags mean false). This permits explicit code-to-code tests using an LDA
pseudopotential with PBE; it does not establish physical transferability.
Spin polarization remains unsupported: `nspin=2` is rejected as an unknown
input field, as are all other spin controls. No functional is inferred from
an unknown UPF label and no missing functional gets a silent TOML default.

The QE input generator accepts PBE results with boolean
`allow_functional_override` and `functional_override_applied` provenance.
It checks these against the stored UPF label, emits `input_dft = 'pbe'`, and
records the label and both flags in QE input comments. It reuses the same
pseudopotential basename and SHA-256 without reading or modifying the UPF.
Missing override permission for a mismatched label is an error. Legacy LDA
QE input remains byte-identical to the stored golden file.

### Historical oracle SCF diagnostics (P7P4)

`results.json` convergence history now includes `operator_applications` (number
of Hamiltonian vector columns, not block calls), `davidson_iterations_per_k`
and `operator_applications_per_k`, in the same order as `kpoints.points`.
These counters cover the main solve only. Each `fixed_point_certificate` has
its own counters with the same names; sum both to obtain total work, including
failed certification attempts. Existing `davidson_iterations` is unchanged.

The recorded engine options additionally include `residual_eigen_schedule` and
`free_electron_initial_guess`. Both default to true. These are Rust `ScfOptions`
controls, not new TOML input keys. Setting `residual_eigen_schedule=false`
selects the legacy `initial_eigen_tolerance`/`eigen_tolerance_decay` schedule;
those controls retain their original meanings in that mode. Setting
`free_electron_initial_guess=false` restores the seeded random cold start.
The new schedule requests `max(0.1*eigen_tolerance,
min(1e-2, 0.1*previous_density_residual))` Ha, initially 1e-2 Ha. The density
residual is the existing normalized density L2 norm, numerically in atomic
units. All convergence criteria and the tighter independent certificate remain
unchanged. Cold initial vectors select the lowest kinetic energies, with basis
index breaking ties; Davidson performs its existing Rayleigh–Ritz procedure
and seeded rank completion. Warm starts retain previous eigenvectors.

### P7P6: deterministic k-point threads

`[scf] threads = N` selects standard-library scoped workers for independent
k-point Davidson solves. The default is 1; 0 also means 1. The key accepts a
nonnegative TOML integer; negative, fractional, string, boolean and overflowing
values are rejected. Actual workers are capped at the number of retained k
points; Gamma always uses the original serial loop. No automatic core detection
or nested parallelism is enabled: each worker uses sequential faer and serial FFT.

Only independent solves run concurrently, including the fixed-point certificate
solves. Density, energy, weights, mixing and certificate reductions retain their
original sequential order. Numerical results are bit-identical across thread
counts; elapsed times are naturally different. `diagonalization_s` measures wall
time around the complete solve region, including worker startup and joins,
rather than summed worker CPU time.

`results.json.threading` retains `threads` (now the actual worker count) and
`backend`, and adds `threads_requested` (raw input, default 1) and `threads_used`
(`min(max(threads_requested, 1), number_of_k_points)`). `scf.threads` also records
the requested value. The backend description identifies scoped k-point workers
and sequential numerical backends.

Every scoped worker is joined before a solve error is returned. The lowest
zero-based failing k index wins, independent of completion order. Unwinding solve
panics become indexed numerical errors; the standard panic hook may still print
a diagnostic. Abort-mode panics and allocation/process failures cannot be caught.
The serial path also converts Davidson panics into indexed errors.

Benchmark inputs can opt in with `scripts/bench_scf.py --threads N`; omitting
that option leaves the generated input unchanged.

### P7PB: total thread budget within and across k points

`[scf] threads = N` remains a total budget (default 1; zero normalizes to 1).
For `nk` points, `outer = min(max(N, 1), nk)` and
`inner = max(1, max(N, 1) / outer)` using integer division. Thus
`outer * inner <= max(N, 1)`; remainders are unused. For example, N=8 and
nk=3 gives outer=3, inner=2; Gamma with N=4 gives outer=1, inner=4.

The `results.json` `threading` object adds `outer_threads` and `inner_threads`.
The existing `threads` and `threads_used` fields retain their historical
meaning (outer k workers), and `threads_requested` retains the input value.
Inner threads are a budget: a smaller block may use fewer workers. Timings
include thread creation and joins. The backend description now mentions bands.

Within a k point, Hamiltonian block vectors and density band transforms use
scoped standard-library threads with persistent numerical scratch. Density
contributions are reduced in ascending band order, then ascending k order.
Each vector uses the existing FFT arithmetic. Single-thread runs spawn no inner
threads; small matrix operations and individual FFT transforms remain serial.
No numerical tolerance, occupation, default band count or SCF algorithm changes.

`bench_scf.py --cases si8` adds the 8-atom conventional cubic Si cell at
5.43 Angstrom and 30 Ry, with default bands and the supplied read-only UPF.
The starting binary fails to converge its Davidson solve for this input;
therefore this case currently reports failure, not an accepted SCF speedup.
Benchmark records add `phase_medians_s` and `engine_total_median_s`; the older
last-run fields and default case selection retain their meanings.

## Pseudopotential registry (P9B)

Offline commands use the embedded metadata-only registry:

```sh
dft-cli pseudo list [--element Si] [--supported]
dft-cli pseudo show ID
dft-cli pseudo verify /outside/file.upf [--id ID]
dft-cli pseudo path
dft-cli pseudo suggest SiO2
dft-cli pseudo suggest Si O
dft-cli pseudo fetch ID [--yes] [--offline]
baandi inspect-upf /outside/file.upf --json
```

`pseudo --registry /outside/registry.json COMMAND` selects an explicitly trusted
registry; validate it first with `python3 -I scripts/pseudo_registry_check.py`.
Unknown/mismatching identities and fetch failures return nonzero. JSON inspection
returns exit 0 for a completed report, with `supported_by_engine: false` and
reasons for unsupported/invalid contents; I/O failures return nonzero. Existing
text inspection behavior is unchanged. Suggestions require verified identity and
engine support, rank ascending source wavefunction cutoff (Ry), unknown last, then
ID; they print XC and reasons and do not select a potential for a calculation.

Fetch accepts only verified, supported entries with verified licenses. It rehashes
cache hits and checks provenance. Offline misses fail without network. Online
misses require `--yes` and then fail with the deliberately unavailable P9A transport;
the hash-verifying publication path is implemented and tested with synthetic data.
`BAANDI_PSEUDO_DIR` overrides the platform cache; it must be absolute and fetch
rejects repositories. The initial registry has no verified files. Input `registry:`
resolution is a future P8G contract, not implemented config syntax.

See [the user guide](howto-pseudopotentials.md) for platform cache paths and
[source evidence, schema and fetch contracts](architecture/pseudopotential-registry.md).
## Volumetric output (P8B)

The optional `[output.volumetric]` table accepts required nonempty `quantities`
(from `density`, `elf`, `hartree`, `local_potential`, `partial_charge`) and `formats`
(from `cube`, `xsf`, `vasp`, `vti`). Duplicates and unknown keys/values are rejected. Optional
`kpoint` (default 1) and inclusive `bands = [first,last]` (default `[1,1]`) are
one-based and apply only to `partial_charge`. Partial charge is unweighted,
with one unit of integrated probability per selected band. Files are named
`<quantity>.<format>` in the normal output directory and cannot overwrite
existing files/symlinks. Raw density output is unchanged.

Normal `run` emits the requested files after the final SCF state is returned.
The `vasp` format uses `<quantity>.CHGCAR` for density and partial charge,
`<quantity>.LOCPOT` for the potentials, and `elf.ELFCAR` for ELF; other suffixes
match the format name. VASP density is multiplied by cell volume, potentials are
converted to eV, and ELF is dimensionless. VTI contains an Angstrom affine grid
and explicitly named atomic-unit scalar arrays. Export failures use exit 5.
The existing dft-physics dependency is now a runtime dependency (approved
manifest exception); no new package was added.
See [the viewer guide](howto-volumetric.md) for units, pseudopotential caveats,
periodic endpoints and the independent Python validator, and
[ADR 0021](decisions/0021-volumetric-output.md) for numerical and format contracts.
## Fixed-density bands and DOS (P8A)

```sh
baandi bands input.toml [--output-dir DIR]
baandi dos input.toml [--output-dir DIR]
python3 -I scripts/plot_bands_dos.py DIR/bands.csv DIR/dos.csv -o DIR/figure.svg
```

Both commands run verified reference SCF then reference fixed-density NSCF
by default (strict requests use the oracle). `[scf] threads`
controls both stages. No change is made to `run` output behavior. The new
commands produce their spectral files, not `run`'s density/restart outputs.
`bands` requires Python 3 for its ready SVG; the plot script has no third-party
dependencies. See the complete, non-programmer [guide and measured Si example](howto-bands-dos.md).

Optional `[bands]` keys: exactly one of `preset = "fcc" | "bcc" | "sc"` or
`points = [{label="Gamma", fractional=[0,0,0]}, ...]`; points may set
`break_before=true`. Sampling is `points_per_segment` (default 20 **intervals**)
or `spacing_inv_bohr`, mutually exclusive. Primitive preset geometry must
match the documented ordered convention up to a proper rigid rotation.
`nbands`, `eigen_tolerance_ha` (default 1e-8), and `max_iterations` (default 400)
control the NSCF Davidson solve. At least occupied + 4 bands are required.
All bands use the strict residual tolerance; degenerate top multiplets can
need more bands/iterations. Nonconvergence identifies the k index.

Optional `[dos]` keys: `dos_kgrid` (default twice SCF grid dimensions, or 2×2×2
for legacy Gamma), `sigma_ev` (default 0.1 standard deviation), `spacing_ev`
(default maximum spacing 0.01), `window_ev = [min,max]` relative to the sampled
VBM (default spectrum extent plus 8 sigma tails), and the same `nbands`,
`eigen_tolerance_ha`, `max_iterations` controls. Explicit non-Gamma SCF point
lists require an explicit DOS grid. Time reversal is always used for DOS;
weights sum to one and spin multiplicity two is included. New table numeric
fields currently accept literal TOML numbers, not expression strings.

Both commands also write routing metadata to `results.json`.
Band outputs: `bands.csv`, `bands_labels.csv`, `bands.json`, `bands.dat`,
`bands.dat.gnu`, `bands.agr`, `EIGENVAL`, `bands.svg`. DOS outputs: `dos.csv`,
`dos.json`, `dos.dat`, `dos.agr`, `DOSCAR`, `dos.svg`. Units, column layouts,
public format references, and format-specific limitations are in the guide.
The VBM is the maximum occupied eigenvalue over the computed sampling; JSON
stores its absolute Hartree offset. No Fermi energy is computed. DOSCAR's
nominal Fermi slot is a documented VBM-zero placeholder. These are rust-dft
exports, not calculations by the other codes. Output input-alias/symlink/hardlink
checks occur before computing. Exit codes are 1 input, 2 UPF, 3 SCF exhaustion,
4 numerical/noninsulating/NSCF failure, 5 I/O/plot failure. Writes are not a
multi-file transaction; check exit status before using files.
## Many-band fixed-density solve `baandi nscf` (R1)

```sh
baandi nscf input.toml [--output-dir DIR] [--checkpoint-dir CP]
```

Reference SCF (verified, as `bands`), then the R1 many-empty-band solve
(`docs/roadmap/rpa-crpa-plan.md` 3.2) of the SCF density on the `[nscf]` k
points. Requires the reference driver. Every returned band carries a fresh
residual `||H psi - e psi||` (Ha) from an independent H application; the run
fails (exit 4) if any band exceeds `eigen_tolerance_ha`.

```toml
[nscf]
bands = 400                 # per channel and k; occupied + 4 <= bands <= N_PW(k)
band_solver = "dense"       # dense (default) | chebyshev | davidson
eigen_tolerance_ha = 1e-6   # residual certificate (default 1e-6 Ha)
k_mesh = [8, 8, 8]          # optional: Gamma-centered FULL mesh, no symmetry
                            # reduction; omitted = the [basis] k points
buffer_bands = 40           # chebyshev only (default max(8, bands/10))
filter_degree = 10          # chebyshev only (default 10)
max_iterations = 300        # chebyshev only (sweeps, default 300)
```

- `dense`: explicit H_k (kinetic diagonal, local V(G-G') from one DFT of the
  gathered potential, nonlocal P D P^H) and the complete faer Hermitian EVD
  (all N_PW eigenpairs, the lowest `bands` kept). Intended for N_PW up to
  about 6000 (memory about 3 N_PW^2 x 16 B per rank; every rank solves every
  k with the replicated matrix, bit-identical across rank counts). This is
  both the small-cell production path and the oracle of `chebyshev`.
- `chebyshev`: Chebyshev-filtered subspace iteration on `apply_block` with
  `buffer_bands` uncertified buffer columns (discarded) and locking of
  converged leading bands; the spectral upper bound is rigorous
  (max T + max V + nonlocal bound). Defaults are initial values from the R1
  fixtures, not yet calibrated on the generality set.
- `davidson`: the existing all-bands-strict reference Davidson (`bands`).

Outputs: `nscf.json` (metadata, atoms, k points, per-k basis size and solver
work, `band_data.eigenvalues_ha`/`residuals_ha` as channel x k x band,
absolute Hartree, BAANDI G=0 convention, not VBM referenced),
`nscf_eigenvalues.csv` (`channel,k_index,kx,ky,kz,weight,band,energy_ha,energy_ev,residual_ha`),
`EIGENVAL` (VASP layout, absolute eV, k weights, occupations 2/0 or 1/0 per
spin), and `results.json` (= `nscf.json`). `--checkpoint-dir` writes one
`nscf_bands_v1` unit per completed (channel, k) and a manifest last
(`docs/checkpoint-format.md`, "NSCF band units"); a rerun with the same
directory resumes every matching unit after re-certifying its residuals, and
rejects units whose fingerprint (input, UPF, SCF density, k list, solver
settings, ranks, threads, platform, backend, code version), partition or
checksum differs. QE oracle protocol: `tests/reference/response/r1/README.md`.

## Dielectric tensor `baandi dielectric` (R2)

```sh
baandi dielectric input.toml [--output-dir DIR]
```

Reference SCF (verified), then the optical-limit (q -> 0) RPA dielectric
tensor of an insulator (`docs/roadmap/rpa-crpa-plan.md` R2, ADR 0054):
NSCF bands on the Gamma-centred full mesh (dense EVD by default, every band
residual-certified), chi0(q -> 0, i omega) by the sum over states with k.p
head and wings (velocity including the nonlocal commutator), eps_M with and
without local fields at omega = 0 and on a mapped Gauss-Legendre imaginary
grid. Metals, spin-polarized inputs and non-reference drivers reject.

```toml
[response]
ecut_chi_ha = 3.0           # response sphere (Ha), <= 4 x ecutwfc
bands = "auto"              # auto = N_G(ecut_chi) clamped to the smallest basis; or a count
band_solver = "dense"       # dense (default) | chebyshev
k_mesh = [8, 8, 8]          # Gamma-centred full mesh (no symmetry reduction)
head = "kp"                 # kp only (finite q is an internal check)
local_fields = true         # headline tensor; both are always written
eigen_tolerance_ha = 1e-6   # NSCF residual certificate
[response.frequency]
grid = "gauss-legendre"     # only value (minimax later)
points = 16
omega0_ha = "auto"          # or a scale in Ha
```

Outputs: `epsilon.json` (settings, spectrum, eps_infinity tensors with and
without local fields, per-frequency tensors, head tensor L in Bohr^-1 Ha^-1,
units and conventions), `epsilon_M.csv` (`index,omega_ha,omega_ev,weight_ha,
nlf_xx..nlf_yz,nlf_avg,lf_xx..lf_yz,lf_avg`), `epsilon_M.dat` (gnuplot:
omega_ev, averages, lf diagonal), `chi0_head.dat` (L versus i omega) and
`results.json` (= `epsilon.json`). Oracle protocol:
`tests/reference/response/r2/README.md`.

## RPA correlation energy `baandi rpa` (R3)

```sh
baandi rpa input.toml [--output-dir DIR] [--checkpoint-dir DIR]
```

Reference SCF (verified), then the RPA correlation energy of an insulator
from the ACFDT on the imaginary axis (`docs/roadmap/rpa-crpa-plan.md` R3, ADR
0055): `E_c = sum_q w_q (1/2pi) int dw Tr[ln(1 - v chi0(q, i w)) + v chi0]`,
NSCF bands on the full `[response] k_mesh` (Gamma-centred), q on the same
mesh reduced by the crystal group plus time reversal, `ln det` by Cholesky,
the q = 0 term as the Lebedev direction average of the k.p head/wings limit,
one pass over the pair densities for the whole cutoff series, and the
`(E_cut^chi)^{-3/2}` extrapolation (plus a 1/N_G diagnostic fit). The
`[response]` keys `bands`, `band_solver`, `k_mesh`, `eigen_tolerance_ha`
and `[response.frequency]` apply as for `dielectric` (`bands = "auto"` ties
the band count to N_G of each cutoff; an integer uses that count for every
cutoff). Collinear `[spin]` inputs with an integer moment (insulating in
each channel; functional lda-pw or pbe) give `chi0 = chi0_up + chi0_down`.
Metals reject.

```toml
[rpa]
ecut_chi_ha_series = [4.0, 5.0, 6.0, 8.0]   # default [response.ecut_chi_ha]; ascending, <= 4 x ecutwfc
q0_directions = 26          # Lebedev order 6 | 14 | 26 | 50
q_symmetry = "crystal"      # crystal (default) | time-reversal | none
```

Outputs: `rpa.json` (settings, spectrum, E_c per cutoff in Ha/cell and
meV/atom, extrapolation with residuals and the plan-2.5 linearity check,
per-q values, q = 0 direction-set check against a 24 x 48 product rule,
frequency terms, Cholesky pivot and Hermiticity diagnostics),
`rpa_q.csv` (`q_index,q1,q2,q3,weight,multiplicity,optical,ecut_chi_ha,
response_size,e_c_q_ha,weighted_ha,min_pivot,hermiticity`),
`rpa_extrapolation.csv` (`ecut_chi_ha,x,response_size_q0,bands,
e_c_ha_per_cell,e_c_mev_per_atom,fit_ha_per_cell,residual_mev_per_atom`),
`rpa_frequency.csv` (q-weighted integrand per frequency and cutoff) and
`results.json` (= `rpa.json`). `--checkpoint-dir` writes one `rpa_q_v1`
record per irreducible q (IEEE bits, fingerprint of the input and the SCF
density) and resumes matching records; a mismatching record rejects. Oracle
protocol: `tests/reference/response/r3/README.md`.

## Full input preflight (P8G)

`baandi validate input.toml [--json]` now opens and validates the referenced
UPF files, resolved relative to the input file. This supersedes earlier descriptions
of `validate` as a geometry-only check. `grid` remains a geometry/grid inspection.
`run` invokes the identical preflight before constructing an SCF problem or writing
outputs. No density/checkpoint data is read and no SCF is performed by preflight;
UPF radial arrays are parsed to establish that the potential is supported.

Existing string entries remain supported. Custom species labels require an explicit
chemical symbol; symbols are case-sensitive:

```toml
[pseudopotentials]
Si = "Si.UPF"
Si_up = { path = "Si.UPF", element = "Si" }
# Deliberate identity-mismatch experiment only:
Fe = { path = "Si.UPF", allow_element_mismatch = true }
```

The declared element (or chemical-symbol label) must match the UPF header element.
An override does not change the potential or electron count. Overrides are printed
and recorded, including permission enabled without a mismatch. Custom tags still
need a valid explicit element even with the override. Functional compatibility uses
the engine's existing label matcher and `xc.allow_functional_override` permission.

Checks include cell/coordinates, k-point quadrature, supported UPF data, finite
positive tolerances, positive iteration and thread counts, mixer name and beta in
(0,1], positive integral even valence-electron count, occupied bands, and the
basis/subspace capacity at every resolved k point. A successful preflight does not
guarantee SCF convergence, a gap, numerical stability, or adequate physical accuracy.

Cutoff rule: warn when a finite positive UPF `wfc_cutoff` (Ry) exceeds
`basis.ecutwfc_ry`; zero/nonpositive/nonfinite metadata gives no recommendation.
This is a minimal wavefunction-cutoff advisory, not a density-cutoff or convergence
certification. The FFT grid and plane-wave counts are enumerated with the same
basis APIs as the run. Memory is an array-payload estimate for orbitals at all k
points plus one real and one complex grid, in bytes; scratch, projectors, basis
storage and allocator overhead are excluded. It is not a peak-memory bound.

Text output includes the UPF composition and labels, atoms, electrons, XC, requested
k mesh/shift (or Gamma/explicit list) and resolved point count, cutoff in Ry, bands
and threads. Overrides identify the actual UPF header material.
Validation errors retain exit 1 (command-line syntax errors use clap exit 2);
warnings do not change exit 0. JSON mode writes one JSON object to stdout on
success; errors retain the ordinary stderr diagnostic and nonzero exit.

The version-1 preflight JSON object has `schema_version`, `valid`, string arrays
`warnings` and `overrides`, `summary`, integer `electrons` and `bands`, integer
array `plane_waves_per_k`, three-integer `fft_grid`, integer
`estimated_array_bytes`, and `memory_note`. Successful runs add this object under
`results.json.preflight`, including runs that exhaust their iteration budget.

Compatibility note: example inputs containing `/absolute/path/to/Si.UPF` require
substitution of a local supported Si UPF. Tests use generated synthetic Si headers;
the numerical fixture arrays are unchanged. Missing/unsupported UPFs and functional
mismatches now fail run's preflight with exit 1, rather than the previous late-stage
exit 5/2. Zero threads and mixing beta above one are rejected before solver setup.
Output I/O failures still use exit 5; numerical failures still use exit 4.
### Density mixing

Production accepts `scf.mixing = "plain" | "broyden" | "pulay"` (the last is
an alias), `mixing_beta`, `mixing_history`, and `reference_preconditioning =
"plain" | "tf"`. The legacy `linear` and `kerker-pulay` values and the
`mixing_q0_inverse_bohr` and `mixing_metric` keys are no longer accepted.

### Oracle cutoff ladder compatibility

`scf.cutoff_ladder = "off"` disables the strict oracle's historical coarse
initialization. Omission retains that frozen oracle default. The production
reference path accepts `off` as a no-op. `on` is an unknown value and
`cutoff_ladder_fraction` is an unknown key.

### Oracle band accuracy fields (P7PC)

`results.json.band_accuracy` describes the legacy first-k eigenvalue list.
For explicit k-point output, each `kpoints.points[]` also has `band_accuracy`.
Each entry contains `residual_ha` (residual vector 2-norm), `buffer` and
`converged` (whether that band's requested residual target was met). Existing
energy, eigenvalue and convergence fields retain their names and units.

Occupied bands and the lowest empty band use the requested strict tolerance.
Higher empty bands use `max(requested_tolerance, 1e-5)` Ha and are printed with
`(buffer; less accurate)`. Their printed decimal places do not imply strict
accuracy. At the solver iteration limit buffers can be returned with
`converged=false`; all strict bands must still pass. A residual bounds distance
to the spectrum, not the error in an individually indexed member of a cluster.

Fixed-point history certificates add `strict_residuals_per_k_ha` and
`buffer_residuals_per_k_ha`. Only the former belong to the eigenpair certificate;
the latter are separate informational measurements. The sampled-gap test is
unchanged and uses the strict lowest empty band. Eight bands for four occupied
states means five strict bands and three buffers, not four buffers. Default
`extra_bands=4` is unchanged. The engine uses at least six subspace columns per
requested band; the configured `davidson_subspace` is a minimum working capacity.

Intermediate SCF history eigen residuals may be recurrence residuals while the
requested tolerance is above the final `eigen_tolerance`. Final-result band
residuals and all fixed-point certificate arrays remain true operator residuals;
final-accuracy maps always perform that check. This removes duplicate operator
work without weakening the final acceptance tests.

## Optional agent preflight findings (P11K, partial implementation)

`baandi validate INPUT --json` adds `findings_schema_version: 1`, typed `findings`
and a read-only `structure` summary to successful reports. Codes currently cover
cutoff suggestions and explicit element/functional overrides; each carries a
severity, TOML key path, typed evidence and fix hint. Structure vectors are rows
in Bohr and atom positions are fractional. Legacy text warnings, verdicts, exit
codes and `results.json.preflight` persistence are preserved; no agent is required
and the CLI makes no network call. Failed validation still returns stderr text
and a nonzero exit, not a findings JSON envelope.

Use the existing `explain INPUT` for human explanation. `baandi check --explain`
is not currently a supported command. The external advisory/patch workflow,
restricted-field approval rules, proposed additional structure checks and additive
provenance contract are specified in [agent preflight](architecture/agent-preflight.md).
Proposal validation, applying approved diffs and writing decision sidecars are
not implemented. Agent advice cannot change a deterministic verdict or modify
input automatically.

## Completed optional preflight review (P11K)

This section supersedes the earlier partial-implementation description above.

`dft-cli check INPUT --json` is an alias for `validate` and emits deterministic
findings on success and failure (exit 0 valid, 1 invalid). `check INPUT --explain`
prints the findings and authority explanation without an agent. Successful reports
retain legacy fields and add `findings_schema_version: 1`, typed findings and a
read-only structure summary. Failure reports identify stopped coverage rather
than inventing unavailable metrics. Runs use the same deterministic rules.

Optional `[preflight]` thresholds enable warnings for minimum periodic distance,
cell volume/skew, explicit slab vacuum and reciprocal k-mesh spacing. Overlapping
atoms and invalid cells fail. Cutoff suggestions, electron parity and species
identity remain deterministic. All units, codes and policy fields are documented
in [agent preflight](architecture/agent-preflight.md).

`dft-cli preflight-review INPUT PROPOSAL.json` validates and displays a proposed
diff without changing input or recording approval. Add `--decision approved`
(or `rejected`), `--actor NAME`, `--reason TEXT`, and `--output-dir RESULTS` to
record an explicit decision beside `results.json`. Approval requires a valid
candidate and fresh source, UPF and findings hashes. The immutable review sidecar
contains proposal, decision, candidate and recheck; existing results are untouched.
Even approved proposals are never applied by this CLI. There are no network calls,
UPF downloads or mandatory agent dependencies. See the linked contract for the
strict full-file unified-diff subset and versioned proposal fields.

## Collinear fixed integer spin (P13B / MF03)

See [the collinear guide](user/collinear-spin.md) for `[spin]` keys, full-mesh
requirements, fixed-sector interpretation, certificates, reproducible evidence
and limits. Supported polarized XC choices are `pbe` and `lda-pw`; the latter
also supports unpolarized runs. `lda-pz` remains unpolarized only. A collinear
`run` writes the version 2 spin result profile and channel/total/magnetization
cubes; omitted spin settings preserve version 1 output. `validate` and `run`
share sector/parity/capacity, axis, unsupported-functional and symmetry checks.

### P13C NC datasets and NLCC

`baandi inspect-upf FILE --json [--manifest docs/data/nc-datasets.json]`
reports SHA-256, ordered one-based projector channels, wavefunction/mesh counts,
original XC and relativistic labels, NLCC, and cutoff hints in Ry (absent hints
are null). The optional manifest is matched by hash, never filename; missing or
ambiguous identity and element mismatches fail. License provenance comes from
that manifest. Text mode prints facts and blockers before numerical validation.
JSON inspection exits zero when the report can be produced even for unsupported
content: callers must examine `supported_by_engine` and `blockers`. Inspection
and a successful parse are not material qualification.

The five PseudoDojo files now parse without modifying the vendor or dependencies.
The exact third-party failure was `missing field @wfc_cutoff`; the old adapter
also rejected `PP_BETA.4`. Compatibility normalization in dft-upf validates original
numbered suffixes, indices, order, channel count and D before use. Extra numbered
nodes map to repeatable third-party enum variants without dropping or reordering
any array, index, occupation or D entry. Missing informational header/mesh
attributes receive neutral reader-only defaults; the mesh count derives from the
header. Only the explicit PP_R and PP_RAB arrays enter radial numerics. Original
missing metadata remains absent in inspection; `raw()` is explicitly a normalized
compatibility view, not an exact representation of the source XML. A finite
projector sample at r=0 is preserved: its r*u*j_l quadrature weight is exactly
zero, with a bit-exact synthetic test rather than an acceptance tolerance.

PP_NLCC is rho_core(r), electrons/Bohr^3, not 4*pi*r^2*rho. Its spherical Fourier
transform uses the existing Simpson/3/8 index quadrature, shell caching at setup,
1/volume normalization and atomic phases on the density sphere/grid. The prepared
core grid is immutable and never enters electron count, Hartree or orbital
density. LDA-PZ, LDA-PW and PBE evaluate XC on valence+core; collinear LDA-PW/PBE
split the core equally between channels, including GGA gradients. Band double
counting uses valence alone. `energies.nlcc`, present only for NLCC, exposes core
charge, core-potential integral (audit only) and valence-potential integral.
The XC energy already includes core; never add the core audit integral to total E.
Local-potential volumetric output follows the same XC convention.

Negative combined-density rules are unchanged: LDA-PZ and unpolarized LDA-PW
allow their existing <=1e-14 Bohr^-3 roundoff clamp; unpolarized PBE and both spin
functionals reject any negative combined density. No separate clipping or
renormalization of core samples occurs. Fourier truncation can make a coarse
core grid infeasible, and the error names the combined NLCC density. The density
threshold remains 1e-10 Bohr^-3. Derivative oracles avoid threshold crossings.
At that stage forces and stress were unavailable; P20A/P22A below add strict certified derivatives. NLCC checkpoint v1 export/import rejects
explicitly because that format cannot represent the new ledger; ordinary v1
encoding/decoding is unchanged. A spin model identity records active NLCC.

Reproduction (all real files remain external):

```sh
export DFT_NC_DIR=/absolute/external/pseudodojo/ex
python3 -I scripts/check_upf_headers.py --binary target/debug/baandi \
  --output tests/reference/datasets/pseudodojo-headers.json
cargo test --release -p dft-cli --test all inspect_upf::real_nc_headers -- --ignored --nocapture
cargo test --release -p dft-engine --test all nlcc:: -- --include-ignored --nocapture
cargo test --release -p dft-engine --test all real_nc:: -- --ignored --nocapture --test-threads=1
# Additional discretization diagnostic; does not change engine defaults:
DFT_NC_CUTOFF=30 cargo test --release -p dft-engine --test all real_nc::isolated_atoms_pbe_smoke -- --ignored --nocapture
```

Frozen synthetic caps: radial/atomic integrals 1e-10 relative, XC directional
finite difference 1e-7 Ha per dimensionless perturbation with three h steps,
translation energy 1e-7 Ha. The translation cap is this ticket's explicit
pre-measurement choice at the MF06 derivative energy scale; the source table
specified no separate translation-energy cap. Cubic, skew and elongated cells,
even/odd radial meshes, spin swap and zero-spin reduction are covered. Five
coupled synthetic projectors are checked against analytic Gaussian radial
transforms and the spherical-harmonic addition theorem. Real-file D assembly
is independent of the production matrix assembly, but reuses its radial
transforms; it is not an independent scattering/ghost oracle.

Evidence and commands are in `tests/reference/datasets/p13c-status.json` and
`pseudodojo-headers.json`. Real atom runs use a 10 Bohr cubic cell, Gamma, fixed
spin sectors, 20/30 Ha and at most 60 iterations. Failures and unconverged states
are retained as smoke diagnostics, never labeled successful SCFs. Real finite
atomic-density tables have small charge deficits; they are reported without
renormalization and are not certified against the analytic 1e-10 normalization
cap. All five datasets remain unqualified: cutoff scans, ghost/scattering tests
and matched external-code validation are absent. No QE agreement is claimed.

README regeneration and its specification tests retain the existing evidence.
Adding a new README result renderer and dashboard/session publication remains
outside this ticket's explicit owned-file list.

The two-atom skew-cell total-SCF translation test additionally holds the
wavefunction cutoff at 6 Ha and refines only the FFT grid. PBE fails at
18x15x20 (3.0781221274e-6 Ha), passes at 36x30x40
(6.7368192358e-8 Ha), and improves to 5.1714472704e-9 Ha at 54x45x60.
The cap stays 1e-7 Ha throughout; coarse-grid failure is retained in evidence.
This is a resolved-grid invariance check, not a promise that default grids give
that tolerance for every system. Production grid/cutoff defaults are unchanged.

## P13D bulk NC XC floor

`xc.density_floor` is no longer an input key. The strict oracle retains its
historical NLCC-only floor internally; production uses its reference XC policy.
Historical floor measurements remain in [bulk smoke evidence](validation/materials-smoke.md).

### Standard convergence profile (ADR 0035)

The input key `scf.convergence_profile` was **removed** on 2026-11-16 (user
decision, ADR 0043): an input that still contains it (any value) is an input
error that names the replacement. Subject to the explicit strict/G4D routes, every command (`run` in every execution mode,
`relax`, `bands`, `dos`, `checkpoint`, `restart`, `explain`) uses the standard
profile with the fixed-point verification (next section; single path complete
since ONEPATH-4). `standard_threshold_ha`
(positive, finite, default **5e-9 Ha**, frozen P17A E1) sets its accuracy;
`verify = "off"` disables the reference verification; it does not restore
the removed legacy standard implementation.
The strict path is a reference/test tool only: `BAANDI_REFERENCE_STRICT=on`
(environment) runs the same input on the strict path with its certificate;
strict arithmetic, certificate, output schema version and omitted-extension
fields are unchanged there. Collinear spin and Fermi-Dirac inputs run the
standard profile too since ONEPATH-3 (see below).

Reference stops on the total reciprocal-density residual metric (without
per-electron division), represented as dr2 in Ry. The eigenvalue-change
threshold starts at 1e-2 Ry = 5e-3 Ha and ratchets as
`max(1e-13, min(previous_ethr, 0.1*dr2/max(1,N_e)))` in Ry. On the first map
all bands use that threshold; subsequently empty bands use
`max(5*threshold_ha, 5e-6 Ha)`. This is Ritz-change stopping, not the oracle's
occupied/first-empty residual certificate. Retry and verification work are
charged separately; see [driver/solver contract](design/reference-scf.md).

The independent fixed-point verification is standard-class evidence, not a
strict certificate or a proof of spectral completeness. `scf.spectral_guard`
is removed. Historical P17A profile data below retain their original driver.

`python3 -I scripts/equal_accuracy.py --output-dir /fresh/path` runs strict,
two tight references, three standard thresholds and strict/Hartree E4.
Exit 3 means incomplete evidence, including expected unavailable references;
work is still reported when available. Use `--qe-output /path/pw.out` (repeatable),
`--qe-reference /path/tight.out`, and optionally `--qe-density` plus
`--qe-reference-density` for explicit QE files. Set `--cases ''` for QE-only.
Raw QE parsing was tested on all four existing k222/k222s/si30 outputs.
The validation-claim scripts reject non-strict or explicitly uncertified results.
See [measured accuracy, limitations and commands](performance/p17a-standard-profile.md).

### Single SCF path and fixed-point verification (ADR 0043, default since 2026-11-16)

Production Reference uses the standard profile with `standard_threshold_ha` from the
input (default 5e-9 Ha) and reference Broyden beta 0.7/history 8, followed by a **fixed-point
verification** after the stop rule fires: one more ordinary map at the
delivered output density (warm start, eigen tolerance = the next ratchet value)
passes when the Coulomb fixed-point residual `E_H[F(rho_out) - rho_out]` is
below the threshold (and, with `BAANDI_STANDARD_RESIDUAL_GUARD=on`, the default,
the residual estimate of that solve; this guard is an empirical estimator, not
an error bound, see ADR 0043). An adopted predictor can defer an attempt;
verified success always requires an actual independent map. A failed verification continues SCF and verifies
again at the next stop; the delivered state is always the converged step's own
(verification never changes a number).

`[scf] verify = "fixed_point" | "off"`: default `fixed_point`; `off` skips the
verification; it does not select a different driver.

`scf.driver = "reference"` is accepted as a no-op. Production always uses
Reference unless `BAANDI_REFERENCE_STRICT=on` requests StrictOracle, or a
free-moment collinear Fermi-Dirac PBE input requires the recorded
`G4D_FALLBACK` strict oracle. The latter is still unqualified on the reference
path. `scf.driver = "legacy"` is an unknown value. `REFERENCE_SCF` is no longer
a registered switch. There is no legacy standard driver and no retry on engine errors.

Legacy-only keys are ordinary unknown-key errors, including `xc.density_floor`,
`scf.mixing_q0_inverse_bohr`, `mixing_metric`, `hartree_mixing`, `spectral_guard`, `locking`,
`preconditioner`, `davidson_capacity_per_band`, `energy_tolerance_ha`,
`density_residual_tolerance`, `eigen_tolerance`, `standard_stall_guard`,
`standard_density_forcing`, and `cutoff_ladder_fraction`. The energy-unit
aliases of the removed tolerances are also unknown. `start_density` and
`start_wavefunctions` accept only `"atomic"`; omitted oracle settings preserve
its historical defaults. These errors also apply with the strict switch on.

Every selection prints one JSON-bearing stderr line. Result metadata includes
`scf.driver` (`reference`, `strict_oracle`), `scf.driver_reason` (nullable)
and `scf.driver_source` (`default`, `env`, `input`). Source describes the winning
request even when a feature requires fallback. `reference_driver_fallback_reason`
is retained. Bands/DOS also write `results.json`; checkpoint/restart write a
`<checkpoint-output>.results.json` companion without changing checkpoint v1.
The stdout-only `explain` and `refscf-map` commands include the same `scf` object
in their JSON output. The diagnostic's `--solver` is an explicit input request;
STRICT takes precedence and retains residual certification.

`BAANDI_REFERENCE_STRICT=on|off` (default `off`) forces the strict reference path
with its fixed-point certificate for accuracy gates and tests; the standard-only
keys of the input (`standard_threshold_ha`, `verify`) are then ignored, which the result records
(`single_path.status = "reference_strict"`).

Every result carries `single_path` (`status`: `applied` or `reference_strict`
with `reason`; `not_applicable` is no longer produced since ONEPATH-4;
`effective_profile`; `verification`:
`fixed_point`, `off` or `strict_certificate`) and `execution` (review F01:
`requested` controls, `effective_profile`, `standard_threshold_ha`,
`verification`, `effective_solver` (`real_gamma_lean_davidson`,
`real_gamma_classic_davidson`, `complex_davidson` or an MPI distributed solver),
`real_gamma` and its fallback reason, `davidson_mode`, `lean_solves`, `backend`
(`linear_algebra` mkl or pure, `mpi_feature`, `ranks`, `threads`),
`parallel_model` and `non_default_switches`; the complete switch table stays in
`scf.switches`). Verified runs carry `verified`, `verification` (every attempt:
`coulomb_error_ha`, `threshold_ha`, `eigen_tolerance_ha`, `residual_bound_ha`
(the residual estimate; name kept for compatibility), `density_residual`,
`occupied_eigenvalue_change_ha`, information-only `strict_criteria_met`, work and
`wall_s`) and `timings.verification_s`; verification work is also in each history
entry's `fixed_point_certificate` and in `timings.certificate`.

Forces accept a standard state with a passed verification; `forces.preconditions`
records `standard_threshold_ha`, `fixed_point_verification_passed`,
`verification_attempts` and the last attempt's `verification_coulomb_error_ha`
and `verification_residual_bound_ha` (ONEPATH-1). The forces are computed with
the same formulas as on the strict path, from the converged step's own state.
`output.forces` with `verify = "off"` is an input error.

Fixed-cell relaxation (`baandi relax`, `relax.mode = "ions"`, the default) offers
`relax.method = "bfgs"` (default), `"fire"` and the opt-in `"precon_lbfgs"`
(preconditioned L-BFGS with a bond-spring model Hessian and an Armijo line
search, ions mode only; [ADR 0058](decisions/0058-precon-lbfgs-ionic-optimizer.md),
details and records in [relaxation](user/relaxation.md)). It runs
every ionic step on the standard path with the verification (ONEPATH-1, user
decision 2026-11-16): a failed verification continues that step's SCF, warm
starts and `start_extrapolation` are unchanged, and the relaxation
`results.json` carries `single_path`, `scf.standard_threshold_ha` and a
`verification` record per frame (`passed`, `threshold_ha`, `attempts`,
`coulomb_error_ha`, `residual_bound_ha`, `strict_criteria_met`, `h_vectors`;
no wall time in this payload). Reference optimizer resume lacks an orbital
seed and is not guaranteed bit-identical; see [relaxation](user/relaxation.md). `verify = "off"`
with `[relax]` is an input error. The threshold is `scf.standard_threshold_ha`
(default 5e-9 Ha; for `relax.mode = "ions"`/`"ions_cell"` without an explicit
value, min(that default, `force_tol_ha_bohr`^2/3200), 4.73e-11 Ha at the default
force tolerance, `threshold_source = "relax_force_default"`, ADR 0057).
**For force-sensitive runs (tight `force_tol_ha_bohr`, small
`energy_tol_ha`, phonon-like finite differences) tighten the threshold**: the
SCF energy is resolved to about the threshold, so an ionic energy test at
1e-12 Ha needs a threshold of the same order (the synthetic oracle in
`tests/relaxation.rs` uses 5e-13 Ha), and the measured force differences
against the strict reference shrink with the threshold (ledger ONEPATH-1;
dev08 request `performance/requests/onepath1-forces-relax.md`).

Stress (`output.stress`) and the variable-cell relaxation modes `cell` and
`ions_cell` run on the standard path with the verification since ONEPATH-2
(user decision 2026-11-16; the reasons `stress` and `stress (variable-cell
relaxation)` are gone). The stress needs a passed verification exactly like the
forces; `stress.preconditions` carries the same standard keys as
`forces.preconditions`; the three cutoff-scan SCFs of the isotropic Pulay
estimate (opt-in, `[output] stress_pulay_assessment = true`) run the standard path with the verification at
`min(1e-9 Ha, scf.standard_threshold_ha)` (repeated once at the caller's
threshold when that is looser; no strict fallback), recorded in
`stress.pulay_assessment.scan_profile` (`standard_verified`),
`scan_thresholds_ha` and `scan_energy_resolution_ha`. Every variable-cell step
(including basis rebuilds and the final nominal-cutoff point) verifies and
records `frames[].verification`; the frozen Miller chart and the Pulay handling
are unchanged. `verify = "off"` with `output.stress` or with any `[relax]` is an
input error. **Stress default threshold (provisional):** an input with
`output.stress = true` or `relax.mode = "cell"`/`"ions_cell"` and no
`scf.standard_threshold_ha` runs at 5e-11 Ha instead of 5e-9 Ha, because 5e-9
missed the 1e-7 Ha/Bohr^3 stress class on a synthetic nonlocal fixture
(1.3e-7) while 5e-11 met it on both fixtures (margin 1.6x). Forces,
and plain runs keep 5e-9 Ha (`relax.mode = "ions"` uses the force-tied default of ADR 0057); an explicit
`scf.standard_threshold_ha` always wins. `single_path.standard_threshold_ha` and
`single_path.threshold_source` (`user`, `stress_default`, `relax_force_default`, `default`) record
what applied (also in the relaxation `scf` block). The rule awaits
confirmation by the dev08 request `performance/requests/onepath2-stress.md`;
measurements: ledger rows ONEPATH-2 and ONEPATH-2-STRESS-DEFAULT.

Except for G4D free-moment PBE, collinear spin and Fermi-Dirac occupations run
on the reference standard path with the verification since ONEPATH-3 (user decision
2026-11-16; the reasons `collinear spin` and `Fermi-Dirac occupations` are gone;
design `design/onepath3-spin-metals.md`). The stop estimate of a collinear run is
`E_H[d_n] + E_H[d_m] + E_0[d_m]` (charge residual, magnetization residual in the
same Coulomb metric, and a uniform-moment term weighted like the longest
wavelength of the cell; an estimator, not a bound); the residual guard sums
`f |r|^2` over both spin channels with the actual (fractional under
Fermi-Dirac) occupations. The verification repeats the whole map including the
Fermi-level solve and passes on the same estimate below the threshold plus the
number, moment and band-edge checks of the strict certificate; Fermi level,
moment and occupation changes are recorded as information
(`verification.attempts[].chemical_potential_change_ha`, `moment_change_mu_b`,
`occupation_change_electrons`, `spin_density_residual`). The delivered state
(energies, F, mu, moment, occupations) is the stop step's own. Spin and FD
results carry `convergence_profile`, `standard_threshold_ha`,
`convergence.standard_error_ha` (per step), `verified`, `verification`,
`timings.verification_s`, and in each spin history entry `standard_error_ha` and
`requested_eigen_tolerance_ha`; the strict `convergence.certificate` is null on
the standard path. These runs use the complex Davidson
(`execution.effective_solver = "complex_davidson"`; real Gamma excludes spin and
FD as before). Forces and stress of a verified spin or FD state are available
with the standard preconditions. CLI spin/FD relaxation remains unsupported. Reference spin/FD observation and
safe-point control use the same electronic stepper; oracle spin/FD (including
G4D) and oracle symmetry runtime combinations still reject.

The strict oracle is selected by G4D fallback or through `BAANDI_REFERENCE_STRICT=on`.
Python uses `Options.reference_strict = True` with `Options.driver = "reference"`;
the old Python `"legacy"` value is also removed.

- `run --observe` and `run --agent` drive `refscf::runtime::Runtime`, with one
  report per ordinary/retry/verification map. Iteration numbers can repeat;
  interventions require a safe point. Outputs include `events.jsonl`,
  `runtime.json` and the normal results; controlled runs also write the audit.
  Policies are beta, history, tightening `threshold_ry` and verification.
  Legacy eigensolver/tolerance/schedule/budget controls reject. See
  [execution modes](user/cli-modes.md) for transport and approval boundaries.
- `bands` and `dos` use reference SCF and `refscf::nscf` at fixed delivered density.
  The NSCF stage uses the requested residual tolerance and reports its driver
  separately. Strict requests retain the oracle diagnostic path.
- `checkpoint` uses v2 on Reference and v1 on StrictOracle; restart dispatches by
  checked version and compatibility. The exact v2 continuation retains kept HX,
  mixer and ratchet state, reproducing uninterrupted same-rank numerics without
  the old v1 REUSE_PSI caveat. See [checkpoint v2](checkpoint-format.md).

Reference k/spin/FD numerical work is distributed under MPI; historical F02
`mpi_replicated` descriptions apply to oracle solves that actually replicate.
Always compare equal parallel models, core counts and conditions.

## Finite-temperature occupations (P17B)

Omitting `[occupations]` preserves fixed insulating occupations and all existing
rejections. Explicit fixed mode is `[occupations] mode = "fixed"` (written as a
normal TOML table with `mode` on the next line). Fixed mode accepts no smearing.

```toml
[occupations]
mode = "fermi_dirac"
smearing_ha = 0.01
band_cap = 24
```

Supply exactly one of `smearing_ha`, `smearing_ev`, `smearing_kelvin`, finite and
positive. Kelvin uses the exact SI Boltzmann constant at the CLI boundary;
the engine uses theta=k_B T in Ha. Gaussian, MP and cold schemes reject.
Odd unpolarized electron counts are permitted only in FD mode.

`band_cap` defaults to `max(32, next(next(start)))` with `start` the
automatic start below and `next` one growth step, i.e. the start plus two
growth steps (GB1, 2026-11-27; before that the constant 32, which left no
empty state for N/2 >= 32, for example 75 electrons). The default is always
above the largest channel electron target, odd or even N. The band count must
fit every k basis. FD band count on the reference driver (per spin channel
and k point):

- `scf.nbands` explicit: the fixed count is `scf.nbands` (FD-FORCES,
  2026-11-26; before that `scf.nbands` was ignored in FD mode and the cap was
  always the band count). An `scf.nbands` above an explicit `band_cap` is
  rejected at preflight (`scf.nbands = N exceeds occupations.band_cap = C`).
  Every one of these bands is prepared and solved. The empty-state coverage
  criterion (below) is checked hard on the delivered state only: the map that
  meets the stop rule, its verification map, and the last map of an exhausted
  budget; a miss there fails with
  `occupations.bands: insufficient empty-state coverage at explicit cap; ...`
  (numbers on stderr). Earlier SCF maps that miss it (an early density far from
  the fixed point) are recorded, not refused: one stderr line `fd coverage:`
  at the first miss and `band_count_growth.transient_coverage_misses`
  (iteration, first-iteration redo, edge fraction, edge electrons).
  `band_count_growth.mode` is `fixed`.
- `scf.nbands` omitted (automatic): the run starts at
  `max(ceil(n) + 4, ceil(1.2 n))` bands, n the largest channel electron target
  (N/2 unpolarized), at most `band_cap`. When a map fails the empty-state
  coverage criterion (top-band occupation fraction above 1e-8 or edge electrons
  above 1e-10 N at any k; unchanged) and that map meets the stop rule, is the
  last map of the iteration budget, or is a verification map, the count grows
  to `max(bands + 4, ceil(1.2 bands))`, at most `band_cap`, and the same SCF
  iteration is solved again without restarting (density mixing history kept).
  Earlier maps that miss the criterion are transient (an early density far
  from the fixed point): they are recorded in
  `band_count_growth.transient_coverage_misses` and do not grow the count
  (GB2, 2026-11-27; `growth_trigger` names the rule;
  `BAANDI_FD_GROWTH_AT_STOP=off` restores growth on every map).
  Each growth prints one stderr line (`band growth: ...`) and is recorded in
  `results.json.reference_scf.band_count_growth` (`mode`, `initial_bands`,
  `final_bands`, `band_cap`, `growth_rule`, `events[]` with iteration,
  verification map, from/to and the rejected edge numbers). At the cap the run
  fails with the coverage message plus the band count reached; raise
  `band_cap`. Forces and stress are evaluated on the delivered (grown) state.

The reported top-band diagnostics are not bounds on infinitely many omitted bands;
repeat with at least four more bands and compare F/density. The strict oracle
FD path (`finite_run`) has no automatic growth: it solves the fixed count
(`scf.nbands`, otherwise `band_cap`).

When to use it for an insulator-like cell: if fixed occupations stall (density residual
floors around 1e-3, the SCF wanders) and the printed HOMO/LUMO gap is below about
1e-3 Ha, the integer occupation cut lies inside a (near-)degenerate level cluster and
the fixed-occupation problem is ill-conditioned (elongated and slab-like cells; the
same cells defeat Quantum ESPRESSO, see ledger rows ELONGATED-GAP, ELONGATED-SMEARING and
SLAB-SMEARING). Use FD with a width above the cluster splitting (0.02 to 0.1 eV converged
both measured cells in 20 to 35 iterations) with the strict profile, and `band_cap` at least
occupied bands + 5. These are historical strict-profile observations; the current
reference standard path supports FD, except the G4D oracle fallback. A non-converged
fixed-occupation run prints a hint when the final gap is below 1e-3 Ha.

For collinear FD, omit channel counts and `total_moment` for one shared mu and
free moment, or supply `total_moment` (possibly fractional) or matching
`n_up`/`n_down` for two roots. Positive-temperature sector endpoints reject.
Use `lda-pw` or `pbe`. A k grid is reduced by time reversal within each
spin channel by default (k ~ -k, ADR 0050); `basis.ktime_reversal = false`
keeps the full mesh, and `BAANDI_COLLINEAR_TIME_REVERSAL=off` restores the
former rejection.

Results contain occupations in spin/k/band order, mu, S/k_B, E, positive TS,
F=E-TS, separate E/-TS/F ledger lines, a fresh finite-T certificate, and the
proposed `state_contracts` extension. Band-gap output becomes explicit
metallic/Fermi-level information. Total density is written as Gaussian cube;
collinear channel and magnetization cubes are also written, and all channel grids
are retained in JSON. P20A/P22A add strict certified forces/stress; unsupported derivatives remain unavailable, not zero.
Fixed-policy results retain their original output path.

Reference FD supports runtime control and exact checkpoint v2. Legacy
band/DOS/volumetric options and checkpoint v1 FD restart remain unavailable;
XC density floor and spectral-guard input keys were removed.
A fixed-occupation checkpoint is never silently converted to FD.
See [occupation validation](validation/occupations.md) for measured scope,
root algorithm, thresholds, ignored Al command and remaining integration work.

## P19A crystal symmetry (opt-in)

```toml
[symmetry]
mode = "auto"       # default "off"
tolerance_bohr = 1e-4   # default since ADR 0049 (was 1e-7)
```

With `auto`, the group is detected at `tolerance_bohr` (Cartesian, Bohr) and
the input lattice and positions are replaced by their projection onto that
group before anything else runs (ADR 0049): database structures with rounded
coordinates (for example six-decimal 1/3, 2/3) get their full group and exact
sites. The run is refused if any atom or lattice vector would move by more than
the tolerance; changes at or below 1e-12 Bohr keep the input bits. A changed
lattice is carried in Bohr. `results.json.symmetry` records `tolerance_bohr`,
`crystal_operations_count` and `input_symmetrization` (applied changes and the
largest atom and lattice displacements in Bohr). Use a smaller
`tolerance_bohr` to keep an intentionally near-symmetric distortion.
After this projection every detection (including each relaxation geometry) runs
at `min(tolerance_bohr, 1e-9)` Bohr (`detection_tolerance_bohr` in results), so
relaxations keep the start group (ADR 0049 amendment GS1B).

`auto` detects species-aware spatial operations and reduces `basis.kgrid`/
`kshift` point by point with the whole crystal group (ADR 0051, switch
`BAANDI_K_REDUCTION`, default `pointwise`): a mesh point and every image of it
that lands on the mesh form one orbit, weight = orbit size / mesh size, and
the density, forces, stress and relaxation projectors use the whole crystal
group. On a mesh that every operation maps onto itself this is the former
reduction bit for bit. On other meshes (for example a shifted 4x4x4 mesh in the
fcc primitive cell, or a 6x6x3 mesh in a Materials Project rhombohedral cell)
the k quadrature becomes the crystal-group average of the mesh, as in QE; it is
exactly the full mesh with the crystal projection, not the unsymmetrized full
mesh. `BAANDI_K_REDUCTION=mesh` restores the former mesh-preserving-subgroup
reduction (exactly the unsymmetrized full mesh), `unreduced` runs the full mesh
with the crystal projection (oracle). `results.json.symmetry.k_reduction`
records the requested and applied policy and the crystal, mesh-preserving,
irreducible and full counts. The block also reports irreducible eigenvalues,
weights and integer multiplicities, the operation list and complete
full-to-irreducible orbit map. `off` skips spatial reduction, retaining the
separate `basis.ktime_reversal` setting.

Density is symmetrized on the full FFT grid, with fractional-translation phases.
Explicit `basis.fft_grid` dimensions are always used exactly. When some detected
operations do not permute that grid (for example a 1/2 or 1/4 fractional
translation on an odd dimension), the largest subgroup that does is kept, the
input is projected onto that subgroup only, preflight prints a
`symmetry.fft_grid` warning, and `results.json.symmetry.dropped_operations`
records the count, split into `rotation_count` (the rotation mixes axes whose
dimensions do not divide each other, n_i R_ij / n_j not an integer) and
`translation_count` (n_i tau_i not an integer), with the reason (GS1C/GS1D,
ADR 0049). Since GS1D-B (`BAANDI_GRID_INCOMPATIBLE_OPS`, default
`reciprocal`) operations whose rotation does not map the explicit grid are
kept, as in QE: the density and the local potential are projected onto the
whole group in G space (the real-space XC quadrature alone would not be
invariant), and `results.json.symmetry.grid_incompatible_ops` records the
policy, the number of such operations and whether the potential is projected.
`drop` restores the subgroup. Only translation-incompatible operations are
dropped by default. Omit `basis.fft_grid` to get the full group on automatic
compatible dimensions.
FFT-friendly rounding applies only to automatic selection: the existing chooser
selects the smallest compatible 2/3/5-smooth dimensions along each axis, using a
common dimension if rotations require it. Preflight records the dimensions,
alias-free lower bounds and symmetry reason. `basis.fft_grid_overridden` means
user-specified, including when the explicit dimensions equal the automatic choice;
it is false for automatic symmetry padding. Both CLI drivers use this preparation.
Compare full and reduced calculations with identical FFT dimensions (Si diamond
30 Ry uses 32^3 with auto, versus the symmetry-off 25^3 default; explicit 28^3 is
used exactly and 25^3 keeps the 24-operation subgroup without the quarter translations). Extremely skew cells or incommensurate origins
can reject with an actionable diagnostic; no invalid reduction is silently accepted.

Unpolarized fixed occupations and Fermi–Dirac are supported. Collinear input
uses spatial identity-spin operations on each channel and, unless
`basis.ktime_reversal=false`, time reversal within each channel (k ~ -k; ADR
0050). Spin swaps and spin-flipping magnetic antiunitary operations are disabled
without a model-invariance proof. Only operations that map the whole k mesh
onto itself reduce it (preflight: "N of M crystal operations preserve the k
mesh"); a cell setting in which some operations do not preserve the mesh keeps
more irreducible points than a point-wise reduction (ADR 0050, follow-up). Fields, local constraints and Hubbard input
are unsupported and rejected. Reference auto symmetry supports observation/control and checkpoint v2, whose
state retains prepared symmetry. Oracle auto symmetry still requires Classic
execution and its v1 limitations remain. Band and density file formats
are unchanged. See [validation and limits](validation/symmetry.md).

## Atomic forces (P20A)

Set `[output] forces = true` to request Cartesian forces in input atom order,
Ha/Bohr. A passed fixed-point verification (the default single path, ADR 0043)
or the strict certificate (`BAANDI_REFERENCE_STRICT=on`) is required;
`scf.verify = "off"` rejects at preflight.
`results.json.forces` contains `status`, `quantity` (E or F), `units`, `frame`,
`values`, `per_term` (ewald/local/nonlocal/core), `net_force`,
`maximum_absolute_component`, `elapsed_seconds`, `band_passes` and
`unavailable_terms` and a named `derivative_ledger`. Missing derivatives never become zero or a partial total.
The fixed unpolarized path prints the table; the strict-oracle spin and FD
serializers also write `forces.txt`.
With symmetry auto the same SCF spatial subgroup averages each term.
For FD these are derivatives of free energy at fixed temperature and charge.

FD-FORCES (2026-11-26): the default reference driver computes forces and stress
for Fermi-Dirac (scalar and collinear) and collinear fixed-sector runs too.
Before this change the reference spin/FD result (`output_profile =
"reference_spin_fd_v1"`) silently omitted both blocks. `forces.quantity` and
`stress.quantity` are `F` for FD (Mermin free energy F = E - TS; the
occupation derivatives add no term because F is variational) and `E` for a
fixed spin sector. The nonlocal and kinetic terms sum f_nk w_k over both spin
channels. As for fixed occupations, the passed reference verification is the
certificate (`verification = "verified"`, standard `preconditions`); with
`scf.verify = "off"` the blocks say `unverified`. A non-converged run writes
`{"status":"unavailable","reason":"scf_not_converged"}` for each requested
block. Both console tables are printed. The stress block includes the Pulay
assessment from three reference spin/FD cutoff-scan SCFs with the same
occupation policy.
State-contract extension version 2 includes the available-force branch and requires
strict/converged/certificate-passed preconditions. Version 1 unavailable documents
remain valid, and unavailable forces never carry numerical arrays. The outer
results schema version is unchanged. See [validation](validation/forces.md).

## Fixed-cell relaxation (P21A)

`baandi relax input.toml --output-dir DIR [--resume]` accepts the optional
`[relax]` table, forces from a verified standard SCF on every ionic step (the
strict certificate with `BAANDI_REFERENCE_STRICT=on`; see the single SCF path
section), capped BFGS/FIRE steps and Cartesian constraints. Exit 0 is converged, 3 is ionic step exhaustion, 4 is failure after
one fresh half-step retry. Density transfer is labelled `warm_transfer`; the
optimizer restart is a separate same-build ionic continuation record.
The `calculation_type="relaxation"` results profile contains the `relaxation`
block and input/executable/UPF provenance. See [input, units and output-format
losses](user/relaxation.md) and [validation scope](validation/relaxation.md).

Stop rule and FIRE units ([ADR 0056](decisions/0056-relax-stop-rule-and-fire-units.md),
2026-11-27):

| key | default | meaning |
|---|---|---|
| `force_tol_ha_bohr` | 3.889e-4 (= 0.02 eV/A, from `dft_units`) | converged when the force measure is below it (strict). Before ADR 0056 the default was 1e-3 on the component plus the 1e-8 Ha energy test; with the energy test gone the force threshold alone sets the accuracy, so the default is the PRELAX target 0.02 eV/A, a common production value |
| `force_criterion` | `"norm"` | `"norm"`: largest atomic norm \|F_i\| of the constraint-projected force (ASE `fmax`, VASP `EDIFFG < 0`); `"component"`: largest free Cartesian component (the rule before ADR 0056; looser by up to sqrt(3)) |
| `energy_tol_ha` | unset | ions mode: unset = no energy test (the first frame passing the force test stops, the initial one included); set = force test and \|dE\| < tol on two consecutive accepted steps. Cell modes: 1e-8 Ha when unset (unchanged) |
| `fire_dt`, `fire_dt_max` | 0.1, 1.0 | FIRE time steps in ASE units Angstrom/sqrt(eV); scaled by sqrt(Ha/eV)/(Bohr/A) = 9.858 internally, so the same numbers move atoms as ASE FIRE does |

Old inputs parse unchanged; an input that sets `energy_tol_ha` keeps the energy
test. Frames record `max_force_ha_bohr` (component) and `max_force_norm_ha_bohr`;
`relax.log` appends `max_force_norm_Ha_Bohr` as its seventh column; results.json
`relaxation.stop_rule` records the rule that applied. The stdout step line
prints both measures and the step wall.


## Stress and pressure (P22A)

Set `[output] stress = true` on a converged NC SCF: since ONEPATH-2 the default
standard path with a passed fixed-point verification (see the single SCF path
section above), or the strict certified reference path
(`BAANDI_REFERENCE_STRICT=on`); `scf.verify = "off"` rejects this request.
Spin and Fermi-Dirac stress runs use the standard path with the verification
since ONEPATH-3. The
Cartesian tensile-positive 3x3 tensor is in Ha/Bohr^3;
pressure is `-trace(stress)/3`. The JSON `stress` block contains per-term values,
symmetric/antisymmetric parts, raw antisymmetric norm, derivative ledger and
preconditions. LDA-PZ, LDA-PW, PBE, collinear spin, NLCC and FD free-energy
stress are supported in the corresponding existing engine/CLI models.

Only frozen-Miller stress is reported as the stress. The separate isotropic
Pulay estimate is opt-in: `[output] stress_pulay_assessment = true` (default
false since PULAY-OPTIN, 2026-11-26; it was 51-71 % of the wall of dev08 stress
runs). When enabled it performs three additional SCFs at 100%, 105% and 110%
cutoff, reports a two-step uncertainty diagnostic, and warns above 1e-5
Ha/Bohr^3 or when no shell is sampled; `stress.cutoff_scf_runs` is 3. When
disabled, `stress.pulay_assessment` is `{"status": "not_evaluated", "reason":
"disabled by default; set [output] stress_pulay_assessment = true"}` and
`stress.cutoff_scf_runs` is 0. The stress tensor is bit-identical either way:
the estimate never silently corrects the tensor and never asserts cutoff
convergence. The same key enables it on the nominal-cutoff frames of a cell
relaxation; Python uses `Session.stress(pulay_assessment=True)`.

Fixed unpolarized runs print a stress table; spin/FD write `stress.txt` as well
as JSON. ASE `get_stress` uses tensile-positive eV/Angstrom^3 and order
xx,yy,zz,yz,xz,xy for the existing Gamma/unpolarized adapter. See
[conventions, equations, protocols and evidence](validation/stress.md).

## Dispersion correction `[dispersion]` (D3-DISPERSION, ADR 0048)

Grimme DFT-D3 is available in builds with the Cargo feature `dftd3`
(`cargo build --release -p dft-cli --features dftd3`). The default build rejects
the table at preflight and runs no dispersion code. The term is computed by the
official simple-dftd3 library, opened at run time (not linked):

```toml
[dispersion]
method = "d3bj"      # "d3bj" (rational / Becke-Johnson) or "d3zero" (zero damping)
# optional parameters; absent = the library's set for the run's functional
# s6, s8, a1, a2 (a2 in Bohr) for d3bj; s6, s8, rs6, rs8 for d3zero;
# alpha6 (default 14) and s9 (three-body ATM term, default 1)
# library = "/abs/path/libs-dftd3.dylib"   # else BAANDI_DFTD3_LIB, else libs-dftd3.dylib/.so
```

Get the library with `python3 -I scripts/fetch_dftd3.py` (conda-forge
simple-dftd3 1.7.0 and its runtime libraries, SHA-256 checked, extracted to
`/Volumes/990-2TB/Develop/rust-dft-wt/vendor/dftd3` by default; the script prints
the `BAANDI_DFTD3_LIB` value). `library` is used as written (absolute, or
relative to the working directory, not to the input file).

Parameter rules: with no damping parameter the library set for the functional
is used (`pbe`); then `s9` may only be 0 (two-body only) or 1 (default, two- plus
three-body, as QE's `dftd3_threebody = .true.`). LDA has no D3 parameter set, so
an LDA run must give all core parameters (`s6, s8, a1, a2` or `s6, s8, rs6`).
Partial sets, parameters of the other damping and unknown keys are rejected.
Preflight also opens the library and requires version 1.x.

Evaluation: once per geometry after the SCF, on the final structure, periodic
in all three directions, with the library's default real-space cutoffs. It does
not change the Kohn-Sham potential, the SCF or its convergence. Output:

- `dispersion` block in results.json: method, damping, parameters (source
  `library_parameter_set` or `explicit_input`), library name/version/path,
  `energy_ha`, `forces_ha_bohr` (= -gradient), `virial_ha` (dE/d strain),
  `stress_ha_bohr3` (tensile positive, virial/volume) and its pressure;
- `total_energy.ha` (and `ry`, `ev`) includes E_disp; `total_energy.dispersion_ha`
  and `total_energy.without_dispersion_ha` give the split. `energies.total`
  includes it, `energies.dispersion` and `energies.total_without_dispersion`
  are added. Spin/Fermi-Dirac runs add it to `thermodynamics.internal_energy_ha`
  and `free_energy_ha` (with `thermodynamics.dispersion_ha`);
- with `[output] forces`/`stress`, `forces.values` and `stress.values` include
  the term, `per_term.dispersion` holds it and the derivative ledger lists it;
- `baandi relax` adds it to every frame's energy, forces and stress, so ionic
  and cell steps follow the corrected surface.

Not supported: the strict-oracle spin/Fermi-Dirac drivers
(`BAANDI_REFERENCE_STRICT=on` with spin or smearing) reject `[dispersion]`;
D3M(BJ), D4, many-body and nonlocal van der Waals functionals are not available.
Sign conventions were established by finite differences
(`crates/dft-dispersion/tests/finite_differences.rs`).

## Variable-cell relaxation (P23A)

`baandi relax` accepts `relax.mode="ions"|"cell"|"ions_cell"` (default ions),
`cell_dofs="full"|"isotropic"|"xyz_diagonal"`, Cartesian `fixed_axes`, external
`pressure_ha_bohr3`, `stress_tol_ha_bohr3`, `rebuild_every`, and
`pulay_warning_ha_bohr3`. Cell modes minimize E+PV on frozen Miller segments,
then report a separate final nominal-cutoff single point. See
[full conventions, restart and output semantics](user/cell-relaxation.md) and
[measured validation and limits](validation/cell-relaxation.md).

For nominal-cutoff material equilibrium, follow the periodic-rebuild and
fresh-reference polish recipe in [cell relaxation](user/cell-relaxation.md#recommended-material-equilibrium-protocol).
`relaxation.rebuilt_pressure_check` warns when the final rebuilt pressure misses
the requested external pressure by at least `stress_tol_ha_bohr3`. This check is
separate from the Pulay tensor-difference threshold; frozen-only convergence
alone is not a nominal-cutoff equilibrium claim. The default `rebuild_every=0`
remains unchanged.

## DFT+U `[hubbard]` and site-resolved starting magnetization (DFTU-1, ADR 0066)

Slice 1 of MF10: the simplified rotationally invariant (Dudarev) functional
`E_U = sum_I (U_eff,I/2) sum_s Tr[n^{Is}(1 - n^{Is})]`, `U_eff = U - J`, with
the fully localized limit double counting built in
([design](roadmap/dftu-design.md), [ADR 0066](decisions/0066-dft-plus-u.md)).

```toml
[hubbard]
form = "dudarev"            # only value in slice 1 ("liechtenstein" reserved, rejected)
projector = "ortho-atomic"  # ortho-atomic (default; Loewdin of the full AO set per k) | atomic
mixing = "joint"            # joint (default) | lagged (A/B only)

[[hubbard.site]]
species = "Ni1"             # every atom of the label gets the shell
shell = "3D"                # UPF PP_CHI label; or l = 2 (+ channel = "3D" when ambiguous)
u_ev = 6.0                  # exactly one of u_ev | u_ha
j_ev = 0.0                  # j_ev | j_ha (default 0)

[spin]
mode = "collinear"
total_moment = 0.0
starting_magnetization = { Ni1 = 0.5, Ni2 = -0.5, O = 0.0 }   # per label, in [-1, 1]
```

- Units are converted at the input boundary through `dft_units`; Hartree
  internally. `U_eff < 0` rejects (owner review 2026-11-30).
- Check the [reference SCF sectors](reference/agent-capabilities.md#electronic-scf)
  before combining spin, occupations and mixing. Keep the strict oracle,
  runtime steering, k-point pools, automatic cRPA handoff and response
  outside the Hubbard path. The [active-U derivative scope](roadmap/README.md#dftu-derivative-update-2026-12-14)
  covers serial NC pure PW, fixed occupations and atomic or ortho-atomic
  projectors for forces and frozen-Miller stress. It excludes relaxation,
  Pulay assessment, PW+AO and multi-rank derivatives.
- Every `U_eff = 0`: no operator, no mixer block, no energy change
  (bit-identical to the run without `[hubbard]`); the occupation matrices are
  still reported.
- Qualified frozen-$V_U$ post-SCF (`baandi bands`, `baandi dos`, `baandi nscf`)
  with `[hubbard]` is supported for (a) nonmagnetic NC fixed-occupation
  insulators (`symmetry.mode = "off"`, `scf.verify = "fixed_point"`, emitting
  v2 provenance and `hubbard_pdos.csv`), and (b) collinear 2-spin NC PW+AO and
  pure-PW states (`FixedSpin`, `SpinFermiDirac` fixed-`total_moment`, and
  free-moment `Constraint::Total`; `xc.functional = "lda-pw" | "pbe"`,
  `xc.pw92_prefactor = "modified"`, `symmetry.mode = "off"`,
  `scf.verify = "fixed_point"`, plain preconditioning). Collinear frozen-$V_U$
  post-SCF rebuilds `atomic` or full-AO Löwdin `ortho-atomic` projectors fresh
  at every NSCF `k'`, threads both spin channels (`0 = up`, `1 = down`) with
  per-spin `V_U^sigma` and `SpinXc`, emits v3 per-spin provenance hashes
  (`density_up_sha256`, `density_dn_sha256`, `n_in_spin_sha256`,
  `n_out_spin_sha256`, `v_frozen_spin_sha256`, `provenance_sha256`), disables
  time-reversal folding on spin-split DOS (`time_reversal = false`), and writes
  capacity-1.0 `hubbard_pdos_up.csv` and `hubbard_pdos_dn.csv` alongside
  `DOSCAR` (`ISPIN=2`). Non-Hubbard collinear `[mixed_basis]` post-SCF,
  unpolarized Fermi-Dirac `+U` post-SCF, shared `[workflow]` stages with
  `[hubbard]` or `[mixed_basis]`, active-`U` relaxation/MD/phonons,
  response/RPA/subspace/cRPA, USPP/PAW, noncollinear/SOC, `chebyshev` with
  `[mixed_basis]`, and collinear `+U` checkpoint/restart remain fail-closed.
  See [agent capability scope](reference/agent-capabilities.md#electronic-scf)
  before composing options.
- `starting_magnetization` (collinear only, needs `PP_RHOATOM` in every
  dataset): channel start densities `max((rho +- m)/2, 0)` with
  `m = sum_I mu_I rho_atom,I`, each scaled to `(N +- M)/2` (`M` the sector or
  fixed moment, else the integral of `m`). It also seeds the Hubbard start
  matrices. Absent: unchanged start.
- Verification after convergence (design 6.4) adds two checks between the
  delivered and the verification map, both reported: per site and spin
  `||Delta n||_F <= tau_n` (1e-5 strict class, 1e-4 otherwise, U-independent)
  and the budget `sum (|U_eff|/2) ||Delta n||_F^2 <= eps_class / 2`.
- Switch `BAANDI_HUBBARD_MIX_WEIGHT` (default 1) scales the metric weight
  `|U_eff|` (Ry per squared Frobenius entry) of the occupation block of the
  joint Broyden vector.

Outputs (reference spin/FD `results.json`): `hubbard_model` (form,
projector, mixing, sites with U, J, U_eff in Ha and eV, AO set count and
labels, projector fingerprint = SHA-256 of the canonical projector record and
the dataset hashes) or `"none"`; `hubbard` (E_U in Ha and eV, band term,
remainder `R_U`, per site and spin matrix, eigenvalues, eigenvectors, trace,
site moments, orthonormality and Hermiticity defects, symmetrization defect,
occupation residual per map, verification checks); `spin.starting_magnetization`;
and `hubbard_occupations.csv` (`section,atom,species,channel,spin,m,m_prime,re,im`;
`matrix` rows of `n_mm'`, then `eigenvalue` rows; atoms 1-based, real
harmonics `m = -l..l`, spin `up`/`down`, or `each` for unpolarized storage).
`crates/dft-cli/tests/read_hubbard_outputs.py` is the independent reader.


## Density cutoff and dual grids (`[basis] ecutrho_ry`, `smooth_fft_grid`; USPP-S2a)

`ecutrho_ry` is the density cutoff in Ry, one key with the same meaning and
default for NC, USPP and PAW (ADR 0067 owner decision 1). Absent, or exactly
`4 * ecutwfc_ry` without `smooth_fft_grid`, the run is the single-grid run,
bit-identical to an input without the key. Below `4 * ecutwfc_ry` the input is
rejected (`basis.ecutrho_ry must be >= 4 * basis.ecutwfc_ry`).

Above `4 * ecutwfc_ry` (or with an explicit `smooth_fft_grid`) the density,
Hartree, XC, NLCC core and local ionic potential, the mixer and the delivered
density live on the dense grid (`basis.fft_grid` is its explicit size), while
H is applied on the smooth grid of the `4 * ecutwfc_ry` sphere
(`smooth_fft_grid`, never larger than the dense grid on any axis). Once per SCF
map the local potential is restricted dense to smooth and the band density is
prolonged smooth to dense by Fourier copy on the smooth sphere (ADR 0033
`GridTransfer`, exact adjoint pair). For NC the converged energy then differs
from the 4x run only by the finer sampling of XC (and NLCC).

For current dual-grid USPP/PAW spectra see [the #252 checks](../tests/reference/uspp-paw/nscf-bands-2026-12-13/README.md).
The following restrictions describe the original S2a reference implementation on the complex k path
(Gamma runs switch to it automatically), fixed occupations, Fermi-Dirac and
fixed collinear spin, serial, threads, MPI G distribution and k pools. It fails
closed with a named error for `symmetry.mode = "auto"`, forces, stress,
relaxation, bands/DOS/NSCF, response/RPA/subspace/cRPA, DFT+U, solvation,
embedding, mixed basis, grand-canonical occupations, checkpoints/restart and
the strict reference path (`BAANDI_REFERENCE_STRICT=on`).

`baandi validate` reports `PF_ECUTRHO_BELOW_AUGMENTED` (warning) for every
USPP/PAW species when the density cutoff (default `4 * ecutwfc_ry`) is below
`8 * ecutwfc_ry`; no class-specific default is applied.

### Ultrasoft SCF (USPP-S2c)

The description below records the original S2c slice. For later PAW,
derivative and symmetry support, use the
[current augmented scope](reference/agent-capabilities.md#electronic-scf).
An ultrasoft UPF v2 file (`pseudo_type="US"`, read by the augmented reader of
USPP-S1) is accepted by `validate` and `run` in the S2 scope (ADR 0067,
design `docs/roadmap/uspp-paw-design.md` section 9): spin-unpolarized,
`symmetry.mode = "off"`, fixed or Fermi-Dirac occupations, Gamma and k meshes
(Gamma runs on the complex k path, decision 3), serial, threads, MPI G
distribution and k pools, single or dual density grid. The map solves `H x =
eps S x` with `S = 1 + sum |beta> q <beta|` (`q` from the file's `Q(r)`, never
`PP_Q`), adds the augmentation charge `sum rho_ij Q_ij(G)` on the dense sphere
and updates `D^eff = D^0 + int V_eff Q` every map. Kept H X is disabled
(`disabled: uspp_paw`).

The original S2c implementation rejected these combinations with an ultrasoft species: `symmetry.mode = "auto"`, collinear
spin and starting magnetization, forces, stress and relaxation (derivative
ledger rows `uspp_overlap`, `uspp_augmentation`; stage S4), bands/DOS/NSCF,
response/RPA/subspace/cRPA, DFT+U, solvation, embedding, mixed basis, D3
dispersion, grand-canonical occupations, `REFSCF_RMM`, the strict reference
path, and checkpoints/restart. See [current task limits](reference/agent-capabilities.md#electronic-scf) before rejecting a request.

`results.json` gains an additive `uspp` object only for ultrasoft runs:
`ecutwfc_ry`, `ecutrho_ry`, `smooth_grid`, `dense_grid`,
`min_overlap_eigenvalue` (smallest certified `lambda_min(S(k))`),
`max_s_orthonormality_defect` (largest `max |X^H S X - I|` of the delivered
map), `augmentation_charge_e` (`sum rho_ij q_ij`), `kept_hx`, `path` and
`derivatives`. Norm-conserving results are unchanged (no `uspp` key).

## Native phonon DFPT (`[phonon] method = "dfpt"`, Issue #228)

Native linear-response phonon calculations (Density Functional Perturbation
Theory, [ADR 0071](decisions/0071-phonon-dfpt-linear-response.md)) are exposed
as an opt-in method inside `[phonon]`. The default remains
`method = "finite_difference"` (Phase 1B / #210 supercell central finite
differences) so existing phonon inputs and outputs are unchanged.

Both entry points work identically:
- `baandi phonon input.toml --output-dir out_dfpt`
- `baandi -i input.toml` (with `[task] type = "phonon"` and `[output] directory = "out_dfpt"`)
- `baandi validate input.toml` checks DFPT input syntax, keys, and Phase 1 scope without running SCF.

```toml
[task]
type = "phonon"

[basis]
ecutwfc_ry = 16.0
kgrid = [2, 2, 2]

[xc]
functional = "lda-pz"

[output]
directory = "out_si_dfpt"

[phonon]
method = "dfpt"                      # default: "finite_difference"
asr = "simple"                       # "none" | "simple" (default) | "iterative"
q_points = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]
# q_grid = [2, 2, 2]                 # optional uniform Gamma-centered q-mesh (mutually exclusive with q_path)
# dfpt_sternheimer_tol = 1e-11       # Ha; default 1e-11
# dfpt_scf_tol = 1e-10               # Ha; default 1e-10
# dfpt_max_iterations = 100          # default 100
# dfpt_mixing_beta = 0.7             # (0, 1]; default 0.7
# dfpt_max_cg_iterations = 300       # default 300
```

### Keys and defaults

| Key | Default | Description |
| --- | --- | --- |
| `phonon.method` | `"finite_difference"` | `"finite_difference"` (#210 supercell FD) or `"dfpt"` (#228 primitive-cell DFPT). |
| `phonon.q_grid` | absent | Uniform Gamma-centered primitive fractional q-mesh `[nq1, nq2, nq3]` (`nq_i >= 1`, DFPT only; mutually exclusive with `phonon.q_path`). |
| `phonon.q_points` | `[[0, 0, 0]]` | Explicit primitive fractional wavevectors (ignored when `q_grid` or `q_path` is set). |
| `phonon.q_path` | absent | Piecewise high-symmetry reciprocal path (mutually exclusive with `q_grid`). |
| `phonon.asr` | `"simple"` | Acoustic sum rule projection applied to `asr` modes at Gamma (`"none"`, `"simple"`, `"iterative"`). Raw pre-ASR spectra and residuals are always reported separately. |
| `phonon.dfpt_sternheimer_tol` | `1e-11` | Preconditioned CG projected-residual tolerance in Ha (DFPT only). |
| `phonon.dfpt_scf_tol` | `1e-10` | Self-consistent induced-potential L2 tolerance in Ha (DFPT only). |
| `phonon.dfpt_max_iterations` | `100` | Maximum self-consistent DFPT iterations per `(q, kappa, alpha)` mode (DFPT only). |
| `phonon.dfpt_mixing_beta` | `0.7` | Anderson/Broyden response mixing parameter `beta in (0, 1]` (DFPT only). |
| `phonon.dfpt_max_cg_iterations` | `300` | Maximum preconditioned CG iterations per Sternheimer solve (DFPT only). |

When `scf.standard_threshold_ha` is omitted under `method = "dfpt"`, the
ground-state SCF threshold tightens automatically to `1e-12 Ry` (`5e-13 Ha`) so
that linear-response matrices achieve clean Hermiticity; an explicit
`scf.standard_threshold_ha` always takes precedence. Uniform `[basis] kgrid`
meshes are automatically expanded to the full unreduced time-reversal-symmetric
Monkhorst-Pack mesh required by DFPT.

### Phase 1 supported scope and fail-closed rejections

Supported in Phase 1:
- Serial single-rank CPU (`ranks == 1`).
- Spin-unpolarized, fixed integer insulating occupations (`indirect_gap_ha > 1e-4 Ha`).
- Norm-conserving pure plane-wave UPF v2 pseudopotentials without NLCC.
- `xc.functional = "lda-pz"` or `"lda-pw"`.
- `symmetry.mode = "off"` with a time-reversal-symmetric k-mesh (`-k mod Z^3` present with matching weight).
- Nonpolar harmonic dynamical matrices at arbitrary primitive wavevectors `q` (no macroscopic LO-TO Born-charge / dielectric splitting at `q -> 0`).

Rejected fail-closed **before any SCF run and with zero output files created**:
- `phonon.q_grid` or any `phonon.dfpt_*` key when `phonon.method = "finite_difference"`.
- `baandi phonon --timings` (`#217` finite-difference timing sidecar) with `method = "dfpt"`.
- `phonon.supercell != [1, 1, 1]` with `method = "dfpt"`.
- Non-LDA XC functionals (e.g. `pbe`), collinear spin, or finite-temperature smearing.
- `symmetry.mode != "off"`, asymmetric explicit `kpoints`, or `scf.verify = "off"`.
- USPP/PAW pseudopotentials, NLCC (`core_correction = "T"`), DFT+U (`[hubbard]`), dispersion (`[dispersion]`), solvation (`[solvation]`), embedding (`[embedding]`), PW+AO mixed basis (`[mixed_basis]`), dual density grids (`ecutrho_ry > 4 * ecutwfc_ry` or `smooth_fft_grid`), research pseudo conventions, or multi-rank MPI (`ranks > 1`).
- Specifying both `phonon.q_grid` and `phonon.q_path`.

Fixed-occupation inputs whose converged ground-state SCF has a vanishing band gap (`indirect_gap_ha <= 1e-4 Ha`) are likewise rejected fail-closed before any DFPT solve with zero output files written.

### Output files (`method = "dfpt"`)

- `results.json`:
  - `task = "phonon"`, `method = "dfpt"`.
  - `provenance`: `input_sha256` and per-species `pseudopotentials_sha256`.
  - `summary`: `scf_energy_ha`, `scf_iterations`, `band_gap_ha`, `q_point_count`, `raw_hermiticity_max_ha_bohr2`, `raw_asr_residual_ha_bohr2`, `raw_gamma_imag_max_ha_bohr2`, `asr_residual_after_ha_bohr2`, `asr_iterations`, `asr_converged`, `asr_status`, `asr_warning`, `q_minus_q_max_diff_ha_bohr2`, `q_minus_q_dynmat_max_diff_au2`, `max_scf_residual_l2`, `max_sternheimer_residual_ha`, `max_occupied_leakage`.
  - `gamma`: `{ "raw": PhononModeSet, "asr": PhononModeSet }` when Gamma is in `q_points`, or `null` otherwise.
  - `q_results[]`: per-q-point `q_fractional`, `q_wrapped`, `is_gamma`, `q_kind = "dfpt_direct"`, `reused_kq_count`, `extra_kq_count`, `combined_indirect_gap_ha`, `mode_iterations`, `max_scf_residual_l2`, `max_sternheimer_residual_ha`, `max_occupied_leakage`, `raw_hermiticity_max_ha_bohr2`, `raw_asr_residual_ha_bohr2`, `q_minus_q_max_diff_ha_bohr2`, plus both `raw` and `asr` `PhononModeSet` objects. Negative eigenvalues (`omega^2 < 0`) are preserved verbatim as negative signed frequencies with `is_imaginary = true`.
- `dynamical_matrices.json`: raw complex C-type `raw_force_constants_ha_bohr2` (`C(q)` in `Ha/Bohr^2`), mass-weighted `raw_dynamical_matrix_au2` (`D(q)` in `a.u.^-2`), electronic response and Ewald splits, on-site local/nonlocal tensors, raw Hermiticity / raw Gamma ASR / `q/-q` defects, and post-ASR `asr_force_constants_ha_bohr2` / `asr_dynamical_matrix_au2` at Gamma (`null` at non-Gamma `q`). Complex entries are `[re, im]`.
- `phonon_gamma.csv`: written when Gamma is present in `q_points`, with the same `raw_*` and `asr_*` columns as finite-difference runs.
- `phonon_bands.csv`: all requested `q_points` and modes (`q_kind = "dfpt_direct"`, matching the 18-column finite-difference CSV layout).

## Experimental KKR and CPA

Use `baandi kkr INPUT.toml --validate-only` to check the dedicated KKR deck
and potential files before `baandi kkr INPUT.toml --output-dir DIR`.
The [native interface](../crates/dft-cli/src/kkr/mod.rs) supports experimental
nonmagnetic spherical ASA and single-site CPA. For Ag50Pd50 use converged
pure Ag and Pd checkpoints. See the [failed atomic starts and cross-code differences](validation/kkr-cpa-threeway-report.md).
`baandi kkr-preflight` audits external decks. `baandi kkr-import-must` converts
potential data. Neither performs a KKR solve.

## Zero-bias bulk transmission

For a periodic orthonormal Hamiltonian, use the standalone Phase 2a command
after producing a Wannier90-format hopping file. For example,

```sh
baandi negf-bulk subspace_hr.dat --output-dir bulk --axis 2 --k-perp 2x2 --energies=-0.05,0,0.05
```

The file uses eV. Supply energies and broadening in Hartree on the model's
energy reference. Axis indices start at zero. Check transverse mesh and
broadening convergence before interpreting the dimensionless transmission in
`negf_bulk_transmission.csv` and `negf_bulk.json`. Optional `--write-htb`
requires real principal-layer blocks. The upstream `subspace.frozen_window_ha`
option enables SMV disentanglement relative to the VBM or Fermi level.
See the [receipt and singular band-centre limit](validation/negf-phase2-p2a.md).
This command assumes uniform leads at zero bias. It is outside the TOML task
and shared workflow inventories.

For different leads and a central region, use [`baandi negf-device`](validation/negf-phase2-p2b.md)
with separate hopping files. [`baandi negf-iv`](validation/negf-phase3-iv.md)
computes a finite-bias current with a fixed Hamiltonian. The self-consistent
model below takes a different input.

## NEGF TOML fixed-H workflow

Use `baandi transport-gnr.toml` with `[task] type = "negf"` and
`[negf]` (see [workflow reference](reference/negf-workflow.md)).
`mode = "run"` builds the orthonormal Hamiltonian cache from SCF/subspace;
`mode = "reuse"` performs named transmission or I–V runs without DFT on the
verified same-producer cache (single-rank pure-Rust faer).
`baandi validate transport-gnr.toml --json` checks input only.
Nonorthogonal fixed-H and collinear spin/TMR (#240) are Rust library features,
not TOML options; no SOC, spin flip or full self-consistent device DFT.

## Model-only 3D Poisson-NEGF (`[negf_poisson_3d_model]`)

`[task] type = "negf-poisson-3d-model"` exposes the strictly **model-only** 3D
self-consistent open-boundary Poisson–NEGF solver
(`model_tag = "tight_binding_poisson_negf_3d_model"`). It is kept completely
separate from plane-wave Kohn–Sham DFT inputs and **does not** run 3D DFT-NEGF,
pseudopotentials, `V_xc[n(r)]`, ionic cores, non-orthogonal overlap (`S != I`),
spin-polarized transport, spatially varying `eps(r)` / interior gates, or
multi-rank MPI.

Entry points (all equivalent when `[task] type = "negf-poisson-3d-model"`):

```sh
baandi validate input.toml --json                             # zero-compute preflight + plan
baandi negf-poisson-3d-model input.toml --plan-only --json    # zero-compute normalized plan
baandi input.toml                                             # positional alias of `baandi -i input.toml`
baandi negf-poisson-3d-model input.toml \
  --output-dir results/negf3d --cache reuse                   # explicit subcommand + persistent rho_ref cache
```

### Input contract and strict isolation

- **Allowed top-level TOML tables only** (`deny_unknown_fields`): `[task]`,
  `[negf_poisson_3d_model]`, and optional `[output]` (`directory` only).
- **Required fields in `[negf_poisson_3d_model]`**: `model_tag =
  "tight_binding_poisson_negf_3d_model"`, `units = "Ha"` (or `"hartree"`),
  `orthogonality = "orthonormal"` (default), `model_file` (JSON file relative to
  the input TOML with `schema_version = 1`, `model_kind = "two_terminal"` or
  `"wide_band"`, Hermitian/coupling blocks as `[re, im]` pairs, and optional
  `reference_rho`, `external_charge_e_per_bohr3`, or explicit basis arrays),
  `fermi_energy_ha`, `kt_left_ha` (optional `kt_right_ha`), and `bias_ha`
  (required when `samples` is empty). Optional scalars: `bias_split` (default
  `0.5` in `[0, 1]`), `spin_degeneracy` (`1` or `2`, default `2`), `eta_ha`
  (default `1e-11`), `cache` (`"off"` default or `"reuse"`), `cache_dir`.
- **Nested tables**:
  - `[negf_poisson_3d_model.grid]`: `dims = [nx, ny, nz]` (`nz >= 3`) and
    exactly one of `lengths_bohr` or `spacing_bohr` (periodic `(x, y)`,
    Dirichlet electrode planes `k = 0` and `k = nz - 1`).
  - `[negf_poisson_3d_model.poisson]`: `relative_permittivity` (`>= 1.0`,
    default `1.0`) and optional `external_charge_file` (mutually exclusive with
    `external_charge_e_per_bohr3` in `model_file`; zero on `k = 0` and `k = nz - 1`).
  - `[negf_poisson_3d_model.basis]`: `kind` (`"site_weights"` |
    `"orthonormal_orbitals"`) and `construction` (`"uniform_planar_sites"` |
    `"localized_gaussian_site_weights"` | `"lowdin_gaussian_orbitals"` |
    `"explicit_from_model_file"`), plus `centers_bohr` / `sigmas_bohr` for
    Gaussian constructions.
  - `[negf_poisson_3d_model.solver]`: `reference_density`
    (`"equilibrium_zero_bias"` default | `"explicit_from_model_file"`) and
    solver tolerances (`tol_scf_ha`, `max_iterations`, `mixing`,
    `anderson_depth`, Ozaki/contour/quadrature/surface settings, `anchor_tol`).
  - `[[negf_poisson_3d_model.samples]]`: optional explicit named bias/parameter
    list (`name`, `bias_ha`, optional `bias_split`/`eta_ha`/`kt_left_ha`/`kt_right_ha`;
    no implicit Cartesian expansion).
- **Fail-closed rejections (exit 1)**: any plane-wave DFT, post-SCF, `[workflow]`,
  or `[negf]` top-level table; non-orthogonal keys (`overlap_matrix`, `overlap`,
  `s_matrix`, `non_orthogonal`); non-Hartree units (`"eV"`, `"Ry"`, etc.);
  `orthogonality != "orthonormal"`; wrong `model_tag`; `task.resume = true`;
  `task.checkpoint_dir`; multi-rank MPI (`ranks > 1`). SCF non-convergence exits
  with code 3; numerical solver failures exit with code 4.

### `rho_ref` caching, outputs, and `eta`/bias-window limits

- When `reference_density = "equilibrium_zero_bias"`, named samples sharing
  identical zero-bias parameters compute `rho_ref` once in memory. Setting
  `cache = "reuse"` persists `rho_ref` under `<cache_dir>/<rho_ref_id>/`
  (default `<output_dir>/.negf3d-rho-ref-cache`) gated by exact
  `ProducerIdentity` and SHA-256 verification; tampered, corrupted, or
  mismatched entries fail closed (exit 5), and builds linking optional dynamic
  runtimes (`mkl`, `dgemm-timers`, `mpi`) disable disk persistence while keeping
  in-memory sharing (failing closed on pre-existing cache entries).
- Outputs: `plan.json`, `results.json`, and per-sample
  `samples/<name>/sample_result.json` (plus real-space `.bin` grids for
  `u_el_ha`, `phi_ha_per_e`, `delta_ne_per_bohr3`, `net_charge_e_per_bohr3`).
- **`eta_ha` and bias-window diagnostic scope**: finite positive broadening
  `eta_ha` introduces an explicit `O(eta)` broadening leakage in
  `signed_terminal_window_continuity_error_au` and
  `max_interior_bond_divergence_au` for `two_terminal` models (which decreases
  linearly as `eta_ha -> 0`), and signed Meir–Wingreen terminal influxes are
  integrated over the finite bias window (`tail_multiplier * kT`).
- See [example 21](../examples/21-negf-poisson-3d-model/README.md) for a
  complete runnable asymmetric two-bias tutorial.
