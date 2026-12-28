# BAANDI capability scope for agents

Use the installed binary's `baandi schema`, `baandi --help` and
`baandi validate INPUT --json` before submitting. A schema key identifies
syntax, not support for every combination or a proof of numerical convergence.

## CLI task types

These are `[task] type` values used by `baandi`, `baandi FILE.toml` and
`baandi -i INPUT`. Explicit one-shot commands such as
`baandi md INPUT --output-dir DIR` and `baandi workflow INPUT --stages scf,bands,dos`
also exist. Commands such as [`negf-bulk`](#standalone-transport), `negf-device`, `negf-iv`, `kkr`, `ces`, `hi`, `mcp`, `inspect-upf` and `validate`
are not task types.

| Task type | Use |
|---|---|
| `scf` | Ground-state calculation; default task. |
| `relax` | Fixed-cell ionic relaxation. |
| `cell-relax` | Cell or joint cell/ion relaxation. |
| `md` | Native fixed-cell NVE or NVT-CSVR Born–Oppenheimer MD. |
| `phonon` | Harmonic phonons; central FD by default, opt-in DFPT. |
| `bands` | Band energies along a path. |
| `dos` | Density of states. |
| `nscf` | Fixed-density many-band solve. |
| `dielectric` | Dielectric response in the supported insulating scope. |
| `rpa` | RPA correlation, subject to the response-model limits. |
| `subspace` | Localized-orbital populations and Hamiltonian. |
| `wannier-export` | Wannier90 interchange files for the supported subspace. |
| `crpa` | Experimental screened interaction; not automatic Hubbard input. |
| `transport` | Bulk 3D NC pure-PW CRTA linearized Boltzmann transport (`tricubic_hermite` default for tested fixed-μ Na and n-type MgO; diagnostic `direct`, separate [Wannier subspace](../research/transport-t2-wannier-subspace.md) for the tested 300 K p-type MgO case). |
| `workflow` | Shared typed multi-stage workflow (v1: single-rank nonmagnetic fixed-occ SCF -> Bands and DOS). |
| `negf-poisson-3d-model` | Model-only orthonormal Hartree 3D tight-binding Poisson–NEGF (`[negf_poisson_3d_model]`, no KS-DFT). |
| `negf` | Orthonormal fixed-Hamiltonian NEGF [workflow](negf-workflow.md) (`[negf]`, `run` or `reuse`). |

See [CLI details](../cli.md) and [input keys](input-keys.md) for syntax and
output files. In particular, `baandi ces` is the separate DFT-CES/DFT-CES2
QM/MM workflow; it is not native `md`.

## Shared TOML workflows

- **Implemented (v1 demonstrator):** `baandi FILE.toml` is a positional alias of
  `baandi -i FILE.toml`. `[task] type = "workflow"` with `[workflow]` (and
  `baandi workflow INPUT --stages scf,bands,dos`) runs a normalized plan sharing
  one certified SCF artifact across `bands` and `dos` and explicit named
  `[[workflow.samples]]` (no implicit Cartesian expansion). Corrupted, legacy
  `v1`, unknown-provenance, or mismatched cache entries fail closed (exit 5);
  builds linking optional dynamic `mkl`/`mpi` runtimes keep in-memory SCF
  sharing within one invocation but disable cross-invocation persistent cache
  reuse (failing closed on pre-existing entries, without claiming full OS
  dynamic-dependency hashing). `baandi validate` and
  `baandi workflow --plan-only` perform zero-compute preflight.
- **Fail-closed v1 limits:** single-rank, fixed-occupation, nonmagnetic pure PW
  reference path only. Multi-rank MPI, `[hubbard]`, collinear spin,
  Fermi–Dirac, `[embedding]`, `[solvation]`, `[mixed_basis]` and `strict_oracle`
  reject in preflight. Legacy `[task] type = "bands"` / `"dos"` inputs are
  unchanged.
- **Planned families:** `nscf`, `dielectric`, `rpa`, `subspace`,
  `wannier-export`, `crpa`, outer-loop `relax`/`md`/`phonon`, and external
  NEGF transport adapters (`WorkflowStageAdapter` contract) are not yet enabled
  as `workflow.stages` kinds. See
  [shared TOML workflows](../architecture/shared-toml-workflows.md).

## Phonons and MD

- **Finite-displacement phonons (#210, #217):** `[phonon] method = "finite_difference"`
  is the default. Use unpolarized NC pure PW, fixed occupations and symmetry
  off. A 1×1×1 supercell supports Γ only; use a suitable supercell for other q
  points. `baandi phonon … --timings` writes a supplemental sidecar without
  overwriting existing files; this flag is FD-only. Keep imaginary frequencies
  signed and check displacement, supercell and k-mesh convergence.
- **DFPT (#231):** opt in with `[phonon] method = "dfpt"`. Single rank,
  nonmagnetic 3D gapped NC UPF v2 without NLCC, LDA-PZ or LDA-PW, pure PW,
  fixed occupations, symmetry off and time-reversal-symmetric full k mesh.
  No nonanalytic polar LO–TO correction, no `--timings`, and no displaced
  supercell. Use `q_grid` or `q_path`, not both. See the
  [input example and full limits](../cli.md#native-phonon-dfpt-phonon-method--dfpt-issue-228).
- **Native MD (#209):** use `[task] type = "md"`, `[md.bomd] ensemble = "nve"`,
  or `ensemble = "nvt_csvr"` (#213), and pick an explicit integration step and
  initial velocities; NVT additionally requires thermostat temperature and tau.
  Native MD uses the reference NC pure-PW path with symmetry off; no NPT. Output
  includes `md.csv`, `trajectory.extxyz` and `restart.json`. The default
  restart is nuclear-only and starts a fresh SCF on the first resumed step.
  Version 3 (#213) extends bounded v2 (#212) with thermostat RNG/heat and
  a 19-column CSV, not embedded frames; read CSV/extxyz for full trajectories.
  Legacy v1/v2 restart is rejected without mutation: retain each original
  executable and data for old runs, and use separate output directories for v3.
  Synthetic long-run streaming gates do not establish long ab-initio production
  trajectory qualification. See the
  [MD/phonons plan](../roadmap/md-phonons-plan.md).

## Electronic SCF

- **USPP/PAW:** augmented UPF v2 SCF and analytic derivatives have separate
  [symmetry gates](../../tests/reference/uspp-paw/sym-derivs-2026-12-13/).
  Use `symmetry.mode = "auto"` for forces or frozen-Miller stress only with
  unpolarized fixed occupations and a single density grid. Disable symmetry
  for relaxation and Pulay scans. Relaxation requires unpolarized fixed
  occupations. [Warm starts](../../tests/reference/uspp-paw/relax-warm-2026-12-13/)
  are opt-in. Absolute PBE PAW energies remain unqualified against QE.
  For [bands, DOS and NSCF](../../tests/reference/uspp-paw/nscf-bands-2026-12-13/)
  use unpolarized insulators, Davidson, fixed occupations and symmetry off.
  Single and dual grids are supported. Preserve the frozen PAW occupation
  matrix and omit `--checkpoint-dir`. Do not combine this path with DFT+U.
- **PW+AO (opt-in `[mixed_basis]`):** nonmagnetic NC SCF and supported
  non-Hubbard bands/DOS/NSCF, symmetry, checkpoint v2 and frozen-Miller stress/cell relaxation are
  separate qualified slices. For collinear NC spin (`lda-pw`/`pbe`,
  `xc.pw92_prefactor = "modified"`, `symmetry.mode = "off"`,
  `scf.verify = "fixed_point"`), PW+AO supports fixed spin, Fermi–Dirac
  fixed-`total_moment`, and free-moment (`Constraint::Total`) SCF (both `U = 0`
  and Dudarev `+U`, multi-k, with `starting_magnetization`); do not add
  symmetry auto, MPI, forces/stress/relax/MD/phonon, `lda-pz`, `original`
  PW92 prefactor, Thomas-Fermi preconditioning, shared `[workflow]` stages, or
  checkpoint/restart to that spin slice.
- **Dudarev DFT+U:** qualified NC SCF and frozen-$V_U$ `bands`/`dos`/`nscf`
  slices cover (a) nonmagnetic fixed-insulator PW+AO & pure-PW `+U`
  (emitting `hubbard_pdos.csv` and provenance v2), and (b) collinear 2-spin NC
  PW+AO & pure-PW `+U` (`FixedSpin`, `SpinFermiDirac` fixed-`total_moment`,
  and free-moment `Constraint::Total`, `lda-pw`/`pbe`, `modified` PW92
  prefactor, `symmetry.mode = "off"`, `scf.verify = "fixed_point"`, emitting
  spin-resolved `bands.json`/`dos.json`/`nscf.json` with v3 per-spin provenance
  hashes, `time_reversal = false` on spin-split DOS, `DOSCAR` ISPIN=2, and
  capacity-1.0 `hubbard_pdos_up.csv` / `hubbard_pdos_dn.csv`). Active-U
  forces and frozen-Miller stress have a [separate serial NC pure-PW scope](../roadmap/README.md#dftu-derivative-update-2026-12-14)
  with fixed occupations and atomic or ortho-atomic projectors. PW+AO
  derivatives with active U, active-U relaxation/MD/phonons, shared `[workflow]` stages,
  response/RPA/subspace/cRPA, USPP/PAW, noncollinear/SOC, and collinear `+U`
  checkpoint/restart remain fail-closed. Obtain U from declared evidence; cRPA
  output is not automatically injected into the Hubbard solver.

## MCP interfaces

- **`baandi mcp` / `baandi hi`**: experimental job workbench for portable
  TOML inputs, planning, launch, inspection and steering where supported.
  The workbench does not override CLI preflight. Do not assume a dedicated
  MCP tool, renderer or live steering exists for each CLI calculation.
  See [workbench docs](../user/baandi-hi.md).
- **`baandi-mcp` standalone stdio adapter**: separate registered-input
  reference-SCF session service, not a general launcher. Its
  [tool schema](../../crates/baandi-mcp/schemas/tools.json) exposes:
  `create_calculation`, `step`, `run`, `status`, `get_snapshot`,
  `get_events`, `propose_policy_change`, `pause`, `resume`, `cancel`,
  `export_result`. See the [SCF adapter docs](../../crates/baandi-mcp/README.md).

## Standalone transport

Use [`baandi negf-bulk`](../cli.md#zero-bias-bulk-transmission) (#235) for orthonormal periodic bulk or identical leads. It is a separate command; it does not execute a TOML workflow stage or a device I–V curve. The [3D Poisson kernel](../research/stage4d-poisson-3d-design.md) (#246) alone supplies no transport coupling.

Use `baandi negf-device` for [junction transmission](../validation/negf-phase2-p2b.md)
and `baandi negf-iv` for [fixed-H finite bias](../validation/negf-phase3-iv.md).
Neither command solves a self-consistent DFT device.

For [the orthonormal fixed-H TOML workflow](negf-workflow.md) (#248), use
`baandi transport-gnr.toml` with `[task] type = "negf"` and `[negf]`.
Named transmission and I–V runs support same-producer cache reuse without DFT
on single-rank pure-Rust faer. `baandi validate transport-gnr.toml --json`
validates input only; it neither runs DFT nor establishes transport accuracy.
The #240 nonorthogonal fixed-H and collinear spin/TMR modules are Rust library
interfaces only, not options supported by this TOML workflow.

## Model and alloy commands

- **Model-only 3D Poisson–NEGF vs full DFT-NEGF:** `[task] type = "negf-poisson-3d-model"`
  ([CLI details](../cli.md#model-only-3d-poisson-negf-negf_poisson_3d_model)) is a
  strictly **model-only** single-rank CLI solver (`tight_binding_poisson_negf_3d_model`)
  for supplied orthonormal (`S = I`) Hartree tight-binding `two_terminal` or
  `wide_band` JSON models on a constant-permittivity 3D mixed-boundary Poisson grid.
  It is completely isolated from plane-wave DFT tables. Full 3D plane-wave
  Kohn–Sham DFT-to-device transport (`V_xc[n(r)]`, UPFs, ionic cores),
  non-orthogonal (`S != I`) transport, spin-polarized transport, spatially
  varying `eps(r)` / interior gates, and multi-rank MPI transport are **not**
  implemented and must not be implied.
- **Experimental KKR:** run `baandi kkr INPUT.toml --validate-only` first.
  Use the separate KKR input format. The [cross-code report](../validation/kkr-cpa-threeway-report.md)
  covers nonmagnetic spherical ASA and single-site CPA. Use converged pure Ag
  and Pd checkpoints for Ag50Pd50. Raw atomic starts can fail.

## Library only and removed interfaces

- [NEGF Phase 1](../research/negf-phase1-design.md) (#223) is a Rust library
  for coherent two-terminal transmission from supplied fixed tight-binding
  Hamiltonian blocks. Keep experimental Davidson research outside the command inventory.
- Do not emit removed D4 keys or the old `scf.driver = "legacy"` setting, or
  rely on `REFERENCE_SCF`. See [current routing](../cli.md) and the installed
  schema. Migrate to a supported driver; do not silently strip a physics option.

## Maintaining this reference

When a PR adds, changes or removes a user-visible capability, update this
reference, the associated guide/recipe and the CLI or MCP schema/help in the
same PR where relevant. Check interface, default, supported combinations,
outputs, and how old inputs now behave. The agent-guide CI checks CLI task
coverage, selected schema enumerations/defaults, MCP tool inventory, links and
known stale denial rules. Numerical scope and prose still need review.
