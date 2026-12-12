# BAANDI capability scope for agents

Use the installed binary's `baandi schema`, `baandi --help` and
`baandi validate INPUT --json` before submitting. A schema key identifies
syntax, not support for every combination or a proof of numerical convergence.

## CLI task types

These are `[task] type` values used by `baandi -i INPUT`. Explicit one-shot
commands such as `baandi md INPUT --output-dir DIR` also exist. Commands such
as `ces`, `hi`, `mcp`, `inspect-upf` and `validate` are not task types.

| Task type | Use |
|---|---|
| `scf` | Ground-state calculation; default task. |
| `relax` | Fixed-cell ionic relaxation. |
| `cell-relax` | Cell or joint cell/ion relaxation. |
| `md` | Native fixed-cell NVE Born–Oppenheimer MD. |
| `phonon` | Harmonic phonons; central FD by default, opt-in DFPT. |
| `bands` | Band energies along a path. |
| `dos` | Density of states. |
| `nscf` | Fixed-density many-band solve. |
| `dielectric` | Dielectric response in the supported insulating scope. |
| `rpa` | RPA correlation, subject to the response-model limits. |
| `subspace` | Localized-orbital populations and Hamiltonian. |
| `wannier-export` | Wannier90 interchange files for the supported subspace. |
| `crpa` | Experimental screened interaction; not automatic Hubbard input. |

See [CLI details](../cli.md) and [input keys](input-keys.md) for syntax and
output files. In particular, `baandi ces` is the separate DFT-CES/DFT-CES2
QM/MM workflow; it is not native `md`.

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
  and pick an explicit integration step and initial velocities. Phase 1A uses
  the reference NC pure-PW path with symmetry off; not NVT or NPT. Output
  includes `md.csv`, `trajectory.extxyz` and `restart.json`. The default
  restart is nuclear-only and starts a fresh SCF on the first resumed step.
  The checkpoint keeps full history and has a size cap; do not present this as
  qualified for long production trajectories. See the
  [MD/phonons plan](../roadmap/md-phonons-plan.md).

## Electronic SCF

- **USPP/PAW:** supported augmented UPF v2 datasets can run SCF. Nonmagnetic
  single-grid energy SCF can use `symmetry.mode = "auto"` within the #226
  scope. Keep symmetry off for augmented forces/stress and preserve all
  derivative preflight checks; do not assume every spin, grid or observable
  combination is supported. A converged PAW run is not a certification of
  absolute PBE PAW energies against QE. See the [augmented design](../roadmap/uspp-paw-design.md)
  and [symmetry scope](../roadmap/uspp-paw-symmetry-spec.md).
- **PW+AO (opt-in `[mixed_basis]`):** nonmagnetic NC SCF and supported
  non-Hubbard bands/DOS/NSCF and frozen-Miller stress/cell relaxation are
  separate qualified slices. The Γ-only NC **constrained collinear SCF**
  slice (#199) permits fixed spin occupations or Fermi–Dirac at fixed
  `total_moment`; do not add free moment, non-Γ, symmetry auto, MPI,
  derivatives, DFT+U or post-SCF jobs to that spin slice.
- **Dudarev DFT+U:** the PW+AO NC nonmagnetic Fermi–Dirac SCF slice (#174)
  is public, and the qualified PW+AO active-U derivative slice (#200) opens
  analytic forces, frozen-Miller stress (`stress_pulay_assessment = false`),
  and `baandi relax` (`ions`, `cell`, `ions_cell`) strictly for nonmagnetic
  norm-conserving Fermi–Dirac `symmetry.mode = "off"`, `xc.functional` in
  `{"lda-pw", "pbe"}`, `scf.verify = "fixed_point"`, and `hubbard.projector`
  in `{"atomic", "ortho-atomic"}`. Every combination outside that slice
  remains fail-closed: `lda-pz` active-U forces/stress/relax, pure-PW
  active-U derivatives/relax (pending `#78/#208`), collinear spin, USPP/PAW,
  `symmetry.mode = "auto"`, fixed occupations, `scf.verify = "off"`,
  `stress_pulay_assessment = true`, `bands`/`dos`/`nscf`, `response`/`rpa`/
  `subspace`/`crpa`, `md.bomd`, `phonon`, and SCF checkpoint/restart. On
  fixed coarse single-grid NLCC cells (e.g. wurtzite ZnO PBE+NLCC at
  `32^3`/`64^3`), the discrete XC/NLCC FFT egg-box keeps raw net force above
  the strict `1e-11 Ha/Bohr` E5 gate (`~7.3e-6` / `~2.6e-10 Ha/Bohr`, exact
  variational `-dE_xc^disc/dR`); converged NLCC quadrature (`>= 96^3`,
  `density_tolerance <= 1e-12`) passes (`4.6e-13..6.9e-13 Ha/Bohr`). Obtain
  U from declared evidence; cRPA output is not automatically injected into
  the Hubbard solver.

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

## Library only and removed interfaces

- [NEGF Phase 1](../research/negf-phase1-design.md) (#223) is a Rust library
  for coherent two-terminal transmission from supplied fixed tight-binding
  Hamiltonian blocks. No end-to-end DFT-to-device CLI/MCP or self-consistent
  finite-bias transport is implied. Do not advertise unmerged KKR-CPA or
  experimental Davidson research as released commands.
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
