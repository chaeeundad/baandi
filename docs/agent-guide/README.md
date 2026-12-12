# BAANDI agent guide

For an AI agent that turns a stated intent ("relax this POSCAR in water",
"band gap of a magnetic oxide", "Al metal energy") into a BAANDI input, checks
it, runs it and reads the result. Key names, units and defaults come only from
`baandi schema` ([input-keys.md](../reference/input-keys.md),
[input-schema.json](../reference/input-schema.json)); this guide never overrides
them. `baandi validate` decides whether an input is acceptable; advice here never
changes that verdict.

## 1. Workflow

1. **Classify** the system (section 2) and the task (section 3); pick a recipe card.
2. **Check feasibility** against section 10. If the intent needs something
   BAANDI cannot do, say so and stop, or offer the closest supported calculation
   and name the difference.
3. **Collect missing facts** (section 9): ask, or state each assumption in the answer.
4. **Build the structure** (section 4) and **choose pseudopotentials** (section 5).
5. **Choose numerics** (section 6) and **spin** (section 7); copy the recipe input
   and edit only what the intent needs.
6. `baandi validate input.toml --json`: fix every `error`, address or explain every
   `warning` (section 8). Repeat until `"valid": true`.
7. `baandi explain input.toml`: confirm the resolved cutoff (Ry and Ha), k points,
   bands, electrons, functional, spin and driver match the intent.
8. Run (`baandi -i input.toml`, the job of `[task]`), check the exit code, then
   read the results (section 11). Report numbers with units, the settings used,
   every assumption, and `verified`.

## 2. System class -> recipe

| System | Recipe | Key choices |
|---|---|---|
| Bulk insulator / semiconductor | [scf-insulator](recipes/scf-insulator.md) | fixed occupations (default), insulator k spacing |
| Metal or small-gap / unknown-gap bulk | [scf-metal](recipes/scf-metal.md) | `[occupations] mode = "fermi_dirac"`, metal k spacing |
| Magnetic (Cr, Mn, Fe, Co, Ni, rare earths, radicals, O2) | [scf-magnetic](recipes/scf-magnetic.md) | `[spin] mode = "collinear"`, `pbe` or `lda-pw` |
| Molecule / cluster | [scf-molecule](recipes/scf-molecule.md) | box with >= 10 A vacuum, Gamma only |
| Surface / slab | [scf-slab](recipes/scf-slab.md) | vacuum along one axis, k = 1 along it, symmetric slab |
| Solvated (implicit solvent, electrode potential) | [environment](recipes/environment.md) | `[solvation]`, `occupations.chemical_potential_*` |
| Embedded (QM/MM charges, DFT-CES grids) | [environment](recipes/environment.md) | `[embedding]` |

A system can be several classes (a magnetic slab in water): combine the rules,
then check section 10, because some combinations are refused.

## 3. Task class -> job

| Intent | `[task] type` | Recipe | Needs |
|---|---|---|---|
| energy, eigenvalues, gap on the SCF mesh, density, forces, stress | `scf` (default) | system recipes | `[output] forces/stress = true` for derivatives |
| relax atoms, fixed cell | `relax` | [relax-ions](recipes/relax-ions.md) | `[relax]` (mode `ions`); unpolarized fixed occupations |
| relax cell (and atoms) | `cell-relax` | [cell-relax](recipes/cell-relax.md) | `[relax] mode = "cell"` or `"ions_cell"` |
| band structure / DOS | `bands` / `dos` | [bands-dos](recipes/bands-dos.md) | fixed occupations (insulator or fixed spin sector) |
| dielectric constant, RPA correlation | `dielectric` / `rpa` | [response](recipes/response.md) | `[response]`; insulators |
| orbital populations, hoppings, Wannier90 files, cRPA U/J | `subspace` / `wannier-export` / `crpa` | [localized-orbitals](recipes/localized-orbitals.md) | `[subspace]` (+ `[crpa]`) |
| many empty bands at fixed density | `nscf` | ([cli.md](../cli.md#many-band-fixed-density-solve-baandi-nscf-r1)) | `[nscf] bands` |
| restart / continue | relax: `[task] resume = true`; nscf/rpa: `checkpoint_dir`; SCF checkpoints: [checkpoint-format.md](../checkpoint-format.md) | | identical input, UPFs, build, threads and ranks |
| phonons | `phonon` | [FD / DFPT](../reference/agent-capabilities.md#phonons-and-md) | `[phonon]`; finite difference default |
| fixed-cell NVE dynamics | `md` | [native MD](../reference/agent-capabilities.md#phonons-and-md) | `[md.bomd]`; not a thermostat or barostat |

## 4. Structure

Exactly one of `[structure]` and `[system]`. Prefer the compact form (recipes) or
a file:

- compact: `lattice_unit` (`angstrom` or `bohr`), `lattice` (rows = vectors),
  `coordinates` (`fractional` or `cartesian`, Cartesian in `lattice_unit`),
  `atoms` (one `SPECIES x y z [fixed=xyz] [magmom=m]` per line);
- file: `[structure] file = "POSCAR"` (VASP 5 POSCAR/CONTCAR, or extended XYZ
  with `Lattice=`), relative to the input file. Selective dynamics become relax
  constraints;
- CIF, XSF, Materials Project ids: convert first with
  `python3 python/baandi-convert/baandi_convert.py FILE --compact --skeleton -o input.toml`
  (needs ASE; the executable reads no CIF).

Rules: use the primitive cell for bulk unless the task needs a supercell;
molecules sit in a box with at least 10 A between periodic images; slabs have at
least 10 A vacuum along one lattice vector and, when possible, are symmetric
(there is no dipole correction). Every cell is neutral: there is no total-charge
key (charged systems only through the grand-canonical setup of the environment
recipe). A label that is not an element symbol (`Ni1`) needs
`Ni1 = { path = "...", element = "Ni" }`.

## 5. Pseudopotentials

NC UPF v1/v2 is the default. Supported USPP and PAW UPF v2 files can run SCF
and selected derivatives; see [scope](../reference/agent-capabilities.md#electronic-scf).
Spin-orbit files are rejected. Match the UPF to `[xc] functional`
(`lda-pz`, `lda-pw` or `pbe`); do not override a mismatch to make a run pass.
No UPF is shipped: ask for the directory, then write absolute paths or
`[pseudopotentials] dir = "/abs/dir"` (looks up `<label>.upf`, `<element>.upf`,
`<element>.*.upf`). `baandi inspect-upf FILE --json` shows element, valence,
functional, NLCC and the file's cutoff hints (often null).

## 6. Numerical settings

No `protocol` key exists yet; these are guide defaults (state the level used).

**Cutoff.** Keep an explicit user cutoff and its units (e.g. `cutoff = "500 eV"`).
Report any recommendation separately. If no cutoff is specified, use the
largest provider hint over all species: `normal` for
standard, `low` for fast, `high` for precise and for stress / cell relaxation.
PseudoDojo hints (Ha) for every element are in
[pseudodojo hints](../../tests/reference/acwf/pseudodojo-nc-sr-04-pbe-standard-hints.json).
Write it with its unit: `cutoff = "42 Ha"` (or `ecutwfc_ry = 84`; 1 Ha = 2 Ry). For
other libraries use their documented hint; validate warns
(`PF_CUTOFF_BELOW_SUGGESTED`) when a UPF carries a larger one.

**k points.** Spacing `|b_i| / n_i` (Bohr^-1, 2 pi included); choose
`n_i = max(1, ceil(|b_i| / dk))`. `baandi explain` prints `b_i`; for orthogonal
cells `|b_i| = 2 pi / |a_i|` (1 A = 1.8897 Bohr). Put the target in
`[preflight] maximum_k_spacing_inverse_bohr` so validate warns (`PF_KMESH_CELL`) if a
mesh is too coarse; `structure.review.k_spacing_inverse_bohr` shows the result.

| dk (Bohr^-1) | fast | standard | precise |
|---|---|---|---|
| insulator, semiconductor | 0.30 | 0.20 | 0.15 |
| metal (Fermi-Dirac) | 0.15 | 0.10 | 0.07 |

Molecules and boxes: `kpoints = [[0.0, 0.0, 0.0]]` (Gamma, uses the faster real
path). Slab: `n = 1` along the vacuum axis. Unshifted (Gamma-centred) grids are
the default; `kshift = [0.5, 0.5, 0.5]` is allowed. `[symmetry] mode = "auto"`
reduces the mesh (species-aware, so split labels stay inequivalent); leave it
`off` for a deliberately distorted cell or use a smaller `tolerance_bohr`.

**Occupations.** Metals, unknown gaps, odd electron counts without spin:
`mode = "fermi_dirac"` with `smearing_ev` 0.1 (standard; 0.2 fast / hard
magnetic convergence, 0.05 precise with a denser mesh). Fermi-Dirac is the only
smearing (no Gaussian, Methfessel-Paxton or cold). Bands grow automatically;
set `scf.nbands` only when asked.

**SCF accuracy.** Default `scf.standard_threshold_ha = 5e-9` with fixed-point
verification on (stress and cell relaxation: 5e-11; ionic relaxation: tied to the
force tolerance). Precise: 5e-11. Leave mixing and other `[scf]` keys at their
defaults unless SCF fails. `[performance]` and `[profile]` keys are developer
switches: never set them for a user calculation.

## 7. Spin rules

- Even electron count, no magnetic element: unpolarized (omit `[spin]`).
- Odd electron count: unpolarized fixed occupations are refused
  (`PF_ELECTRON_PARITY`). Molecule or defect: `[spin] mode = "collinear"` with
  `total_moment = 1` (or the known multiplicity - 1). Metal: Fermi-Dirac.
- Magnetic elements or a triplet molecule: collinear, `functional = "pbe"` or
  `"lda-pw"` (`lda-pz` has no spin). Fixed occupations need an integer sector
  (`total_moment` or `n_up`/`n_down`) and a gap in each channel; metals use
  Fermi-Dirac with `total_moment` (may be fractional) or no moment (free).
- Free-moment collinear Fermi-Dirac with PBE runs on the slower strict-oracle
  route (`execution.reference_driver_fallback_reason`); prefer a fixed
  `total_moment` from the user or the literature, stated as an assumption, and
  compare the free energy F of two or three moments when the moment matters.
- Antiferro/ferrimagnetic order: separate labels (`Ni1`, `Ni2` with
  `element = "Ni"`) and `[spin] starting_magnetization = { Ni1 = 0.5, Ni2 = -0.5 }`
  (start fractions in [-1, 1], not constraints), `total_moment = 0` for AFM.
  `magmom=` flags only set the summed start moment.
- Dudarev DFT+U: use `[hubbard]` and `[[hubbard.site]]`. Never invent U.
  Check the [pure PW and PW+AO scopes](../reference/agent-capabilities.md#electronic-scf)
  before combining spin, derivatives or post-SCF jobs.
- Spin runs cannot be relaxed; Fermi-Dirac relaxation is restricted to the
  qualified nonmagnetic NC `lda-pw`/`pbe` `symmetry=off` PW+AO DFT+U slice
  (section 10), and Fermi-Dirac runs have no bands/DOS job.

## 8. Validate and fix

`baandi validate input.toml --json` exits 0 (valid, possibly with warnings) or 1.
Each finding has `code`, `severity`, `key_path`, `evidence`, `fix_hint`. On
failure the first error stops the check (`coverage: "stopped_at_first_error"`):
fix it and validate again.

| Code | Meaning -> fix |
|---|---|
| `PF_INPUT_INVALID` | unknown key, missing table, wrong type, UPF/functional mismatch, missing file: read `evidence.message`, look the key up in the schema |
| `PF_ELECTRON_PARITY` | odd electrons, unpolarized fixed: collinear spin or Fermi-Dirac (section 7); never change the composition |
| `PF_CUTOFF_BELOW_SUGGESTED` | report the recommendation; ask before changing a user-specified cutoff |
| `PF_KMESH_CELL` | raise `kgrid` along the reported axis |
| `PF_SLAB_VACUUM` | thicker vacuum (needs `preflight.slab_axis`) |
| `PF_MIN_DISTANCE`, `PF_ATOM_OVERLAP` | coordinates, units (Angstrom vs Bohr) or fractional vs Cartesian are wrong |
| `PF_CELL_VOLUME`, `PF_CELL_SKEW` | lattice rows or units are wrong |
| `PF_SPECIES_IDENTITY` | label/`element` does not match the UPF |

Optional `[preflight]` thresholds (`minimum_distance_bohr`, `slab_axis` +
`minimum_vacuum_bohr`, `maximum_k_spacing_inverse_bohr`) turn intent into checks.
Validation proves the input is consistent, not that the physics is converged.

## 9. Ask, or state as an assumption

Ask when the answer changes the physics and nothing in the request fixes it;
otherwise proceed and list the assumption:

- **Structure**: geometry or lattice constant (default: experimental or database
  value, cite it; suggest a cell relaxation); supercell size; slab facet, layer
  count, vacuum, frozen layers; adsorption site.
- **Functional**: default PBE; LDA only on request (needs LDA potentials).
- **Pseudopotential files**: their directory (none is shipped).
- **Magnetism**: magnetic or not; ferro- or antiferromagnetic order and moment.
- **DFT+U**: whether to apply it and the U value (never guessed).
- **Accuracy level**: fast / standard (default) / precise (section 6).
- **Metal settings**: smearing width.
- **Environment**: solvent (default water, epsilon 78.4), electrolyte strength,
  electrode potential and its reference.
- **Resources**: threads or MPI ranks.

Never invent a value that changes the physics (U, magnetic order, charge,
potential) without saying so.

## 10. Not available: refuse and explain

- Noncollinear magnetism, spin-orbit coupling; pure-PW DFT+U forces, stress
  or relaxation, `lda-pz` DFT+U derivatives/relax, or DFT+U bands/DOS;
  Liechtenstein U+J or +V; hybrid functionals, meta-GGA, nonlocal vdW-DF;
  dispersion only Grimme D3 (`[dispersion]`, build feature `dftd3`).
- Gaussian, Methfessel-Paxton or cold smearing (Fermi-Dirac only).
- Net charge or background charge (except grand-canonical in electrolyte),
  external electric fields, dipole correction.
- Relaxation of spin-polarized systems or non-PW+AO+U Fermi-Dirac (metallic)
  systems; cell relaxation with atom constraints; stress or cell relaxation
  with solvation or a fixed potential; bands/DOS of Fermi-Dirac runs;
  dielectric/RPA of metals; dielectric of spin-polarized systems; bands/DOS with
  `[embedding]`.
- Native NVT/NPT MD, NEB, optical spectra beyond the RPA dielectric constant,
  GW, GPU. See [CLI, MCP and library scope](../reference/agent-capabilities.md)
  before offering newer or experimental workflows.
- Reading CIF in the executable (convert first, section 4).

## 11. Run and read results

```sh
baandi validate input.toml --json
baandi explain input.toml
baandi -i input.toml                 # job of [task]; output in [output] directory (default results/)
baandi watch results --plain --once  # progress of a running job
mpirun -np 4 baandi run input.toml   # SCF on MPI ranks; needs a build with --features mpi
```

Exit codes: 0 converged; 1 input; 2 pseudopotential; 3 budget exhausted
(SCF or relaxation steps; result written, not converged); 4 numerical failure;
5 file I/O (also: relaxation outputs already in the directory). Use a fresh
output directory per job (`[output] directory`, or `--output-dir DIR` with the
subcommands `run`, `relax`, `bands`, `dos`, ...). Never
report a nonzero run as a result.

Use each task's documented outputs and provenance. For SCF check
first `verified` (fixed-point verification passed) and `convergence.converged`.

| Run | Fields (units in the name or in `units`) |
|---|---|
| fixed occupations | `total_energy.ha/ev`, `energies.*`, `kpoints.points[].eigenvalues.ha` and `.occupations`, gap: `convergence.last_iteration.reference_scf.channel_gap_ha` and the `HOMO/LUMO gap` stdout line |
| Fermi-Dirac or spin | `thermodynamics.free_energy_ha` (compare F), `internal_energy_ha`, `entropy_term_ha`; `occupations.chemical_potential[].mu_ha`; `spin.moment_mu_b`, `absolute_moment_mu_b`; `band_data.eigenvalues_ha` [spin][k][band]; `density-up/down/total.cube`, `magnetization.cube` |
| forces, stress | `forces.values` (Ha/Bohr), `stress.values`, `stress.pressure_ha_bohr3` |
| relaxation | `relaxation.status` (`converged`), `steps`, `final_max_force_norm_ha_bohr`, `energy_history_ha`, `frames[-1]` (`energy_ha`, `forces_ha_bohr`, `stress_ha_bohr3`, `cell_columns_bohr`); files `final.toml`, `POSCAR`, `final.cif`, `trajectory.extxyz` |
| solvation, environment | `energies.solvation`, `forces.per_term.solvation`, `thermodynamics.net_charge`, `grand_potential_ha` |
| bands, DOS, response | see the recipe cards |

Convert units with `baandi convert 1 eV Ha` (energy, length, pressure). Report
energy differences only between runs with identical cutoff, k spacing, smearing,
functional and pseudopotentials.
