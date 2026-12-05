===== skills/baandi/SKILL.md =====
---
name: baandi
description: Write, validate, run and interpret BAANDI plane-wave DFT calculations from a stated intent (energy, relaxation, cell relaxation, band structure, DOS, magnetism, metals, molecules, slabs, implicit solvent, QM/MM, dielectric/RPA). Use when a user asks for a DFT calculation with BAANDI or gives a structure (POSCAR, extxyz, formula) and a physical question.
---

# BAANDI calculations

Read [the agent guide](../../docs/agent-guide/README.md) first (decision tables,
numerical defaults, spin rules, what BAANDI cannot do), then the one recipe card
it points to. Key names and units: `baandi schema` or
[input-keys.md](../../docs/reference/input-keys.md); never invent a key.

Workflow:

1. Classify the system (molecule, bulk insulator, metal, magnetic, slab,
   solvated, embedded) and the task (scf, relax, cell-relax, bands, dos,
   dielectric, rpa, subspace/crpa); refuse what the guide lists as unavailable.
2. Copy the recipe input from `docs/agent-guide/recipes/inputs/`, put in the
   structure, the UPF paths (norm-conserving UPF v2 matching `[xc]`), the cutoff
   from the pseudopotential hints and the k mesh from the spacing rule.
3. `baandi validate input.toml --json` until `"valid": true`; fix every error,
   address every warning.
4. `baandi explain input.toml`: check the resolved values against the intent.
5. `baandi -i input.toml` in a fresh output directory; exit 0 only counts.
6. Read `results.json` (`verified`, energies, forces, moments) and the task's
   files; report numbers with units, settings and every assumption made.

===== docs/agent-guide/README.md =====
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
| parallel run | any | section 11 | threads `[scf] threads = N`; MPI build `--features mpi`, `mpirun -np N baandi ...` |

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

Only norm-conserving UPF v2 (scalar-relativistic or non-relativistic), with or
without nonlinear core correction. PAW, ultrasoft and spin-orbit (fully
relativistic) files are rejected. The UPF functional must match `[xc] functional`
(`lda-pz`, `lda-pw` or `pbe`); never set `xc.allow_functional_override` to make a
run pass. Default choice: PseudoDojo NC-SR v0.4 PBE standard (`<Element>.upf`).
No UPF is shipped: ask for the directory, then write absolute paths or
`[pseudopotentials] dir = "/abs/dir"` (looks up `<label>.upf`, `<element>.upf`,
`<element>.*.upf`). `baandi inspect-upf FILE --json` shows element, valence,
functional, NLCC and the file's cutoff hints (often null).

## 6. Numerical settings

No `protocol` key exists yet; these are guide defaults (state the level used).

**Cutoff.** Use the largest provider hint over all species: `normal` for
standard, `low` for fast, `high` for precise and for stress / cell relaxation.
PseudoDojo hints (Ha) for every element are in
[pseudodojo hints](../../tests/reference/acwf/pseudodojo-nc-sr-04-pbe-standard-hints.json).
Write it with its unit: `cutoff = "42 Ha"` (or `ecutwfc_ry = 84`, Ry = 2 Ha). For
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
- `magmom=` flags only set the sum of the starting moment. Per-site moments,
  antiferromagnetic or ferrimagnetic order cannot be prepared (section 10).
  Inequivalent magnetic sites still get separate labels (`Ni1`, `Ni2` with
  `element = "Ni"`).
- Spin or Fermi-Dirac runs cannot be relaxed, and Fermi-Dirac runs have no
  bands/DOS job (section 10).

## 8. Validate and fix

`baandi validate input.toml --json` exits 0 (valid, possibly with warnings) or 1.
Each finding has `code`, `severity`, `key_path`, `evidence`, `fix_hint`. On
failure the first error stops the check (`coverage: "stopped_at_first_error"`):
fix it and validate again.

| Code | Meaning -> fix |
|---|---|
| `PF_INPUT_INVALID` | unknown key, missing table, wrong type, UPF/functional mismatch, missing file: read `evidence.message`, look the key up in the schema |
| `PF_ELECTRON_PARITY` | odd electrons, unpolarized fixed: collinear spin or Fermi-Dirac (section 7); never change the composition |
| `PF_CUTOFF_BELOW_SUGGESTED` | raise the cutoff to the suggestion |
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
- **Magnetism**: magnetic or not, ferromagnetic moment; antiferromagnetic order
  is not available (section 10).
- **Accuracy level**: fast / standard (default) / precise (section 6).
- **Metal settings**: smearing width.
- **Environment**: solvent (default water, epsilon 78.4), electrolyte strength,
  electrode potential and its reference.
- **Resources**: threads or MPI ranks.

Never invent a value that changes the physics (U, magnetic order, charge,
potential) without saying so.

## 10. Not available: refuse and explain

- PAW, ultrasoft, spin-orbit / fully relativistic pseudopotentials; UPF v1.
- Noncollinear magnetism, spin-orbit coupling; antiferromagnetic or other
  per-site magnetic order (no per-site starting moments).
- DFT+U in the SCF (`crpa` computes U/J, it does not apply them), hybrid
  functionals, meta-GGA, nonlocal vdW-DF; dispersion only Grimme D3
  (`[dispersion]`, build feature `dftd3`).
- Gaussian, Methfessel-Paxton or cold smearing (Fermi-Dirac only).
- Net charge or background charge (except grand-canonical in electrolyte),
  external electric fields, dipole correction.
- Relaxation of spin-polarized or Fermi-Dirac (metallic) systems; cell
  relaxation with atom constraints; stress or cell relaxation with solvation or
  a fixed potential; bands/DOS of Fermi-Dirac runs;
  dielectric/RPA of metals; dielectric of spin-polarized systems; bands/DOS with
  `[embedding]`.
- Phonons, molecular dynamics, NEB, optical spectra beyond the RPA dielectric
  constant, GW, GPU.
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

`results.json` (every job) holds the provenance and the numbers. For SCF check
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

===== docs/agent-guide/recipes/bands-dos.md =====
# Recipe: band structure and density of states

Inputs: [inputs/bands.toml](inputs/bands.toml) (`type = "bands"`),
[inputs/dos.toml](inputs/dos.toml) (`type = "dos"`). Both run a verified SCF, then
a fixed-density band solve.

- `[bands]`: `preset = "fcc" | "bcc" | "sc"` for those primitive cells, else
  explicit `points = [{label = "Gamma", fractional = [0, 0, 0]}, ...]`
  (`break_before = true` starts a new segment); `points_per_segment`.
- `nbands`: at least occupied + 4; add bands to see more conduction states.
- `[dos]`: `dos_kgrid` (default twice the SCF grid), `sigma_ev`, `window_ev`.
- Fixed occupations only (insulators, or a fixed spin sector); Fermi-Dirac
  inputs are refused, also with `[embedding]`.

Mistakes: a preset that does not match the cell (refused); exit 4 "unconverged
band residual" when the top computed band cuts a degenerate multiplet: change
`nbands` by a few or raise `max_iterations`.

Read: bands: `bands.csv`, `bands.json`, `bands.svg`, `bands.dat.gnu`, `EIGENVAL`,
stdout `VBM ... CBM ... sampled gap`; DOS: `dos.csv`, `dos.json`, `dos.svg`,
`DOSCAR`. Energies are relative to the VBM; no Fermi level is computed.

===== docs/agent-guide/recipes/cell-relax.md =====
# Recipe: variable-cell relaxation

Input: [inputs/cell-relax.toml](inputs/cell-relax.toml).

- `[task] type = "cell-relax"`; `[relax] mode = "ions_cell"` (cell and atoms) or
  `"cell"` (fractional positions kept).
- `cell_dofs`: `full` (all six strains), `isotropic` (shape kept),
  `xyz_diagonal`; `fixed_axes` keeps lattice axes.
- `pressure_ha_bohr3` external pressure (1 GPa = 3.399e-5 Ha/Bohr^3,
  `baandi convert 1 GPa Ha/Bohr^3`); `stress_tol_ha_bohr3` default 1e-6.
- Cutoff: the `high` hint (stress converges slowly); the run warns above
  `relax.pulay_warning_ha_bohr3`. Unpolarized fixed occupations only; no atom
  constraints.

Mistakes: a cutoff that is fine for energies but not for stress; fixed atoms;
metals or spin (refused).

Read: as [relax-ions](relax-ions.md); final lattice in `final.toml` / `POSCAR`;
`relaxation.frames[-1].stress_ha_bohr3` and `cell_columns_bohr` in `results.json`.

===== docs/agent-guide/recipes/environment.md =====
# Recipe: solvent, electrode potential, embedding

Inputs: [inputs/relax-solvated.toml](inputs/relax-solvated.toml) (relax a POSCAR
in implicit water; structure file
[inputs/h2o-box.vasp](inputs/h2o-box.vasp)),
[inputs/grand-canonical.toml](inputs/grand-canonical.toml) (fixed electron
chemical potential), [inputs/qmmm.toml](inputs/qmmm.toml) (MM point charges).

- `[solvation]`: `model = "vaspsol"` (default) or `"sccs"`; `epsilon_bulk`
  (water 78.4); `kappa_inv_bohr` > 0 adds electrolyte screening (linearized
  Poisson-Boltzmann); cavity keys keep their defaults unless asked.
  Works for SCF, forces and fixed-cell relaxation of unpolarized systems;
  stress and cell relaxation are refused with solvation or a fixed potential.
- Grand canonical: `occupations.mode = "fermi_dirac"` plus
  `chemical_potential_ha` (or `_ev`), relative to the bulk electrolyte potential;
  needs `[solvation]` with `kappa_inv_bohr` > 0 for the counter charge. Convert an
  electrode potential only with a stated reference.
- `[embedding] mm_charges` (charge, position, Gaussian `sigma_bohr`), optional
  `rho_mm_cube` / `v_pauli_cube` (DFT-CES); not together with `[solvation]`.

Mistakes: solvent around a molecule in a small box (use >= 10 A vacuum);
`[embedding]` plus `[solvation]`; bands/DOS with embedding.

Read: `energies.solvation`, `forces.per_term.solvation`; grand canonical:
`thermodynamics` (`electron_count`, `net_charge`, `grand_potential_ha`,
`chemical_potential_ha`); relaxation outputs as in [relax-ions](relax-ions.md).

===== docs/agent-guide/recipes/localized-orbitals.md =====
# Recipe: localized orbitals, Wannier90 export, cRPA

Input: [inputs/localized-orbitals.toml](inputs/localized-orbitals.toml)
(`type = "subspace"`).

- `[subspace]`: one selector (`species`, optional `atoms`, `l` or `channel`,
  `orbitals` such as `["sp3"]` or `["dxy", "dyz", "dxz"]`) or a `projections`
  list; `k_mesh`; `band_range` or `window_ha` (relative to the VBM).
- `type = "wannier-export"` writes `<seedname>.win/.eig/.amn/.mmn` for
  wannier90.x; `subspace.method = "wannier90"` reads its `_u.mat` back.
- `type = "crpa"` adds `[crpa]` (screened U, U', J of the subspace; static by
  default). Experimental; it does not feed a DFT+U run.
- `subspace` and `crpa` accept Fermi-Dirac (metallic) inputs.

Read: `subspace.json` (= `results.json`), `subspace_populations.csv`,
`subspace_weights.csv`, `subspace_hr.dat` (H(R)); cRPA: `crpa.json`,
`crpa_kanamori.csv` (U, U', J in Ha and eV). Label cRPA values experimental.

===== docs/agent-guide/recipes/relax-ions.md =====
# Recipe: relax atomic positions (fixed cell)

Input: [inputs/relax-ions.toml](inputs/relax-ions.toml). For a structure file use
`[structure] file = "POSCAR"` (selective dynamics become constraints).

- `[task] type = "relax"` with `[relax] mode = "ions"`; `method` `bfgs`
  (default), `fire` or `precon_lbfgs` (large or soft systems).
- Stop: largest atomic force norm below `force_tol_ha_bohr` (default 3.889e-4 =
  0.02 eV/A). The SCF threshold is tightened automatically.
- Constraints: `fixed=xyz` (or `z`, ...) per atom line, or `relax.fixed`, not both.
- Only unpolarized, fixed occupations: spin and Fermi-Dirac runs are refused.
- Output directory must be new (existing relax outputs: exit 5) or use
  `[task] resume = true` to continue from `restart.json`.

Mistakes: relaxing a metal (refused: say so); a too-loose `force_tol_ha_bohr`;
reusing an output directory.

Read: exit 0 converged, 3 step budget exhausted (raise `max_steps`, resume);
`final.toml` (ready input with the relaxed structure), `POSCAR`, `final.xyz`,
`final.cif`, `trajectory.extxyz`, `relax.log`; `results.json` `relaxation`
(`status`, `final_max_force_norm_ha_bohr`, `energy_history_ha`, `frames`).

===== docs/agent-guide/recipes/response.md =====
# Recipe: dielectric constant and RPA correlation energy

Inputs: [inputs/dielectric.toml](inputs/dielectric.toml) (`type = "dielectric"`),
[inputs/rpa.toml](inputs/rpa.toml) (`type = "rpa"`). Insulators only; dielectric
also unpolarized only. Experimental workflows: report them as such.

- `[response]`: `ecut_chi_ha` (response sphere, at most 4 x the wavefunction
  cutoff), `k_mesh` (Gamma-centred full mesh), `bands = "auto"` (or a count).
- `[rpa] ecut_chi_ha_series`: ascending, two or more for the (E_cut)^-3/2
  extrapolation; `q0_directions`, `q_symmetry`.
- Converge `k_mesh`, bands and `ecut_chi_ha`; these runs are much heavier than SCF.

Read: `epsilon.json` (eps_infinity with and without local fields),
`epsilon_M.csv`; `rpa.json` (E_c per cutoff in Ha/cell and meV/atom,
extrapolation), `rpa_extrapolation.csv`.

===== docs/agent-guide/recipes/scf-insulator.md =====
# Recipe: bulk insulator or semiconductor (SCF)

Input: [inputs/scf-insulator.toml](inputs/scf-insulator.toml). Energy,
eigenvalues, gap on the SCF mesh, density; add `[output] forces = true` /
`stress = true` for derivatives.

- `cutoff`: largest `normal` hint over the species (section 6 of the guide).
- `kgrid`: from the insulator spacing; `[preflight] maximum_k_spacing_inverse_bohr`
  makes validate check it.
- `[symmetry] mode = "auto"`: k reduction; the run may symmetrize coordinates
  within `tolerance_bohr` (recorded in `symmetry.input_symmetrization`).
- Fixed occupations are the default (no `[occupations]` table).

Mistakes: an odd electron count (use spin or Fermi-Dirac); a metal run with
fixed occupations (exit 4, or an SCF that wanders: switch to
[scf-metal](scf-metal.md)); lattice in Bohr written with `lattice_unit = "angstrom"`.

Read: `total_energy.ha`; `verified`; gap from the `HOMO/LUMO gap` stdout line or
`convergence.last_iteration.reference_scf.channel_gap_ha` (indirect, on the SCF
mesh only; use [bands-dos](bands-dos.md) for the band-structure gap);
`kpoints.points[].eigenvalues.ha`. Semilocal gaps underestimate experiment: say so.

===== docs/agent-guide/recipes/scf-magnetic.md =====
# Recipe: magnetic system (collinear spin)

Input: [inputs/scf-magnetic.toml](inputs/scf-magnetic.toml) (ferromagnetic
metal with a fixed total moment).

- `[spin] mode = "collinear"`; `xc.functional` `pbe` or `lda-pw`.
- Sector: `total_moment` (mu_B per cell) or `n_up` + `n_down`. With fixed
  occupations both must give integer channel counts and each channel needs a gap
  (molecules, insulators). With Fermi-Dirac (metals) `total_moment` may be
  fractional or omitted (free moment; PBE then uses the slower strict-oracle route).
- `magmom=` on atom lines only sets the summed start moment
  (`spin.initial_moment_seed`); it does not constrain anything.
- The moment is an assumption: state its source. To find it, run two or three
  `total_moment` values and take the lowest `free_energy_ha`.

Antiferromagnets (NiO, MnO, Cr): the engine cannot start or hold per-site
moments, and there is no DFT+U. Say so; offer at most a ferromagnetic or
nonmagnetic PBE calculation, labelled as such, never as the AFM ground state.

Read: `spin.moment_mu_b`, `spin.absolute_moment_mu_b`,
`spin.channel_electrons`, `thermodynamics.free_energy_ha`; cubes
`magnetization.cube`, `density-up.cube`, `density-down.cube`. Spin bands:
`band_data.eigenvalues_ha` [spin][k][band] (up, down).

===== docs/agent-guide/recipes/scf-metal.md =====
# Recipe: metal (SCF, Fermi-Dirac)

Input: [inputs/scf-metal.toml](inputs/scf-metal.toml).

- `[occupations] mode = "fermi_dirac"` with exactly one of `smearing_ev`,
  `smearing_ha`, `smearing_kelvin` (kT). Bands grow automatically up to
  `occupations.band_cap`.
- `kgrid` from the metal spacing (twice as dense as for insulators).
- Use it also when the gap is unknown or tiny, or fixed occupations stall.

Mistakes: a coarse mesh (validate warns with `PF_KMESH_CELL` when the preflight
threshold is set); comparing energies at different smearing; asking for bands/DOS
or relaxation (not available with Fermi-Dirac).

Read (`results.json` schema 2): `thermodynamics.free_energy_ha` (F = E - TS, the
variational quantity; compare F between metal runs), `internal_energy_ha`,
`entropy_term_ha`; Fermi level `occupations.chemical_potential[0].mu_ha`;
`band_data.eigenvalues_ha`; `reference_scf.band_count_growth` if bands grew.

===== docs/agent-guide/recipes/scf-molecule.md =====
# Recipe: molecule or cluster in a box

Input: [inputs/scf-molecule.toml](inputs/scf-molecule.toml).

- Cubic (or orthorhombic) box with at least 10 A between periodic images; the
  molecule near the box centre; `coordinates = "cartesian"` in Angstrom.
- Gamma only: `kpoints = [[0.0, 0.0, 0.0]]` (real-wavefunction path).
- Radicals (odd electrons) and triplets (O2): `[spin] mode = "collinear"`,
  `total_moment = 1` or `2`, `functional = "pbe"`.
- Binding energies: molecule and fragments in the same box with the same cutoff.

Mistakes: too small a box (images interact; check convergence with box size);
expecting a charged molecule (not available); using a k mesh.

Read: `total_energy.ha`; HOMO/LUMO from `kpoints.points[0].eigenvalues.ha` and
`.occupations` (or the stdout gap line); `forces.values` (Ha/Bohr). Relax with
[relax-ions](relax-ions.md) (unpolarized closed-shell only).

===== docs/agent-guide/recipes/scf-slab.md =====
# Recipe: surface slab

Input: [inputs/scf-slab.toml](inputs/scf-slab.toml) (metal slab, Fermi-Dirac).

- Vacuum (>= 10 A) along one lattice vector, here the third; that axis gets
  `kgrid` 1, the in-plane axes follow the spacing rule.
- `[preflight] slab_axis` (zero-based) + `minimum_vacuum_bohr` make validate
  check the vacuum (`PF_SLAB_VACUUM`).
- Build symmetric slabs (same termination on both sides): there is no dipole
  correction. Enough layers that the middle is bulk-like (test 3 vs 5).
- Insulator slab: drop `[occupations]` unless the surface turns metallic.
- Frozen bottom layers for relaxation: `fixed=xyz` on atom lines
  ([relax-ions](relax-ions.md); fixed occupations only).

Mistakes: k points along the vacuum axis; Cartesian z beyond the cell; a polar,
asymmetric slab interpreted as converged.

Read: as [scf-metal](scf-metal.md) or [scf-insulator](scf-insulator.md).
Surface energy: (E_slab - n E_bulk) / (2 A) with identical cutoff and in-plane mesh.

===== docs/agent-guide/recipes/inputs/bands.toml =====
# Band structure along a standard path (insulators and fixed-sector spin only).
[task]
type = "bands"

[structure]
name = "Si diamond"
lattice_unit = "angstrom"
lattice = [[0.0, 2.715, 2.715], [2.715, 0.0, 2.715], [2.715, 2.715, 0.0]]
coordinates = "fractional"
atoms = """
Si 0.00 0.00 0.00
Si 0.25 0.25 0.25
"""

[pseudopotentials]
Si = "/absolute/path/to/pseudo/Si.upf"

[basis]
cutoff = "18 Ha"
kgrid = [6, 6, 6]      # SCF mesh; the path is computed afterwards at fixed density

[xc]
functional = "pbe"

[symmetry]
mode = "auto"

[bands]
preset = "fcc"         # fcc, bcc or sc primitive cells; otherwise give points = [...]
points_per_segment = 20
nbands = 12            # occupied (4) + conduction bands to show

===== docs/agent-guide/recipes/inputs/cell-relax.toml =====
# Variable-cell relaxation: lattice and positions together (stress needs a higher cutoff).
[task]
type = "cell-relax"

[structure]
name = "Si diamond, strained start"
lattice_unit = "angstrom"
lattice = [[0.0, 2.75, 2.75], [2.75, 0.0, 2.75], [2.75, 2.75, 0.0]]
coordinates = "fractional"
atoms = """
Si 0.00 0.00 0.00
Si 0.25 0.25 0.25
"""

[pseudopotentials]
Si = "/absolute/path/to/pseudo/Si.upf"

[basis]
cutoff = "24 Ha"       # 'high' hint: stress converges more slowly with cutoff than energy
kgrid = [6, 6, 6]

[xc]
functional = "pbe"

[symmetry]
mode = "auto"

[relax]
mode = "ions_cell"
cell_dofs = "full"
pressure_ha_bohr3 = 0.0
stress_tol_ha_bohr3 = 1e-6     # about 0.03 GPa
max_steps = 100

[preflight]
maximum_k_spacing_inverse_bohr = 0.20

===== docs/agent-guide/recipes/inputs/dielectric.toml =====
# Optical-limit dielectric constant (RPA, insulators, unpolarized).
[task]
type = "dielectric"

[structure]
name = "Si diamond"
lattice_unit = "angstrom"
lattice = [[0.0, 2.715, 2.715], [2.715, 0.0, 2.715], [2.715, 2.715, 0.0]]
coordinates = "fractional"
atoms = """
Si 0.00 0.00 0.00
Si 0.25 0.25 0.25
"""

[pseudopotentials]
Si = "/absolute/path/to/pseudo/Si.upf"

[basis]
cutoff = "18 Ha"
kgrid = [6, 6, 6]

[xc]
functional = "pbe"

[symmetry]
mode = "auto"

[response]
ecut_chi_ha = 3.0      # response sphere; at most 4 x the wavefunction cutoff
k_mesh = [8, 8, 8]     # Gamma-centred full mesh of the response (converge it)
bands = "auto"

===== docs/agent-guide/recipes/inputs/dos.toml =====
# Density of states on a denser fixed-density mesh (insulators and fixed-sector spin only).
[task]
type = "dos"

[structure]
name = "Si diamond"
lattice_unit = "angstrom"
lattice = [[0.0, 2.715, 2.715], [2.715, 0.0, 2.715], [2.715, 2.715, 0.0]]
coordinates = "fractional"
atoms = """
Si 0.00 0.00 0.00
Si 0.25 0.25 0.25
"""

[pseudopotentials]
Si = "/absolute/path/to/pseudo/Si.upf"

[basis]
cutoff = "18 Ha"
kgrid = [6, 6, 6]

[xc]
functional = "pbe"

[symmetry]
mode = "auto"

[dos]
dos_kgrid = [12, 12, 12]   # about twice the SCF mesh
sigma_ev = 0.1             # Gaussian broadening

===== docs/agent-guide/recipes/inputs/grand-canonical.toml =====
# Fixed electron chemical potential (electrode potential) in electrolyte: grand-canonical DFT.
[structure]
name = "O2 at fixed potential in LPB water"
lattice_unit = "bohr"
lattice = [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]]
coordinates = "fractional"
atoms = """
O 0.40 0.50 0.50
O 0.60 0.50 0.50
"""

[pseudopotentials]
O = "/absolute/path/to/pseudo/O.upf"

[basis]
cutoff = "42 Ha"
kpoints = [[0.0, 0.0, 0.0]]

[xc]
functional = "pbe"

[occupations]
mode = "fermi_dirac"
smearing_ev = 0.25
chemical_potential_ha = -0.1853   # relative to the bulk electrolyte potential (0)

[solvation]
model = "vaspsol"
epsilon_bulk = 78.4
kappa_inv_bohr = 0.15             # electrolyte (linearized Poisson-Boltzmann) supplies the counter charge

[output]
forces = true

===== docs/agent-guide/recipes/inputs/h2o-box.vasp =====
H2O in a 12 Angstrom box
1.0
12.0 0.0 0.0
0.0 12.0 0.0
0.0 0.0 12.0
O H
1 2
Cartesian
6.000 6.000 6.119
6.000 6.763 5.523
6.000 5.237 5.523

===== docs/agent-guide/recipes/inputs/localized-orbitals.toml =====
# Atomic-orbital subspace (populations, hoppings); the same tables drive crpa and wannier-export.
[task]
type = "subspace"

[structure]
name = "Si diamond"
lattice_unit = "angstrom"
lattice = [[0.0, 2.715, 2.715], [2.715, 0.0, 2.715], [2.715, 2.715, 0.0]]
coordinates = "fractional"
atoms = """
Si 0.00 0.00 0.00
Si 0.25 0.25 0.25
"""

[pseudopotentials]
Si = "/absolute/path/to/pseudo/Si.upf"

[basis]
cutoff = "18 Ha"
kgrid = [6, 6, 6]

[xc]
functional = "pbe"

[subspace]
species = "Si"
orbitals = ["sp3"]     # or l = 1, or names such as ["dxy", "dyz", "dxz"]
k_mesh = [4, 4, 4]

===== docs/agent-guide/recipes/inputs/qmmm.toml =====
# Electrostatic QM/MM: DFT region in the field of classical point/Gaussian charges.
[structure]
name = "H2O with three MM charges"
lattice_unit = "bohr"
lattice = [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]]
coordinates = "fractional"
atoms = """
O 0.35 0.50 0.50
H 0.44 0.62 0.50
H 0.44 0.38 0.50
"""

[pseudopotentials]
O = "/absolute/path/to/pseudo/O.upf"
H = "/absolute/path/to/pseudo/H.upf"

[basis]
cutoff = "42 Ha"
kpoints = [[0.0, 0.0, 0.0]]

[xc]
functional = "pbe"

[embedding]
mm_charges = [
  { charge_e = -0.834, cartesian_bohr = [9.0, 6.0, 6.0], sigma_bohr = 0.5 },
  { charge_e = 0.417, cartesian_bohr = [9.9, 7.1, 6.0], sigma_bohr = 0.0 },
  { charge_e = 0.417, cartesian_bohr = [9.9, 4.9, 6.0], sigma_bohr = 0.0 },
]

[output]
forces = true

===== docs/agent-guide/recipes/inputs/relax-ions.toml =====
# Fixed-cell relaxation of atomic positions (unpolarized, fixed occupations).
[task]
type = "relax"

[structure]
name = "Si8 with one displaced atom"
lattice_unit = "angstrom"
lattice = [[5.43, 0.0, 0.0], [0.0, 5.43, 0.0], [0.0, 0.0, 5.43]]
coordinates = "fractional"
atoms = """
Si 0.01 0.00 0.00
Si 0.00 0.50 0.50
Si 0.50 0.00 0.50
Si 0.50 0.50 0.00
Si 0.25 0.25 0.25
Si 0.25 0.75 0.75
Si 0.75 0.25 0.75
Si 0.75 0.75 0.25
"""

[pseudopotentials]
Si = "/absolute/path/to/pseudo/Si.upf"

[basis]
cutoff = "18 Ha"
kgrid = [4, 4, 4]      # spacing <= 0.20 Bohr^-1

[xc]
functional = "pbe"

[relax]
mode = "ions"
method = "bfgs"
force_tol_ha_bohr = 3.889e-4   # 0.02 eV/Angstrom (the default, written out)
max_steps = 100

[preflight]
maximum_k_spacing_inverse_bohr = 0.20

===== docs/agent-guide/recipes/inputs/relax-solvated.toml =====
# Relax a structure file (POSCAR) in implicit water (VASPsol-type continuum).
[task]
type = "relax"

[structure]
file = "h2o-box.vasp"  # POSCAR/CONTCAR or extended XYZ, relative to this input

[pseudopotentials]
O = "/absolute/path/to/pseudo/O.upf"
H = "/absolute/path/to/pseudo/H.upf"

[basis]
cutoff = "42 Ha"
kpoints = [[0.0, 0.0, 0.0]]

[xc]
functional = "pbe"

[solvation]
model = "vaspsol"
epsilon_bulk = 78.4    # water at room temperature

[relax]
mode = "ions"
method = "bfgs"
max_steps = 100

===== docs/agent-guide/recipes/inputs/rpa.toml =====
# RPA (ACFDT) correlation energy with cutoff extrapolation (insulators).
[task]
type = "rpa"

[structure]
name = "Si diamond"
lattice_unit = "angstrom"
lattice = [[0.0, 2.715, 2.715], [2.715, 0.0, 2.715], [2.715, 2.715, 0.0]]
coordinates = "fractional"
atoms = """
Si 0.00 0.00 0.00
Si 0.25 0.25 0.25
"""

[pseudopotentials]
Si = "/absolute/path/to/pseudo/Si.upf"

[basis]
cutoff = "18 Ha"
kgrid = [6, 6, 6]

[xc]
functional = "pbe"

[symmetry]
mode = "auto"

[response]
ecut_chi_ha = 4.0
k_mesh = [4, 4, 4]
bands = "auto"

[rpa]
ecut_chi_ha_series = [3.0, 3.5, 4.0]   # ascending; two or more give the extrapolation

===== docs/agent-guide/recipes/inputs/scf-insulator.toml =====
# Bulk insulator or semiconductor: total energy, eigenvalues, band gap on the SCF mesh.
[structure]
name = "Si diamond"
lattice_unit = "angstrom"
lattice = [[0.0, 2.715, 2.715], [2.715, 0.0, 2.715], [2.715, 2.715, 0.0]]
coordinates = "fractional"
atoms = """
Si 0.00 0.00 0.00
Si 0.25 0.25 0.25
"""

[pseudopotentials]
Si = "/absolute/path/to/pseudo/Si.upf"

[basis]
cutoff = "18 Ha"       # largest 'normal' hint of the potentials (PseudoDojo Si: 18 Ha)
kgrid = [6, 6, 6]      # spacing |b_i|/n_i <= 0.20 Bohr^-1 (insulator, standard)

[xc]
functional = "pbe"     # must match the UPF files

[symmetry]
mode = "auto"          # reduce the k mesh with the crystal group

[preflight]
maximum_k_spacing_inverse_bohr = 0.20

===== docs/agent-guide/recipes/inputs/scf-magnetic.toml =====
# Ferromagnetic metal: collinear spin, Fermi-Dirac, fixed total moment (an assumption to state).
[structure]
name = "Fe bcc"
lattice_unit = "angstrom"
lattice = [[-1.435, 1.435, 1.435], [1.435, -1.435, 1.435], [1.435, 1.435, -1.435]]
coordinates = "fractional"
atoms = """
Fe 0.0 0.0 0.0 magmom=2.2
"""

[pseudopotentials]
Fe = "/absolute/path/to/pseudo/Fe.upf"

[basis]
cutoff = "45 Ha"
kgrid = [17, 17, 17]   # spacing <= 0.10 Bohr^-1 (metal)

[xc]
functional = "pbe"     # collinear spin needs pbe or lda-pw (not lda-pz)

[spin]
mode = "collinear"
total_moment = 2.2     # mu_B per cell; omit for a free moment (PBE: slower strict-oracle route)

[occupations]
mode = "fermi_dirac"
smearing_ev = 0.1

[symmetry]
mode = "auto"

===== docs/agent-guide/recipes/inputs/scf-metal.toml =====
# Metal: Fermi-Dirac occupations, dense k mesh.
[structure]
name = "Al fcc"
lattice_unit = "angstrom"
lattice = [[0.0, 2.02, 2.02], [2.02, 0.0, 2.02], [2.02, 2.02, 0.0]]
coordinates = "fractional"
atoms = """
Al 0.0 0.0 0.0
"""

[pseudopotentials]
Al = "/absolute/path/to/pseudo/Al.upf"

[basis]
cutoff = "20 Ha"
kgrid = [15, 15, 15]   # spacing <= 0.10 Bohr^-1 (metal, standard)

[xc]
functional = "pbe"

[occupations]
mode = "fermi_dirac"
smearing_ev = 0.1      # kT; the run reports E, -TS and F = E - TS

[symmetry]
mode = "auto"

[preflight]
maximum_k_spacing_inverse_bohr = 0.10

===== docs/agent-guide/recipes/inputs/scf-molecule.toml =====
# Isolated molecule in a periodic box: Gamma only, >= 10 Angstrom between periodic images.
[structure]
name = "H2O in a box"
lattice_unit = "angstrom"
lattice = [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]]
coordinates = "cartesian"
atoms = """
O 6.000 6.000 6.119
H 6.000 6.763 5.523
H 6.000 5.237 5.523
"""

[pseudopotentials]
O = "/absolute/path/to/pseudo/O.upf"
H = "/absolute/path/to/pseudo/H.upf"

[basis]
cutoff = "42 Ha"       # max(O 42, H 36)
kpoints = [[0.0, 0.0, 0.0]]

[xc]
functional = "pbe"

[output]
forces = true

===== docs/agent-guide/recipes/inputs/scf-slab.toml =====
# Surface slab: vacuum along c, one k point along the normal, smearing for a metal surface.
[structure]
name = "Al(001) 4-layer slab"
lattice_unit = "angstrom"
lattice = [[2.857, 0.0, 0.0], [0.0, 2.857, 0.0], [0.0, 0.0, 21.06]]
coordinates = "cartesian"
atoms = """
Al 0.0000 0.0000 0.00
Al 1.4285 1.4285 2.02
Al 0.0000 0.0000 4.04
Al 1.4285 1.4285 6.06
"""

[pseudopotentials]
Al = "/absolute/path/to/pseudo/Al.upf"

[basis]
cutoff = "20 Ha"
kgrid = [12, 12, 1]    # in-plane spacing <= 0.20 Bohr^-1; 1 along the vacuum direction

[xc]
functional = "pbe"

[occupations]
mode = "fermi_dirac"
smearing_ev = 0.1

[preflight]
slab_axis = 2                    # zero-based lattice axis normal to the surface
minimum_vacuum_bohr = 18.9       # 10 Angstrom

