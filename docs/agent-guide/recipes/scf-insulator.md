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
