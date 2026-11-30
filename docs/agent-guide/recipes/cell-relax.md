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
