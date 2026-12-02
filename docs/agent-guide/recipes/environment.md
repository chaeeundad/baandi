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
