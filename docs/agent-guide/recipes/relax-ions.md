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
