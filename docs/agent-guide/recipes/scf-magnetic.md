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
