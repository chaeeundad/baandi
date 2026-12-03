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

Antiferromagnets (NiO, MnO, Cr): split the magnetic species into labels
(`Ni1`, `Ni2`), set `[spin] starting_magnetization = { Ni1 = 0.5, Ni2 = -0.5 }`
and `total_moment = 0` (Fermi-Dirac or fixed collinear); for correlated oxides
add `[hubbard]` with a stated U (README section 7; `examples/nio_afm_dftu.toml`).
Ask for the magnetic order if it is not given.

Read: `spin.moment_mu_b`, `spin.absolute_moment_mu_b`,
`spin.channel_electrons`, `thermodynamics.free_energy_ha`; cubes
`magnetization.cube`, `density-up.cube`, `density-down.cube`. Spin bands:
`band_data.eigenvalues_ha` [spin][k][band] (up, down).
