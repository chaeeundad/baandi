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
