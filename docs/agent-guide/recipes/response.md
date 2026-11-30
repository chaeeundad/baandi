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
