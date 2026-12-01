# Recipe: localized orbitals, Wannier90 export, cRPA

Input: [inputs/localized-orbitals.toml](inputs/localized-orbitals.toml)
(`type = "subspace"`).

- `[subspace]`: one selector (`species`, optional `atoms`, `l` or `channel`,
  `orbitals` such as `["sp3"]` or `["dxy", "dyz", "dxz"]`) or a `projections`
  list; `k_mesh`; `band_range` or `window_ha` (relative to the VBM).
- `type = "wannier-export"` writes `<seedname>.win/.eig/.amn/.mmn` for
  wannier90.x; `subspace.method = "wannier90"` reads its `_u.mat` back.
- `type = "crpa"` adds `[crpa]` (screened U, U', J of the subspace; static by
  default). Experimental; to use it in DFT+U, copy the U into `[hubbard.site] u_ev` and say so.
- `subspace` and `crpa` accept Fermi-Dirac (metallic) inputs.

Read: `subspace.json` (= `results.json`), `subspace_populations.csv`,
`subspace_weights.csv`, `subspace_hr.dat` (H(R)); cRPA: `crpa.json`,
`crpa_kanamori.csv` (U, U', J in Ha and eV). Label cRPA values experimental.
