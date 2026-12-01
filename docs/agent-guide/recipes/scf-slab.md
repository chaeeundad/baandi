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
