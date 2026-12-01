# Recipe: molecule or cluster in a box

Input: [inputs/scf-molecule.toml](inputs/scf-molecule.toml).

- Cubic (or orthorhombic) box with at least 10 A between periodic images; the
  molecule near the box centre; `coordinates = "cartesian"` in Angstrom.
- Gamma only: `kpoints = [[0.0, 0.0, 0.0]]` (real-wavefunction path).
- Radicals (odd electrons) and triplets (O2): `[spin] mode = "collinear"`,
  `total_moment = 1` or `2`, `functional = "pbe"`.
- Binding energies: molecule and fragments in the same box with the same cutoff.

Mistakes: too small a box (images interact; check convergence with box size);
expecting a charged molecule (not available); using a k mesh.

Read: `total_energy.ha`; HOMO/LUMO from `kpoints.points[0].eigenvalues.ha` and
`.occupations` (or the stdout gap line); `forces.values` (Ha/Bohr). Relax with
[relax-ions](relax-ions.md) (unpolarized closed-shell only).
