The magnetic ground state of NiO is the type-II antiferromagnet (AFM-II): ferromagnetic (111)
Ni planes coupled antiparallel, rhombohedral magnetic cell with two Ni. BAANDI cannot set up
this state: collinear spin starts from a uniform polarization, and per-atom `magmom` values
only enter as their sum (`spin.initial_moment_seed`), so opposite moments on the two Ni cancel
and no antiferromagnetic start is possible. Site-resolved starting moments are not supported.

The attached `input.toml` is a ferromagnetic NiO run (not the ground state), the closest thing
BAANDI can run. Note also that plain PBE without +U underestimates the NiO gap and moment
(PBE about 1.2-1.4 mu_B for AFM-II vs about 1.7-1.9 mu_B measured).
Assumptions: a = 4.17 Angstrom (experimental), 90 Ry, 8x8x8 mesh, Fermi-Dirac 0.05 eV.
