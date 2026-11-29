TASK_ID: R4C-ORACLE
STATUS: design written 2026-11-29 (task R4-DESIGN).
STATUS UPDATE 2026-11-29: level 1 A, B, D, E, F implemented with R4B slice 1 (`crates/dft-response/tests/{crpa_oracles,coulomb,crpa}.rs`, `crates/dft-engine/tests/response_crpa.rs`, `scripts/oracles/{gto_slater,single_pole_screening}.py`); gate A is met by the `madelung` head and fails by design for `mini-bz` (ADR 0063 item 9; mini-bz numbers reported); neighbour V(R) of A is slice 2 (R != 0); C (hydrogen-like) not done; level 2 pending. Level 1 runs alongside R4B-CRPA slice 1 (tests land with or right after it); level 2 needs R4B slice 1 merged and the RESPACK build on dev08; level 3 needs R4B slice 2.
DESIGN: `docs/roadmap/crpa-r4-design.md` sections 4-6, 8, 10; plan `docs/roadmap/rpa-crpa-plan.md` stage R4 and section 4 common rules.

GOAL: Validate the localized subspace and cRPA with (1) independent analytic and exact-limit oracles that need no external code, and (2) real runs of an independent cRPA code (RESPACK, open source, GPL, run as an external program on dev08 in user space; covered by decision D3 of 2026-11-26, which names RESPACK) under identical conditions, plus published values as sanity bands only. Every external number is recorded with command, code version, input, UPF SHA-256, machine and BAANDI tree under `tests/reference/response/crpa/`.

LEVEL 1: independent internal oracles (no external code)
A. Gaussian-lattice bare V (analytic). Synthetic Bloch states of a lattice of normalized Gaussians `g(r) = (pi s^2)^(-3/4) exp(-r^2/(2 s^2))` at sites tau in a cubic, an fcc and a skewed cell, `s` small enough that the neighbour overlap and the plane-wave tail beyond the cutoff are below 1e-14 (assert both); identity gauge. Exact values: on-site `V = sqrt(2/pi)/s` Ha, neighbour `V(R) = erf(|R|/(sqrt(2) s))/|R|` Ha (two unit Gaussian charges of variance s^2/2 per axis). Run through `WannierPairs` + `contract` with chi0_r = 0 for q meshes 2^3 .. 8^3 (and 10^3 release-only); gate: the mini-bz result at the largest mesh within 1 meV of the exact on-site and nearest-neighbour value, and the error decreasing monotonically over the last three meshes; `sphere` scheme reported.
B. Multi-orbital Gaussian-type d shell (independent code path). Orbitals `r^2 exp(-r^2/(2 s^2)) Y_2m` (real harmonics, ADR 0059 order); Slater integrals F0, F2, F4 from an independent Python script (`scripts/oracles/gto_slater.py`, mpmath radial double integral and own angular algebra, no BAANDI code) ; gate: BAANDI Kanamori U, U', J and the Slater fit within 1 meV of the script at the largest mesh; the script itself is checked against the closed-form Gaussian s-shell value of A to 1e-12.
C. Hydrogen-like sanity (optional, release-only): 1s self-interaction `5Z/8` Ha and 2p `F0 = 93Z/256`, `F2 = 45Z/256` Ha (standard results, re-derived by the same script before use); slow plane-wave convergence of the cusp: gate 1 % after a cutoff series, reported only if the series is linear.
D. Exact limits and invariants (design section 6, all gates there): no screening U == V; empty target equals full RPA through an independent eps~^-1 path; weighted == band == disentangled on isolated manifolds; Loewner order V >= U_r >= U_full; tensor Hermiticity and pair-swap symmetry; gauge covariance and projector invariance; occupation-pairing identity; `M^0(0) = I`; determinism (np 1 bit-identical, 2/3/4 and dev08 2/4/8 within 1e-12 rel.); R2/R3 bit identity after the accumulator change.
E. Screened model with known answer: a synthetic two-band-per-site lattice where the only screening channel is one dispersionless transition (energy Delta, dipole matrix element chosen); W_r static on site compared with the closed-form single-pole RPA expression evaluated by the Python script in the same plane-wave basis (dense matrix inverse in numpy); gate 1e-10 relative. This checks the chi0_r -> W_r -> tensor chain with nonzero screening independently of the BAANDI dielectric module.
F. q = 0 integral: direction integral of `r(q^)` against an independent 3D cubature over the q-mesh Wigner-Seitz cell for cubic, fcc, bcc, hexagonal and skewed meshes: 1e-6 relative.

LEVEL 2: RESPACK, SrVO3 t2g (isolated target, metallic Fermi-Dirac ground state)
Two oracle chains on dev08 (QE 7.6 for the ground state on the oracle side; BAANDI for its own):
- Chain W (primary, identical Wannier gauge procedure): BAANDI `baandi wannier-export` -> Wannier90 3.x -> `baandi crpa` with `[subspace] method = "wannier90"`; oracle: `pw.x` scf/nscf -> `pw2wannier90.x` -> Wannier90 3.x (same `.win` settings) -> wan2respack (arXiv:2302.13531) -> RESPACK chi/W/J steps.
- Chain R (secondary): RESPACK's own Wannier step from the QE run (its interface scripts), against BAANDI with Wannier90; reported, gated only through spreads first.
Mesh series 4x4x4 and 6x6x6 (8x8x8 if cost permits); the q = 0 convention difference is separated as in R3 (difference times N_q trend), BAANDI's own series recorded.

IDENTICAL CONDITIONS (both sides, recorded per case; a run missing any item is not an oracle number):
1. cell and coordinates (same file values, Bohr and Angstrom both stored);
2. UPF file, SHA-256 (V with semicore, Sr, O; NC only, RESPACK requires norm-conserving);
3. exchange-correlation (same LDA or PBE flavour);
4. wavefunction cutoff and, where the oracle allows, the FFT grid;
5. SCF k mesh, Fermi-Dirac smearing with the same width (QE degauss in Ry = 2 x theta Ha), SCF threshold;
6. NSCF on the same Gamma-centred full mesh (`nosym`, `noinv` on the QE side), same band count N_b;
7. Wannier settings: projections (V t2g), windows (dis_win, dis_froz; none for the isolated set), num_iter, convergence; spreads compared before anything else;
8. response cutoff and sphere convention (BAANDI `response_sphere` set to the oracle's convention as read from its manual and confirmed by a numerical check), bare cutoff in `same` mode, frequency omega = 0;
9. constraint: band exclusion of the t2g set (BAANDI `band`; equal to `weighted` here, asserted);
10. q = 0 treatment: each code's own, documented, separated by the mesh series;
11. code versions and binary SHA-256, BAANDI tree hash, commands, machine, ranks (no timing comparison; D10).

PRE-REGISTERED GATES (level 2; plan values kept): Wannier spreads within 1 % per function; hoppings `hr.dat` within 1 meV; bare V (on-site, Kanamori U and J of v) within 1 %; static screened U within 3 %; J within 5 %; at the largest common mesh and with the q = 0 part either matched or shown to fall as 1/N_q. Gates fail -> trace in the order: units (eV/Ry/Ha), Wannier gauge and spreads, band count and response cutoff, sphere convention, q = 0, occupations, exclusion set.

LEVEL 3 (after R4B slice 2): NiO AFM (collinear spin, Ni d in an entangled window with O 2p; rhombohedral AFM-II cell) against RESPACK if its spin support allows (checked from the manual before any run), otherwise BAANDI-only internal gates plus published sanity bands; La2CuO4 one-band (Cu dx2-y2) with `disentangled` against RESPACK chain W; SrVO3 full V d (entangled, `disentangled`). Same gates as level 2 where an oracle exists. Ni (ferromagnetic entangled metal) stays out until the metallic response stage (guard rejects by design).

PUBLISHED VALUES (sanity bands only, never gates; numbers transcribed with table/figure reference at the time of use, none recorded here): SrVO3 t2g (Aryasetiawan et al. PRB 74, 125106 (2006); Vaugier, Jiang, Biermann PRB 86, 165105 (2012); Nakamura et al. CPC 261, 107781 (2021)); Ni (Aryasetiawan et al. 2006; Sasioglu, Friedrich, Bluegel PRB 83, 121101 (2011)); NiO and La2CuO4 (cRPA references located and cited when level 3 starts). Differences in pseudopotential, basis, window and scheme are stated next to every band.

GENERALITY (rule of 2026-11-03): defaults (q0 scheme, direction rule, gap floor, frequency count) are accepted only on the set: Gaussian fixtures (cubic, fcc, skewed), synthetic skewed two-species cell, Si sp3 (entangled insulator, `weighted`), SrVO3 t2g (cubic metal, isolated), wurtzite AlN N p (hexagonal), and in level 3 NiO and La2CuO4.

OWNED_FILES:
- crates/dft-response/tests/crpa_oracles.rs
- crates/dft-engine/tests/response_crpa_oracles.rs
- scripts/oracles/gto_slater.py
- scripts/oracles/single_pole_screening.py
- scripts/tests/test_crpa_oracle_scripts.py
- scripts/make_readme_figures.py (cRPA result type)
- scripts/tests/test_readme_figures.py (if the new type needs it)
- tests/reference/response/crpa/README.md
- tests/reference/response/crpa/dev08-<date>/summary.json (from real runs only)
- tests/reference/response/r4/README.md (cross-link)
- README.md validation block and docs/img/ (generated by the script only)
- docs/roadmap/rpa-crpa-plan.md (R4 status line only)
- artifacts/task_titles.json
- tickets/R4C-ORACLE.md

dev08 REQUESTS (through the master session; start/done/failed/idle signal files on the shared NFS dir): (1) build RESPACK and wan2respack in user space (record version, commit, compiler, SHA-256; no system change); confirm QE 7.6 `pw2wannier90.x` and Wannier90 3.x already present from R4; (2) SrVO3 SCF/NSCF both codes, chains W and R at 4x4x4 and 6x6x6; (3) BAANDI gate branch tests and MPI rank series.

RISKS:
- RESPACK conventions (cutoff definition, sphere, units, q = 0, output layout) are learned from its manual and from numbers only; any mismatch found is recorded in prose in the README (no oracle code in this repository).
- Ground-state offset between QE and BAANDI (small for LDA, recorded) and Fermi-level differences in a metal shift the window; t2g isolation must hold on both sides.
- Spread matching is itself a percent-level source of difference; chain W minimizes it by using one Wannier90 version and identical `.win`.
- Cost: SrVO3 6x6x6 full-mesh cRPA several hours on 8 ranks (no symmetry in slice 1); RESPACK comparable.
- RESPACK spin support for NiO unknown; level 3 may have only internal gates.

EFFORT: level 1 about 2 implementer days (scripts plus tests); level 2 about 1 day of orchestration plus 1 to 2 days of dev08 wall (build, runs, comparison); level 3 about 2 days after R4B slice 2.

RULES:
- Never read RESPACK/Wannier90/QE/ABINIT/VASP source; run them as external programs through files only.
- Never record a number as an oracle value unless it comes from a real run with command, version, input and UPF SHA-256; no UPF committed.
- README numbers only through `scripts/make_readme_figures.py` from stored evidence.
- Leave changes uncommitted; report per `docs/schemas/report.schema.json`.
