# dft-response

**Purpose:** Response core (R2 onward of `docs/roadmap/rpa-crpa-plan.md`):
pair densities, chi0(q, i w) by the sum over states (decision D1), head and
wings at q -> 0 with the velocity d H_k / d k including the nonlocal
commutator, the symmetrized dielectric matrix and the macroscopic tensor
eps_M with and without local fields; R3: the ACFDT RPA correlation energy
(Cholesky log det, q -> 0 direction average, frequency integral, cutoff
extrapolation). No I/O, serde, logging or transport.

**Invariants to preserve and test:** pair FFT equals the convolution sum
(umklapp included); chi0(i w) Hermitian negative semidefinite; static
columns equal supercell finite differences of the occupied density
response; high-frequency closure over every empty state; k.p head and wings
equal finite-q extrapolation (nonlocal velocity included); one rank
bit-identical to the threads-only run; frequencies independent of the
thread count; `1 - v^1/2 chi0 v^1/2` Hermitian positive definite (Cholesky
must succeed); ACFDT pipeline equals the plasmon formula; Cholesky log det
equals the eigenvalue path; q = 0 Schur form equals the full determinant;
Lebedev sets exact to their degree. Conventions: module docs of
`src/lib.rs`, `src/acfdt.rs`, ADRs 0054 and 0055.

**Before editing:** read ../../AGENTS.md, ../../ownership.toml (allowed dependencies),
the plan and ADR 0054 in ../../docs/decisions/.
**Verify:** `scripts/check.sh dft-response`, then `scripts/check.sh` for the whole workspace.
Oracles: `cargo test -p dft-response --test oracles -- --nocapture` (debug, under 2 s);
ACFDT analytic oracle: `cargo test -p dft-response --test acfdt -- --nocapture` (under 1 s);
larger free-electron mesh: `cargo test --release -p dft-response --test oracles -- --ignored --nocapture`.
Velocity vs central differences of H_k at fixed Miller set (R2-VEL-CHECK, production
`NonlocalOperator` rows, multi-projector s/p/d/f fixture): `cargo test -p dft-response --test velocity_fd`;
PseudoDojo LiF/AlN: `DFT_NC_DIR=/abs/pseudodojo/ex cargo test --release -p dft-response --test velocity_fd -- --ignored --nocapture`.
Gamma (R2-GAMMA-VEL): `velocity_at_gamma_includes_the_l1_term_at_k_plus_g_zero` (k = 0 and a
tiny k; the l = 1 projector gradient at k + G = 0, `beta_1'(0) Y_1m(e_b)`, must stay: dropping it
fails the FD check). Engine level, complete-basis matrix FD at Gamma:
`DFT_NC_DIR=... cargo test --release -p dft-engine --features strict-oracle --test response_velocity_hf gamma -- --ignored --nocapture`.
Diagnostic switch `BAANDI_RESPONSE_VELOCITY=full|local|sp|no-g0|no-g0-all` (engine; default full).
**Rules:** keep public API changes out of unrelated tickets; every behavior change adds or updates a test with stated tolerance and units; prefer general-purpose crates (ADR 0003); record design decisions in an ADR.

## Layout

- `pair`: one-rank batched stick FFT plans (`DistributedPairFft`) per
  coefficient set; real-space fields as full row-major grids (decouples the
  first-axis choices of orbital and response plans).
- `transitions`: (k, k + q) unit, occupied x block of empty bands; the MPI
  work unit of `dft-engine::response`.
- `chi0`: per-frequency GEMM accumulation `-(Q Q^H)`; frequencies split over
  threads (each frequency sequential); `reduce` = fixed-association tree sum.
- `velocity`: `<u_n| dH/dk |u_m>`; projector gradients from
  `dft_physics::stress::projector_k_gradient`.
- `dielectric`: optical tensors (Schur complement over G != 0) and finite q.
- `frequency`: mapped Gauss-Legendre grid (decision D5), `omega0` rule.
- `acfdt` (R3): `Tr[ln(1 - X) + X]` at finite q (Cholesky; eigenvalue path
  for checks), the q -> 0 direction function by the Schur complement over
  the body, Lebedev 6/14/26/50 and product direction rules, frequency
  integral, `(E_cut^chi)^{-3/2}` least-squares extrapolation.
  `Transitions::block` exposes a formed transition block so one pass over
  the pair densities feeds the accumulators of a whole cutoff series
  (`dft-engine::response::rpa`).
- `subspace` (R4a, ADR 0059): atomic-orbital projection onto a band window,
  Loewdin orthonormalization `U = A (A^H A)^{-1/2}`, per-band subspace weights
  `p_mk`, projected populations, exact Wigner-Seitz supercell lattice points
  and degeneracies for arbitrary skewed cells, real-space hoppings `H(R)` and
  Wannier band interpolation. Internal oracles: `cargo test -p dft-response --test subspace`.
- `wannier` (R4b, ADR 0060): Marzari-Vanderbilt B1 finite-difference neighbor
  shells (`find_bvector_shells`), Bloch overlaps `M_mn^(k,b) = <u_mk | u_{n,k+b}>`,
  Marzari-Vanderbilt spread decomposition (`Omega_I`, `Omega_tilde`, `Omega`,
  centers) and imported Wannier90 gauge projection (`project_with_gauge`).
  Internal oracles: `cargo test -p dft-response --test wannier`.
- `subspace::CorrelatedSubspace` (R4A-PROJECTORS, ADR 0059 amendment A1): the
  validated cRPA handoff for every method (Loewdin gate 1e-12, imported 1e-8,
  weight sum rule, canonical Gamma mesh, wrapped basis vectors); helpers
  `orthonormality_defect`, `subspace_weights`, `embed_gauge`.
- `wfgrid` (R4A-PROJECTORS): Wannier functions on a box of whole BvK cells
  from the window coefficients (one-rank pair FFT plan, Bloch phase of the
  basis vector); supercell norm and `M^0(G = 0)` are exact on the density
  grid. Gauge-invariance oracles (Loewdin covariance, `U -> U Q`, grid
  norm/centers, interpolation): `cargo test -p dft-response --test subspace_gauge -- --nocapture`
  (debug, under 1 s).

- `chi0::Accumulator::add_weighted` (R4B-CRPA, ADR 0062): per-column
  non-negative weights; `add` delegates with a constant weight (R2/R3 bit
  identity, gate). `transitions::Transitions::with_left_bands`: explicit left
  list (`new` delegates).
- `coulomb` (R4B-CRPA): `v`, `v^1/2`, the exact Wigner-Seitz cell of the q
  mesh (vertex enumeration, tetrahedral Duffy cubature), heads `madelung`
  (default, anisotropic Ewald self-image), `mini-bz`, `sphere`, the q = 0
  cell direction average. Oracles: `cargo test -p dft-response --test coulomb -- --nocapture`.
- `crpa` (R4B-CRPA): constraint factors (`weighted`, `band`, `none`) and
  column weights with the constrained-gap guard, `WannierPairs` (`M^q`),
  `contract_finite` / `contract_optical` (one Cholesky per q and frequency),
  Kanamori and Hubbard reductions, Loewner and symmetry diagnostics. Gates:
  `cargo test -p dft-response --test crpa -- --nocapture` (limits, pairing,
  covariance) and `--test crpa_oracles` (R4C level 1: Gaussian lattice,
  single pole; d shell at 2^3); release:
  `cargo test --release -p dft-response --test crpa_oracles -- --ignored --nocapture`
  (Gaussian 10^3, d shell to 8^3; needs `python3`).

Pair fields, products, the scaled GEMM operand and the N_G^2 product are
reused scratch; the velocity matrices and the frequency worker threads are
allocated once per transition unit (never per transition or per G). No speed target applies (decision D10); costs are
measured and ledgered when tuned.
