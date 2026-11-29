# Stage R4 design: localized subspace and cRPA (screened U, U', J for DFT+U)

Status: **design, 2026-11-29** (task R4-DESIGN; no Rust code in this task).
Parent plan: [`rpa-crpa-plan.md`](rpa-crpa-plan.md) sections 2.8 to 2.11 and
stage R4 (decisions D1 to D10 of 2026-11-26, option A each; scope decision
U11 in `AGENTS.md`). Tickets:
[`R4A-PROJECTORS`](../../tickets/R4A-PROJECTORS.md),
[`R4B-CRPA`](../../tickets/R4B-CRPA.md),
[`R4C-ORACLE`](../../tickets/R4C-ORACLE.md).

Label map. The plan of 2026-11-26 numbered projection as R4 and cRPA as R5.
U11 groups "localized-orbital projection and cRPA" as one stage; this
document is that stage. Mapping: R4a/R4b of the plan (atomic projection,
Wannier90 files) are implemented (ADRs 0059 and 0060, Proposed); ticket
R4A-PROJECTORS closes their gaps and produces the cRPA handoff; R4B-CRPA is
the former R5 (with R5b spin as its slice 2); R4C-ORACLE is the validation
of both. R6 (DFT+U consumption, after MF10) is unchanged.

Source policy. Methods are taken from the published papers cited in
section 9. No source code of RESPACK, Wannier90, QE, ABINIT, VASP or any
other code was read for this design; oracle codes run on dev08 as external
programs only (GPL boundary, plan section 5).

## 1. What the code already provides (read 2026-11-29)

| Need of cRPA | Provided by | Notes |
| --- | --- | --- |
| Many empty bands, certified | `refscf::nscf::nscf_bands_with` (ADR 0052): dense, Chebyshev, Davidson; `nscf_bands_v1` checkpoint | every band residual-certified; dense bits rank-independent |
| Pair densities `rho_nm(q+G)` with umklapp | `dft_response::pair::{Plan, PairFft}`, `transitions::Transitions::{add, block}` (ADR 0054 item 2) | left = lowest `occupied` bands at k, right = block of bands at k' with `k + q = k' + G0` |
| chi0 accumulation, all frequencies in one pass | `dft_response::chi0::Accumulator` (`-(Q Q^H)` per frequency, Hermitian NSD by construction) | ONE scalar `scale` per block; sign guard `delta < 0` for every column |
| Optical limit (head, wings) incl. nonlocal velocity | `velocity`, `Transitions` velocity data, `dielectric::optical`, `acfdt::optical_term` | gives the constrained macroscopic tensor for the q = 0 term |
| Coulomb in G space, symmetrized `X = v^1/2 chi0 v^1/2`, Cholesky | `acfdt::finite_q_term`, `dft_numerics::linalg::hermitian_cholesky` | no Coulomb module yet: `v^1/2` is formed inline |
| q mesh, first-zone images, q symmetry | `dft_engine::response::rpa::{gamma_mesh, first_zone_images}`, `reduce_mesh` | E_c(q) reduction is NOT valid for orbital matrix elements (section 5.5) |
| Frequency grid | `frequency::FrequencyGrid` (w = 0 node plus mapped Gauss-Legendre), `auto_omega0` | static U = the w = 0 node |
| MPI level 1 | `Transitions` units dealt round robin, `Accumulator::reduce` by `tree_sum_f64` | np = 1 bit-identical to threads |
| Spin channels | R3: two collinear densities, `chi0 = chi0_up + chi0_dn` with weight `w_k / Omega` (ADR 0055 item 7) | response drivers; subspace driver rejects spin |
| Fractional occupations | `dft_physics::occupations::FermiDirac` (number root), used by the reference SCF | response drivers reject metals (D6) |
| Localized subspace, atomic projection | `dft_response::subspace::{project_k, KProjection}` (Loewdin gauge `U(k)`, `band_weights` = p_mk, `H^(W)(k)`), WS points, `H(R)` (ADR 0059) | window relative to the insulator VBM; spin rejects |
| Wannier90 gauge | `dft_response::wannier::{find_bvector_shells, bloch_overlap, evaluate_spreads, project_with_gauge}`, `.amn/.mmn/.eig/.win` export, `_u.mat`/`_u_dis.mat` import (ADR 0060) | spreads only on the wannier90 path |
| Fingerprints | `projector_fingerprint` in `dft-cli/src/subspace.rs` | no eigenvector check at gauge import |

## 2. What is missing

1. **Subspace gaps (R4A-PROJECTORS)**: spreads and centers of the
   atomic-projection (Loewdin) functions; metallic ground states (window
   relative to the Fermi level, fractional occupations); collinear spin
   (one projection per channel); a typed handoff object that cRPA consumes
   for either method; a consistency check that an imported Wannier90 gauge
   is applied to the same Bloch vectors that produced the `.amn/.mmn`
   (today nothing checks this; a different degenerate-subspace rotation
   silently changes the Wannier functions); real-space Wannier functions on
   a grid (XSF/cube output, norm and independent-path checks); SCDM as an
   optional deterministic alternative to MLWF; external R4 oracle runs on
   dev08 (still pending).
2. **cRPA core (R4B-CRPA)**: per-transition weights in chi0 (constraint and
   occupation factors); transitions with fractional occupations (a metal
   whose partially filled bands are all inside the target space);
   disentangled band set (Miyake et al. 2009); Wannier pair densities
   `M^q_ij(G)` (Bloch pair densities rotated by the gauge); a Coulomb module
   (`v`, `v^1/2`, q = 0 mini-zone integral); screened `W_r = v^1/2 (1 -
   X_r)^-1 v^1/2` contracted with `M` (bare and screened tensors on site and
   at R != 0); Kanamori, Hubbard-average and Slater reductions; spin blocks
   `U^{s s'}`; writers; per-q checkpoint.
3. **Validation (R4C-ORACLE)**: analytic bare-V fixtures, exact limits,
   operator-order inequalities, gauge invariances, and real RESPACK runs.

## 3. Contracts: units, normalization, k and q meshes

Units: Hartree atomic units in every core type; eV and Angstrom only in
writers through `dft_units` (no literals). Lengths Bohr, energies Ha,
`v(p) = 4 pi / |p|^2` (Ha Bohr^3 per cell normalization below).

Meshes (consistent with ADRs 0054, 0055, 0059, 0060):
- One Gamma-centred `N1 x N2 x N3` mesh, N_k points, mesh coordinates in
  [0, 1)^3, basis Bloch vector wrapped to [-1/2, 1/2)^3 (as `nscf`). The
  NSCF runs on the FULL mesh (no wavefunction rotation). Shifted meshes
  reject.
- q runs over the same mesh (N_q = N_k). `k + q = k' + G0` exactly as in
  R2/R3 (`Transitions::new(.., shift = G0)`).
- Response sphere: default q+G mode `{G : |q+G|^2/2 <= E_cut^chi}`
  (`PlaneWaveBasis::at_k`), G mode (`response_sphere = "G"`, first-zone q
  image) selectable for oracle matching (ADR 0055 item 2). `E_cut^chi <= 4
  E_cut`.
- Bare-term sphere: the bare tensor is evaluated in its own sphere
  `E_cut^v` (default the density sphere `4 E_cut`, alias-free) because it
  converges more slowly than the screening correction; the oracle-matched
  mode sets `E_cut^v = E_cut^chi`. Both cutoffs are recorded.

Bloch states: `psi_nk(r) = Omega^-1/2 sum_G c_nk(G) exp(i(k+G).r)`,
`sum |c|^2 = 1` (cell-normalized; norm N_k over the Born-von Karman (BvK)
supercell of N_k cells).

Gauge: for each spin channel s and mesh k, a window `W_s(k)` (band index
list) and a semi-unitary `U_s(k)` (`|W_s(k)| x N_orb`, `U^H U = I` to 1e-12
for Loewdin, 1e-8 for imported gauges). Periodic gauge: `U(k + G0) =
U(k)` (the state at k' + G0 is the state at k' with relabelled rows). Wannier
functions in the BvK supercell:

    w_iR(r) = (1/N_k) sum_k exp(-i k.R) sum_{m in W(k)} U_mi(k) psi_mk(r),
    integral_BvK |w_iR|^2 = 1.

Subspace weights `p_mk = sum_i |U_mi(k)|^2` in [0, 1] (rows of a matrix with
orthonormal columns), zero outside `W(k)`, `sum_m p_mk = N_orb`. They depend
only on the projector `U U^H`, so they are invariant under any k-dependent
unitary rotation `U(k) -> U(k) Q(k)` of the subspace basis.

Occupations: insulators `f in {0, 1}` from the electron count (as R2/R3).
Metals: Fermi-Dirac with the SCF smearing `theta` re-solved for the
electron count on the NSCF mesh (`FermiDirac` number root); `f` is strictly
decreasing in energy, which the time-reversal pairing of section 4.1
requires. Non-monotone schemes (Methfessel-Paxton, cold) reject when they
are added to the engine. Spin factor 2 for one density; per-channel weight
1 for two collinear densities.

## 4. Constrained chi0

### 4.1 General weighted form (imaginary axis)

For a time-reversal-symmetric k set and strictly monotone occupations,

    chi0_GG'(q, i w) = sum_k s_k sum_{(n, m): f_nk > f_m,k+q}
        c_nm(k, q) (f_nk - f_m,k+q) rho_nm(q+G) conj(rho_nm(q+G'))
        2 D / (D^2 + w^2),   D = e_nk - e_m,k+q < 0,

with `s_k = (spin factor) w_k / Omega`, `rho_nm` the existing pair density
(left band n at k, right band m at k + q) and a constraint factor `c_nm` in
[0, 1]. With `f in {0, 1}` and `c = 1` this is the R2/R3 formula bit for bit
(the pairs with `f_nk < f_m,k+q` are the time-reversed partners). The
pairing identity for fractional occupations (sum over ordered pairs with
`f_n > f_m` and the antiresonant term folded in by time reversal) is a
formal item (section 8) and a numerical oracle: a brute-force complex-
frequency sum over all ordered pairs without time-reversal folding on a
synthetic time-reversal-symmetric model with fractional occupations must
equal it to 1e-12 relative.

Because every column weight `c (f_n - f_m) s_k` is non-negative and the
frequency factor negative, `-(Q Q^H)` with `Q = P diag(sqrt(-weight 2D/(D^2 +
w^2)))` keeps chi0_r Hermitian negative semidefinite, and for `0 <= c_r <= 1`

    chi0_full <= chi0_r <= 0   (Loewner order, every q and w),

which gives `v >= W_r >= W_full` (section 6.3).

### 4.2 Constraint schemes (`[crpa] scheme`)

- `band` (Aryasetiawan et al. 2004): `c = 0` if n in W(k) and m in W(k+q),
  else 1. Exact only for an isolated target manifold.
- `weighted` (default, decision D4; Sasioglu, Friedrich, Bluegel 2011):
  `c = 1 - p_nk p_m,k+q`. Equals `band` on isolated manifolds (there `p = 1`
  inside and 0 outside, so the factors are exactly 0 or 1; the test asserts
  equality to 1e-12 relative). Gauge invariant (depends on `U U^H` only).
- `disentangled` (Miyake, Aryasetiawan, Imada 2009), slice 2: inside each
  window build the orthogonal complement of the target space,
  `P_perp(k) = I - U U^H`, diagonalize `P_perp diag(e_W) P_perp` on its
  `|W| - N_orb` dimensional range: "r" states with energies `e~` and band-
  space vectors `V(k)`; the target "d" states are the eigenvectors `U Z` of
  `H^(W)(k)` with their eigenvalues. Window bands are replaced by d plus r
  states (a unitary rotation of the window coefficient columns, so pair
  densities need no new FFT machinery); transitions d -> d are removed
  (`c = 0`), all others kept with `c = 1`. Occupations of the modified set:
  the same Fermi level / electron count, recorded. On isolated manifolds it
  equals `band` (r set empty).

Rule (plan 2.9 kept): every scheme is recorded in `crpa.json`; `weighted`
is the default; `band` is for comparison with published numbers;
`disentangled` is the entangled-metal-friendly option once slice 2 lands.

### 4.3 Metals: the constrained-gap guard

Decision D6 (metals after R5) is narrowed, not reversed: a metallic ground
state is accepted by cRPA only if, after the constraint, no transition with
non-zero weight has a vanishing denominator. Guard: every column with
`c (f_n - f_m) > 1e-12` must have `|D| >= D_min` (default 1e-6 Ha, the
numerical-zero gap of ADR 0054 item 8); otherwise the run rejects and names
the first offending (k, q, n, m). Consequences:
- SrVO3 t2g (isolated manifold crossing E_F) with `band`, `weighted` or
  `disentangled`: accepted (all intra-t2g transitions removed; remaining
  transitions O 2p -> t2g and t2g -> e_g / higher are gapped).
- Entangled metals (Ni, SrVO3 full d with p < 1 at E_F under `weighted`):
  rejected in R4B (residual intraband / Drude weight; this is the known
  weakness of weighted cRPA in metals). They need either `disentangled`
  with gapped r bands or the metallic response stage (Drude head), which
  stays deferred (D6).
- The q = 0 term requires the constrained head; with the guard satisfied it
  is the optical limit of an "insulator" response and the existing velocity
  path applies (intraband terms are exactly the removed ones).

### 4.4 Code changes (R4B)

- `chi0::Accumulator::add_weighted(pairs, delta, weights, slopes)`: per-
  column non-negative weights (replacing the scalar `scale`); columns with
  weight exactly 0 are skipped without the sign check; columns with weight
  > 0 must have `delta < 0`. `add` delegates with constant weights (bits
  unchanged: the existing tests and R2/R3 records must reproduce bit for
  bit; gate).
- `transitions::Transitions`: explicit left band list (bands with `f > 0`)
  instead of "lowest `occupied`"; right blocks over bands with `f < 1`;
  `block` unchanged in layout (`n * count + t`). The driver builds the
  weight vector from occupations and `c`.
- Hot-loop rules (`docs/performance/README.md`): weights and block buffers
  are reused scratch, no allocation per transition.

## 5. Matrix elements

### 5.1 Wannier pair densities

Pair density of the home-cell Wannier functions, Fourier transformed over
the BvK supercell, `n_ij(r) = conj(w_i0(r)) w_j0(r)`,
`M_ij(p) = integral_BvK n_ij(r) exp(-i p.r) dr`. Inserting the Bloch sums
and using `integral_BvK conj(psi_mk) psi_nk' exp(-i(q+G).r) = N_k
rho_mn^k(q+G) delta(k' = k + q)`:

    M^q_ij(G) = (1/N_k) sum_k [ U(k)^H  R^{k,q}(G)  U(k+q) ]_ij,
    R^{k,q}_mn(G) = rho_mn^k(q+G),   m in W(k), n in W(k+q).

This reuses `PairFft` with left = window bands at k and right = window
bands at k' (with the umklapp shift); cost N_q N_k |W|^2 pair FFTs, small
next to chi0. Exact checks: at q = 0, `M_ij(G = 0) = delta_ij` (orthonormal
Wannier functions; defect reported, gate 1e-10); `sum_q`-free real-space
check on the Gaussian fixture (R4C).

### 5.2 Tensor convention

Pair (density) ordering, the ordering of plan 2.10 and of the VASP-wiki
UIJKL files (verified against the public description at ticket time):

    U_{ij,kl}(R) = integral integral conj(w_i0(r)) w_j0(r) W(r, r') conj(w_kR(r')) w_lR(r') dr dr'.

Hubbard-Kanamori: `U = U_{ii,ii}`, `U' = U_{ii,jj}` (i != j), `J = U_{ij,ji}`
(i != j). With `W(r, r') = (1/(N_k Omega)) sum_q sum_GG' exp(i(q+G).r)
W_GG'(q) exp(-i(q+G').r')` and `M_kl^{(R)}(p) = exp(-i p.R) M_kl(p)`:

    U_{ij,kl}(R) = (1/(N_k Omega)) sum_q exp(-i q.R)
                   sum_GG' conj(M^q_ji(G)) W_GG'(q) M^q_kl(G').

(Correction to plan 2.10, which wrote `rho_ij^*`: the conjugated factor
carries the swapped index pair `ji`, because `conj(n_ij) = n_ji`.) Bare
`V_{ij,kl}` is the same with `W -> v`. Each mesh q enters with weight 1/N_q
(full mesh; no q reduction in slice 1, section 5.5).

### 5.3 Contraction (per q, per frequency)

With `S = diag(v^1/2(q+G)) M^q` (N_G x N_orb^2 columns, column `(j, i)` and
`(k, l)` index pairs), `X_r = v^1/2 chi0_r v^1/2` (Hermitized, dropped
defect reported) and `B = 1 - X_r` (Hermitian positive definite for
chi0_r NSD; a failed Cholesky is an error, never clipped):

    V^q = S^H S,     U^q = S^H B^-1 S  (one Cholesky, N_orb^2 right-hand sides).

Write `B^-1 = 1 + X_r B^-1`: `U^q - V^q = S^H X_r B^-1 S` is the screening
correction, evaluated in the response sphere; `V^q` is evaluated in the
bare sphere (section 3). Cost per q and w: Cholesky O(N_G^3 / 3) plus
O(N_G^2 N_orb^2): negligible next to chi0.

### 5.4 The q = 0 term

At q = 0 the G = G' = 0 element diverges. Slice 1 scheme `mini-bz`
(default), consistent with the R3 direction averages:

- head: `M^0_ij(0) = delta_ij` exactly, so only `i = j, k = l` (density-
  density) terms carry the divergence. Its contribution is the mini-zone
  integral of the constrained head,

      (1/(N_q Omega)) (1/V_mini) integral_mini d^3q 4 pi / (q^2 eps_r(q^))
        = (2 / pi) integral (dq^ / 4 pi) r(q^) / eps_r(q^),

  `V_mini = (2 pi)^3 / (N_q Omega)`, `r(q^)` the distance from Gamma to the
  boundary of the Wigner-Seitz cell of the q mesh in direction `q^` (exact
  polyhedral, from the mesh reciprocal vectors), `eps_r(q^)` the constrained
  macroscopic dielectric function with local fields
  (`acfdt::OpticalTerm::macroscopic` on chi0_r at that frequency; 1 for the
  bare tensor). The direction integral uses a product rule fine enough for
  the kinks of `r(q^)` (convergence recorded; independent cubature check in
  R4C);
- wings: odd in `q^` at leading order, dropped (they cancel on an inversion-
  symmetric direction set);
- body (G, G' != 0): the optical-limit body of chi0_r, `M^0` at G != 0.

The O(q) dipole part of `M^0_ij(0)` for i != j and the wing cross terms are
not integrated: an O(1/N_q) error, measured by the k-mesh series (as R3).
Alternative scheme `sphere` (equal-volume sphere, `r = r_s` analytic) is a
diagnostic; on the analytic fixture both converge to the exact value
(R4C gates), on materials their difference is reported, not gated (it is
an O(N_q^-1/3) shape term times a small factor, not a 1 meV quantity; this
replaces the plan-2.3 "two q0 treatments within 1 meV" gate, which cannot be
met at practical meshes).

### 5.5 q symmetry

`E_c(q)` was invariant under the point group; orbital matrix elements are
not (orbitals rotate). Slice 1 evaluates every q of the full mesh. Slice 3
(optional, own ticket): compute chi0_r only on irreducible q and rotate
`W_r(q)` to the star (a permutation of the response sphere with the
nonsymmorphic phases), valid only when the subspace projector is closed
under the operation (checked: `p_m,Sk` equals `p_mk` up to degeneracy
mixing, 1e-10); `M^q` is always computed directly.

### 5.6 Reductions

- Kanamori over the N_orb target functions: U, U', J as in 5.2 (means over
  i, and over i != j).
- Hubbard averages (Vaugier, Jiang, Biermann 2012 definitions):
  `UU = (1/N^2) sum_{ij} U_{ii,jj}`, `JJ = UU - (1/(N(N-1))) sum_{i != j}
  (U_{ii,jj} - U_{ij,ji})`; these are the numbers a DFT+U (Liechtenstein /
  Dudarev) consumer uses; `U_eff = UU - JJ` derived, never the only output.
- Slater (slice 2, full l shells from atomic projection only): F0, F2, F4
  (d) or F0..F6 (f) by least squares of the full tensor against the
  Slater parameterization; real-harmonic Gaunt coefficients computed by
  our own angular quadrature (exactness test), residual reported.
- Spin (slice 2): `U^{s s'}_{ij,kl}` from `M^{q,s}` and `M^{q,s'}`; W_r is
  spin independent (chi0_r = sum over channels). Output blocks up-up,
  up-down, down-down and their averages.
- Frequencies: static (w = 0 node) always; `frequencies = "grid"` adds
  U(i w) on the R2 grid; check `U(i w)` monotone non-decreasing towards V.

## 6. Invariants and exact limits (all become tests; gates in R4C)

1. No screening (chi0_r = 0): `U == V` to roundoff (1e-14 relative).
2. Empty target (all `c = 1`): `U` equals the full-RPA matrix elements
   built from an independent inversion path (`dielectric` eps~^-1 via a
   Hermitian EVD) to 1e-10 relative.
3. Loewner order in pair space (Hermitian N_orb^2 x N_orb^2 matrices at
   R = 0, static): `V - U_r >= 0` and `U_r - U_full >= 0` (smallest
   eigenvalue >= -1e-12 of the largest), from section 4.1.
4. Isolated manifold: `weighted == band == disentangled` to 1e-12 relative.
5. Gauge: `chi0_r` invariant under `U(k) -> U(k) Q(k)` (random unitary
   Q(k)) to 1e-12 relative; `U_{ij,kl}` covariant under a k-independent
   unitary rotation of the orbitals (four-index transform) to 1e-10;
   atomic-projection results invariant under random Bloch phases and
   random rotations inside degenerate band sets (Loewdin is covariant) to
   1e-10.
6. Occupation pairing: weighted fractional-occupation chi0 equals the
   unfolded complex-frequency sum (4.1) to 1e-12.
7. Determinism: np = 1 bit-identical to threads; np = 2/4/8 within 1e-12
   relative; independent of the thread count.
8. Hermiticity of the tensor: `U_{ij,kl} = conj(U_{ji,lk})` and the pair-
   swap symmetry `U_{ij,kl}(R=0) = U_{kl,ij}(R=0)` (W Hermitian, real at
   imaginary frequency) to 1e-12.
9. Regression: R2/R3 records reproduce bit for bit after the accumulator
   change.

## 7. Software layout

| Module | Crate | Content |
| --- | --- | --- |
| `subspace` (extended) | dft-response | `CorrelatedSubspace` handoff: mesh, per-channel windows, gauges `U_s(k)`, weights, orbital labels and centers, caller-supplied fingerprint string; spreads for any gauge (reuse `wannier::evaluate_spreads`) |
| `wfgrid` (new, R4A) | dft-response | Wannier functions on a BvK-supercell grid region (home cell plus margin), norm check |
| `scdm` (new, R4A slice 2) | dft-response | SCDM gauge (isolated and entangled), column-pivoted QR through faer |
| `coulomb` (new, R4B) | dft-response | `v`, `v^1/2`, q-mesh Wigner-Seitz cell `r(q^)`, mini-zone direction integral, `sphere` scheme |
| `crpa` (new, R4B) | dft-response | constraint weights (band, weighted, disentangled), `WannierPairs` (M^q), `contract` (V^q, U^q), q = 0 term, reductions (Kanamori, Hubbard averages, Slater), spin blocks |
| `chi0`, `transitions` (amended) | dft-response | `add_weighted`, explicit band lists |
| `response::subspace`, `response::wannier` (amended) | dft-engine | metals, spin, handoff, gauge-import check |
| `response::crpa` (new) | dft-engine | driver: NSCF full mesh, occupations, subspace, units (q, channel, k, band block) round robin, reduce, contraction, per-q checkpoint `crpa_q_v1` (slice 2) |
| `crpa` (new) | dft-cli | `baandi crpa`, `[task] type = "crpa"`, `[crpa]` table, writers |

Core stays free of I/O, serde and logging (ADR 0017). No new crate
dependencies (faer already provides Hermitian EVD, Cholesky and column-
pivoted QR).

Input (extends plan 3.6):

```toml
[subspace]
method = "atomic-projection"   # atomic-projection | wannier90 | scdm (later)
species = "V"
orbitals = ["t2g"]
window_ha = [-0.12, 0.08]      # relative to the Fermi level (metal) or VBM
k_mesh = [4, 4, 4]
[crpa]
scheme = "weighted"            # weighted | band | disentangled (slice 2)
ecut_chi_ha = 4.0
ecut_bare_ha = "density"       # density | same | value
bands = 200
frequencies = "static"         # static | grid
q0 = "mini-bz"                 # mini-bz | sphere
neighbors = 0                  # R shells beyond on-site (slice 2)
spin = "auto"                  # auto: per channel if the density is collinear
gap_floor_ha = 1e-6
```

Outputs (output-format policy): `crpa.json` (complete record: Ha and eV,
conventions of 5.2, scheme, cutoffs, q0 scheme, frequency, orbital table and
real-harmonic convention, subspace fingerprint, per-q diagnostics, Loewner
and Hermiticity defects); `crpa_U.csv` and `crpa_V.csv` (full tensor, i j k l
R Re Im, Ha and eV); `crpa_kanamori.csv`; `crpa_U_iw.csv` (grid mode);
slice 2: VASP-wiki-documented text layouts (`UIJKL`, `VIJKL`, `UIIJJ`,
`UIJJI`) and a RESPACK-manual-style matrix layout per R, each with an
independent Python reader test from the public description. What a format
cannot carry (spin blocks, units of a foreign layout) is stated in the JSON.

## 8. Formal verification (Lean 4, policy of 2026-11-28)

Candidate theorems (consequential guarantees, not counts), in
`formal/BaandiMath/BaandiMath/Crpa.lean` with a theorem-to-Rust map:

1. Weights: for `U` with orthonormal columns, `0 <= p_m <= 1` and
   `sum_m p_m = N_orb`; hence `0 <= 1 - p_n p_m <= 1`.
2. Projector invariance: `p` depends on `U U^H` only (invariance under
   `U -> U Q`, Q unitary).
3. Isolated manifold: `weighted` factors are exactly the `band` factors.
4. Operator order: `X <= 0` Hermitian implies `(1 - X)^-1 <= 1`; `X_full <=
   X_r <= 0` implies `(1 - X_r)^-1 <= (1 - X_full)^-1`; with congruence by
   `v^1/2 M`, `V >= U_r >= U_full` in pair space.
5. Occupation pairing (4.1): the folded weighted sum equals the full
   ordered-pair sum for a time-reversal-symmetric spectrum and strictly
   monotone occupations (finite-dimensional algebra over reals).

Exact-real versus f64, cutoff truncation and the q = 0 approximation are
bridged by the numerical gates of section 6 and R4C, never by the proofs.

## 9. References (methods only; cited, no code taken)

- F. Aryasetiawan, M. Imada, A. Georges, G. Kotliar, S. Biermann, A. I.
  Lichtenstein, Phys. Rev. B 70, 195104 (2004): constrained RPA.
- F. Aryasetiawan, K. Karlsson, O. Jepsen, U. Schoenberger, Phys. Rev. B 74,
  125106 (2006): cRPA, SrVO3 and Ni (sanity values only).
- T. Miyake, F. Aryasetiawan, M. Imada, Phys. Rev. B 80, 155134 (2009):
  disentanglement for entangled bands in cRPA.
- E. Sasioglu, C. Friedrich, S. Bluegel, Phys. Rev. B 83, 121101(R) (2011):
  projector-weighted cRPA for 3d transition metals.
- L. Vaugier, H. Jiang, S. Biermann, Phys. Rev. B 86, 165105 (2012):
  Hubbard U, J averages and their definitions.
- B. Amadon, T. Applencourt, F. Bruneval, Phys. Rev. B 89, 125110 (2014):
  cRPA implementation, weighted scheme comparison.
- K. Nakamura et al., Comput. Phys. Commun. 261, 107781 (2021): RESPACK
  (MLWF, RPA/cRPA from NC plane-wave input; GPL; QE interface).
- wan2respack, arXiv:2302.13531 (2023): Wannier90 gauge into RESPACK.
- N. Marzari, D. Vanderbilt, Phys. Rev. B 56, 12847 (1997); I. Souza,
  N. Marzari, D. Vanderbilt, Phys. Rev. B 65, 035109 (2001): MLWF and
  disentanglement.
- A. Damle, L. Lin, L. Ying, J. Chem. Theory Comput. 11, 1463 (2015); A.
  Damle, L. Lin, Multiscale Model. Simul. 16, 1392 (2018): SCDM, isolated
  and entangled.
- F. Gygi, A. Baldereschi, Phys. Rev. B 34, 4405 (1986): auxiliary function
  for the Coulomb singularity (background for 5.4).

Citations other than RESPACK (checked 2026-11-29) are from the plan and the
literature; the implementer re-checks page numbers before ADR text cites
them.

## 10. Recommended first implementation slice

**R4A-PROJECTORS slice 1 + R4B-CRPA slice 1, validated by R4C-ORACLE
level 1 (analytic and limits)**, in this order:

1. R4A slice 1 (small): `CorrelatedSubspace` handoff from both methods,
   spreads for Loewdin functions, metals (Fermi-level window, Fermi-Dirac
   occupations) and spin channels in the subspace driver, gauge-import
   `.amn` consistency check, gauge-invariance tests.
2. R4B slice 1: `add_weighted` (R2/R3 bit-identity gate), explicit band
   lists, `coulomb` (mini-zone), `crpa` with `band` and `weighted`, static
   and grid frequencies, on-site R = 0 tensor, Kanamori and Hubbard
   averages, constrained-gap guard, full q mesh, `baandi crpa` with
   `crpa.json` and CSV writers.
3. R4C level 1 on the Mac and dev08 (`gate/<name>` branch): Gaussian-lattice
   bare V and V(R), limits 1 to 9 of section 6; then SrVO3 t2g on dev08
   (BAANDI-only series), then RESPACK (level 2).

Deferred to slice 2: disentangled scheme, spin cRPA (NiO), R != 0, Slater
fit, foreign-format writers, `crpa_q_v1` checkpoint, SCDM. Slice 3: q
symmetry, MPI scaling, Sternheimer-free large cells.

Effort (Codex or Claude subagent, plus orchestrator review): R4A slice 1
2 to 3 days; R4B slice 1 5 to 7 days; R4C level 1 2 days; RESPACK build and
SrVO3 comparison on dev08 1 to 2 days of wall including runs. Slice 2 about
5 days. dev08 cost estimates: section R4 of the plan.
