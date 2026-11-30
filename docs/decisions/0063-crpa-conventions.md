# ADR 0063: Constrained RPA conventions (R4B-CRPA slice 1)

- Status: **Accepted** 2026-11-29 by the orchestrator on the measured q=0 evidence (Madelung head 1/N_q, mini-bz N_q^(-1/3)); proposed 2026-11-29 ( R4B-CRPA slice 1 and R4C-ORACLE level 1
  implemented, internal gates pass on the Mac; dev08 gate, Lean build and the
  RESPACK comparison (R4C level 2) pending; Accepted after level 2).
- Scope: `dft_response::{chi0, transitions, coulomb, crpa}`,
  `dft_engine::response::crpa`, `baandi crpa` / `[task] type = "crpa"` /
  `[crpa]`.
- Relates to: design [`crpa-r4-design.md`](../roadmap/crpa-r4-design.md)
  (normative formulas), plan [`rpa-crpa-plan.md`](../roadmap/rpa-crpa-plan.md)
  stage R4, ADRs 0054 (response conventions), 0055 (RPA energy, MPI units),
  0059/0060 (subspace handoff), 0017 (writers in the CLI only).
- Sources: methods from the cited papers only (no RESPACK, Wannier90, QE,
  ABINIT or VASP source was read): Aryasetiawan et al. PRB 70, 195104 (2004);
  Sasioglu, Friedrich, Bluegel PRB 83, 121101(R) (2011); Vaugier, Jiang,
  Biermann PRB 86, 165105 (2012); Gygi and Baldereschi PRB 34, 4405 (1986)
  (auxiliary-function idea behind the q = 0 head); Nijboer and de Wette,
  Physica 23, 309 (1957) (simple cubic Wigner constant used as a test value).

## Decision

1. **Weighted chi0.** `chi0::Accumulator::add_weighted(pairs, delta, weights,
   slopes)` adds column j with `weights[j] 2 D_j / (D_j^2 + w^2) rho_j
   rho_j^H` (`-(Q Q^H)` form, Hermitian NSD for non-negative weights).
   Columns of weight exactly 0 are skipped (no sign check); a positive weight
   needs `D < 0`. `add(.., scale, ..)` delegates with the constant weight
   `scale`: R2/R3 bit for bit (gate: the R2 dielectric and R3 rpa CLI runs of
   the synthetic ion produce byte-identical numeric outputs before and after,
   and `constant_weights_are_bit_identical_to_add`).
2. **Transitions.** `Transitions::with_left_bands` takes an explicit left
   list; `new` delegates with `0..occupied` (bits unchanged). The driver uses
   left = bands with `f > 0`, right = bands with `f < 1` (contiguous for the
   non-increasing occupations that the handoff guarantees). Degenerate pairs
   get a zero slope (they carry zero weight).
3. **Column weights** `s_k c_nm (f_n - f_m)` for `f_n > f_m`, zero otherwise,
   `s_k = 2 / (N_k Omega)` (design 4.1); with `c = 1`, `f in {0, 1}` the
   weight is `s_k` bit for bit. Schemes: `weighted` (default, `c = 1 - p_n
   p_m`), `band` (`c = 0` for n in W(k) and m in W(k+q)); `none` exists in
   the core for the full-RPA limit and is not accepted by the CLI.
   Degenerate eigenspaces (found on the Si sp3 smoke, where the per-band
   form broke the tensor Hermiticity `U_ijkl = conj(U_jilk)` at 2.6e-4):
   (a) the weighted scheme uses `p` averaged over each degenerate group
   (consecutive energies closer than `degeneracy_tolerance`, default 1e-6
   Ha, a numerical zero like the gap floor), which makes the factor constant
   on every degenerate block and chi0_r independent of the basis inside
   degenerate sets (test `degenerate_group_mean_makes_weighted_chi0_basis_independent`:
   3.6e-2 per band, 3.2e-16 with group means); (b) the right band list ends
   below the top degenerate group of the solved bands at every k (a set cut
   by the band count would make chi0 basis dependent; its solved members are
   exactly the top group; at least the top band is always excluded, the
   count is recorded; the left list stops at the same band, which drops
   only Fermi-Dirac tails below the handoff's edge fraction 1e-8). With
   both, the Si smoke has Hermiticity and pair-swap defects of 7e-16.
4. **Constrained-gap guard** (design 4.3): a column with `c (f_n - f_m) >
   1e-12` and `|D| < gap_floor` (default 1e-6 Ha) rejects the run naming k,
   k+q, the q index and both bands; with `c (f_n - f_m) <= 1e-12` the column
   is dropped and counted (`dropped`, `dropped_max_factor` in `crpa.json`).
5. **Pair densities** `M^q_ij(G) = (1/N_k) sum_k [U(k)^H R^{k,q}(G)
   U(k+q)]_ij` from the existing pair FFT on the window bands (left at k,
   right at k' with `k + q = k' + G0`), stored as columns `i N + j`.
6. **Tensor ordering** (design 5.2, pair/density ordering): `U_{ij,kl} =
   (1/(N_k Omega)) sum_q sum_GG' conj(M^q_ji(G)) W_GG'(q) M^q_kl(G')`,
   held as the pair matrix `T[(j i), (k l)]`; Kanamori `U = U_{ii,ii}`,
   `U' = U_{ii,jj}`, `J = U_{ij,ji}`; Hubbard averages UU, JJ and `U_eff =
   UU - JJ` (derived only).
7. **Contraction** (design 5.3): `S = v^1/2 M`, `V^q = S^H S` on the bare
   sphere, `U^q = V^q + S_chi^H (B^-1 S_chi - S_chi)` with one Cholesky of `B
   = 1 - X_r` per q and frequency on the response sphere (a failed Cholesky
   is an error). The correction is exactly zero for `X_r = 0`.
8. **Spheres.** Response sphere `|q+G|^2/2 <= E_cut^chi` (q+G mode; G mode
   is not offered in slice 1). Bare sphere `E_cut^v`: default `density` = 4
   E_cut clipped to the largest cutoff whose q+G spheres fit the density
   grid for every q (`(floor((n_i - 1)/2) + 1/2) 2 pi / |a_i|`, recorded),
   `same` = E_cut^chi, or a value.
9. **q = 0 head (deviation from design 5.4, measured).** The design's
   `mini-bz` scheme (WS-cell integral of the head at q = 0, point values of
   `4 pi / |q+G|^2` elsewhere) converges as `N_q^(-1/3)`, not `N_q^-1`: the
   midpoint defects of `1 / q^2` in the cells next to Gamma sum to a lattice
   constant times `Delta q`. Measured on the analytic Gaussian lattice
   (R4C level 1 A, on-site `V = sqrt(2/pi)/s`): mini-bz error -223, -281,
   -217 meV at 8^3 for the cubic, fcc and skewed cells (-179, -225, -173
   meV at 10^3), far outside the 1 meV gate. The default is therefore
   `madelung`: `H(E) = -phi_E`, the self-image potential of a unit charge on
   the Born-von Karman supercell of the q mesh with a neutralizing
   background in a medium of tensor E (Ewald sum with the anisotropic kernel
   `1 / (sqrt(det E) |r|_E)`), which integrates the singular part exactly
   over every cell; the remainder is the O(1/N_q) value of the regular part
   at p = 0. Measured: +0.39, +0.58, +0.33 meV at 8^3 and +0.20, +0.30, +0.17
   meV at 10^3 (ratio 1.95 = (10/8)^3), within the 1 meV gate and
   decreasing monotonically. E = 1 for V; for U the constrained macroscopic
   tensor with local fields `E = 1 - 4 pi L - Q` at the same frequency
   (equals `dielectric::optical` to 1e-12). `mini-bz` (exact polyhedral
   WS cell, tetrahedral Duffy cubature; checked against the direction form
   `(2/pi) <r(q^)/eps(q^)>` to 1.7e-7 relative) and `sphere` stay as
   diagnostics; all three bare heads are recorded in `crpa.json`.
10. **q = 0 body.** `(1 - X)^-1_BB = B^-1 + B^-1 x x^H B^-1 / eps_M(q^)` with
    the second term averaged over the q = 0 cell (`MeshCell::direction_average`);
    the wings (odd in q^) drop; the O(q) dipole part of `M^0_ij(0)` (i != j)
    is not integrated (O(1/N_q), design 5.4).
11. **Frequencies.** `static` = the w = 0 node; `grid` = w = 0 plus the R2
    mapped Gauss-Legendre grid (`omega0` from the spectrum by the R2 rule,
    the lowest direct transition floored at the gap floor). The static entry
    of a grid run is bit-identical to the static run.
12. **Subspace consistency.** The driver re-runs the NSCF with the
    subspace's band count, solver and tolerance and requires the
    eigenvalues to be bit-identical to the subspace's (the gauge must apply
    to the same Bloch vectors); basis Bloch vectors and the canonical mesh
    are checked.
13. **MPI** (as R3): units (q, k) of the pair densities and (q, k, band
    block) of chi0 are dealt round robin with one counter; per q `M` and
    chi0 are reduced by `tree_sum_f64`; the contraction runs replicated.
    np = 1 is bit-identical to the threads-only run (test), np = 2, 3 agree
    to 1e-12 relative (test); dev08 np 2/4/8 pending.
14. **Outputs** (CLI only): `crpa.json` (complete record, Ha with eV next to
    it via `dft_units`), `crpa_U.csv`, `crpa_V.csv` (i j k l R Re Im, Ha and
    eV), `crpa_kanamori.csv`, `crpa_U_iw.csv` (grid), `results.json`; an
    independent Python reader (`scripts/tests/test_crpa_outputs.py`)
    recomputes the averages from the CSV. Foreign layouts (VASP-wiki UIJKL,
    RESPACK-style) are slice 2.

## Slice-1 limits

Spin-unpolarized densities only (collinear `U^{ss'}`: slice 2); on-site R = 0
only; no `disentangled` scheme; no per-q checkpoint (`crpa_q_v1`, slice 2);
the CLI builds the subspace by atomic projection only (the engine accepts any
validated `CorrelatedSubspace`; the Wannier90-import route of the CLI follows
in slice 2); the CLI's reference-SCF context rejects finite-temperature
inputs (`bands.rs`), so Fermi-Dirac metals run through the engine API only
until that context is extended (outside this ticket's files); full q mesh
without symmetry (slice 3).

## Consequences

Every earlier response result is unchanged (bit identity). The madelung
head replaces the design's mini-bz default; design 5.4 and the R4C gate text
should be read with item 9. The SrVO3 t2g series (dev08) needs the
finite-temperature CLI context or an engine-level driver run (provided by the
amendment below).

## Amendment 2026-11-29 (task R4-SLICE1B: CLI Fermi-Dirac and Wannier90 routes)

Status: implemented, Mac gates pass; dev08 full gate pending.

1. **Finite-temperature CLI context.** `Context::load_finite`
   (`crates/dft-cli/src/bands.rs`) admits Fermi-Dirac inputs (unpolarized
   and collinear) for `baandi subspace` and `baandi crpa` only. Its SCF runs
   the reference electronic policy of `baandi run` (`FermiDirac` or
   `SpinFermiDirac`, the same band cap and automatic band growth). bands,
   DOS, NSCF, dielectric, rpa and wannier-export keep `Context::load` and
   reject Fermi-Dirac inputs (decision D6 for the response drivers). The
   subspace re-solves one Fermi level on its mesh (ADR 0059 amendment), so a
   fixed-moment collinear FD input (one chemical potential per channel)
   rejects; crpa keeps the slice-1 spin rejection. The smearing is recorded in
   `crpa.json` (`settings.occupations`, `summary.fermi_level_ha`,
   `summary.fermi_edge_fraction`); these keys exist only on FD runs.
2. **Odd electron counts.** The fixed-density NSCF start
   (`refstart::start_kpoints_from_density`) no longer rejects an odd electron
   count with one density (SrVO3 with semicore has 41); its start-band
   minimum uses ceil(N/2) + 4 (N/2 + 4 unchanged for even N). The insulating
   consumers keep their own odd-count rejections.
3. **Wannier90 route.** `[subspace] method = "wannier90"` in a crpa input
   imports `<seedname>_u.mat` / `_u_dis.mat` with the export's gauge-import
   check (ADR 0060 amendment, item 5), builds the imported
   `CorrelatedSubspace` (window = all exported bands) and runs `crpa_with` on
   it; the band count is the gauge's row count (a differing `crpa.bands` /
   `subspace.bands` rejects). Fixed (insulator) occupations only: the import
   builds integer occupations, so an FD input rejects on this route.
   `crpa.json` adds `subspace_method` and `gauge_import_check`.
4. **Loewdin gauge export.** `[subspace] write_gauge = true`
   (atomic-projection, unpolarized) writes `subspace_u.mat` (identity) and
   `subspace_u_dis.mat` (U(k) on all solved bands, zero outside the window,
   17 significant digits) in the Wannier90 layout read back by item 3.
   Gate: Loewdin route and imported route give the same tensors (test
   `crpa_slice1b::wannier90_route_equals_loewdin_crpa`: max relative
   difference 0 on the synthetic fixture, gate 1e-12).
5. **Identity.** Fixed-occupation outputs of subspace (atomic, window,
   collinear, wannier90 import), crpa, wannier-export and dielectric are
   byte-identical to d300f7ed on the synthetic fixture (42 files; only
   `progress.jsonl` time stamps, the log's output path and, from item 6,
   the crpa `ecut_bare_ha` record and `crpa_fingerprint` differ).
6. **Default bare-sphere clip margin.** The clip of the default bare cutoff
   to the density grid used a relative margin of 1e-12, equal to the
   basis cutoff tolerance; on a cubic cell with an even grid and q_i = -1/2
   (first SrVO3 smoke, 2x2x2) a vector exactly on the box edge was admitted
   and the run stopped with "the bare sphere does not fit the density
   grid" (with the 1e-12 margin the two tolerances cancel: the sphere admits
   `|q+G|^2/2 <= safe (1 - 1e-12)(1 + 1e-12)`). The margin is now 1e-9. Where
   the clip is active the recorded `settings.ecut_bare_ha` moves by 1e-9
   relative (and with it `crpa_fingerprint`); on the synthetic R4B fixture
   (clip active, 13.0032198518 -> 13.0032198388 Ha) every tensor, CSV and
   other record entry stays bit-identical.
7. **Occupation floor of the left band list (FD).** Without a floor the
   left list of the FD chi0 is every band with `f > 0`; Fermi-Dirac tails
   underflow to zero only about 745 theta above E_F, so nearly every solved
   band was a left band (chi0 about `bands / N_occ` times the insulator
   count of pair densities). Left bands are now the bands with occupation
   fraction `f > f_floor`, `CrpaOptions::occupation_floor`, default
   `OCCUPATION_FLOOR = 1e-12` of the channel maximum occupation (a
   numerical zero equal to the guard factor below which columns were
   already dropped, design 4.3; not a system-tuned value); `[crpa]
   occupation_floor` overrides it, `0` restores the exhaustive list. Each
   neglected column weight `c (f_n - f_m)` is at most `f_n <= f_floor`;
   `crpa.json` `summary.occupation_floor` records the floor, the dropped
   left bands summed over k and the bound `max_(k,q) (sum of dropped f_n at
   k) x (max right-band count)` on the neglected weight sum (fractions,
   without `s_k`). Fixed occupations (f in {0, 1}): the floor cannot act,
   the left list and all bits are unchanged, and nothing is recorded (also
   not in the settings/fingerprint). Gate (`crpa_slice1b`, FD metal,
   theta 0.01 Ha): 80 left bands dropped over k, kept transitions 3811 ->
   651, neglected-weight bound 1.1e-14, U and V floor vs exhaustive 3.6e-16
   relative (gate 1e-10).

## Amendment 2026-11-29 (task CRPA-MPI-FIX: windows must hold whole degenerate groups)

Item 3 made chi0_r basis independent inside degenerate sets but not the
gauge: a band window holding only part of a degenerate group (Si sp3 smoke,
`band_range = [1, 12]`, splits the band 12/13 pair at Gamma and six other
of 27 k points) gives a Loewdin gauge, Wannier functions and tensors that
depend on the eigensolver's basis inside the group. That basis changes by
O(1) under roundoff changes of H, and the SCF density differs by roundoff
between MPI rank counts, so dev08 np = 2, 3, 4, 8 differed from np = 1 by
~1e-3 relative (bare UU 8.029793 eV at np = 1; 8.032063, 8.029419, 8.031240,
8.030021), deterministically per rank count. Simulated ranks on a fixed
density reproduce the Hamiltonian bits and could not show it.

Rule (`dft_response::crpa::degenerate_window_cut`, grouping of item 3,
tolerance `DEGENERACY_TOLERANCE` = 1e-6 Ha): `subspace` rejects a window
that splits a degenerate group of the solved bands; `crpa` rejects any
group that carries gauge weight (a nonzero gauge row) and is either split
by the window or contains the highest solved band (a group may continue
above it; raise the bands). Bands with an exactly zero gauge row (an
embedded imported gauge outside its own window) do not count. Whole groups
are rotation covariant (ADR 0059 A7), so accepted windows are roundoff
stable: engine test `degenerate_window_cut_rejected_and_rank_counts_agree`
(two-atom cubic fixture with paired bands: cut windows were 9.9e-4 / 2.1e-4
relative in V under 1e-15 / 1e-14 density changes and are now rejected;
whole-group window 1.7e-16 / 1.0e-15; full subspace + crpa pipeline on
simulated np = 2, 3, 4 within 2e-16). The smoke input now uses
`band_range = [1, 11]`.

Not covered: `baandi wannier-export` and the Wannier90 import tie the gauge
to the exported Bloch vectors (the import recomputes `A(k)` and refuses a
relative difference above 1e-10, `GAUGE_IMPORT_TOLERANCE`); an export and an
import whose degenerate eigenvectors differ (e.g. different rank counts) are
refused by that check, not made consistent. `rpa` with an explicit `bands` that cuts a degenerate
group at the top keeps that group's empty states in chi0 (high-energy
states; small effect, recorded, unchanged here).

## Amendment 2026-11-30 (task CRPA-FD-GUARD: degenerate limit of the transition weights, rank-independent classification)

dev08 (SrVO3 t2g quick: 60 Ry, 60 bands, FD 0.0025 Ha, 4x4x4) found two
defects on Fermi-Dirac inputs:

1. The constrained-gap guard rejected "transition k 0 -> k+q 0 (q 0), bands
   24 -> 25, c (f_n - f_m) = 1.36e-12, D = -1.29e-7 Ha": an empty
   near-degenerate pair (split inside the 1e-6 Ha degeneracy tolerance)
   outside the target whose FD tails differ. The same happens across k (a
   reduced Mac run, 40 Ry, 3x3x3: "k 18 -> k+q 1 (q index 10), bands
   24 -> 24, c (f_n - f_m) = 1.69e-10, D = -2.86e-7 Ha", band 24 at two
   symmetry-equivalent k whose energies the SCF reproduces only to its own
   noise). Decision (coordinator, 2026-11-30): occupations are used as
   delivered (never averaged: near E_F a 1e-6 Ha chain would move f by up to
   ~1e-6 / (4 theta), 1e-4 at theta = 0.0025 Ha). For a pair with
   `|D| = |e_n - e_m| <` the degeneracy tolerance (1e-6 Ha) the difference
   quotient is replaced by its analytic limit
   `(f_n - f_m) / D -> df/de = -f (1 - f) / theta`, `f = (f_n + f_m) / 2`,
   with f the occupation fraction of the channel maximum (in [0, 1], no
   spin factor; the spin factor 2 is in `s_k = 2 / (N_k Omega)`) of
   `f(e) = 1 / (1 + exp((e - mu) / theta))`; the mean of the two delivered
   fractions is f at the mean energy to O(D^2). The column then contributes
   `2 s_k c df/de D^2 / (D^2 + w^2)` (accumulator weight
   `s_k c f (1 - f) / theta x |D'|` at the effective energy
   `D' = -max(|D|, 1e-12 Ha)`: exactly `2 s_k c df/de` at w = 0, zero to
   `(1e-12 / w)^2` at w > 0 for D = 0). Each unordered near-degenerate pair
   counts once, in the orientation `e_n < e_m` (ties: smaller (k index, band
   index) on the left), independent of the noise in f. Its q -> 0 slope is
   set to zero (the intraband head of a metal is not part of slice 1).
   `CrpaOptions::fermi_dirac_theta_hartree` carries theta (the CLI passes
   the input's Fermi-Dirac width); a near-degenerate pair with fractional
   occupations and no width rejects. Guard: a weighted column whose two
   states both carry target weight (`p_n p_m > CONSTRAINT_ZERO`, `c > 0`)
   with `|D|` below the gap floor and a factor above `GUARD_FACTOR` (limit
   form: `c f (1 - f)`) rejects as an entangled target; pairs with a state
   outside the target (`1 - p_n p_m = 1`) or a zero constraint are never
   rejected for a small D; an occupied state above an emptier one by at
   least the floor still rejects. Fixed occupations: every near-degenerate
   pair has `f_n = f_m` in {0, 1}, `f (1 - f) = 0`, nothing changes (Si sp3
   smoke bit-identical, 0 limit columns). `summary.transitions` gains
   `degenerate_limit` (kept columns in the limit form; per q
   `transitions_degenerate_limit`). The smooth switch: limit vs explicit FD
   quotient at |D| = 0.99e-6 and 1.01e-6, theta 0.0025 Ha: 3.3e-9 to 1.4e-8
   relative per column at w = 0, 0.01, 0.2 Ha (bound (D/theta)^2 = 1.6e-7).
   Not smooth: the q -> 0 head of a same-k pair just above the tolerance
   keeps its slope `p_nm / D` (as before this amendment), while a limit
   column has none; that head term grows like `f' |p|^2 / D^2` (the Drude
   singularity of a metal) and has no continuous limit, so the body is
   smooth across the switch and the head of near-degenerate fractional
   same-k pairs is not (open: slice 2 metallic head). A probe that displaced
   one atom of the paired fixture by 1e-4 (splitting same-k pairs to
   ~1e-5 Ha) made the optical tensor so anisotropic that the Madelung head
   sum did not finish in minutes (loop bounds scale with the eigenvalue
   ratio of eps_M); the old code keeps the same columns. The right
   (empty-side) list uses the mirror of the occupation floor,
   `1 - f > floor` (floor 0: `f < 1` as before), so a full band whose f
   differs from 1 by roundoff is never a right band; its neglected weight
   enters `floor_neglected_weight_bound`.
2. Transition counts depended on the rank count (kept/removed 55243/161 at
   np = 1, 55302/102 at np = 4, total 55404; per-q kept up to 8 apart; a few
   constrained head entries differed). On an isolated target `p = 1` only up
   to roundoff, so `1 - p_n p_m` fell on either side of 0 with the
   roundoff-level density differences between rank counts. The weighted
   factor is now an exact zero at or below `CONSTRAINT_ZERO` = 1e-12 (the
   numerical zero of the Loewdin gate and of `GUARD_FACTOR`). Effect on fixed
   occupations: the Si sp3 smoke (window bands 1-11) has 311 columns with
   `0 < c <= 1e-13` (bands in the orbital span to roundoff; none in
   (1e-13, 1e-12]) that were kept with weights ~1e-14 and are now removed
   (kept/removed 55310/94 -> 54999/405); V is bit-identical, static UU moves
   from 3.8294379867362043 to 3.8294379867362074 eV (8e-16 relative). With
   `CONSTRAINT_ZERO` = 0 every bit of the smoke is unchanged.

Gates: dft-response `crpa::degenerate_limit_is_smooth_and_guarded` (switch
smoothness, one count per unordered pair, D = 0 gives exactly `2 df/de` at
w = 0, guard on both-target pairs only, missing width rejects); engine
`response_crpa`: `degenerate_group_occupations_pass_the_guard` (paired
fixture, FD tails split by 1e-4 inside degenerate pairs and across
symmetry-equivalent k; old code: "constrained-gap guard: transition k 0 ->
k+q 0 (q index 0), bands 4 -> 5, c (f_n - f_m) = 8.321e-8, D = -5.940e-15
Ha"; now accepted, V bit-identical to the unsplit run, U within 2.1e-8),
`metal_fixture_guard_and_band_check` (a forced floor rejects an entangled
sp3 FD target, accepts the isolated s target) and
`transition_classification_is_rank_count_independent` (isolated s target
crossing E_F, density x (1 + eps sin) with eps 1e-15 to 3e-14 and simulated
np 1-4; old code 3809/19, 3812/16, 3814/14, 3806/22, 3818/10, total 3828;
now 3800/28 everywhere, tensors within 1e-12). The gate `crpa_slice1b`
floor record moves from 3811 -> 651 kept (exhaustive -> floor) to
3800 -> 640.

## Amendment 2026-11-30 (C1: bounded Madelung search)

Status: implemented; Mac crate and dev08 full gates pass; review pending.

The owner-directed C1 handoff permits a hard-cap fallback for
I-MADELUNG-ANISO-HANG. Before either Ewald sum, count both full integer
search boxes, including the origins: `prod_j (2 gb_j + 1) + prod_j
(2 rb_j + 1)`. Reject more than 1,000,000 candidates with a numerical
error naming `lambda_max/lambda_min` and both sets of bounds. Check bounds
for finiteness and representability before converting to integers, and
use checked multiplication for candidate counts. The cap is a resource
budget, independent of material, not a dielectric or accuracy threshold.
It also protects extreme explicit eta choices and cell aspect ratios.

Accepted calls retain the existing eta, bounds, cutoffs, traversal order
and arithmetic. Rejected calls return no truncated value and do not switch
q=0 schemes. This is the minimum guard option, not an anisotropy-independent
Ewald evaluator: the ratio 1e3/1e4 tests check prompt rejection, not agreement
of an evaluated high-anisotropy potential with a brute-force reference.
Existing cubic, fcc, bcc, hexagonal and skew-cell oracles remain required.
No physical identity or variational formulation changes; no new Lean
mathematical claim is made.

Verification (2026-11-30, uncommitted C1 snapshot based on `a43d36eb`):
`scripts/check.sh dft-response` exits 0 on the Mac and dev08 (49 passed,
0 failed, 5 ignored). On dev08, `scripts/check.sh` exits 0 (152 binaries,
1217 passed, 0 failed, 249 ignored); build, fmt, clippy, production-check
and production-clippy also pass. Rust is 1.99.1. The diagonal/rotated
1e3/1e4 ratio guard checks finish in at most 0.000116 s on dev08 (single
observations, not performance adoption evidence). A Mac comparison against
the original `a43d36eb` implementation covers five lattices, three dielectric
tensors and default/four explicit eta choices: all 75 values are
bit-identical, maximum difference 0 Ha. Logs and source provenance are in
`/scr/mino/rustdft/codex-c1-a43d36eb-20261130/`; source archive SHA-256:
`0e770e8365e806851f598450f805fad5ec20783c820bd5e488122fa645cf503e`.
