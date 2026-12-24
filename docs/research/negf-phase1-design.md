# NEGF Phase 1: two-terminal coherent transmission for a fixed tight-binding Hamiltonian

Status: design note for issue #222 Phase 1, written before the solver was run against any oracle. Frozen items are marked **frozen**; changing one after results are seen requires a dated amendment below with the reason and before/after numbers.

## Scope

Spinless (or any fixed basis), orthonormal, nearest-neighbour principal-layer tight-binding model. One central device block and two semi-infinite periodic leads. Zero bias, coherent, energy-resolved transmission T(E). Out of scope: finite bias, Poisson or DFT self-consistency, non-orthogonal or Wannier inputs, inelastic scattering, KKR transport. No DFT, Wannier, MPI or shared compute is needed to run anything in this phase. The Rust solver has no runtime dependency on Kwant; Kwant is an external oracle only (scripts/negf).

## Model and conventions (**frozen**)

Index cells along the transport direction: left-lead cells n = ..., -2, -1; device D; right-lead cells n = 1, 2, .... All blocks are complex matrices in one energy unit chosen by the caller (the unit label is carried through and written out; the solver itself is unit-agnostic). T is dimensionless.

| block | shape | meaning |
|---|---|---|
| H_D | N_D x N_D, Hermitian | device Hamiltonian |
| H_L00 | n_L x n_L, Hermitian | on-site block of every left-lead cell |
| H_L01 | n_L x n_L | <n|H|n+1> between consecutive left-lead cells (n+1 is closer to the device) |
| V_LD | n_L x N_D | <-1|H|D>, left surface cell to device |
| H_R00 | n_R x n_R, Hermitian | on-site block of every right-lead cell |
| H_R01 | n_R x n_R | <n|H|n+1> between consecutive right-lead cells (n+1 is farther from the device) |
| V_DR | N_D x n_R | <D|H|1>, device to right surface cell |

All other couplings are zero. Hermiticity of the full operator follows from these blocks.

Complex energy z = E + i eta with eta > 0 (retarded). Surface Green functions of the semi-infinite leads:

- left: g_L = (z - H_L00 - H_L01^dagger g_L H_L01)^-1, the surface cell -1 couples to cell -2 by <-1|H|-2> = H_L01^dagger;
- right: g_R = (z - H_R00 - H_R01 g_R H_R01^dagger)^-1.

Self-energies on the device: Sigma_L = V_LD^dagger g_L V_LD, Sigma_R = V_DR g_R V_DR^dagger. Broadenings Gamma_X = i (Sigma_X - Sigma_X^dagger), which are positive semidefinite for retarded Sigma. Device Green function G = (z - H_D - Sigma_L - Sigma_R)^-1. Caroli transmission T(E) = Tr[Gamma_L G Gamma_R G^dagger].

## Algorithms (**frozen** for Phase 1)

- Surface Green functions: Lopez Sancho, Lopez Sancho and Rubio decimation (J. Phys. F 15, 851 (1985)), written from the published recursion. Convergence when the Frobenius norms of both effective hoppings fall below `decimation_tol` times the norm of the bare hopping. Failure to converge within `max_decimation_steps` is an error, never a value.
- Dense LU solves (faer) for g, G. After every solve the residual ||A X - I||_F / sqrt(n) is checked against `solve_residual_tol`; a larger residual or any non-finite entry is an error.
- Open-channel count N_X(E) for each lead, computed independently of the Green functions (method changed by amendment 3): right-moving propagating Bloch modes from the lead's quadratic eigenproblem, with velocities diagonalised within each degenerate group. Used for the conservation checks only.

## Default settings (**frozen** until an amendment)

eta = 1e-9 (energy unit of the input), decimation_tol = 1e-13, max_decimation_steps = 200, solve_residual_tol = 1e-9, Hermiticity tolerance 1e-12 (relative Frobenius norm). Inputs are rejected with a typed error if shapes disagree, blocks are non-finite, on-site blocks are not Hermitian within tolerance, eta <= 0 or non-finite, or the energy grid is empty or non-finite.

## Verification plan (**frozen** before solver results were inspected)

Analytic oracles (gate tolerance in parentheses, in-band energies at least 0.05 |t| from a band edge):

1. Matched uniform 1D chain, hopping t: T = 1 inside |E| < 2|t| (|T - 1| <= 1e-6); outside the band T -> 0 as eta -> 0 (T <= 1e-6 at eta = 1e-9 for |E| >= 2|t| + 0.05).
2. Disconnected device (V_LD = 0 or V_DR = 0): T = 0 exactly within 1e-14.
3. One-site on-site shift U in a matched chain: T(E) = (4t^2 - E^2)/(U^2 + 4t^2 - E^2) inside the band (|Delta T| <= 1e-6). At t = 1, U = 2: T(0) = 1/2, T(+-1) = 3/7.

Internal relations (every fixture):

4. 0 <= T <= min(N_L, N_R) + 1e-9; T_LR = T_RL within 1e-9 (computed by swapping the roles of the leads); Gamma_L, Gamma_R positive semidefinite (minimum eigenvalue >= -1e-10 max |eigenvalue|); Im Tr g_X <= 0.
5. Current conservation inside the device in the lossless limit: Tr[Gamma_L A] = Tr[Gamma_L G (Gamma_L + Gamma_R) G^dagger] with A = i (G - G^dagger), relative difference <= 1e-6 at eta = 1e-9.
6. Fail-closed: deliberate decimation non-convergence (max steps 2), non-Hermitian H00, eta <= 0, NaN input and mismatched shapes each return the documented error.

Independent oracle (Kwant, external, script `scripts/negf/kwant_oracle.py`):

7. Identical Hamiltonian blocks are built in Kwant; transmission from `kwant.smatrix` on an energy grid. Fixtures: (a) the single-impurity chain, (b) an asymmetric two-channel ladder device with different left and right leads and complex (Peierls-phase) hoppings, so that left/right swaps and missing complex conjugation cannot pass. Gate: worst absolute |T_native - T_kwant| over in-band points <= 1e-6; band-edge points (within 0.05 of an edge) and eta-sensitivity are reported separately and are not gates. Kwant reflection R_LL is also stored, and N_L - R_LL is compared with T_native (same gate).
8. Holdout: the energies with index = 3 mod 7 on each fixture grid and the coupling set of fixture (b) with a second Peierls phase are not used during development; they are evaluated once at the end and reported as-is.

## Amendments

### 1 (2026-12-10, during development, before any Kwant comparison): surface Green function method

Observation: with eta = 1e-9 the decimation of a uniform 1D chain (t = -1) returned g(E = 0) = -0.0784i instead of -0.9999999995i, after 33 steps with the hopping-norm criterion satisfied (remaining ratio 4e-23). At E = 1 it was correct to 1e-15, and at eta = 1e-6 the E = 0 error was 3.6e-5. The convergence criterion alone does not detect the loss of precision at the band centre.

Change: (a) every surface Green function must satisfy its own Dyson equation, ||(z - h00 - t g t^H) g - I||_F / sqrt(n) <= 1e-8 (new setting `dyson_tol`), otherwise a typed error; (b) the default method is the Bloch-mode solution (companion eigenproblem of the lead, n modes with |lambda| < 1 selected, g = (z - h00 - t F)^-1), which reproduces the closed form at E = 0 to 5e-16; decimation is kept as a selectable method and as an internal cross-check, and is used automatically only when the outward hopping is singular. The band-centre case is a regression test: decimation must fail closed there, and both methods must agree to 1e-8 at generic energies. No gate tolerance was changed.

### 3 (2026-12-10, after review of PR #223): open-channel count and input validation

Review finding: the original count (drops of the number of eigenvalues below E on a k grid) cancels two crossings that coincide in k with opposite slopes. Reviewer fixture: two-orbital leads with zero on-site blocks and H01 = exp(0.123i) diag(1, -0.7) for leads and contacts, one zero device cell; at E = 0 each lead has 2 right-moving channels and T = 1.99999999757 (eta = 1e-9), while the old count gave 0 at any k mesh. New method: the generalized eigenproblem A v = l B v with A = [[0, I], [-H01^H, E - H00]], B = [[I, 0], [0, H01]] (no inverse of H01), modes with abs(l) = 1 within 1e-6, numerically degenerate l grouped (1e-7), velocity form V = i (l U^H H01 U - conj(l) U^H H01^H U) diagonalised in an orthonormalised basis of each group, right-moving if v > 1e-6 abs(H01)_F (exact band-edge pairs, whose splitting is of order sqrt(machine epsilon), count as closed), and an error if right- and left-moving counts differ. The reviewer fixture is now a regression test (2 channels each side, abs(T - 1.99999999757) <= 1e-6). Second finding: `transmission_at` now validates its input like the grid entry point; direct-call regressions for shape and Hermiticity added. All earlier gates rerun unchanged: analytic, Kwant (development and holdout, channel counts identical) and TBtrans pass with the same worst errors.

### 4 (2026-12-10, second review of PR #223): slow propagating modes

Review finding: the global velocity cutoff 1e-6 abs(H01)_F of amendment 3 dropped slow but resolvable modes in both directions, so the left/right balance check could not catch the undercount. Reviewer fixture: two uncoupled matched chains, zero on-site blocks, H01 = V_LD = V_DR = diag(1, 1e-8), E = 0, eta = 1e-12; expected N_L = N_R = 2, observed 1 with T = 1.99990 > min(N_L, N_R). Change: each mode's velocity is compared with its own hopping scale, ratio = abs(v) / (2 abs(H01 u)) for normalised u; open if ratio >= 1e-4, closed if <= 1e-6 (an exact band-edge pair has a ratio of order sqrt(machine epsilon)), and a typed error in between instead of a silent count. Regressions: the reviewer fixture (2 channels each side, T <= 2) and an exact band-edge control (0 channels at E = +-2 abs(t), 1 at 1.999). Earlier analytic, Kwant and TBtrans gates rerun unchanged.

### 5 (2026-12-10, third review of PR #223): closure needs band-edge evidence

Review finding: amendment 4 compared a mode's velocity with its own hopping norm abs(H01 u); with off-diagonal hopping a band can be narrow while abs(H01 u) is large, so mid-band modes were called closed. Reviewer fixture: H01 = V_LD = V_DR = [[0, 1], [d, 0]], d = 5e-7, E = sqrt(1 + d^2), eta = 5e-11, decimation; expected N_L = N_R = 2, observed 0 with T = 1.9998. Change: a velocity above 1e-10 abs(H01)_F is counted by its sign however narrow the band; closure is allowed only for a numerically defective degenerate group (the Jordan pair of an exact band edge: nearly parallel eigenvectors, so the orthonormalised group loses rank), where velocities up to 1e-6 abs(H01)_F are the edge splitting; a zero velocity in a full-rank group is a typed error. New regressions: the reviewer fixture (N = 2, T <= 2) and a channel-count gate on 24 random complex leads (1-4 orbitals, singular, narrow and off-diagonal hoppings) at 1462 generic energies against a dense band-structure count (upward crossings of each sorted band, 200001 k points): 0 mismatches. The same file stores Kwant's counts, which disagree with the band count at 25 points (undercounts or failures on near-singular off-diagonal leads); Kwant counts are therefore reported, not gated, for these leads.

### 6 (2026-12-10, fourth review of PR #223): per-subspace edge identification

Review finding: amendment 5 applied the larger edge threshold to every direction of a rank-deficient group, so a band-edge pair masked a separate slow open mode at the same Bloch factor. Reviewer fixture: H00 = diag(-2, 2, 0), H01 = diag(1, 1, 1e-8 i), E = 0; expected 1 right-moving mode, observed 0. The pencil's eigenvectors were also found to be non-finite for this nearly singular H01, so they are no longer used. Change: eigenvalues of the pencil only (generalized problem, no inverse of H01); for each group of Bloch factors (tolerance 1e-6) the mode subspace is the null space of Q(l) = H01 l^2 - (E - H00) l + H01^H, computed by SVD after scaling each direction by the stacked term matrix [H01; E - H00; H01^H] (so a weak band is judged against its own magnitude, without squaring it below rounding); relative null tolerance 1e-6; if more directions than the algebraic multiplicity fall below it (a nearby band edge is quadratic in the distance), the m smallest are kept only with a gap of 10^3 to the rest, otherwise a typed error. The number of Jordan pairs, m - g, must equal the number of zero-velocity directions (velocity floor 1e-10 abs(H01)_F) in the orthonormalised null space (thin SVD), otherwise a typed error; every other direction is counted by its velocity sign. A lead orbital with zero hopping at its on-site energy is a typed error. Regressions: the reviewer fixture, and a mixed-degeneracy stress test of 300 rotated decoupled-chain leads (2 to 5 orbitals) that combine exact band edges on both sides, normal open bands, slow open bands down to abs(t) = 1e-8 and closed bands, with the exact count known analytically: 0 mismatches (3000 cases also run once during development, 0 mismatches). The random-lead band-structure gate (1462 points), the analytic tests and the Kwant/TBtrans gates rerun unchanged.

### 7 (2026-12-10, after an adversarial review by gpt-6-astra of 0a45671a, not pushed): the channel count is certified or unresolved

Review result: three concrete leads on which 0a45671a returned a wrong count, all reproduced here: a scalar chain at E = 2 - 2^-44 (truth 1, returned 0: two distinct roots merged into a fictitious band edge), a 5e-7 avoided-crossing gap (truth 0, returned 2: evanescent roots 2.5e-7 from the unit circle taken as propagating), and separated evanescent roots sharing an approximate null direction (truth 0, returned 2). The underlying limit: in double precision a band-edge double root, two distinct modes a few ulp inside an edge, and an evanescent pair hugging the circle cannot be told apart, so any rule that always returns a number will be wrong somewhere. Change of contract: the open-channel count is a diagnostic. `open_channels` returns a count only when it is certified and a typed error otherwise; `TransmissionPoint::open_channels_left/right` are `Option<usize>` with a `channel_note`, and the transmission itself is unaffected. Certification: pencil eigenvalues only; each candidate within 1e-4 of the unit circle is refined on the circle (golden-section minimisation of the scaled residual sigma_min(Q(e^{i theta}) W), W from the thin SVD of the stacked terms) and certified propagating if the residual is <= max(1e-10, 100 eps cond(M)), evanescent if >= max(1e-7, 1e3 times that), otherwise unresolved; refined roots within 1e-4 in angle form a cluster, and only isolated roots (clusters of one with a one-dimensional scaled null space) are certified, because for a Hermitian lead an evanescent root l always has its partner 1/conj(l) beside it near the circle, so an isolated near-circle root cannot be an evanescent pair, whereas band edges, degeneracies and near-circle evanescent pairs all look alike in floating point; every certified direction counts by the sign of its velocity, a velocity at the floor is unresolved; right and left counts must agree. A second gpt-6-astra review of the intermediate version 69ac899b (which still certified clusters with null-space dimension equal to their size) produced a gapped SSH chain with singular inter-cell hopping and a 1e-11 gap that it counted as 1 (truth 0), reproduced; that version was not pushed, and the isolated-root rule above replaced it. Remaining assumption: pencil eigenvalues accurate to well within the 1e-4 candidate and cluster windows. Tests: no wrong certified count anywhere is the gate. Analytic 12/12 (exact band edges assert unresolved, not 0; the reviewer's degenerate fixtures (coincident opposite slopes, diag(1, 1e-8), mixed edge/slow) assert the exact value or unresolved and are unresolved, with T still checked; the six Astra leads from both rounds assert the exact value or unresolved and are all unresolved); rotated decoupled-chain leads without exact edges: 300/300 certified and exact; with exact edges in every lead: 0 wrong, 285 of 300 unresolved by design; random-lead band-structure gate 1462/1462 certified, 0 wrong; Kwant and TBtrans fixtures unchanged with identical channel counts.

### 8 (2026-12-10, review of PR #223 on 02dae4c4): energy-unit invariance and input validation

Review finding: the certified count depended on the energy unit; a scalar chain at its band centre gave Ok(0), Ok(1), Ok(0) for hopping 1e-16, 1, 1e16 (truth 1). The pencil mixes identity blocks with energy-valued blocks, so an extreme unit made QZ inaccurate and roots were missed. Changes: the lead blocks and E are divided by max(abs(H01)_F, abs(H00)_F, abs(E)) before anything else (the count is invariant under a positive rescaling); every pencil eigenvalue with 1e-2 <= abs(l) <= 1e2 must satisfy its own equation with scaled backward error sigma_min(Q(l) W) / (1 + abs(l)^2) <= 1e-8, otherwise unresolved, so a root missed through an inaccurate eigenvalue cannot become a certified count; `open_channels` validates shapes (square, matching, non-empty) and finiteness of H00, H01 and E with typed errors. Regressions: scalar chain and a rotated two-band lead at scales 1e-16 ... 1e16, in band, at the centre and outside the band; the rotated-lead stress test now draws a random energy unit 1e-12 ... 1e12 per case (generic leads 300/300 certified, 0 wrong; edge leads 0 wrong); direct-call validation. Spectral regressions unchanged.

### 9 (2026-12-10, review of PR #223 on f0aa300d): energy-offset invariance

Review finding: a common energy offset changed the certified count; a scalar chain with H01 = 1e-16 at its band centre gave Ok(1) for H00 = E = 0 and Ok(0) for H00 = E = 1 (also H01 = 1, H00 = E = 2^54). Amendment 8 normalised E and H00 separately, which rounds away their difference. Change: Delta = E I - H00 is formed in the input units first (an overflow is a typed NonFinite error), then Delta and H01 are divided by max(norm(Delta)_F, norm(H01)_F) and the scaled pencil is built with E' = 0 and H00' = -Delta / unit, so E' - H00' equals Delta / unit exactly. The count is now invariant under a common offset and a positive rescaling, up to the rounding of Delta in the input itself. Regressions: scalar chains with H01 from 1e-16 to 1e8 and offsets 0, 1, -3.7, 1e3, 2^54, -1e12 at the band centre, inside and outside the band (certified and equal to the count implied by the rounded input, or unresolved only within 1e-3 of an edge), the reviewer's three cases (Ok(1) each, including the 8/9 case), overflow of E - H00, and a random common offset up to 1e3 band scales on every rotated-lead stress case (generic 300/300 certified, 0 wrong; edge leads 0 wrong).

## Results (2026-12-10, dft-negf on branch negf/phase1-two-terminal)

| check | result |
|---|---|
| analytic: matched chain, disconnected device, single impurity (T(0) = 1/2, T(+-1) = 3/7, 40-point curve) | pass, worst in-band error 7.0e-10 |
| internal relations (T >= 0, T <= channels, T_LR = T_RL, Im T = 0, Gamma PSD, Im Tr g <= 0, Ward identity) | pass on all non-edge points |
| fail-closed: decimation cap, non-Hermitian block, eta <= 0, NaN, shape mismatch, empty grid, band-centre decimation | pass (typed errors) |
| Kwant 1.5.0, development set (74 non-edge points, 3 fixtures incl. asymmetric two-channel ladder with complex hoppings) | worst abs dT 1.07e-8; worst abs(T - (N_L - R_LL)) 1.07e-8; open-channel counts identical |
| Kwant holdout (57 points: index = 3 mod 7 and the second Peierls coupling set), evaluated once after development | worst abs dT 2.0e-8; conservation 2.0e-8; channel counts identical |
| TBtrans (SIESTA 5.4.2, conda-forge; Green-function NEGF), real parts of the three fixture block sets, development set (75 non-edge points) | worst abs dT 6.6e-8 (T_LR and T_RL) |
| TBtrans holdout (60 points), evaluated once | worst abs dT 5.4e-8 |
| `scripts/check.sh dft-negf` (Mac) | build, test, fmt, clippy, production-check, production-clippy: PASS |

TBtrans reads real TSHS matrices, so it is run on the real parts of the fixture blocks; complex (Peierls) conventions are covered by Kwant only. TBtrans needs at least two tri-diagonal parts in its device region, so one extra electrode cell per side is kept inside its device (the same infinite system). Band edges for the TBtrans comparison are identified from this crate's own channel counts at E +- 0.049. Amendment 2 (2026-12-10): TBtrans added as a second external oracle at the PI's suggestion, with the same gate; no tolerance changed.

Band-edge points (Kwant mode count changes within +-0.049) are excluded from the gates and kept in the reference file.
