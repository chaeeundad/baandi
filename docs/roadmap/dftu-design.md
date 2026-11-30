# MF10 design: DFT+U (Dudarev, slice 1) with forces and stress (slice 2)

Status: **design, 2026-11-30; DFTU-1 implemented on `orch/dftu-impl` (2026-11-30, level-1 gates in `tests/reference/hubbard/README.md`, scope notes in the ADR 0066 implementation amendment)** (task DFTU-DESIGN; no Rust code in this task).
Decision record: [ADR 0066](../decisions/0066-dft-plus-u.md) (Proposed).
Tickets: [`DFTU-1`](../../tickets/DFTU-1.md) (projectors, occupations,
energy, potential, SCF, outputs, tests; no derivatives) and
[`DFTU-2`](../../tickets/DFTU-2.md) (forces, stress, Lean items, QE 7.6
validation).
Parents: scope decision U1 (`AGENTS.md`; MF10 of
[`master-plan-proposal.md`](master-plan-proposal.md)), the MF10 row of
[`stage-oracles.md`](../validation/stage-oracles.md), the Hubbard proposal
in [`state-contracts.md`](../architecture/state-contracts.md) (HubbardModel,
HubbardState), ADR 0033 (derivative ledger: Hubbard row), section 3 of
[`xc-and-manybody-roadmap.md`](../research/xc-and-manybody-roadmap.md), and
stage R6 of [`rpa-crpa-plan.md`](rpa-crpa-plan.md) (cRPA U consumption).

Source policy. Methods come from the published papers of section 13. No
source code of Quantum ESPRESSO or any other DFT+U code was read for this
design. QE 7.6 is used only as an external oracle run on dev08 through files;
its input keywords are taken from its public input documentation.

## 1. What the code provides today (read 2026-11-30)

| Need of DFT+U | Provided by | Notes |
| --- | --- | --- |
| Atomic pseudo-wavefunctions `chi_l(r)` | `dft_upf` parser (`PP_PSWFC` / `PP_CHI.i`, label, `l`, occupation) | used today by the atomic start (`refstart::atomic_orbitals`, `l <= 3`) and by R4A |
| AO plane-wave representation `g_{tau,l,m}(k+G)` | `dft_engine::response::subspace::build_trial_matrix_at_k` (ADR 0059 section 1) with `dft_upf::radial::{projector_transform_with_rule, real_spherical_harmonic}` | lives in dft-engine; dft-physics cannot call it (crate order) |
| Separable atom-local operator | `dft_physics::hamiltonian::NonlocalOperator` (packed column table, real coupling `D_ij`, `apply_into`, block path, `expectation_values`) | real coupling only; DFT+U adds its own operator next to it |
| Hellmann-Feynman projector force and stress kernels | `dft_physics::forces::nonlocal`, `dft_physics::stress::{projector_transform_slope, nonlocal_k_derivatives, projector_k_gradient, nonlocal}` | pattern and radial-slope machinery reusable for AO columns |
| Derivative ledger | `dft_engine::forces::{derivative_ledger, require_complete}` (ADR 0033) | a new active term without force support makes force requests fail closed |
| SCF maps | `refscf::k_map` (fixed unpolarized, k list incl. Gamma, complex), `refscf::electronic_map` (scalar FD, collinear fixed and FD), `refscf::map` (scalar real-Gamma) | shared Broyden (`refscf::broyden`) with the Hartree metric (`refscf::metric`, Ry), spin block via `Metric::spin_terms` |
| Energy audit | `dft_engine::energy::EnergyAudit` (direct terms, band form, Harris-Foulkes, `functional_difference_bound`; optional ledgers `None` = bit-identical) | Hubbard adds one optional ledger |
| Symmetry | `refscf::symmetry::Prepared` (crystal and mesh operations; `SymmetryOperation { rotation (fractional, integer), translation, atom_permutation, spin_action, antiunitary }`); TR k reduction for unpolarized and collinear (ADR 0050); spin swaps and magnetic antiunitary operations disabled | no real-harmonic rotation matrices exist yet |
| Collinear start | `SpinSector::initial_moment_seed` (one global moment) | **no site-resolved starting magnetization**: an AFM state cannot be seeded today (prerequisite, section 7.5) |
| CLI | `Config` with `deny_unknown_fields`; `[hubbard]` is rejected today (asserted in `crates/dft-cli/tests/all/symmetry.rs`); model records write `"hubbard":"none"` (`finite_run.rs`, `spin_run.rs`) | |
| cRPA U | `crpa.json` (`summary.screened_static.hubbard_UU_ha`, `hubbard_JJ_ha`, Kanamori, subspace fingerprint; ADR 0063) | R4A Loewdin functions are band-window projected functions, see 3.4 |

## 2. Scope of slice 1 (DFTU-1) and slice 2 (DFTU-2)

In scope (slice 1):

- Functional: simplified rotationally invariant Dudarev form with the fully
  localized limit (FLL) double counting built in, `U_eff = U - J` per
  Hubbard shell (Dudarev et al. 1998; Cococcioni and de Gironcoli 2005).
- Spin: unpolarized and collinear (fixed sectors and free moment).
- Occupations: fixed (insulators) and Fermi-Dirac (metals, total constraint;
  fixed moment as supported by the reference driver).
- k points: any mesh the reference drivers accept, Gamma included (Gamma
  runs on the complex k path; section 7.6).
- Symmetry: crystal-symmetry k reduction plus TR with explicit symmetrization
  of the occupation matrices (section 4.4); spin swaps stay disabled.
- Projectors: `ortho-atomic` (default) and `atomic` (section 3).
- Several Hubbard shells, also several shells per species (for example Ni 3d
  and O 2p), each with its own `U`, `J`.
- SCF: occupation matrices recomputed from the orbitals of every map and
  mixed jointly with the density (section 5).
- Energy and free energy accounting, audit identities, outputs.
- Site-resolved starting magnetization (prerequisite for AFM states).

In scope (slice 2, DFTU-2): forces and stress for both projector types,
including the Loewdin derivative term (section 8); Lean 4 items
(section 10); QE 7.6 oracle runs (section 11.3).

Out of scope (reject explicitly, never silently ignore): Liechtenstein full
form and separate `J` anisotropy (schema reserves `form = "liechtenstein"`),
inter-site `V` (DFT+U+V), noncollinear and SOC, USPP/PAW (`S != 1`),
linear-response U, NSCF / bands / DOS / subspace / response commands on a
Hubbard ground state (reject until a ticket adds frozen-`V_U` NSCF),
checkpoint continuation of a Hubbard run (reject restore), the real-Gamma
fast path (Hubbard Gamma runs use the complex path), occupation-matrix
constraints and seeded orbital order (ESLE phase E).

## 3. Projectors

### 3.1 Atomic orbitals

For every atom `I` at `tau_I` and every `PP_CHI` channel `c` of its UPF with
`l_c <= 3`, the `2l+1` functions in the plane-wave basis at `k` are exactly
the trial orbitals of ADR 0059 section 1:

```text
g_{I,c,m}(k+G) = (-i)^l exp(-i (k+G).tau_I) Omega^{-1/2}
                 [4 pi int_0^inf r chi_c(r) j_l(|k+G| r) dr] Y_lm(hat{k+G})
```

with the same real harmonics (`dft_upf::radial::real_spherical_harmonic`,
order `m = -l..l`), the same radial rule (`projector_transform_with_rule`)
and no renormalization in the finite plane-wave sphere. The full AO set
`Phi(k)` (`N_pw x N_AO`) holds every channel of every atom, in atom order
then UPF channel order then `m`; the Hubbard set `H` is the subset of
columns of the selected shells. A selected shell whose UPF lacks the
channel, or whose `int chi^2 dr` differs from 1 by more than 1e-6, rejects
with a capability error naming the file and label.

Implementation note: the builder moves (as new code with identical
arithmetic) into `dft_physics::hubbard::projectors`; a cross-test asserts
bit equality with `build_trial_matrix_at_k` on fixtures. R4A keeps its own
builder until a later refactor switches it (not part of DFTU-1).

### 3.2 `atomic` projector

`phi_i = g_i` for `i` in `H`. Orthonormal on site within one shell up to
plane-wave truncation, not orthogonal between sites or to other channels.
Occupation eigenvalues can leave `[0, 1]` slightly; they are reported, never
clipped. This is the convention of the original plane-wave DFT+U
implementations (Cococcioni and de Gironcoli 2005) and of QE's
`atomic` choice as described in its input documentation.

### 3.3 `ortho-atomic` projector (default)

Loewdin orthonormalization of the **full AO set** in the plane-wave basis at
each `k` (Timrov, Aquilante, Binci, Cococcioni, Marzari 2020):

```text
O(k)   = Phi(k)^H Phi(k)                  (N_AO x N_AO, Hermitized explicitly)
O(k)   = W diag(lambda) W^H               (Hermitian EVD, faer, single-threaded)
X(k)   = O(k)^{-1/2} = W diag(lambda^{-1/2}) W^H
Phi~(k) = Phi(k) X(k);   phi_i = column i of Phi~(k), i in H
```

NC only (`S = 1`). If `min lambda <= 1e-10` (the R4A singular tolerance)
the run rejects naming `k` and the smallest eigenvalue; no clipping. Gates:
`max |Phi~^H Phi~ - I| <= 1e-12`. Because the full set is orthonormal,
`0 <= n <= 1` holds exactly in exact arithmetic (Lean item H3) and
`E_U >= 0` for `U_eff >= 0` (H2). The AO set used for `O` is recorded
(count `N_AO`, labels) because it is part of the projector definition: the
QE comparison requires the same set (section 11.3, condition 9).

### 3.4 Relation to R4A (correction to `rpa-crpa-plan.md` 2.8(a))

R4A's "Loewdin" functions orthonormalize the projections of the AOs **onto a
band window** `W(k)` (`A = C_W^H G`, `U = A S^{-1/2}`), i.e. projected
Wannier functions living in the window. The DFT+U `ortho-atomic` projector
orthonormalizes the AOs in the **whole plane-wave space**. They coincide
only in the limit where the window spans the AO set completely (then
`A^H A -> O`); for finite windows they differ. Both share the trial-orbital
definition (3.1), so a common fingerprint core exists (UPF SHA-256,
species, atoms, `l`, channel label, harmonic convention), while the field
`construction` (`band-window-loewdin` versus `ortho-atomic` / `atomic`)
differs. Section 9.2 defines what the cRPA handoff accepts. The plan
sentence "the same object as the DFT+U ortho-atomic projector" is annotated
with this correction.

### 3.5 Projector fingerprint

SHA-256 over a canonical JSON: projector type, ordered AO set (species, UPF
SHA-256, channel label, `l`, `m` order), Hubbard shells (atom indices,
channel), real-harmonic convention string, radial rule identifier,
orthonormalization (`none` / `loewdin-full-ao-set`), singular tolerance.
Recorded in `results.json` and checked by the cRPA import (9.2).

## 4. Occupation matrices

### 4.1 Definition

For Hubbard site `I` (one shell, `2l+1` columns), spin channel `s` and band
`n` at `k`, with projections `p^{I}_{m,nks} = <phi^I_m(k) | psi_nks>`:

```text
n^{Is}_{mm'} = sum_k w_k sum_n f_nks  p^I_{m,nks}  conj(p^I_{m',nks})
```

- `w_k`: normalized k weights (`sum_k w_k = 1`) of the k list actually solved
  (irreducible list with symmetry, full list without).
- `f_nks in [0, 1]`: occupation per spin channel **without** the channel
  capacity. Unpolarized runs use `f = f_cap2 / 2` and define
  `n^{I up} = n^{I down} = n^I / 2` explicitly; the energy sums both
  channels.
- `n^{Is}` is Hermitian (complex in the API; real for collinear runs with a
  k set closed under `k -> -k` after TR symmetrization, see 4.4).
- In matrix form per `k`: `P_k = Phi_H(k)^H Psi_k` (`N_hub x N_b`),
  `n = sum_k w_k P_k F_k P_k^H` (block per site), so `n` is the site block of
  `Phi_H^H rho Phi_H` with `rho` the one-particle density operator.

Bands with `f = 0` are skipped (no contribution); the band count rules of the
reference drivers (coverage, empty-band requirement) are unchanged.

### 4.2 Accumulation order and determinism

- Per band: the projection over the owned plane-wave rows is summed in fixed
  row order by one task (same structure as
  `NonlocalOperator::expectation_values`), so the value is independent of the
  thread count and of band grouping; across the G communicator the partial
  projections are reduced with the existing ascending-rank tree sum.
- Per k block: `P F P^H` accumulated band by band in ascending band order.
- Across k blocks and k pools: contributions combined in global k order (the
  MPI-DERIV pattern of `forces.rs`), never in arrival order.
- Result: bit-identical for threads-only versus `np = 1` and for every thread
  count; rounding-level (gate 1e-12 relative) across rank counts for one map
  from the same input. After convergence the occupation matrices of different
  rank counts differ by the SCF residual, not by rounding (the trajectory
  starts to differ at rounding level and n is converged only to its last-map
  step): the gate is max|n(np) - n(1)| <= the last-map occupation step, and
  the total energy within 1e-12 relative. Measured 2026-11-30 (synthetic AFM,
  stop dr2 6e-18 Ry): one map 8.2e-14; converged np 3 1.70e-10 against a
  last-map step 2.06e-9; energy 8.4e-16 relative.
- `n`, `V` and every small dense operation (EVD of `O`, symmetrization) are
  replicated: every rank computes them from identical inputs with
  single-threaded kernels; a test-mode check hashes the bits across ranks.

### 4.3 Hermiticity and diagnostics

`n` is Hermitized explicitly (`(n + n^H)/2`) after accumulation; the
pre-Hermitization defect is recorded (`hermiticity_defect`). Recorded per
site and spin: eigenvalues (ascending) and eigenvectors in the real-harmonic
basis, trace, `max |Im n|` before TR symmetrization, and for `atomic`
projectors the eigenvalue excursion below 0 and above 1.

### 4.4 Symmetrization

With symmetry active, the k sum runs over the irreducible list and `n` must
be symmetrized; without symmetry it must not be (the full-mesh result is the
oracle).

- Cartesian rotation of operation `S`: `R_c = A R A^{-1}` (`A` columns =
  lattice vectors; `R` the integer fractional rotation). Fractional
  translations do not enter on-site matrices; the atom permutation does.
- Real-harmonic rotation matrices `D^l(R_c)` (`(2l+1)^2`, real orthogonal,
  improper rotations included through `Y_lm(-r) = (-1)^l Y_lm(r)`), computed by
  an exact product quadrature of degree `>= 2l` on the sphere
  (`D^l_{mm'} = int Y_lm(R_c r^) Y_lm'(r^) dOmega`). Tests: orthogonality
  and the homomorphism `D(R1 R2) = D(R1) D(R2)` to 1e-13, and `D` of the
  identity equal to `I` bit for bit.
- Symmetrized matrix of site `J` (group of order `|G|`, `S(I)` the image of
  atom `I`):

```text
n^{Js}_sym = (1/|G|) sum_{S in G} D^l(R_S) n^{S^{-1}(J), s} D^l(R_S)^T
```

- Spin action: only identity-spin operations are used (spin swaps stay
  disabled, ADR 0050); Hubbard shells and `U` are attached to species labels,
  so a symmetry that maps an atom to one with a different `U` or shell cannot
  exist (the symmetry finder already separates species labels). AFM
  sublattices therefore use two labels (`Ni1`, `Ni2`).
- Time reversal (TR k reduction): `n <- Re n` (complex conjugation of a
  collinear, spin-independent-projector occupation), applied after the group
  average.
- The sign convention of `D` and of the average is pinned by one gate, not by
  derivation alone: full mesh without symmetry versus reduced mesh with
  symmetrization agree (section 11.1 item 10).

## 5. Energy, potential, operator

### 5.1 Energy (Dudarev, FLL built in)

```text
E_U = sum_I (U_eff,I / 2) sum_s Tr[ n^{Is} (1 - n^{Is}) ],   U_eff,I = U_I - J_I
```

No separate double-counting term is subtracted: the FLL double counting is
already part of this expression (Dudarev 1998; Himmetoglu et al. 2014).
Slice 1 accepts only `U_eff >= 0` per site; `U_eff < 0` rejects at input
(owner review 2026-11-30: with mixed signs the convergence measures below
could let positive- and negative-U sites cancel). The physical formulas keep
the sign of `U_eff`; every convergence or tolerance quantity in 6.3-6.4 uses
`|U_eff,I|` per site, so a later slice that admits `U_eff < 0` (with its own
ADR amendment and tests) needs no change to the convergence logic.

### 5.2 Potential and the convention that ties it to the energy

```text
V^{Is}_{mm'} = dE_U / d n^{Is}_{m'm} = U_eff,I ( 1/2 delta_{mm'} - n^{Is}_{mm'} )
```

Exact expansion (Lean item H1), for Hermitian `n` and `Delta`:

```text
E_U(n + Delta) = E_U(n) + Re Tr[ V(n) Delta ] - (U_eff/2) Tr[ Delta^2 ]
```

so `V` is the exact derivative and the second-order remainder is exactly
`-(U_eff/2) ||Delta||_F^2`, a concave remainder used in 6.2.

### 5.3 Operator in `H |psi>`

Per spin channel and `k`:

```text
V_U^s(k) = sum_I sum_{mm'} |phi^I_m(k)> V^{Is}_{mm'} <phi^I_m'(k)|
```

With this ordering `<psi| V_U |psi> = sum V_{mm'} conj(p_m) p_m'` and
`dE_U/d<psi_nks| = w_k f_nks V_U^s |psi_nks>` (checked by item 5 of 11.1).

- New `dft_physics::hubbard::HubbardOperator`: packed column table
  `Phi_H(k)` (`N_pw x N_hub`, per k block, same row layout as the nonlocal
  table), complex Hermitian coupling blocks per site (`V^{Is}`), `apply_into`
  with caller-owned scratch (no allocation per orbital), a block path
  (`P = Phi_H^H X` then `Y += Phi_H (V P)`, two GEMMs), and
  `expectation_values` with the fixed-order structure of the nonlocal one.
- Additive hook: the Hamiltonian apply calls the nonlocal operator unchanged
  and then, only when a Hubbard operator is attached, adds `V_U x`. The
  `NonlocalOperator` type and its real coupling are not modified. When no
  operator is attached (no `[hubbard]`, or all `U_eff = 0`, see 11.1 item 1)
  no Hubbard code runs.
- Track A seam: the operator works through a two-method projector interface
  `project(x) -> Phi_H^H M x` and `expand(w, y) -> y += M Phi_H w` with
  `M = I` for plane waves; a non-orthogonal basis (PW+AO, generalized
  `H psi = eps S psi`) supplies `M = S` and its own columns, and the
  occupation formula becomes `p = Phi_H^H S psi` without touching the
  plane-wave implementation.

## 6. SCF integration

### 6.1 Map with occupation matrices

The map extends from `rho_in -> rho_out` to
`(rho_in, n_in) -> (rho_out, n_out)`:

1. Fields from `rho_in` as today; `V^{Is}(n_in)` from 5.2; Hubbard operator
   coupling updated (columns per k are cached; they depend on the geometry
   only).
2. Eigensolve with `H = H_KS[rho_in] + V_U[n_in]`.
3. Occupations (fixed or FD) as today, from the eigenvalues of this `H`.
4. `rho_out` as today; `n_out` **recomputed from the orbitals** of this map
   (4.1), symmetrized (4.4). `n_out` is never derived from `rho_out`.
5. Mixing (6.3) produces the next `(rho_in, n_in)`.

### 6.2 Energy and free energy accounting

Let `E_KS` be the existing functional. Then

```text
E      = E_KS[rho_out, orbitals] + E_U[n_out]          (direct functional)
F      = E - T S                                         (FD; S unchanged)
E_band = sum w f eps  includes  sum_Is Re Tr[ V^{Is}(n_in) n_out^{Is} ]
```

- Band form: `E_band - DC_KS - sum Re Tr[V(n_in) n_out] + E_U[n_out] + ...`
  (the Hubbard band contribution is subtracted once and `E_U` added once;
  no second double counting, 5.1).
- Harris-Foulkes: Hubbard part `E_U[n_in] + Re Tr[V(n_in)(n_out - n_in)]`.
- Difference of the two Hubbard parts: exactly
  `R_U = -(U_eff/2) sum ||n_out - n_in||_F^2` (H1). `|R_U|` is added to
  `functional_difference_bound` next to the Hartree and XC remainders; the
  Bregman decomposition of `formal-verification-map.md` 1.4 extends by one
  term.
- `EnergyAudit` gains `hubbard: Option<HubbardEnergyLedger>`
  (`energy_ha`, per-site/spin energies, band term `Re Tr[V n_out]`, `R_U`,
  `max_abs_delta_n`); `total_hartree` adds `energy_ha` when present.
  `None` keeps every existing sum bit-identical.
- Derivative ledger: a `hubbard` entry (`owner = physics::hubbard`,
  `included_in = "E"`, `active` when a Hubbard model is present) with
  `force_available = false`, `stress_available = false` in slice 1, so
  force and stress requests reject through `require_complete` until DFTU-2.
- The reference verification energy (ADR 0044) and the post-convergence
  fixed-point verification (ADR 0043) include `E_U` and recompute `n` from
  the verification map; a verification without the Hubbard term is a defect.

### 6.3 Mixing: joint density and occupation-matrix vector (default)

Default `mixing = "joint"`: the Broyden vector is
`x = (rho(G) owned components, vec n)`, where `vec n` holds the independent
real parameters of every Hermitian `n^{Is}` (upper triangle, real and
imaginary parts; imaginary parts omitted when TR symmetrization makes `n`
real). The Hubbard block enters the metric with weight `|U_eff,I|` in Ry
per squared Frobenius entry (the curvature magnitude of `E_U`, 5.2; the
absolute value keeps every site's contribution non-negative, so sites can
never cancel in the norm), so both
blocks are energy-like quadratic forms in the same unit; the block is held
replicated and only rank 0 adds its partial to the gathered metric sums
(deterministic, counted once). `beta`, history depth and conditioning are
unchanged. Rationale: density-only mixing with `n_in = n_out(previous)`
(`mixing = "lagged"`) applies an undamped step to the occupations and is
known to oscillate for localized d shells; the lagged mode stays available
for A/B and is never the default unless measured better on the generality
set (section 12).

Default choices that are numerical (block weight, whether imaginary parts
are mixed) are switchable (`BAANDI_HUBBARD_MIX_WEIGHT` and the input key),
and are accepted only on the generality set of section 12.

### 6.4 Stop rule and verification

- The standard stop rule reads the joint metric norm, so a run cannot stop
  while the occupation residual is large.
- From H1, the Hubbard energy error of an unconverged occupation residual at
  site I and spin s is `(|U_eff,I|/2) ||Delta n^{Is}||_F^2`. Two separate
  checks, both evaluated after convergence and both reported in
  `results.json`:
  1. **Per-site tolerance** (each site and spin on its own, no averaging or
     summing across sites): `||Delta n^{Is}||_F <= tau_n`, with
     `tau_n = 1e-5` (strict) and `1e-4` (standard) — a property of the
     occupation matrix alone, independent of U, so a small-U site cannot
     hide a large occupation residual.
  2. **Total Hubbard energy error budget**:
     `delta_E_U = sum_I sum_s (|U_eff,I|/2) ||Delta n^{Is}||_F^2 <= f_U eps_class`,
     with `eps_class` the accuracy class (strict 1e-10 Ha, standard 5e-9 Ha)
     and `f_U = 1/2` the share of the class budget reserved for the Hubbard
     term (the rest stays with the density part of the existing estimator).
     All terms are non-negative, so no cancellation is possible.
  For one site with `U_eff = 0.22 Ha` (6 eV) the budget alone would allow
  `||Delta n||_F` up to 2.1e-5 (strict) / 1.5e-4 (standard); the per-site
  tolerance is the binding check whenever it is tighter. Both numbers, the
  per-site values, the utilization of each check (max per-site value / tau_n
  and budget / limit) and the binding check (the larger utilization on the
  actual data, not a single-block estimate; owner review of #59) are reported.

### 6.5 Start

- Starting occupation matrices (deterministic, isotropic in `m`): with the
  UPF occupation `oc` of the shell channel and the species starting
  magnetization `mu in [-1, 1]` (7.5), `N_up = clamp(oc (1 + mu)/2, 0, 2l+1)`,
  `N_down = clamp(oc - N_up, 0, 2l+1)`, `n^{Is}_0 = (N_s/(2l+1)) I`;
  unpolarized: `n^I_0 = (oc/(2l+1)) I` split equally.
- Kept HX reuse (`kept_hx`) only corrects local-potential changes; with an
  active Hubbard operator it is disabled in slice 1 (reported as
  `disabled: hubbard`). A `Delta V_U` correction is a later performance item.
- Isotropic starts can land on different orbital-ordering branches for
  partially filled `t2g` shells (FeO, CoO). Branches are identified by the
  occupation-matrix eigenvalues (fingerprint recorded); comparisons are made
  only branch to branch (section 11.3).

### 6.6 Which drivers

Slice 1 (DFTU-1, as implemented in #59): Hubbard runs go through the
reference spin/Fermi-Dirac driver only, `refscf::electronic` and
`refscf::electronic_map` (scalar FD, collinear fixed and FD). An unpolarized
insulator runs as collinear with `total_moment = 0`; gate item 9 checks that
this equals the scalar FD result (<= 1e-10 Ha). One shared module
`refscf::hubbard` owns the state (cached columns per k block, `n`, `V`, mixer
block, energy terms, start). The fixed-occupation unpolarized k driver
(`refscf::k_map`) and the real-Gamma scalar driver (`refscf::map`) **reject**
an active Hubbard model with a named message (`hubbard_out::ROUTE`) that
points to the collinear route. Native support in `k_map` is **deferred** to a
later ticket (it needs the same `refscf::hubbard` calls; no design change);
the real-Gamma driver stays excluded. Runs without `[hubbard]` keep their
dispatch and bits.

## 7. Input schema `[hubbard]`

```toml
[hubbard]
form = "dudarev"              # only accepted value in slice 1 ("liechtenstein" reserved, rejected)
projector = "ortho-atomic"    # ortho-atomic (default) | atomic
mixing = "joint"              # joint (default) | lagged (A/B only)

[[hubbard.site]]
species = "Ni1"               # species label; every atom of the label gets this shell
shell = "3D"                  # UPF PP_CHI label; or give l (and channel when ambiguous)
# l = 2
# channel = "3D"
u_ev = 6.0                    # exactly one of u_ev | u_ha | u_source
j_ev = 0.0                    # j_ev | j_ha (default 0); U_eff = U - J
# u_source = { file = "crpa.json", value = "hubbard_static", accept_construction_mismatch = false }

[[hubbard.site]]
species = "Ni2"
shell = "3D"
u_ev = 6.0

[spin]
mode = "collinear"
total_moment = 0.0
starting_magnetization = { Ni1 = 0.5, Ni2 = -0.5, O = 0.0 }   # new, per species label, in [-1, 1]
```

Rules: units converted at the CLI boundary through `dft_units`
(Hartree internally); a site referring to an unknown species, a missing or
ambiguous channel, duplicate (species, channel) pairs, `l > 3`, or
`U_eff < 0` (slice 1, see 5.1) rejects with the key named. `[hubbard]` combined with an
unsupported command or model (section 2) rejects. Per-atom `magmom` values of
structure files map to `starting_magnetization` only when all atoms of a
label agree, otherwise the input rejects with "split the species label".

### 7.5 Site-resolved starting magnetization (prerequisite)

The atomic start density becomes `rho^s = sum_I (1 + sign_s mu_{sp(I)})/2
rho_atom,I` per channel; the global `initial_moment_seed` stays as before
when `starting_magnetization` is absent (bit-identical). The fixed sector or
total-moment constraint is unchanged. This is general (not Hubbard-specific)
and could be split into its own ticket; DFTU-1 owns it because AFM DFT+U
cannot start without it.

## 8. Forces and stress (slice 2)

### 8.1 Hellmann-Feynman form

At a stationary point of `F` (fixed `theta`, `N`, moment constraint) only the
explicit geometry dependence of the projectors contributes:

```text
F_{alpha,a} = - sum_{I,s} Re Tr[ V^{Is} d n^{Is} / d tau_{alpha,a} ]
d n^{Is}_{mm'} = sum_k w_k sum_n f_nks [ <d phi_m|psi><psi|phi_m'> + <phi_m|psi><psi|d phi_m'> ]
              => F_{alpha,a} = - 2 sum_{k,n,s} w_k f_nks Re( conj(dp)^T V^{Is} p )   (Lean H5)
```

### 8.2 `atomic` projectors

`d g_{I,c,m}(k+G) / d tau_{alpha,a} = -i (k+G)_a delta_{I alpha} g_{I,c,m}(k+G)`:
only the moving atom's own columns change; same loop structure as
`dft_physics::forces::nonlocal` with the complex Hermitian `V` in place of the
real `D`.

### 8.3 `ortho-atomic` projectors: Loewdin derivative term (included)

`Phi~ = Phi X`, `X = O^{-1/2}`:

```text
d Phi~ = (d Phi) X + Phi (d X)
d O    = (d Phi)^H Phi + Phi^H (d Phi)        (nonzero rows/columns only for AOs of atom alpha)
W^H (d X) W |_{ab} = - [W^H (d O) W]_{ab} / ( s_a s_b (s_a + s_b) ),   s = lambda^{1/2}   (Lean H6)
```

Cost per k and per displaced atom: `d O` is `N_AO x N_AO^alpha` inner
products of length `N_pw`, two `N_AO^3` transforms and one
`N_pw x N_AO x N_hub` product; small next to the eigensolve for oxides of
tens of atoms. **Decision:** DFTU-2 implements both projector types with the
full Loewdin term (Timrov et al. 2020 show the term is required and
tractable). Fallback if the ortho-atomic derivative misses its gate: the
ledger entry for `ortho-atomic` keeps `force_available = false` (requests
reject) while `atomic` forces are released; never a partial force.

### 8.4 Stress

Strain at fixed fractional coordinates: `(k+G) -> (1 - eps)(k+G)`,
`Omega^{-1/2} -> (1 - Tr eps / 2) Omega^{-1/2}`, phase `(k+G).tau` invariant.
The AO derivative uses the radial slope of the `chi` transform (same
machinery as `projector_transform_slope`) and the harmonic gradient (same as
`projector_k_gradient`); for `ortho-atomic` the strain derivative of `O` enters
through 8.3. `sigma_ab = -(1/Omega) sum Re Tr[V dn/d eps_ab]`, tensile
positive, full Cartesian tensor (state-contracts convention). The Pulay
cutoff assessment of `stress.rs` is unchanged (it rescans the full
functional including `E_U`).

### 8.5 Ledger and outputs

Derivative ledger `hubbard`: `force_available` and `stress_available` set per
projector type when its gates pass; `ForceResult` gains
`hubbard: Option<Vec<[f64; 3]>>` and the stress result a Hubbard tensor term,
`None` when inactive (bit-identical).

## 9. Outputs and handoffs

### 9.1 Outputs (CLI only, ADR 0017)

- `results.json`: model record `hubbard` replaces `"none"` when active:
  `{form, projector, double_counting: "fully_localized_limit (Dudarev form)",
  sites: [{species, atoms, l, channel, U, J, U_eff in Ha and eV, u_source}],
  ao_set: {count, labels}, projector_fingerprint}`; state block
  `hubbard: {energy_ha, energy_ev, per_site: [{atom, spin, matrix (real and
  imaginary, row-major, m = -l..l with labels), eigenvalues, eigenvectors,
  trace, moment_mu_b}], site_moments_mu_b, ortho: {min_overlap_eigenvalue per
  k, orthonormality_defect}, hermiticity_defect, max_imag_before_tr,
  symmetrization_defect, occupation_residual, residual_bound}`; `"hubbard":
  "none"` unchanged when absent.
- `hubbard_occupations.csv`: one row per site, spin, `m`, `m'` (Re, Im) and a
  second table of eigenvalues; documented header; read back by an independent
  Python reader in the CLI test.
- Progress stream (ADR 0053): `E_U` and `||Delta n||` per map.

### 9.2 cRPA consumption (R6 hook)

`u_source = { file, value = "hubbard_static" }` reads
`summary.screened_static.hubbard_UU_ha` and `hubbard_JJ_ha` from `crpa.json`
(Vaugier, Jiang, Biermann 2012 averages; `U = UU`, `J = JJ`,
`U_eff = UU - JJ`). Fingerprint check: the core fields (UPF SHA-256, species,
atoms, `l`, channel label, harmonic convention) must match exactly, else
reject; the `construction` field differs by nature (band-window Loewdin
versus full-space ortho-atomic, 3.4) and is accepted only with
`accept_construction_mismatch = true`, recorded in the model record with both
fingerprints. Imported values are used bit for bit (gate of R6). The
Liechtenstein consumption of the full tensor is R6 slice 2 together with
`form = "liechtenstein"`.

## 10. Formal verification (Lean 4, policy of 2026-11-28)

File `formal/BaandiMath/BaandiMath/Hubbard.lean` (DFTU-2), built and audited
with `scripts/check_lean.sh` on dev08. Statements over finite-dimensional
Hermitian matrices (`Matrix (Fin d) (Fin d) ℂ`, `Matrix.IsHermitian`,
`Matrix.PosSemidef`); the real-number model, not `f64`.

| ID | Statement | Why it matters |
| --- | --- | --- |
| H1 | For Hermitian `n`, `Δ` and real `U`: `E(n+Δ) = E(n) + Re Tr[V(n) Δ] - (U/2) Tr[Δ Δ]`, with `E(n) = (U/2) Re Tr[n - n n]`, `V(n) = U (1/2 • 1 - n)` | potential is the exact derivative; exact Bregman remainder `R_U` of the audit (6.2) and the verification bound (6.4) |
| H2 | If `0 ≤ n` and `0 ≤ 1 - n` (Loewner, Hermitian) then `0 ≤ Re Tr[n (1 - n)]`; with `U ≥ 0`, `E(n) ≥ 0`; and `Tr[n(1-n)] = 0` iff `n n = n` | non-negativity of the Dudarev energy for eigenvalues in [0, 1]; zero exactly for integer occupations |
| H3 | If `Φᴴ Φ = 1` (orthonormal columns) and `0 ≤ ρ ≤ 1`, then `n = Φᴴ ρ Φ` satisfies `0 ≤ n ≤ 1` | the `ortho-atomic` construction makes H2 applicable; `atomic` projectors lack the hypothesis (eigenvalues reported) |
| H4 | For unitary `Q`: `E(Q n Qᴴ) = E(n)` and `V(Q n Qᴴ) = Q V(n) Qᴴ` | rotational invariance in the shell: results independent of the `m` basis; symmetrization by `D^l` preserves `E_U` |
| H5 | For `n(λ) = Σ_b f_b p_b(λ) p_b(λ)ᴴ` with differentiable `p_b` and Hermitian `V = V(n(λ0))`: `d/dλ E(n(λ)) = Σ_b f_b 2 Re(p_bᴴ V p_b')` (`HasDerivAt` chain rule) | the force and stress formula of 8.1 is the derivative of `E_U` |
| H6 | For diagonal `s > 0`, `X = diag(1/s)`, `O = diag(s²)` and Hermitian `dO`: `Y_ab = -dO_ab / (s_a s_b (s_a + s_b))` is the unique solution of `Y X + X Y = -O⁻¹ dO O⁻¹` (differential of `X² = O⁻¹`), and `Y` is Hermitian | the Loewdin derivative term of ortho-atomic forces and stress (8.3) |

Not formalized (bridged by numerical gates): plane-wave truncation of
`Phi`, the EVD in `f64`, solver tolerances, stationarity of the SCF state
(Hellmann-Feynman applicability), symmetrization sign conventions (pinned by
the full-mesh gate).

Theorem-to-Rust map (added to `docs/research/extensible-dft/formal-verification-map.md`
or a new `docs/research/hubbard-formal-verification-map.md`, DFTU-2):

| Theorem | Hypotheses | Rust enforcement site (planned) | Numerical bridge |
| --- | --- | --- | --- |
| H1 | `n`, `Δ` Hermitian | `hubbard::energy`, `hubbard::potential` (explicit Hermitization of `n`); `refscf::hubbard` audit `R_U` | 11.1 items 3, 4 (FD of `E_U` along Hermitian directions, exact for a quadratic) |
| H2 | `0 ≤ n ≤ 1` | `hubbard::occupations` eigenvalue report; ortho-atomic only | 11.1 item 7 (eigenvalues in `[-1e-12, 1 + 1e-12]`) |
| H3 | `Φᴴ Φ = 1`, `0 ≤ f ≤ 1`, `Σ w = 1` | `hubbard::projectors` (orthonormality gate 1e-12), occupation validation in the maps | 11.1 item 7 |
| H4 | `Q` unitary | `hubbard::rotation` (`D^l` orthogonality 1e-13), symmetrization | 11.1 items 3, 10 |
| H5 | `V` Hermitian, `f` fixed | `dft_physics::hubbard::forces`, `::stress` | 11.2 items 1-3 (term-isolated FD at frozen orbitals) |
| H6 | `λ_min(O) > 1e-10` | `hubbard::projectors` singular guard; `::forces` Loewdin term | 11.2 item 2 |

## 11. Validation plan (pre-registered gates)

### 11.1 Level 1, slice 1 (internal and independent, no external code)

1. **U = 0 limit.** (a) No `[hubbard]`: no Hubbard code runs; every existing
   test unchanged. (b) `[hubbard]` with all `U_eff = 0`: no operator is
   attached and no mixer block is added; energy, density, eigenvalues and
   iteration count **bit-identical** to the run without `[hubbard]`; the
   diagnostic `n` is still reported. (c) A forced-apply test with `U_eff = 0`
   through the operator path: differences `<= 1e-14` relative (only signed
   zeros may differ).
2. **Independent matrix oracle.** `scripts/oracles/hubbard_matrix.py`
   (numpy, own code, no BAANDI import) computes `n`, `E_U`, `V`, `R_U` from
   stored projections and occupations; the MF10 stage-oracle fixtures
   (diagonal `n = (0, 0.25, 0.5, 1)`, `U_eff = 0, 0.1, 0.2 Ha`, random
   Hermitian `n` with eigenvalues in [0, 1]): `<= 1e-12 Ha`.
3. **Unitary invariance and covariance.** Random unitary `Q` (and real
   orthogonal `D^l`): `|E(QnQ^H) - E(n)| <= 1e-12 Ha`,
   `||V(QnQ^H) - Q V Q^H|| <= 1e-12 Ha`.
4. **Energy-potential derivative.** Central differences of `E_U` along random
   Hermitian directions, steps 1e-3, 5e-4, 2.5e-4: `<= 1e-10 Ha` (the energy
   is quadratic, so central differences are exact up to rounding; stricter
   than the 1e-8 of the stage-oracle row, which assumed a general path).
5. **Orbital derivative.** For fixed `rho`, central FD of
   `E_U(n[psi + h delta psi])` against `2 w f Re <delta psi|V_U|psi>` on a
   synthetic cell, steps 1e-3, 5e-4, 2.5e-4: error decreasing as `h^2`, best
   `<= 1e-9` relative.
6. **Operator properties.** Hermiticity `|<x|V_U y> - <V_U x|y>| <= 1e-13`
   relative; block path versus per-band path `<= 1e-13` relative; expectation
   values versus apply-and-dot `<= 1e-13` relative.
7. **Projector and occupation bounds.** `ortho-atomic`:
   `max|Phi~^H Phi~ - I| <= 1e-12`, eigenvalues of `n` in
   `[-1e-12, 1 + 1e-12]`; `atomic`: excursions reported. Builder bit equality
   with `build_trial_matrix_at_k`.
8. **Gauge.** Random band phases and random unitary rotations inside fully
   occupied degenerate sets leave `n` unchanged (`<= 1e-12`).
9. **Spin consistency.** Unpolarized versus collinear with zero moment (both
   with U, same start): `E` `<= 1e-10 Ha`, `n^up = n^down` `<= 1e-12`.
10. **Symmetry.** Full mesh without symmetry versus reduced mesh with
    symmetrization (cubic, hexagonal, skewed synthetic cells; NiO-like
    rhombohedral AFM synthetic): `E <= 1e-10 Ha`, `max|n_full - n_sym| <= 1e-9`,
    moments `<= 1e-9 mu_B` (MF11 caps); `D^l` orthogonality and homomorphism
    `<= 1e-13`.
11. **Variational consistency in U.** `dE/dU_eff = sum_{I,s} (1/2) Tr[n(1-n)]`
    (Hellmann-Feynman in the parameter) against central differences of strict
    SCF total energies at `U_eff +- 0.01, 0.005 Ha`: `<= 1e-6` absolute
    (dimensionless). Fails for any potential that is not the exact derivative
    and for a missing double-counting subtraction in the band form.
12. **Audit identities.** At convergence direct functional versus
    Harris-Foulkes within `functional_difference_bound` (including `|R_U|`),
    and `R_U` equal to `-(U/2)||Delta n||^2` from the stored matrices
    `<= 1e-14 Ha` relative.
13. **Mixing.** Joint versus lagged on the generality set (section 12):
    iteration counts recorded; both must converge to the same state
    (`<= 1e-9 Ha`, `n <= 1e-7`) where both converge.
14. **Determinism.** Threads 1, 2, 8 bit-identical; `np = 1` bit-identical to
    threads-only; `np = 2, 4` (dev08 also 8) `<= 1e-12` relative in `E` and
    `n`.
15. **Start and spin seed.** Site-resolved magnetization absent: bit-identical
    to today. AFM synthetic: total moment 0 kept, site moments opposite.
16. **Rejections.** Every out-of-scope combination of section 2 rejects with a
    message naming the key (CLI tests), including force and stress requests
    (ledger) in slice 1.

### 11.2 Level 1, slice 2 (derivatives)

1. **Term-isolated Hubbard force.** Frozen orbitals and frozen `V`: central FD
   of `E_U` under displacement of each atom versus the Hubbard force term,
   both projector types, `h = 0.01, 0.005, 0.0025 Bohr`: best `<= 1e-8`
   relative and the error falling as `h^2`.
2. **Loewdin term.** Same with `ortho-atomic` where only `O` changes (the
   displaced atom carries no Hubbard shell, for example O in NiO): isolates
   8.3; plus the `d X` formula versus FD of `O^{-1/2}`: `<= 1e-10` relative.
3. **Term-isolated stress.** Frozen orbitals, strain FD (three diagonal, three
   shear, `h = 2e-3, 1e-3, 5e-4`) of `E_U` versus the Hubbard stress term:
   `<= 1e-8` relative.
4. **Total forces.** SCF total-energy FD versus forces (MF13 protocol):
   synthetic cap `1e-6 Ha/Bohr`; real cells `1e-4 Ha/Bohr` with the summed
   SCF/cutoff/grid uncertainty below one third of the cap; net force
   `<= 1e-8 Ha/Bohr` at a resolved grid.
5. **Total stress.** Strain FD (MF14 protocol, frozen Miller set):
   synthetic `1e-7 Ha/Bohr^3`, real `1e-5 Ha/Bohr^3`; antisymmetric part
   `<= 1e-10 Ha/Bohr^3`.
6. **Symmetry and determinism** as 11.1 items 10 and 14 for forces and stress.

### 11.3 Level 2: QE 7.6 DFT+U on dev08 (independent oracle)

Cases (PseudoDojo NC scalar-relativistic files carrying `PP_PSWFC` for the
Hubbard channel; the parser lists the labels before any run; a file without
them disqualifies the case):

| Case | Cell | Spin, occupations | Hubbard shells | U values |
| --- | --- | --- | --- | --- |
| NiO | AFM-II rhombohedral, 2 Ni + 2 O, labels Ni1/Ni2 | collinear, fixed, total moment 0 | Ni 3d | U_eff = 0 and 6.0 eV; scan 2, 4, 8 eV for curves (reported) |
| MnO | AFM-II rhombohedral, 2 Mn + 2 O | collinear, fixed, total moment 0 | Mn 3d | 0 and 4.0 eV |
| FeO (CoO if the Fe file is unsuitable) | AFM-II rhombohedral | collinear, fixed | Fe 3d (Co 3d) | 0 and 4.0 eV; **branch-matched** (eigenvalue fingerprint) |
| ZnO | wurtzite, 4 atoms | unpolarized, fixed | Zn 3d | 0 and 6.0 eV |
| SrVO3 | cubic, 5 atoms | unpolarized, Fermi-Dirac | V 3d | 0 and 3.0 eV (also the R6 round trip later) |

Each case with `ortho-atomic` (primary) and `atomic` (secondary). Slice 2
adds forces (one O displaced 0.05 Bohr along a generic direction in NiO
and ZnO) and stress (NiO and ZnO at the input cell and at one cell with a 0.5 % shear).

Identical conditions (recorded per case; a run missing one is not an oracle
number):

1. cell and coordinates (same values in Bohr and Angstrom), species labels;
2. UPF files and SHA-256;
3. XC (PBE, through the same library path as validated for PBE; LDA allowed
   if both codes use the same parameterization);
4. `ecutwfc`, `ecutrho = 4 ecutwfc`, identical FFT grid (QE `nr1..nr3`);
5. k mesh (size, shift, Gamma-centred), symmetry on in both codes, plus a
   BAANDI full-mesh run as the internal symmetry check;
6. occupations: fixed with the same total magnetization, or Fermi-Dirac with
   QE `degauss = 2 theta` (Ry) and the same `theta`;
7. starting magnetization per species label equal;
8. band count `nbnd`;
9. Hubbard projector type matched (`ortho-atomic` or `atomic` in QE's
   `HUBBARD` card) and the **same AO set** for the Loewdin
   orthonormalization (QE's printed number of atomic wavefunctions equals
   BAANDI's `N_AO`; channels compared label by label);
10. U values in eV entered identically; the eV-Ry conversion constants of the
    two codes differ at the 1e-9 relative level, which moves `E_U` by about
    1e-10 Ha (negligible against the gates);
11. thresholds: QE `conv_thr = 1e-10` Ry per cell scaled as usual, BAANDI
    strict class; same starting density type (atomic superposition);
12. same branch: occupation-matrix eigenvalue fingerprints agree to 1e-2
    before any gate is evaluated, else the case is reported as a different
    branch (and restarted with a matched start where possible);
13. versions and binary SHA-256, BAANDI tree hash, commands, machine,
    ranks; no timing comparison.

Pre-registered gates and their justification:

| Gate | Value | Justification |
| --- | --- | --- |
| G0 prerequisite: no-U agreement on the same cell | `|E_B(0) - E_Q(0)|` reported; eigenvalue differences `<= 1e-5 Ha` | establishes the constant code offset (Si showed 2.5 micro-Ha per cell from the G=0 convention, README validation block); U gates use differences that cancel it |
| G1 U-induced total energy | `|[E_B(U) - E_B(0)] - [E_Q(U) - E_Q(0)]| <= 1e-5 Ha` per cell (cells of 4-5 atoms) | budget: projector numerics (radial transform rule, QE's interpolation table) change `n` by about 1e-6, giving `delta E_U ~ U_eff * |1 - 2 lambda| * delta n * N_orb ~ 0.22 * 1e-6 * 10 = 2e-6 Ha`; plus SCF thresholds 1e-9; factor 5 margin. A wrong convention (projector type, AO set, DC) shifts it by 1e-3 Ha or more |
| G2 Hubbard energy `E_U` | `<= 1e-5 Ha` per cell | same budget; QE prints the Hubbard energy term |
| G3 occupation eigenvalues | `<= 1e-4` per site and spin; traces `<= 2e-4` | projector numerics give about 1e-5; mismatched conventions (atomic vs ortho-atomic) differ by 1e-2 |
| G4 magnetic moments | site moments `Tr n_up - Tr n_down` `<= 1e-3 mu_B`; total and absolute cell magnetization `<= 1e-3 mu_B` | follows from G3 over 5 orbitals and two spins (`<= 10 * 1e-4`) |
| G5 Kohn-Sham gap on the common SCF mesh | `<= 0.01 eV` (3.7e-4 Ha); band-edge eigenvalues after aligning the U = 0 offset `<= 1e-4 Ha` | `delta gap ~ U_eff * delta n ~ 0.22 * 1e-4 = 2e-5 Ha`; a 2 % U or convention error moves the NiO gap by more than 0.05 eV, so the gate discriminates |
| G6 forces (slice 2) | `<= 1e-4 Ha/Bohr` per component | MF13 real-cell cap; uncertainty `<= 1/3` of the cap |
| G7 stress (slice 2) | `<= 1e-5 Ha/Bohr^3` per component after explicit sign and unit conversion (QE prints kbar and Ry/Bohr^3) | MF14 real-cell cap |

Failure tracing order (AGENTS.md): units (eV, Ry, Ha), AO set and projector
type, normalization of `chi`, k weights and `f` convention (spin capacity),
symmetrization, double counting in the band form, XC.

Evidence: `tests/reference/hubbard/dev08-<date>/` (inputs, commands,
versions, SHA-256s, extracted numbers) and `tests/reference/hubbard/README.md`;
README validation block through `scripts/make_readme_figures.py` only.

## 12. Generality (rule of 2026-11-03)

Mixing block weight, imaginary-part mixing, start rule and stop-rule bound are
accepted only on: synthetic cubic, hexagonal and skewed cells with a
synthetic d shell (different projector counts), NiO and MnO (AFM, large gap),
FeO/CoO (orbital-branch sensitive), ZnO (closed d10, nonmagnetic, hexagonal),
SrVO3 (metal, Fermi-Dirac), with Gamma and k meshes, and several band
counts. Anything shown on one material only is recorded as such and the
default stays.

## 13. References (methods only; cited, no code taken)

- V. I. Anisimov, J. Zaanen, O. K. Andersen, Phys. Rev. B 44, 943 (1991):
  LDA+U.
- A. I. Liechtenstein, V. I. Anisimov, J. Zaanen, Phys. Rev. B 52, R5467
  (1995): rotationally invariant LDA+U (later slice).
- S. L. Dudarev, G. A. Botton, S. Y. Savrasov, C. J. Humphreys,
  A. P. Sutton, Phys. Rev. B 57, 1505 (1998): simplified rotationally
  invariant form with `U_eff = U - J`.
- M. Cococcioni, S. de Gironcoli, Phys. Rev. B 71, 035105 (2005):
  plane-wave DFT+U, occupation matrices from atomic projectors, forces.
- B. Himmetoglu, A. Floris, S. de Gironcoli, M. Cococcioni, Int. J. Quantum
  Chem. 114, 14 (2014): review, double counting and conventions.
- I. Timrov, F. Aquilante, L. Binci, M. Cococcioni, N. Marzari, Phys. Rev. B
  102, 235159 (2020): Pulay forces and stress in DFT+U with Loewdin
  orthogonalized atomic orbitals.
- P.-O. Loewdin, J. Chem. Phys. 18, 365 (1950): symmetric orthogonalization.
- L. Vaugier, H. Jiang, S. Biermann, Phys. Rev. B 86, 165105 (2012): Hubbard
  averages used for the cRPA handoff.

Page numbers are re-checked by the implementer before ADR text cites them as
final.

## 14. Effort

DFTU-1: 7 to 10 implementer days (projectors 1.5, occupations and
symmetrization 1.5, operator 1, SCF and mixing 2, start and spin seed 1, CLI
and outputs 1, tests 1.5). DFTU-2: 6 to 9 implementer days (forces 2, stress
2, Lean 1.5, tests 1.5) plus 1 to 2 days of dev08 wall for QE and BAANDI runs
(10 cases x 2 projectors x 2 U values, cells of 4-5 atoms: minutes each).
