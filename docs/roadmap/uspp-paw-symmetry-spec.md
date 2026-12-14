# USPP/PAW crystal symmetry: validation specification (2026-12-09)

Status: specification and local controls only. Crystal symmetry for
ultrasoft (USPP) and PAW runs is **not enabled**. The fail-closed guards of
the preflight ([`uspp-paw-symmetry-preflight.md`](uspp-paw-symmetry-preflight.md),
PR #211) are unchanged. This note defines what a future implementation must
reproduce and how it will be checked. It makes no claim that BAANDI supports
symmetry for augmented runs. Related: ADR 0067 (Proposed) and ADR 0050
(symmetry and time reversal).

Written by: claude-main

## 1. The groups the engine prepares

`refscf::symmetry::Prepared` is built from `model::PreparedSymmetry`, using
`dft_geometry::symmetry::detect`. It holds two operation lists, and
`Prepared::operations(crystal)` picks one:

| list | source | selected when |
|---|---|---|
| mesh group | the k-orbit map's operations that preserve the full k mesh, antiunitary entries removed | `symmetry.density_group = "mesh"` (the default), `crystal_density_group = false` |
| crystal group | every detected crystal operation | `symmetry.density_group = "crystal"`, `crystal_density_group = true` |

Both lists are used to symmetrize the density (and the DFT+U occupations)
on the irreducible k list `Prepared::points()`. Time reversal is separate
from both: the `time_reversal` flag folds k and -k.

For augmented runs:
- The CLI rejects `symmetry.mode = "auto"`.
- The engine rejects `crystal_density_group`.
- Both drivers reject any `Prepared`, whichever group it carries.

So neither group ever reaches an augmented SCF. The only k reduction left is
time-reversal pairing with symmetry off: a reduced k list, with no
preparation.

## 2. Invariants of the augmentation occupancies

The occupancies are `rho^{I,s}_ab = sum_{k,n} w f Re(conj(B_an) B_bn)`, with
`B = P^H X`, in the channel order of `uspp::channel_layout` (projector `i`,
then `m = -l..l`). Each projector column is
`(-i)^l Y_lm(q) beta_i(|q|) e^{-i q.tau_I} / sqrt(Omega)`. The PAW one-centre
term uses the same occupancies.

For an operation `S = {R|t}` (`x' = R x + t`) with atom image `J = S(I)`,
let `D(R)` be the block-diagonal real-harmonic rotation over the channels,
with one `D^l(R)` per projector. Then:

1. **Covariance:** the rotated state `psi'(r) = psi(S^-1 r)` at `k' = R k`
   has `rho^J(psi') = D(R) rho^I(psi) D(R)^T`. The Bloch phase of a
   lattice-vector shift cancels in the bilinear form. Improper operations
   carry `(-1)^l` through `D^l`.
2. **Reconstruction:** an irreducible-k run must form
   `rho^J_sym = (1/|G|) sum_S D(R_S) rho^{S^-1(J)} D(R_S)^T`. This must
   equal the becsum of the full star.
3. **Idempotence:** symmetrizing an already symmetric becsum changes nothing.
4. **Time reversal:** `psi*` at `-k` gives the same real becsum, so the
   `Re` step is exact and pairing needs no extra operation.
5. **Spin:** for collinear runs, each spin channel is symmetrized
   separately. An operation with `SpinAction::Swap` must map the up block to
   the down block. That case is not covered by the local tests below.
6. **PAW:** `D^PAW` is a function of the becsum, so a symmetric becsum gives
   a symmetric `D^PAW`, provided the one-centre energy is invariant under
   `rho -> D rho D^T`. On the Lebedev angular grid this holds only to the
   quadrature accuracy. It must be measured, not assumed (section 4, item 3).

## 3. Local controls added now

File `crates/dft-physics/tests/uspp_symmetry_covariance.rs`. It runs in
0.09 s in debug and is part of `scripts/check.sh`. It uses BAANDI's own
pieces:
- `NonlocalOperator` projectors;
- `accumulate_becsum`;
- `dft_geometry::symmetry::detect`;
- the real-harmonic `D^l` and `cartesian_rotation` already used by the DFT+U
  symmetrizer.

Fixture: a synthetic ultrasoft UPF with projectors l = 0, 1, 2 (9 channels
per atom) in a two-atom diamond cell, Fd-3m.
- The group has 48 operations: 24 improper and 24 that swap the atoms, so
  fractional translations are included.
- General k = (0.13, -0.21, 0.07), 48 plane waves, 3 deterministic
  non-symmetric bands.
- Gate: 1e-12 relative to the largest becsum entry.

Results (Mac, debug, origin/main `ffbe9f2d` plus this change). Errors are
relative to the largest becsum entry; controls must exceed 1e-3.

| test | result | control | control result |
|---|---|---|---|
| Covariance (invariant 1), every operation and atom | 1.45e-15 | transposed D | 9.27e-01 |
| Full star against symmetrized representative (invariant 2) | 3.07e-16 | identity atom map | 1.63e-01 |
| | | no improper parity | 6.20e-02 |
| | | unsymmetrized representative | 7.84e-01 |
| Idempotence (invariant 3) | 8.58e-16 | | |
| Time reversal (invariant 4) | 3.63e-16 | | |

The detector's atom permutation is also checked against the image computed
from the positions.

Lesson pinned by the test: the transposed `D` gives the right full-group
average (4.9e-16). Since `D(R)^T = D(R^-1)` and the group sum also visits
`S^-1` (here with the same atom map), a full-mesh comparison alone cannot
fix the orientation of `D`. An implementation must also pass the
per-operation covariance check.

The fail-closed controls already on main are unchanged:
- `paw_scf` covers the PAW crystal density group on the k driver, and
  `augmented_runs_reject_mesh_group_symmetry_on_every_driver` (PAW and USPP,
  both drivers).
- `uspp_cli` and `paw_cli` cover `symmetry.mode = "auto"`.

What these controls do not cover:
- no SCF;
- no augmentation density `n_aug(G)` and no `D^eff`;
- no PAW one-centre terms;
- no spin swap;
- no MPI distribution;
- no real UPF file.

They pin the conventions (channel order, `(-i)^l` phase, orientation of `D`,
atom map, parity, time reversal) that every later stage relies on.

## 4. Gates for a future implementation (not run here)

An implementation (Wigner-D symmetrization of becsum, then `n_aug`, `D^eff`
and `D^PAW`) must pass all of the following before any symmetry claim:

1. **The controls above**, unchanged, plus a test that calls the
   implementation's own symmetrizer: its output on a representative becsum
   equals the full-star becsum (gate 1e-12 relative). A transposed or
   parity-free variant must fail.
2. **Augmentation density:** `n_aug(G)` from the symmetrized becsum
   transforms as a scalar field: `n_aug(R G) = e^{-i (R G).t} n_aug(G)`, to
   1e-12 relative. It must also equal the full-star `n_aug`.
3. **PAW one-centre:** measure `|E_1c(D rho D^T) - E_1c(rho)|` and the
   matching `D^PAW` covariance over the group on the Lebedev orders in use,
   then set the gate from that measurement. A non-invariant grid is a
   finding, not a reason to loosen the SCF gates.
4. **Matched full-mesh SCF oracle (synthetic, local or H200 with approval):**
   - Systems: synthetic USPP and PAW on
     - fcc two-atom (Oh);
     - the ADR 0050 tetrahedron (-43m, no inversion, so time reversal
       matters);
     - a hexagonal cell with a screw axis;
     - collinear Fermi-Dirac.
   - Arms:
     - full mesh with symmetry off (the oracle);
     - irreducible mesh with the mesh group;
     - irreducible mesh with the crystal group (each with time reversal).
   - Same cutoffs, grid, bands, threshold and start.
   - Gates: |dE| <= 1e-10 Ha (free energy for FD), max |dF| <= 1e-6 Ha/Bohr,
     max |dsigma| <= 1e-8 Ha/Bohr^3, becsum atom by atom <= 1e-10.
   - Perturbed cells: a subgroup-lowering displacement (same gates), and a P1
     cell with symmetry auto that is bit-identical to symmetry off.
   - Forces and stress of the symmetrized state against SCF finite
     differences, using the S4a and S4b protocols.
5. **Real-file oracle (dev08, owner approval):** rerun the S4c Si, MgO, GaN
   and Fe inputs with symmetry on in both BAANDI and QE 7.6. Compare with the
   S4c symmetry-off records under the S4c gates. Only forces, stress and
   relative energies are claimed; absolute PBE PAW energies stay unvalidated
   (DEF-BAANDI-003).
6. **Scope discipline:** each combination that is not lifted keeps its named
   rejection and test. DFT+U, solvation, embedding, response and relaxation
   with spin or FD each need their own gate.

## 5. Limits of this change

- Docs and tests only: no engine, CLI, tolerance, evidence or README change.
  The NC baseline and the paper-pinned SHA are untouched.
- No remote compute. All numbers above come from the local debug test run.
- When this note was first merged (PR #214), the PAW one-centre invariance,
  `n_aug` covariance and spin-swap handling were specified, not tested.
  Section 6 records what was closed afterwards.

## 6. Reconciliation on main `927b6ee8` (2026-12-10)

Written by: claude-main

Crystal symmetry for USPP/PAW is still not enabled. The guards of PR #211
are unchanged.

**Closed by local synthetic tests (no SCF):**

| spec item | test | worst error | controls (must fail) |
|---|---|---|---|
| becsum covariance and full star (section 3) | `uspp_symmetry_covariance.rs`, PR #214 | 1.45e-15, 3.07e-16 | transposed D 9.27e-1; identity atom map 1.63e-1; no parity 6.20e-2 |
| gate 3: PAW one-centre E and `D^PAW` per operation | `paw_one_center.rs`, PR #215 | dE 3.1e-15; D covariance 2.5e-15 (L194, LDA and PBE) | missing off-diagonal factor 1.1e-1; transposed D at least 1.7e-2 |
| gate 2: `n_aug` and `int V Q` (`D^eff`) per operation | `augmentation_density_and_potential_integrals_are_covariant_per_operation` (this change) | `n_aug` 1.21e-15; `D^eff` 3.97e-15; contraction 2.09e-15 (48 ops, 339 G) | transposed D 2.48e-1 (28 ops with R^2 != 1); identity atom map 4.76e-1 (24 ops) |
| gate 2: full-star `n_aug` | `augmentation_density_of_the_full_star_is_a_symmetric_scalar_field` (this change) | invariance 5.34e-16; vs symmetrized 3.55e-16 | unsymmetrized representative 4.62e-1 |

All errors are relative to the largest entry. Gates are 1e-12 (round-off
only, exact identities). These pin conventions in BAANDI's own
`AugmentationTables`. They do not run a symmetrizer, because none exists.

**Energy accuracy, kept separate.** Recomputed from
`tests/reference/uspp-paw/s4c-oracles-2026-12-08/summary.json` (BAANDI
free energy minus QE 7.6 `etot`). The values match the table in the
preflight note to its printed digits.

- **Absolute energy:**
  - USPP: 1.5e-7 to 1.4e-5 Ha per cell. Recorded, not a gate.
  - PBE PAW: 5.7e-4 to 3.4e-3 Ha per cell. **Not validated.** The same
    offset appears for `d` and `ds` to 1e-6 Ha.
  - The ADR 0067 decision (option A) still holds: absolute PAW is accepted
    only on LDA (1.2e-6 to 1.4e-6 Ha per atom) and on the one-centre
    oracle. PBE PAW absolute energy against QE is recorded, not gated
    (DEF-BAANDI-003).
- **Relative energy** (`ds` minus `d`, same code, same files): at most
  1.6e-7 Ha in all 8 cases. The QE energy changes themselves are 2.9e-5
  to 1.0e-3 Ha. No relative-energy gate was pre-registered, so this is
  recorded as consistent, not as a passed gate.
- **Forces and stress** (the S4c gates, 16/16 pass): forces at most
  2.30e-5 Ha/Bohr raw and 1.06e-6 with BAANDI's mean force removed.
  Stress at most 1.30e-7 Ha/Bohr^3.
- All S4c runs use symmetry off on the full k mesh, so none of these
  numbers is a symmetry result.

**Provenance note.** The S4c `summary.json` records the BAANDI commit as
`unknown`, because the binary was built from `git archive`. The README in
that directory names the commit (`41a8cea4`) and the binary sha256. Use
those.

**Still open, all blocked on owner decisions:**

1. The symmetrizer itself and gates 1 and 4: an implementation decision,
   on hold.
2. Spin-swap handling inside a real symmetrizer. Section 7 now pins the
   convention, but no symmetrizer exists yet.
3. The real-file symmetry-on oracle (gate 5). It needs dev08, with owner
   approval.
4. Warm-start relaxation of augmented runs.
5. ADR 0067 Accepted.
6. An absolute PBE PAW energy claim. Blocked by DEF-BAANDI-003: neither
   code has been shown to be radial-mesh converged.

## 7. Guards and conventions added after the reconciliation (2026-12-10)

Written by: claude-main

Crystal symmetry for USPP/PAW is still not enabled. This section adds one
fail-closed guard and two tests.

- **Force/stress guard.** `forces::validate` is the check that
  `dft_engine::forces` and `stress::frozen_stress` both run first. It now
  rejects a non-empty `ForceState::symmetry` when any species is ultrasoft
  or PAW.
  - Before this change, an engine caller could pass a symmetry list with an
    augmented state, and both calls succeeded. The test shows this: with the
    guard disabled it fails.
  - The CLI could not reach this path, because `symmetry.mode = "auto"` is
    already rejected there.
  - Norm-conserving states never take the new branch.
  - Test: `augmented_forces_and_stress_reject_a_symmetry_list` in
    `dft-engine/tests/uspp_paw_derivatives.rs`. It covers USPP on the k
    driver, PAW on the k driver and PAW on the Fermi-Dirac driver, and
    checks that the same states without a symmetry list still evaluate.
- **Spin exchange (PAW one-centre).** Test:
  `paw_onecentre_spin_exchange_operations_swap_d_per_spin`. It applies an
  operation with `SpinAction::Swap`: `rho'_up = M^T rho_down M` and
  `rho'_down = M^T rho_up M`, on a magnetized state (`|rho_up - rho_down|`
  of 8.0e-2).
  - Operations: E', C4z', C3[111]' and inversion', with LDA (PW) and PBE on
    L194.
  - Largest `|dE|`: 2.7e-15.
  - Largest error of `D'` against the swapped and rotated `D`: 2.5e-15.
  - Largest relative change of the contraction: 1.1e-14.
  - Control (rotation without the spin exchange): 1.8e-2 to 1.9e-2.
  - Gates: 1e-12, and the control must exceed 1e-3.
  - At the becsum level the exchange only swaps which spin block is which,
    so no separate becsum test is added.
- **Unsupported sections in the CLI.** Test:
  `augmented_unsupported_sections_fail_closed_by_name` in
  `dft-cli/tests/paw_cli.rs`. Under `baandi validate`, these sections are
  rejected by name by `validate_uspp_scope`, both for genuine PAW and for
  the same file read as ultrasoft: `[bands]`, `[nscf]`, `[hubbard]`,
  `[solvation]`, `[phonon]`, `[md.bomd]` and `[rpa]`.
  - Two cases are left out, because another check answers first:
    - `[dispersion]`: rejected for lack of the D3 build feature, so the
      result would depend on the build.
    - The fixed chemical potential: it needs `[solvation]`, which this
      scope rejects first.
  - The `baandi phonon` and `baandi md` paths also reject USPP/PAW files
    directly.


## 8. First symmetrizer building block (2026-12-11)

Written by: claude-main

Crystal symmetry for USPP/PAW is still **not enabled**. Nothing in the SCF,
force, stress, relaxation or CLI path calls the new code. The PR #211 and
#224 guards and the symmetry-off defaults are unchanged.

**Convention audit (main `d20cc3aa`).** Every convention the symmetrizer
needs was already pinned on main, and they agree:

- Atom map: `SymmetryOperation::atom_permutation[a] = S(a)` for
  `x' = R x + t` modulo lattice vectors. `detect` builds it this way, and
  `uspp_symmetry_covariance.rs` checks it against positions. Lattice and
  fractional translations enter the becsum only through this map, because
  the Bloch phase cancels in the bilinear form.
- Channel order: `uspp::channel_layout` (projector `i`, then `m = -l..l`).
  Blocks are packed per atom, row-major, as in `accumulate_becsum`.
- `D(R)`: block-diagonal, with one real-harmonic `D^l(R)` per projector
  (`hubbard::rotation::real_harmonic_rotation`). The Cartesian `R` comes
  from `cartesian_rotation`. Inversion parity `(-1)^l` is carried by
  `D^l(R)` itself. Orientation: `rho^{S(I)} = D rho^I D^T` (section 3).
- Hermiticity: the becsum is real symmetric. USPP `Q`/`D^eff` and the PAW
  one-centre `D`/energy are covariant under the same `D` (section 6), so
  a symmetric becsum feeds symmetric downstream terms. Those terms are not
  symmetrized separately.
- Spin exchange (`SpinAction::Swap`) and antiunitary operations: no
  symmetrizer path has been verified for them, so they are **rejected**.

**Code.** `dft_physics::uspp::symmetry`:

- `channel_rotation(ls, R)`.
- `BecsumSymmetrizer::new(lattice, atom_ls, operations)` and
  `symmetrize(packed)`. This is the pure group average
  `rho^J = (1/|G|) sum_S D(R_S) rho^{S^-1(J)} D(R_S)^T` for one spin
  channel. Its output is mirrored, so it is exactly symmetric.

It fails closed on any of:

- spin swap or an antiunitary operation;
- an empty set, a missing identity, a duplicate, or a set not closed under
  composition;
- a broken permutation, or an image atom with another channel layout;
- `l > 3`, or a non-orthogonal Cartesian rotation;
- a becsum of the wrong length, not finite, or not symmetric.

Hardening after the #225 pre-merge review:

- `channel_rotation` and `BecsumSymmetrizer::new` check every `l <= 3`
  and at most 1024 channels per atom, with checked sums, before any
  dimension arithmetic or allocation. `l = usize::MAX` returns `Err`;
  it used to panic.
- `channel_rotation` itself rejects a non-finite or non-orthogonal `R`.
  A shear used to be accepted.
- An empty `ls` (an atom without projectors) gives the explicit `0 x 0`
  rotation, and `0 x 0` becsum blocks.
- The integer group arithmetic is exact:
  - the determinant is computed in `i128`;
  - compositions are computed in `i128` and checked back into `i32`;
  - a composition outside `i32` returns `Err` instead of overflowing.
- Tests: `channel_rotation_rejects_shears_extreme_l_and_oversize_layouts`
  and `symmetrizer_rejects_extreme_layouts_and_integer_overflow_without_panicking`.

**Tests (Mac, debug).** Gate: 1e-12 relative. A control passes when its
error exceeds 1e-3.

`tests/uspp_becsum_symmetrizer.rs` (6 tests, 0.06 s) uses synthetic blocks
on two cells:
- hcp, P6_3/mmc: 24 ops, 12 of which swap the atoms with a fractional
  translation; non-orthogonal lattice;
- a cubic cell with two species, Pm-3m: 48 ops, different layouts, `l` up
  to 3.

| property | worst | control |
|---|---|---|
| identity group | bit-identical | |
| `D(R1 R2) = D(R1) D(R2)` | 1.33e-15 | reversed order 1.73 |
| `D(R^-1) = D(R)^T`; orthogonality | 5.6e-16; 1.3e-15 | |
| inversion `D = (-1)^l` | 6.7e-16 | |
| translation group `{E, T}`: atom average | 0 | |
| invariance of the output (hcp / cubic) | 1.9e-15 / 1.1e-15 | unsymmetrized input 1.51 / 1.84 |
| idempotence | 1.3e-15 | |
| trace per projector pair; charge `sum q rho` | 2.3e-15; 9.3e-15 | |
| hcp invariance with the identity atom map | | 0.57 |
| the 13 rejection cases | all rejected by name | |

`uspp_symmetry_covariance.rs` gains
`implementation_symmetrizer_reproduces_the_full_star_becsum`. This is
gate 1 of section 4, run with the implementation on diamond (48 ops).

| check | result |
|---|---|
| vs full star of rotated wavefunctions | 3.07e-16 |
| vs the test's own average | 1.23e-16 |
| idempotence | 1.10e-15 |
| per-operation covariance of `channel_rotation` | 1.45e-15 |

Controls: identity atom map 0.163, transposed `D` 0.927, parity-free `D`
0.736.

**Future gates, separate changes, none run here:**

1. **Wiring (local):** irreducible-k becsum, then `symmetrize`, then
   `n_aug`, `D^eff` and `D^PAW` in the k driver and the electronic driver,
   for nonmagnetic runs only. Collinear spin is symmetrized per channel,
   and only while every operation has `SpinAction::Identity`. Spin swap
   and magnetic groups stay rejected until they have their own verified
   path.
2. **Matched synthetic SCF (local, or H200 with owner approval):** the
   section 4 item 4 matrix on the same synthetic UPF. Arms: full mesh with
   symmetry off; the mesh group; the crystal group. Gates:
   `|dE| <= 1e-10` Ha, becsum `<= 1e-10`, forces `<= 1e-6` Ha/Bohr, stress
   `<= 1e-8` Ha/Bohr^3. The #224 force/stress guard is lifted only in the
   change that passes these.
3. **Independent negative controls in every SCF gate:** a transposed `D`,
   an identity atom map, a parity-free `D` and an unsymmetrized becsum must
   each break the agreement with the full mesh. Also, a P1 cell with
   `symmetry = auto` must be bit-identical to symmetry off.
4. **Same-UPF real-file oracle (dev08, owner approval):** S4c Si, MgO and
   GaN (nonmagnetic), symmetry on against symmetry off in BAANDI. It also
   needs a matched QE 7.6 symmetry-on run with identical inputs. Claimed:
   forces, stress and relative energies. Absolute PBE PAW energies stay
   unvalidated (DEF-BAANDI-003). Fe (magnetic) waits for item 1's spin
   path.

## 9. SCF wiring, unpolarized only (2026-12-11)

Branch `claude-main/uspp-paw-sym-scf` on main `27ae0c42`. Item 1 of the
section 8 list, nonmagnetic part only, with a local synthetic gate.

**What changed.**

- `refscf/uspp.rs`: `install_symmetry` builds a `BecsumSymmetrizer` from the
  prepared operations. The projector table orders atoms by species (in
  `input.potentials` order) and then by input order; the atom permutations
  of the prepared group refer to input order and are translated. `augment`
  replaces the k-summed becsum by its group average before `n_aug` and,
  for PAW, before `D^PAW` and the one-centre ledger use it. The engine-level
  "crystal symmetry not supported" rejection is removed.
- `refscf/k_driver.rs`, `refscf/electronic.rs`: both drivers install the
  symmetrizer after the density symmetry workspace is built. A spin-
  polarized augmented run with symmetry fails closed ("supported on
  unpolarized runs only"). Seeded starts stay rejected.
- Still rejected: collinear spin, the dual grid with symmetry, seeded
  starts, forces and stress (the #224 guard), and the CLI
  (`symmetry.mode = auto` with USPP/PAW is still refused at input
  validation). The CLI is opened only after the real-file oracle (section 8
  item 4).
- A hidden, process-global test control (`becsum_symmetry_control`: skip the
  average, identity atom map, parity-free rotations) exists for the negative
  controls only.

**Why the average matters for PAW only.** `n_aug` is linear in becsum and
covariant, and the soft density is projected onto the group after `augment`,
so for USPP the projected density already carries the average and `D^eff`
depends only on the potential. Skipping the average therefore cannot change
a USPP state; a wrong average (wrong atom map or rotation) does, because its
`n_aug` is not the image of the right one. PAW `D^PAW[rho_ij]` and the
one-centre energy depend on rho_ij directly, so skipping the average is
visible there.

**Gate (H200, 4 pinned cores, Rust 1.99.1 offline, debug build).**
Synthetic USPP-limit and PAW datasets of `paw_scf.rs`, LDA (SLA PZ).

| test | fixture | result |
|---|---|---|
| Fermi-Dirac driver, USPP | slab cell (two atoms, polar sites, mirror swaps them), MP 2x2x1 (3 of 4 k), 5 / 20 Ha, 14 bands, theta 0.01 Ha, grid 12x12x24 | mesh and crystal group: \|dF\| 1.4e-13 Ha; \|d aug\| 5.2e-9 (full-mesh floor 1.7e-9) |
| Fermi-Dirac driver, PAW | same | \|dF\| 1.3e-13 Ha; \|d aug\| 3.7e-9; max \|d rho_out\| 5.8e-9 |
| controls, USPP | same | skip: 5.2e-9 (no change, as derived); identity atom map 1.1e-4; parity-free 1.1e-4 |
| controls, PAW | same | skip 1.4e-3; identity atom map 5.9e-3; parity-free 5.9e-3 |
| k driver (fixed occupations), USPP | fcc one atom, a = 12 Bohr, z = 2, MP 2x2x2 (3 of 8 k), 4 / 16 Ha, gap 0.087 Ha on the full mesh | \|dE\| 2.7e-14 Ha |
| k driver, PAW | same | \|dE\| 3.6e-14 Ha, gap 0.076 Ha |
| spin + symmetry | both kinds, both drivers | rejected |

Gate rule: \|dF\| or \|dE\| <= 1e-10 Ha against the full-mesh symmetry-off
run with the same FFT grid (taken from the symmetry run), cutoffs, bands,
threshold and start. Wrong averages must miss by more than 1e-6; skip must
miss on PAW and must not change USPP by more than 1e-6. Also run on H200:
`cargo fmt --check`, `cargo clippy -p dft-engine --all-targets -D warnings`,
and the `paw_scf` (14 passed, 4 ignored), `uspp_scf`, `uspp_paw_derivatives`
and dft-engine lib `uspp`/`symmetry` tests, all exit 0.

**Findings on the way (not caused by this change).**

1. *Too few bands on a symmetric start.* fcc diamond-like fixture, 10 bands,
   Fermi-Dirac: the symmetry run converged to a state 1.15e-2 Ha (USPP) and
   9.4e-3 Ha (PAW) above the full mesh. Its Gamma spectrum lacked the
   doubly degenerate state at 0.653 Ha that the full mesh found. With 14
   bands both runs give the same spectrum and agree to 1e-13 Ha. The first
   three maps agreed to 1e-7 Ha, so the wiring was not at fault. A
   symmetric start subspace can miss a whole irreducible representation that
   the full mesh picks up through numerical noise. The coverage check did
   not flag it at 10 bands. The eigensolver start and coverage rule should
   be looked at separately; NC did not show it on this fixture.
2. *Fixed occupations on a degenerate HOMO.* The diamond-like fcc fixture
   with z = 2 per atom (two occupied bands) has a partly filled Gamma p
   triplet and paired X bands. The full-mesh k-driver reference broke the
   cubic symmetry (split Gamma levels, 3e-3 to 8e-3 Ha below the symmetric
   state). That is a legitimate lower fixed-occupation state, not a symmetry
   bug, and the gate now asserts a positive full-mesh gap first.
3. *NC on a shifted mesh.* On the fcc fixture with an MP 2x2x2 mesh shifted
   by one half, NC symmetry on missed the full mesh by 7.1e-5 Ha in a first
   run and by 1.9e-5 Ha at 3 Ha cutoff with 10 bands, while the unshifted
   mesh agrees to 1e-13 Ha. NC code is untouched by this change. It was
   run with 10 bands only, so finding 1 is not yet excluded; it needs its
   own look (band count first, then the irreducible weights or the group
   of a shifted mesh).

**Not done here.** Transposed-`D` control; P1 cell with symmetry auto
bit-identical to symmetry off (the P1 fixture failed the band-coverage check
at 10 bands for both arms); collinear spin; the dual grid; forces and
stress; the CLI; the real-file oracle (section 8 item 4, dev08, needs
owner approval).

## 10. Follow-up of the #226 review (2026-12-11)

Evidence: `tests/reference/uspp-paw/sym-scf-2026-12-11/`. Synthetic and
unpolarized only. Every number below comes from bounded H200 runs (4 pinned
cores, debug build) unless marked otherwise.

### 10.1 The augmented 10-band Fermi-Dirac counterexample

Test: `ten_band_counterexample_isolation` (`paw_scf.rs`, `#[ignore]`). Same
inputs and tolerances as section 9 finding 1: fcc fixture, MP 2x2x2
unshifted, 3 / 12 Ha, FFT 12^3, theta 0.01 Ha, threshold 1e-13 Ry. One
factor is varied at a time. H200 command:
`cargo test -p dft-engine --test paw_scf -- ten_band_counterexample_isolation --ignored --nocapture --test-threads=1`.

| dataset start | arm | 10 bands F (Ha) | Gamma states of the 14-band full mesh missing |
|---|---|---|---|
| USPP, atomic s,p | full mesh, symmetry off | -5.035306172189 (25 maps) | none |
| USPP, atomic s,p | crystal group / mesh group | -5.023801943213 (12 maps) | 0.65291 x2 (doublet), and states above |
| USPP, atomic s,p | crystal group, average skipped | -5.023801943213 | same as above |
| USPP, atomic s,p | crystal group, 14 bands | -5.035306172189 | none |
| USPP, PP_PSWFC emptied (kinetic start) | crystal group / mesh group / skipped | -5.035306172189 (14 maps) | none |
| PAW, atomic s,p | crystal / mesh group | -4.316693413634 | the whole Gamma spectrum shifted |
| PAW, atomic s,p | crystal group, average skipped | -4.326076391813 | none (2.1e-5 Ha off: unsymmetrized rho_ij) |
| PAW, PP_PSWFC emptied | crystal / mesh group | -4.326097727642 | none (full mesh -4.326097727642) |
| NC (no PP_PSWFC) | every arm | -4.379702411906 | none |

Coverage misses were 0 and every arm converged. Residuals are in the log.

**Reading.**
- With the start built from the dataset's atomic s and p orbitals, the
  10-band symmetry run converges to a state without the doubly degenerate
  Gamma level. This happens with or without the becsum average and with
  either group.
- The same dataset with PP_PSWFC emptied gives a lowest-kinetic
  plane-wave start. With that start the symmetry run at 10 bands
  reproduces the full mesh to 1e-12 Ha.
- So the factor is the start subspace under an exactly symmetric operator,
  not this wiring. With a symmetrized density the Hamiltonian commutes with
  the group. Davidson expansion by the kinetic preconditioner also preserves
  irreducible components. A representation that is absent from the start
  therefore never enters. The full mesh lets it in through the asymmetry of
  its unsymmetrized density (25 maps instead of 11). The PAW
  skipped-average arm escapes for the same reason.
- This is a general symmetry-path risk, not specific to USPP/PAW: an NC
  dataset with atomic orbitals and few empty bands could hit it too. It
  needs its own ticket, for example a symmetry-breaking or
  kinetic-completed start, or a per-representation coverage check. It is
  not fixed here.

Not done: a seeded random start. This path does not read
`free_electron_initial_guess`, so the first run's "seeded" arm was
identical to the default (kept as
`isolation-run1-seeded-arm-ineffective.log`).

### 10.2 P1 symmetry on against symmetry off (`*_p1_symmetry_matches_symmetry_off`)

The section 9 "skewed" fixture is P-1, not P1 (|G| = 2, inversion). A third
atom at (0.37, 0.88, 0.02) makes it P1, and the test asserts |G| = 1. The
unshifted 2x2x2 mesh has only time-reversal-invariant points, so the k list
stays the full mesh.

| case | \|dF\| (Ha) | bitwise equal |
|---|---|---|
| USPP P1, without and with time reversal | 1.2e-14 | no |
| PAW P1, without and with time reversal | 1.6e-13 | no |

Bitwise equality does not hold, because the identity projector's FFT round
trip changes the last bits of the density. The gate is \|dF\| <= 1e-10 Ha.
The P-1 arm was added to the test after these runs and has not been run
yet.

### 10.3 Transposed Wigner-D at SCF level (`*_transposed_wigner_d_is_detected`)

**Why the slab fixture cannot be used.** Reindexing the complete group sum
by g -> g^-1 shows that transposing every D while keeping the atom map gives
the same average whenever every site permutation is its own inverse. This
holds for any group with at most two sites, fourfold axes included. On the
section 9 slab the transposed control changed F by exactly 0, so no
positive fixture with two sites asserts transpose detection.

**The discriminating fixture.** A tetragonal P4 cell with four atoms on
general positions forming one fourfold orbit; the site permutations are
4-cycles. The detected group has |G| = 8 with 4 operations of order > 2,
and 3 of 4 k points.

| kind | production \|dF\| (Ha) | transposed D | identity atom map |
|---|---|---|---|
| USPP | 3.1e-13 | 2.7e-4 | 3.2e-4 |
| PAW | 3.7e-13 | 4.1e-4 | 4.6e-4 |

**Check added after these runs (not yet run).** Before the SCF arms, the
test now asserts two things on the detected group:
- some site permutation is not an involution;
- the production and the transposed `BecsumSymmetrizer` give different
  site blocks for a p_x seed on site 0 (max element > 1e-3).

A three-site C3 orbit, with p_x -> p_y -> p_z and expected error 1/3, would
be an equivalent closed-form fixture. It is recorded as an option, not
implemented.

### 10.4 Real-file oracle (prepared, not launched)

**Harness.** `crates/dft-engine/tests/uspp_paw_symmetry_real.rs`
(`#[ignore]`, reads UPF files from `BAANDI_SYM_REAL_UPF_DIR`). The QE decks
come from `tests/reference/uspp-paw/sym-scf-2026-12-11/tools/mk_sym_decks.py`.

**Cases.** uspp-si, paw-si, uspp-mgo, paw-mgo, uspp-gan, paw-gan, all on
ideal S4c structures, PBE from the files, unpolarized, fixed occupations,
nbnd = nelec/2 + 4, unshifted MP 2x2x2.

**Limits.**
- Single grid only, because the dual grid is still rejected with symmetry.
  ecutrho stays at the S4c value and ecutwfc = ecutrho / 4 (80 to 150 Ry,
  above S4c's 40 to 60 Ry).
- No displaced or strained geometries, and no Fe (collinear spin is
  excluded).
- The gate is BAANDI symmetry on against the BAANDI full mesh,
  \|dE\| <= 1e-10 Ha.
- QE symmetry on against nosym, and BAANDI minus QE, are information only
  (the PBE PAW one-centre offset of DEF-BAANDI-003 stays).
- The QE decks take BAANDI's dense FFT grid through the `<NR1..3>`
  placeholders.

**Resource estimate (not measured).**
- Basis: about 2,000 to 5,000 plane waves per k, 8 to 28 bands, 3 to 8 k
  points.
- Compute: 12 BAANDI runs (sym and full for each case) in release mode,
  plus 12 QE runs. Expected under one hour on 8 dev08 cores; disk under
  1 GB.
- Needs: the S4c UPF set on dev08 (sha256 in `s4c-oracles-2026-12-08/dev08/upf.sha256`) and owner approval.

**Compile status.** The harness has not compiled successfully yet. The last
H200 build failed on one type error (`Atom::new(s, ..)` with `s: &&str`).
The fix is in the source but has not been compiled. The same build error
stopped the clippy gate. `paw_scf` passed 18 tests with 5 ignored, and fmt
passed.

### 10.5 Shifted-mesh NC (separate control, not a regression of #226)

The NC mismatch on the half-shifted mesh (section 9 finding 3) is untouched
by this branch and stays a separately tagged control. It was seen only at
10 bands. Section 10.1 shows a band-count and start-subspace effect on the
symmetric path, so that factor must be excluded before any further
conclusion; the next step is the same run with 14 bands.

### 10.6 P4 USPP 12-band discrepancy: start-subspace isolation (EC2)

**Run.** Test `p4_twelve_band_start_isolation` (`#[ignore]`), on f785aa38
plus the diagnostic overlay (source tar sha256 `f1d6138b…9b39`, overlay
`0040e011…93a6`).
- Machine: EC2 x86_64, Rust 1.99.1 debug build, cores 0-3. Test binary
  `paw_scf-4377c698812b9113`, sha256 `0d94f044…9207`.
- Log: `ec2-logs/start-isolation-f785aa38.log`.
- Fixed inputs: nbands 12, the P4 USPP fixture, 3 / 12 Ha, FFT [15,15,9],
  threshold 1e-13 Ry, theta 0.01 Ha.

**Reproduction.** Same F as the earlier EC2 runs, to all printed digits:

| arm | F (Ha) |
|---|---|
| symmetry off, 12 bands | -2.6265915819915 |
| symmetry on, 12 bands | -2.6266425127234 |
| symmetry off, 16 bands (control) | -2.6266425127239 |

**Start subspace.** Both arms build the Gamma start the same way: 16
atomic columns, then Rayleigh-Ritz with the start Hamiltonian, keeping
the lowest `nbands` vectors. Results:
- The 12-band Gamma start is bitwise identical for the full and the
  irreducible k list.
- The plain-metric weight of the missing state (Gamma 0.65531 Ha, taken
  from the converged 16-band run) is 4.9e-17 in the 12-band start and
  2.5e-3 in the 16-band start.
- The 16-band start spans the whole 16-column atomic space, so it contains
  the 12-band start.

**Trajectories.** The two 12-band arms follow the same per-map free energy
to about 1e-9 Ha through map 9, both at -2.6265915820, a self-consistent
state without the 0.655 level.
- *Symmetry off:* stays there and stops at map 12. Final Gamma residuals
  are at most 1.2e-3 (top band) and 4.7e-5 below it, with no coverage
  miss.
- *Symmetry on:* moves at map 10 to -2.6266425011 and converges at map 19
  with the 0.655 level present (occupation 0.020).

**What is shown.**
- The 12-band start has no component on the missing state, and it is the
  same start in both arms.
- With a start orthogonal to a state and an operator that keeps it
  orthogonal, the eigensolver cannot find that state. Both arms stay in
  the same wrong state until map 9.
- The 16-band start contains the 12-band start and adds the component
  (2.5e-3), and the state is then found. That separates the start
  subspace from the band count as the entry point of the state.
- The full and irreducible lists build the same start, so the symmetry
  wiring of #226 does not cause the discrepancy.

**What is not shown.**
- Why the symmetry-on arm escapes at map 10 while the symmetry-off arm
  does not. Likely round-off growth along a different path; H200's
  symmetry-off run also escaped. Not traced.
- The D-coupling direction was not tracked, and residuals were logged only
  for the final map.

**Classification.** A general start-completeness defect, not a #226 defect:
- The k start keeps the lowest Ritz vectors of the atomic space and can
  drop a whole symmetry component of a partly occupied state.
- The coverage check does not see it (0 misses), because it only judges
  the states that were found.

Same mechanism as section 10.1. No fix here: a change to the general start
path is product scope beyond #226 and needs its own ticket and its own
multi-system evidence. Candidates: keep the full atomic span, add a
symmetry-breaking complement, or add a per-representation coverage check.
The 16-band fixture stays a control, not a fix.

### 10.8 Real-UPF parity on EC2 (2026-12-11)

**Method.** The section 10.4 harness ran unmodified at bb294cf8 on all six
S4c cases (USPP and PAW: Si, MgO and GaN). The UPF files match the S4c
hashes. Settings: PBE, unpolarized, fixed occupations, unshifted 2x2x2.

**Gate result.** All six pass the locked gate: both arms converged, and
|dE| ranges from 8.9e-15 to 2.2e-12 Ha.

**Diagnostics** (companion rerun; information, not a gate):
- No missing states between the arms.
- Equal gaps on both arms, and no unconverged bands.
- PAW GaN: levels agree to only 3.2e-7 Ha and augmentation charges to
  1.4e-6. The energy still agrees, because its error is quadratic in the
  density error.

**QE 7.6** (same files and grid; separate evidence):
- QE symmetry on and off agree at print resolution.
- The BAANDI minus QE offsets equal the known S4c offsets: USPP 3e-7 to
  1.4e-5 Ha, PAW 5.7e-4 to 3.4e-3 Ha (DEF-BAANDI-003).

Record: `tests/reference/uspp-paw/sym-scf-2026-12-11/ec2-realupf/README.md`.

### 10.9 Real-UPF P1 parity and the three-site C3 p-channel control (EC2, 2026-12-12)

Run on `main` `da501d8a` plus test code only (`uspp_paw_symmetry_real.rs`); no engine change, gates unchanged.

- **P1 on real files** (cases `uspp-si-p1`, `paw-si-p1`: three Si atoms on general positions, |G| = 1 asserted, 8 of 8 k): |dE| 0 (USPP) and 2.8e-14 Ha (PAW), gate 1e-10 Ha.
- **Three-site C3 control** (`real_upf_c3_p_channel_negative_control`): the option of section 10.3, implemented on a conventional MgO cell displaced to exact C3 symmetry, with two 3-site orbits.
  - The closed-form precheck gives exactly 1/3 for the transposed D and for the identity atom map, on all three p components, for both kinds.
  - SCF production against the full mesh: 1.2e-12 Ha (USPP) and 6.1e-12 Ha (PAW).
  - Controls detected: 9.4e-6 Ha (USPP) and 1.23e-5 Ha (PAW).
  - A first Si3 C3 fixture was dropped because its full-mesh reference did not converge (gapless under fixed occupations).
- **Synthetic tests on the same head:** the P-1 arm and the transposed-D precheck listed above as not yet run have now run.
  - P-1: |dF| 3.9e-13 Ha (USPP) and 7.3e-14 Ha (PAW).
  - Transposed-D precheck: 0.5 on both kinds.

Record: `tests/reference/uspp-paw/sym-scf-2026-12-11/ec2-c3-p1-2026-12-12/README.md`.

## 11. Forces and stress with symmetry, unpolarized single grid (2026-12-13)

Written by: claude-main (lane B). Ticket: `tickets/USPP-PAW-SYM-DERIVS.md`.
Base: `main` `b6df0274`. Evidence:
`tests/reference/uspp-paw/sym-derivs-2026-12-13/README.md`.

### 11.1 Scope lifted

Forces and frozen-Miller stress of USPP and PAW runs with crystal symmetry
(mesh group, reduced k mesh) are accepted for **unpolarized,
fixed-occupation runs on a single density grid**, in the engine
(`forces::validate`) and in the CLI (`symmetry.mode = "auto"`). Everything
else stays rejected, by name:

| combination with symmetry | engine (`forces::validate`) | CLI (`Config::validate_uspp_scope`) |
|---|---|---|
| collinear spin | rejected (state is not `ElectronicState::Fixed`) | rejected: "collinear spin" |
| Fermi-Dirac occupations | rejected | rejected: "Fermi-Dirac occupations" |
| dual density grid (`ecutrho > 4 ecutwfc` or a smooth grid) | rejected | rejected: "a dual density grid"; not validated by these gates |
| relaxation | n/a | rejected: "relaxation" (lane A owns seeded starts) |
| Pulay cutoff scan | n/a | rejected: "Pulay cutoff scan" |
| crystal density group | rejected for every class (unchanged) | n/a (`density_group = "mesh"` default) |
| DFT+U, solvation, embedding, NSCF/bands/DOS, MPI-specific USPP paths | unchanged (rejected as before) | unchanged |

The dual grid is not validated by the gates of section 11.3 and stays
rejected; lifting it needs the same gates on a dual-grid fixture.

### 11.2 What changed in the derivative pass

1. **Becsum.** The derivative pass accumulates `rho_ij` from the
   irreducible k points (weights summed to the full mesh) and then replaces
   it by its Wigner-D group average `rho^J = (1/|G|) sum_S D(R_S) rho^{S^-1(J)}
   D(R_S)^T` (`forces::symmetrized_occupancy`, the same `BecsumSymmetrizer`,
   operations, atom map and test controls as the SCF; `refscf::uspp`
   now builds both through one function). It is used for `D^PAW[rho]`, the
   augmentation force and the augmentation stress. With an empty symmetry
   list the occupancy is returned unchanged (bit-identical).
2. **Records.** The nonlocal-plus-overlap records (`<beta|psi>` products
   with `D^eff - eps q`) stay per irreducible k point; they are linear in the
   orbital set, so the assembled force is symmetrized afterwards with the
   atom map and the rotation (`forces::symmetrize`) and the stress with
   `R sigma R^T` (`stress::symmetrize`), as for NC.
3. **Antisymmetric-part check.** For an augmented state with symmetry the
   1e-10 Ha/Bohr^3 antisymmetric-part check runs on the group average of the
   raw stress (the full-star tensor): the raw tensor summed over the
   irreducible k points alone need not be symmetric, only its star average
   is. NC and symmetry-off states are unchanged. Under the negative controls
   of section 11.3 the averaged tensor keeps an antisymmetric part of about
   7e-9 Ha/Bohr^3 and the check rejects the stress.
4. The #224 guard now rejects an augmented state with symmetry only when it
   is spin-polarized, Fermi-Dirac, or on a dual grid.

### 11.3 Gates on EC2 (real files, 2026-12-13)

Pre-registered (section 8 item 2, section 4 item 4), unchanged: both arms
converged, `|dE| <= 1e-10` Ha, becsum atom by atom `<= 1e-10`,
`max |dF| <= 1e-6` Ha/Bohr, `max |dsigma| <= 1e-8` Ha/Bohr^3. Arms share
files (GBRV USPP, PSlibrary PAW, SHA-256 in the evidence README), cutoffs,
FFT grid (taken from the symmetry run), bands, threshold, verification and
start; the symmetry arm uses the mesh group on the 2x2x2 mesh. Test:
`dft-engine/tests/uspp_paw_symmetry_derivatives_real.rs`.

| case | thr (Ry) | grid | \|G\| | k sym/full | \|dE\| Ha | becsum | max\|dF\| Ha/Bohr | max\|dsigma\| Ha/Bohr^3 | max\|F\| | max\|sigma_offdiag\| |
|---|---|---|---|---|---|---|---|---|---|---|
| uspp-si-distorted | 1e-13 | 30^3 | 12 | 4/8 | 0 | 1.6e-15 | 5.5e-16 | 2.2e-17 | 1.94e-2 | 8.8e-5 |
| paw-si-distorted | 1e-13 | 30^3 | 12 | 4/8 | 3.6e-14 | 6.0e-12 | 3.4e-14 | 6.4e-16 | 1.95e-2 | 8.9e-5 |
| uspp-si-strained | 1e-13 | 30^3 | 8 | 5/8 | 0 | 8.6e-16 | 5.9e-16 | 2.4e-17 | 9.1e-3 | 1.8e-4 |
| paw-si-strained | 1e-13 | 30^3 | 8 | 5/8 | 2.8e-14 | 1.8e-12 | 4.0e-13 | 3.6e-15 | 9.2e-3 | 1.8e-4 |
| uspp-mgo-distorted | 1e-19 | 25^3 | 6 | 4/8 | 8.5e-14 | 3.0e-12 | 5.3e-12 | 1.2e-12 | 3.8e-3 | 1.8e-4 |
| paw-mgo-distorted | 1e-19 | 25^3 | 6 | 4/8 | 1.1e-13 | 8.0e-11 | 9.2e-12 | 1.7e-13 | 3.8e-3 | 1.9e-4 |
| uspp-mgo-c3 | 1e-20 | 36^3 | 3 | 4/8 | 2.8e-13 | 2.0e-13 | 1.6e-13 | 2.4e-15 | 1.5e-2 | 1.8e-6 |
| paw-mgo-c3 | 1e-20 | 36^3 | 3 | 4/8 | 0 | 5.7e-11 | 5.6e-12 | 1.4e-13 | 1.5e-2 | 1.8e-6 |

All pass. **Threshold finding (not a gate change).** At the 1e-13 Ry SCF
threshold the MgO becsum differences miss the 1e-10 gate while energy,
forces and stress pass by orders of magnitude: mgo-distorted 2.9e-10
(USPP) and 2.9e-8 (PAW), PAW C3 1.2e-7. The cause is convergence of the
**full-mesh** arm: its own becsum departs from its group average by 3.1e-10
(PAW mgo-distorted) and 3.7e-8 (PAW C3) at 1e-13, while the symmetry arm is
symmetric by construction. Scans (max |d becsum|, in brackets the
full-mesh self-asymmetry):

| case | 1e-13 | 1e-15 | 1e-16 | 1e-17 | 1e-18 | 1e-19 | 1e-20 | 1e-21 |
|---|---|---|---|---|---|---|---|---|
| paw-mgo-distorted | 2.9e-8 | 3.8e-9 (3.1e-10) | | 1.9e-10 (8.8e-12) | | 8.0e-11 (9.0e-12) | | |
| paw-mgo-c3 | 1.2e-7 (3.7e-8) | | 2.5e-9 (1.2e-9) | 8.2e-10 (3.5e-10) | 3.2e-10 (5.8e-11) | 1.07e-10 (1.3e-11), 600 it.; not converged in 200 | 5.7e-11 (1.1e-11), 1000 it. | not converged in 1000 |

The fixtures therefore run at 1e-20 Ry with up to 1000 SCF iterations on
both MgO cells and both arms; the gate is unchanged. Distorted MgO first ran
at 1e-19 Ry (the table above). On the prospective merge with main
`e74c2b99`, which contains the generalized-Davidson change of PR #257, PAW
distorted MgO at 1e-19 Ry gave max |d becsum| 2.03e-10 (full-mesh
self-asymmetry 8.9e-12; dE 1.1e-13 Ha, dF 3.2e-12 Ha/Bohr, d sigma 1.5e-13
Ha/Bohr^3). A paired run on one host, one thread per pinned core, same UPF
files and inputs, showed the cause: this branch alone 7.965e-11 (twice,
bit-identical to the original record), this branch plus only PR #257
2.033e-10, the merge 2.033e-10 (twice). At 1e-20 Ry: this branch 6.0e-11,
the merge 5.5e-11. PR #257 moves where the SCF stops, not the symmetry
operation, and the 1e-19 margin (0.8 of the gate) was too small; both MgO
cells now use the C3 setting. Evidence:
`tests/reference/uspp-paw/sym-derivs-2026-12-13/out9/`. The
becsum gate is the tightest of the four and on PAW it is SCF-threshold
limited, close to the convergence floor (1e-21 Ry does not converge).

**Negative controls (C3 MgO, SCF and derivative pass under the control).**

| kind | control | end-to-end max\|dF\| (gate ratio) | derivative-only max\|dF\| | stress | \|dE\| Ha |
|---|---|---|---|---|---|
| USPP | TransposeD | 3.08e-5 (30.8x) | 3.9e-3 | rejected: antisymmetric norm 6.9e-9 > 1e-10 | 9.2e-6 |
| USPP | IdentityAtomMap | 3.08e-5 (30.8x) | 3.9e-3 | rejected: antisymmetric norm 6.9e-9 > 1e-10 | 9.2e-6 |
| PAW | TransposeD | 2.65e-5 (26.5x) | 8.2e-3 | rejected: antisymmetric norm 3.5e-9 > 1e-10 | 1.3e-5 |
| PAW | IdentityAtomMap | SCF refused (negative XC density, -6.5e-3 Bohr^-3) | 8.2e-3 | derivative-only: rejected, antisymmetric norm 3.8e-9 | n/a |

The PAW controls ran at 1e-13 Ry (`out5`; detection does not depend on the
threshold; the production arm of that run passes forces and stress and
misses becsum, as in the scan).

For USPP both controls give the same numbers on this fixture (the
closed-form precheck of section 10.9 gives exactly 1/3 for both). The stress under a
control is not compared with the gate: the averaged tensor keeps an
antisymmetric part and `frozen_stress` refuses it.

**Finite differences of the symmetry-on energy** (si-distorted, the group
re-detected at every displaced or strained geometry and restricted to the
operations that permute the frozen grid; frozen Miller set):

| kind | force atom 2 x: analytic / FD (h = 1e-3) / diff | gate | stress xy: analytic / FD (h = 5e-4) / diff (Richardson diff) | gate |
|---|---|---|---|---|
| USPP | -1.9391164647e-2 / -1.9391155572e-2 / 9.1e-9 | 1e-6 | 8.8263113379e-5 / 8.8263297783e-5 / 1.8e-10 (7.6e-12) | 1e-7 |
| PAW | -1.9494814816e-2 / -1.9494808505e-2 / 6.3e-9 | 1e-6 | 8.9072840978e-5 / 8.9073021628e-5 / 1.8e-10 (1.2e-11) | 1e-7 |

The displaced geometries keep |G| = 2 (6 k), the strained ones |G| = 4 (6 k).

**CLI end to end** (`baandi run` TOML, `symmetry.mode = "auto"` against
`"off"`, forces and stress, si-distorted, explicit grid 30^3, 12 density
operations, 4/8 k): USPP |dE| 0, max|dF| 5.5e-16, max|dsigma| 2.2e-17;
PAW |dE| 3.6e-14, max|dF| 3.4e-14, max|dsigma| 6.4e-16; augmentation
terms present in both per-term tables.

**MPI.** The EC2 box has Open MPI 4.1.2 (`/usr/lib64/openmpi`), so
`dft-cli --features mpi` was built (separate target dir) and the CLI
si-distorted input (`symmetry.mode = "auto"`, forces and stress, 4 of 8 k,
12 operations) was run with `mpirun -np 1` and `-np 2` under
`BAANDI_REFSCF_K_POOLS` = off (distributed plane-wave layout), on (2 pools)
and auto (chose 2 pools). Against `-np 1`:

| kind | arm | \|dE\| Ha | max\|dF\| Ha/Bohr | max\|dsigma\| Ha/Bohr^3 |
|---|---|---|---|---|
| USPP | np2, pools off | 7.1e-15 | 3.1e-17 | 4.6e-18 |
| USPP | np2, pools on / auto | 5.3e-15 | 2.7e-16 | 4.2e-18 |
| PAW | np2, pools off | 6.4e-14 | 2.3e-14 | 3.0e-16 |
| PAW | np2, pools on / auto | 5.0e-14 | 1.0e-14 | 5.3e-16 |

Not bit-identical across rank counts (the documented rounding class of the
pool and distributed layouts); every difference is below 1e-12 relative
(largest relative energy difference 1.4e-15). The `-np 1` energies equal
the threads-only CLI run to the printed 13 digits. Pools on and auto are
bit-identical to each other, and a second independent run of all eight
arms (same binary, same rank and pool counts) was bit-identical to the
first. Not run: more than 2 ranks, MgO or C3 under
MPI.

**Identity.** With an empty symmetry list `symmetrized_occupancy` returns
its input and the antisymmetric check is unchanged, so symmetry-off
augmented results are bit-identical; NC states never reach the new code
(no augmented species). Regression suites on the same tree: `paw_scf`,
`uspp_scf`, `refscf_forces`, `uspp_paw_derivatives` (guard test), `forces`,
`grid_symmetry`, `paw_cli`, `uspp_cli`, `uspp_paw_derivatives_cli`, all
pass (release, EC2).

### 11.4 Limits and open questions

- Dual density grid, collinear spin, Fermi-Dirac and relaxation with
  symmetry stay rejected; each needs its own gates.
- The `USPP-S4` ticket lists tighter symmetry gates (forces <= 1e-8,
  stress <= 1e-9) than section 8 item 2. Every case above also meets those
  (largest force difference 9.2e-12, stress 1.2e-12), but the gate applied
  is the one of section 8.
- The becsum gate needs 1e-20 Ry SCF thresholds on the MgO fixtures
  (up to 1000 iterations), close to the convergence
  floor (see above). An absolute 1e-10 becsum gate for PAW is therefore
  marginal; whether it should become relative to the largest entry (3.4 on
  PAW C3) is an open question for the owner. The gate was not changed.
- Fixture note: a first Si fixture with the atoms at 0 and 0.262 (1, 1, 1)
  made the bond-centre inversion non-symmorphic (translation 131/500); the
  symmetry-compatible FFT grid became about 500^3 and the run aborted on a
  2 GB allocation (an earlier unbounded run reached about 40 GB RSS on
  EC2). The fixtures are centred on the inversion centre. The grid choice
  for such a translation is a usability limit of `compatible_fft_grid`, not
  of this change.
