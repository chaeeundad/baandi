# USPP/PAW crystal symmetry: preflight (2026-12-09)

Status: preflight only. Crystal symmetry for ultrasoft (USPP) and PAW runs is
**not implemented** and stays rejected. This note harvests the S4 evidence,
lists what fails closed, records one engine guard added here, and
pre-registers the regressions a later symmetry stage must pass. It makes no
production symmetry claim. Related: ADR 0067
([`docs/decisions/0067-uspp-paw.md`](../decisions/0067-uspp-paw.md), still
Proposed), ADR 0050 (symmetry and time reversal),
[`uspp-paw-plan.md`](uspp-paw-plan.md).

Written by: claude-main

## 1. Harvest of the S4 evidence (no new runs)

Source: `tests/reference/uspp-paw/s4c-oracles-2026-12-08/summary.json`
(QE 7.6 on dev08, same UPF files, PBE, symmetry off on both sides; QE
evaluated the full k mesh, BAANDI paired k with -k). Re-checked on
origin/main `beb16b0e`: `tools/compare.py --check summary.json` exits 0
(`VALIDATION PASS: 16 runs, all checks`); `scripts/tests/test_s4c_oracle_compare.py`
6/6 OK.

**Forces and stress: validated against QE within the gates in the 16
tested runs.** The gates are 1e-4 Ha/Bohr for forces and 1e-5 Ha/Bohr^3 for
stress. The largest raw force difference is 2.30e-05 Ha/Bohr; with BAANDI's
mean (egg-box net force) removed it is 1.06e-06. The largest stress
difference is 1.30e-07 Ha/Bohr^3.

**Energies.** Each difference is BAANDI minus QE, per cell. For Fermi-Dirac
the comparison uses the free energy: QE's total includes -TS, and BAANDI's
`total_energy_ha` for Fe differs from QE by the smearing term, about 3.4e-3 Ha.

| case | absolute d / ds (Ha) | relative ds - d (Ha) | status |
|---|---|---|---|
| USPP Si | 1.41e-06 / 1.40e-06 | -3.6e-09 | absolute agrees closely; not a gate |
| USPP MgO | 3.0e-07 / 1.5e-07 | -1.5e-07 | same |
| USPP GaN | 1.40e-05 / 1.40e-05 | -1.0e-08 | same |
| USPP Fe (F) | 6.39e-06 / 6.38e-06 | -9.5e-09 | same |
| PAW Si | 1.305e-03 / 1.306e-03 | 1.6e-07 | absolute **not validated** |
| PAW MgO | 5.655e-04 / 5.655e-04 | 5.8e-08 | absolute **not validated** |
| PAW GaN | 3.442e-03 / 3.442e-03 | 6.0e-08 | absolute **not validated** |
| PAW Fe (F) | 2.456e-03 / 2.456e-03 | 2.2e-08 | absolute **not validated** |

The PAW absolute offset is the subject of DEF-BAANDI-003. A likely
explanation is the radial-mesh discretization of QE's PBE PAW one-centre
term, but this is not established, and neither code was shown to be
mesh-converged. The relative energy (ds - d) agrees to 1.6e-07 Ha in the
tested cases. That is consistent with the force and stress agreement, but
no energy gate was pre-registered for it.

**Lean L5** (`formal/BaandiMath/BaandiMath/UsppPaw.lean`): passes
`scripts/check_lean.sh` on dev08 with Lean 4.36.0. Every listed theorem
depends only on `propext`, `Classical.choice` and `Quot.sound`, including
`generalized_hellmann_feynman`, `uspp_force_kernel`,
`projector_derivative_form`, `paw_uspp_limit` and `overlap_pos_def`; see
`tests/reference/uspp-paw/s4c-oracles-2026-12-08/lean/check_lean.filtered.log`.
These are exact algebraic identities, not floating-point results.

**ABINIT 10.8.3** gives no number here: it rejects UPF ultrasoft files and
accepts UPF2 only for norm-conserving pseudopotentials (exit 14).

## 2. Inventory of the unsupported combinations

Fail-closed layers for USPP/PAW plus symmetry, in input order:

1. **CLI config** (`Config::validate_uspp_scope`): rejects
   `symmetry.mode = "auto"` for any augmented species, whatever the density
   group (`mesh` or `crystal`). `validate_density_grid` rejects auto
   separately whenever a dual grid is on. Tested in `uspp_cli`
   `uspp_outside_the_s2_scope_fails_closed_by_name` and `paw_cli`
   `paw_outside_the_s3_scope_fails_closed_by_name`.
2. **Engine options** (`refscf::uspp::validate`, through `refstart`): rejects
   `crystal_density_group`, DFT+U, solvation/GC-DFT, embedding, the mixed
   basis, more than two spin channels and the strict reference path. It does
   **not** see a mesh-group preparation, where `crystal_density_group` is
   false.
3. **k driver** (`k_driver::run_continuation`): rejects any prepared
   symmetry and any seeded (warm) start for augmented runs.
4. **Spin/FD driver** (`electronic::run_continuation`): **gap found and
   closed here.** Before this change, a PAW run with a mesh-group
   `Prepared` (crystal group off) and no dual grid ran through
   `electronic::run_prepared` with an irreducible k list and no Wigner-D
   symmetrization of `rho_ij`. The CLI cannot produce this, because layer 1
   rejects it, but the public engine API could. The fix is a fail-closed
   check for prepared symmetry on augmented runs, mirroring the k driver.
   Regression: `dft-engine --test paw_scf
   augmented_runs_reject_mesh_group_symmetry_on_every_driver`, which covers
   PAW and USPP on both drivers with ecutrho = 4 ecutwfc, so that the
   dual-grid guard cannot mask the result. It failed before the fix: the PAW
   spin/FD run returned Ok.

Other combinations that stay rejected for USPP/PAW are unchanged:
- relaxation with spin or Fermi-Dirac occupations;
- warm (seeded) starts: relaxation uses a fresh SCF per step;
- bands, DOS, NSCF, response, RPA, cRPA, subspace;
- DFT+U, solvation, GC-DFT, embedding, mixed basis, dispersion;
- non-collinear spin and spin-orbit.

What is available: time-reversal pairing of a k mesh with
`symmetry.mode = "off"` (the default for a `kgrid`; `basis.ktime_reversal`).
It is a reduced k list with no symmetry preparation, and S4c used it.

## 3. Regressions

### Added now (local, synthetic datasets, no physics claims)

- `augmented_runs_reject_mesh_group_symmetry_on_every_driver` (described
  in section 2).
- `dft-engine --test uspp_paw_derivatives
  augmented_time_reversal_pairing_matches_the_full_mesh` (`#[ignore]`,
  release).
  - Setup: skewed P1 cell (two atoms at general positions); 3x3x1
    Gamma-centred mesh, 9 points against 5 after pairing.
  - Cases: USPP LDA fixed; USPP LDA Fermi-Dirac; PAW LDA fixed; PAW PBE
    collinear Fermi-Dirac at fixed moment 2.
  - Compared: energy (free energy for FD), forces and frozen-Miller stress.
  - Gates, pre-registered from the ADR 0050 bounds: |dE| <= 1e-10 Ha,
    max |dF| <= 1e-6 Ha/Bohr, max |dsigma| <= 1e-8 Ha/Bohr^3.
  - Result (H200, release, 2026-12-09):
    - USPP LDA fixed: |dE| 7.1e-15 Ha, max |dF| 4.3e-15 Ha/Bohr, max |dsigma| 8.9e-17 Ha/Bohr^3.
    - USPP LDA FD: 1.4e-14, 1.1e-15, 5.6e-17.
    - PAW LDA fixed: 3.5e-14, 3.2e-08, 2.1e-10.
    - PAW PBE collinear FD: 8.9e-16, 3.6e-16, 4.3e-18.

    All pass. The PAW LDA fixed force difference (3.2e-08) is far above the
    roughly 1e-15 of the other cases but 30 times below the gate. It is
    consistent with the SCF threshold (5e-13 Ha) acting on a less tightly
    converged density, but this was not investigated.
  - Purpose: it covers the one k-reduction that augmented runs already use
    in production. Before this, it was covered only indirectly, by QE (full
    mesh) against BAANDI (paired).

### Pre-registered for the future symmetry stage (not run, not implemented)

A later stage that adds Wigner-D symmetrization of `rho_ij` (and of the PAW
one-centre occupancies) must pass, before any symmetry claim:

1. **Symmetry on against off, high-symmetry cells.** Synthetic USPP and PAW
   on fcc two-atom (Oh/Td), the ADR 0050 tetrahedron (-43m, no inversion,
   so TR matters), a hexagonal cell with a screw axis (nonsymmorphic), and
   collinear Fermi-Dirac. Full mesh with symmetry off against the irreducible
   mesh with crystal + TR. Gates as in section 3: |dE| <= 1e-10 Ha,
   |dF| <= 1e-6 Ha/Bohr, |dsigma| <= 1e-8 Ha/Bohr^3. In addition, `rho_ij`
   symmetrized must equal `rho_ij` from the full mesh atom by atom, to
   1e-10.
2. **Perturbed cells.** (a) A displacement that lowers the group to a
   subgroup (for example along [111] in fcc, keeping C3v): symmetry on
   (subgroup) against off, same gates. (b) A strained, displaced P1 cell
   with symmetry auto must detect only the identity and be bit-identical to
   symmetry off. (c) The analytic forces and stress of the symmetrized state
   must match SCF finite differences, using the same protocol as the S4a and
   S4b tests.
3. **Fail-closed coverage stays.** Every combination in section 2 that the
   stage does not lift keeps a named rejection and its test.
4. **Real-file check (dev08, owner approval needed).** The S4c Si, MgO, GaN
   and Fe inputs with symmetry on in both BAANDI and QE, compared with the
   S4c symmetry-off records under the same gates. Not run here.

## 4. What remains

- Implementing crystal symmetry for USPP/PAW: Wigner-D symmetrization of
  `rho_ij`/becsum and the PAW occupancies, plus the gates above. Owner
  decision; currently on hold.
- Warm-start relaxation of augmented runs.
- Moving ADR 0067 from Proposed to Accepted (owner decision).
- The stale stage labels in the rejection messages (`USPP (S2)`,
  `in USPP-S3`, `(stage S4/S5)`) are cosmetic and are left unchanged here.
