# #226 follow-up on EC2: real-UPF P1 parity and the three-site C3 p-channel control (2026-12-12)

Spec: `docs/roadmap/uspp-paw-symmetry-spec.md` section 10.9. Gates are the frozen ones of sections 10.2 to 10.4 and were not changed.

**Inputs**
- Host: EC2, Amazon Linux 2023, x86_64, rustc 1.99.1 (user-local toolchain), release build, cores 4-7 only, one thread per test process.
- Source: GitHub `main` at `da501d8af5c7823d543b6e3fe214b67784f55acb` (clean) plus this change, which only edits `crates/dft-engine/tests/uspp_paw_symmetry_real.rs` (test code; no engine change). Final diff sha256 prefix `1129857a`.
- Test binaries (final source): `uspp_paw_symmetry_real-57d18a7560ede395` sha256 `bc4a85a3ba276eef2ddc6cb38ea33929850b7ccf3e1465aa13c7549221f80402`; `paw_scf-37d04cddf95569f1` sha256 `233130f41ad3d4f8ced7b8bea17fcc0027b70227ae6e413f8bfd768a9cb7be61`.
- The P1 runs used the first version of the diff (`cf5cbeab`); the P1 cases and the P1 gate code were not edited afterwards (later edits only touched the C3 fixture and rustfmt layout).
- UPFs (not committed), sha256 checked against `upf-expected.sha256` of the 10.8 record (`sha256sum -c` OK):
  - `si_pbe_v1.uspp.F.UPF` `2c4b1bce…c316`, `Si.pbe-n-kjpaw_psl.1.0.0.UPF` `8f630aad…d39e`;
  - `mg_pbe_v1.4.uspp.F.UPF` `84a2ce99…ccbf`, `o_pbe_v1.2.uspp.F.UPF` `0640f61f…ea41`;
  - `Mg.pbe-spnl-kjpaw_psl.1.0.0.UPF` `c6420b82…810a`, `O.pbe-n-kjpaw_psl.1.0.0.UPF` `6d4f573d…ccc0`.
- Settings: PBE from the files, unpolarized, fixed occupations, single grid (ecutrho = 4 ecutwfc), unshifted 2x2x2 MP, nbands = electrons/2 + 4, threshold 1e-12 Ry, same grid on both arms.
- Cutoffs are below the S4c values (P1 Si: ecutrho 160 Ry; C3 MgO: 240 Ry). These are within-code parity checks, not accuracy claims.

## 1. P1 symmetry on against symmetry off on real files

Three Si atoms on general positions in a cubic cell (a = 10.2612 Bohr); |G| = 1 asserted. The unshifted mesh holds only time-reversal-invariant points, so both arms use all 8 k.

| case | grid | \|G\| | k sym/full | E_sym (Ha) | E_full (Ha) | \|dE\| (Ha) | gate (≤ 1e-10) |
|---|---|---|---|---|---|---|---|
| USPP Si3 P1 | 45^3 | 1 | 8/8 | -14.1261720065342 | -14.1261720065342 | 0 (print resolution) | pass |
| PAW Si3 P1 | 45^3 | 1 | 8/8 | -69.8193894057442 | -69.8193894057443 | 2.8e-14 | pass |

Augmentation charges are equal to 12 digits on both. Logs: `out/*-si-p1.{log,jsonl}`.

## 2. Three-site C3 p-channel negative control (real files)

**Fixture.** Conventional rock-salt MgO (8 atoms, a = 4.212 Å) with small chiral displacements that keep only the threefold axis [111] through the origin. The three face-centred Mg and the three edge-centred O each form one 3-site orbit (p_x -> p_y -> p_z). One Mg and one O sit on the axis. Asserted: |G| = 3, both rotations act as 3-cycles on both orbits and fix the axis atoms, and the mesh reduces (4 of 8 k).

**Why C3.** With two sites, or with a group of involutions, a transposed D is hidden by the group sum (spec 10.3): those fixtures only test the sign (phase) of each block. A 3-cycle tests the direction of the rotation.

**Closed-form precheck** (symmetrizer only, the file's own O channels, a diagonal seed on one p component of site 0). Expected max |production − control| = 1/3 for both controls.

| kind | p component 0, 1, 2: transposed D | identity atom map |
|---|---|---|
| USPP | 0.333333333333333 (all three) | 0.333333333333333 (all three) |
| PAW | 0.333333333333333 (all three) | 0.333333333333333 (all three) |

**SCF arms** (k driver, grid 40^3, 36 bands). Gate: production matches the full mesh, both converged and |dE| ≤ 1e-10 Ha; each control misses it by more than 1e-6 Ha.

| kind | full mesh E (Ha) | production \|dE\| | transposed D \|dE\| | identity atom map \|dE\| | result |
|---|---|---|---|---|---|
| USPP | -315.7369762963969 | 1.2e-12 | 9.4e-6 | 9.4e-6 | pass |
| PAW | -366.6160381630980 | 6.1e-12 | 1.23e-5 | 1.23e-5 | pass |

All arms converged. Logs: `out/*-mgo-c3.log`.

**Observation (not a gate).** For USPP the two controls give the same energy to every printed digit (-315.7369668822348 Ha); for PAW they differ by 9e-12 Ha. The prechecks show the two controls produce different site blocks, so the agreement is in the converged energy, not in the symmetrizer. It is recorded, not explained here.

**Superseded first fixture** (`out-superseded/`, kept for the record). Three Si atoms on one C3 orbit in the cubic cell:
- With (0.10, 0.35, 0.60), an arithmetic progression, the group is 6 and the assertion stopped the test at once.
- With (0.10, 0.27, 0.61), |G| was 3 and the precheck gave 1/3. But the full-mesh reference did not converge in 200 maps (fixed occupations on a gapless Si3 cell), so its SCF arms are not evidence.
- The fixture was replaced by insulating MgO; the gate was not changed.

## 3. Synthetic #226 tests on the same head (release, with output)

`paw_scf` filters `p1_symmetry_matches_symmetry_off` and `transposed_wigner_d_is_detected`: 4 passed. This includes the two items spec 10.2/10.3 list as "not yet run": the P-1 arm and the transposed-D precheck.

| test | USPP | PAW |
|---|---|---|
| P1 without / with time reversal, \|dF\| | 3.1e-14 / 3.1e-14 | 2.3e-14 / 2.3e-14 |
| P-1 (\|G\| 2), \|dF\| | 3.9e-13 | 7.3e-14 |
| P4 precheck: max \|production − transposed\| (s–p_x seed) | 0.5 | 0.5 |
| P4 production / transposed D / identity atom map, \|dF\| | 7.8e-13 / 3.2e-4 / 3.2e-4 | 4.6e-13 / 4.0e-4 / 4.6e-4 |
| slab, transposed vs production (information) | 0 | 0 |

None of the runs was bitwise equal; the gate is \|dF\| ≤ 1e-10 Ha. Log: `out/synthetic.log`.

**Other checks (EC2, same tree):** `cargo fmt --all -- --check` passes after rustfmt was applied to the test file; `cargo clippy --release -p dft-engine --all-targets -- -D warnings` exits 0.

**Not done:** QE comparison of the new fixtures (within-code gates only); spin, the dual grid, forces/stress and the CLI stay rejected with symmetry as before.
