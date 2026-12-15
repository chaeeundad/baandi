# out9: distorted MgO threshold after PR #257 (2026-12-13/14, EC2)

Written by: claude-main (lane B).

## 1. Failed receipt (kept): `merge-e74c2b99-thr1e-19-failed/`

Prospective merge of main `e74c2b99` (#252) and this branch at `41b3d1e9`
(merge commit `89dc41b3`, tree `5aab6b2b`), fixture threshold 1e-19 Ry.
Only `paw-mgo-distorted` failed. Its max |d becsum| was 2.0326e-10, against
the unchanged absolute gate of 1e-10. Both arms converged, and every other
quantity passed: |dE| 1.1e-13 Ha, dF 3.2e-12 Ha/Bohr, d sigma 1.5e-13
Ha/Bohr^3, and full-mesh self-asymmetry 8.9e-12.

## 2. Paired A/B on one host: `ab/`

Script `ab/claude-main-ab258.sh`, summary `ab/ab.log`. Every run used the
same settings:

- case `paw-mgo-distorted` only, harness defaults of 41b3d1e9 (200 Ry, 25^3
  grid, 12 bands, 1e-19 Ry);
- PSlibrary 1.0.0 Mg/O PAW UPF files, SHA-256 in `ab.log`;
- one process per pinned core, `RAYON_NUM_THREADS=1`;
- rustc 1.99.1, release profile, default features.

The builds:

- **A:** `41b3d1e9`. Its test binary has the same sha256 (`aa74abff…`) as the
  one of the original `out8` record, so it is a bit-for-bit rebuild.
- **B:** merge `89dc41b3`.
- **C:** `41b3d1e9` plus a cherry-pick of PR #257 (`ae467bf4`, the
  generalized-Davidson occupied-residual guard). The local commit is
  `72dfac9b` and was not pushed.

| run | threshold | max \|d becsum\| | dF Ha/Bohr | d sigma Ha/Bohr^3 | pass |
|---|---|---|---|---|---|
| A1, A2 | 1e-19 | 7.965e-11 (= out8) | 9.2e-12 | 1.7e-13 | yes |
| B1, B2 | 1e-19 | 2.033e-10 | 3.2e-12 | 1.5e-13 | no |
| C1 | 1e-19 | 2.033e-10 | 3.2e-12 | 1.5e-13 | no |
| A, 1000 it. | 1e-20 | 6.011e-11 | 7.6e-12 | 9.5e-14 | yes |
| B, 1000 it. | 1e-20 | 5.488e-11 | 1.9e-12 | 6.9e-14 | yes |

Reading the table:

- Repeated runs are bit-identical.
- C equals B in every printed digit, so PR #257 alone causes the change, and
  #252 and the other main commits play no part.
- The difference shrinks when the threshold is tightened, and the full-mesh
  self-asymmetry stays at 9e-12. The miss is therefore SCF stopping error,
  not symmetry.
- Conclusion: distorted MgO now uses the C3 MgO setting (1e-20 Ry, at most
  1000 iterations). The gate is unchanged.

## 3. Committed tree on current main: `merge-1c6120fc-thr1e-20/`

Main `1c6120fc` (includes #218 and #208) merged with this branch at
`898e2b26`. Merge commit `935a2188`, tree `e3c13414`. The merge has no
conflicts: `forces.rs`, `stress.rs` and `config.rs` auto-merged, and #208's
DFT+U force guard rejects symmetry.

Real-UPF gates (`real2.sh`, harness defaults, binary sha256 in `real2.log`):

| run | outcome |
|---|---|
| six Si/MgO cases (`cases.jsonl`) | all pass; paw-mgo-distorted becsum 5.488e-11, uspp-mgo-distorted 1.8e-12 |
| PAW C3 MgO, 1e-20 Ry (`paw-mgo-c3.jsonl`) | pass, becsum 5.40e-11 |
| USPP C3 MgO + controls | pass; both controls detected (force 30.8x the gate) |
| PAW C3 controls at 1e-13 Ry | TransposeD 26.5x the force gate; IdentityAtomMap SCF refused. As in `out5`, the production arm misses becsum only at this loose threshold, by design (rc 101 expected) |
| FD of the symmetry-on energy | pass |
| `uspp_paw_symmetry_real` | 2/2 pass |
| `uspp_paw_symmetry_cli_real` (USPP, PAW) | pass |
| `uspp_paw_bands_cli` (#252, include-ignored) | 3/3 pass |

The CI-equivalent check (`ci-equiv-summary.log`) ran on base `1c6120fc`,
tier `full`, with `CARGO_PROFILE_DEV_DEBUG=0` and `CARGO_INCREMENTAL=0`:

- `scripts/check.sh full` rc 0: build, test, fmt, clippy, production-check
  and production-clippy all PASS;
- 246 binaries, 1877 passed, 0 failed;
- the python CI checks (scope, agent guide, README translations and evidence)
  rc 0.
