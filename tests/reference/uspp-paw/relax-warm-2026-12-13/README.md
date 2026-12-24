Written by: claude-main

# USPP-RELAX-WARM evidence (2026-12-13)

Opt-in warm start of USPP/PAW fixed- and variable-cell relaxation
(`[relax] augmented_warm_start`, ticket `tickets/USPP-PAW-RELAX-WARM.md`,
ADR 0067 USPP-RELAX-WARM amendment). Branch
`claude-main/uspp-paw-relax-warm`, base origin/main `b6df0274`.

No UPF file is part of this record. The real GBRV USPP and PSlibrary 1.0.0
PAW datasets were read on the EC2 validation host (read-only directory
`<REAL_UPF_DIR>`). SHA-256 of the files used:

| file | sha256 |
|---|---|
| si_pbe_v1.uspp.F.UPF | 2c4b1bce6f4e3fa41dd4381f20760fe142399a42784b697712339d0b6b31c316 |
| mg_pbe_v1.4.uspp.F.UPF | 84a2ce998da82ed0d4e82253bbad1ee281cae4c3001fceba688e54f450c096bf |
| o_pbe_v1.2.uspp.F.UPF | 0640f61fa934269f2500e1cb91f01e48c1d0c3c4ce924f62c2ab35567cfdea41 |
| Si.pbe-n-kjpaw_psl.1.0.0.UPF | 8f630aadb55097e3b456a4a7c49b0aabafb5c4b8ef586ff15fe247f98361d39e |
| Mg.pbe-spnl-kjpaw_psl.1.0.0.UPF | c6420b82107b1fe96a798a0232093dacb0e0917dbb49bccbff5f845525b2810a |
| O.pbe-n-kjpaw_psl.1.0.0.UPF | 6d4f573d1f5d8fab1d334ed76fefbac21fdbb2c406af7f85ab8c6aab0e84ccc0 |

## Host, tree, binaries

- Host: EC2 validation host (x86_64 Linux, 64 vCPU, shared), pinned to cores
  4-7 (`taskset -c 4-7`, `CARGO_BUILD_JOBS=4`), Rust 1.99.1 (pinned
  toolchain), release profile for the gates, `ulimit -v 16000000` on the
  gate jobs.
- Tree: `b6df0274` plus the lane diff `patch-final.diff`, sha256
  `d32eacdf9d8908c1ca968a54e2c689ed1c35fccafb3d48d5b899aca688f53158` (all code,
  tests, docs and the ticket; this evidence directory was added afterwards
  and contains no code).
- `dft-cli` release binary of that tree: sha256
  `13e19d132c14ce9d699d25b3293940cfe3afe157bfaaa93bc1ea40582449b6a9`;
  baseline binary of `b6df0274`: `5671fdef33de9d4903319463a6595512079749c452991e0b6444813135f6f301`.
- Test binaries (sha256 prefix): engine `uspp_paw_relax_warm` `e9c05c7e75f03296`,
  CLI `uspp_paw_relax_warm_cli` `5f1afc779b4b99e1`.

## Commands

`tools/final.sh` (exact script; `tools/env.sh` sets the toolchain, target and
temp directories; `$U` is the read-only UPF directory):

```
cargo fmt --all -- --check
cargo test --release -p dft-engine --test uspp_paw_relax_warm --no-run
cargo test --release -p dft-cli --test uspp_paw_relax_warm_cli --no-run
# CLI boundary (G5), from crates/dft-cli:
<cli test binary> --include-ignored --nocapture --test-threads=1
# synthetic gates (G2, G3, G4 synthetic), from crates/dft-engine:
<engine test binary> --include-ignored --nocapture --test-threads=1 --skip real_dataset
# real datasets (G2, G4 real), one case per process:
S4B_PSEUDO_GBRV=$U S4B_PSEUDO_PSL=$U WARM_CASES=<case> WARM_THREADS=4 WARM_HISTORY=1 \
  <engine test binary> --ignored --nocapture --exact --test-threads=1 \
  real_dataset_cold_equals_warm_and_finite_differences
```

Logs: `logs/run.log` (driver), `logs/cli-tests.log`, `logs/synthetic.log`,
`logs/real-<case>.log` (with the per-iteration density residual
`||rho_out - rho_in||_2` of both arms, `WARM_HISTORY=1`).

## Failure 1 of the previous run: uspp-mgo variable cell, and the threshold scan

The previous run (`previous-run/real-uspp-mgo-5e-13-failed.log`, SCF stop
threshold 5e-13 Ha in both arms) failed the uspp-mgo variable-cell gate:
max |dF| 1.02e-6 Ha/Bohr (gate 1e-6), max |d sigma| 1.60e-8 / 1.68e-8
Ha/Bohr^3 (gate 1e-8), with |dE| 1.1e-12 Ha.

Hypothesis tested: forces and stress are first order in the SCF residual of
each arm (the energy is second order), so they can differ at the stop
threshold even when the warm start is correct; a defect of the warm start
(stale S, becsum, n_aug or rho_ij at the strained cell) would not shrink
when both arms converge tighter. Scan (`tools/scan.sh`, both arms at the same
threshold, `WARM_REAL_THRESHOLD_HA`, logs in `scan/`):

| SCF threshold (Ha, both arms) | path | geometry | abs dE (Ha) | max abs dF (Ha/Bohr) | max abs d sigma (Ha/Bohr^3) | SCF iters cold / warm |
|---|---|---|---|---|---|---|
| 5e-13 | cell | 1 | 1.08e-12 | 1.02e-6 | 1.60e-8 | 9 / 8 |
| 5e-13 | cell | 2 | 6.11e-13 | 2.33e-7 | 1.68e-8 | 9 / 9 |
| 5e-15 | cell | 1 | 8.81e-13 | 5.30e-8 | 1.41e-9 | 11 / 10 |
| 5e-15 | cell | 2 | 7.96e-13 | 7.91e-8 | 2.00e-9 | 11 / 10 |
| 5e-17 | cell | 1 | 4.41e-13 | 1.30e-9 | 2.76e-10 | 13 / 11 |
| 5e-17 | cell | 2 | 1.99e-13 | 2.86e-9 | 3.29e-10 | 12 / 12 |
| 5e-13 | ions | 1 / 2 | 2.56e-13 / 1.42e-13 | 1.88e-7 / 2.50e-7 | - | 9 / 9 |
| 5e-15 | ions | 1 / 2 | 4.26e-13 / 1.14e-12 | 3.29e-8 / 1.52e-8 | - | 11 / 10 |
| 5e-17 | ions | 1 / 2 | 8.53e-14 / 1.42e-13 | 3.32e-9 / 7.78e-9 | - | 13 / 11 |

The force and stress differences shrink by about 10 to 20 per factor 100 of
the threshold (the threshold is a residual energy, so the residual itself
shrinks by about 10): they are the SCF stopping error of the two arms, not a
warm-start defect. Fix: the real-dataset harness uses 5e-15 Ha for both arms
in every case (`REAL_THRESHOLD_HA`), the same remedy lane B used; the gates
are unchanged. No engine code was changed for this failure.

## Failure 2 of the previous run: CLI rejection test

`previous-run/cli-tests-failed.log`: `augmented_warm_start_rejections_are_named`
failed on its norm-conserving case. The test input used a dual density grid
(`ecutrho_ry = 24 = 8 ecutwfc_ry`), and NC relaxation with a dual grid is
rejected earlier by its own guard (`[relax] is not supported with a dual
density grid ... and norm-conserving pseudopotentials only`), so the key's
rejection was never reached. Fix (test only): the NC case uses
`ecutrho_ry = 12 = 4 ecutwfc_ry`; both guards are unchanged and the key is
now refused by name (`relax.augmented_warm_start applies to USPP/PAW runs
only`). The other two rejections (no `warm_start`, `start_extrapolation`)
were already correct.

## Results at the final tree

### G2 and G4 on real datasets (gates: abs dE <= 1e-10 Ha, max abs dF <= 1e-6 Ha/Bohr, max abs d sigma <= 1e-8 Ha/Bohr^3, FD <= 1e-4 Ha/Bohr)

SCF threshold 5e-15 Ha in both arms, 2x2x2 k mesh, PBE, fixed-point
verification passed in every SCF. Geometry 0 of each path is the cold start
of both arms; geometries 1 and 2 are warm in the warm arm.

| case | path | geometry | abs dE (Ha) | max abs dF (Ha/Bohr) | max abs d sigma (Ha/Bohr^3) | SCF iters cold / warm |
|---|---|---|---|---|---|---|
| uspp-si | ions | 1 | 6.04e-14 | 1.10e-8 | - | 9 / 12 |
| uspp-si | ions | 2 | 2.66e-14 | 1.34e-8 | - | 10 / 12 |
| uspp-si | cell | 1 | 6.57e-14 | 9.60e-9 | 2.67e-11 | 10 / 10 |
| uspp-si | cell | 2 | 5.86e-14 | 8.50e-9 | 6.73e-11 | 10 / 10 |
| uspp-mgo | ions | 1 | 4.26e-13 | 3.29e-8 | - | 11 / 10 |
| uspp-mgo | ions | 2 | 1.14e-12 | 1.52e-8 | - | 11 / 10 |
| uspp-mgo | cell | 1 | 8.81e-13 | 5.30e-8 | 1.41e-9 | 11 / 10 |
| uspp-mgo | cell | 2 | 7.96e-13 | 7.91e-8 | 2.00e-9 | 11 / 10 |
| paw-si | ions | 1 | 7.11e-15 | 1.09e-9 | - | 29 / 31 |
| paw-si | ions | 2 | 2.13e-14 | 4.02e-10 | - | 28 / 31 |
| paw-si | cell | 1 | 4.26e-14 | 1.42e-10 | 2.49e-12 | 32 / 42 |
| paw-si | cell | 2 | 9.24e-14 | 6.97e-10 | 2.96e-12 | 34 / 35 |
| paw-mgo | ions | 1 | 5.12e-13 | 2.48e-9 | - | 64 / 51 |
| paw-mgo | ions | 2 | 2.13e-13 | 4.09e-9 | - | 82 / 47 |
| paw-mgo | cell | 1 | 5.83e-13 | 8.47e-10 | 4.15e-11 | 57 / 61 |
| paw-mgo | cell | 2 | 1.17e-12 | 1.62e-9 | 7.31e-11 | 75 / 52 |

FD of warm-started energies against the forces of a warm-started state
(atom 1, three axes, step 1e-3 Bohr, gate 1e-4 Ha/Bohr): uspp-si 5.99e-9,
uspp-mgo 3.68e-8, paw-si 2.01e-9, paw-mgo 5.05e-9 Ha/Bohr. Walls (one run,
shared host, not a performance number): uspp-si 324 s, uspp-mgo 213 s,
paw-si 1210 s, paw-mgo 1313 s. All four processes rc=0.

### G2, G3 and G4 on synthetic datasets (`logs/synthetic.log`, 6/6 passed, rc=0)

| case | worst abs dE (Ha) | max abs dF (Ha/Bohr) | max abs d sigma (Ha/Bohr^3) |
|---|---|---|---|
| USPP ions | 1.63e-13 | 3.49e-7 | - |
| USPP cell | 1.47e-13 | 2.30e-7 | 6.85e-10 |
| PAW ions | 2.46e-13 | 3.19e-7 | - |
| PAW cell | 3.12e-13 | 2.89e-7 | 1.00e-9 |

FD (gate 1e-6 Ha/Bohr): USPP 2.54e-7, PAW 1.35e-7 Ha/Bohr. Bad seeds (USPP
and PAW): non-finite, zero (S-orthonormalization, Gram eigenvalues 0), wrong
band count, other cell and dual-grid change are refused with the
`USPP/PAW warm start:` prefix; the perturbed seed converges to the cold
answer within the G2 gates.

### G5 CLI boundary (`logs/cli-tests.log`, 5/5 passed, rc=0)

`baandi relax` on synthetic USPP and PAW datasets, ions and ions_cell: frame
0 bit-identical between off and on, later frames `warm_transfer` without
fallback, frame 1 (same geometry in both arms) abs dE 1.78e-14 (USPP ions),
3.64e-14 (USPP cell), 9.77e-15 (PAW ions, PAW cell) Ha; the setting is
recorded only when on. Named rejections: NC, `warm_start = false`,
`start_extrapolation`.

### G1 default-off identity (`baandi relax`, real Si datasets, `cli-cases/`, `logs/g1.log`)

Final binary `dft-cli` sha256 `13e19d132c14ce9d699d25b3293940cfe3afe157bfaaa93bc1ea40582449b6a9`
(tree b6df0274 + lane diff `d32eacdf…`; the later commit only adds a type alias in
`crates/dft-engine/tests/uspp_paw_relax_warm.rs`, so the binary is unchanged),
against the b6df0274 baseline binary, cores 4-7, real GBRV/PSlibrary Si,
3-step relaxations (rc=3 = max_steps reached, as intended):

- `IDENTITY`: relaxation and SCF records bit-identical for uspp-si-ions-off,
  paw-si-ions-off, uspp-si-cell-off, paw-si-cell-off (warm start off) and
  nc-si-ions-default, nc-si-cell-default (NC default warm start, refactored
  inject path). `restart.json` differs only in its identity hash, which
  includes the binary sha256.
- `ONOFF` (warm on against off, observation): frame 0 identical; frame 1 (same
  geometry) abs dE 2.1e-14 to 5.7e-14 Ha, every later frame `warm_transfer`
  without fallback. Later frames differ by up to 1.0e-8 Ha because the
  optimizer path itself drifts by up to 1.9e-7 Bohr (different geometries,
  not a gate).

## PAW SCF iteration observation (not a gate)

Warm-started PAW runs sometimes need more SCF iterations than cold ones
(paw-si 31 vs 28/29, 42 vs 32), and sometimes fewer (paw-mgo 47 vs 82, 51 vs
64). The residual histories in `logs/real-paw-*.log` show the cause: the
warm start begins about 10 to 15 times lower (paw-si 1e-2 against 1.4e-1),
but both arms then enter the same non-monotone plateau around 1e-5 to 1e-6
before the final descent, and the length of that plateau, not the start,
sets the count. The plateau is a property of the joint density + rho_ij
Broyden mixing of PAW runs with plain (unpreconditioned) mixing (it appears
in the cold arm too); the warm start leaves a smaller but more long-ranged
error (a response to the atomic displacement), which plain mixing damps
slowly. The USPP runs show the same effect, but smaller (uspp-si 12 against
9 or 10). Every run passes the gates, so this is not a correctness issue. A
fix would mean changing the mixer (preconditioning, PAW-block scaling or
history handling) for every PAW run, which is neither cheap nor obvious and
lies outside this lane. It is recorded as a limit. Iteration counts come from
one run per arm on a shared host.

## Full Linux CI-equivalent validation of the final tree

EC2, cores 12-15, base b6df0274, head f978f907 (this commit before the
README fill-in; code identical), `scripts/ci_regression_scope.py` tier `full`,
`CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0` (debuginfo only, to fit the
shared disk), short `BAANDI_TEST_TMP`:

- python checks (regression scope, agent guide, README translations and
  evidence): rc 0.
- `scripts/check.sh full`: fmt, clippy, production-check, production-clippy
  PASS; 214 test binaries, 1692 passed, 9 failed, all 9 in `dft-cli test
  hi_mcp` (`jobs.json: No such file or directory`, host load about 14).
  `hi_mcp` rerun alone, serially, twice on the same tree: 15/15 passed both
  times (rc 0). This lane does not touch the hi_mcp code; classified as a
  load/concurrency-sensitive timing failure of that suite, not a regression.
- A first run at 16f97348 failed production-clippy (`clippy::type_complexity`
  in this lane's test file); fixed with a type alias in f978f907.
