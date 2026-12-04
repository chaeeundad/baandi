# Latest-main collective CES qualification

Written by: Codex (OpenAI Codex, implementer)

Source `c11f956c3ad0f189c38312c345652eac5113550c` merges main
`57eac0df06995973f9101c6c3ab6b8523ae7990e`, fetched at task start.
The prior CI 47112862996 is historical and is not used as this gate.

`run.rs` merged without conflict. Main's `reference_electronic_run` remains
byte-identical, preserving spin/finite-temperature density-only outputs, cached
potential reuse and phase profiling. The PR agreement/collective adapter block
also remains byte-identical. See `run-audit.txt`. No defaults or root README edits.

## Actual Open MPI + LAMMPS, four ranks

H200 CPU, existing Rust 1.99.1 / Open MPI 4.1.9a1 / LAMMPS 2025-07-22.
The archived source manifest is checked (exit 0); workspace Rust mtimes are
refreshed before compilation to avoid reusing stale shared Cargo artifacts.
No installation or new dependency. Binary SHA-256: `4831e5b767d49d2e85320c5ed84c93089654026a794618ded0d963f4abc0c310`.
UPF SHA-256 (synthetic He): `d3a5680bf41f2c5c7d79aaa2d41af1c4f97824fd3978fb21d82f5bb7945c0420`. No UPF or binary is committed.

The existing fixed-frame input is unchanged for root-only, including the
`1e-7 Ha` SCF threshold: both `qm_parallel` and `scf.nbands` are absent.
Collective differs only by `qm_parallel = "collective"` and `scf.nbands = 5`.
Both launches exit 0, both QM SCFs converge and verify, and both resolve five
bands. Outer CES is intentionally limited to two iterations and reports
`converged: false`; this is not a failure of the inner QM convergence gate.

Energy-ledger maximum difference (all terms, both iterations and final ledger):
**1.3322676295501878e-15 Ha**, gate **5e-9 Ha**.
Grid maximum difference: **1.1102230246251565e-15**, gate **5e-9** in each field's
atomic units. Compare density (electrons/Bohr^3), electrostatic potential (Ha/e),
MM charge density (e/Bohr^3) and Pauli potential (Ha), including equal cube grid
headers and 1,728 finite values each. Detailed field maxima: `real/comparison.json`.
These are exactly two four-rank launches, not a benchmark campaign.

Commands, cwd and environment are in `build.sh`, `real.py` and
`real/launches.json`. Core launch:

```sh
timeout --kill-after=5 120 /usr/local/mpi/bin/mpirun --bind-to none --tag-output -np 4 /home/work/test/cq170-latest/baandi ces root.toml --output-dir root4
timeout --kill-after=5 120 /usr/local/mpi/bin/mpirun --bind-to none --tag-output -np 4 /home/work/test/cq170-latest/baandi ces collective.toml --output-dir collective4
```

## Failure classification

Current MPI-feature `ces_cli`: **10 passed, 2 failed**, exit **101**.
The callback Allreduce error and rank-zero script-directory success assertion
match the prior #145 failure blocks after only PID, source line and whitespace
normalization. `mock-comparison.json` retains exact current blocks and records
comparison against source 7fc0ba79, not a fresh main mock run. This suite is not
green. The script-body mismatch test passes. No new failure or hang was observed.

## Fresh CI

Fresh CI [47218414199](https://github.com/chaeeundad/baandi/actions/runs/47218414199) **fails**, Rust command exit **1**: 173 binaries, **1434 passed, 1 failed, 263 ignored**. Build, fmt, clippy, production-check and production-clippy pass.

Failure: `regression_pr149_queued_job_rechecks_host_health_at_dependency_release` in `hi_mcp`; observed `failed`, expected `blocked`. A later diagnostic shows the worker state as `blocked`. This test has a historical intermittent failure record in `../collective/logs/final6-full.log`, but no fresh-main reproduction or root-cause proof is claimed here. It is separate from #145 and remains a current failed gate. No UI/launcher fix is included in this scoped validation.

Actual CI log provenance:
- base `57eac0df06995973f9101c6c3ab6b8523ae7990e`
- head `c11f956c3ad0f189c38312c345652eac5113550c`
- checkout `fdc3b73bb9d85a6f248b2a068395c2009c832105`

The checkout tree equals the H200 numerical source tree. `ci.log` and `ci.json` preserve the full log and step conclusions. Python QM/MM and README checks were **skipped by CI after the Rust failure**. A separate H200 run on the identical source (`python3 -I -m unittest discover -s python/baandi/tests -p test_qmmm_oracles.py -v`) passes **5 tests**, exit 0; this does not turn CI green. Lean scope check succeeds, but proof build and axiom audit are **skipped because no Lean inputs differ from base**. No proof-execution claim.

PR remains draft; no review-ready conversion or merge. Any evidence-only publication run is separate and is not substituted for this observed failure.


## Reproduction and scope

Extract `raw-outputs.tar.gz` here, then run:

```sh
python3 -I compare.py real
```

Raw exits, logs, inputs, hashes, energy ledgers and independently read cube outputs
are preserved. Scope: fixed geometry, nonmagnetic NC pure PW only. Synthetic
fixed MM frame, no real-material oracle, live MD, speedup, multi-node or broader
physics claim. No merge is performed. #167 stays open for broader qualification.
