# Collective CES QM: main integration qualification

Written by: Codex (OpenAI Codex, implementer)

Latest root-default/script-identity follow-up: [review report](../review/README.md).

Issue [#167](https://github.com/chaeeundad/baandi/issues/167), draft PR
[#170](https://github.com/chaeeundad/baandi/pull/170). Tested source:
`36fec26045be8bc16570f7695c9b7c36e0a04472`, including main `af57bc7e`.
Only session/test/task-name JSON records conflicted; both sides were preserved.
No conflict resolution changed numerical code. The 4,265 tracked-file manifest
`integrated-source-tree.sha256` matches H200 (exit 0).

The prior [collective report](../collective/README.md) remains historical evidence,
including its failed full gates and isolated rechecks. This report independently
qualifies the merged source; it does not relabel earlier failures as passes.

## Scope and environment

Same opt-in `[ces] qm_parallel = "collective"`, explicit `scf.nbands`, fixed
geometry, unpolarized NC pure-PW, reference engine and in-memory exchange.
The linked DFT and runtime LAMMPS adapters must share the same process-local
Open MPI world. The default remains root-only QM. The collective QM payload is
explicitly `ces-qm-collective-1`; it is not the ordinary `run` schema.

H200 CPU execution only, existing Rust 1.99.1 / Open MPI 4.1.9a1 /
LAMMPS 2025-07-22. OpenMP/OpenBLAS/MKL threads = 1; `--bind-to none`.
All files under `~/test`, no installs. Shared-host load and per-rank RSS are
retained observations; no performance or GPU claim. Source was transferred with
`git archive`, avoiding the AppleDouble sidecars found in the earlier transfer.

## Actual MPI results

The matched root/collective matrix at np=1/2/4 has twelve successful launches.
Gamma and nonlocal/two-k-point synthetic fixtures use identical explicit five
bands, 1e-8 Ha SCF threshold, input/pseudopotential hashes and fixed nonzero
charged-MM/Pauli embedding. Both QM iterations converge and verify. Outer CES
intentionally stops after two iterations without convergence.

| Fixture | Maximum energy-ledger difference (Ha) | Maximum grid difference (field units) |
| --- | ---: | ---: |
| Gamma | 1.5543122344752192e-15 | 1.2212453270876722e-15 |
| Nonlocal, two k points | 7.849076250066034e-11 | 6.333855107065745e-10 |

Both pass the previously declared 5e-9 Ha energy and 5e-9 field-unit grid gates.
At np=1 results are exactly equal. At np=2/4, four additional collective repeats
have exactly equal energy terms and identical hashes for all eight grid files.
The independent reader checks finite values, complete ledger keys, cell/grid,
bands, threshold, species hashes and k points before comparing numerical fields.

Ten negative launches (non-root preparation, differing staged inputs, root
publication after SCF at np2/4; missing bands, forces, nonconvergence and differing
policies at np2) exit 1 with every rank reporting failure, never timeout 124/137.
`logs/integrated-failure-validation.exit` and `logs/integrated-repeat.exit` are 0.

## Rust and documentation gates

- Integrated H200 full gate exit 0: 178 binaries, 1457 passed, 0 failed, 258 ignored. Build/test/fmt/clippy/production-check/production-clippy all pass.
- Agreement/recovery unit: 1 passed, exit 0. Default CES: 11 passed, exit 0.
- MPI CES: **9 passed, 2 failed**, exit 101. Same named failures as the historical freshly rebuilt main baseline (#145); this is not a green MPI mock suite.
- MPI-feature CLI/MPI/LAMMPS clippy, all targets with `-D warnings`: exit 0.

The binary-generated input schema and key documentation match the merged tracked
files (`integrated-schema.exit` and `integrated-keys.exit`: 0). No generated
README/progress figures or root README text were edited by this feature work.

## Reproduction and limits

Build/run commands and environment are in `integrated-build.sh` and the launch
scripts. Inputs, solvent script, actual binary/input/fixture hashes, logs and
exit codes are retained per case. No executable or pseudopotential is committed.
`generate-fixture.py` and the nonlocal runner reproduce the synthetic data using
the repository helper, as explained in the previous report.

Extract `raw-grids.tar.gz` and `raw-qm-results.tar.gz` in this directory, then:

```sh
python3 -I compare-collective.py integrated-gamma
python3 -I compare-collective.py integrated-nonlocal
python3 -I validate-failures.py integrated-gamma
```

The raw QM records have the SCF/verification history, resolved model, input/UPF
hashes, charge, energy audit and per-rank RSS. Archive contents are ordinary
outputs, never density binaries, executables or pseudopotential files.

This qualifies a synthetic fixed-MM-frame adapter route. It establishes no
real-material accuracy, independent physics oracle, live dynamics, outer CES
convergence, speedup, multi-node or MPI reuse. Spin/occupations, mixed basis,
Hubbard, symmetry, continuum, QM D3, forces/stress and relaxation remain rejected
by this CES route, regardless of their support in other engine routes. No new
physical formulation or Lean proof claim is made. Issue #167/milestone stay
active for broader qualification; only the owner merges the draft PR.
