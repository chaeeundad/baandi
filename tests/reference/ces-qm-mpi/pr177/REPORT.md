# PR177 induction on the main collective-QM path

Written by: Codex (OpenAI Codex, validation implementer)
Production implementation: Antigravity (Gemini DFT-CES2 validation and bug-fix agent), existing PR #177.

Validation-only branch `codex/validate-177-collective`, draft #184, integrates
main `96d06ba46d0002bfd9dc16d9fb7b3706f81d674a` (#170 merged) with #177
`7b1a0f5655af78ebc5fc6bd260337abeb8985d99`.
Integration source: `dc78d4d43664387a7c8e06fb823d1d08bce71fa2`.
No independent production implementation, defaults, README or #180 changes.

## Scope and reproducibility

Existing synthetic NC He pure-PW fixture: same QM atom, 6 Bohr cubic cell,
12x12x12 grid, 8 Ry wavefunction cutoff, Gamma, LDA-PZ, nonmagnetic, five bands,
SCF threshold 1e-7 Ha. Two fixed H MM sites use the same positions and LAMMPS
script in all eight launches. To isolate induction, permanent charges and Pauli
amplitude are zero, H polarizability is 1.693 Bohr^3, BJ dispersion absent.
These are stated fixture overrides, not changed product defaults. Root inputs
omit `qm_parallel`; only collective inputs select `"collective"`.

H200 CPU, existing Open MPI4.1.9a1, LAMMPS2025-07-22, Rust1.99.1; one thread per
rank, bind-to none, fresh sessions, no integrator or moving atoms, no installs.
UPF SHA-256: `d3a5680bf41f2c5c7d79aaa2d41af1c4f97824fd3978fb21d82f5bb7945c0420`. Binary/source/input hashes and full commands are
in `real/launches.json`, `real/binary.sha256`, `source.sha256`, `build.sh`, `real.py`.
Source manifest passes; source mtimes refreshed before build to avoid stale Cargo
artifacts. No executable, pseudopotential or density.bin is committed.

All eight real launches exit0. Both inner QM SCFs converge and verify in each
launch; outer CES deliberately stops after two unconverged iterations. All eight
inputs validate and explain with exit0. This is not a converged outer-CES oracle.

## Root versus collective, within each smearing setting

| Sigma (Bohr) | Ranks | Energy-ledger max delta (Ha) | Induction max delta (Ha) | MM force component max delta (Ha/Bohr) | rho_mm max delta (e/Bohr^3) |
| --- | --- | --- | --- | --- | --- |
| 0.0 | 2 | 1.554312e-15 | 2.688821e-17 | 4.194393e-17 | 7.216450e-16 |
| 0.0 | 4 | 1.332268e-15 | 3.382711e-17 | 5.392791e-17 | 8.881784e-16 |
| 0.4 | 2 | 1.554312e-15 | 2.949030e-17 | 4.194393e-17 | 1.110223e-16 |
| 0.4 | 4 | 1.332268e-15 | 1.821460e-17 | 2.246996e-17 | 8.326673e-17 |

The rank/route parity gate is 5e-9 in each column's stated units. All supported
observables meet it. Energy ledger compares all terms at both iterations and
final output. Pure-induction `e_mm_grid_ha` is the induction energy; an independent
finite-difference electric-field/trilinear evaluation reproduces it to 1e-13 Ha.
Force comparison uses per-atom LAMMPS dumps, not just net force/max norm; atom IDs
and fixed coordinates are checked, and dumped forces also match published force
summaries. Dump kcal/mol/Angstrom is converted by
0.529177210903 / 627.5094740631. MM force versus a fixed-phi central derivative of
induction energy has max error 1.473509e-13 Ha/Bohr (gate1e-9).

**QM forces are not qualified:** collective #170 rejects `output.forces=true`.
The explicit np4 probe exits1, all four ranks report the same unsupported-route
error, no hang. Positive runs publish null QM forces. Thus QM force max delta is
unavailable, not zero or a pass. No force implementation was added to work around
this limitation; the requested QM/MM force comparison is only partially covered.

## Fixed-potential adjoint versus positive-smearing difference

For each current frame, compare `I = integral(phi_QM * rho_mm_current) dV` against
`U_ind = -0.5 * sum(alpha * |E_FD,trilinear|^2)`. Initial phi grids are numerically
identical between sigma0 and sigma0.4 within each route/rank, so that comparison
holds phi fixed. Each later frame's integral uses that frame's phi separately.

- **Sigma0:** max `|I - U_ind| = 1.734723475976807e-18 Ha`; exact-discrete-adjoint
  gate1e-13 Ha passes. Existing #177 triclinic adjoint/analytic-force unit test
  passes (1 test). This applies at fixed phi and unsmeared current charge only.
- **Sigma0.4:** max `|I - U_ind| = 2.853948696032631e-4 Ha`. This is a measured
  nonzero one-sided-smearing difference. **No zero-difference tolerance or
  exact-adjoint pass is applied.** Root/collective parity does not erase it.

For the same initial root np2 phi, `U_ind = -0.005727401463773558 Ha` at both
sigmas; `I = -0.005727401463773556 Ha` at sigma0 and
`I = -0.006012796333376818 Ha` at sigma0.4.

The stored `rho_mm.cube` is the *next mixed* density. Iteration0 is unmixed;
iteration1's current density is recovered with the recorded beta0.7 as
`(rho_mixed_new - (1-beta)*rho_mixed_previous)/beta`. Rank/route rho comparisons
use the stored output unchanged. An initial analyzer erroneously tested the
mixed iteration1 density against current-frame induction, and failed; its script
and exit1 log are retained as `analyze-initial-mixed-grid.py` and
`logs/analysis-initial-mixed-grid.*`. Correcting the observable (not the tolerance)
makes the current-density sigma0 check pass; no calculation was rerun or modified.

Full ledger `E_ces_qm - U_ind_current` is a distinct quantity with preceding/mixed
embedding and only two outer iterations, not a fixed-phi adjoint identity. At
iteration1 root np2 it is +3.001764991271841e-4 Ha (sigma0) and
-1.9272990049077048e-4 Ha (sigma0.4). Raw values for all cases are in
`real/comparison.json`; neither is labeled a converged self-consistent mismatch
or tested against the adjoint tolerance.

## Failures and integration CI

Existing MPI mocks: 10 passed, 2 failed, exit101. Actual normalized failure blocks
match previous #145 records (callback Allreduce error; rank-zero script-dir
success assertion). No fresh main reproduction is claimed. They remain failures.
The separate unsupported QM-force probe exits1 as described above.

Integration [CI 47263975468](https://github.com/chaeeundad/baandi/actions/runs/47263975468): **cancelled**. Rust: 1067 passed, 0 failed, 217 ignored (129 binaries). Python QM/MM step: skipped. Lean proof build/axiom audit: skipped (scope selector; unchanged Lean inputs versus base).

Build, test, fmt and clippy pass in the CI log. The job annotation confirms the 40-minute execution limit; production checks did not finish and subsequent Python/README steps were skipped. The cancelled command has no normal exit code recorded. Separate H200 supplemental exits (same source): {'production-check': 0, 'production-clippy': 0, 'python': 0}. The separate Python run passes 5 tests. These do not make the CI run green. Lean proof execution was skipped by scope, not passed.

Actual log provenance: base `96d06ba46d0002bfd9dc16d9fb7b3706f81d674a`, head `dc78d4d43664387a7c8e06fb823d1d08bce71fa2`, checkout `ebe05544a85e570707eeae3973981e275b9fd333`. Checkout tree matches H200 source. Raw `ci.log` and `ci.json` preserve step conclusions and failures; no earlier CI is reused. Evidence-only publication may trigger a separate run, whose status is not substituted for this measured-source result.

Even a successful integration CI does not supply the missing collective QM-force path or make the separate #145 MPI mock suite green. Requested coverage remains partial.


## Reproduce the independent readback

Extract `raw-outputs.tar.gz` here and run `python3 -I analyze.py real`.
Raw cube grids, QM records and per-atom dumps are retained. `real.py` contains
bounded MPI commands for sigma0/0.4 x root/collective x np2/4. For example, from
`/home/work/test/cq177-validation/real/sigma0.0-root-np2`:

```sh
timeout --kill-after=5 120 /usr/local/mpi/bin/mpirun --bind-to none --tag-output -np 2 /home/work/test/cq177-validation/baandi ces input.toml --output-dir out
```

No long MD, full JACS reproduction, real-material, speedup, multi-node, broad
physics or QM-force support claim. #180 is deferred: compare individual
interfacial energy terms on an identical TiO2-water structure before extending MD.
