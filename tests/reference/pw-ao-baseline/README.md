# PW+AO baseline qualification

Written by: codex (OpenAI Codex, implementer/reviewer)
Author: Codex

This directory contains a recorded-result analyzer, synthetic negative tests and
real dev08 regression logs. It contains no material performance baseline yet.

```sh
python3 -m unittest discover -s tests/reference/pw-ao-baseline -p 'test_*.py'
python3 tests/reference/pw-ao-baseline/analyze.py manifest.json --out result.json
python3 tests/reference/pw-ao-baseline/render_report.py
bash scripts/check.sh fast
```

## Manifest contract (`pw-ao-baseline-1`)

`natoms` is positive. `energy_quantity` is `total_energy_ha` or
`free_energy_ha` (mandatory for Fermi–Dirac). `gates` contains positive
`energy_ha_per_atom` and `force_ha_per_bohr`. `reference_qualified` must be true;
`reference_evidence` links to an independently reviewed cutoff-convergence study.
A URL alone does not prove convergence; the reviewer must inspect that evidence.

The `reference`, `pw`, and `mixed` objects use basis labels `pw`, `pw`, and
`pw+ao`. Each contains `conditions`, `parallel`, and `runs`.
The complete condition keys are listed in `analyze.PHYSICS_KEYS`: geometry and
UPF hashes, XC, k points, bands, occupations, spin/total moment, symmetry, FFT grid,
start and verification. Conditions must match the reference exactly; cutoff and
AO basis details are preserved in the hash-bound inputs and audited separately.
`occupations` uses `mode` (`fixed` or `fermi_dirac`) and, for FD, `width_ha`.
Verification is `fixed_point`. Matching grids are intentional for this first
controlled baseline protocol; a different-grid study needs a separate protocol.

Parallel declarations contain model (`one_core`, `threads`, or `mpi`), ranks,
threads, binding and host. PW and mixed declarations must be identical. Reference
parallel settings may differ because it supplies accuracy, not the timing ratio.

Each run contains full `source_sha`, `binary_sha256`, exact command argv,
integer `exit_code: 0`, positive whole-run `wall_s`, `includes_verification: true`,
and `input`/`result` objects with `path` and `sha256`. Paths are relative to the
manifest. All arms use the same source and binary. Results must bind the input
hash and source commit, report convergence and verification, and contain energy
and Cartesian input-atom-order force vectors in `Ha/Bohr`. Mixed results must
contain the mixed-basis object. There is one qualified reference result and at
least three distinct result files per timed arm.

The analyzer evaluates the worst energy error per atom and worst Cartesian force
component over all samples. It returns exit 0 only for
`QUALIFIED_AGAINST_SUPPLIED_REFERENCE`; accuracy failure or invalid evidence
returns exit 1 with no timing ratio. Synthetic fixtures in `test_analyze.py` are
executable examples of the contract, never physical evidence.

## Trust and interpretation

Hashes bind files; they do not prove that declared conditions describe an input,
that copied outputs are independent runs, or that an external clock is honest.
An audited runner and review of input files are required. Median timing alone is
not sufficient to adopt an optimization: the broader benchmark and noise protocol
still applies. No QE comparison is performed by this tool.

`dev08-b11a6793/` records 4 physics, 7 engine and 6 CLI regression passes, exits 0.
MPI/MKL compilation and these test harnesses do not establish a new real-material
MPI scaling measurement. The report generator derives its pass counts and exits
from these stored logs; no material fields or performance values are invented.

Original dev08 command/log files retain their bytes, including trailing whitespace.
