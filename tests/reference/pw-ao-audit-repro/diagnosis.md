# PW+AO Hartree audit diagnosis

Author: Codex

The original 45f5b1b6 paddlewheel run fails after 200 iterations (exit 3).
The direct-minus-Harris–Foulkes gap is 1.7266756913159043e-9 Ha despite
a final Coulomb density error of 1.2647154752287936e-23 Ha. Pure PW converges
in 14 iterations (exit 0); these are not equal-band performance comparisons.

## Isolated numerical defect

A release diagnostic reads the original final density.bin, evaluates the same
Hartree operator and compares reciprocal and real-space energy contractions.
No SCF thresholds, density values, potentials or pseudopotentials are changed.

| Quantity | Hartree |
| --- | ---: |
| Twice original reciprocal energy | 1404.33910549495681 |
| Sequential real-space density-potential integral | 1404.33910549670418 |
| Compensated real-space integral | 1404.33910549677171 |
| Compensated reciprocal contraction | 1404.33910549677194 |
| Original reciprocal minus sequential real-space | -1.74736669578123838e-9 |
| Compensated reciprocal minus compensated real-space | 2.27373675443232059e-13 |

The positive reciprocal terms span a large dynamic range. Sequential summation
loses small terms after a large partial sum. The resulting Hartree energy does
not satisfy the discrete homogeneity identity to the precision required by the
1e-9 Ha audit. This defect is not captured by the existing functional remainder:
at a fixed point the repeated evaluations cancel their common summation error.
The measured Hartree defect explains the scale of the observed audit failure;
the repaired original-input SCF subsequently converged in 25 iterations (exit 0), with standard fixed-point verification passing. The final direct-minus-HF gap is 1.2255441106390208e-10 Ha, below the unchanged 1e-9 Ha audit threshold.

## Repair and boundaries

`hartree::evaluate_compensated` uses Neumaier accumulation of the same reciprocal
terms. Only PW+AO uses the new entry point. Existing Hartree entry points retain
their arithmetic, preserving the frozen oracle. Potential values, FFT conventions,
physical functional and convergence thresholds are unchanged. There is no
material-specific numerical rule and no speed acceptance claim.

This is a floating-point implementation repair, not a new physical formulation.
The existing exact-real identity in
`formal/BaandiMath/BaandiMath/Solvation.lean`,
`harris_foulkes_bregman_exact`, assumes integral(n V_H) = 2 E_H.
That hypothesis is precisely the numerical boundary exercised here; the Lean
identity does not prove floating-point summation accuracy. No new Lean proof is
claimed. External-density replay and broad-spectrum manufactured densities on
cubic and skew cells validate that boundary numerically.

Commands and actual exits are retained in the adjacent logs/status files.
The first full-workspace gate exited 1: 1330 passed, 2 existing filesystem-clock cache tests failed, 252 ignored, and the new diagnostic had an as_chunks clippy warning. Both test-only issues are fixed and the pre-integration gate passes (exit 0): 1332 passed, 0 failed, 252 ignored, all six gates PASS, 447 s wall. The final release diagnostic passes both tests (exit 0).

The original source and candidate base b4689c75 have identical mixed_basis.rs and hartree.rs before this patch (git diff is empty). The repaired real-input run has verified=true, certified=false: this is standard fixed-point verification, not a strict certificate. Engine time is 1037.908 s including 45.120 s verification; this is not a speed acceptance measurement.

Manufactured localized densities: cubic identity defect -6.42558e-10 to 4.54747e-13 Ha; skew identity defect -7.27596e-10 to 0 Ha. Both tests pass, with unchanged potential arrays.

Original input files are user-provided colleague inputs, preserved byte-for-byte. All four UPFs match the colleague report; UPFs and density binaries remain external. No root README changes.

The repaired HF-minus-band-form gap is 2.32148522627539933e-10 Ha, below the reported remainder value 3.4734804920387156e-11 Ha. A direct-minus-band-form floating-point residual of 1.0959411156363785e-10 Ha remains below the unchanged audit threshold. This does not turn the exact-real remainder into a rigorous floating-point error bound.

## Latest-main integration

Main 10ea9cd7 was merged at 0060df62; only dashboard JSON conflicted. The
Hartree/mixed-basis repair files were unchanged. Integration exposed main's direct
BAANDI_CES_EXCHANGE read, violating the central switch registry guard. Commit
e1045484 registers the override as environment-only and preserves aliases,
explicit CLI precedence, invalid-value errors and the in-memory default. Two
exact switch-count assertions were updated from 80 to 81; no test was disabled.
The first integrated gate exited 1 (1372 passed, 1 failed), the next exited 1
(1372 passed, 2 stale inventory assertions failed). The final integrated
`scripts/check.sh` exits **0**: **1374 passed, 0 failed, 252 ignored**, all six
gates PASS, 281 s wall. Final release identity diagnostics: **2 passed, exit 0**.
Both original inputs validate on the integrated CLI (exit 0 each).
See integration-provenance.json for the exact source/archive/overlay hashes and
integration/logs for actual commands' outputs and exit files. All eight remapped
inputs were byte-checked to differ only in UPF path strings. No new real-input
SCF run is claimed for the unrelated upstream changes; the controlled original
replay and the integrated numerical regressions are distinct evidence.
