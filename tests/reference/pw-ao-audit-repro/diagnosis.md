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
The first full-workspace gate exited 1: 1330 passed, 2 existing filesystem-clock cache tests failed, 252 ignored, and the new diagnostic had an as_chunks clippy warning. Both test-only issues are fixed and the final gate passes (exit 0): 1332 passed, 0 failed, 252 ignored, all six gates PASS, 447 s wall. The final release diagnostic passes both tests (exit 0).

The original source and candidate base b4689c75 have identical mixed_basis.rs and hartree.rs before this patch (git diff is empty). The repaired real-input run has verified=true, certified=false: this is standard fixed-point verification, not a strict certificate. Engine time is 1037.908 s including 45.120 s verification; this is not a speed acceptance measurement.

Manufactured localized densities: cubic identity defect -6.42558e-10 to 4.54747e-13 Ha; skew identity defect -7.27596e-10 to 0 Ha. Both tests pass, with unchanged potential arrays.

Original input files are user-provided colleague inputs, preserved byte-for-byte. All four UPFs match the colleague report; UPFs and density binaries remain external. No root README changes.
