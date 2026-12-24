# Minimal same-projector oracle evidence for #208

Written by: Codex (OpenAI Codex, local verifier), 2026-12-10.
Status: proposed evidence protocol, NOT executed QE qualification.
Production pin: `2b7299140a2399ba37bba57c2fd0216783e1443b`.
Existing center candidates and immutable hashes: [README](README.md),
[receipt](receipt.json). Original independently reconverged FD evidence is unchanged.

## Gate 1: prove the operator actually used

An option named `atomic`, a unit diagonal occupation, or agreement of total
energy does not prove projector normalization. Do not use `norm-atomic`.
The minimum sufficient receipt must identify the exact executable and the
projectors entering its Hubbard occupation and potential, not merely a
postprocessing atomic basis. Installed user documentation alone cannot do this.
No documented export of those runtime coefficients has been established here.

Ask the authorized QE-source reviewer for an independent prose convention note
(no source copied into BAANDI), tied to the installed QE 7.6 binary/build:

1. For each PP_PSWFC channel, is radial normalization applied, with which radial
   quadrature and norm? Is any further normalization applied after the finite-PW
   transform? Identify every scaling before occupation/potential evaluation.
2. For ortho-atomic, list the complete AO set, channel ordering and overlap
   metric entering Lowdin. For this NC fixture BAANDI uses 14 columns:
   Zn 3s/3p/3d/4s and O 2s/2p, then selects five Zn 3d columns.
   Confirm which shells are retained even when their Hubbard U is absent.
3. Confirm which computed force quantity the printed Hubbard block represents,
   its sign/units, all-shell Lowdin response and whether it includes the
   displaced non-Hubbard neighbor response. Identify the output condition.

This session must not read QE implementation source. A note resolves semantics;
it does not by itself prove that an installed binary follows that build.
If a diagnostic build is needed, a separately authorized owner must supply it,
with original/instrumented binary and source hashes and a minimal patch receipt.
Do not infer that instrumentation is already available or authorized.

After that review and only in an approved idle slot, obtain a no-SCF projector
setup dump if the authorized diagnostic supports stopping after construction.
Dump cell, k vector, G/Miller indices, PW normalization, all AO labels, radial
norms/scales, finite-PW Gram matrix and the actual Hubbard projector columns.
Record exit code and assert that no SCF iteration ran. A generic atomic-wavefunction
or projection postprocessor is insufficient unless the reviewer establishes
that it exports the exact Hubbard objects without a different normalization.

On the same PW basis and coordinates, account explicitly for reciprocal-index
ordering, cell volume, Bloch phases and real/complex spherical-harmonic basis.
Compare each atomic shell's operator P P†, or align its columns by a unitary
within that shell and compare P. Unitary alignment must not include scaling
or mixing Hubbard shells with other shells. Avoid allocating a dense PW² matrix:
operator residuals can be evaluated from thin factors. Match the full AO Gram
matrix before Lowdin, then compare the selected shell operator after Lowdin.
A unit orthonormality defect alone is not a same-subspace proof.

Proposed diagnostic thresholds (review and freeze before collecting output): radial squared norms
and scales within 1e-10 absolute; Gram entries within 1e-10 absolute; relative
Frobenius shell-operator discrepancy at most 1e-10. Report absolute discrepancies
as well and inspect quadrature/phase conventions on failure; do not normalize
away a failure. These are proposed projector gates, not the force-FD tolerance.
BAANDI's current Zn 3d finite-PW squared norms span 0.9923148506941616 to
1.0069650817327385, so a hidden unit-PW normalization should be detectable.

Projector equivalence at the center is necessary but does not qualify forces.
The derivative claim also needs matched displaced geometry/phase conventions
and the full Lowdin response, including displacement of O. The original total
energy FD checks remain separate from a frozen-state explicit Hubbard check.

## Gate 2: obtain the explicit Hubbard force, separately

Only after Gate 1 and resource/build gates pass, use the existing exact center
candidate with `HUBBARD (atomic)` or `HUBBARD (ortho-atomic)`, active Zn 3d U,
`tprnfor=.true.`, `verbosity='high'`, and `tstress=.false.`. These are candidate
print settings, not a promise that this binary exposes the component.
Run the installed executable directly in serial with one thread and preserve
stdout/stderr, exit code, binary/UPF/input hashes and convergence certificate.
No job is authorized or launched by this document.

The required block is `The Hubbard contrib. to forces`, with complete atom/type
rows. It must be distinguished from `Forces acting on atoms`, other components,
and the SCF correction. Parse a completed output with:

```sh
python3 scripts/oracles/extract_qe_hubbard_forces.py completed-qe.stdout > forces.json
```

The parser requires QE 7.6, convergence and normal termination, and converts
Ry/Bohr to Ha/Bohr by 0.5. Missing explicit output is null and BLOCKED, not zero.
If high verbosity omits the term, obtain an authorized diagnostic exposing the
computed component before summation. Do not reconstruct it from the total,
subtract U=0 total forces, or differentiate reconverged Hubbard energy alone.
The latter contains state response and is not the fixed-state explicit term.

Compare the separate QE block with BAANDI `forces.per_term.hubbard`, after the
reviewer confirms semantic identity. Separately compare total forces and the
independently reconverged total-energy finite differences. Report all atoms,
including the O neighbor, all three components, units and maximum errors.
No active-U zero block is accepted as validation merely because a parser accepts
it; inspect occupations and the response. A total-force pass cannot replace a
missing or mismatched Hubbard term. The existing total-force gate remains
1e-4 Ha/Bohr with its separate SCF uncertainty budget; no explicit-term numerical
agreement is claimed or inferred from that tolerance.

## Current decision

NO-GO for QE SCF. Runtime projector semantics/export, active-U explicit output,
Linux artifact and a noncontending slot remain unqualified. Libxc identity is
verified; full-density XC equivalence is separate. No shared jobs, MPI, stress,
installation or source inspection was performed. #208 remains Draft.
