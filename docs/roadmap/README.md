# BAANDI roadmap

Merged feature audit at [main 6f8811af](https://github.com/chaeeundad/baandi/commit/6f8811afe32a0cd7ead28061a384f0b106f05435), 2026-12-28. Use [stable records](progress/) for the [chart](progress-guide.md), [agent capabilities](../reference/agent-capabilities.md) for runnable combinations and [validation records](../validation/evidence-map.md) for historical gates. A merged interface can still be experimental. Dated plans preserve the original targets.

## Active roadmap work

[Optional GPU acceleration](gpu.md) is in progress under [#163](https://github.com/chaeeundad/baandi/issues/163) (2026-12-13).
The CPU remains the default and numerical reference. The first target is
a verified FP64 norm-conserving PBE SCF calculation on one NVIDIA H200.
This main revision has no supported GPU runtime or published mainline benchmark.
The [milestone](progress/validation-gpu-nc-pbe.json) tracks this pilot separately
from the CPU performance target.

## Merged scope and evidence

The [earlier audit](https://github.com/chaeeundad/baandi/pull/251) covers
`b6df0274`. This update follows the first-parent merges through #213 (including #220, #270, #212, #248 and #240).
Use `git log --first-parent --oneline b6df0274..6f8811af` to check the update interval.
For work integrated through a combined PR, use the merged implementation and
its receipts even when an earlier component PR remains open.

The measurements belong to the revisions named in each receipt. [Scoped CI](../reference/pr-regression-policy.md) (#234) checks regressions. It cannot establish scientific accuracy or certify a blind VDD trial.

| Area | Merged | Evidence and remaining boundary |
|---|---|---|
| Ground states and structures | [Reference SCF](../design/reference-scf.md), NC LDA/PBE, k meshes, supported spin and occupation sectors, D3, forces, stress and relaxation | [Structural checks](../validation/forces.md) and [cell scope](../validation/cell-relaxation.md). General magnetic accuracy, free-moment PBE qualification and spectral completeness (#227) remain open. |
| Augmented datasets | USPP and PAW SCF, [forces and stress](../../tests/reference/uspp-paw/s4c-oracles-2026-12-08/) and restricted relaxation. #263 adds an [optional warm start](../../tests/reference/uspp-paw/relax-warm-2026-12-13/). | The original QE comparisons used symmetry off. [Symmetry for derivatives](../../tests/reference/uspp-paw/sym-derivs-2026-12-13/) (#258) requires unpolarized fixed occupations and a single density grid. Keep symmetry off for relaxation. [Absolute PAW energies](../../tests/reference/uspp-paw/def-baandi-003-2026-12-07/) remain unqualified. |
| Augmented post-SCF | #252 adds [fixed-density bands, DOS and NSCF](../../tests/reference/uspp-paw/nscf-bands-2026-12-13/) on single and dual grids. | Unpolarized insulators, Davidson, symmetry off, frozen PAW occupation matrix. No NSCF band checkpoints. The [U0 radial probe](../../tests/reference/uspp-paw/dftu-u0-2026-12-14/) (#265) does not enable augmented DFT+U. |
| Ionic motion | [Fixed-cell NVE BOMD](../../crates/dft-engine/src/md.rs) (#209) and [central displacements](../../crates/dft-engine/src/phonon.rs) (#210) on NC pure PW. #217 adds FD timings. | [Phase 1 limits](md-phonons-plan.md) include bounded v3 restart, append-only trajectory (#212), and fixed-cell NVT-CSVR (#213); legacy v1/v2 restart is incompatible. Timing instrumentation supplies no speed claim. |
| Linear response | #231 adds opt-in [DFPT](../decisions/0071-phonon-dfpt-linear-response.md) for single-rank gapped nonmagnetic 3D NC LDA without NLCC. | [Si FD, QE ph.x and DFPT ladder](../../tests/reference/phonon_dfpt/) covers specific meshes and q points. Coarse-mesh imaginary modes changed with k sampling. No polar LO–TO correction. |
| PW+AO | Nonmagnetic post-SCF (#171), v2 continuation (#172), symmetry (#173), frozen-Miller stress and cell relaxation (#175). #255 extends #197 and #199 to selected multi-k collinear NC states and [free-moment starts](../../crates/dft-cli/tests/pwao_free_spin_hubbard_cli.rs). | [Composition limits](../reference/agent-capabilities.md#electronic-scf) apply separately. No MPI, symmetry or derivatives on that spin path. [Equal-accuracy speed qualification](../../tests/reference/pw-ao-baseline/) remains open. |
| Dudarev U | #59, #193 and #174 cover SCF and starts. #255 adds [frozen-U bands, DOS and NSCF](../../crates/dft-cli/tests/pwao_collinear_hubbard_bands_dos.rs) for selected NC pure-PW and PW+AO states. #267 adds opt-in delayed joint mixing. | [Derivative limits](#dftu-derivative-update-2026-12-14) apply independently. Synthetic parity tests do not qualify oxide ground states. |
| Response | Bands/DOS, NSCF, dielectric, RPA, projection, Wannier interchange and experimental cRPA. #194 restricts NSCF reuse. | [SrVO3 quick comparison](../../tests/reference/response/crpa/dev08-2026-11-30/) (#38) and [follow-ups](../../tests/reference/response/crpa/dev08-2026-12-01/) (#109) retain convention and bare-U differences. No general U/J qualification or automatic Hubbard handoff. |
| Multiscale | Continuum and fixed-potential SCF, QM/MM, subtractive QM/MLIP and CES/CES2. #106, #129, #138 and #140 cover native coupling, in-memory grids, persistent sessions, ASE and multi-rank LAMMPS. | [Backend contract](../research/extensible-dft/dft-ces-provenance-and-lammps-contract.md). [Collective QM checks](../../tests/reference/ces-qm-mpi/) (#170, #177, #195) cover fixed-frame nonmagnetic NC PW. The [paper comparison](../../artifacts/dft-ces2-jacs-au-2025-validation.html) leaves wettability open (#180). |
| Bulk transport | [CRTA](../validation/transport-t1-crta.md) (#185) for serial nonmagnetic NC pure PW at fixed chemical potential on tested Na and n-type MgO. | #268 adds a separate [p-type MgO example](../research/transport-t2-wannier-subspace.md) at 300 K with an existing Wannier subspace. The direct rule remains diagnostic. |
| NEGF | [Zero-bias bulk](../validation/negf-phase2-p2a.md) (#235), [junctions](../validation/negf-phase2-p2b.md), [fixed-H finite bias](../validation/negf-phase3-iv.md) and [model self-consistency](../validation/negf-phase4-keldysh-scf.md) (#250). | [Example 21](../../examples/21-negf-poisson-3d-model/README.md) couples the #246 Poisson kernel to an orthonormal Hartree tight-binding model on one rank. [#248](https://github.com/chaeeundad/baandi/pull/248) adds the [orthonormal fixed-H TOML workflow](../reference/negf-workflow.md) with single-rank pure-Rust faer same-producer cache reuse. [#240](https://github.com/chaeeundad/baandi/pull/240) adds [library-only nonorthogonal fixed-H and collinear spin/TMR](../validation/negf-phase4ab-nonortho-spin.md). No SOC, spin flip, or full 3D Kohn–Sham device transport. |
| KKR-CPA | [Experimental spherical ASA and single-site CPA](../validation/kkr-cpa-threeway-report.md) (#253). | Nonmagnetic only. The qualified Ag50Pd50 start uses converged pure Ag and Pd checkpoints. Raw atomic starts can fail. Residual differences with JuKKR and MuST remain. |
| Runtime and agents | [Schema and recipes](../agent-guide/README.md), reference v2, Python/ASE, [hi and MCP](../user/baandi-hi.md) (#149), evaluation fixtures (#196), capability guide (#233) and [shared TOML](../architecture/shared-toml-workflows.md) (#244) | [Workflow v1](../../crates/dft-cli/src/workflow.rs) shares SCF across bands/DOS on single-rank nonmagnetic fixed-occupation pure PW. Named samples are explicit. Dynamic MPI/MKL builds disable persistent reuse. |
| Execution and verification | CPU threads, MPI and optional MKL, dense-mesh memory changes (#198), complex Davidson/FFT memory work (#270) and skipping an unused initial-density integration (#220), [formal checks](../research/extensible-dft/formal-verification-map.md) and ACWF smoke records (#101) | [Matched-model benchmarks](../performance/comparison-rules.md). No general QE speed claim follows from these scoped changes; broader all-electron qualification and stable release remain separate gates. |

## DFT+U derivative update (2026-12-14)

[#208](https://github.com/chaeeundad/baandi/pull/208) adds forces and [#261](https://github.com/chaeeundad/baandi/pull/261) adds analytic frozen-Miller stress for serial NC pure PW with fixed occupations and atomic or ortho-atomic projectors. The ZnO stress comparison uses matched projector conventions with QE 7.6; it does not establish stock QE projector identity or material-wide validation. Active-U relaxation, Pulay assessment, PW+AO and multi-rank derivatives are not supported by these changes. The [DFTU-2 milestone](progress/dft-dftu2.json) remains active: the [original qualification](../../tickets/DFTU-2.md) also calls for wider materials coverage, MPI and formal items not established by these PRs.

## Reading the receipts

- [MD #209](https://github.com/chaeeundad/baandi/pull/209) reports harmonic time-step halving and reversibility tests. The local audit used an integrated candidate. This checks integrator behavior and does not qualify material trajectories or a separate blind trial.
- [FD #210](https://github.com/chaeeundad/baandi/pull/210) separates commensurate comparisons from interpolation. At K the interpolated discrepancy fell to 8.62 cm⁻¹ on the larger supercell, still above the 1.5 cm⁻¹ soft target. Keep that limit separate from the [DFPT ladder](../../tests/reference/phonon_dfpt/si_ladder_receipt.json).
- [Workflow #244](https://github.com/chaeeundad/baandi/pull/244) records scoped plan, schema and cache checks against candidate tree `7663931d`. [Poisson #246](https://github.com/chaeeundad/baandi/pull/246) reports eight kernel checks on `afe416cb`. Neither receipt tests a coupled device calculation.
- For [#235](https://github.com/chaeeundad/baandi/pull/235), read the holdout B amendment and the singular band-centre failure in the [Phase 2a receipt](../validation/negf-phase2-p2a.md). The CLI round trip used synthetic pseudopotentials. A model labelled Al is not real-UPF Al transport evidence.

## Outside this checkout

- [GPU acceleration](gpu.md) remains active. Draft #256 is outside this CPU snapshot. Use the [GPU milestone](progress/validation-gpu-nc-pbe.json) for release status.
- #250 integrates the model work from #236–238, #247 and #249. This does not enable arbitrary spin or overlap matrices in the 3D CLI or a shared NEGF workflow stage.
- NPT and long physical NVT trajectory qualification remain outside the [merged MD scope](md-phonons-plan.md). [State exploration](esle.md) and broader phonon optimization (#216) remain separate work.
- The blind VDD trial remains separate from the fixture tests. No blind result is claimed here.
