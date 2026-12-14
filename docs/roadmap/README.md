# BAANDI roadmap

Merged feature audit at [main b6df0274](https://github.com/chaeeundad/baandi/commit/b6df0274c51a06a184cbb075302cb0b9115c337a), 2026-12-13. Use [stable records](progress/) for the [chart](progress-guide.md), [agent capabilities](../reference/agent-capabilities.md) for runnable combinations and [validation records](../validation/evidence-map.md) for historical gates. A merged interface can still be experimental. Dated plans preserve the original targets.

## Active roadmap work

[Optional GPU acceleration](gpu.md) is in progress under [#163](https://github.com/chaeeundad/baandi/issues/163) (2026-12-13).
The CPU remains the default and numerical reference. The first target is
a verified FP64 norm-conserving PBE SCF calculation on one NVIDIA H200.
There is no supported GPU runtime or GPU benchmark result yet.
The [milestone](progress/validation-gpu-nc-pbe.json) tracks this pilot separately
from the CPU performance target.

## Merged scope and evidence

The audit matched all 144 main-targeted merged PRs returned on 2026-12-13 to ancestors of the pinned commit, including the tip itself. To repeat, take the merge OIDs from `gh pr list --base main --state merged --limit 500 --json number,mergeCommit` and check each with `git merge-base --is-ancestor OID b6df0274`. Later merges fall outside this snapshot except where noted. Changes integrated via parent branches include #65 (`3380f766`) and #229 (`6ce36a1d`).

The measurements belong to the revisions named in each receipt. [Scoped CI](../reference/pr-regression-policy.md) (#234) checks regressions. It cannot establish scientific accuracy or certify a blind VDD trial.

| Area | Merged | Evidence and remaining boundary |
|---|---|---|
| Ground states and structures | [Reference SCF](../design/reference-scf.md), NC LDA/PBE, k meshes, supported spin and occupation sectors, D3, forces, stress and relaxation | [Structural checks](../validation/forces.md) and [cell scope](../validation/cell-relaxation.md). General magnetic accuracy, free-moment PBE qualification and spectral completeness (#227) remain open. |
| Augmented datasets | USPP and PAW SCF, analytic derivatives (#201, #204, #205), restricted relaxation. #211, #214, #215, #219, #224–226 and #229 cover symmetry preflight, covariance, guards and SCF integration. | [Matched derivatives](../../tests/reference/uspp-paw/s4c-oracles-2026-12-08/) used symmetry off. Only nonmagnetic single-grid energy SCF admits auto symmetry. [Real P1 and C3 controls](../../tests/reference/uspp-paw/sym-scf-2026-12-11/ec2-c3-p1-2026-12-12/) (#245) compare full and reduced meshes. They do not resolve the [absolute PAW energy offset](../../tests/reference/uspp-paw/def-baandi-003-2026-12-07/). |
| Ionic motion | [Fixed-cell NVE BOMD](../../crates/dft-engine/src/md.rs) (#209) and [central displacements](../../crates/dft-engine/src/phonon.rs) (#210) on NC pure PW. #217 adds FD timings. | [Phase 1 limits](md-phonons-plan.md) include full-history restart. Timing instrumentation supplies no speed claim. |
| Linear response | #231 adds opt-in [DFPT](../decisions/0071-phonon-dfpt-linear-response.md) for single-rank gapped nonmagnetic 3D NC LDA without NLCC. | [Si FD, QE ph.x and DFPT ladder](../../tests/reference/phonon_dfpt/) covers specific meshes and q points. Coarse-mesh imaginary modes changed with k sampling. No polar LO–TO correction. |
| PW+AO | #60 plus nonmagnetic post-SCF (#171), v2 continuation (#172), symmetry (#173), frozen-Miller stress and cell relaxation (#175). #197 and #199 open Γ-only constrained collinear NC SCF. | [Composition limits](../reference/agent-capabilities.md#electronic-scf) apply separately. Spin does not inherit MPI, symmetry, derivatives or post-SCF. [Baseline](../../tests/reference/pw-ao-baseline/) and setup changes #202–203 leave equal-accuracy speed qualification open. |
| Dudarev U | #59 reference spin or Fermi–Dirac SCF, #193 site starts, #174 nonmagnetic NC PW+AO Fermi–Dirac SCF | [Synthetic checks](../../tests/reference/hubbard/) do not qualify oxide ground states. Active-U derivatives, relaxation and frozen-U post-SCF remain outside this interface. |
| Response | Bands/DOS, NSCF, dielectric, RPA, projection, Wannier interchange and experimental cRPA. #194 restricts NSCF reuse. | [SrVO3 quick comparison](../../tests/reference/response/crpa/dev08-2026-11-30/) (#38) and [follow-ups](../../tests/reference/response/crpa/dev08-2026-12-01/) (#109) retain convention and bare-U differences. No general U/J qualification or automatic Hubbard handoff. |
| Multiscale | Continuum and fixed-potential SCF, QM/MM, subtractive QM/MLIP and CES/CES2. #106, #129, #138 and #140 cover native coupling, in-memory grids, persistent sessions, ASE and multi-rank LAMMPS. | [Backend contract](../research/extensible-dft/dft-ces-provenance-and-lammps-contract.md). [Collective QM checks](../../tests/reference/ces-qm-mpi/) (#170, #177, #195) cover fixed-frame nonmagnetic NC PW. The [paper comparison](../../artifacts/dft-ces2-jacs-au-2025-validation.html) leaves wettability open (#180). |
| Transport | #223 [fixed-block transmission](../../crates/dft-negf/src/lib.rs), #235 [principal layers](../../crates/dft-negf/src/principal_layer.rs) and standalone [negf-bulk](../../crates/dft-cli/src/negf.rs). Optional SMV frozen-window disentanglement in subspace. | [Kwant and TBtrans](../../tests/reference/negf/) cover Phase 1. [Phase 2a](../validation/negf-phase2-p2a.md) checks orthonormal zero-bias uniform leads with model oracles and synthetic NC round trips. #241 is a [GNR illustration](../../artifacts/gnr-negf-iv-visualizer.html). #246 adds only an [orthorhombic Poisson kernel](../../crates/dft-physics/src/mixed_poisson.rs) with periodic transverse and Dirichlet end planes and [kernel tests](../../crates/dft-physics/tests/mixed_poisson_3d.rs). |
| Runtime and agents | [Schema and recipes](../agent-guide/README.md), reference v2, Python/ASE, [hi and MCP](../user/baandi-hi.md) (#149), evaluation fixtures (#196), capability guide (#233) and [shared TOML](../architecture/shared-toml-workflows.md) (#244) | [Workflow v1](../../crates/dft-cli/src/workflow.rs) shares SCF across bands/DOS on single-rank nonmagnetic fixed-occupation pure PW. Named samples are explicit. Dynamic MPI/MKL builds disable persistent reuse. |
| Execution and verification | CPU threads, MPI and optional MKL, dense-mesh memory changes (#198), [formal checks](../research/extensible-dft/formal-verification-map.md) and ACWF smoke records (#101) | [Matched-model benchmarks](../performance/comparison-rules.md), broader all-electron qualification and stable release remain separate gates. |

## DFT+U derivative update (2026-12-14)

[#208](https://github.com/chaeeundad/baandi/pull/208) adds forces and [#261](https://github.com/chaeeundad/baandi/pull/261) adds analytic frozen-Miller stress for serial NC pure PW with fixed occupations and atomic or ortho-atomic projectors. The ZnO stress comparison uses matched projector conventions with QE 7.6; it does not establish stock QE projector identity or material-wide validation. Active-U relaxation, Pulay assessment, PW+AO and multi-rank derivatives are not supported by these changes. The [DFTU-2 milestone](progress/dft-dftu2.json) remains active: the [original qualification](../../tickets/DFTU-2.md) also calls for wider materials coverage, MPI and formal items not established by these PRs.

## Reading the receipts

- [MD #209](https://github.com/chaeeundad/baandi/pull/209) reports harmonic time-step halving and reversibility tests. The local audit used an integrated candidate. This checks integrator behavior and does not qualify material trajectories or a separate blind trial.
- [FD #210](https://github.com/chaeeundad/baandi/pull/210) separates commensurate comparisons from interpolation. At K the interpolated discrepancy fell to 8.62 cm⁻¹ on the larger supercell, still above the 1.5 cm⁻¹ soft target. Keep that limit separate from the [DFPT ladder](../../tests/reference/phonon_dfpt/si_ladder_receipt.json).
- [Workflow #244](https://github.com/chaeeundad/baandi/pull/244) records scoped plan, schema and cache checks against candidate tree `7663931d`. [Poisson #246](https://github.com/chaeeundad/baandi/pull/246) reports eight kernel checks on `afe416cb`. Neither receipt tests a coupled device calculation.
- For [#235](https://github.com/chaeeundad/baandi/pull/235), read the holdout B amendment and the singular band-centre failure in the [Phase 2a receipt](../validation/negf-phase2-p2a.md). The CLI round trip used synthetic pseudopotentials. A model labelled Al is not real-UPF Al transport evidence.

## Outside this checkout

- **Unmerged drafts** include MD streaming and NVT (#212–213), broader Hubbard derivatives and NSCF (#230, #243, with #200 a held specification), start controls (#232), seeded-start optimization (#220), equal-accuracy dataset measurements (#79), and Boltzmann transport (#185, #239). The older spin draft #122 does not define the merged #199 boundary.
- **Transport drafts** under [#222](https://github.com/chaeeundad/baandi/issues/222) cover junctions (#236), finite bias (#237), density and self-consistency (#238), overlap and spin (#240), task/cache adapters (#242, #248) and 3D coupling and model CLI (#247, #249). No full self-consistent 3D Poisson–NEGF workflow ships here.
- **Research and planned work** include [KKR-CPA feasibility](https://github.com/chaeeundad/baandi/issues/221), broader phonon optimization (#216), NPT and [state exploration](esle.md). The blind VDD trial is separate verification work. Neither a proposal nor a fixture holdout establishes that it shipped or passed.
