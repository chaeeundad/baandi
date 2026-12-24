# BAANDI roadmap snapshot

Source: [BAANDI main at 8dd2783e8e20adc9df98651a5ab07ee54c13c3b9](https://github.com/chaeeundad/baandi/tree/8dd2783e8e20adc9df98651a5ab07ee54c13c3b9).

Counts track named milestones, not engineering effort or release readiness. Completed means the declared slice is merged. Retired items do not count.

| Area | Milestone | State | Evidence |
|---|---|---|---|
| dft | USPP/PAW analytic forces and stress on supported paths; matched QE 7.6 cases | done | [Source](https://github.com/chaeeundad/baandi/pull/205) |
| dft | USPP/PAW single-grid crystal symmetry including fixed-occupation unpolarized forces and frozen-Miller stress | done | [Source](https://github.com/chaeeundad/baandi/blob/main/tests/reference/uspp-paw/sym-derivs-2026-12-13/README.md) |
| dft | DFT+U energy and SCF in qualified spin/occupation combinations | done | [Source](https://github.com/chaeeundad/baandi/pull/59) |
| dft | DFT+U forces and frozen-Miller stress merged for serial fixed-occupation NC pure PW; broader qualification in progress | active | [Source](https://github.com/chaeeundad/baandi/pull/261) |
| dft | DFT-D3 dispersion (supported paths) | done | [Source](https://github.com/chaeeundad/baandi/blob/main/docs/feature-status.json) |
| dft | Collinear spin with fixed spin populations | done | [Source](https://github.com/chaeeundad/baandi/blob/main/docs/feature-status.json) |
| dft | NC forces, stress and fixed-/variable-cell relaxation | done | [Source](https://github.com/chaeeundad/baandi/blob/main/docs/feature-status.json) |
| dft | Qualify the free-total-moment PBE production route | active | [Source](https://github.com/chaeeundad/baandi/blob/main/tickets/G4D-FREE-MOMENT-PBE.md) |
| dft | Experimental nonmagnetic spherical ASA KKR and single-site CPA on tested starts | done | [Source](https://github.com/chaeeundad/baandi/blob/main/docs/validation/kkr-cpa-threeway-report.md) |
| dft | Gamma, explicit k-points, Monkhorst–Pack and supported symmetry reduction | done | [Source](https://github.com/chaeeundad/baandi/blob/main/docs/feature-status.json) |
| dft | Fixed-cell NC NVE BOMD and central finite-displacement phonons | done | [Source](https://github.com/chaeeundad/baandi/blob/main/docs/roadmap/md-phonons-plan.md) |
| dft | Fermi–Dirac occupations for supported sectors | done | [Source](https://github.com/chaeeundad/baandi/blob/main/docs/feature-status.json) |
| dft | Standalone constant-permittivity 3D Poisson kernel with periodic transverse and Dirichlet end planes | done | [Source](https://github.com/chaeeundad/baandi/pull/246) |
| dft | Norm-conserving plane-wave SCF; LDA/PBE | done | [Source](https://github.com/chaeeundad/baandi/blob/main/README.md) |
| dft | Native PAW one-centre SCF implemented; absolute-energy qualification tracked separately | active | [Source](https://github.com/chaeeundad/baandi/issues/188) |
| dft | Single-rank NC LDA insulating DFPT phonons without NLCC or LO–TO splitting | done | [Source](https://github.com/chaeeundad/baandi/blob/main/tests/reference/phonon_dfpt/README.md) |
| dft | Electronic-state discovery, comparison and branch tracking | planned | [Source](https://github.com/chaeeundad/baandi/blob/main/README.md) |
| dft | Augmented UPF reader and transforms for supported USPP/PAW datasets; named rejection cases | done | [Source](https://github.com/chaeeundad/baandi/pull/108) |
| dft | Native USPP overlap, augmentation and SCF on supported paths | done | [Source](https://github.com/chaeeundad/baandi/pull/133) |
| response | Fixed-density bands, DOS and NSCF including unpolarized insulating USPP/PAW with Davidson | done | [Source](https://github.com/chaeeundad/baandi/blob/main/tests/reference/uspp-paw/nscf-bands-2026-12-13/README.md) |
| response | Experimental cRPA with SrVO3 workflow comparison | done | [Source](https://github.com/chaeeundad/baandi/blob/main/tests/reference/response/crpa/dev08-2026-12-01/README.md) |
| response | Broader cRPA convergence and external reference qualification | active | [Source](https://github.com/chaeeundad/baandi/pull/109) |
| response | Serial NC bulk CRTA at fixed chemical potential for tested Na and n-type MgO | done | [Source](https://github.com/chaeeundad/baandi/blob/main/docs/validation/transport-t1-crta.md) |
| response | Bulk and junction transmission, fixed-H I–V and single-rank orthonormal 3D Hartree model CLI | done | [Source](https://github.com/chaeeundad/baandi/pull/250) |
| response | Localized projections and Wannier90 interchange | done | [Source](https://github.com/chaeeundad/baandi/blob/main/docs/feature-status.json) |
| response | Dielectric response and ACFDT–RPA correlation energy in supported cases | done | [Source](https://github.com/chaeeundad/baandi/blob/main/docs/roadmap/rpa-crpa-plan.md) |
| cli | Agent guide and intent evaluations, with fixtures and checker merged and broader evaluation pending | active | [Source](https://github.com/chaeeundad/baandi/pull/196) |
| cli | Structure import and standard electronic-structure output formats | done | [Source](https://github.com/chaeeundad/baandi/blob/main/docs/feature-status.json) |
| cli | Guided, licensed pseudopotential acquisition and verification | planned | [Source](https://github.com/chaeeundad/baandi/blob/main/docs/feature-status.json) |
| cli | Progress stream, watch and supported checkpoint/restart | done | [Source](https://github.com/chaeeundad/baandi/blob/main/docs/feature-status.json) |
| cli | Generated input schema and key reference | done | [Source](https://github.com/chaeeundad/baandi/pull/67) |
| cli | Typed TOML input, preflight and CLI execution | done | [Source](https://github.com/chaeeundad/baandi/blob/main/docs/cli.md) |
| cli | Shared single-rank SCF for bands and DOS with explicit named samples | done | [Source](https://github.com/chaeeundad/baandi/pull/244) |
| deployment | Python/ASE adapter and user-hosted MCP | done | [Source](https://github.com/chaeeundad/baandi/blob/main/crates/baandi-mcp/README.md) |
| deployment | Rust/Python regression and Lean CI | done | [Source](https://github.com/chaeeundad/baandi/pull/89) |
| deployment | Rust source build with optional MPI and MKL | done | [Source](https://github.com/chaeeundad/baandi/blob/main/README.md) |
| deployment | Document and qualify the first stable release | planned | [Source](https://github.com/chaeeundad/baandi/blob/main/README.md) |
| multiscale | ASE CES backend and real multi-rank LAMMPS qualification | done | [Source](https://github.com/chaeeundad/baandi/blob/main/docs/research/extensible-dft/dft-ces-provenance-and-lammps-contract.md) |
| multiscale | Persistent LAMMPS session and in-memory QM/MM grid exchange | done | [Source](https://github.com/chaeeundad/baandi/blob/main/docs/research/extensible-dft/dft-ces-provenance-and-lammps-contract.md) |
| multiscale | Opt-in DFT-CES2 collective QM MPI for fixed-geometry nonmagnetic NC pure PW | done | [Source](https://github.com/chaeeundad/baandi/pull/170) |
| multiscale | 3D DFT-CES(2) grid coupling with external runners | done | [Source](https://github.com/chaeeundad/baandi/pull/39) |
| multiscale | Fixed-potential DFT in supported implicit solvent | done | [Source](https://github.com/chaeeundad/baandi/blob/main/docs/decisions/0062-grand-canonical-dft-seam.md) |
| multiscale | Self-consistent implicit solvation | done | [Source](https://github.com/chaeeundad/baandi/blob/main/docs/decisions/0061-typed-electrostatics-and-solvation-seam.md) |
| multiscale | Electrostatic QM/MM embedding | done | [Source](https://github.com/chaeeundad/baandi/pull/39) |
| multiscale | Native serial LAMMPS DFT-CES(2) driver and synchronized sample validation | done | [Source](https://github.com/chaeeundad/baandi/pull/106) |
| multiscale | Subtractive QM/MLIP coupling seam, not a native MLIP-MD driver | done | [Source](https://github.com/chaeeundad/baandi/pull/39) |
| mixed-basis | NC PW+AO Dudarev SCF and selected frozen-U post-SCF paths merged, derivatives pending | active | [Source](https://github.com/chaeeundad/baandi/pull/255) |
| mixed-basis | Nonmagnetic NC PW+AO Γ and general k, fixed/FD, Pulay and fixed-cell relax | done | [Source](https://github.com/chaeeundad/baandi/pull/60) |
| mixed-basis | Equal-accuracy PW versus PW+AO end-to-end wall-time baseline | active | [Source](https://github.com/chaeeundad/baandi/issues/103) |
| mixed-basis | Γ-only NC PW+AO constrained collinear SCF with fixed populations or fixed-moment FD | done | [Source](https://github.com/chaeeundad/baandi/pull/199) |
| mixed-basis | NC PW+AO free-moment PBE Fermi–Dirac SCF with species-label magnetization starts | done | [Source](https://github.com/chaeeundad/baandi/blob/main/crates/dft-cli/tests/pwao_free_spin_hubbard_cli.rs) |
| mixed-basis | PW+AO frozen-Miller Pulay stress and variable-cell relaxation for supported nonmagnetic NC cases | done | [Source](https://github.com/chaeeundad/baandi/pull/175) |
| mixed-basis | Nonmagnetic NC PW+AO symmetry, v2 continuation and post-SCF workflows on separate supported paths | done | [Source](https://github.com/chaeeundad/baandi/blob/main/docs/roadmap/README.md) |
| validation | ACWF all-electron qualification beyond smoke tests | active | [Source](https://github.com/chaeeundad/baandi/pull/101) |
| validation | Lean build and axiom gates for covered models | done | [Source](https://github.com/chaeeundad/baandi/blob/main/formal/BaandiMath/README.md) |
| validation | Optional GPU acceleration for verified FP64 NC PBE SCF on one H200 | active | [Source](https://github.com/chaeeundad/baandi/issues/163) |
| validation | Stored same-UPF QE reference evidence for documented cases | done | [Source](https://github.com/chaeeundad/baandi/blob/main/tests/reference/README.md) |
| validation | Reach the same-accuracy, same-parallel-model wall-time target | active | [Source](https://github.com/chaeeundad/baandi/blob/main/docs/performance/comparison-rules.md) |
| validation | Standard SCF stopping and independent fixed-point verification | done | [Source](https://github.com/chaeeundad/baandi/blob/main/docs/feature-status.json) |
