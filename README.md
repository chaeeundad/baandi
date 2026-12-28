<p align="center"><img src="docs/img/development-status.svg" alt="In active development. Not a stable release."></p>

<p align="center"><img src="docs/img/baandi-logo.webp" alt="BAANDI: Bridging Agents And Numerical Density-functional Interfaces" width="720"></p>

<p align="center"><b>English</b> · <a href="README.ko.md">한국어</a> · <a href="README.ja.md">日本語</a> · <a href="README.zh.md">中文</a> · <a href="README.es.md">Español</a> · <a href="README.pt.md">Português</a></p>

# BAANDI

![Roadmap progress by category](https://raw.githubusercontent.com/chaeeundad/baandi/roadmap-progress/progress-en.svg)

The bars count merged milestones in the current roadmap, not time spent or release readiness. [Milestone list and evidence](https://github.com/chaeeundad/baandi/blob/roadmap-progress/ROADMAP-SNAPSHOT.md).

**BAANDI (Bridging Agents And Numerical Density-functional Interfaces) is an open-source electronic-structure engine written in Rust.** It starts with plane-wave Kohn–Sham DFT. Its longer-term goal is to connect computational methods across scales, while testing how scientific software can be built and verified when AI agents write the implementation.

## Why BAANDI?

Quantum ESPRESSO, VASP, ABINIT, CP2K, SIESTA, and LAMMPS already embody decades of work. BAANDI starts from a different question: **if AI lowers the cost of implementation, can we test scientific ideas that were previously too expensive to put into code?**

Consider an electrode–electrolyte interface. DFT can describe charge transfer at the surface, molecular dynamics can sample solvent motion, and a machine-learned interatomic potential (MLIP) may make larger systems tractable. Controlling electrode potential or modeling the solvent response requires further physical choices. The researcher has to reconcile input and output formats, units, and the meaning of exchanged quantities before drawing a conclusion. BAANDI aims to make those connections explicit, reusing validated external engines where appropriate rather than rewriting everything.

## Four directions for the project

1. **An electronic-structure engine.** Explicit numerical algorithms build the Hamiltonian, solve eigenproblems, update density, and run SCF. The mixed-basis work explores adding localized atomic orbitals to cell-wide plane waves, not dividing the cell into separate PW and AO regions. RPA and cRPA are research directions for electronic correlation and screening.
2. **Exploration of electronic states.** SCF convergence identifies a self-consistent state, which need not be the lowest-energy state. Initial density, magnetic moments, or orbital occupations can lead to different solutions. We want to compare those solutions and track them as structures or conditions change, without claiming a global-minimum guarantee.
3. **Multiscale simulation.** Implicit solvation, grand-canonical DFT, QM/MM and DFT-CES, and coupling to MLIPs address different pieces of a problem. The [coupling design](docs/architecture/scientific-coupling.md) describes what the methods should exchange. Listing the methods is not a claim that every combination is supported.
4. **An engine that agents can use.** Agents should receive structured state with units and schema information instead of guessing from log text. We distinguish the numerical core, scientific state, runtime controls, integration with external engines, and the agent interface. The numerical engine decides whether SCF converged. Agent interventions should be limited to allowed control points and leave a record.

For example, **which structure and electronic state favor methane adsorption and activation on TiO<sub>2</sub>?** An agent might compare surfaces and adsorption sites, try different initial states, and propose follow-up calculations involving defects or solvent. This is a research workflow we want to enable, not a fully autonomous feature shipped today. See development status below for what is actually implemented and validated.

## Why Rust?

We chose Rust for working with coding agents, not because a DFT engine in Rust was the original goal. Types help distinguish quantities such as energy, density, and charge. Compiler feedback and the memory rules of safe Rust help catch mistakes early, and module boundaries help separate physical models from numerical and external backends. None of this makes a calculation physically correct by itself.

## AI writes the implementation. What evidence should we require?

AI coding agents have written the implementation from the outset. Humans define the scientific question, choose the physical assumptions and tolerances, interpret the results, and decide which changes to accept. Agents investigate, implement, test, and report failures and limitations. We call this **AI-native Verification-Driven Development**. It is not a claim that every change follows strict test-first development. Code and tests can share the same mistaken assumptions, particularly when written by the same agent.

We therefore look for five distinct kinds of evidence: software regression and integration tests; comparisons with independent reference codes such as Quantum ESPRESSO; [Lean 4 proofs](docs/research/extensible-dft/formal-verification-map.md) with explicit assumptions; physical checks such as force versus energy derivative, stress versus strain, and symmetry; and reproducible wall-time measurements at matched accuracy and resources. A theorem about a mathematical model does not certify the Rust path, floating-point behavior, or physical applicability. A reference-code match or a speedup supports only the tested conditions.

Fast code generation introduces its own maintenance risks. A clear model, a reproducible benchmark, or a counterexample someone else can test may be worth more than another thousand lines of implementation.

## Contribute evidence, not just code

BAANDI builds on existing software; it is meant to offer researchers another option, not to replace the tools they already trust. A proposed physical model, a reference dataset, an independent comparison, a counterexample, a Lean proof, or a better example can all be useful contributions. Human- and agent-written changes must meet the same validation standards. [Read the full project essay (Korean)](docs/baandi-introduction.ko.md).

## Development Status

BAANDI remains experimental and needs independent validation for scientific conclusions. In addition to the silicon insulating workflow, it implements limited-validation collinear spin, Fermi–Dirac occupations, forces/stress and unpolarized fixed-occupation relaxation. Free-moment PBE remains unqualified and uses the strict-oracle fallback.

Recent work, 2026-11-26 to 2026-12-13 (details in the tables below and in the linked ADRs):

- **RPA and cRPA.** Many-band NSCF (R1, [ADR 0052](docs/decisions/0052-nscf-band-checkpoint.md)), dielectric matrices (R2, [ADR 0054](docs/decisions/0054-response-chi0-conventions.md)) and the ACFDT–RPA correlation energy (R3, [ADR 0055](docs/decisions/0055-rpa-acfdt-correlation.md)) are accepted after real runs of Quantum ESPRESSO, Yambo and ABINIT on dev08 (results below). Stage R4 adds `baandi subspace` (atomic-orbital projection, [ADR 0059](docs/decisions/0059-subspace-atomic-projection.md)), `baandi wannier-export` (Wannier90 files and gauge import, [ADR 0060](docs/decisions/0060-wannier90-file-interface.md)) and `baandi crpa` (constrained RPA slice 1 with a Madelung q = 0 head, [ADR 0063](docs/decisions/0063-crpa-conventions.md)); metals with Fermi–Dirac occupations are supported. R4 includes an SrVO3 comparison with RESPACK. Check projection and gauge conventions separately for QE `projwfc.x` and Wannier90.
- **Relaxation.** The ionic stop rule is the atomic force norm and FIRE uses ASE units ([ADR 0056](docs/decisions/0056-relax-stop-rule-and-fire-units.md)); the default SCF threshold inside a relaxation is tied to the force tolerance ([ADR 0057](docs/decisions/0057-relax-force-tied-scf-threshold.md)); an opt-in preconditioned L-BFGS, `method = "precon_lbfgs"` ([ADR 0058](docs/decisions/0058-precon-lbfgs-ionic-optimizer.md), Proposed), needed fewer evaluations than BFGS on most of the dev08 benchmark cases (see the status table). The symmetry start check no longer rejects clipped symmetric atomic starts.
- **Implicit solvation, grand-canonical DFT, and QM/MM / DFT-CES(2) embedding (Tracks B and C).** The extensible-DFT program ([decision log](docs/research/extensible-dft/decision-log.md)) merged self-consistent implicit solvation ([ADR 0061](docs/decisions/0061-typed-electrostatics-and-solvation-seam.md), 2026-11-29), fixed-potential grand-canonical DFT ([ADR 0062](docs/decisions/0062-grand-canonical-dft-seam.md), 2026-11-30), and periodic electrostatic QM/MM, DFT-CES(2) 3D grid coupling and subtractive QM/MLIP ([ADR 0064](docs/decisions/0064-qmmm-dft-ces-and-subtractive-embedding-seam.md), 2026-11-30) into main, each with Lean 4 proofs under `formal/` (80 axiom-checked statements total; [formal verification map](docs/research/extensible-dft/formal-verification-map.md)). The opt-in mixed plane-wave/atomic-orbital solver (Track A) is also on main. See the Roadmap for its limits.
- **Usability.** One entry point: `baandi` runs the job chosen by `[task]` in `input.toml`, writes a `progress.jsonl` stream and `baandi watch` shows a running or finished job ([ADR 0053](docs/decisions/0053-single-entry-and-progress-stream.md), Proposed). Inputs can use a compact `[structure]` table or a POSCAR or extended XYZ file directly. DFT-D3 dispersion ([ADR 0048](docs/decisions/0048-dftd3-dispersion.md)) is an optional build feature.
- **Speed and generality.** The accelerated reference path now covers k-point meshes, spin and Fermi–Dirac runs (k-point pools under MPI, point-wise k reduction with the full crystal group, faster forces and stress, a verification predictor that is on by default); see [docs/performance/](docs/performance/) and the status table for the measured effect. A Materials Project campaign compared 29 structures with Quantum ESPRESSO 7.6 (results below).

Build instructions, example inputs, how to run the CLI and how the Quantum ESPRESSO comparisons are reproduced are in [docs/getting-started.md](docs/getting-started.md); the full documentation map is [docs/INDEX.md](docs/INDEX.md).

## Usage

Build with the pinned Rust toolchain (see [prerequisites](docs/getting-started.md)):

```sh
cargo build --release -p dft-cli   # builds target/release/baandi
# Optional, with a configured MPI toolchain:
# cargo build --release -p dft-cli --features mpi
# Optional, with Intel MKL on supported Linux x86_64 hosts:
# cargo build --release -p dft-cli --features mkl
export PSEUDO_DIR=/absolute/path/outside/repository/pseudo
# First obtain Si.pz-vbc.UPF as described in example 01.
python3 examples/prepare.py 01-si-gamma-lda
input=target/tmp/examples/01-si-gamma-lda/input.toml
target/release/baandi validate "$input"
target/release/baandi run "$input" --output-dir results/si
```

The smallest run writes `results.json` (energy, eigenvalues, convergence and
provenance), `density.bin` and `density.json`. Check exit status and verification;
exit 3 means budget exhaustion. Existing ordinary run outputs are overwritten.
The production driver is Reference; the strict oracle is an explicit validation tool.

`baandi` is one program ([CLI](docs/cli.md#running-and-monitoring), ADR 0053). In a directory
with `input.toml`, a bare `baandi` (or `baandi FILE.toml` / `baandi -i FILE.toml`) runs the job chosen by the `[task]` table (`scf`, `relax`,
`cell-relax`, `bands`, `dos`, `nscf`, `dielectric`, `rpa`, `subspace`, `wannier-export`, `crpa`, `md`, `phonon`, `transport`, `workflow`, `negf-poisson-3d-model`, `negf`);
the subcommands above stay as aliases. Every job writes `progress.jsonl`, and
`baandi watch [DIR]` shows its live or final state (`--plain` for a text view).
The structure can be given as `[system]`, as a compact `[structure]` table, or as a
POSCAR or extended XYZ file read by the executable (`[structure] file = "POSCAR"`, example 15).

Supply matching NC UPF v2 files from [QE's library](https://www.quantum-espresso.org/pseudopotentials/)
or [PseudoDojo](https://www.pseudo-dojo.org/); each tutorial names its file and limits.
No pseudopotentials are distributed. `PSEUDO_DIR` is used by the preparation
helper, not by the CLI: TOML paths are explicit and do not expand environment variables.
See [UPF support](docs/upf-support.md), [MPI](docs/wiki/mpi.md) and [MKL setup](docs/howto-mkl.md).

| Example | Workflow |
| --- | --- |
| [01-si-gamma-lda](examples/01-si-gamma-lda/) | Si Gamma LDA energy and eigenvalues |
| [02-si-kmesh](examples/02-si-kmesh/) | Si Monkhorst–Pack mesh with symmetry |
| [03-si-pbe](examples/03-si-pbe/) | Si PBE and NLCC |
| [04-bands-dos](examples/04-bands-dos/) | Band path and density of states |
| [05-al-metal-fd](examples/05-al-metal-fd/) | Al metal with Fermi–Dirac occupations |
| [06-fe-spin](examples/06-fe-spin/) | Fe collinear spin with a fixed moment |
| [07-forces-relax](examples/07-forces-relax/) | Displaced Si8 forces, stress and ion relaxation |
| [08-cell-relax](examples/08-cell-relax/) | Si variable-cell relaxation |
| [09-checkpoint-restart](examples/09-checkpoint-restart/) | Map-boundary checkpoint and restart |
| [10-observe](examples/10-observe/) | Observe the SCF event stream |
| [11-python](examples/11-python/) | Python batch, forces and stepwise API |
| [12-mpi](examples/12-mpi/) | MPI with the same Si input |
| [13-strict-oracle](examples/13-strict-oracle/) | Strict oracle for validation |
| [14-structure-file](examples/14-structure-file/) | Structure file or Materials Project id to input (`baandi-convert`) |
| [15-poscar-input](examples/15-poscar-input/) | POSCAR read by the executable, selective dynamics as relax constraints |
| [16-implicit-solvation](examples/16-implicit-solvation/) | H2O in implicit water (generalized Poisson / VASPsol, ADR 0061) |
| [17-grand-canonical-dft](examples/17-grand-canonical-dft/) | O2 grand-canonical DFT at fixed chemical potential in LPB water (ADR 0062) |
| [18-qmmm-embedding](examples/18-qmmm-embedding/) | H2O periodic electrostatic QM/MM with smeared and point MM charges (ADR 0064) |
| [19-dft-ces-and-qmmlip](examples/19-dft-ces-and-qmmlip/) | H2O DFT-CES(2) 3D grid coupling, electrostatic potential cube export and subtractive QM/MLIP (ADR 0064) |
| [20-workflow-bands-dos](examples/20-workflow-bands-dos/) | Share one verified SCF across bands and DOS |
| [21-negf-poisson-3d-model](examples/21-negf-poisson-3d-model/) | Self-consistent 3D Hartree tight-binding model without UPFs |

See the [examples](examples/README.md) for commands and outputs. Check convergence and material accuracy separately.
[Python](examples/11-python/) uses the `baandi-py` binding; [MCP](crates/baandi-mcp/README.md)
is a host-embedded tool adapter, with no standalone input-loading executable.
Read more in [getting started](docs/getting-started.md), [CLI](docs/cli.md) and [user guides](docs/user/).

<!-- status:begin -->

## What BAANDI can do today

Status as of 2026-12-28, written for people who run calculations. Source: `docs/feature-status.json` (this section is generated by `scripts/make_readme_figures.py`).

**You can use it today for:** Total energy, eigenvalues and electron density of insulating periodic systems with LDA or PBE, on Gamma or a k mesh. Reproducible runs: the result files carry hashes, options and the energy audit. Fixed-cell ionic relaxation of unpolarized fixed-occupation systems, including an opt-in preconditioned L-BFGS optimizer. Implicit-solvent, fixed-potential (grand-canonical), electrostatic QM/MM and DFT-CES(2) runs for the supported unpolarized PBE/LDA sectors. Experimental response workflows: many-band NSCF, dielectric constants and RPA correlation energies at the tested settings, and localized-orbital projection with Wannier90 file exchange.

**Not available yet:** General magnetic and metallic accuracy, transferable DFT+U or cRPA parameters, spin or finite-temperature relaxation, hybrid functionals. Spin, NLCC and Fermi–Dirac validation remains limited.

**Speed:** Current timing claims use the dated same-model tables and matched-condition protocol in docs/performance/comparison-rules.md and docs/performance/qe-vs-baandi-current.md. The 2026-11-05 relay describes earlier implementations and is not current reference-driver performance. Real-Gamma and MPI paths are implemented. Latest dev08 snapshot, MPI 8 ranks against QE MPI 8 ranks, one run each (2026-11-26, [attempts ledger](docs/performance/attempts-ledger.md)): BAANDI wall over QE wall 1.06x (si64) and 1.09x (si128) with verification off, 1.49x and 1.40x with verification on; the target is 0.90x with verification off.

### Works today

| Area | Feature | Notes |
|---|---|---|
| Physics | Kohn-Sham DFT with plane waves | Periodic NC plane-wave Kohn–Sham DFT; unpolarized and supported collinear sectors, with documented occupation/XC limits. |
| Physics | LDA (Perdew-Zunger) and PBE (GGA) | PBE comes from the xcx library; tested against QE on the same pseudopotential. |
| Physics | Insulators with fixed occupations | Fixed occupations require a sampled band gap. Use the separate Fermi-Dirac option for partial occupations. |
| k points | Gamma, Monkhorst-Pack grids (shifted or not), explicit k lists | Time reversal and opt-in crystal symmetry reduction; only model-, mesh- and FFT-grid-preserving operations. [Evidence](tests/reference/symmetry/evidence.json). |
| SCF | Broyden/plain density mixing and reference Davidson | Broyden/plain density mixing and reference Davidson; beta 0.7/history 8, threshold 5e-9 Ha and verification on by default. StrictOracle is an explicit validation route and the temporary G4D fallback. Verified standard is not strict-certified. Since 2026-11-29 the verification step uses a response predictor by default (GV1; dev08 A/B: failed verification attempts 10 -> 2, median wall ratio 0.986). |
| Input | One TOML file; units (Ha, Ry, eV, Angstrom, Bohr, ...) and expressions such as 1/4 or 5.43/2 Angstrom | Wrong inputs are rejected with the key path of the problem. |
| Output | results.json (energies, eigenvalues, convergence history, provenance) and the electron density (binary + metadata) | Every run records input and pseudopotential hashes. |
| Speed | Thread budget and determinism | Thread budget via [scf] threads = N (default 1); same-build/backend determinism is checked separately from MPI rank-count accuracy. Reference k/spin/FD work is distributed under MPI. |
| Validation | Agrees with Quantum ESPRESSO 7.6 on silicon (energies, eigenvalues, k grids, PBE) | See the validation results below. One cell and one pseudopotential so far. |
| Output | Band structures and density of states (CSV, SVG figure, QE-/VASP-style files) | `bands` and `dos` subcommands: CSV, SVG, QE- and VASP-style files. Fixed-density non-self-consistent calculation; checked by the repository tests. |
| Output | Electron density, ELF and potentials as cube, XSF, CHGCAR and VTK files | Cube, XSF, CHGCAR and VTK writers; opens in VESTA, VMD, ParaView and similar viewers. Checked against format specifications in tests. |
| Robustness | Reference convergence and historical buffer-band recovery | Reference convergence uses its Davidson Ritz-change schedule, Broyden mixing and independent verification. Historical buffer-band recovery is oracle evidence; it is not a production tuning recipe. |
| Usability | Input preflight check: element versus pseudopotential, SCF settings, plain-language summary of what will be computed | `validate` checks element versus pseudopotential and SCF settings and prints a plain-language summary; no SCF is run. |
| Speed | Optional Intel MKL backend for FFT and matrix products, chosen at compile time | Optional Intel MKL FFT/matrix backend is implemented behind a compile-time feature; the default build is pure Rust. See dated same-model dev08 tables for end-to-end measurements and their limits. |
| Speed | Opt-in reference RMM, reference ladder and plain/TF preconditioning | Reference RMM and reference ladder remain isolated opt-in algorithms; reference preconditioning is plain or TF. Adopted reference rollback branches and rejected experiments were retired under D3; retained choices are listed in the current switch manifest. |
| Runtime | Reference runtime, checkpoint v2, Python/ASE and host-embedded MCP | Reference stepper/runtime, observed and supervised CLI, checkpoint v2, Python stepping and host-embedded MCP are implemented with documented limits. Legacy budget-recovery evidence remains historical; reference budget-extension recovery is unsupported. Numerical core has no LLM/network dependency. |
| Input | Offline pseudopotential registry with license and SHA-256 checks | `pseudo` subcommands; pseudopotential files are never shipped in the repository. |
| Physics | Fermi-Dirac occupations and chemical potential | Fermi–Dirac occupations and chemical potential for supported unpolarized/collinear models, with limited validation and empty-band checks. Reference fixed-cutoff electronic steppers support exact checkpoint v2; warm imports and legacy v1 FD restart remain unavailable. Free-moment PBE uses the G4D oracle fallback. Analytic synthetic oracles and an Al smoke run; no QE metal comparison. [Evidence](tests/reference/occupations/summary.json). |
| Physics | Collinear spin with fixed up/down electron counts | LDA-PW and PBE; synthetic analytic and zero-moment oracles. No validated magnetic material ground state; noncollinear and spin-orbit remain unavailable. [Evidence](crates/dft-engine/tests/collinear-evidence.json). |
| Physics | Grimme DFT-D3 dispersion (BJ and zero damping) | Optional build (`--features dftd3`) that loads the official simple-dftd3 1.7.0 library at run time; added to energy, forces, stress and relaxation after the SCF. Matches the s-dftd3 program to 1e-16 Ha and finite differences to 1e-10 Ha/Bohr; comparison with QE vdw_corr='dft-d3' pending. [ADR](docs/decisions/0048-dftd3-dispersion.md). |
| Physics | Nonlinear core correction and PseudoDojo NC file support | Independent header checks and synthetic NLCC oracles; Si/MgO bulk smoke, comparison with QE pending. Datasets remain unqualified; ultrasoft and PAW files are listed separately. [Evidence](tests/reference/datasets/p13c-status.json). |
| Physics | Atomic forces | NC LDA/PBE, NLCC, fixed spin and Fermi-Dirac, from a verified standard state (default) or a strict certified one; energy finite differences and independent scalar checks. For these fixtures, comparison with QE is pending. [Evidence](tests/reference/forces/manifest.json). |
| Physics | Space-group symmetry (k-point reduction, density symmetrization) | Opt-in k-point reduction and density symmetrization; full/reduced, spin and finite-temperature checks. Magnetic spin swaps unsupported; comparison with QE pending. [Evidence](tests/reference/symmetry/evidence.json). |
| Response | Many-band NSCF, dielectric response and ACFDT–RPA correlation energy | Experimental `nscf`, `dielectric` and `rpa` workflows. The [R1–R3 comparisons](#rpa-building-blocks-many-bands-dielectric-constant-correlation-energy) apply to the tested settings and conventions. |
| Localized orbitals | Atomic-orbital projection and Wannier90 file exchange | `subspace` projects plane-wave states onto localized orbitals and exports real-space hoppings. `wannier-export` writes inputs for external Wannier90, whose gauge can be read by `subspace`. Fermi-Dirac metals and collinear spin are supported; a band window that splits a degenerate group is rejected. [External comparison](tests/reference/response/r4/README.md) is pending. |
| Electrostatics | Self-consistent continuum implicit solvation (Generalized Poisson, linearized Poisson-Boltzmann) | Optional `[solvation]` input, accepted in [ADR 0061](docs/decisions/0061-typed-electrostatics-and-solvation-seam.md) and merged to main on 2026-11-29. Energy, forces and stress include the solvation terms; without `[solvation]` results are bit-identical to the pure plane-wave path. Rejected on the strict-oracle and legacy spin/finite-T paths. Checked on a PseudoDojo PBE water molecule against finite differences (force error 2.8e-8 Ha/Bohr) and with 24 Lean 4 proofs of the exact identities; no comparison with another solvation code or with experiment yet. [Report](docs/research/extensible-dft/gate4-scf-report.md). |
| Electrostatics | Grand-canonical (fixed electrode potential) DFT in implicit solvent | Optional fixed chemical potential in `[occupations]` for charged cells in a linearized Poisson-Boltzmann solvent (kappa > 0 required), [ADR 0062](docs/decisions/0062-grand-canonical-dft-seam.md), merged to main on 2026-11-30. Checked with a real-pseudopotential O2 in LPB water sweep (monotonic mu sweep, Maxwell relation error 1.4e-9 e) and 59 Lean 4 axiom-checked statements. Not validated against experiment or another code; free-moment and strict-oracle paths are rejected. [Report](docs/research/extensible-dft/gate4-gcdft-report.md). |
| Speed | MPI distributed reference path | MPI is implemented behind a build feature; its distributed reference path is validated under documented gates. k-point pools are on by default (`auto`, 2026-11-27; dev08 MPI 8 ranks: wall time GeTe -11 %, B12 -6 %, IrI3 neutral; peak memory -17 to -25 %). |
| SCF | Standard convergence profile with fixed-point verification | Reference driver is the single production standard path with independent verification (ADR 0047). StrictOracle remains for explicit validation and the G4D exception. P17A numbers remain historical unverified legacy-profile evidence. |
| Physics | Stress and pressure | NC frozen-basis strain derivatives from a verified standard state (default; stress inputs default to 5e-11 Ha, provisional) or a strict one; ASE strain check and separate Pulay estimate; real Si/MgO material stresses inconclusive; comparison with QE pending. [Evidence](tests/reference/stress/validation.json). |
| Physics | Fixed-cell ionic relaxation | BFGS (default), FIRE and Cartesian constraints with reference SCF and live warm seeds; the stop rule is the atomic force norm ([ADR 0056](docs/decisions/0056-relax-stop-rule-and-fire-units.md)) and the default SCF threshold is tied to the force tolerance ([ADR 0057](docs/decisions/0057-relax-force-tied-scf-threshold.md)). Opt-in `method = "precon_lbfgs"` (preconditioned L-BFGS with a bond-graph model Hessian, [ADR 0058](docs/decisions/0058-precon-lbfgs-ionic-optimizer.md), status Proposed): in the dev08 runs of 2026-11-29 it needed 0.23-0.67x the evaluations of native BFGS to reach 0.02 eV/A on Si8 variants, Si8AlP, a water molecule and 63-atom Si:Al/P vacancy cells, and the same count on rattled MgO8; wall time followed the evaluation count except on MgO8 (one core per run; 4 threads per run for the 63-atom cells). This is a small set of cases and is not a general speedup claim. Optimizer resume restores optimizer state but lacks the reference orbital seed and records a fresh atomic-start fallback. CLI spin/FD relaxation remains unavailable. Gamma-only MgO is not bulk qualification; comparison with QE pending. [Evidence](tests/reference/relaxation/manifest.json); [preconditioned L-BFGS runs](tests/reference/relax-precon/dev08-2026-11-29/). |
| Physics | Cell relaxation | Variable-cell relaxation uses the reference driver with frozen Miller/FFT support and a final nominal-cutoff rebuild. Historical synthetic/isotropic Si/MgO rebuild-plus-polish evidence retains its original driver; gen19 reports reference/legacy lattice difference 6.3e-8 Bohr and pressure difference 2.3e-9 Ha/Bohr^3. Full-tensor shifted-mesh symmetry and cutoff convergence remain unestablished. Comparison with QE pending. [Historical evidence](tests/reference/relaxation/cell/validation.json); [gen19 relay and limits](docs/decisions/0047-reference-driver-single-path.md#evidence-gen14gen28). |
| Physics | Ultrasoft (USPP) and PAW pseudopotentials: SCF, forces, stress and relaxation | SCF supports LDA/PBE, collinear spin, Fermi–Dirac occupations, k meshes and MPI. The 16 QE 7.6 force and stress comparisons below used symmetry off. Absolute PBE PAW energies remain unqualified. With crystal symmetry, forces and frozen-Miller stress require unpolarized fixed occupations and a single density grid. [Evidence](tests/reference/uspp-paw/sym-derivs-2026-12-13/README.md) |
| Multiscale | Electrostatic QM/MM, DFT-CES(2) 3D grid coupling and subtractive QM/MLIP (Track C) | Optional `[embedding]` input (point and Gaussian-smeared MM charges with exact periodic QM-MM Ewald cross-sum, or DFT-CES(2) `rho_mm_cube` / `v_pauli_cube` 3D grids plus zero-mean `electrostatic_potential` `.cube` export), Python `SubtractiveQMMM` with PBC-aware affine link-atom projection and `DftCesDriver`, accepted in [ADR 0064](docs/decisions/0064-qmmm-dft-ces-and-subtractive-embedding-seam.md) and merged to main on 2026-11-30. Without `[embedding]` results are bit-identical to pure plane-wave runs (PseudoDojo PBE H2O |dE|=0, max|dF|=0). Checked on real PseudoDojo PBE H2O against central finite differences (QM force error 7.0e-7 Ha/Bohr, smeared/point MM force errors 7.2e-9 and 5.7e-9 Ha/Bohr, DFT-CES(2) QM force error 6.3e-7 Ha/Bohr, MPI 1 vs 4 ranks within 6.6e-13 Ha) and with 21 Lean 4 proofs (80 axiom-checked statements total across solvation, grand-canonical, cRPA and embedding). Rejected on solvation, grand-canonical, symmetry!=off, stress and strict-oracle paths; no comparison with another QM/MM or DFT-CES code yet. |
| Basis sets | Mixed plane-wave and atomic-orbital (PW+AO) solver | Joint variational PW+AO SCF via `[mixed_basis]`: unpolarized Gamma/k meshes, fixed or Fermi–Dirac occupations, LDA/PBE and MPI k-point distribution. Analytic Pulay forces and fixed-cell ionic relaxation with fixed occupations. This changes the SCF basis, unlike post-SCF AO projection. [ADR 0065](docs/decisions/0065-pw-ao-mixed-basis-solver-seam.md). |
| Dynamics | Fixed-cell NVE/NVT-CSVR BOMD and harmonic phonons | NC pure PW with symmetry off; bounded restart v3 and append-only 19-column CSV. Legacy v1/v2 require original executables. Central differences by default, optional single-rank DFPT for gapped LDA without NLCC. [Scope](docs/reference/agent-capabilities.md#phonons-and-md). |
| SCF | Dudarev DFT+U | Reference spin or Fermi–Dirac SCF. Separate nonmagnetic NC PW+AO Fermi–Dirac path. Active-U forces and frozen-Miller stress: serial NC pure PW with fixed occupations, atomic and ortho-atomic projectors. No active-U relaxation, Pulay assessment, PW+AO or multi-rank derivatives. [Forces](https://github.com/chaeeundad/baandi/pull/208) · [Stress](https://github.com/chaeeundad/baandi/pull/261). Collinear NC PW+AO also supports selected SCF and frozen-V_U bands, DOS and NSCF. [Evidence](https://github.com/chaeeundad/baandi/pull/255) |
| Physics | USPP/PAW · Fixed-density bands, DOS and NSCF | For insulators use unpolarized fixed occupations, Davidson and symmetry off. Single and dual grids are supported. PAW freezes the SCF occupations of the projector pairs. No band checkpoint. [Evidence](tests/reference/uspp-paw/nscf-bands-2026-12-13/README.md) |
| Transport | `baandi negf-bulk` | Experimental orthonormal zero-bias bulk transmission. [Evidence](docs/validation/negf-phase2-p2a.md) · [Junction (`baandi negf-device`)](docs/validation/negf-phase2-p2b.md) · [Fixed-H current (`baandi negf-iv`)](docs/validation/negf-phase3-iv.md) |
| Transport | Orthonormal fixed-H NEGF workflow | Named transmission and I–V via `baandi transport-gnr.toml` (`[task] type = "negf"`); same-producer cache reuse without DFT on single-rank pure-Rust faer. Nonorthogonal fixed-H and collinear spin/TMR are library-only, not TOML options; no SOC, spin flip or full device DFT SCF. [Workflow](docs/reference/negf-workflow.md) · [Library](docs/validation/negf-phase4ab-nonortho-spin.md) |
| Transport | `baandi negf-poisson-3d-model` | Single-rank self-consistent Hartree tight-binding model in an orthonormal basis. Full device DFT is outside this scope. [Model input](examples/21-negf-poisson-3d-model/README.md) |
| Physics | `baandi kkr` | Experimental nonmagnetic spherical ASA and single-site CPA. For Ag50Pd50 use converged pure Ag and Pd checkpoints. Raw atomic starts can fail. [Evidence](docs/validation/kkr-cpa-threeway-report.md) |
| Transport | `baandi transport` | Serial NC bulk CRTA for the tested Na and n-type MgO cases. The p-type MgO case at 300 K requires the separate Wannier subspace path. [CRTA](docs/validation/transport-t1-crta.md) · [MgO](docs/research/transport-t2-wannier-subspace.md) |
| CLI | Shared TOML | Single-rank nonmagnetic fixed-occupation pure PW shares SCF across bands and DOS. [Scope](docs/architecture/shared-toml-workflows.md). |
| CES | DFT-CES/CES2 | Experimental ASE, multi-rank LAMMPS, persistent sessions and in-memory grids. Collective QM MPI is restricted to fixed-frame nonmagnetic NC pure PW. |

### Being built now

| Area | Feature | Notes |
|---|---|---|
| Usability | Structure and input importers, Materials Project lookup, pseudopotential download with license and hash checks, a guided or natural-language style CLI | `baandi-convert` (workstation side, ASE-verified) turns a structure file or a Materials Project id into an input ([example 14](examples/14-structure-file/)); one entry point `baandi` runs the job chosen by `[task]` in `input.toml` ([ADR 0053](docs/decisions/0053-single-entry-and-progress-stream.md), Proposed). The executable reads a compact `[structure]` table and POSCAR or extended XYZ files natively, with selective dynamics as relaxation constraints ([example 15](examples/15-poscar-input/)); every job writes a `progress.jsonl` stream that `baandi watch` shows live. Pseudopotential download and a guided or natural-language CLI are still in design. |
| Infrastructure | General benchmark and robustness suite (not silicon-only) | Used to judge speed and defaults on many cell shapes, band counts and pseudopotentials. |
| Response | cRPA screened interaction parameters | Experimental `crpa` workflow, slice 1 ([ADR 0063](docs/decisions/0063-crpa-conventions.md)): constrained chi0 (weighted, band or none), Madelung q = 0 head by default, bare and screened U/V tensors with Kanamori and Hubbard reductions, on atomic-orbital or Wannier90 subspaces, for insulators and Fermi-Dirac metals. Experimental SrVO3 comparison with RESPACK. Bare U still differs. No general U/J qualification. [Evidence](tests/reference/response/crpa/dev08-2026-12-01/README.md) · [RPA/cRPA](docs/roadmap/rpa-crpa-plan.md). |
| Speed | Optional GPU acceleration | The first target is norm-conserving (NC) PBE SCF in FP64 on a single NVIDIA H200, including fixed-point verification. No supported GPU runtime or GPU benchmark result is available yet. [#163](https://github.com/chaeeundad/baandi/issues/163) |

### Planned, not available yet

| Area | Feature | Notes |
|---|---|---|
| Physics | Meta-GGA and hybrid functionals | Roadmap and validation oracles are in docs/research/xc-and-manybody-roadmap.md. |
| Method | Electronic-state landscape exploration: several self-consistent solutions, state comparison, branch tracking | Design in docs/roadmap/esle.md; starts after the baseline is complete. |

<!-- status:end -->

<!-- validation:begin -->

## Validation results

Generated by `scripts/make_readme_figures.py` from stored evidence in `tests/reference` and the linked collinear report (do not edit by hand). Reference: Quantum ESPRESSO 7.6 run on a remote server (see [validation record](docs/validation.md)). The stored QE table and cutoff scan were produced by the historical legacy driver, not the current reference driver. The QE comparison below covers one cell (Si diamond) and one pseudopotential of unverified provenance; it is not a statement about general material accuracy.

![Total energy versus cutoff](docs/img/cutoff-scan.svg)

| Check (Si, 30 Ry, same pseudopotential for both codes) | k points | QE iterations | energy difference (Ha/atom) | largest eigenvalue difference (Ha) | tolerance (energy / eigenvalue) | status |
|---|---|---|---|---|---|---|
| LDA Gamma only | 1 | 11 | 1.28e-06 | 1.27e-06 | 1e-4 / 1e-3 | pass |
| LDA 2x2x2 | 8 | 9 | 1.28e-06 | 1.99e-06 | 1e-4 / 1e-3 | pass |
| LDA 2x2x2, shifted | 4 | 9 | 1.28e-06 | 1.77e-06 | 1e-4 / 1e-3 | pass |
| LDA 4x4x4, shifted | 32 | 8 | 1.28e-06 | 2.10e-06 | 1e-4 / 1e-3 | pass |
| PBE Gamma (override) | 1 | 12 | 1.70e-06 | 1.27e-06 | 1e-4 / 1e-3 | pass |
| PBE 2x2x2, shifted (override) | 4 | 9 | 1.69e-06 | 1.82e-06 | 1e-4 / 1e-3 | pass |

![k-point comparison](docs/img/kpoint-comparison.svg)

Cutoff scan: 7 cutoffs from 20 to 80 Ry; the energy difference to QE is the same at every cutoff (2.54 to 2.57 micro-Ha per cell), a constant offset explained by the G=0 local-potential integral convention (validation record R4). The 4x4x4 and PBE evidence are relayed text summaries; the other LDA runs are whole-file, hash-verified outputs. The PBE rows use QE's `input_dft = 'pbe'` override on the LDA pseudopotential: a code-to-code consistency test of the PBE implementation, not a physically meaningful PBE result for this pseudopotential.

### Collinear spin: fixed up/down electron counts

LDA-PW and PBE synthetic checks: 23 zero-moment calculations reproduce the unpolarized engine with maximum energy difference 6.66e-15 Ha and density distance 6.04e-14 Bohr^-3/2. The remaining 1 case gives the same noninsulating rejection. Independent analytic exchange/PW92 formulas give maximum energy error 7.08e-15 Ha/electron; finite-difference potentials differ by at most 1.39e-11 Ha. These test fixed spin populations, not a magnetic material ground state or agreement with QE. [`crates/dft-engine/tests/collinear-evidence.json`](crates/dft-engine/tests/collinear-evidence.json).

### Nonlinear core correction and PseudoDojo files

Rust and independent Python header readers agree for 5 files (O, Ni, Al, Mg, Si). Header identity is not dataset qualification. [`tests/reference/datasets/pseudodojo-headers.json`](tests/reference/datasets/pseudodojo-headers.json).

Synthetic Gaussian core transforms match the analytic formula to 8.33e-16 relative error; localized XC potentials match finite differences to 7.25e-12 Ha. The later density-floor derivative check has maximum error 2.23e-10 Ha Bohr^3. [`tests/reference/datasets/p13c-status.json`](tests/reference/datasets/p13c-status.json); [`tests/reference/materials/verification.json`](tests/reference/materials/verification.json).

Limits: translating the synthetic PBE cell changes the energy by 3.08e-06 Ha on the coarse grid (fails the 1e-07 Ha cap), falling to 5.17e-09 Ha with grid refinement. The stored isolated-atom runs include failures; all datasets remain unqualified for transferability, ghost states and cutoff convergence. NLCC checkpoint persistence is unavailable in the historical legacy v1 scope; this is not a blanket restriction on reference v2. Validated NC force/stress derivatives are reported below.

### Real-material bulk runs: Si and MgO

PBE calculations with external PseudoDojo files, positive uniform starting density. These are successful calculation checks, not an independent accuracy reference; comparison with QE pending for Si and MgO. [`tests/reference/materials/results.json`](tests/reference/materials/results.json).

| Case | Cutoff (Ha) | SCF iterations | Total energy (Ha/cell) | Electron-count error | Indirect gap (Ha) |
|---|---:|---:|---:|---:|---:|
| si-20 | 20 | 15 | -8.462317836906 | 5.86e-14 | 0.043357 |
| si-30 | 30 | 15 | -8.462329006518 | 3.91e-14 | 0.043356 |
| si-40 | 40 | 15 | -8.462336822427 | 1.07e-14 | 0.043357 |
| mgo-40 | 40 | 18 | -76.050880851711 | 1.60e-13 | 0.234595 |
| mgo-50 | 50 | 19 | -76.050969240430 | 2.84e-14 | 0.234593 |
| mgo-60 | 60 | 19 | -76.050977170773 | 1.81e-13 | 0.234592 |

These sampled cutoffs do not establish a converged material energy or gap. Atomic-superposition initialization remains unavailable; see the [scope and verification record](tests/reference/materials/verification.json).

### Are the lowest electronic states actually found?

Independent full-matrix dense diagonalization at the final fixed Hamiltonian checks 6 Si/MgO cases at the stored sampled k points. Maximum occupied-state error: 3.60e-14 Ha; maximum buffer-state error: 2.84e-11 Ha. This checks the eigensolver, not agreement with another DFT code. [`tests/reference/spectral/summary.json`](tests/reference/spectral/summary.json).

A synthetic skew cell exposes a false success after 6 iterations: occupied-state error 1.514952 Ha and fixed-H band-sum excess 27.958044 Ha. The optional final audit detects it; the corrected run exhausts 100 iterations rather than claiming convergence. The band-sum excess is not a corrected SCF total energy. The audit defaults to `off`; large-operator searches are not a universal completeness proof. [`tests/reference/spectral/final/summary.json`](tests/reference/spectral/final/summary.json); [`tests/reference/spectral/final/verification.json`](tests/reference/spectral/final/verification.json).

### Standard convergence profile: work versus strict

Standard threshold: 5e-09 Ha. Since 2026-11-16 the standard path with a fixed-point verification after convergence is the default (ADR 0043); the rows below are the P17A historical legacy-driver measurement of the unverified standard profile. **Standard results are not certified.** The table compares BAANDI with its own strict run, not QE. Energy differences are per cell; unavailable means no successful pair. Failed runs retain their work counts. [`tests/reference/perf/p17a/final-report.json`](tests/reference/perf/p17a/final-report.json).

| Case | Status strict / standard | SCF iterations strict / standard | Davidson steps strict / standard | E standard - E strict (Ha) |
|---|---|---:|---:|---:|
| si8 | ok / ok | 15 / 14 | 345 / 69 | +1.00e-09 |
| k444s | ok / ok | 10 / 9 | 1827 / 866 | +1.33e-10 |
| si-20 | ok / ok | 15 / 11 | 2865 / 1042 | +2.59e-10 |
| mgo-40 | ok / ok | 18 / 13 | 1306 / 609 | +1.50e-10 |
| syn20-skew | ok / failed | 6 / 100 | 15 / 212 | unavailable |
| syn4-elongated | ok / ok | 9 / 9 | 31 / 28 | +9.03e-10 |
| syn4-slab | failed / failed | 100 / 13 | 539 / 57 | unavailable |
| syn16-gamma | ok / ok | 10 / 7 | 69 / 24 | +3.66e-10 |
| syn16-k211 | failed / failed | 100 / 100 | 622 / 442 | unavailable |

Strict success alone does not prove spectral completeness (see the skew-cell result above). The threshold calibration uses relayed QE estimated errors, not independently reproduced equal-accuracy measurements. Mac timings are observations, not a server speedup claim. [`tests/reference/perf/p17a/default-freeze.json`](tests/reference/perf/p17a/default-freeze.json).

### Finite-temperature Fermi-Dirac occupations

Reference: independent analytic occupation/entropy formulas, finite differences of free energy, and the same engine's fixed-occupation low-temperature limit; no QE comparison. [`tests/reference/occupations/summary.json`](tests/reference/occupations/summary.json); [`tests/reference/occupations/verification.json`](tests/reference/occupations/verification.json).

Synthetic SCF: E = -0.461893304214 Ha, F = -0.475756247825 Ha, S/kB = 1.386294361120, in 11 iterations. The entropy derivative error falls from 5.67e-06 to 3.46e-07 (dimensionless) as the temperature-energy step decreases from 0.004 to 0.001 Ha. Empty-band refinement changes F by at most 1.55e-14 Ha. At kB T = 0.001 Ha, energy differs from fixed occupations by 4.44e-16 Ha.

External-file Al smoke: kB T = 0.01 Ha, cutoff 20 Ha, 20 bands, mesh 2x2x2, E = -2.308957374807 Ha in 8 iterations. This is not validated metallic material accuracy. Empty-band convergence must be checked for each calculation; finite-temperature checkpoint persistence is unavailable in the historical legacy v1 scope; reference v2 electronic continuation evidence is reported separately below.

### Crystal symmetry: fewer k points for the same calculation

The shifted Si mesh goes from 32 time-reversal representatives to 10 with crystal symmetry. Mac median wall time (3 samples each): 3.328 to 1.106 s; this is an observation, not a server benchmark or a comparison with QE. [`tests/reference/symmetry/mac-k444s.json`](tests/reference/symmetry/mac-k444s.json).

Full mesh versus reduced mesh in the same engine (not an independent DFT code): 7 Si, MgO and synthetic cases have maximum energy difference 5.68e-14 Ha and density distance 1.58e-12 Bohr^-3/2. Fixed-spin differences: 5.55e-17 Ha, 5.36e-17 Bohr^-3/2 and 4.44e-16 mu_B. Finite-temperature differences: E 1.11e-15 Ha, F 1.11e-15 Ha, density 7.88e-16 Bohr^-3/2. [`tests/reference/symmetry/evidence.json`](tests/reference/symmetry/evidence.json).

Only operations preserving the model, k mesh and FFT grid are retained; magnetic spin swaps and magnetic antiunitary operations are disabled. See [symmetry scope](docs/validation/symmetry.md); comparison with QE pending.

### Atomic forces: checked against energy changes

Central displacement finite differences check individual terms and converged combinations. Stored displacement steps: 0.01, 0.005, 0.0025 Bohr. [`tests/reference/forces/manifest.json`](tests/reference/forces/manifest.json).

| Force check | Maximum difference (Ha/Bohr) | Reference |
|---|---:|---|
| Ewald | 8.06e-08 | Energy finite differences |
| Frozen local | 8.16e-09 | Energy finite differences |
| Frozen nonlocal | 5.36e-07 | Energy finite differences |
| Converged local + nonlocal | 3.05e-08 | Total-energy finite differences |
| NLCC combination | 5.77e-08 | Total-energy finite differences |
| PBE + NLCC combination | 5.73e-08 | Total-energy finite differences |
| Finite temperature | 2.70e-08 | Free-energy finite differences |
| Independent local + Ewald | 5.44e-08 | Second scalar energy reimplementation, finite differences |
| Zero-moment spin reduction | 9.92e-16 | Unpolarized engine |

Resolved MgO net-force maximum component: 3.40e-09 Ha/Bohr (cap 1e-08). Real-file results from the same manifest:

| Material | Force vs finite difference (Ha/Bohr) | Summed numerical uncertainty (Ha/Bohr) |
|---|---:|---:|
| Si | 5.43e-09 | 5.55e-07 |
| MgO | 2.81e-08 | 3.11e-05 |

Uncertainty covers SCF, cutoff and FFT-grid checks; it is not the derivative error. Both sums are below one third of the 1e-04 Ha/Bohr real-force cap. These results do not establish pseudopotential transferability. The stored runs used strict certified states; since ADR 0043 forces also come from a standard state with a passed fixed-point verification (the default path), always with complete NC derivatives. These fixtures do not test active-U forces. Spin and finite-temperature forces exist in engine/CLI; the ASE adapter remains Gamma/unpolarized. [Force scope](docs/validation/forces.md); comparison with QE pending.

Mac cost observations (one sample per case, no performance acceptance): [`tests/reference/forces/cost.json`](tests/reference/forces/cost.json).

| Case | SCF (s) | Force pass (s) | Force / (SCF + force) |
|---|---:|---:|---:|
| si8 | 2.554 | 1.008 | 28.30% |
| k444s | 2.439 | 0.298 | 10.88% |

### Ionic relaxation: move atoms at a fixed cell

BFGS/FIRE are available with Cartesian constraints. Against an independent scalar energy scan, compressed/stretched synthetic starts reach the periodic minimum within 6.04e-10 Bohr. This is a periodic model, not an isolated molecule or a global-minimum proof. Warm versus fresh SCF energy differs by at most 5.55e-16 Ha. ASE BFGS versus CLI BFGS differs by 3.62e-07 Bohr and 7.77e-16 Ha; ASE is an independent optimizer using BAANDI forces, not another DFT code. [`tests/reference/relaxation/manifest.json`](tests/reference/relaxation/manifest.json).

Gamma-only Si returns to the ideal diamond bond: final atom fractional coordinates (0.249999999984, 0.249999999987, 0.249999999983), after 5 steps, maximum free force 5.57e-11 Ha/Bohr. Historical legacy-driver restart after an accepted boundary yields byte-identical complete output files in the 4-step fixture. [`tests/reference/relaxation/logs/cli-all.log`](tests/reference/relaxation/logs/cli-all.log); [`tests/reference/relaxation/manifest.json`](tests/reference/relaxation/manifest.json).

MgO caveat: the Gamma-only model relaxes away from ideal rocksalt. A fresh-SCF scalar energy scan finds negative curvature -0.08178 Ha/Bohr^2 at the ideal position; this is not bulk structural qualification. [`tests/reference/relaxation/mgo-curvature.json`](tests/reference/relaxation/mgo-curvature.json). CLI spin-polarized or finite-temperature relaxation is unsupported; unpolarized fixed occupations only (stored runs strict; default runs verify every step on the standard path, ADR 0043). [Relaxation scope](docs/validation/relaxation.md); comparison with QE pending.

![Si relaxation force history](docs/img/relaxation-forces.svg)

### Stress: checked against cell strains

Tensile-positive stress differentiates energy (free energy at finite temperature) with fixed fractional atoms and a frozen set of plane-wave indices. This checks a finite-basis derivative, not cutoff convergence. Strain steps: 0.002, 0.001, 0.0005. [`tests/reference/stress/validation.json`](tests/reference/stress/validation.json).

Isolated terms against strain-energy finite differences (maximum at the smallest stored step): [`tests/reference/stress/physics-terms.log`](tests/reference/stress/physics-terms.log).

| Term | Difference (Ha/Bohr^3) |
|---|---:|
| Kinetic | 4.37e-10 |
| Ewald (including background) | 5.32e-11 |
| Nonlocal | 2.34e-08 |
| Local | 2.45e-10 |
| Hartree | 1.20e-11 |
| NLCC core | 5.78e-10 |
| XC metric (LDA/PBE/spin) | 3.33e-10 |

Across 10 synthetic total-stress cases (skew/slab, local/nonlocal, NLCC, PBE, spin and finite temperature), maximum final strain error is 1.30e-09 Ha/Bohr^3; maximum raw antisymmetric norm is 8.57e-20 Ha/Bohr^3. ASE 3.26.0's independent numerical strain oracle differs by 3.67e-10 eV/Angstrom^3, using BAANDI energies. [`tests/reference/stress/validation.json`](tests/reference/stress/validation.json).

Real-file results remain **inconclusive** as converged material stresses; small strain errors do not remove cutoff/k/grid uncertainty. Same evidence file:

| Case | Strain error (Ha/Bohr^3) | Numerical uncertainty (Ha/Bohr^3) | Status |
|---|---:|---:|---|
| Si-a10.2612 | 1.06e-09 | 1.14e-03 | inconclusive |
| Si-a10.6 | 7.45e-10 | 9.24e-04 | inconclusive |
| MgO-a7.96 | 5.93e-09 | 2.22e-03 | inconclusive |

The separate isotropic Pulay estimate measures cutoff sensitivity; its two-step spread is not an error bound, does not establish anisotropic convergence and is not silently added to the analytic tensor. The stored runs used strict certified states; since ADR 0043 stress also comes from a standard state with a passed fixed-point verification (the default path; stress inputs default to 5e-11 Ha, provisional). [Stress scope](docs/validation/stress.md); comparison with QE pending.

Mac cost observations, one on/off pair per case. Analytic time includes force-based precondition checking; Pulay scans are extra. [`tests/reference/stress/cost.json`](tests/reference/stress/cost.json).

| Case | SCF (s) | Analytic stress (s) | Pass / (SCF + pass) | Pulay scans (s) | Extra SCFs |
|---|---:|---:|---:|---:|---:|
| si8 | 2.553 | 3.585 | 58.41% | 8.745 | 3 |
| k444s | 2.460 | 1.982 | 44.61% | 8.533 | 3 |

### Cell relaxation

Driver provenance: the stored synthetic and isotropic Si/MgO rebuild-plus-polish results below use the historical legacy driver; they are not new reference-driver measurements.

Synthetic checks compare the relaxed lattice constant with an independent fine scan of energy versus lattice constant and a parabola fit (enthalpy at applied pressure). Maximum relative difference: 9.24e-07. Tetragonal return to cubic: relative axis difference 1.46e-07. The combined force/stress gradient is checked against an SCF enthalpy directional finite difference (conjugacy): relative error 5.85e-10. Restart: same-build output files byte identical; cell optimizer continuation, not electronic exact continuation. [`tests/reference/relaxation/cell/validation.json`](tests/reference/relaxation/cell/validation.json).

Real-material runs use PseudoDojo PBE Si and MgO. The following frozen-basis runs keep the plane-wave indices selected at each start; the final pressure is evaluated again with a basis rebuilt at the nominal cutoff. Lattice constants are conventional cubic lengths. [`tests/reference/relaxation/cell/real-followup/real-validation.json`](tests/reference/relaxation/cell/real-followup/real-validation.json).

| Material | Cutoff (Ha) | Shifted mesh | Start (Bohr) | Relaxed lattice (Bohr) | Final rebuilt pressure (Ha/Bohr^3) |
|---|---:|---|---:|---:|---:|
| Si | 30 | 4x4x4 | 10.054800 | 10.33446059930 | 3.715e-08 |
| Si | 30 | 4x4x4 | 10.465200 | 10.33451495242 | -1.028e-08 |
| Si | 40 | 4x4x4 | 10.054800 | 10.33435486116 | -1.130e-08 |
| Si | 40 | 4x4x4 | 10.465200 | 10.33435263854 | -9.360e-09 |
| MgO | 50 | 3x3x3 | 7.791000 | 8.03684243825 | 1.758e-07 |
| MgO | 50 | 3x3x3 | 8.109000 | 8.03699649487 | -1.158e-07 |
| MgO | 60 | 3x3x3 | 7.791000 | 8.03704564414 | -2.224e-07 |
| MgO | 60 | 3x3x3 | 8.109000 | 8.03691490880 | 2.479e-08 |

Cutoff dependence of these frozen-basis minima (higher minus lower cutoff):

| Material | Start / nominal lattice | Lattice change (Bohr) |
|---|---:|---:|
| Si | 0.98 | -1.057e-04 |
| Si | 1.02 | -1.623e-04 |
| MgO | 0.98 | 2.032e-04 |
| MgO | 1.02 | -8.159e-05 |

Different start cells select different frozen plane-wave sets and FFT grids. Under cell strain they fix different effective cutoffs, so they minimize different finite-basis energies. The frozen-only MgO start comparisons failed their original estimated lattice tolerances at both cutoffs; small optimizer residuals alone do not resolve this. The follow-up periodically rebuilds the basis, then starts fresh-basis polish cycles from the accepted geometry. It retains the original tolerances and the frozen-only default. N below is the requested rebuild interval in ionic moves. [`tests/reference/relaxation/cell/rebuild-followup/validation.json`](tests/reference/relaxation/cell/rebuild-followup/validation.json).

| Material | Cutoff (Ha) | Frozen start difference (Bohr, absolute) |
|---|---:|---:|
| Si | 30 | 5.435e-05 |
| Si | 40 | 2.223e-06 |
| MgO | 50 | 1.541e-04 |
| MgO | 60 | 1.307e-04 |

| Material | Cutoff (Ha) | N | Start / nominal lattice | Polish cycles | Relaxed lattice (Bohr) | Final rebuilt pressure (Ha/Bohr^3) |
|---|---:|---:|---:|---:|---:|---:|
| MgO | 50 | 3 | 0.98 | 2 | 8.03693534348 | -3.300e-11 |
| MgO | 50 | 3 | 1.02 | 2 | 8.03693533091 | -9.214e-12 |
| MgO | 50 | 5 | 0.98 | 2 | 8.03693534985 | -4.507e-11 |
| MgO | 50 | 5 | 1.02 | 2 | 8.03693535277 | -5.059e-11 |
| Si | 30 | 3 | 0.98 | 2 | 10.33450308919 | 7.043e-11 |
| Si | 30 | 3 | 1.02 | 2 | 10.33450315744 | 1.087e-11 |
| Si | 30 | 5 | 0.98 | 2 | 10.33450310470 | 5.690e-11 |
| Si | 30 | 5 | 1.02 | 2 | 10.33450306434 | 9.212e-11 |

| Material | Cutoff (Ha) | N | Rebuild + polish start difference (Bohr, absolute) |
|---|---:|---:|---:|
| MgO | 50 | 3 | 1.257e-08 |
| MgO | 50 | 5 | 2.919e-09 |
| Si | 30 | 3 | 6.825e-08 |
| Si | 30 | 5 | 4.036e-08 |

Largest final rebuilt pressure magnitude after polish: 9.212e-11 Ha/Bohr^3 (unchanged tolerance 1e-07 Ha/Bohr^3). This verifies isotropic relaxation on the stated shifted meshes, not full-tensor relaxation with full symmetry preservation on shifted meshes. Cutoff convergence is not claimed. There is no comparison with experiment or other codes; comparison with QE pending. See [usage](docs/user/cell-relaxation.md) and [validation scope](docs/validation/cell-relaxation.md).

### Ultrasoft (USPP) and PAW: forces and stress against QE 7.6

QE 7.6 and BAANDI run on the same UPF files (GBRV USPP, PSlibrary 1.0.0 PAW; PBE), with the same cell, positions, cutoffs, FFT grids, band count and smearing, and the same underlying k mesh with crystal symmetry off on both sides: QE evaluated the full mesh, BAANDI used time-reversal pairing where applicable. Each material is run with one atom displaced (d) and displaced plus a fixed strain that includes shear (ds): 16 runs. QE's force and stress signs were checked against finite differences of QE's own energy; QE's compression-positive stress is compared with its sign flipped. Gates: forces 1e-04 Ha/Bohr, stress 1e-05 Ha/Bohr^3. [`tests/reference/uspp-paw/s4c-oracles-2026-12-08/summary.json`](tests/reference/uspp-paw/s4c-oracles-2026-12-08/summary.json); [`tests/reference/uspp-paw/s4c-oracles-2026-12-08/README.md`](tests/reference/uspp-paw/s4c-oracles-2026-12-08/README.md).

| Pseudopotential | Material | max force difference d / ds (Ha/Bohr) | same, BAANDI mean force removed | max stress difference d / ds (Ha/Bohr^3) | status |
|---|---|---|---|---|---|
| USPP (GBRV) | Si | 2.6e-07 / 1.0e-07 | 2.4e-07 / 4.9e-08 | 2.2e-09 / 1.2e-09 | pass |
| USPP (GBRV) | MgO | 8.3e-07 / 4.6e-07 | 2.6e-07 / 2.0e-07 | 1.1e-07 / 8.7e-08 | pass |
| USPP (GBRV) | GaN | 1.7e-06 / 2.4e-06 | 2.0e-07 / 1.1e-06 | 1.8e-08 / 6.2e-08 | pass |
| USPP (GBRV) | Fe (spin, Fermi-Dirac) | 1.9e-06 / 3.8e-06 | 1.8e-08 / 3.6e-08 | 3.1e-08 / 2.3e-08 | pass |
| PAW (PSL 1.0.0) | Si | 1.4e-06 / 1.9e-06 | 2.0e-07 / 1.4e-07 | 4.1e-08 / 4.0e-08 | pass |
| PAW (PSL 1.0.0) | MgO | 1.5e-07 / 1.3e-07 | 8.0e-08 / 8.6e-08 | 2.3e-08 / 3.2e-08 | pass |
| PAW (PSL 1.0.0) | GaN | 1.0e-06 / 7.8e-07 | 1.7e-07 / 2.1e-07 | 8.0e-08 / 1.3e-07 | pass |
| PAW (PSL 1.0.0) | Fe (spin, Fermi-Dirac) | 2.2e-05 / 2.3e-05 | 4.6e-07 / 4.5e-07 | 6.0e-08 / 4.8e-08 | pass |

The force gate is on the raw difference. QE's forces sum to zero (largest |sum F| 3e-18 Ha/Bohr), while BAANDI reports the raw analytic forces, whose sum is the grid (egg-box) net force; the mean-removed column shows that this is the largest part of the difference. Fe: the same ferromagnetic state in both codes, total moments within 5.6e-05 mu_B. Scope: one cell per material, no crystal symmetry, no pressure-volume curve.

ABINIT 10.8.3 (installed on the same server) was tried as a second code and could not be used: it rejects ultrasoft UPF files and accepts only norm-conserving UPF2 files, so it cannot read the files QE and BAANDI use. There is no ABINIT number and no substitute dataset. [`tests/reference/uspp-paw/s4c-oracles-2026-12-08/abinit`](tests/reference/uspp-paw/s4c-oracles-2026-12-08/abinit).

Absolute PBE PAW energies are not validated against QE: they differ by +5.7e-04 to +3.4e-03 Ha per cell. A likely explanation is the radial-mesh discretization of QE's PBE PAW one-centre term (DEF-BAANDI-003); this cause is not established, and neither code was shown to be mesh-converged. The difference is the same at both geometries to 2e-07 Ha, and in the tested cases forces and stress agree within the gates above. [`tests/reference/uspp-paw/def-baandi-003-2026-12-07`](tests/reference/uspp-paw/def-baandi-003-2026-12-07).

USPP/PAW relaxation requires unpolarized fixed occupations and symmetry off. Cold starts are the default. A warm start is optional. DFT+U, dispersion, solvation, embedding, mixed basis, response, RPA and cRPA remain excluded. With NC files alone, dual-grid stress and relaxation remain unavailable. [`augmented_warm_start`](tests/reference/uspp-paw/relax-warm-2026-12-13/README.md) [`docs/decisions/0067-uspp-paw.md`](docs/decisions/0067-uspp-paw.md).

### Legacy v1 checkpoint/restart equivalence (synthetic fixtures)

Driver: historical legacy/oracle path, checkpoint v1. Reference: the uninterrupted BAANDI engine in the same build. 162 memory restart comparisons and 18 binary-file restart comparisons preserve energy, density, orbitals, scientific iteration history and certificates bit for bit (wall timings excluded). The fixtures cover cubic Gamma, four k points, and a skew two-species cell; Linear/Pulay/KerkerPulay; requested threads [1, 4]. Different-mixer warm starts have maximum energy difference 8.22e-15 Ha (acceptance: 1e-10 Ha). Paused runtime/audit restoration and cross-process CLI restart also pass. Those are legacy v1 results, not evidence of v2 runtime-audit restoration. These are self-equivalence checks, not QE comparisons or a cross-build restart promise. See [format, commands and limits](docs/checkpoint-format.md) and [stored evidence](tests/reference/checkpoint/results.json).

### Legacy self-healing SCF: offline budget recovery

Driver: historical legacy/oracle runtime (P11). Synthetic two-ion Gamma fixture; reference is a fresh, certified BAANDI run with a 1000-iteration budget in the same build (not QE). All four runs were repeated twice; normalized numerical results and every final density/orbital array bit match on replay. Rules and recorded-agent recovery also match the reference bit for bit. No network or LLM is needed.

| Arm | Converged | Iterations | Certified energy (Ha) | Error vs reference (Ha) | Applied / rejected |
|---|---|---|---|---|---|
| reference | True | 30 | -4.684561184277879 | 0.0e+00 | 0 / 0 |
| baseline | False | 1 | — | — | 0 / 0 |
| rules | True | 30 | -4.684561184277879 | 0.0e+00 | 1 / 0 |
| agent | True | 30 | -4.684561184277879 | 0.0e+00 | 1 / 1 |

Acceptance is 1e-10 Ha; the invalid beta=1.1 request is rejected without changing state. This proves initial budget repair and deterministic control, not numerical instability healing, speedup, general recovery defaults or a global ground state. It does not establish reference budget recovery; the reference runtime rejects budget extension. [Reproduce and inspect provenance](docs/demos/self-healing-scf.md#executed-p11e-demo) with `scripts/demo_self_healing.sh`.

### Reference checkpoint v2: separate continuation evidence

Stored R8B report status: **BLOCKED** (2026-11-25T07:24:14.618837+00:00); source state: uncommitted implementation; v2 explain wrapper ownership extension pending. Reference: Independent uninterrupted BAANDI trajectory with the same fixture, build, switches and rank count. No QE claim; no cross-rank bit-identity claim. [`tests/reference/checkpoint/reference-v2-results.json`](tests/reference/checkpoint/reference-v2-results.json).

| Continuation check | Bit-identical comparisons / stored comparisons | Converged matrix cases | Additional cases |
|---|---:|---:|---:|
| Memory | 32 / 32 | 27 | 5 |
| Binary file | 32 / 32 | 27 | 5 |

Synthetic Gamma, shifted k mesh and skew two-species fixtures; ranks [1, 3, 8], threads 1; deterministic collective simulator; no physical MPI run. Electronic supplement: 4 passing FermiDirac, FixedSpin cases at 3 simulated ranks, budget 2 maps. Two-map exhaustion only. The longer inherited one-electron FD fixture rejects negative mixed XC density before any checkpoint; no tolerance/default changes. Cross-process restart identity: True; explain check passed: False. The stored workspace gate has 1 failure: checkpoint_v2 cross-process explain invokes the legacy decoder in inspect.rs after successful v2 evidence decoding.

Reference `restart` writes a ResultExport container and routing companion, not normal result files or another exact continuation. v2 does not restore runtime audit state; checkpoint after policy mutation is unsupported. Warm v2 imports, coarse-ladder/external-seeded continuation and terminal exact capture remain unavailable. These checks do not establish physical MPI transport, cross-rank bit identity or cross-build compatibility. See [format and current limits](docs/checkpoint-format.md).

### Reference runtime: observation and control evidence

Reference: same-build plain reference driver; synthetic fixtures, no QE reference. Rank scope: engine tests use simulated ranks 1/3; CLI subprocess tests use one rank. 16 / 16 observation records preserve identity, including pause/resume and verification off/on; counts include per-rank records. The report also records 8 policy replay records and 4 cancellation records. [`tests/reference/runtime/generated/reference-results.json`](tests/reference/runtime/generated/reference-results.json).

Stored baseline comparisons (reference driver, not QE):

| Case | Iterations | Energy difference (Ha) | Density |
|---|---:|---:|---|
| gamma | 7 | 0.00e+00 | identical |
| k222s | 7 | 0.00e+00 | identical |
| k222 | 7 | 0.00e+00 | identical |

Baseline: `docs/performance/baseline-reference.json`, 3 repeats, 1 thread. The complex-policy records retain matching numerical rejections as well as converged identity results. CLI agent endpoint status: unavailable (Operation not permitted (os error 1)); socket-pair tests are separate. Reference budget-extension recovery is unsupported; the stored self-healing records reject the legacy budget policy and make no recovery claim. No native MPI timing or numerical-instability healing is established. This runtime evidence does not establish v2 runtime-audit restoration. See [runtime contract](docs/design/reference-scf.md#runtime-control).

### Materials Project structures against Quantum ESPRESSO 7.6

Campaign: MPQE gen66 (Materials Project structures vs Quantum ESPRESSO 7.6); BAANDI commit `fb419f49`, 2026-11-27. Reference: Quantum ESPRESSO 7.6 run on dev08, QE with MPI 8 ranks; PseudoDojo norm-conserving, PBE pseudopotentials; one structure per entry from Materials Project (MPQE 01-30, 09 skipped). BAANDI ran with verification, forces and stress on; single runs. Provenance: relayed from dev08 /data/sig-dft/mpqe/RESULT-gen66.md; dev08 not reachable from the Mac when this file was written. Evidence [`tests/reference/mpqe/gen66-summary.json`](tests/reference/mpqe/gen66-summary.json).

29 entries, 40 compared rows, 40 verified, 0 flagged, 0 failures.

| Largest absolute difference over all rows | Value | Entry |
|---|---:|---|
| Free energy per atom (Ha) | 7.2e-06 | Au |
| Force component (Ha/Bohr) | 5.5e-05 | Na4IrO4 |
| Stress component (Ha/Bohr^3) | 2.8e-07 | |
| Fermi energy (eV) | 5.0e-05 | |
| Band gap (eV) | 5.5e-05 | |

![Wall time ratio per entry](docs/img/mpqe-wall-ratio.svg)

Wall times are informational and compare only entries with equal k sets (26 of 29; 13 Ti2MnIr, 23 NaCl, 26 LiAlGe excluded because QE detects a smaller symmetry group at its own tolerance, so the k sets differ). Totals: BAANDI 2335.2 s against QE 2004.8 s (x1.165). BAANDI split: verification 179.1 s (QE has none), SCF only about 1995.7 s against QE electrons 1875.4 s, forces 48.1 s plus stress 98.5 s against QE forces plus stress 74.6 s. Per-entry ratios range from 0.82 to 1.95; BAANDI is faster for Si, B, Na4IrO4. Entries 02, 16, 17, 20, 21, 22, 27, 29 used symmetry tolerance 1e-7 to match QE's k set. Limits: single runs, full BAANDI runs including verification against QE's default layout, not QE's best configuration; the speed target is judged separately on verify-off runs against QE's best layout. Structures and pseudopotentials are one set of Materials Project entries, not a general accuracy guarantee.

### RPA building blocks: many bands, dielectric constant, correlation energy

Stages R1 to R3 of the [RPA/cRPA plan](docs/roadmap/rpa-crpa-plan.md), each against a real run of an independent code on dev08 at identical conditions (cell, pseudopotential file, cutoff, FFT grid, k mesh, bands). Meshes and cutoffs are oracle-comparison settings, not converged material values. Protocols: [R1](tests/reference/response/r1/README.md), [R2](tests/reference/response/r2/README.md), [R3](tests/reference/response/r3/README.md).

**R1, many-band NSCF eigenvalues against Quantum ESPRESSO (PWSCF v.7.6)** (`pw.x` nscf, cg, `nbnd` = N_b + 8, first N_b compared; one constant offset removed at the first-k VBM). Gate 2e-5 Ha. [`tests/reference/response/r1/dev08-2026-11-27/summary.json`](tests/reference/response/r1/dev08-2026-11-27/summary.json).

| Case | k points | Bands | Max aligned difference (Ha) | Offset (Ha) | Plane-wave counts | Status |
|---|---:|---:|---:|---:|---|---|
| si2-444 | 64 | 400 | 2.32e-06 | -2.07e-06 | equal at every k | pass |
| si2-888 | 512 | 400 | 2.32e-06 | -2.07e-06 | equal at every k | pass |
| lif-222 | 8 | 40 | 8.05e-06 | +6.33e-06 | equal at every k | pass |
| aln-222 | 8 | 80 | 7.84e-06 | +7.25e-06 | equal at every k | pass |
| si2-skewed-222 | 8 | 60 | 2.34e-06 | +8.38e-08 | equal at every k | pass |

**R2, static dielectric constant eps_inf (omega = 0, q -> 0, RPA) against Yambo 5.3.0 and ABINIT 10.8.3**. Yambo and ABINIT drop the k+G = 0 nonlocal-velocity term at Gamma (Yambo the whole k+G = 0 plane wave of [V_NL, r], ABINIT its l = 1 gradient); BAANDI keeps it, because it is part of the exact dH/dk (finite-difference proof at k = 0, R2-GAMMA-VEL), so the matched comparison uses BAANDI's diagnostic velocity switch `no-g0-all` for Yambo and `no-g0` for ABINIT, and the default `full` values are listed as BAANDI's result. Gate 0.5 % relative, with and without local fields (LF), every diagonal component. [`tests/reference/response/r2/dev08-2026-11-28/summary.json`](tests/reference/response/r2/dev08-2026-11-28/summary.json); first run with `full` against Yambo: [`tests/reference/response/r2/dev08-2026-11-27/summary.json`](tests/reference/response/r2/dev08-2026-11-27/summary.json).

| Case | N_G | Bands | BAANDI default eps_inf with LF / without LF | `full` vs Yambo (max rel) | `no-g0-all` vs Yambo (max rel) | `no-g0` vs ABINIT (max rel) | Matched gate |
|---|---:|---:|---|---:|---:|---:|---|
| si2-444 | 65 | 100 | 22.6813 / 24.8945 | 1.1e-05 | 8.0e-06 | not run | pass |
| c2-444 | 27 | 100 | 7.1525 / 7.4393 | 4.3e-05 | 6.9e-06 | not run | pass |
| lif-444 | 27 | 60 | 1.9988 / 2.0893 | 3.2e-03 | 1.9e-05 | 5.0e-05 | pass |
| aln-444 | 67 | 120 | 4.5744 / 4.5431 ; 4.9347 / 4.9010 | 5.2e-03 | 1.3e-05 | 1.4e-05 | pass |
| si2-888 | 65 | 100 | 13.4268 / 14.8668 | 1.8e-05 | not run | not run | pass (`full` only) |

AlN: with LF xx = yy / zz ; without LF xx = yy / zz. ABINIT cannot read Si.pz-vbc.UPF and was run on LiF and AlN only (its printed eps along a small q, 4 to 5 digits; BAANDI's tensor projected on that direction). The `full` differences (LiF 3.2e-03, AlN 5.2e-03) are the oracles' Gamma treatment on these coarse meshes (Gamma weight 1/64, 1/48), not a BAANDI error; nothing was tuned toward the oracles. BAANDI-only: MPI ranks 2/4/8 against 1 differ by at most 6.2e-14 relative, Chebyshev against dense bands by 7.0e-10.

**R3, RPA correlation energy (ACFDT) against ABINIT 10.8.3** (`gwrpacorr`, nfreqim 32; BAANDI `[rpa] response_sphere = "G"`, one |G| sphere for every q with v = 4 pi/|q+G|^2, each mesh q at its first-zone image, the ABINIT convention). The q = 0 term is reported separately: the two codes treat the Coulomb singularity differently (BAANDI: k.p head and wings averaged over directions; ABINIT: auxiliary function, `gw_icutcoul` 6; its other choices 3/7/16 change the Si q = 0 term by at most 0.5 %). Gate: finite-q sum within 1 meV/atom at each matched cutoff. Si uses PseudoDojo files here (ABINIT cannot read Si.pz-vbc). [`tests/reference/response/r3/dev08-2026-11-28/summary.json`](tests/reference/response/r3/dev08-2026-11-28/summary.json).

| Case | E_cut^chi (Ha) | Bands | BAANDI E_c (Ha/cell) | ABINIT E_c (Ha/cell) | Finite-q sum diff (meV/atom) | Largest single-q diff (meV/atom) | q = 0 term diff, weight 1/N_q (meV/atom) | Finite-q gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| si2-dojo-444 | 6 | 181 | -0.437579 | -0.429884 | -0.004 | 0.003 | -104.69 | pass |
| si2-dojo-444 | 8 | 283 | -0.445863 | -0.438168 | -0.006 | 0.003 | -104.69 | pass |
| si2-dojo-444 | 10 | 411 | -0.450043 | -0.442348 | -0.010 | 0.003 | -104.69 | pass |
| si2-dojo-444 | 12 | 537 | -0.452143 | -0.444447 | -0.014 | 0.004 | -104.69 | pass |
| lif-444 | 4 | 51 | -0.224771 | -0.224094 | -0.065 | 0.021 | -9.15 | pass |
| lif-444 | 5 | 59 | -0.251487 | -0.250803 | -0.062 | 0.025 | -9.25 | pass |
| lif-444 | 6 | 65 | -0.265058 | -0.264370 | -0.063 | 0.023 | -9.30 | pass |
| lif-444 | 8 | 113 | -0.340970 | -0.340265 | -0.063 | 0.021 | -9.53 | pass |
| c2-444 | 4 | 27 | -0.354100 | -0.349503 | +0.273 | 0.112 | -62.82 | pass |
| c2-444 | 5 | 51 | -0.430747 | -0.426086 | -0.005 | 0.011 | -63.42 | pass |
| c2-444 | 6 | 59 | -0.448918 | -0.444247 | +0.037 | 0.055 | -63.59 | pass |
| c2-444 | 8 | 65 | -0.456849 | -0.452174 | +0.010 | 0.004 | -63.61 | pass |

The total E_c therefore differs by the q = 0 term alone. It is a convention that vanishes with the mesh: Si (PseudoDojo, 6 Ha, SCF on 4x4x4 in both codes) on finer q meshes:

| q mesh | N_q | BAANDI E_c (Ha/cell) | ABINIT E_c (Ha/cell) | Difference (meV/atom) | Difference x N_q (Ha/cell) |
|---|---:|---:|---:|---:|---:|
| 4x4x4 | 64 | -0.437579 | -0.429884 | -104.7 | -0.492 |
| 6x6x6 | 216 | -0.436348 | -0.434740 | -21.9 | -0.347 |
| 8x8x8 | 512 | -0.436708 | -0.436060 | -8.8 | -0.332 |

![RPA q=0 convergence](docs/img/rpa-q0-convergence.svg)

Difference x N_q tends to about -0.33 Ha/cell, so the remaining difference falls as 1/N_q: a pure q = 0 convention (the 6x6x6 and 8x8x8 ABINIT q = 0 terms are inferred as total minus BAANDI's finite-q part). ABINIT's frequency grid (nfreqim 16/32/64) changes its E_c by less than 0.001 meV/atom (Si, 6 Ha). BAANDI-only: MPI ranks 2/4/8 against 1 give E_c within 1.0e-13 Ha (gate 1e-09 Ha; Si.pz-vbc, 4 Ha, 4x4x4). Not yet checked: extrapolated-cutoff values, molecules and spin cases (later R3 items). Conventions: [ADR 0052](docs/decisions/0052-nscf-band-checkpoint.md), [ADR 0054](docs/decisions/0054-response-chi0-conventions.md), [ADR 0055](docs/decisions/0055-rpa-acfdt-correlation.md).

### Electrostatic QM/MM and DFT-CES(2) embedding (Track C, ADR 0064)

Driver: reference (production mpi+mkl release build) (merged PR #39, commit `eed057fd`, plus independent physics/cube/link-atom oracles in PR #46). Real-pseudopotential benchmark: `H2O` in a 12 Bohr cubic box, PBE (PseudoDojo NC-SR v0.4 PBE standard (O.upf, H.upf; external, not committed)), 80 Ry, 72x72x72 FFT grid, Gamma, `standard_threshold_ha = 1e-11`, MPI `np=1` and `np=4`, central finite-difference step `dh = 2e-03` Bohr.

![QM/MM and DFT-CES(2) validation errors](docs/img/qmmm-validation.svg)

| Suite / check | Measured result | Acceptance gate | Status |
|---|---|---|---|
| Suite A: off-path pure PBE `H2O` vs `main` (`|dE|` / `max|dF|`) | 0.0e+00 Ha / 0.0e+00 Ha/Bohr; stray keys `False` | `< 1e-12` / `False` | pass |
| Suite B: QM/MM TIP3P-like water embedding energy (`el_mm` / `ion_mm` / `total`) | +0.135185 / -0.147509 / -0.012325 Ha | finite, additive ledger | pass |
| Suite B: QM/MM MPI `np=1` vs `np=4` (`|dE|` / `max|dF_qm|` / `max|dF_mm|`) | 6.18e-13 Ha / 1.30e-13 / 3.25e-15 Ha/Bohr | `< 1e-11` | pass |
| Suite B: QM/MM central FD forces (QM `O_x` / smeared MM `O_x` / point MM `H1_x`) | 7.04e-07 / 7.22e-09 / 5.72e-09 Ha/Bohr | `< 1e-6` Ha/Bohr | pass |
| Suite B: global momentum conservation `|sum F_qm + sum F_mm|` | 3.60e-05 Ha/Bohr (pure PBE `main` egg-box 3.36e-05; >99.97% cancellation of 0.1377 Ha/Bohr coupling) | matches egg-box baseline | pass |
| Suite C: DFT-CES(2) 3D grid (`rho_mm.cube` + `v_pauli.cube`) Pauli / total shift | `pauli_ha` = +0.004488 Ha (> 0) / total = -0.008383 Ha | `pauli_ha > 0` | pass |
| Suite C: DFT-CES(2) MPI `np=1` vs `np=4` (`|dE|` / `max|dF_qm|` / `max|dPhi_cube|`) | 6.64e-13 Ha / 2.12e-13 Ha/Bohr / 3.18e-13 | `< 1e-11` / `< 1e-10` | pass |
| Suite C: DFT-CES(2) QM `O_x` central FD force & `electrostatic_potential.cube` mean | 6.33e-07 Ha/Bohr; `|mean(phi_QM)|` = 2.42e-15 Ha/e | `< 1e-6` / `< 1e-11` | pass |
| L1–L3 & independent oracles (Lean 4 / unit / SCF / CLI / Python / PR #46) | 21 Lean 4 theorems (80 axioms total), 8 unit, 6 SCF, 4 CLI, 8 Python (+1 optional ASE), 3 oracle suites (`SubtractiveQMMM |sum F|` = 2.22e-16) | all pass, 0 `sorry` | pass |

Scope and limits: Internal numerical verification (central finite differences, MPI rank parity, Lean 4 algebraic proofs, and independent physics/cube/link-atom oracles). No energy comparison against an external QM/MM or DFT-CES code or against experiment yet. Rejected on solvation, grand-canonical, symmetry!=off, stress, and strict-oracle paths. See [stored evidence](tests/reference/embedding/validation.json) and [ADR 0064](docs/decisions/0064-qmmm-dft-ces-and-subtractive-embedding-seam.md).

Other verified results: PBE (xcx) matches the published closed forms to 2e-16 Ha and the LDA path is unchanged bit for bit; k-point engine at Gamma reproduces the previous density bit for bit; unit conversion through `uom` and arithmetic input expressions leave the real-Si density bit-identical; fast gates (`scripts/check.sh`) and the Python regression tests pass. Results are added here after each verified implementation.

<!-- validation:end -->

## Architecture Philosophy

- **Physics before performance.** Numerical correctness and physical consistency are established before optimization; every optimization is measured and recorded.
- **Explicit scientific conventions.** Units, signs, coordinate systems, boundary conditions and numerical assumptions are documented.
- **Modularity without unnecessary abstraction.** Components stay independently testable and replaceable.
- **Interoperability without dependency.** External software, including AI agents, connects through well-defined interfaces outside the DFT core.
- **Observable and controllable, but never silently.** Anything that changes a running calculation is typed, validated, applied at a safe point and recorded.
- **Reproducibility by design.** Calculations preserve the metadata needed to understand and reproduce them.
- **No silent physical assumptions.** Distinct electronic states, approximations and convergence limits are made visible.
- **General-purpose, not a silicon code.** Defaults and algorithms are accepted on evidence from varied systems, not from one benchmark.
- **Open formats first.** Results are written in standard, widely readable formats and in the conventions of established codes where they exist.

## Implementation

BAANDI is written in **Rust**. Development and validation run on Apple Silicon, and validation against Quantum ESPRESSO runs on a Linux server. The default build is pure Rust; an optional Intel MKL backend is selected at compile time and is not redistributed. CPU execution remains the default and the numerical reference.

The implementation is developed independently. Established codes serve as scientific references for validation; their source is not copied, and pseudopotential files are not part of the repository.

New physical formulations are also checked formally: Lean 4 with Mathlib proves exact identities (variational derivatives, operator positivity, momentum conservation, sign and limiting-case rules) for the implicit-solvation, grand-canonical and multiscale embedding models, with a map from each proof's assumptions to the Rust code ([formal verification map](docs/research/extensible-dft/formal-verification-map.md)). The proofs complement, and never replace, the numerical finite-difference and reference-code checks.

## AI-Assisted Development

BAANDI is developed through an AI-assisted workflow with defined roles: humans set scientific objectives, validation criteria and architectural direction and give final approval; one AI agent acts as architect and reviewer; other AI agents implement tickets in isolated branches. Every claim of completion is checked by running the gates (`scripts/check.sh`) and reporting real exit codes and numbers. Tickets, decisions (ADRs), validation records and agent run logs are kept in the repository.

AI-generated code is held to the same standard of correctness, reproducibility and scientific validation as human-written code. The use of AI does not constitute evidence of numerical or physical correctness.

BAANDI is also being built to be driven by agents, which is a separate matter: the controllable runtime described above gives agents a safe, auditable way to operate calculations.

## The Name

**BAANDI** stands for **B**ridging **A**gents **A**nd **N**umerical **D**ensity-functional **I**nterfaces. It is also inspired by *bandi* (반디), the Korean word for firefly: a small light can reveal something otherwise hidden. The name reflects the ambition to illuminate electronic states and calculation behavior that conventional workflows overlook, and to connect people, agents and numerical methods.

## Roadmap

[Merged scope and evidence](docs/roadmap/README.md) · `6f8811af`. The blind VDD trial and full 3D Kohn–Sham Poisson–NEGF remain outside this release.

### Plane-wave DFT and structural properties

- **Available:** Norm-conserving plane-wave SCF with LDA/PBE, Gamma and k meshes; supported collinear and Fermi–Dirac sectors; forces, stress, and ionic and cell relaxation in their documented sectors.
- Fixed-cell NVE, NVT-CSVR, streamed restart and harmonic phonons are available. Long physical NVT trajectories, NPT and general magnetic and metallic accuracy remain unqualified.

### PW+AO mixed basis

- **Available:** Joint variational PW+AO SCF via `[mixed_basis]`: unpolarized Gamma/k meshes, fixed or Fermi–Dirac occupations, LDA/PBE and MPI k-point distribution. [#60](https://github.com/chaeeundad/baandi/pull/60).
- **Available:** Analytic Pulay forces and fixed-cell ionic relaxation with fixed occupations. This changes the SCF basis, unlike post-SCF AO projection.
- **Benchmark pending:** Basis-size and accuracy evidence exists for H₂O and MgO. Same-accuracy wall-time speedup has not been established.
- Separate NC paths cover constrained Γ spin SCF, nonmagnetic symmetry, stress and cell relaxation, checkpoint v2 and bands/DOS/NSCF. Response and embedding remain outside scope. Selected multi-k collinear calculations also support free moments and species-label starts. [#255](https://github.com/chaeeundad/baandi/pull/255) · [ADR 0065](docs/decisions/0065-pw-ao-mixed-basis-solver-seam.md).

### Electronic response and correlation

- **Available:** Bands/DOS and AO projection on pure-PW states; experimental NSCF, dielectric response, RPA and cRPA within their tested limits.
- Dudarev DFT+U SCF is available in restricted sectors. Broader material validation remains open. [#59](https://github.com/chaeeundad/baandi/pull/59) / [#78](https://github.com/chaeeundad/baandi/issues/78).

### Solvation and multiscale coupling

- **Available:** Implicit solvation, fixed-potential GC-DFT, electrostatic QM/MM, DFT-CES coupling and subtractive QM/MLIP, each within documented limits.
- `baandi ces input.toml` — Experimental ASE, multi-rank LAMMPS, persistent sessions and in-memory grids. Collective QM MPI is restricted to fixed-frame nonmagnetic NC pure PW. [ADR 0068](docs/decisions/0068-rust-dft-ces-and-lammps-library-loading.md).
- The oxide wettability gap remains open. Systematic electronic-state exploration is planned. [#121](https://github.com/chaeeundad/baandi/issues/121) · [ESLE](docs/roadmap/esle.md).

### Runtime and agent tools

- **Available:** TOML input and preflight, observable reference SCF, reference checkpoint v2, Python/ASE and host-embedded MCP.
- Agent recipes, intent evaluation fixtures and a checker are available. Broader evaluation remains open. [#196](https://github.com/chaeeundad/baandi/pull/196).

### Performance and verification

- **Available:** CPU MPI and optional MKL; targeted QE comparisons and Lean checks of stated mathematical identities.
- **In progress:** Matched-accuracy CPU benchmarks and broader reference validation. Optional GPU acceleration is in progress. [#163](https://github.com/chaeeundad/baandi/issues/163) · [Performance](docs/performance/README.md).

The order is exploratory and may change with the implementation and scientific requirements. Detailed plans: [docs/roadmap/](docs/roadmap/).

## Contributing

BAANDI is an early-stage research software project. Development is public: issues and pull requests are on GitHub. Start with [AGENTS.md](AGENTS.md) and [docs/INDEX.md](docs/INDEX.md) (read order, ownership, ticket format, verification gates). Contributions must pass `scripts/check.sh` and keep the validation evidence honest. Contribution terms (GPL, contributors keep their copyright, DCO sign-off): [CONTRIBUTING.md](CONTRIBUTING.md).

## License

BAANDI is licensed under the GNU General Public License, version 3 or any later version (GPL-3.0-or-later).

BAANDI is an open-source computational materials science project intended to support collaborative scientific research and software development. Academic and commercial use are permitted under the terms of the GPL.

Earlier versions released under the MIT License remain available under their original license terms. Third-party components, pseudopotentials, and external libraries retain their respective licenses.

Full license text: [LICENSE](LICENSE). Copyright notice: [NOTICE](NOTICE). Earlier MIT notice: [LICENSES/](LICENSES/).

---

*BAANDI: bridging agents and numerical density-functional interfaces, to explore matter beyond a single electronic state.*
