# #208 serial force readiness (no SCF authorization implied)

Written by: Codex (OpenAI Codex, local verifier and implementer).
Numerical source pin: `2b7299140a2399ba37bba57c2fd0216783e1443b`.
Original 85-SCF force FD evidence is unchanged. This update changes tests/tools
and preparation documents only; it does not enable MPI, stress or relaxation.

## Go/no-go matrix

| Item | Status | Evidence / unresolved requirement |
|---|---|---|
| BAANDI atomic normalization | GO: locally measured | Unit radial normalization once; no finite-PW normalization. Zn3d scale 1.00000000004107337; finite-PW norm² 0.9923148506941616..1.0069650817327385 |
| BAANDI ortho set | GO: locally measured | Full 14 AO columns (Zn3s/3p/3d/4s + O2s/2p), then select five Zn3d; orthonormality defect 2.22e-15 |
| QE 7.6 projector definitions | GO: user-doc trace | Shipped INPUT_PW.def and Hubbard_input.tex describe atomic PP orbitals, Lowdin ortho-atomic; norm-atomic is normalization-only and has no documented force support |
| QE atomic runtime normalization match | NO-GO | User docs do not prove whether the exact executable performs extra radial/finite-PW normalization. No new diagnostic run or implementation-source inspection performed |
| QE ortho full-AO match | NO-GO | Exact runtime 14-AO set/normalization not established; identical option names are insufficient |
| QE explicit force reader | GO: parser contract | Total and explicit Hubbard blocks are separate; missing Hubbard block returns null, never zero; atom/type/units/termination checks; six adversarial tests |
| Actual ZnO explicit QE Hubbard term | NO-GO | Executable label exists; committed prior output fragments demonstrate separate zero-term formatting only. Neither establishes active-U ZnO output |
| QE Libxc identity | GO: read-only verified | 6.2.2 headers, IDs 101/130, shared-library hashes and dynamic linkage verified; hashes in receipt.json |
| Pointwise/full-density XC equivalence | PARTIAL | Existing interior point receipt agrees within 5.551e-16 exchange / 4.163e-17 correlation Ha/e against BAANDI_ref; not newly executed or exact pinned #208 density-tail/force validation |
| Exact serial center inputs | GO for review, NO-GO for SCF | atomic/ and ortho-atomic/ contain one BAANDI/QE pair each; same NC UPF hashes, geometry, spin, k, cutoffs/grids and U; QE uses installed Libxc 101/130 candidate |
| Linux build preparation | GO | Exact source/tree/Cargo.lock/toolchain/archive hashes; one-job offline build driver; no optional mpi/mkl/dftd3; real clean git checkout required |
| Linux binary artifact | NO-GO | No new binary built or binary hash invented. Local host is macOS, only Apple target installed, Docker daemon unavailable. Remote build deferred while #210 is active |
| Resource gate | NO-GO during #210 | Read-only observation showed #210's larger phonon run active. No remote executable/build/MPI/SCF launched in this follow-up |

Overall: **STOP BEFORE SCF**. The projector and binary/resource gates are
unresolved. Do not replace atomic with norm-atomic to get a nominal match,
remove O from the Lowdin set, relax tolerances, or substitute another PR binary.
The prior prohibition on reading QE implementation source remains in force;
only shipped user documentation, public Libxc headers, package metadata,
executable labels and existing calculation outputs were inspected.

## Observable mapping and parser

| QE observable | BAANDI observable | Rule |
|---|---|---|
| First atom rows after Forces acting on atoms (Ry/au) | forces.values (Ha/Bohr) | multiply QE by 0.5 |
| The Hubbard contrib. to forces | forces.per_term.hubbard | separate explicit fixed-state projector term; multiply QE by 0.5 |
| U-on minus U-off total force | corresponding total-force difference | includes changed electronic state; NOT the explicit Hubbard term |
| SCF correction term | separate convergence diagnostic | do not fold it into the Hubbard block |

The reader requires a single completed QE 7.6 SCF, matching declared atom count,
finite values and ordered atom/type rows. The pure block parser can inspect
an incomplete historical fragment without claiming run success. An explicit
zero block is retained as zero; absence is null. Zero-term PAW fixtures are
used only to check printed syntax, not as NC or active-U reference evidence.

```sh
python3 -I scripts/tests/test_qe_hubbard_forces.py
python3 scripts/oracles/extract_qe_hubbard_forces.py /path/to/completed-qe.stdout
```

No parser result alone qualifies matching orbitals, XC, SCF uncertainty or
physical force agreement. The existing 1e-4 Ha/Bohr total-force gate and its
one-third uncertainty budget remain unchanged; no new force values claimed.

## Normalization reproduction (no SCF)

Supply SHA-matched external UPFs under DFTU208_NC_DIR, then:

```sh
DFTU208_NC_DIR=/path/to/pinned/upfs cargo test --offline --locked -p dft-physics --test hubbard_derivatives real_nc_zno_projector_normalization_receipt -- --ignored --exact --nocapture
```

The test calls the production radial/PW projector constructor, reports each
radial norm and finite-PW Zn3d norm, rejects accidental finite-PW normalization,
and checks full-AO Lowdin orthonormality. It does not execute SCF, QE, or MPI.
Derivation trace: `radial_norm_squared` -> `normalized_radial` ->
`atomic_orbital_columns` -> `hubbard_columns`. The force path differentiates
those same full-AO columns; no normalization map may be silently changed.

## Exact center candidates and XC

Both inputs in each projector directory use the same skew cell, fixed Zn/O
coordinates, U=.15 Ha=4.08170793689820 eV, 16 bands, Nup=Ndown=13, one
k=(.125,.25,.125), 80 Ry, 64³ grids, symmetry off, and no smearing.
Provide UPFs in this directory's `pseudo/` (not committed), and use separate
fresh output directories for each code. QE writes `./scratch`, BAANDI should
use `--output-dir out`. No displaced-frame or broad sweep is part of this step.
The oxide is zero-moment collinear, not a magnetic-material qualification.

The pinned BAANDI polarized route uses xcx 0.3.1 GgaXPbe/GgaCPbe. The installed
QE candidate selects `XC-000I-000I-101L-130L-000I-000I` to use Libxc PBE, rather
than assuming built-in QE `PBE` has the same PW92 convention. BAANDI's original
PW92 option rejects collinear spin. Libxc version/functional identity is
verified; density-screening and residual force differences remain a separate
numerical gate. Keep the original FD model/input immutable.

## Pinned Linux build, not executed

`linux-build-plan.json` contains immutable hashes. The source tar archive is
local preparation only and is not uploaded; it contains no git metadata, so
DO NOT build it with a fabricated git revision. Use a clean real checkout:

```sh
git worktree add --detach /approved/isolated/source 2b7299140a2399ba37bba57c2fd0216783e1443b
python3 scripts/build_dftu208_serial.py --source /approved/isolated/source --output /approved/fresh/artifact
# Only on an approved idle x86_64 Linux host with existing Rust 1.99.1/cache:
python3 scripts/build_dftu208_serial.py --source /approved/isolated/source --output /approved/fresh/artifact --build
```

Default action prints a plan only. Build mode requires Linux and a clean
pinned checkout, uses existing Rust 1.99.1/offline dependencies, one build job,
900 s timeout (terminates its process group), and an isolated target directory.
It saves compiler identity, feature-tree hash, build exit/log, linkage and
binary SHA256. CLI defaults are disabled; its explicit strict-oracle dependency
remains; no MPI/MKL/dftd3 optional feature. No installation, remote submission,
SCF or benchmark is performed by the build driver. A successful build is not
physical qualification. Do not run it on H200 while #210 remains active.

## Local checks for this update

- `python3 -I scripts/tests/test_qe_hubbard_forces.py`: exit 0, six tests.
- `cargo test --offline --locked -p dft-cli --test hubbard_forces -p dft-physics --test hubbard_derivatives`: exit 0; CLI 2 pass/1 ignored, physics 3 pass/1 ignored.
- With the pinned external UPFs, `cargo test --offline --locked -p dft-physics --test hubbard_derivatives -- --include-ignored --nocapture`: exit 0, four pass; no SCF.
- Targeted `cargo clippy --offline --locked -p dft-cli --test hubbard_forces -p dft-physics --test hubbard_derivatives -- -D warnings`, `cargo fmt --all --check`, and `git diff --check`: pass.
- Input SHA checks, Python syntax, plan-only build driver and its macOS refusal: pass. Build mode on Linux remains unexecuted.
- Earlier workspace/Python failures remain disclosed in the original checkpoint; this scoped update does not relabel them as passing. No additional Lean qualification.

## Offline coordination follow-up

See [latest-main integration](main-integration-20261210.md) and the
[minimal QE runtime proof protocol](qe-normalization-proof.md). These evidence
notes do not change the numerical source pin or authorize a QE run.
