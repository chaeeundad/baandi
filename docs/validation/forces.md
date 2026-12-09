# P20A force implementation and validation

This is fixed-cell, norm-conserving Hellmann–Feynman differentiation. Forces
are Cartesian, input atom order, Ha/Bohr. `dft_engine::forces(&ForceState)`
returns Ewald, local, nonlocal and core arrays, their complete sum, net force,
maximum absolute component, a ledger with active flags, energies and audit roles, elapsed seconds and the number of band visits.
The engine independently retains a setup-time model description in each result.
Before force work, it compares the cell, ordered atom positions/species, cutoff,
functional, actual grid, k points/weights, density floor, symmetry operations and
occupation policy against that record. The occupation record includes fixed
occupations or FD theta/constraint/band count and the collinear sector/axis.
Mismatches fail `observables.forces.model: ...; use its original model or rerun
SCF with the requested model`. The record is private and is not derived from
mutable result arrays at query time.

Original UPF file SHA-256 values are not passed to the engine. Instead, species
identity compares all parsed physics content exactly: element, functional,
valence, radial mesh/weights, local potential, core density, every projector's
l/cutoff/radial samples and the full D matrix. Independently parsed identical
potentials match; changed contents fail without hashing or pointer identity.
File-byte/comment provenance remains the adapter's SHA-256 responsibility.
The retained PP arrays are shared across result clones; comparisons run once
per force query, outside SCF numerical kernels. This is a model identity check,
not a cryptographic attestation of manually modified orbitals or certificates.

## Formula and ownership

The engine's closed NC ledger names kinetic, local, nonlocal, Hartree, XC,
core, Ewald and entropy owners. `require_complete` collects every unavailable
active derivative before returning an error; there is no partial ForceResult.
New energy owners must extend this ledger before exposing their model. Stress
is unavailable throughout. Hubbard and external coordinate-dependent fields
are not represented by this engine model and are not supported force models.

With forward-normalized Fourier coefficients and volume Omega, a local or
core contribution has force `-Omega sum_G G Im(conj(field_G) v_I,G)`.
The field is valence density for the local pseudopotential and V_xc for the
moving core. G=0 contributes no displacement derivative. Core Fourier
coefficients use the same truncated density sphere and radial transform as
SCF. Collinear core derivatives use `(V_up + V_down)/2`, since half of the
spin-neutral core enters each channel. PBE uses the full discrete variational
potential, including its divergence, with the existing Nyquist convention.
The XC density-floor chain-rule mask, when present, is retained.

For each projector overlap p=<beta|psi>, dp/dR=i<q beta|psi>, q=k+G.
The nonlocal force is `-2 sum_kn w_k f_kn Re(dp^dagger D p)`. The full D matrix,
all magnetic channels, all radial projectors and both spin channels participate.
There is one derivative traversal of each band's projector coefficients; setup
reconstructs projectors, and storage stays linear in plane waves and atoms.
No dense plane-wave nonlocal matrix is formed.

Ewald uses the energy evaluator's eta and real/reciprocal truncation spheres.
Self and background terms have no positional derivative at fixed cell. The
force sign is negative energy gradient. Kinetic, Hartree and valence XC have
no additional explicit ionic derivative at a stationary fixed-basis state.
For FD the objective is F=E-TS at fixed theta,N and any fixed moment; the
stationary occupation response cancels, so no extra df or entropy force is
added. Reported occupations include spin capacity and normalized k weights.

The exact spatial subgroup used by SCF averages each term as a polar vector
using A R A^-1 and its atom permutation. It does not subtract net force or
project optimizer constraints. Symmetry-off applies no averaging.

## Preconditions and interface limits

Standard-profile and uncertified states reject force queries. Tolerances may
not exceed density 1e-7 and energy/eigen 1e-8 Ha. Fixed, collinear and FD results
have separate views; density-only state does not suffice. The caller must not
modify a public result's arrays/certificate and then reuse certification.

CLI `[output] forces=true` writes a force block and text table. Fixed-spin and
FD output also write `forces.txt`. ASE `get_forces` converts Ha/Bohr to eV/Angstrom
using dft-units conversion functions, and rejects unconverged states. Its
existing Gamma/unpolarized model limits remain; stress is unsupported.

`docs/schemas/results-state.proposal.json` now accepts extension versions 1
and 2. Version 1 retains its original unavailable-only contract. Version 2 adds
`forces-available.proposal.json`, with strict/converged/certificate-passed
preconditions, Cartesian arrays, full term breakdown, net force and maximum
component. Available forces cannot appear under version 1. Quantity is E for
fixed occupations and F for FD. Unavailable branches prohibit all numeric
payloads and preserve the old `not_implemented` reason while allowing explicit
`not_requested`, failure and incomplete-coverage reasons. CLI spin/FD output
emits extension_version 2; the outer schema_version stays unchanged. The
legacy scalar profile has no state_contracts envelope, so its additive force
block validates directly against the same available-force schema.

The dependency-free validator used by existing spin output checks now also
checks force schemas. Seventeen accepted/rejected full-envelope fixtures cover
v1/v2 compatibility, fabricated nonzero unavailable forces, missing terms,
wrong units/shape/quantity, standard/unconverged/uncertified requests and boolean
preconditions. Cross-array lengths and force sums are independently checked on
actual CLI output. No jsonschema package is required.

## Reproduction and acceptance

Fast tests:

```
cargo test -p dft-engine --test all forces::
cargo test -p dft-cli --test forces
```

Release-only scans (each displacement holds cell, basis sphere and FFT grid
fixed; every atom/Cartesian component uses h=0.01,0.005,0.0025 Bohr):

```
cargo test --release -p dft-engine --test all forces::converged -- --ignored --nocapture
cargo test --release -p dft-engine --test all forces::spin_core_and_finite -- --ignored --nocapture
DFT_NC_DIR=/external/pseudodojo cargo test --release -p dft-engine --test all forces::real_files -- --ignored --nocapture
```

Synthetic cap is 1e-6 Ha/Bohr, net force 1e-8 Ha/Bohr on a resolved grid.
The trend check requires second-order improvement or a roundoff-scale plateau;
nonzero components explicitly check the sign. Ewald tests all axes, two eta
values and cubic/skew cells. Frozen local/nonlocal tests include shifted k,
two s projectors with off-diagonal D and p magnetic channels. A separate
molecule-like cubic test reimplements scalar Ewald via fixed integer boxes
and explicit pair cosines and local energy via an analytic Gaussian transform.
It never calls production Ewald/local energies to generate its oracle.

Converged tests include local-only and coupled nonlocal, NLCC, unpolarized
LDA-PW, fixed-sector spin and FD free energy on a skew cell. PBE+NLCC has a
separate grid refinement because the nonlinear quadrature's translation
residual does not vanish merely by converging SCF. Real Si and MgO use
PseudoDojo inputs with O/Si displaced by (0.03,0.02,0.01) Bohr. Real cap is
1e-4 Ha/Bohr only after the sum of independent SCF, cutoff and FFT-grid
force changes is below one third of the cap. Failing that condition, or an
unresolved translation residual, is INCONCLUSIVE and fails the test.
No QE force reference was used or generated.

Initial failures are retained in evidence: coarse synthetic grids gave net
forces up to 2.78e-6 Ha/Bohr; 48-cubed resolved the 2 Ha local/nonlocal tests; the 2/3 Ha scan uses 48/96-cubed respectively.
PBE+NLCC required further refinement. MgO cutoff 20->30 Ha differed by
3.8624e-3 Ha/Bohr, so its scan was refined to 40->60 Ha. No cap was enlarged.
Raw command outputs and on/off benchmarks are in `tests/reference/forces/`.

## Cost and legacy path

No SCF kernel, iteration, default or tolerance was changed. Forces execute
only on explicit post-convergence requests. The four-case force-off/on
benchmark records identical energies and density hashes. These are same-build
comparisons against the stored force-off record, not a claim that today's
engine matches the historical pre-optimization baseline byte for byte.

`measure_cost.py` records the input, UPF SHA-256, per-term forces, band visits,
force-pass time and SCF time for si8 and k444s. One shared-host Mac observation
was 1.007871 s / 20 band visits for si8 and 0.297878 s / 256 visits for k444s;
SCF times were 2.553888 s and 2.439059 s. Force share of SCF+force was therefore
28.30% and 10.88%. These include reconstruction/setup and are observations,
not dev08 acceptance or a performance optimization claim.

## Remaining owner work outside ticket ownership

The architect authorized and this follow-up implements the production schema
change and independent model checks. The previous schema integration blocker
is resolved. The README owner still extends `scripts/make_readme_figures.py`
for force records and regenerates README/images. Session/dashboard artifacts
remain outside OWNED_FILES; the orchestrator owns their registration/upload.

## Recorded result summary

The checked command/exit-code list, fixture hashes, external UPF hashes and
numerical observations are in `tests/reference/forces/manifest.json`.

| Check | Maximum observed discrepancy (Ha/Bohr) |
| --- | ---: |
| Converged synthetic local/nonlocal, 2/3 Ha | 3.05415e-8 |
| Frozen-orbital coupled nonlocal | 5.36098e-7 |
| Independent molecule-like scalar functional | 5.44023e-8 |
| NLCC LDA-PW / PBE | 5.76727e-8 / 5.72958e-8 |
| Spin/unpolarized reduction | 9.92262e-16 |
| FD free-energy derivative, theta=0.05 Ha | 2.69674e-8 |
| Distorted Si / MgO fixed-basis derivative | 5.42589e-9 / 2.80724e-8 |

The Si and MgO cutoff+grid+SCF uncertainty sums are 5.55474e-7 and
3.11319e-5 Ha/Bohr, respectively, below 1e-4/3. MgO's minimum grid has a
7.42e-6 Ha/Bohr net component; the explicitly refined grid reduces it to
3.40e-9. Thus the net-force qualification is for the resolved grid, not a
claim that every default grid has that accuracy.

The earlier composite NLCC/PBE/spin/FD run executed every PBE component
successfully but exited 101 because the 24-band FD retained space had too few
empty bands: the occupation certificate rejected its non-negligible top-band
tail. The documented FD force configuration is **theta=0.05 Ha, 48 bands,
Davidson subspace 96**. Subspace 48 cannot support a 48-band Davidson solve and
rejects at setup, so it was enlarged as well. This increases representation and
solver capacity, not a tolerance adjustment or force-fitting choice. All force,
SCF and finite-temperature certificate caps are unchanged. The corrected scan
has first occupation 1.8727364 electrons and TS=0.0563488778 Ha, distinguishing
F from a zero-entropy limit. `DFT_FORCE_CASE=nlcc|pbe|spin|fd` selects a subcase.
The architect accepted the composite-failure explanation; the unchanged long
PBE derivative scan is not repeated for this FD-only correction.

Follow-up checks re-run workspace gates, the corrected FD force scan, real-file
force/uncertainty scans, independent model rejection tests (including changed
FD temperature, constraint and band cap), actual CLI schema validation, native
Python/ASE tests, legacy force-on/off bit identity and README freshness. Results
and exit codes are recorded in `tests/reference/forces/followup.json`.

## USPP and PAW forces (USPP-S4a, 2026-12-07)

Scope:
- Analytic forces for ultrasoft and PAW datasets: fixed, Fermi-Dirac and collinear occupations; LDA and PBE; Gamma and k meshes; single grid and dual grid; threads and MPI-DERIV.
- The force adds two terms to the NC ones:
  - The generalized nonlocal + S term (`per_term.nonlocal`) with per-band (D^eff - eps q).
  - The augmentation term (`per_term.augmentation`), -Omega sum_G G sum rho_ij Im[V_eff^* Q_ij].
- PAW contributes only through D^PAW inside D^eff. Local and core terms use the total density on the dense grid. Formulas: ADR 0067, S4a amendment.
- Not available yet:
  - stress and relaxation (S4b; available since USPP-S4b, see `docs/validation/stress.md`);
  - QE/ABINIT force comparison (S4c);
  - crystal symmetry, which is rejected for USPP/PAW, so no symmetry gate was run.
- NC runs are unchanged: forces, energies and the 8-entry ledger are bit-identical, and `per_term` has no `augmentation` key.

Gates (evidence: `tests/reference/uspp-paw/s4a-forces-2026-12-07/`):

| Gate | Result |
| --- | --- |
| Term-isolated frozen-orbital FD, F^nl+S (Gamma and general k) | h^2 ratio 4.00, Richardson relative error 3.6e-13 to 9.2e-12 (gate 1e-8) |
| Term-isolated frozen-orbital FD, F^aug | h^2 ratio 4.00, Richardson relative error 3.2e-13 to 3.6e-12 (gate 1e-8) |
| Synthetic full-SCF FD (USPP LDA, PBE, Fermi-Dirac; PAW LDA+NLCC, PBE collinear FD) | max abs(F - F_fd) 1.5e-8 to 1.4e-7 Ha/Bohr (gate 1e-6) |
| Synthetic net force = rigid-translation derivative (PAW / USPP) | difference 2e-9 / 7e-8 Ha/Bohr; net falls 3.9e-4 to 6.8e-6 (PAW) and 1.8e-5 to 1.6e-7 (USPP) as ecutrho goes 12 to 48 Ha |
| Real datasets on dev08: GBRV USPP and PSL 1.0.0 PAW, PBE; Si, skewed Si, MgO, GaN, Fe (collinear, Fermi-Dirac), Cu (Fermi-Dirac); h = 0.01 Bohr; ecutrho 8x (MgO 10x, Cu 12x) | 12/12 pass. max abs(F - F_fd) 1.3e-7 to 6.1e-6 Ha/Bohr (gate 1e-4). Richardson x component within 1.8e-7. h^2 truncation at most 8.9e-6 |
| Real net force at the gate cutoffs (information; gate: rigid-translation equality) | 5.3e-8 to 6.0e-6 Ha/Bohr; PAW Fe 4.4e-5. GaN reaches 3.8e-7 to 5.1e-7 at 12x and 15x. Fe falls only slowly with ecutrho (PAW 1.2e-5 at 16x) and does not depend on ecutwfc. PAW Fe net_y equals the rigid-translation derivative (4.41e-5 vs 4.25e-5) |
| MPI-DERIV force pass on one state, P = 1, 2, 3, 4 (USPP k; PAW collinear FD) | bit-identical (difference 0; gate 1e-12 relative) |
| NC bit identity against origin/main 2455efc1 (Si k mesh, GaN dual grid NLCC, Fe collinear FD) | forces, every term, net force and total energy bit-identical; no augmentation key |

Limits:
- Net-force gate (owner decision 2026-12-07, option A): the analytic net force must equal -dE/d(rigid translation of all atoms) within the FD error; the earlier "abs(sum F) <= 1e-6 Ha/Bohr on resolved grids" is withdrawn. Measured: synthetic PAW 2e-9 and USPP 7e-8 Ha/Bohr difference; real PAW Fe 60/480 net_y 4.41e-5 against -dE/dy 4.25e-5 (difference 1.6e-6, within the FD truncation of that case). All pass.
- The absolute net force is information only. It falls with ecutrho as an egg-box (grid-discretization) effect: PAW Fe 4.4e-5, 3.1e-5, 1.2e-5 at 8x, 12x, 16x; 4 of 12 real cases are below 1e-6 at the FD cutoffs, GaN reaches it at 12x.
- Term-isolated FD is judged on the Richardson-extrapolated value; the plain smallest-step error (about 4e-8 relative) is h^2 truncation and is accepted (owner decision 2026-12-07).
- End-to-end CLI runs at different rank counts differ at the SCF-threshold level (Fe 2.3e-5 relative in force, 1.2e-10 Ha in energy). That is SCF reproducibility, not the force pass.

## USPP and PAW forces against QE 7.6 (USPP-S4c, 2026-12-08)

Evidence: `tests/reference/uspp-paw/s4c-oracles-2026-12-08/` (inputs, tools, `summary.json`, QE output excerpts, sha256 of binaries and UPF files; no UPF committed).

- Systems: displaced Si, MgO, GaN and Fe (collinear, Fermi-Dirac), each with GBRV USPP and PSlibrary 1.0.0 PAW (PBE), unstrained (`d`) and strained by a fixed symmetric strain (`ds`): 16 runs per code.
- Identical conditions: cell, positions, UPF files, ecutwfc and ecutrho, QE's own dense and smooth FFT grids, bands, smearing, full k mesh with symmetry off (QE `nosym`, `noinv`), starting magnetization; QE `conv_thr` 1e-12 Ry, BAANDI standard threshold 1e-11 Ha with fixed-point verification. The Fe runs reach the same ferromagnetic state (moments within 7.2e-5 mu_B).
- Units and sign checked before the comparison: QE printed Ry/Bohr / 2 equals the XML Ha/Bohr to 2.5e-9; a central difference of QE's own energy confirms F_QE = -dE/dR.

| Gate | Result |
| --- | --- |
| QE 7.6 forces, 16 runs (gate 1e-4 Ha/Bohr) | 16/16 pass. max abs(F_B - F_QE) 1.0e-7 to 2.3e-5 Ha/Bohr; the largest (PAW Fe) is BAANDI's egg-box net force |
| Same, BAANDI mean force removed (information) | at most 1.1e-6 Ha/Bohr (PAW Fe 4.6e-7) |
| ABINIT 10.8.3 (dev08) | not usable: it rejects GBRV USPP (UPF v1) and PSL PAW (UPF v2) at the pseudopotential read; no number |

- Net force: QE's forces sum to zero to 1e-18 in every run, so QE removes the net force. BAANDI reports the raw analytic forces, whose sum is the egg-box translation dependence of the discrete energy (S4a, owner decision 2026-12-07 option A). Removing BAANDI's mean force accounts for the whole PAW Fe difference (2.3e-5 to 4.6e-7).
- The PBE PAW total energies differ by the known QE one-centre offset (+5.7e-4 to +3.4e-3 Ha per cell, the same at both geometries to 1e-6 Ha); it does not show in the forces at this resolution.
