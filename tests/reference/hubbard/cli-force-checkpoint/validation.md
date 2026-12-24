# Draft #208: guarded NC pure-PW force checkpoint

Written by: Codex (OpenAI Codex, implementer and local verifier).
Owner: Codex for pure-PW forces; Minho coordinates MD/phonon integration.

The public `baandi run` route now returns verified serial NC pure-PW DFT+U
forces, including the optional Hubbard term. Atomic and full-AO ortho-atomic
projectors include response from neighbors without U. U=0 keeps inactive
arithmetic and omits the optional term. Stress/relax, non-NC, mixed basis,
symmetry, embedding/solvation, unverified, strict/oracle, multi-rank and
finite-temperature CLI Hubbard forces remain rejected. Finite-temperature
energy-only runs retain their prior behavior. This does not close #78.

## Reproduction

Use Rust from the repository pin. Supply independently obtained NC Zn/O UPFs
matching the SHA-256 pins in `evidence.json`; no UPFs or raw simulation data
are distributed. The fixture has Zn 3s/3p/3d/4s and O 2s/2p radial channels,
U=0/0.15 Ha on Zn 3d only, PBE/NLCC, 80 Ry, 64^3 grid, 16 bands,
fixed Nup=Ndown=13 and explicit k=(0.125,0.25,0.125), weight1.
It is a fixed zero-moment geometry, not magnetic-material/cutoff validation.

```sh
cargo build --locked -p dft-cli --bin baandi
cargo test --locked -p dft-cli --test hubbard --test hubbard_forces
cargo test --locked -p dft-physics --test hubbard_derivatives
cargo test --locked -p dft-engine --test hubbard_derivatives -- --include-ignored --skip real_nc_zno --nocapture --test-threads=1
python3 crates/dft-cli/tests/hubbard_force_fd.py --binary target/debug/baandi --upfs "$UPF_DIR" --output target/cli-fd-O
python3 crates/dft-cli/tests/hubbard_force_fd.py --binary target/debug/baandi --upfs "$UPF_DIR" --output target/cli-fd-Zn --atom 0 --active-only
python3 crates/dft-cli/tests/validate_force_schema.py
```

The Python driver launches a fresh process/output for each SCF (180 s bound,
120 maps), requires convergence and fixed-point verification and compares
returned total forces against cold-start total-energy central differences.
O xyz covers both U values; Zn xyz covers active U. Steps are0.01/0.005 Bohr;
cap1e-4 Ha/Bohr, error ratio<0.4 or both errors<1e-6, net force<1e-8,
and force change under threshold1e-17 ->1e-19 Ha <1e-4/3.
The ignored Rust CLI wrapper requires `DFTU208_NC_DIR` and a fresh
`DFTU208_CLI_OUTPUT`; normal CI does not download or run real-UPF tests.

## Evidence and failures

`evidence.json` contains derived numeric rows, hashes and limits, not raw
host logs, private paths, UPF data, wavefunctions or density grids.
85 reconverged CLI SCFs produced36 FD rows. At0.005 Bohr the active-U
max errors are4.065501e-7 (atomic) and4.000038e-7 (ortho) Ha/Bohr,
with second-order trends. Max net force7.565067e-9; tighter-SCF change
1.009855e-8 Ha/Bohr. U=0/off energies and forces are bit-identical.
Runtime source3701e524 and earlier FD binary provenance are distinguished
in the JSON. Publication keeps force production sources identical; only the
fixture location changes. Experimental strain code and uncompiled Lean
sources are excluded. No theorem or axiom-audit success is claimed.

Prior full local workspace gate:1541 passed,12 failed,290 ignored.
Ten process-inspection sandbox launcher failures pass in an unsandboxed15/15
rerun. Two remaining signatures match saved pristine-main beb16b0e results:
`single_entry::bare_entry_rejects_ambiguous_input_and_watches_a_running_job`
reports `reference NSCF: too many bands for a k basis` (expected5, actual4);
`fixed_sector_stall_records_and_channel_gaps` hits singular mixing at19,
condition4.2472096458702294e14 (expected3, actual4). Build/fmt/clippy and
production checks passed. These are not a green workspace gate.
Python discovery:248 tests,3 failures,1 skip. Two hardcoded-unit guard
failures match prior-main evidence. `test_real_binary_synthetic_scan_all`
fails at006-tolerance-1e-05 because the script emits removed
`scf.density_residual_tolerance`; no fresh main runtime reproduction is claimed.

Native MPI1/2 and same-UPF/projector/XC/U/kmesh QE7.6 comparisons remain
unexecuted: no local mpirun/mpicc/pw.x, no installation or HPC jobs.
An MPI force request currently rejects by design. Future QE comparison must
match radial normalization/full AO set and occupations, convert energy and
forces Ry -> Ha by0.5, and use U0.15 Ha=4.08170793689820 eV.
Stress/relax need independent real-material qualification and stay disabled.

## Read-only coordination with #209/#210

Inspected #209 head366c74db72e4a2dcc0b4bb2c43488cd339a387fa and
#210 head2fb952256749f99449cc9e08e24e5a8771b29bb3 (stacked on #209).
Shared file: `crates/dft-cli/src/config.rs`. Their additions govern
`md.bomd`/`phonon`, while this patch narrows the Hubbard force admission.
Their CLI drivers and shared ionic evaluator explicitly reject Hubbard;
this update does not admit it to MD or phonons. Their branches do not edit
`run.rs`, `forces.rs` or the forces-available schema. No branch was modified.
The added public `ForceResult.hubbard` field requires downstream literal
constructors to set None; reviewed MD/phonon drivers use delivered values.
Keep their fail-closed guards when resolving future shared-file edits.

Virtual `git merge-tree --write-tree` checks at publication source50119ea8
against mainbeb16b0e, #209366c74db and #2102fb95225 all exit0, without
applying a merge. Exact tree hashes are in the evidence JSON. This checks
text integration only; combined MD/phonon runtime qualification remains separate.

Fresh publication-slice checks:22 targeted Rust tests pass (8 slow tests
ignored); explicit synthetic engine regression8/8 passes (2 real-UPF tests
filtered out); CLI/engine all-target clippy, formatting and17 force schema
fixtures pass. The existing85-run real-UPF numerical evidence is retained,
not rerun or relabeled as a new publication-commit sweep. Full prior workspace
and Python failures above remain disclosed; these targeted checks do not
replace the CI gate.
