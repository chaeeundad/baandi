# T2 — p-type rocksalt MgO at the O 2p valence edge

This experimental path consumes an existing ADR 0059 Wannier Hamiltonian.
It runs no new SCF or NSCF. The default `tricubic_hermite` and diagnostic
`direct` paths retain their `DegenerateStates` and band-crossing guards.
There is no automatic retry with a different quadrature.

## Reproduce the qualified input

Use the 80 Ry rocksalt input from the [pinned validation bundle](https://github.com/chaeeundad/baandi/pull/239#issuecomment-7683816153).
Set the two local UPF paths in `baandi/default_reject_input.toml` and replace
its entire transport table with the following. Decompress
`baandi/k14/subspace_hr.dat.gz` next to its original `subspace.json` first.
The path below is relative to the TOML in the bundle's `baandi` directory.

```toml
[transport]
quadrature = "wannier_subspace"
hr = "k14/subspace_hr.dat"
k_mesh = [120, 120, 120]
temperatures_k = [300.0]
mu_reference = "vbm"
mu_ev = [0.05, -0.15]
```

Run `baandi --no-progress transport input.toml --output-dir t2-out`.
Both offsets or a single listed offset are allowed. Subgrid, band export,
NSCF controls, threshold overrides, a shifted integration grid and a
different reference are rejected. Use the run ID in
`transport_run_status.json` to match `transport.json`, `results.json` and
`transport.csv`. The T2 JSON carries the subspace source hashes, raw
atomic-unit moments and SI tensors. No relaxation time is assumed.

## Qualification boundary

The original subspace format lacks a binding between H(R), the VBM and
independent checks on excluded bands and hopping range. Until such a
certificate exists, the CLI checks SHA-256 for the exact qualified export
pair before parsing. Reformatting the files invalidates that binding.
The digests identify inputs only. No reference tensor enters the solver.

- Nonmagnetic NC PBE MgO, primitive cell with conventional edge 4.212 Å,
  shifted 6³ SCF, 80 Ry. The Mg and O UPF digests must match the export.
- The [80 Ry amendment](https://github.com/chaeeundad/baandi/pull/239#issuecomment-7663410690)
  applies to p-type MgO. The 40 Ry n-type T1 studies remain separate.
- The 14³ H(R) uses bands 6–8 (one-based), a Löwdin projection onto
  oxygen p orbitals and the unrounded VBM in the source metadata.
  The [18³ hold-out](https://github.com/chaeeundad/baandi/pull/239#issuecomment-7679819533)
  had a worst error of 0.152 meV against the 1 meV gate. The 10³ fit
  missed it. The [grid study](https://github.com/chaeeundad/baandi/pull/239#issuecomment-7672806608)
  and the independent 40³ QE reference concern different meshes.
- The engine checks the WS images and multiplicities, Γ triplet, energy
  reference and conduction-band headroom. Callers of the lower-level
  engine must independently establish the provenance and isolation of
  their input. The code cannot infer omitted valence bands from H(R).

## Numerical path

The response implementation adapts the lab kernel from the private
archive identified above. For each independent matrix element, an
unscaled inverse FFT sums H(R)/g(R) with positive phase. For its Cartesian
derivative, multiply by i(A R) **before** folding the integer images onto
the grid. The interpolation grid is always Γ-centered. The pointwise
Fourier sum supplies a separate gradient check.

At each point diagonalize the full matrix and form chained clusters at
the existing 1e-5 Ha adjacent-gap tolerance. The cluster energy is the
mean. Each projected velocity block contributes through the real trace
of its product with the other Cartesian blocks. The 20 kBT window,
spin factor two and 1e-12 singular cutoff are unchanged. The Lean
identities establish the basis invariance of these traces. They do not
bound interpolation errors or the effect of treating split levels as a
single cluster.

For an authorized real-data check set `BAANDI_T2_MGO_INPUT` to the
two-offset TOML and `BAANDI_T2_QE40` to the independently verified
`gate4-40.json`. Run
`cargo test --release -p dft-cli --test transport_t2 -- --ignored`.
The test compares each diagonal component against the QE 7.6 /
BoltzTraP2 26.11.5 trace mean at the same offset from its own VBM.
The limits are 3% for σ/τ and κₑ/τ, and 2 µV/K for S.
The public repository contains neither the private fixture nor UPFs.
