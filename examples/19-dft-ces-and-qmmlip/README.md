# Native Rust DFT-CES2 (`baandi ces`) and optional Python QM/MLIP

UPFs: `O.upf` and `H.upf` from [PseudoDojo](https://www.pseudo-dojo.org/), NC-SR v0.4 PBE **standard**, UPF format ([archive](https://www.pseudo-dojo.org/pseudos/nc-sr-04_pbe_standard_upf.tgz)). Extract outside the repository and place both files directly in `PSEUDO_DIR`; retain their license and attribution.

From the repository root, first [build and set PSEUDO_DIR](../README.md#setup).
No UPF or generated output belongs in this directory.

## 1. Native Rust DFT-CES2 (`baandi ces`, recommended — no Python wrapper needed)

Prepare the pinned, SHA-256-verified upstream `liblammps` shared library once (`baandi ces` never downloads or compiles libraries during calculation), then run `baandi ces` directly on `input.toml`:

```sh
# One-time setup of pinned upstream liblammps into the BAANDI managed cache:
target/release/baandi setup lammps

# Prepare input.toml (copies water_tip4p.in and water_tip4p.data next to it):
python3 examples/prepare.py 19-dft-ces-and-qmmlip
input=target/tmp/examples/19-dft-ces-and-qmmlip/input.toml
target/release/baandi validate "$input"

# Run full self-consistent Rust DFT-CES2 (in-memory QM<->MM grids, fresh LAMMPS session per iter):
target/release/baandi ces "$input" --output-dir results/19-dft-ces
```

`input.toml` uses the compact `[structure]` syntax (`lattice`, `coordinates`, `atoms = '''...'''`) together with `[md.lammps]` (`water_tip4p.in` + `water_tip4p.data`, `working_dir = "script_dir"` so `read_data water_tip4p.data` resolves next to the script while `--output-dir` stays relative to your invocation directory, TIP4P/2005 virtual M-site forces) and `[ces]` (`mode = "dft-ces2"`, 2nd-order induction, Pauli repulsion, and Becke–Johnson damped `C6` dispersion, [ADR 0068](../../docs/decisions/0068-rust-dft-ces-and-lammps-library-loading.md)). QM↔MM grids (`phi_QM`, `n_QM`, `<rho_MM>`, `V_Pauli`) are exchanged directly in memory while Gaussian `.cube` files are still written for verification and visualization.

## 2. Optional Python Workflow (`SubtractiveQMMM` & Custom External Drivers)

You can also export standalone zero-mean `electrostatic_potential.cube` via `baandi run`, or drive BAANDI from Python (`python/baandi/qmmm.py`) for `SubtractiveQMMM` link-atom projection and custom scripts ([ADR 0064](../../docs/decisions/0064-qmmm-dft-ces-and-subtractive-embedding-seam.md)):

```sh
# Standalone zero-mean electrostatic_potential.cube export:
target/release/baandi run "$input" --output-dir results/19-dft-ces-phi

# Optional Python SubtractiveQMMM + manual 3D-grid demo:
PYTHONPATH=python python3 examples/19-dft-ces-and-qmmlip/run_ces_and_qmmlip.py \
  "$input" --baandi target/release/baandi --work-dir results/19-dft-ces-driver
```

Laptop runtime budget: **2–10 minutes**, release build, after compilation.
This is an unmeasured planning estimate, dependent on hardware, UPF and convergence.
**Validate-only in debug tests**; no SCF or optimizer is run by the example test.
