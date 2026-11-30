# DFT-CES(2) 3D grid coupling and subtractive QM/MLIP

UPFs: `O.upf` and `H.upf` from [PseudoDojo](https://www.pseudo-dojo.org/), NC-SR v0.4 PBE **standard**, UPF format ([archive](https://www.pseudo-dojo.org/pseudos/nc-sr-04_pbe_standard_upf.tgz)). Extract outside the repository and place both files directly in `PSEUDO_DIR`; retain their license and attribution.

From the repository root, first [build and set PSEUDO_DIR](../README.md#setup).
No UPF or generated output belongs in this directory.

```sh
python3 examples/prepare.py 19-dft-ces-and-qmmlip
input=target/tmp/examples/19-dft-ces-and-qmmlip/input.toml
target/release/baandi validate "$input"
# 1) Standalone zero-mean electrostatic_potential.cube export (for DFT-CES MD):
target/release/baandi run "$input" --output-dir results/19-dft-ces-phi
# 2) Full DFT-CES(2) 3D-grid embedding (rho_mm.cube + v_pauli.cube) + SubtractiveQMMM demo:
PYTHONPATH=python python3 examples/19-dft-ces-and-qmmlip/run_ces_and_qmmlip.py \
  "$input" --baandi target/release/baandi --work-dir results/19-dft-ces-driver
```

`input.toml` demonstrates exporting the zero-mean QM electrostatic potential $\phi_{\mathrm{QM}}(\mathbf{r})$ (excluding $V_{\mathrm{xc}}$, [ADR 0064](../../docs/decisions/0064-qmmm-dft-ces-and-subtractive-embedding-seam.md)) in BAANDI's strict Bohr Gaussian `.cube` format. The companion script `run_ces_and_qmmlip.py` uses `python/baandi/qmmm.py` to:

1. Generate smooth periodic `rho_mm.cube` and `v_pauli.cube` grids matching `fft_grid = [72, 72, 72]`, invoke BAANDI via `BaandiCliCesQmRunner`, and read back `electrostatic_potential.cube` and the DFT-CES(2) energy ledger (`el_mm_ha`, `ion_mm_ha`, `pauli_ha`).
2. Demonstrate `SubtractiveQMMM` with PBC-aware core unwrapping and affine link-atom force projection conserving linear and angular momentum (`LinkAtom`, `project_subtractive_forces`).

Laptop runtime budget: **2–10 minutes**, release build, after compilation.
This is an unmeasured planning estimate, dependent on hardware, UPF and convergence.
**Validate-only in debug tests**; no SCF or optimizer is run by the example test.
