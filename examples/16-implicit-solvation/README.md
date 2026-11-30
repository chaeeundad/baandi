# H2O in implicit water (generalized Poisson / VASPsol)

UPFs: `O.upf` and `H.upf` from [PseudoDojo](https://www.pseudo-dojo.org/), NC-SR v0.4 PBE **standard**, UPF format ([archive](https://www.pseudo-dojo.org/pseudos/nc-sr-04_pbe_standard_upf.tgz)). Extract outside the repository and place both files directly in `PSEUDO_DIR`; retain their license and attribution.

From the repository root, first [build and set PSEUDO_DIR](../README.md#setup).
No UPF or generated output belongs in this directory.

```sh
python3 examples/prepare.py 16-implicit-solvation
input=target/tmp/examples/16-implicit-solvation/input.toml
target/release/baandi validate "$input"
target/release/baandi run "$input" --output-dir results/16-implicit-solvation
```

This workflow enables self-consistent continuum implicit solvation ([ADR 0061](../../docs/decisions/0061-typed-electrostatics-and-solvation-seam.md)) with the VASPsol smooth dielectric cavity (`model = "vaspsol"`, `epsilon_bulk = 78.4`) and direct preconditioned conjugate-gradient generalized Poisson solver. To enable linearized Poisson–Boltzmann ionic screening, add `kappa_inv_bohr = 0.05` (or another inverse Debye length in Bohr⁻¹); to switch to the SCCS cavity, set `model = "sccs"`. Inspect `energies.solvation` and `forces.per_term.solvation` in `results.json`.

Laptop runtime budget: **1–10 minutes**, release build, after compilation.
This is an unmeasured planning estimate, dependent on hardware, UPF and convergence.
**Validate-only in debug tests**; no SCF or optimizer is run by the example test.
