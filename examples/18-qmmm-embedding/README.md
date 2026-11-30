# Periodic electrostatic QM/MM embedding (H2O + TIP3P-like MM water)

UPFs: `O.upf` and `H.upf` from [PseudoDojo](https://www.pseudo-dojo.org/), NC-SR v0.4 PBE **standard**, UPF format ([archive](https://www.pseudo-dojo.org/pseudos/nc-sr-04_pbe_standard_upf.tgz)). Extract outside the repository and place both files directly in `PSEUDO_DIR`; retain their license and attribution.

From the repository root, first [build and set PSEUDO_DIR](../README.md#setup).
No UPF or generated output belongs in this directory.

```sh
python3 examples/prepare.py 18-qmmm-embedding
input=target/tmp/examples/18-qmmm-embedding/input.toml
target/release/baandi validate "$input"
target/release/baandi run "$input" --output-dir results/18-qmmm-embedding
```

This workflow embeds a quantum water molecule inside a charge-neutral periodic MM water dipole ([ADR 0064](../../docs/decisions/0064-qmmm-dft-ces-and-subtractive-embedding-seam.md)), exercising both Gaussian-smeared (`sigma_bohr = 0.5`, preventing electron spill-out) and point (`sigma_bohr = 0.0`) MM sites. BAANDI evaluates the exact periodic QM–MM Ewald cross-sum (excluding MM–MM self-energy so the MM engine owns it without double-counting), `G=0` smearing reconciliation, exact analytic QM ionic forces (`forces.values` and `forces.per_term.embedding`), and exact MM reaction forces (`forces.mm_forces`) satisfying global momentum conservation.

Laptop runtime budget: **1–10 minutes**, release build, after compilation.
This is an unmeasured planning estimate, dependent on hardware, UPF and convergence.
**Validate-only in debug tests**; no SCF or optimizer is run by the example test.
