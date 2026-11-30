# Grand-canonical DFT at fixed electrode potential (O2 in LPB water)

UPF: `O.upf` from [PseudoDojo](https://www.pseudo-dojo.org/), NC-SR v0.4 PBE **standard**, UPF format ([archive](https://www.pseudo-dojo.org/pseudos/nc-sr-04_pbe_standard_upf.tgz)). Extract outside the repository and place this file directly in `PSEUDO_DIR`; retain its license and attribution.

From the repository root, first [build and set PSEUDO_DIR](../README.md#setup).
No UPF or generated output belongs in this directory.

```sh
python3 examples/prepare.py 17-grand-canonical-dft
input=target/tmp/examples/17-grand-canonical-dft/input.toml
target/release/baandi validate "$input"
target/release/baandi run "$input" --output-dir results/17-grand-canonical-dft
```

This workflow runs fixed-potential grand-canonical DFT ([ADR 0062](../../docs/decisions/0062-grand-canonical-dft-seam.md)) for an $\text{O}_2$ molecule in linearized Poisson–Boltzmann water by setting `occupations.chemical_potential_ha = -0.1853` (cathodic polarization relative to the bulk electrolyte potential $\Phi_{\mathrm{bulk}} = 0$, matching the Gate 4 electrochemical benchmark in [gate4-gcdft-report.md](../../docs/research/extensible-dft/gate4-gcdft-report.md)) together with Fermi–Dirac smearing and `solvation.kappa_inv_bohr = 0.15` supplying the exact counter-charge neutralizing the variable electron number $N_e(\mu)$. Inspect `thermodynamics` (`electron_count`, `net_charge`, `grand_potential_ha`, `chemical_potential_ha`) and the grand-potential Hellmann–Feynman forces $-\nabla_I \Omega$ in `results.json`.

Laptop runtime budget: **5–15 minutes**, release build, after compilation.
This is an unmeasured planning estimate, dependent on hardware, UPF and convergence.
**Validate-only in debug tests**; no SCF or optimizer is run by the example test.
