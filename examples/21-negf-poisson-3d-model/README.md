# Example 21: Model-Only 3D Self-Consistent Poisson–NEGF (`negf-poisson-3d-model`)

This tutorial demonstrates BAANDI's **strictly model-only** 3D self-consistent open-boundary Poisson–NEGF CLI entry (`[task] type = "negf-poisson-3d-model"`, `[negf_poisson_3d_model]`).

> **Scope notice (`tight_binding_poisson_negf_3d_model`)**: This task solves an **orthonormal (`S = I`) tight-binding** two-terminal device coupled to a constant-permittivity 3D mixed-boundary Poisson grid in **Hartree atomic units (`Ha`, `Bohr`)**. It does **not** run plane-wave Kohn–Sham DFT, pseudopotentials, exchange–correlation `V_xc[n(r)]`, non-orthogonal overlap (`S != I`), spin-polarized transport, or multi-rank MPI.

## What this example solves

1. Loads the asymmetric 4-orbital two-terminal tight-binding junction from [`model.json`](model.json):
   - 4-orbital Hermitian device with unequal on-site energies `[-0.12, 0.08, -0.05, 0.16]` Ha and asymmetric hoppings (orbitals 1 and 2 have zero direct lead coupling, enabling interior bond-current divergence checks).
   - Distinct 2-channel semi-infinite left and right leads with asymmetric device couplings.
   - Localized interior-only external charge `rho_ext[1][2][2] = 0.015 e/Bohr^3` (strictly `0.0` on Dirichlet electrode planes `k = 0` and `k = 5`).
2. Builds four Löwdin-orthogonalized 3D Gaussian orbitals (`lowdin_gaussian_orbitals`) on a `4 × 4 × 6` orthorhombic grid (`8 × 8 × 12 Bohr`, periodic `(x, y)`, Dirichlet `z`, `relative_permittivity = 2.4`).
3. Evaluates two explicit named bias samples (`bias_pos_0p25` at `+0.25 Ha` and `bias_neg_0p25` at `-0.25 Ha`, both with `bias_split = 0.35`), sharing the zero-bias equilibrium reference density matrix `rho_ref` in memory across samples, and demonstrating non-odd asymmetric rectification (`I(+V) != -I(-V)`).

## Commands

No pseudopotentials (`PSEUDO_DIR`) or `examples/prepare.py` step are required. Run directly from the repository root:

```sh
input=examples/21-negf-poisson-3d-model/input.toml

# Zero-compute validation and normalized plan inspection (writes no files):
target/release/baandi validate "$input" --json
target/release/baandi negf-poisson-3d-model "$input" --plan-only --json

# Run via the positional TOML alias (identical to `baandi -i "$input"` and `baandi negf-poisson-3d-model "$input"`):
target/release/baandi "$input"

# Or override the output directory and enable persistent rho_ref disk cache reuse:
target/release/baandi negf-poisson-3d-model "$input" \
  --output-dir results/21-negf-poisson-3d-model --cache reuse
```

## Outputs and conservation checks

Outputs are written under `<output_dir>`:
- `plan.json`: normalized plan, SHA-256 of `model.json`, and deterministic `rho_ref_id`.
- `results.json`: run summary, immutable `model_tag = "tight_binding_poisson_negf_3d_model"`, `rho_ref` reuse/cache counters, and per-sample references.
- `samples/<name>/sample_result.json` (for `bias_pos_0p25` and `bias_neg_0p25`): Landauer–Büttiker current (`current_au`), SCF convergence residual, `projected_delta_h_ha`, `rho`, `reference_rho`, `u_el_ha`, `phi_ha_per_e`, discrete Poisson PDE/Gauss-law diagnostics (`charge_deposition_error_e`, `gauss_flux_balance_error`, `max_poisson_residual`), transmission reciprocity (`transmission_reciprocity_error_au`), and bias-window Meir–Wingreen / interior bond-current diagnostics (`signed_terminal_window_left_au`, `signed_terminal_window_right_au`, `signed_terminal_window_continuity_error_au`, `max_interior_bond_divergence_au`).

Note on `eta_ha` and bias-window diagnostics: the retarded Green's function uses a finite positive broadening `eta_ha` (here `1e-11 Ha`), which introduces an explicit `O(eta)` broadening leakage in `signed_terminal_window_continuity_error_au` and `max_interior_bond_divergence_au` for `two_terminal` models; signed terminal influxes are integrated over the finite bias window (`tail_multiplier * kT` around `[min(mu_L, mu_R), max(mu_L, mu_R)]`).

See [CLI documentation](../../docs/cli.md#model-only-3d-poisson-negf-negf_poisson_3d_model) and [capability scope](../../docs/reference/agent-capabilities.md) for the full key list and fail-closed rejections.
