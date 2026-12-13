# Example 20: Shared TOML Workflow (`SCF -> Bands` and `DOS`)

This tutorial demonstrates BAANDI's shared typed multi-stage TOML workflow (`[task] type = "workflow"`, `[workflow]`) and the positional `baandi FILE.toml` alias.

## What this workflow does

1. Computes **one** certified ground-state SCF (`scf`) on the primitive Si cell and stores an immutable content-addressed artifact under `results/20-workflow-bands-dos/.workflow-cache/<scf_id>/`.
2. Reuses that exact certified SCF state for both `bands` and `dos`, and across both explicit named samples (`sigma_010` and `sigma_020`) because both samples share identical SCF physics.
3. Writes distinct outputs under:
   - `results/20-workflow-bands-dos/workflow_plan.json`
   - `results/20-workflow-bands-dos/workflow_result.json`
   - `results/20-workflow-bands-dos/samples/sigma_010/stages/{scf,bands,dos}/`
   - `results/20-workflow-bands-dos/samples/sigma_020/stages/{scf,bands,dos}/`

## Commands

Prepare the input with your local `Si.pz-vbc.UPF` outside the repository:

```sh
export PSEUDO_DIR=/absolute/path/outside/repository/pseudo
python3 examples/prepare.py 20-workflow-bands-dos
input=target/tmp/examples/20-workflow-bands-dos/input.toml

# Zero-compute preflight and normalized plan inspection:
target/release/baandi validate "$input" --json
target/release/baandi workflow "$input" --plan-only --json

# Run via the positional TOML alias (identical to `baandi -i "$input"` and `baandi workflow "$input"`):
target/release/baandi "$input"
```

You can also run the same `SCF -> Bands + DOS` plan directly from a plain input (such as [example 04](../04-bands-dos/input.toml), which has `[bands]` and `[dos]` but no `[workflow]` table) via explicit CLI flags:

```sh
target/release/baandi workflow target/tmp/examples/04-bands-dos/input.toml \
  --stages scf,bands,dos --output-dir results/04-workflow
```

## Scope & limits (Workflow v1)

- Qualified for single-rank, fixed-occupation, nonmagnetic pure plane-wave reference SCF → `bands` and `dos`.
- Multi-rank MPI, `[hubbard]`, collinear spin, Fermi–Dirac smearing, `[embedding]`, `[solvation]`, and `[mixed_basis]` fail closed in preflight.
- See [shared TOML workflows](../../docs/architecture/shared-toml-workflows.md) for deterministic IDs, cache invalidation rules, and the stage adapter contract.
