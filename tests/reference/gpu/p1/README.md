# BAANDI GPU P1 Portable Acceptance Manifests

This directory contains portable, UPF-free manifests and input templates for
BAANDI GPU P1 (FP64 norm-conserving PBE complex SCF on NVIDIA H200), matching
Section 9 of the P1 design specification.

No raw UPF datasets, vendor SDKs, or large trace dumps are stored here.

## External Pseudopotentials Required (Real-UPF Cases 1–4)

Set `PSEUDO_DIR` to a local copy of PseudoDojo NC-SR v0.4 PBE standard
containing:

| Species | File | SHA-256 | Type | Functional | NLCC (`core_correction`) |
| --- | --- | --- | --- | --- | --- |
| Si | `Si.upf` | `39822757f53f36e3bf3bfb779356152a8d3f21199c7db9dd5a931e5d18c45282` | NC | PBE | `T` |
| Mg | `Mg.upf` | `15cdd9380687a47a1f4bc4ab5fe1f0c6d9c50891350fd8534c8f292b3ce0be14` | NC | PBE | `F` |
| O | `O.upf` | `2a543889f6522e2a1f94e2c2ff1477e61cb89f25c67b27c54940e8263ec6fb11` | NC | PBE | `T` |

## Frozen Cases (`manifest.json`)

1. `case1_si2_gamma_complex.toml`: Si2 diamond, 40 Ry, complex Gamma (`gamma_real = "off"`), `standard_threshold_ha = 1e-10` (strict `1e-10 Ha` gate) + separate `BAANDI_REFERENCE_STRICT=on` CPU oracle control.
2. `case1b_si2_gamma_complex_std.toml`: Si2 diamond, 40 Ry, complex Gamma, ordinary `standard_threshold_ha = 5e-9` (`5e-9 Ha` gate).
3. `case2_si2_k222_shifted.toml`: Si2 diamond, 40 Ry, `kgrid = [2, 2, 2]`, `kshift = [0.5, 0.5, 0.5]`, complex Bloch multi-k.
4. `case3_mgo_k222_nlcc.toml`: Rocksalt MgO (`a = 4.21 A`), 90 Ry, unshifted `2x2x2`, Mg (no-core) + O (real NLCC).
5. `case4_si8_disp_gamma_complex.toml`: Displaced Si8 supercell, 30 Ry, complex Gamma, larger FFT (`[36, 36, 36]`) and Davidson subspace (`20` bands), plus CPU post-SCF force/stress reference.

Synthetic edge cases (`syn_no_core_no_proj`, `syn_multi_proj_noncubic`,
`syn_rect_odd_even_grid`, `syn_tile_boundary`) are generated in temporary
directories by `crates/dft-cli/tests/gpu_peer.rs`.

## Verification Commands

- Comparator anti-fraud self-test (no GPU required):
  ```bash
  python3 -I scripts/gpu_peer.py self-test
  ```
- Compare a CPU peer output directory against a GPU peer output directory:
  ```bash
  python3 -I scripts/gpu_peer.py compare \
    --cpu-dir /path/to/cpu_out \
    --gpu-dir /path/to/gpu_out \
    --oracle-dir /path/to/oracle_out \
    --mode strict \
    --json-report /path/to/report.json \
    --markdown-report /path/to/report.md
  ```
- Non-GPU CI fail-closed negative tests:
  ```bash
  cargo test --offline --locked -p dft-cli --test gpu_peer
  ```
- H200 hardware acceptance tests (requires `--features cuda`, single H200):
  ```bash
  CUDA_VISIBLE_DEVICES=0 PSEUDO_DIR=/path/to/dojo \
    cargo test --offline --locked --release -p dft-cli --features cuda \
      --test gpu_peer -- --ignored --test-threads=1
  ```
