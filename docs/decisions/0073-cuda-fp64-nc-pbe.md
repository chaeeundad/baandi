# ADR 0073: Optional FP64 CUDA Execution for Norm-Conserving PBE SCF (P1)

- **Date**: 2026-12-13
- **Status**: Proposed (Draft P1 implementation lane; hardware & paired peer validation in progress)
- **Pinned Base**: `main` `44e9f97717e54e0b7a0c99c6e4157e30cdfbf611`
- **Design Authority**: `BAANDI-GPU-DESIGN.md` (`SHA-256: 385fb80bfeebc08ad9d8d6acbab4613b82a6bbe3afd75658311cf074abdb1a6a`)
- **Supersedes (for this lane only)**: Earlier blanket GPU deferral in `AGENTS.md` (following 2026-12-13 owner direction authorizing the P1 opt-in FP64 NVIDIA H200 NC PBE SCF lane). Preserves ADRs 0001, 0004, 0019, 0041 (MPI), 0047 (reference driver), 0067 (USPP/PAW), and 0070–0072. Carries forward resident-resource principles from proposed ADR 0020 under a fresh ADR number.

## Context

BAANDI's default execution path is pure Rust CPU (`edition = 2024`, `rust-version = 1.99`, `unsafe_code = "deny"`). To deliver a verifiable first GPU vertical slice (P1) on NVIDIA H200 (`sm_90`) without compromising CPU defaults, non-GPU CI, driverless hosts, or license boundaries, we need a narrow, resident FP64 CUDA execution path integrated at the actual scalar complex reference SCF seam (`dft-cli/run.rs` → `dft-engine/refscf/{api,k_driver,k_map}.rs` → `dft-physics/distributed_complex.rs` + `gga/distributed.rs` → `dft-solvers/ref_davidson_complex.rs`).

## Decision

1. **Compile-time opt-in & zero-link runtime loading**:
   - Add optional Cargo feature `cuda` propagated `dft-cli → dft-engine → {dft-physics, dft-solvers, dft-numerics} → dft-cuda`. Default builds enable zero GPU features, never invoke `nvcc`, and link zero CUDA libraries.
   - Isolate all CUDA FFI in a private adapter crate `crates/dft-cuda` (`unsafe_code = "allow"`, `unsafe_op_in_unsafe_fn = "deny"`, `clippy::undocumented_unsafe_blocks = "deny"`), exposing only backend-neutral RAII types through `crates/dft-numerics/src/cuda_backend.rs`.
   - Use `libloading` (already in `Cargo.lock` v0.8.9; zero new external crates added) to lazily resolve versioned host libraries (`libcuda.so.1`, `libcublas.so.13`, `libcufft.so.12`) only when a CUDA session is explicitly requested. A `--features cuda` binary invoked with CPU or no backend executes normally on a driverless host.
   - Compile independently written FP64 CUDA kernels (`crates/dft-cuda/kernels/p1_kernels.cu`) ahead of time via `nvcc -cubin -arch=sm_90` during `--features cuda` builds, embedding the cubin and its SHA-256 manifest. No runtime JIT/online compilation or arbitrary plugin search.

2. **Explicit opt-in, strict P1 allowlist & zero silent fallback**:
   - Add `[performance] backend = "cpu" | "cuda"` (default `"cpu"`) and `gpu_device = <ordinal>` (optional, rejected when `backend = "cpu"`), mirrored in `dft_numerics::switches` with `env > input > default` precedence and strict error on unknown backend (never swallowed to default).
   - P1 allowlist: single process (MPI off), one visible H200 device, reference SCF (`BAANDI_REFERENCE_STRICT=off`), cold start, nonmagnetic NC UPF v2 PBE (with supported NLCC or none), fixed occupations, pure PW, single grid, `[symmetry] mode = "off"`, resolved complex Gamma (`[scf] gamma_real = "off"`) or complex k-mesh, standard Davidson (no RMM), normal screening, fixed-point verification on.
   - All other combinations (including non-CUDA builds requesting `backend = "cuda"`, hidden/missing GPUs, Gamma-real, strict oracle, spin/FD/Hubbard, USPP/PAW, mixed-basis, solvation/CES, MPI, ladder, restart, derivatives/relax/MD/phonon, workflows) fail closed before allocation or launch with typed errors and nonzero CLI exit. No silent CPU retry or fallback.

3. **Device-resident FP64 P1 execution & hybrid host seams**:
   - Execute complex Bloch `Hψ` (batched cuFFT Z2Z, local `V_eff`, kinetic `|k+G|²/2`, cuBLAS `Zgemm` KB nonlocal `β D βᴴ`), large-panel complex block Davidson (`V, HV, C, HC`, borders, rotations, residuals, diagonal preconditioning), band density accumulation, and spectral PBE gradients/Hartree/divergence on device in strict FP64 (no TF32, no fast-math, deterministic fixed-tree reductions), including verification maps.
   - Retain CPU control, Broyden/metric mixing, small `O(m²)` reduced Davidson Ritz solves, and the exact existing host pointwise `xcx`/PW92 XC implementation (single contiguous `(n, σ) ↔ (vrho, 2·vsigma)` batch per field evaluation; no handwritten replacement functional in P1).

4. **Licensing & distribution boundary**:
   - BAANDI is GPL-3.0-or-later with no linking exception. This P1 implementation is a **source-only, opt-in prototype** relying exclusively on host-provided NVIDIA driver/toolkit libraries loaded at runtime. No NVIDIA SDK headers, proprietary runtime binaries, wheels, or containers are bundled or distributed in git. Distribution terms remain subject to explicit license review before any packaged release.

## Verification Gates

- Adapter unit gates on H200: signed 3D FFT & Parseval `≤ 1e-12`, ZGEMM/Gram `≤ 1e-12`, normalized `H` column error `≤ 1e-10 Ha`, Hermiticity `≤ 1e-12`, orthogonality `≤ 1e-10`, OOM/poisoned-session/delayed-error/lifetime-fence tests, and driverless CPU regression.
- End-to-end paired CPU vs H200 GPU acceptance (`scripts/gpu_peer.py` + `crates/dft-cli/tests/gpu_peer.rs`): Si2 Γ-complex (`03-si-pbe` with `gamma_real = "off"` at both `1e-10` and `5e-9 Ha` + separate `strict_oracle` CPU control), shifted `2×2×2` Si2, rocksalt MgO `2×2×2` (real NLCC), displaced Si8 (including post-SCF force/stress parity on materialized states), proving real GPU kernel execution in both primary SCF and verification maps.
- Non-GPU CI parity on EC2/dev08: default and `--no-default-features` builds/tests/clippy/fmt unchanged.
