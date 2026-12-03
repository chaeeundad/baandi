Written by: claude-dev08 (Claude Code, dev08 runner)

# KSLAB: `K_KEPT_SLABS` default-on A/B on dev08 (2026-11-30)

This tests whether `BAANDI_K_KEPT_SLABS` (GK17 / GF1; candidate K1 in the eigensolver study, PR #55)
should become the default.

**Decision: rejected, keep the default off.**
- The results are bit-identical in every system.
- Wall time changes by 0 to +5%: no speedup.
- Peak RSS per rank is 47-86% higher on the k-point systems.

## Setup

| item | value |
|---|---|
| commit | `231a434ff5c30be52fd45232ce8a12379ebc8f6d` (main) |
| build | `cargo build --release -p dft-cli --features mpi,mkl`, binary sha256 `ea854719d6467006b241e59bd80439c6247d76998e4a52b5768fedad2589e83a` |
| MPI | Open MPI 5.0.8, -np 8, pe-list 0-7 ordered, bind-to core, 1 thread/rank; socket 0 otherwise idle |
| arms | off = defaults; on = `BAANDI_K_KEPT_SLABS=on` (default slab budget) |
| protocol | one run per arm, plain run, profile off, energy-only noverify inputs (si64: its own reference input), VmHWM sampled every 0.5 s |

The inputs are the existing kprof/fdab energy-only verify-off inputs, plus the si64 reference input
as the control. Their sha256 values are in the JSON. The inputs are not committed because they carry
local UPF paths.

## Results

Wall is in seconds. Peak RSS is the maximum per rank, in GB (VmHWM). The energy is the total energy,
or the free energy F for the FD systems (Au, Hg). The energy bits and density are the same in both
arms, so each is shown once.

| system | k | wall off | wall on | on/off | RSS off | RSS on | on/off | energy hex | density sha256[:16] | identical |
|---|---|---|---|---|---|---|---|---|---|---|
| B12 | k 7^3 | 14.34 | 14.40 | 1.004 | 0.56 | 0.88 | 1.56 | `c041a4fd7276cd97` | `482d9d0e8bc9ac35` | yes |
| GeTe | k 8^3 | 8.25 | 8.24 | 1.000 | 0.34 | 0.64 | 1.86 | `c06845f887783fb6` | `6d7f2ed0f21fda2b` | yes |
| IrI3 | k 5x5x4 | 93.80 | 96.50 | 1.029 | 2.18 | 3.20 | 1.47 | `c0733fa32c37f899` | `9009d826d4743fd4` | yes |
| Au | k 11^3, FD | 7.66 | 8.04 | 1.050 | 0.43 | 0.76 | 1.76 | `c0628666fe3ca1d4` | `cbe35e1ccebf5630` | yes |
| Hg | k 6x6x7, FD | 43.24 | 44.60 | 1.032 | 1.33 | 2.38 | 1.79 | `c084d3da4ca0a1bd` | `11c69564198a6c70` | yes |
| si64 | Gamma control | 6.14 | 6.14 | 1.001 | 0.27 | 0.26 | 0.99 | `c06fac19f3315791` | `1c3fe5d2a510ff76` | yes |

si64 (Gamma, which uses the real solver, not the k path) is the control. It does not change, and it
matches the gen89 si64 identity bits.

Each arm ran once (dev protocol). The wall differences of 0-5% are within the single-run spread seen
in earlier dev08 A/Bs. The memory increase is systematic.

## Lesson

On dev08 (MKL FFT, MPI 8), keeping the psi(r) slabs saves no measurable time on these many-k and FD
cases. The Mac pure-build observation (EIG-5, GeTe engine time 8.5 -> 7.7 s) does not carry over.
The switch only costs memory.

Do not reopen this without new evidence that changes the premise, for example a build where the
both-way FFT of the kept update dominates.

## Files

- `kslab-ab-dev08-2026-11-30.json` has per-arm rc, wall, peak RSS per rank, energy, hex, density
  sha256, verification attempts and input sha256.
