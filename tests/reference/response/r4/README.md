# R4 oracle protocol: atomic projection (R4a) and Wannier90 subspace (R4b)

Reference plan: `docs/roadmap/rpa-crpa-plan.md` Section 4 (R4) and ADR 0059 (R4a).
No pseudopotentials are stored in this repository. External oracle runs execute on
`dev08` at identical conditions (cell, UPF file, cutoff, FFT grid, k mesh, band
window and orbital selectors).

## R4a: Atomic-orbital projection with Loewdin orthonormalization

### Cases (generality set, plan Section 4)
1. **SrVO3 (cubic perovskite, V $t_{2g}$ isolated manifold; metal, Fermi-Dirac ground state, window relative to the Fermi level since R4A-PROJECTORS)**: `species = "V"`, `orbitals = ["t2g"]`, `k_mesh = [4, 4, 4]` and `[6, 6, 6]`.
2. **Si (diamond, $sp^3$ entangled manifold)**: `species = "Si"`, `orbitals = ["sp3"]`, `window_ha` spanning valence + lower conduction bands, `k_mesh = [4, 4, 4]`.
3. **Diamond C ($sp^3$)**: `species = "C"`, `orbitals = ["sp3"]`, `k_mesh = [4, 4, 4]`.
4. **Wurtzite AlN (hexagonal, N $p$ / Al $s,p$)**: non-cubic WS degeneracy and anisotropic hoppings.

### Oracle comparison (QE `projwfc.x` 7.6 on dev08)
1. Run `pw.x` SCF and NSCF on the identical Gamma-centered full k-mesh (`nosym = .true.`, `noinv = .true.`).
2. Run `projwfc.x` on the same prefix to obtain Loewdin-orthonormalized orbital populations and spilling parameter.
3. Run `baandi subspace <case>.toml` with the same UPF, cutoff, k-mesh and orbital selection.

### Acceptance gates (plan Section 4)
- Orthonormality defect `max |U^H U - I| <= 1e-12` at every k-point (internal).
- Real-space hopping Hermiticity `max |H_ij(R) - H_ji^*(-R)| <= 1e-12` Ha (internal).
- Isolated-manifold eigenvalue recovery on every mesh k-point `<= 1e-12` Ha (internal).
- Projected orbital populations versus QE `projwfc.x` within `1e-3` electrons.
- Real-space hoppings `subspace_hr.dat` vs Wannier90 (with `num_iter = 0`, projection-only) within `1 meV`.

## R4b: Wannier90 export (`.win/.eig/.amn/.mmn`) and gauge import (`_u.mat`/`_u_dis.mat`)

### Oracle comparison (QE `pw2wannier90.x` + Wannier90 3.x on dev08)
1. Run `baandi wannier-export <case>.toml --seedname <seed>` to generate `<seed>.win`, `<seed>.eig`, `<seed>.amn`, `<seed>.mmn`.
2. Run `wannier90.x -pp <seed>` to generate `<seed>.nnkp`, then re-run `baandi wannier-export <case>.toml --seedname <seed> --nnkp <seed>.nnkp` so the neighbor table matches Wannier90 verbatim.
3. Run `wannier90.x <seed>` on BAANDI's files and separately on QE `pw2wannier90.x` exports at identical cell, UPF, cutoff, k-mesh and band window.
4. Import BAANDI's resulting `<seed>_u.mat` (+ `<seed>_u_dis.mat`) via `baandi subspace` (`[subspace] method = "wannier90"`) and verify `subspace_hr.dat` and spreads against Wannier90's `<seed>_hr.dat` and `<seed>.wout`.

### Acceptance gates (plan Section 4)
- `.amn`/`.mmn` elementwise `|M|` agreement vs QE `pw2wannier90.x` within `1e-5` (after band-phase alignment).
- Final Wannier90 spreads within `1 %`.
- `hr.dat` hoppings and Wannier-interpolated bands within `1 meV`.

## Status
- **2026-11-28 (R4a)**: Numerical core (`dft_response::subspace`), engine driver (`dft_engine::response::subspace`), CLI (`baandi subspace`, `[task] type = "subspace"`) and synthetic/analytic gates implemented and verified on dev08 (`b0967e88`, 136 binaries, 1118 passed, mpi+mkl PASS).
- **2026-11-28 (R4b)**: Numerical core (`dft_response::wannier`), engine driver (`dft_engine::response::wannier`), CLI (`baandi wannier-export`, `[task] type = "wannier-export"`, `[subspace] method = "wannier90"`) implemented and verified. External `dev08` runs against QE `projwfc.x` / `pw2wannier90.x` and Wannier90 3.x pending.

## R4A-PROJECTORS slice 1 (2026-11-29)

Implemented on top of R4a/R4b (ADR 0059 amendment A1-A7, ADR 0060 amendment):
typed handoff `CorrelatedSubspace`, Marzari-Vanderbilt spreads and centers of
the Loewdin functions, Fermi-Dirac windows (`reference_kind = "fermi"`),
collinear spin channels, the gauge-import consistency check, real-space
functions (`dft_response::wfgrid`, opt-in XSF) and gauge-invariance oracles.

Internal gates measured locally (Mac, synthetic fixtures; not reference evidence):

| Gate | Pre-registered | Measured |
| --- | --- | --- |
| Loewdin orthonormality (handoff) | 1e-12 | 1.0e-14 (Si 2x2x2 sp3, pz-vbc), below 1e-13 synthetic |
| weight sum rule | 1e-12 | 2.2e-14 (Si), 1e-15 synthetic |
| BvK supercell norm, `M^0(G=0) = I` | 1e-10 | 4e-15 to 1.4e-14 |
| Loewdin covariance (phases, degenerate rotations): `w(r)`, `H(R)`, spreads, `p_mk` | 1e-10 | 1e-16 to 2e-14 |
| `Omega_I`, `p_mk` under `U -> U Q` | 1e-12 | 1.9e-14 Bohr^2, 1.4e-15 |
| on-mesh interpolation, isolated window | 1e-12 Ha | below 4e-15 Ha |
| equal spin channels (gauges, weights, populations) | 1e-14 | 0 |
| metal fixture: Loewdin populations = window electrons | 1e-10 | below 1e-14 |
| gauge import, same solve (in memory / via 12-decimal `.amn`) | 1e-10 relative | 0 / 1.5e-12; rotated pair, changed phase, Davidson vs dense reject |
| rank counts 1/2/3 | np=1 bit-identical, others 1e-12 | bit-identical, 0, 0 |
| insulator output before/after (Si, CLI) | bit for bit | `subspace_hr.dat`, `subspace_bands.csv` byte-identical; fingerprint, populations, weights, on-site H, per-k records identical |

Off-mesh interpolation error on an analytic band: 9.7e-3, 9.2e-4, 5.3e-5 Ha
for meshes 2^3, 4^3, 6^3 (`subspace_gauge` test, recorded). The R4a test-set
convergence on real materials is part of the dev08 runs below.

### Pending dev08 oracle runs (scope item 8; protocol above, gates unchanged)
- QE 7.6 `projwfc.x` Loewdin populations (1e-3 e) for SrVO3 t2g (Fermi-Dirac),
  Si sp3, diamond C sp3, wurtzite AlN.
- Wannier90 3.x on BAANDI exports versus on QE `pw2wannier90.x` exports:
  `.amn/.mmn` |M| (1e-5), final spreads (1 %), `hr.dat` and interpolated bands
  in the frozen window (1 meV).
- Note: the CLI subspace command still rejects Fermi-Dirac inputs at the
  shared `Context` guard (`crates/dft-cli/src/bands.rs`, outside the ticket);
  the SrVO3 run needs that guard opened for `subspace` first (engine path
  implemented and tested).
- Not run on the Mac (policy: QE and Wannier90 run only on dev08). Status: pending.
