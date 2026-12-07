Written by: claude-dev08 (Claude Code, dev08 runner)

# USPP and PAW vs QE 7.6 with QE's conventions (dev08, 2026-12-02)

The S2d (`../s2d-2026-12-01`) and S3 (`../s3-paw-2026-12-01`) comparisons kept two BAANDI defaults that differ from QE. These are the same runs with QE's conventions, i.e. three lines added to every input:

```toml
[xc]
pw92_prefactor = 'original'        # ADR 0036; only for unpolarized PBE, so not set for Fe
[pseudo]
local_mesh = 'qe_like'             # ADR 0037
radial_even_rule = 'simpson_quadratic_end'
```

Everything else is identical to the earlier inputs. Every QE number comes from `../qe76-2026-12-01`. No UPF is committed.

## Programs

- **USPP:** main `63d53caf` (release mpi,mkl).
- **q_ij A/B:** `orch/uspp-qij-diag` `e98f46ea`, with and without `BAANDI_USPP_QIJ_SOURCE=stored`.
- **PAW:** #144 head `f860b1c9`, whose PAW results are bit-identical to #136 `4763e007` / `9a81a7a1`. A control run of the unchanged #137 Si Γ input (`paw_control`) reproduces the 4763e007 energy and density.bin bits.
- **Command:** `mpirun -np 8 --map-by pe-list=<8 cores>:ordered --bind-to core baandi run input.toml`, one thread per rank. The binary sha256 of each run is in `summary.json`.

## USPP (GBRV), ΔE = BAANDI − QE (Ha/atom)

| case | Γ | k mesh |
|---|---|---|
| Si | −9.2e−9 | −7.6e−9 |
| Si, ecutrho = 4 ecutwfc | −1.1e−9 | +5.3e−10 |
| Si skewed | −9.5e−9 | −7.9e−9 |
| MgO | −6.0e−9 | −5.9e−9 |
| GaN | −2.7e−8 | −2.7e−8 |
| Al (FD) | rejected at nbnd 6; −5.2e−8 with 10 bands | −1.0e−10 |
| Cu (FD) | +1.26e−7 | +1.40e−7 |
| Si(001) slab (FD) | rejected at nbnd 24; −1.32e−6 with 32 bands | −1.61e−6 |

- With QE's conventions, every bulk case agrees with QE within 1.4e−7 Ha/atom. Under the BAANDI defaults (S2d) the offsets were up to 5.3e−6 Ha/atom (GaN 3.5e−6, Cu 5.3e−6).
- The aligned occupied eigenvalues agree within 7.6e−7 Ha (bulk).
- The Si slab stays at −1.3 to −1.6e−6 Ha/atom (vacuum; under separate investigation).
- Al Γ and slab Γ at QE's band count are rejected by the FD empty-state coverage check, as before.

## q_ij source (Cu Γ, MgO Γ, with QE conventions)

| run | ΔE (Ha/atom) |
|---|---|
| Cu Γ, default (integral of Q_ij) | +1.26e−7 (bit-identical to main) |
| Cu Γ, `BAANDI_USPP_QIJ_SOURCE=stored` | −3.75e−6 |
| MgO Γ, default | −6.0e−9 (bit-identical to main) |
| MgO Γ, `stored` | −4.1e−7 |

The default q_ij (integral) is the one that matches QE.

## PAW (PSlibrary 1.0.0, PBE), with QE conventions

| case | ΔE (Ha/atom) | change vs BAANDI defaults (Ha/atom) | eigenvalues (Ha) |
|---|---|---|---|
| Si Γ | +6.392e−4 | −8.9e−7 | 8.5e−7 |
| Si k 4³ | +6.420e−4 | −8.7e−7 | 1.6e−6 |
| MgO Γ | +2.799e−4 | −1.8e−6 | 6.5e−6 |
| MgO k 4³ | +2.816e−4 | −1.7e−6 | 6.4e−6 |
| Fe Γ (radial lines only) | ΔF +1.2176e−3 | 0 (bit-identical F) | moment 3.9999988230 μB (QE 3.9999988241) |
| Fe k 8³ (radial lines only) | ΔF +1.1969e−3 | 0 (bit-identical F) | moment 2.1163809 μB (QE 2.1165043) |

The two conventions move the PAW totals by at most 1.8e−6 Ha/atom, so the 1e−3 PBE one-centre offset (ADR 0067) is unaffected. For Fe, the radial-mesh lines leave the free energy unchanged to the last bit.

## Si(001) slab: negative density in the vacuum (`slab_vacuum` in `summary.json`)

**QE.** QE prints `negative rho` on every SCF iteration of both GBRV slab runs. The last values are 4.634e−4 (Γ, 23 lines) and 5.684e−4 (k 4×4×1, 21 lines).

**Norm-conserving control slab.** Same cell and positions as the USPP slab, PseudoDojo `Si.upf` (sha256 `39822757…c45282`), 40 / 160 Ry, grid 30 × 30 × 180, 24 bands, FD 0.01 Ry, full unshifted 4 × 4 × 1 mesh, `conv_thr` 1e−12, β 0.3.
- QE 7.6 prints `negative rho` only before iterations 0 to 5 (last 2.2e−7); the converged density is positive.
- QE: 20 iterations, F = −67.40243471 Ry.
- BAANDI on main 63d53caf with the QE conventions: 19 iterations, F = −33.701218462586 Ha. That is **−1.4e−7 Ha/atom** against QE.

**GBRV slabs on `orch/uspp-qij-diag` 50e061d4, QE conventions.**

| case | default | `BAANDI_XC_NEGATIVE=abs` |
|---|---|---|
| k 4×4×1 | −1.605e−6 Ha/atom | **−2.0e−7** Ha/atom; eigenvalues 4.0e−7 Ha; ΔE_F 7.9e−7 Ha |
| Γ, 32 bands | −1.322e−6 | **−1.7e−7**; eigenvalues 2.0e−7; ΔE_F 1.1e−6 |

The default runs on 50e061d4 are bit-identical to main.

The slab residual therefore comes from the treatment of XC where the augmented USPP density is negative in the vacuum. BAANDI screens XC for n ≤ 1e−10 (ADR 0046), while QE evaluates it at |n|.

## README result supported

This record supports the README Physics row "Nonlinear core correction and PseudoDojo NC file support" (its "ultrasoft and PAW unavailable" and "comparison with QE pending" parts). The README itself is not changed.
