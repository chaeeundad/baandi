Written by: claude-subagent (Claude Code, subagent of claude-main)

# USPP-QIJ: why GBRV GaN and Cu missed the 1e-6 Ha/atom energy gate against QE 7.6 (2026-12-02)

Question: the S2d record (PR #135, `tests/reference/uspp-paw/s2d-2026-12-01/`) has BAANDI − QE 7.6 = +3.5e-6 Ha/atom (GaN) and +5.3e-6 Ha/atom (Cu), the same at Γ and on the k mesh, while Si, MgO and Al agree to 7e-7 Ha/atom or better. Leading hypothesis was the source of the ultrasoft monopole q_ij (BAANDI: ∫Q_ij^0 dr from the file's Q(r); the file also stores PP_Q).

## Answer

The q_ij source is not the cause. The offset is two input conventions that the S2d inputs left at BAANDI's defaults while QE uses the other choice; both are existing, documented options:

1. PW92 correlation prefactor of PBE (ADR 0036): BAANDI default `xc.pw92_prefactor = "modified"` (A = 0.0310907), QE matches `original` (A = 0.031091). This is the whole GaN and Cu offset (GaN Γ +3.5e-6 → −2.7e-8, Cu Γ +5.3e-6 → +1.3e-7 Ha/atom) and the +7e-7 Ha/atom of Si and Al. Its size follows the correlation energy of the dense semicore 3d shells of Ga and Cu.
2. Local-potential radial mesh (ADR 0037): `[pseudo] local_mesh = "qe_like"`, `radial_even_rule = "simpson_quadratic_end"`. No effect on the Si, Al, Ga, N and Cu files (the 10 Bohr cut falls on an odd point count, so both conventions select the same points and rule), but for MgO the default mesh puts BAANDI 1.5e-6 Ha/atom below QE. MgO passed in S2d only because this cancelled the PW92 term (+1.8e-7 ≈ +1.7e-6 from PW92 − 1.5e-6 from the mesh).

With both (`qeall` below; the q_ij rule unchanged) every bulk case is within 1.4e-7 Ha/atom of QE, most within 1e-8. The Si(001) slab then sits at −1.3e-6 / −1.6e-6 Ha/atom; that residual is the treatment of negative USPP densities in the vacuum (BAANDI screens them, QE evaluates them at |n|): with the diagnostic `XC_NEGATIVE=abs` the slab is at −1.7e-7 / −2.0e-7 Ha/atom (section "Si(001) slab").

## Evidence (H200 server, release build, threads only)

Binaries: `63d53caf` (main) and `a36d77e4` (this branch: adds the diagnostic switch; its default is bit-identical, checked on Cu and GaN Γ: equal free/total energy bits and iteration counts). Inputs: the exact S2d inputs (same UPF sha256, grids, k lists, bands, `standard_threshold_ha = 1e-11`), single process, OMP 8. QE numbers: `tests/reference/uspp-paw/qe76-2026-12-01/summary.json` (etot; QE etot includes −TS for the Fermi-Dirac cases, compared with BAANDI's free energy as in S2d).

ΔE = E_BAANDI − E_QE per atom (Ha):

| case | default (as S2d) | `USPP_QIJ_SOURCE=stored` | `pw92_prefactor=original` | original + stored |
|---|---|---|---|---|
| Cu Γ (FD) | +5.253e-6 | +1.376e-6 | +1.260e-7 | −3.751e-6 |
| GaN Γ | +3.495e-6 | +3.337e-6 | −2.705e-8 | −1.847e-7 |
| MgO Γ | +1.764e-7 | −2.322e-7 | −1.537e-6 | −4.146e-7 (with the QE mesh; QE mesh without stored: −6.0e-9) |

The last column also sets the QE local mesh; for Cu and GaN that is a no-op (bit-identical).

Whole S2d set, default (S2d record) against both QE conventions (`pw92_prefactor = "original"`, `local_mesh = "qe_like"`, `radial_even_rule = "simpson_quadratic_end"`, q_ij integral):

| case | default (S2d) | QE conventions | gate 1e-6 |
|---|---|---|---|
| Si Γ | +7.11e-7 | −9.20e-9 | pass |
| Si k 4³ | +7.00e-7 | −7.61e-9 | pass |
| Si ecutrho = 4 ecutwfc, Γ | +7.19e-7 | −1.07e-9 | pass |
| Si ecutrho = 4 ecutwfc, k 4³ | +7.08e-7 | +5.26e-10 | pass |
| Si skewed Γ | +7.19e-7 | −9.51e-9 | pass |
| Si skewed k 3³ | +7.08e-7 | −7.91e-9 | pass |
| MgO Γ | +1.76e-7 | −6.05e-9 | pass |
| MgO k 4³ | +1.46e-7 | −5.93e-9 | pass |
| Al k 8³ (FD) | +6.73e-7 | −1.01e-10 | pass |
| Al Γ, 10 bands (FD) | +6.2e-7 | −5.22e-8 | pass |
| GaN Γ | +3.50e-6 | −2.70e-8 | pass |
| GaN k 4×4×3 | +3.49e-6 | −2.73e-8 | pass |
| Cu Γ (FD) | +5.25e-6 | +1.26e-7 | pass |
| Cu k 8³ (FD) | +5.29e-6 | +1.40e-7 | pass |
| Si(001) slab Γ, 32 bands (FD) | −6.3e-7 | −1.32e-6 | fail |
| Si(001) slab k 4×4×1 (FD) | −9.12e-7 | −1.60e-6 | fail |

Separating the two conventions on MgO Γ (default +1.76e-7): `pw92_prefactor = "original"` alone −1.54e-6, `local_mesh = "qe_like"` (+ even rule) alone +1.71e-6, both −6.0e-9 Ha/atom (`qe_like_g0` gives the same as `qe_like` here: the GBRV meshes start at r = 0).

The default column reproduces the S2d record to the printed digits (Cu −202.259918568218 Ha against S2d −202.25991856822003 Ha with 8 MPI ranks).

`[pseudo] local_mesh = "qe_like"` with `radial_even_rule = "simpson_quadratic_end"` changes nothing here (bit-identical energies): the GBRV meshes start at r = 0 and the 10 Bohr cut lands on an odd point count, so both conventions select the same points and rule.

## q_ij defects (stored PP_Q − ∫Q_ij^0 dr, same-l pairs)

Index-coordinate Simpson over the full mesh, after the inner polynomial replacement (`PP_QFCOEF`, `PP_RINNER`); BAANDI's own integral is printed by the ignored test `qij_audit` (`crates/dft-engine/tests/uspp_scf.rs`).

| species (file) | largest \|PP_Q − ∫Q^0\| | pair (l) |
|---|---|---|
| Cu (cu_pbe_v1.2) | 1.37e-6 | 6,6 (d); 4,4 (p) 9.4e-7 |
| Ga (ga_pbe_v1.4) | 1.19e-7 | 4,4 (p) |
| N (n_pbe_v1.2) | 2.10e-7 | 3,3 (p) |
| Mg (mg_pbe_v1.4) | 2.12e-5 | 3,3 (s); 1,3 7.7e-6; 5,5 (p) 2.8e-6 |
| O (o_pbe_v1.2) | 1.47e-6 | 5,5 (d) |
| Si (si_pbe_v1) | 2.9e-8 | 1,2 (s) |
| Al (al_pbe_v1) | 3.1e-8 | 1,1 (s) |

(BAANDI integral, `qij_audit`; a QE-style index Simpson in a Python check agrees to about 1e-7.) Ga's defects are small, so q_ij could not explain GaN; Mg's are the largest, and MgO agrees with QE to 6e-9 Ha/atom with the integral.

Measured energy effect of using PP_Q (`stored`, S and the L = 0 augmentation scaled together so the electron count stays exact): −3.9e-6 Ha for Cu (defects up to 8.4e-7 on the heavily occupied p and d pairs), −1.6e-7 Ha/atom for GaN (Ga defects at most 6.5e-8). In both cases `stored` moves BAANDI away from QE once the XC convention matches (original + stored: Cu −3.8e-6, GaN −1.8e-7 Ha/atom), so QE's effective q_ij is the integral of Q(r), as BAANDI's default (ADR 0067) assumes.

## The diagnostic switch

`BAANDI_USPP_QIJ_SOURCE=integral|stored` (`[performance] uspp_qij_source`), default `integral`, registered in `dft_numerics::switches`. `stored` uses PP_Q in the overlap S (`UsppSpeciesTables::q_radial`) and multiplies each same-l L = 0 augmentation radial transform Q_ij^0(|G|) by PP_Q_ij / ∫Q_ij^0 (`qij_monopole_scales`), so Ω Q_ab(G = 0) equals the q of S under both values and the electron count stays exact. Under `integral` the scale is exactly 1 (bit-identical results). Diagnostic only.

## Si(001) slab (SLAB-VAC, follow-up the same day)

With both QE conventions the slab stayed at −1.32e-6 (Γ, 32 bands) and −1.60e-6 (k 4×4×1) Ha/atom. Term split against QE's printed terms (k 4×4×1, per cell, Ha): one-electron −3.11e-4, Hartree +3.28e-4, XC −3.0e-5, Ewald +1.3e-11, −TS +2.4e-7, total −1.28e-5. Ewald agrees, the Hartree/one-electron trade is the signature of a different self-consistent density (in bulk the same terms agree to 5e-7). BAANDI's term split: kinetic + local + nonlocal = QE's one-electron term; the G = 0 local constant (`local_zero_mode`) is not part of it.

Cause: negative densities in the vacuum. The USPP slab's converged density (dense grid, augmented, valence) is negative at 41 902 of 486 000 grid points, all in the vacuum planes (z ≈ 26-34 Bohr), down to −2.1e-5 Bohr^-3, −5.8e-4 e in total; its planar average stays positive (≥ 2.3e-8). BAANDI screens every point with n ≤ 1e-10 to zero XC energy and potential (ADR 0046, `XC_SCREEN_NEGATIVE=on`). Evaluating those points at |n| instead (LDA energy density ε(|n|) times the signed n, potential v(|n|), no gradient correction; diagnostic switch `BAANDI_XC_NEGATIVE=abs`) brings the slab to QE:

| run (QE conventions) | ΔE/atom | one-el. | Hartree | XC |
|---|---|---|---|---|
| k 4×4×1, screen (engine rule) | −1.605e-6 | −3.11e-4 | +3.28e-4 | −3.0e-5 |
| k 4×4×1, `XC_NEGATIVE=abs` | −2.02e-7 | −3.1e-5 | +3.3e-5 | −3.4e-6 |
| k 4×4×1, abs + GGA screen 1e-6 | −1.99e-7 | −3.5e-5 | +3.7e-5 | −3.5e-6 |
| Γ, 32 bands, `XC_NEGATIVE=abs` | −1.69e-7 | −3.6e-5 | +3.8e-5 | −3.2e-6 |

(ΔE and term differences against QE 7.6, Ha; a fixed-density LDA estimate of the screened points' energy from the cube is +1.1e-5 Ha per cell, the same size and sign as the −1.28e-5 Ha offset.) The response is large because the slab is metallic: a small XC potential change in the vacuum moves surface-state charge, so the Hartree and one-electron terms move by 3e-4 Ha while the total moves by 1.3e-5 Ha.

Ruled out (k 4×4×1, QE conventions): dropping the PBE gradient correction below a density (`BAANDI_XC_GGA_SCREEN`): 1e-8 → no change (1.7e-11 Ha), 1e-6 → +1.9e-8 Ha per cell, 1e-4 → +5.5e-5 Ha per cell (wrong direction, much too large); not the cause. Convergence and bands: `standard_threshold_ha = 1e-13` and 32 instead of 24 bands change the energy by 1.2e-11 and 1.7e-11 Ha. Ewald: equal to 1.3e-11 Ha. Hartree G = 0: excluded in both codes (no dipole correction in either input); the term trade disappears with `abs`, so it is not a Hartree convention.

USPP, not vacuum alone: the NC slab (PseudoDojo `Si.upf`, sha256 `39822757f53f36e3bf3bfb779356152a8d3f21199c7db9dd5a931e5d18c45282`, same cell, k 4×4×1, ecutwfc 40 / ecutrho 160 Ry, one grid 30×30×180, 24 bands, FD 0.005 Ha) keeps a positive density (minimum 2.75e-8 Bohr^-3, no screened point at convergence), and `XC_NEGATIVE=abs` changes its energy by 2e-12 Ha. Its BAANDI energies (Ha/cell): default −33.701214297833, `pw92_prefactor=original` −33.701218387410, both QE conventions −33.701218462591. The bulk USPP cases have no negative density (minimum ≥ 3e-3 Bohr^-3), so `abs` cannot change them. The negative region comes from the USPP density on the dense grid (Fourier-interpolated smooth part plus augmentation, both band-limited) where the true density is ~1e-8; which of the two dominates was not separated.

Remaining after `abs`: −2e-7 Ha/atom and a 3e-5 Ha Hartree/one-electron trade, within the gate; the gradient correction at negative points (off under `abs`) is the next candidate and was not studied further.

Owner decision A (2026-12-02): the engine keeps the ADR 0046 screening by default. The |n| rule is offered as the named QE-compatibility input option `[xc] negative_density = "abs"` (ADR 0046 amendment; `BAANDI_XC_NEGATIVE` overrides it). In the option the potential at the |n| points is v_LDA(|n|) alone; the first diagnostic build also added the neighbours' flux divergence there. The k 4×4×1 slab gives −2.016e-7 Ha/atom either way (energy change 2e-11 Ha). Record: `tests/reference/uspp-paw/slab-negative-density-2026-12-02/`.

## Consequence for the S2 gate (nothing changed here)

For slabs with USPP the QE comparison also depends on the negative-density treatment: the engine's ADR 0046 screening (a documented, deliberate choice) differs from QE's |n| evaluation by 1.4e-6 Ha/atom on this slab; whether BAANDI should offer the |n| rule as a named compatibility option is an owner decision (not made here). The USPP comparison inputs should state the QE conventions explicitly (`[xc] pw92_prefactor = "original"`, `[pseudo] local_mesh = "qe_like"`, `radial_even_rule = "simpson_quadratic_end"`), as ADR 0036/0037 require for QE-equivalence comparisons. The engine defaults, the gates, ADR 0067's q_ij rule and the S2d record are not changed by this note. dev08 should repeat the S2d set (MPI 8, as recorded) with those three input lines for the record.

Commands (H200 server): `cargo build --release -p dft-cli` at `a36d77e4`; `baandi run input.toml --output-dir output` with OMP_NUM_THREADS=8 per variant; the variant inputs and the run script are outside the repository (scratch), results summarised above.
