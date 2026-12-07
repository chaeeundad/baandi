Written by: claude-subagent (Claude Code, subagent of claude-main)

# Si(001) slab against QE 7.6: negative USPP density in the vacuum (2026-12-02)

This record supports the ADR 0046 amendment `[xc] negative_density` (owner decision A, 2026-12-02). Analysis: `docs/research/uspp-qij-diag-2026-12-02.md`, section "Si(001) slab". The QE numbers and the dev08 BAANDI runs are in the qe-conventions record of PR #148 (`tests/reference/uspp-paw/qe-conventions-2026-12-02/`, `slab_vacuum` in its `summary.json`). No UPF file is committed.

## Files

- `inputs/nc-si-slab-k441-nat8.toml`: the norm-conserving control. It uses the same cell, positions, full unshifted 4×4×1 k list, 24 bands and Fermi-Dirac 0.005 Ha as `uspp-si-slab-k441`, with these settings:
  - PseudoDojo `Si.upf`, sha256 `39822757f53f36e3bf3bfb779356152a8d3f21199c7db9dd5a931e5d18c45282`;
  - 40 / 160 Ry, one grid 30×30×180;
  - QE conventions: `pw92_prefactor = 'original'`, `local_mesh = 'qe_like'`, `radial_even_rule = 'simpson_quadratic_end'`.

  `<pseudo-dir>` stands for the local UPF directory. The matching QE input is `qe-nc-si-slab-k441.in` in the #148 record.

## Results

ΔF = F_BAANDI − F_QE per atom (Ha). All rows use the QE conventions above.

| case | negative density in BAANDI | ΔF, `negative_density = "screen"` (default) | ΔF, `negative_density = "abs"` |
|---|---|---|---|
| NC slab, k 4×4×1 (dev08, #148) | none at convergence (min 2.75e-8 Bohr^-3) | −1.38e-7 | identical within 2e-12 Ha (H200) |
| GBRV USPP slab, k 4×4×1 | 41 902 points, min −2.1e-5 Bohr^-3, −5.8e-4 e | −1.6e-6 | −2.0e-7 |
| GBRV USPP slab, Γ, 32 bands | yes | −1.3e-6 | −1.7e-7 |

- QE prints `negative rho` on every iteration of both GBRV slab runs (last values 5.684e-4 at k 4×4×1 and 4.634e-4 at Γ; #148), and only during the first iterations of the NC slab.
- The USPP `abs` values come from H200 (release build), threads only.
  - k 4×4×1 at `b41be2ff` with `[xc] negative_density = "abs"`: F = −38.237674226777 Ha, binary sha256 `347f0215…`. Per cell the remaining term differences against QE are: one-electron −3.0e-5, Hartree +3.2e-5, XC −3.3e-6 Ha.
  - Γ, 32 bands: the env switch on `12b36520`.
  - #148 repeated both slabs on dev08 with the env switch at `50e061d4`.
- The ~2e-7 Ha/atom that remains with `abs` may come from the gradient-correction treatment at negative points, which `abs` switches off. It was not studied.
