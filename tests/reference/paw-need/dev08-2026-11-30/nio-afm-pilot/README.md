# NiO U-free AFM pilot — 2026-11-30

Written by: codex (OpenAI Codex, implementer)
Author: Codex

**Blocked paired qualification.** Latest-main BAANDI `24dd1516625fcce645806577e2c36d2fd8e6a4eb` builds and validates (exit 0), but actual MPI4 execution exits 1 before SCF. Free-total-moment PBE FD selects the G4D strict-oracle route; site-resolved starting_magnetization is reference-only. The error is labelled `hubbard` even though there is no Hubbard input. No engine or route bypass was introduced.

QE 7.6 retry exits 0 and converges in 12 iterations. Atomic-sphere Ni moments are +1.3800 and -1.3800 mu_B; O moments 0.0000 and 0.0000 mu_B. Total magnetization is -0.00 mu_B/cell at printed precision; absolute magnetization 3.06 mu_B/cell. Thus QE retains AFM order, but **no same-state BAANDI/QE conclusion is possible**. NiO bulk measurement remains blocked.

## Common physical inputs

C5 AFM-II rhombohedral NiO cell (a=4.17 Angstrom), Ni1/Ni2 opposite initial moments +/-2 mu_B (polarizations +/-2/18), O unpolarized, PBE with no U and no fixed-total-moment constraint. Identical Ni/O PseudoDojo NC UPFs, 80 Ry cutoff, 6x6x6 unshifted mesh, 33 bands per spin, Fermi-Dirac width 0.00225 Ha = 0.0045 Ry. QE density cutoff 320 Ry; final QE FFT explicitly 60^3, matching BAANDI preflight. This is state qualification, not an accuracy-converged benchmark or performance comparison.

## Attempts and provenance

The first QE attempt exited 1 at UPF reading with absolute filenames in ATOMIC_SPECIES. `qe-retry.in` uses pseudo_dir plus basenames with identical UPF bytes, fixes the FFT to the BAANDI grid and requests moment reporting. Both original and retry inputs/logs are preserved. No UPFs or QE source are included.

`result.json` records source/input/UPF/binary SHA-256 and actual outcomes. `logs/*.command`, `qe-retry.command`, raw logs and `provenance.txt` retain exact commands. Remote root: `/scr/mino/rustdft/codex-c5-nio-24dd1516`. [Core/time coordination](https://github.com/chaeeundad/baandi/issues/31#issuecomment-7279918327): physical cores 36-39, four MPI ranks, one thread per rank.

## Local-moment definition and limits

QE's printed values integrate spin density on atomic spheres (raw output prints R=0.168; its unit is not inferred here). They are not Hubbard orbital/projector moments or Bader moments. BAANDI never generated a converged spin density, so its corresponding local moments are unavailable and no equality of moment definitions or values is claimed. For a successful future pair, integrate both spin densities using the same spatial partition or document both definitions separately.

The seed convention follows [QE INPUT_PW](https://www.quantum-espresso.org/Doc/INPUT_PW.html): opposite sublattice species, nonzero initial polarization, no fixed-total-magnetization constraint. No QE source was read. No Rust code changed and no new full gate is claimed.

## Owner-corrected fixed-M diagnostic (separate from the blocked pair)

Before execution, `baandi explain baandi-fixed-m0.toml` selected `reference` (exit 0). No engine source was changed. BAANDI with total_moment=0.0 converged in 11 iterations; QE with free total moment and disk_io=nowf converged in 12. Both run commands and QE 7.6 pp.x plot_num=6 exited 0. These are DIFFERENT constraints, not a matched benchmark.

Both magnetization cubes were integrated with `integrate_spin_spheres.py` using exactly the same periodic Cartesian spheres and grid geometry. At R=1.5 Bohr: BAANDI Ni1/Ni2 +1.3171947350/-1.3171948228 mu_B; QE +1.3171983580/-1.3171985444 mu_B. Whole-cell cube integrals: BAANDI -8.64e-14 and QE -2.03e-7 mu_B; QE cube text has limited density precision. Absolute integrals: 3.0573250934 / 3.0573346661 mu_B. These shared-sphere values replace comparisons of incompatible native atomic/projector moment definitions.

Cube hashes, geometry checks, primary radius and radius sensitivity are in sphere-integrals.json. QE prints cell coordinates to 6 decimals: after verifying the periodic cell and atom coordinates, both arrays use the BAANDI full-precision common grid. No field interpolation is performed. Sampling is native 60³; sharp-sphere quadrature is not a grid-convergence claim. Raw cubes remain on dev08 under diagnostic/baandi-fixed/out/ and diagnostic/qe-free/ (also local ignored target/c5-nio-cubes/).

Reproduction: `python3 tests/reference/paw-need/integrate_spin_spheres.py BAANDI.cube QE.cube --out sphere-integrals.json`. Independent skew-cell brute-force / periodic translation tests are in test_spin_spheres.py; all 21 harness tests passed (exit 0).

The diagnostic has opposite nonzero local Ni moments in both codes, but free-M BAANDI remains unsupported and the same-constraint pair remains UNQUALIFIED. No NiO bulk campaign or timing comparison is authorized by these results.
