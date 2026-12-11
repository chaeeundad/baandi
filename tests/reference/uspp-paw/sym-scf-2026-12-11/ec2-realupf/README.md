# #226 real-UPF symmetry validation on EC2 (spec section 10.8)

**Inputs**
- Date: 2026-12-11. Host: EC2 (Amazon Linux 2023, x86_64), Rust 1.99.1 (user-local toolchain).
- Source: a fresh clone of GitHub `bb294cf85faeaf950fd28e108f892c2e297f0bf3`, clean (0 changed files). The gate harness `tests/uspp_paw_symmetry_real.rs` ran unmodified; no compile fix was needed.
- Gate binary: `uspp_paw_symmetry_real-4f33889123d2db54`, sha256 `86976cf8402f525be5adac3435374d8cbe643a97e09522c52ddd678f127f084b`.
- UPFs (not committed):
  - the GBRV v1.5 archive (`download/download.sha256`) and PSlibrary 1.0.0 files;
  - all ten files match the S4c hashes (`upf-expected.sha256`, `sha256sum -c` OK in every log).

**Settings**
- PBE, unpolarized, fixed occupations, single grid (ecutwfc = ecutrho/4).
- Unshifted 2x2x2 MP; nbands = electrons/2 + 4; threshold 1e-12 Ry.
- Same options and grid on both arms. Each arm is one thread, pinned to its own physical core.
- Gate (spec 10.4, locked): both converged and |E_sym - E_full| <= 1e-10 Ha.

## Within-code symmetry parity (the gate)

| case | grid | \|G\| | k sym/full | E_sym (Ha) | \|dE\| (Ha) | gate |
|---|---|---|---|---|---|---|
| USPP Si | 48^3 | 48 | 3/8 | -9.5028006059950 | 8.9e-15 | pass |
| PAW Si | 48^3 | 48 | 3/8 | -46.6313664061776 | 1.1e-13 | pass |
| USPP MgO | 36^3 | 48 | 3/8 | -78.9053466075267 | 2.1e-12 | pass |
| PAW MgO | 45^3 | 48 | 3/8 | -91.6267855781547 | 2.1e-12 | pass |
| USPP GaN | 36x36x60 | 12 | 4/8 | -435.4924317295229 | 6.8e-13 | pass |
| PAW GaN | 40x40x64 | 12 | 4/8 | -306.1509928881192 | 2.2e-12 | pass |

Logs: `out/<case>.log`, `out/<case>.jsonl`.

## Diagnostics (companion rerun; information, not the gate)

**How the companion was run.**
- `uspp_paw_symmetry_real_diag.rs.txt` was added only to a separate `git archive` copy of the same commit, with its own target directory. The gate tree and binary were not touched.
- Binary sha256 `247b3ce0…11b5`. Logs: `out-diag/<case>.log`.
- It reruns both arms with identical inputs. It prints:
  - per k: eigenvalues and residuals;
  - per arm: the gap, map count and start kind;
  - across arms: whether any level is missing at the shared k points.

**Results.**
- Every arm converged with 0 per-band unconverged flags and 0 stall diagnostics.
- The occupied/empty gap is equal on both arms (Si 0.0222, MgO 0.166, GaN 0.0667 Ha; PAW within 1e-6), so every case is an insulator under fixed occupations.
- **Missing-state flags: 0 in all six cases**, so no false convergence was detected.
- Worst level mismatch at shared k points:
  - USPP: Si 1e-15, MgO 1.6e-8, GaN 2.9e-8 Ha;
  - PAW: Si 3e-13, MgO 1.2e-8, GaN 3.2e-7 Ha.
- The run's spectral-completeness check is not active on this path (reported `none`).

**Observations, not failures.**
- **PAW GaN.** Augmentation charge differs between arms by 1.4e-6, and levels by up to 3.2e-7 Ha. The energy still agrees to 2.2e-12, because the energy error is quadratic in the density error. So the density agreement at this threshold is about 1e-6, not 1e-12.
- **PAW MgO.** Symmetry on needed 110 maps against 63 off (wall 253 s against 78 s). Symmetry off ended with a larger occupied residual (1.1e-6 against 6.9e-9).
- Both arms of both PAW cases are within the gate. No timing claim is made (one run each, not a benchmark).

## QE 7.6 comparison (separate evidence; information, not a gate)

**How QE was run.**
- pw.x sha256 `8494949c…1550` (EC2 build with MKL, recorded in the host setup).
- One process with OMP/MKL threads set to 1, on its own core.
- Same UPFs, cell and settings as the BAANDI arms, with nr1-3 set to BAANDI's grid. QE's "FFT dimensions" line confirms the grid in all 12 runs.
- Decks: `qe/runs/*/pw.in`, generated from `../decks`.

**Results.**
- All 12 runs converged.
- QE symmetry on and off print the same total energy to all digits shown (1e-8 Ry). That is QE's own parity at print resolution (5e-9 Ha); it is not a 1e-10 check.
- QE found 48 operations for Si and MgO and 12 for GaN. BAANDI's k-point counts are the same: 3, 3 and 4.

| case | E_QE (Ha) | E_BAANDI - E_QE (Ha) | known S4c offset |
|---|---|---|---|
| USPP Si | -9.502802010 | +1.40e-6 | 1.4e-6 |
| USPP MgO | -78.905346910 | +3.0e-7 | <= 3e-7 |
| USPP GaN | -435.492445685 | +1.40e-5 | 1.4e-5 |
| PAW Si | -46.632671825 | +1.305e-3 | 1.31e-3 (DEF-BAANDI-003) |
| PAW MgO | -91.627351110 | +5.66e-4 | 5.65e-4 |
| PAW GaN | -306.154434505 | +3.442e-3 | 3.44e-3 |

The cross-code differences equal the offsets recorded in S4c (`../../s4c-oracles-2026-12-08/README.md`, energies). So symmetry does not change them. This is a separate fact from the within-code parity above, which is the gate.

## Not covered

- Spin, metals or smearing, shifted meshes.
- Forces and stress under symmetry.
- The MPI path.
- Timing.
