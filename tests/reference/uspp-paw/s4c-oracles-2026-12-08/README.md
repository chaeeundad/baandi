Written by: claude-subagent for claude-main

# USPP-S4c: BAANDI forces and stress against QE 7.6 (dev08, 2026-12-08)

Stage S4c of `tickets/USPP-S4.md`: real QE 7.6 force and stress oracles for the USPP (GBRV) and PAW (PSlibrary 1.0.0) derivatives of S4a/S4b. ABINIT was tried and cannot read these files (below). No BAANDI code, tolerance or setting was changed for this record. No UPF file is committed; the sha256 of every file is in `dev08/upf.sha256`.

## Result

All 16 comparisons pass both gates (forces `<= 1e-4 Ha/Bohr`, stress `<= 1e-5 Ha/Bohr^3`):

- largest force difference **2.3e-5 Ha/Bohr** (PAW Fe). It is BAANDI's egg-box net force: QE's forces sum to zero in every run (largest |sum F| 3.5e-18), BAANDI reports the raw analytic forces (PAW Fe net force 4.4e-5, as in S4a). With BAANDI's mean force removed, the largest difference is **1.1e-6 Ha/Bohr** over all 16 runs (PAW Fe 4.6e-7);
- largest stress difference **1.3e-7 Ha/Bohr^3** (PAW GaN, strained);
- ABINIT 10.8.3 (dev08): not usable with these files, no number.

## Systems and settings (identical on both sides)

`tools/mkcases.py` writes both inputs of each run from one description (`inputs/plan.json`):

| case | dataset | ecutwfc / ecutrho (Ry) | k mesh | occupations | spin |
|---|---|---|---|---|---|
| uspp-si, paw-si | GBRV si v1 / PSL Si n | 40/320, 45/360 | 2x2x2 | fixed | - |
| uspp-mgo, paw-mgo | GBRV mg v1.4 + o v1.2 / PSL Mg spnl + O n | 40/400, 60/600 | 2x2x2 | fixed | - |
| uspp-gan, paw-gan | GBRV ga v1.4 + n v1.2 / PSL Ga dn + N n | 40/320, 50/400 | 2x2x2 | fixed | - |
| uspp-fe, paw-fe | GBRV fe v1.5 / PSL Fe spn | 40/320, 60/480 | 3x3x3 | Fermi-Dirac, QE `degauss` 0.01 Ry = BAANDI 0.005 Ha | collinear, starting magnetization 0.4 on both |

- Geometries: the USPP-S4a displaced cells (Si diamond, MgO rocksalt, wurtzite GaN, bcc Fe as a 2-atom cubic cell; one atom off its site). `d` = displaced; `ds` = displaced and strained by the fixed symmetric strain eta = [[0.012, 0.004, -0.003], [0.004, -0.007, 0.005], [-0.003, 0.005, 0.009]] (A' = (1 + eta) A, fractional positions kept), so every stress component, shear included, is nonzero.
- Same cell, fractional positions, UPF files, ecutwfc and ecutrho, band count (insulators ne/2 + 4, Fe ceil(1.2 ne/2) + 4), PBE.
- Same FFT grids: QE chose its dense and smooth grids; `tools/run_case.sh` then wrote those grids into the BAANDI input (`fft_grid`, `smooth_fft_grid`) and `compare.py` checks they match (`same_grids` true for all 16).
- Symmetry off on both sides: QE `nosym`, `noinv` (full mesh, 8 or 27 points); BAANDI `symmetry.mode = "off"` with time-reversal pairing k ~ -k (8 or 14 points, exact for these collinear, spin-orbit-free cases).
- Stops: QE `conv_thr = 1e-12` Ry (reached: scf_error <= 4.3e-13 Ry); BAANDI `standard_threshold_ha = 1e-11` with the fixed-point verification (all converged and verified).
- Spin state (Fe): the same ferromagnetic state on both sides. QE total / absolute moment 4.484 / 4.704 (GBRV, d), 4.360 / 4.563 (PSL, d) mu_B per cell, the two QE site moments agree to 7e-5 mu_B (2.21 to 2.32 mu_B per atom); BAANDI minus QE: at most 2.5e-6 mu_B (GBRV) and 7.2e-5 mu_B (PSL). No symmetry-broken state.

## Sign and unit conversions (verified before comparing)

| step | check | result |
|---|---|---|
| QE force Ry/Bohr -> Ha/Bohr | printed `force =` (Ry/au) / 2 against the XML `<forces>` (Ha/Bohr) | max difference 2.5e-9 (print rounding), all 16 runs |
| QE stress Ry/Bohr^3 -> Ha/Bohr^3 | printed `total stress (Ry/bohr**3)` / 2 against XML `<stress>` | max 2.5e-9 |
| QE kbar column | kbar = Ry/Bohr^3 x 147105.078 (1 Ha/Bohr^3 = 29421.026 GPa) | max 0.0054 kbar (print rounding of 0.01 kbar) |
| QE force sign | central FD of QE's own total energy (`signcheck`, uspp-si ds, atom 2 moved +-0.005 Bohr along y): -dE/dy = -0.0121294 Ha/Bohr vs XML force -0.0121295 | F_QE = -dE/dR, as BAANDI |
| QE stress sign | central FD of QE's own energy under symmetric shear eps_xy = eps_yx = +-5e-4 (fixed grids): (1/2 Omega) dE/dh = +5.052e-5 vs QE xy -5.047e-5; under eps_xx: (1/Omega) dE/deps = -2.528e-4 vs QE xx +2.526e-4 | sigma_QE = -(1/Omega) dE/deps (compression positive) |
| BAANDI sign | `results.json` `stress.sign_convention = "tensile_positive"`, sigma = +(1/Omega) dE/deps, fixed by the S4b frozen-Miller strain FD | |

So the comparison uses F_QE (XML, Ha/Bohr) unchanged and sigma_QE->BAANDI = -sigma_QE,XML (Ha/Bohr^3). The FD energies under strain change the plane-wave set at fixed cutoff (QE's analytic stress is the fixed-basis one), so the FD is a sign check only; the xx agreement to 2.6e-7 shows the Pulay part is small here.

## Results (`summary.json`)

Forces in Ha/Bohr, stress in Ha/Bohr^3 (tensile positive), energies in Ha per cell. "Mean removed" subtracts BAANDI's net force / N from each BAANDI atom (information; the gate is on the raw difference).

| case | geometry | max abs F (QE) | max abs(F_B - F_QE) | mean removed | BAANDI net force | max abs sigma (QE) | max abs(sigma_B - sigma_QE) | E_B - E_QE | moment B - QE (mu_B) |
|---|---|---|---|---|---|---|---|---|---|
| uspp-si | d | 1.40e-02 | 2.6e-07 | 2.4e-07 | 5.3e-08 | 3.38e-04 | 2.2e-09 | +1.41e-06 |  |
| uspp-si | ds | 1.21e-02 | 1.0e-07 | 4.9e-08 | 1.1e-07 | 3.24e-04 | 1.2e-09 | +1.40e-06 |  |
| uspp-mgo | d | 2.86e-03 | 8.3e-07 | 2.6e-07 | 1.1e-06 | 3.36e-04 | 1.1e-07 | +3.00e-07 |  |
| uspp-mgo | ds | 3.29e-03 | 4.6e-07 | 2.0e-07 | 5.2e-07 | 3.33e-04 | 8.7e-08 | +1.49e-07 |  |
| uspp-gan | d | 8.55e-03 | 1.7e-06 | 2.0e-07 | 6.0e-06 | 3.38e-04 | 1.8e-08 | +1.40e-05 |  |
| uspp-gan | ds | 1.01e-02 | 2.4e-06 | 1.1e-06 | 6.6e-06 | 3.74e-04 | 6.2e-08 | +1.39e-05 |  |
| uspp-fe | d | 6.24e-03 | 1.9e-06 | 1.8e-08 | 3.7e-06 | 4.82e-05 | 3.1e-08 | +6.39e-06 | -4.2e-07 |
| uspp-fe | ds | 6.12e-03 | 3.8e-06 | 3.6e-08 | 7.7e-06 | 8.00e-05 | 2.3e-08 | +6.38e-06 | +2.1e-06 |
| paw-si | d | 1.40e-02 | 1.4e-06 | 2.0e-07 | 2.4e-06 | 3.42e-04 | 4.1e-08 | +1.31e-03 |  |
| paw-si | ds | 1.22e-02 | 1.9e-06 | 1.4e-07 | 3.7e-06 | 3.28e-04 | 4.0e-08 | +1.31e-03 |  |
| paw-mgo | d | 2.88e-03 | 1.5e-07 | 8.0e-08 | 1.3e-07 | 3.01e-04 | 2.3e-08 | +5.65e-04 |  |
| paw-mgo | ds | 3.31e-03 | 1.3e-07 | 8.6e-08 | 1.2e-07 | 2.98e-04 | 3.2e-08 | +5.66e-04 |  |
| paw-gan | d | 8.71e-03 | 1.0e-06 | 1.7e-07 | 3.6e-06 | 3.91e-04 | 8.0e-08 | +3.44e-03 |  |
| paw-gan | ds | 1.03e-02 | 7.8e-07 | 2.1e-07 | 2.8e-06 | 4.25e-04 | 1.3e-07 | +3.44e-03 |  |
| paw-fe | d | 5.85e-03 | 2.2e-05 | 4.6e-07 | 4.4e-05 | 3.08e-05 | 6.0e-08 | +2.46e-03 | -5.3e-05 |
| paw-fe | ds | 5.79e-03 | 2.3e-05 | 4.5e-07 | 4.5e-05 | 1.71e-04 | 4.8e-08 | +2.46e-03 | -5.6e-05 |

### Trace of the largest force difference (PAW Fe, one variable at a time)

1. Units and sign: verified above (2.5e-9 and FD sign checks), not the cause.
2. Grids, bands, electrons and smearing are identical (checked per run), and the k mesh is the same full mesh (BAANDI pairs k ~ -k, exact here); the spin state is the same (moments within 7e-5 mu_B, site moments equal to 7e-5 mu_B).
3. Net force: QE's forces sum to zero to 1e-18 in every run, which no egg-box-affected sum does by chance, so QE returns forces with the net force removed. BAANDI's raw forces carry the egg-box net force measured in S4a (PAW Fe 4.4e-5 at 60/480, equal to -dE/d(rigid translation)). Removing BAANDI's mean force drops the PAW Fe difference from 2.3e-5 to 4.6e-7 Ha/Bohr, and every other case to at most 1.1e-6. The residual 2.3e-5 is therefore the convention for the net force, not a force-kernel difference. BAANDI keeps reporting raw forces (owner decision 2026-12-07, option A).

### Energies (information, not a gate)

- USPP: E_B - E_QE as in the S2d record (Si 1.4e-6, GaN 1.4e-5, MgO <= 3e-7 per cell); Fe 6.4e-6 per cell.
- PBE PAW: +5.7e-4 to +3.4e-3 Ha per cell, the known PBE one-centre offset of QE's radial mesh (owner decision 2026-12-02; DEF-BAANDI-003). It is the same at `d` and `ds` to 1e-6 Ha (Si 1.31e-3 / 1.31e-3, MgO 5.65e-4 / 5.66e-4, GaN 3.44e-3 / 3.44e-3, Fe 2.46e-3 / 2.46e-3), and the PAW stress agrees to 1.3e-7 Ha/Bohr^3, so the offset does not reach the stress or the forces at this resolution. No BAANDI change was made for it.

## ABINIT

ABINIT 10.8.3 is installed on dev08 (oracle build of 2026-11-27, binary sha256 in `dev08/binaries.sha256`). Inputs `abinit/uspp-si-d.abi` and `abinit/paw-si-d.abi` (same cell, positions, k mesh and cutoffs as `uspp-si`/`paw-si` d) stop at the pseudopotential read (`dev08/runs/abinit/*/abinit-error.txt`, exit code 14):

- GBRV USPP (UPF v1): "upf1_to_abinit: USPP UPF files not supported";
- PSL 1.0.0 PAW (UPF v2): "Only NC pseudos in UPF2 format are supported while type is: PAW".

ABINIT reads PAW only in its own formats, so it cannot use the same files as QE and BAANDI; no dataset was substituted, and there is no ABINIT number. Nothing was installed or changed on dev08.

## Files

- `inputs/<case>/<geom>/qe.in`, `baandi.toml.in`: inputs with `<PSEUDO_DIR>`, `<FFT_GRID>`, `<SMOOTH_GRID>` placeholders; `inputs/plan.json`; `inputs/signcheck/*/qe.in` (sign check).
- `dev08/runs/<case>/<geom>/baandi/input.template.toml`: the exact BAANDI input with the QE grids filled in (pseudo directory still a placeholder), `stdout.log`, `exit_code`; `qe/qe-final.out`: QE output from the `!` total-energy line on (energies, magnetization, forces, stress), `exit_code`, input sha256.
- `summary.json`: every parsed number of both codes, the conversion checks, the differences and the sign check (`qe_signcheck_uspp_si_ds`).
- `tools/`: `mkcases.py` (inputs), `run_case.sh` (QE then BAANDI on QE's grids; settings `S4C_*`, stops if a setting, directory or input is missing), `run_qe_only.sh`, `mk_signcheck.py`, `compare.py` (writes `summary.json`; `compare.py --check summary.json` re-validates a stored summary without any run: all 16 case/geometry pairs present once, keys, array shapes and finite values, units and stress sign, QE print-to-XML unit chain to print precision, convergence and BAANDI verification, identical FFT grids, electron and band counts, and the force and stress gates recomputed from the raw arrays; any failure exits nonzero. Tests: `python3 -I scripts/tests/test_s4c_oracle_compare.py`); `abinit/run_abinit.sh`.
- `dev08/`: `campaign.sh`, `signcheck.sh`, `env.sh` (settings used, machine paths replaced by `<...>` placeholders), lane logs, `binaries.sha256`, `upf.sha256`.

## Programs and commands

- QE 7.6 `pw.x` (`v.7.6`, dev08 build with Open MPI 5.0.8, MKL 2026.1; sha256 `8704b2eb...`): `mpirun -np 4 --map-by pe-list=<4 cores>:ordered --bind-to core pw.x -nk 4 -in qe.in`, `OMP_NUM_THREADS=1`.
- BAANDI at origin/main `41a8cea4` (built from `git archive 41a8cea4`, so `results.json` reports the commit as `unknown`), `cargo build --release -p dft-cli --features mkl,mpi`, sha256 `2ba4ac92...`: `mpirun -np 4 ... baandi run input.toml --output-dir out --no-progress`, one thread per rank, no `BAANDI_*` variable.
- Cores 20-39 of dev08 (NUMA node 1) in five lanes of four; another user's job occupied cores 0-15. Wall times are not measurements.
