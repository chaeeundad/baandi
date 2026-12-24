# USPP/PAW fixed-density bands, DOS and NSCF against QE 7.6 (2026-12-13)

Ticket `tickets/USPP-PAW-NSCF-BANDS.md` (lane C, claude-main). Every number here comes from real runs on the EC2 validation host (cores 12-15 only) listed below. No UPF file is stored here; their SHA-256 values are.

## Provenance

| item | value |
|---|---|
| source | `b6df0274c51a06a184cbb075302cb0b9115c337a` + working diff, sha256 `c32a57eabdeaa7c0d82008ef991ccc0406285735769fdb65254342ea7e1dedff` (diff of `crates/` and `tickets/` as shipped to EC2; the committed code under `crates/` is that diff, the ticket text was edited afterwards). `source-files.sha256`: sha256 of the 11 changed code files, checked identical between the EC2 build tree and the commit after the runs |
| BAANDI binary (case runs) | `dft-cli` release, sha256 `dcd0c8fbf11127f9758090b8172f513fcc16cd5844a02688fe4c381ded72099f` (`logs/tests.log` shows `4eb7982e...` right after `cargo build`; the later `cargo test` invocations relinked the same source, and the case runs used `dcd0c8fb...`, see every `baandi-meta.txt`) |
| QE | PWSCF v.7.6, `pw.x` sha256 `8494949c2c828314f2e83b61d3e4751016bce8d49f00ce29e0d31f9861ea1550` (MKL CPU build), `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 taskset -c 12-15 pw.x -in <step>.in` |
| UPFs | `upf-measured.sha256` (measured at run time; all six appear in `upf-expected.sha256`): GBRV `si_pbe_v1.uspp.F.UPF` 2c4b1bce...c316, `mg_pbe_v1.4.uspp.F.UPF` 84a2ce99...96bf, `o_pbe_v1.2.uspp.F.UPF` 0640f61f...ea41; PSlibrary 1.0.0 `Si.pbe-n-kjpaw_psl.1.0.0.UPF` 8f630aad...d39e, `Mg.pbe-spnl-kjpaw_psl.1.0.0.UPF` c6420b82...810a, `O.pbe-n-kjpaw_psl.1.0.0.UPF` 6d4f573d...ccc0 |

## Commands (EC2, work dir `~/baandi-validation/work/claude-main-nscf-b6df0274`)

```
bash tests.sh                                   # fmt, clippy -D warnings, build, targeted tests -> logs/tests.log
bash cases.sh uspp-si-dual uspp-si-single paw-si-dual uspp-mgo-dual paw-mgo-dual   # -> logs/cases.log
#   per case: run_baandi.sh <case>  (dft-cli bands | dos | nscf input.toml, taskset -c 12-15)
#             run_qe.sh <case>      (mkqe.py writes scf/bands/nscf decks from BAANDI's grids and k lists)
#             python3 compare.py <case>  -> <case>/compare.json
```

All scripts are in `scripts/`. NC regression tests (`logs/nc-regression.log`): `cargo test --release -p dft-engine --test refscf_nscf`, `--test refscf_nscf_many`, `-p dft-cli --test reference_bands_dos`, `--test nscf_r1`, all rc 0.

## Cases (identical on both sides)

PBE, unpolarized, fixed occupations, symmetry off (QE `nosym`, `noinv`), SCF on a 2x2x2 unshifted mesh (8 points, no time-reversal reduction), BAANDI `standard_threshold_ha = 1e-12`, QE `conv_thr = 1e-12` Ry. QE gets BAANDI's dense FFT grid (`nr1..3`) and smooth grid (`nr1s..3s`), the same cell and crystal coordinates, and the same k lists (bands path L-Gamma-X with 6 points per segment, 13 points; DOS mesh 4x4x4, 36 points in crystal coordinates with weights; `nbnd` = compared bands + 4 so the compared bands are interior; `diago_full_acc`). Si a/2 = 5.130606428350 bohr, MgO a/2 = 3.979763218462 bohr (fcc).

| case | data | ecutwfc / ecutrho (Ry) | dense / smooth grid | bands compared |
|---|---|---|---|---|
| uspp-si-dual | GBRV USPP | 30 / 240 | 36 / 25 | 8 |
| uspp-si-single | GBRV USPP | 40 / 160 | 30 / 30 | 8 |
| paw-si-dual | PSlibrary PAW | 40 / 320 | 45 / 30 | 8 |
| uspp-mgo-dual | GBRV USPP | 40 / 320 | 36 / 24 | 12 |
| paw-mgo-dual | PSlibrary PAW | 50 / 400 | 36 / 25 | 12 |

QE eigenvalues are read at full precision from `data-file-schema.xml` (stored as `qe/<step>.xml.gz`), Hartree to eV with 27.211386245988. The QE mesh run (`nscf.in`) uses `diagonalization = 'cg'`: the first uspp-si-dual mesh run with the default Davidson aborted at k point 2 (MPI_ABORT, error code 48); the path runs use Davidson.

Energy reference: absolute eigenvalues in both codes' own G = 0 convention; the "VBM aligned" column subtracts each code's own VBM (highest occupied state over the sampled points) and removes any constant offset. Fermi level: all cases are insulators; the reference is the VBM (and mid-gap for the integrated DOS); QE nscf prints the highest occupied and lowest unoccupied levels, compared as VBM/CBM.

## Results: BAANDI against QE 7.6

`max |d eps|` over all compared bands and k points, meV.

| case | SCF E diff (Ha) | path: max abs / VBM-aligned | path gap diff | DOS mesh: max abs / VBM-aligned | max DOS diff (states/eV, peak) | integrated DOS to mid-gap BAANDI / QE |
|---|---|---|---|---|---|---|
| uspp-si-dual | 1.40e-6 | 0.0040 / 0.0003 | -0.0002 | 0.0040 / 0.0003 | 1.2e-4 (6.21) | 8.000118 / 8.000118 |
| uspp-si-single | 1.42e-6 | 0.0042 / 0.0017 | -0.0008 | 0.0042 / 0.0018 | 1.2e-4 (6.20) | 8.000118 / 8.000118 |
| paw-si-dual | 1.31e-3 | 0.130 / 0.064 | 0.033 | 0.130 / 0.064 | 1.9e-3 (6.26) | 8.000132 / 8.000132 |
| uspp-mgo-dual | 3.03e-7 | 0.0029 / 0.0018 | -0.0009 | 0.0029 / 0.0018 | 2.6e-4 (21.3) | 16.000000 / 16.000000 |
| paw-mgo-dual | 5.65e-4 | 0.164 / 0.125 | -0.034 | 0.164 / 0.125 | 7.8e-3 (23.3) | 16.000000 / 16.000000 |

Gaussian DOS with sigma = 0.1 eV built from both eigenvalue sets on the same 36-point mesh (the integrated value below 8 or 16 + 1e-4 is the Gaussian tail crossing mid-gap, identical in both codes). Gaps (VBM to CBM on the DOS mesh): Si USPP 0.604241 eV both; Si PAW 0.597412 / 0.597378 eV; MgO USPP 4.522220 / 4.522221 eV; MgO PAW 4.498416 / 4.498450 eV (BAANDI / QE).

The PAW band differences (0.13 to 0.16 meV) track the PAW SCF total-energy difference (1.3e-3 Ha Si, 5.7e-4 Ha MgO), which is a property of the existing PAW SCF (lane outside this ticket) and not of the fixed-density solve: at the SCF mesh, BAANDI's NSCF reproduces BAANDI's own SCF eigenvalues to 6e-10 / 1.1e-8 Ha (below).

## In-run checks (BAANDI, from the `augmented` records)

| case | command | max abs(X^H S X - I) | max band S-norm defect | electrons (soft + aug) | max residual (Ha) | lambda_min(S) |
|---|---|---|---|---|---|---|
| uspp-si-dual | bands / dos / nscf | 6.2e-15 / 6.1e-15 / 4.7e-15 | <= 7.2e-15 | 8.000000000000002 / 7.999999999999999 / 7.9999999999999964 | 9.1e-10 | 0.179 |
| uspp-si-single | bands / dos / nscf | 9.5e-15 / 1.3e-14 / 9.5e-15 | <= 1.4e-14 | 8.000000000000004 / 8.000000000000005 / 8.000000000000005 | 2.6e-9 | 0.179 |
| paw-si-dual | bands / dos / nscf | 1.2e-14 (all) | <= 2.4e-14 | 8.000000000000005 / 8.000000000000009 / 8.000000000000005 | 7.7e-9 | 0.775 |
| uspp-mgo-dual | bands / dos / nscf | 1.1e-14 (all) | <= 1.0e-14 | 16.000000000000004 / 16.000000000000007 / 16.000000000000014 | 6.2e-9 | 0.569 |
| paw-mgo-dual | bands / dos / nscf | 9.1e-15 / 2.3e-14 / 6.9e-15 | <= 2.2e-14 | 16.000000000000004 / 16.000000000000007 / 15.999999999999993 | 8.5e-9 | 0.020 |

Augmentation charge of the occupied bands (e): at the SCF points `baandi nscf` gives Si USPP dual 0.025306815 (SCF 0.025306809), Si PAW -0.265501087 (SCF -0.265501087), MgO USPP 5.417256711 (SCF 5.417256716), MgO PAW 3.915736183 (SCF 3.915736184); on the other k sets (path, 4x4x4 mesh) it differs from the SCF value as expected for another k sampling.

SCF eigenvalue reproduction by `baandi nscf` at the SCF points (largest occupied-band deviation, Ha). The SCF eigenvalues belong to the last map's input potential and the NSCF uses the delivered output density, so the deviation is first order in the SCF residual; `tight-scf/` repeats `baandi nscf` with `standard_threshold_ha = 1e-15`:

| case | threshold 1e-12 Ha | threshold 1e-15 Ha |
|---|---|---|
| uspp-si-dual | 2.26e-8 | 4.45e-9 |
| uspp-si-single | 1.09e-7 | 1.24e-9 |
| paw-si-dual | 6.27e-10 | not repeated |
| uspp-mgo-dual | 2.30e-7 | 3.77e-9 |
| paw-mgo-dual | 1.15e-8 | 1.43e-10 |

With the tighter SCF every case is within the 1e-8 Ha gate. The engine tests (`crates/dft-engine/tests/uspp_paw_nscf.rs`, SCF at 1e-14 Ry, synthetic datasets) gate it at 1e-8 Ha: USPP dual 2.89e-9, USPP single 4.9e-10, PAW dual 2.93e-9 Ha; rho_ij of the NSCF occupied bands against the SCF 2.9e-8 (gate 1e-7); a Q = 0 ultrasoft dataset against the norm-conserving NSCF 3.6e-15 Ha.

## Limits

Unpolarized insulators only (collinear spin and Fermi-Dirac bands/DOS are named rejections); Davidson only; QE comparison at 4 cores, timings are not compared. The cases are two materials with two dataset families; no metal, no non-cubic cell on the real-UPF side (the engine tests include a skewed cell for the Q = 0 check).
