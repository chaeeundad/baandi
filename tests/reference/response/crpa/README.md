# cRPA validation evidence (R4B-CRPA, R4C-ORACLE)

Conventions: ADR [0063](../../../../docs/decisions/0063-crpa-conventions.md);
design [`crpa-r4-design.md`](../../../../docs/roadmap/crpa-r4-design.md).

See the [SrVO3 RESPACK workflow comparison](dev08-2026-11-30/) and [BAANDI follow-ups](dev08-2026-12-01/). The original protocol follows. A number enters this
directory as an oracle value only from a real run with command, code version,
input and UPF SHA-256 (R4C level 2, `dev08-<date>/summary.json`).

## Level 1 (internal and analytic oracles; Mac, 2026-11-29)

These are BAANDI-internal gates against closed forms and independent Python
scripts, not external reference evidence. Reproduce:

```sh
cargo test -p dft-response --test coulomb -- --nocapture
cargo test -p dft-response --test crpa -- --nocapture
cargo test -p dft-response --test crpa_oracles -- --nocapture
cargo test --release -p dft-response --test crpa_oracles -- --ignored --nocapture
cargo test -p dft-engine --test response_crpa -- --nocapture
cargo test -p dft-cli --test crpa_r4b -- --nocapture
python3 -I scripts/tests/test_crpa_oracle_scripts.py
```

A. Gaussian lattice, on-site bare V = sqrt(2/pi)/s (s = shortest lattice
vector / 12), error of the `madelung` head (meV):

| cell | 2^3 | 4^3 | 6^3 | 8^3 | 10^3 |
| --- | --- | --- | --- | --- | --- |
| cubic a = 6 Bohr | +24.74 | +3.09 | +0.92 | +0.39 | +0.20 |
| fcc (h = 4 Bohr) | +37.10 | +4.64 | +1.37 | +0.58 | +0.30 |
| skewed | +21.27 | +2.66 | +0.79 | +0.33 | +0.17 |

O(1/N_q) (8^3 -> 10^3 ratio 1.95 = (10/8)^3). The design's `mini-bz` head
gives -223, -281, -217 meV at 8^3 and -179, -225, -173 meV at 10^3
(N_q^(-1/3)); `sphere` -201, -274, -193 meV at 8^3 (ADR 0063 item 9).

B. Gaussian d shell (`r^2 exp(-r^2/(2 s^2)) Y_2m`, s = 0.6 Bohr, cubic a = 8
Bohr) against `scripts/oracles/gto_slater.py` (F0 0.8366, J and JJ exact to
1e-5 meV): max |difference| of U, U', J, UU, JJ = 35.1 (2^3), 10.4 (3^3),
4.39 (4^3), 1.30 (6^3), 0.55 (8^3, release gate 1 meV: pass, 471 s) meV.
J: 0.016 meV at 2^3.

E. Single-pole screened model vs `scripts/oracles/single_pole_screening.py`
(Sherman-Morrison and dense solve): U^q relative difference 1.7e-16 to
5.4e-16 at three q.

F. q-mesh WS cell: tetrahedral cubature vs direction form at 1600 x 3200
directions: 1.7e-7 (cubic), 1.1e-7 (fcc), 1.3e-9 (bcc), 3.1e-8
(hexagonal), 4.1e-9 (skewed); E = 1 and an anisotropic E.

D. Limits: U == V bit for bit without screening (finite q and q = 0);
empty target vs the eps~^-1 EVD path 1.3e-15; q = 0 macroscopic tensor vs
`dielectric::optical` 8.9e-16; weighted == band on an isolated target
1.5e-19 to 4.2e-20; Loewner margins >= -1e-17; occupation pairing 3.4e-14;
covariance 5.5e-16; np = 1 bit-identical, np = 2, 3 within 1e-12.

## Mac smoke (not evidence): Si sp3, 2 atoms, ecut 12 Ry, 3x3x3 mesh

`baandi crpa` with `[subspace] orbitals = ["sp3"], band_range = [1, 11],
bands = 24` and `[crpa] ecut_chi_ha = 3.0, frequencies = "grid"`: bare
UU 7.947 eV, screened static UU 3.829 eV (U 6.243, J 0.305 eV), Hermiticity
and pair-swap defects 7e-16, about 10 s on the Mac (one process). A
synthetic fixture for the code path only (low cutoff, small mesh); not a
converged Si value.

MPI defect of the first smoke input (2026-11-29): `band_range = [1, 12]`
split the band 12/13 degenerate pair at 7 of 27 k points (Gamma and six
others), so the Loewdin gauge depended on the eigensolver's basis inside
that pair. On dev08 (gen85, mpi + mkl) np = 2, 3, 4, 8 differed from np = 1
by ~1e-3 relative (bare UU 8.029793 eV at np = 1; 8.032063, 8.029419,
8.031240, 8.030021 at np = 2, 3, 4, 8), because the SCF density, and with it
H, differs by roundoff between rank counts. `subspace` and `crpa` now reject
a window that splits a degenerate group (tolerance 1e-6 Ha) and `crpa` a
window that reaches the highest solved band
(`dft_response::crpa::degenerate_window_cut`; engine test
`degenerate_window_cut_rejected_and_rank_counts_agree`). Clean window edges
of this input: after bands 1, 4, 8, 11, 14, 18, 20, 23. The np series of
the corrected input on dev08 is pending.

## Level 2 plan (dev08): SrVO3 t2g

See the R4B-CRPA report of 2026-11-29: BAANDI-only mesh series first
(4^3, 6^3; static and grid), then RESPACK chain W.

## CLI routes (R4-SLICE1B, 2026-11-29; ADR 0063 amendment)

`baandi subspace` and `baandi crpa` accept Fermi-Dirac inputs (the SCF runs
the reference FD policy of `baandi run`; the subspace re-solves E_F on its
mesh). `[subspace] method = "wannier90"` in a crpa input imports a
Wannier90 gauge with the export fingerprint check (insulators only).
Gates (`cargo test -p dft-cli --test crpa_slice1b -- --nocapture`, Mac,
synthetic UPF, code-path evidence only):

- FD metal (one electron, E_F inside the isolated s band, theta 0.01 Ha):
  window around E_F holds band 1 only; window electrons = Loewdin
  population (1.000000000000); cRPA weighted vs band 3.8e-18 relative;
  occupation floor (1e-12) vs exhaustive (0): 80 left bands dropped over
  k, kept transitions 3811 -> 651 (3800 -> 640 since CRPA-FD-GUARD, ADR 0063 amendment 2026-11-30), U/V 3.6e-16 relative (gate 1e-10);
  the gap-floor guard rejects through the CLI.
- Collinear free-moment FD: two channels; fixed-moment FD rejects; crpa
  spin and FD-on-wannier90 reject; bands keeps rejecting FD.
- Loewdin gauge written by `subspace` (`write_gauge = true`) and imported
  next to a `wannier-export` of the same 12 bands: crpa tensors, every
  Kanamori/Hubbard number and U(i w) on 5 frequencies equal the
  atomic-projection route (max relative difference 0, gate 1e-12).
- Insulator outputs byte-identical to d300f7ed (subspace atomic, window,
  collinear, wannier90 import, crpa grid, wannier-export, dielectric: 42
  files; only `progress.jsonl` time stamps differ), except the crpa record
  of the default bare-sphere clip (`settings.ecut_bare_ha` 1e-9 relative
  lower and `crpa_fingerprint`; ADR 0063 amendment item 6); the crpa
  tensors and CSV files are bit-identical.

## SrVO3 t2g on dev08 (inputs: `srvo3-t2g-static.toml`, `srvo3-t2g-grid.toml`)

Cubic a = 3.84 Angstrom, PseudoDojo nc-sr-04 PBE standard `Sr.upf`,
`V.upf`, `O.upf` (from `nc-sr-04_pbe_standard_upf.tgz`; not committed;
record their SHA-256 from `crpa.json` `pseudopotentials`), 41 electrons,
Fermi-Dirac 0.0025 Ha, 90 Ry, SCF 4x4x4, subspace/cRPA mesh 4x4x4, t2g
on V by `band_range = [21, 23]`, 120 bands, `ecut_chi_ha = 4.0`, bare
sphere `density`, `weighted`, `madelung`.

Mac smoke (2026-11-29, release, one rank, default `scf.threads` = 1; NOT evidence,
reduced settings: 60 Ry, subspace/cRPA mesh 2x2x2, 40 bands, ecut_chi 2.0
Ha; same UPFs): FD SCF 14 iterations 36 s; subspace 140 s in total (dense
NSCF about 13 s per k at about 3000 plane waves); crpa 253 s in total
(SCF, the subspace NSCF and the crpa NSCF again, chi0 about 10 s for
37875 kept transitions). t2g isolated per k: e(24) - e(23) >= 0.35 eV,
e(21) - e(20) >= 1.50 eV; but the t2g range (-0.12 to +2.40 eV rel. E_F)
overlaps the e_g range (from +2.16 eV) across k, hence `band_range`, not
`window_ha`. Smoke values (2x2x2, low cutoff; not physics): bare UU 15.72
eV, static screened UU 3.31 eV, U 4.16, U' 2.89, J 0.62 eV; M0 defect
8.9e-16, Loewner margin -7.8e-18, Hermiticity 9e-17.

Cost estimate for the inputs (scaled from the smoke, uncertain by about a
factor 2): plane waves about 5500 (x1.8), dense EVD x6 per k, 64 k:
about 5200 s of dense NSCF per pass on the Mac, two passes per crpa run
(subspace and crpa); chi0 about 64 x 64 x left x right pair densities
with a density grid of about 45^3 (about 0.5 ms each on the Mac). With
Fermi-Dirac without a floor, `left` is every band with f > 0 (tails reach
about 745 theta = 1.9 Ha above E_F, so nearly all 120 bands): about 49 M
pair densities, about 7 h on the Mac. With the default occupation floor
(f > 1e-12, ADR 0063 amendment item 7) the left list stops after the t2g
bands. Measured on the Mac smoke (2x2x2, 40 bands): 133 left bands dropped
over the 8 k points (16.6 per k, about 39 -> 23 left bands per k), kept
transitions 37875 -> 29278, neglected-weight bound 7.9e-13, static U, J,
UU changed by 1.2e-13, 7e-16, 1.5e-13 relative against `occupation_floor
= 0`. For the inputs (120 bands) that is about 23 instead of about 119 left
bands: about 9 M pair densities, about 1.4 h on the Mac. Serial total
about 4 h (2 x 1.4 h NSCF + 1.4 h chi0). On dev08 with 8 ranks (units
dealt round robin): expect about 30 to 60 min for the static run
(grid adds the per-frequency GEMM, small next to the pair FFTs). Start
with a quick check at `ecutwfc_ry = 60`, `bands = 60` (about 15 to 30 min
on 8 ranks) before the full input.

```sh
# dev08, through the master session; build with MPI as for R3.
cargo build --release -p dft-cli --features mpi
B=$PWD/target/release/baandi; R=tests/reference/response/crpa
mkdir -p run-srvo3 && cp $R/srvo3-t2g-static.toml $R/srvo3-t2g-grid.toml run-srvo3/
cp <pseudodojo nc-sr-04 PBE standard>/{Sr,V,O}.upf run-srvo3/ && cd run-srvo3
sha256sum Sr.upf V.upf O.upf
mpirun -np 8 $B subspace srvo3-t2g-static.toml --output-dir subspace   # check window_bands_1based = [21,22,23] at every k
mpirun -np 8 $B crpa srvo3-t2g-static.toml --output-dir static
mpirun -np 8 $B crpa srvo3-t2g-grid.toml --output-dir grid             # static entry must equal the static run bit for bit
```

Record per run: `crpa.json` (settings, `summary.fermi_level_ha`,
`fermi_edge_fraction`, `transitions`, Loewner and symmetry defects, the
static and U(i w) reductions), `crpa_kanamori.csv`, wall times, rank and
thread counts, host, UPF SHA-256, commit. Series after the first run:
bands 120 -> 200, ecut_chi 4 -> 6 Ha, mesh 4^3 -> 6^3 (SCF mesh kept
>= the subspace mesh). Published sanity values (not an oracle): Vaugier,
Jiang, Biermann PRB 86, 165105 (2012) Table III t2g U = 3.2 eV, J = 0.44
eV (different code, Wannier functions and pseudopotentials).
