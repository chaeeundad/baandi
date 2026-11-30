# ACWF equation-of-state verification harness

Harness for running BAANDI on the verification set of the AiiDA common workflows (ACWF)
paper and comparing it with the all-electron reference:

> E. Bosoni et al., "How to verify the precision of density-functional-theory implementations
> via reproducible and universal workflows", Nat. Rev. Phys. 6, 45 (2024),
> doi:[10.1038/s42254-023-00655-3](https://doi.org/10.1038/s42254-023-00655-3),
> arXiv:[2305.17274](https://arxiv.org/abs/2305.17274). Data: Materials Cloud Archive 2023.81,
> doi:[10.24435/materialscloud:s4-3h](https://doi.org/10.24435/materialscloud:s4-3h).

The set has 960 cubic crystals. Unaries are X in fcc, bcc, sc and diamond. Oxides are X2O, XO,
X2O3, XO2, X2O5 and XO3, for X = H to Cm. The reference is the average of WIEN2k and FLEUR
(`results-<set>-verification-PBE-v1-AE-average.json`).

No ACWF data, pseudopotential or BAANDI output is committed here. The harness records URLs and
SHA-256 hashes in [`sources.json`](sources.json), and dev08 downloads the files. The metrics and
the fit are implemented from the paper's equations; no code of the ACWF scripts was read or copied.

Status: harness only. No BAANDI protocol run has been made yet; see the pilot plan below.

## Files

| File | Purpose |
| --- | --- |
| `fetch_data.py` | Copies the XSF structure sets and reference JSON files from the Materials Cloud zip (`--from-zip`) or from the pinned GitHub commit (`--from-github`) into `DATA/xsf/{unaries,oxides}` and `DATA/reference`, and checks every SHA-256 against `sources.json`. |
| `make_inputs.py` | Writes one BAANDI input per system and volume (compact `[structure]` form), `inputs-manifest.json` (every choice and hash) and `jobs.txt`. |
| `run_eos.sh` | Runs one MPI job per input on dev08, writes `out/{results.json,rc,wall_s,stdout.log,stderr.log}`, resumes, and writes signal files. |
| `analyze.py` | Collects F = E - TS, fits Birch-Murnaghan, and computes epsilon, nu and Delta against the AE average and the published PseudoDojo runs. Writes JSON, CSV, an ACWF-format result file and an SVG. |
| `acwf_common.py` | Shared code: XSF reader, k-mesh rule, BM fit, metrics, constants. |
| `test_acwf.py` | Unit and end-to-end tests on synthetic data, plus an optional refit of published data. |
| `sources.json` | URLs, licenses and SHA-256 of the archive, the 960 XSF files, the reference and comparison files, and the UPF archive. |
| `pseudodojo-nc-sr-04-pbe-standard-hints.json` | PseudoDojo v0.4 PBE standard cutoff hints (low/normal/high, Ha) for the 72 elements, extracted with attribution (CC BY 4.0) from `standard.djson` at a pinned commit. |

## Protocol: what matches the paper and what differs

| Item | ACWF paper (reference and PseudoDojo runs) | This harness | Match |
| --- | --- | --- | --- |
| Structures | `xsfs-*-verification-PBE-v1`, central volume V~0 per system | the same XSF files (hash-checked) | same |
| Volumes | 7 points, 0.94, 0.96, ..., 1.06 x V~0 | the same; the lattice is scaled by s^(1/3) and the fractional coordinates are kept | same: the volumes equal the published QE eos_data volumes to 1.7e-13 relative |
| Functional | PBE | `[xc] functional = "pbe"` | same |
| Spin | non-magnetic | spin-unpolarized (no `[spin]`) | same |
| Smearing | Fermi-Dirac, 0.0045 Ry (paper Box 3, "used in all cases"; not Marzari-Vanderbilt) | `[occupations] mode = "fermi_dirac"`, `smearing_ha = 0.00225` | same. BAANDI has only Fermi-Dirac, which is what the protocol prescribes |
| Fitted quantity | free energy F = E - TS | `thermodynamics.free_energy_ha` | same |
| k points | Gamma-including MP mesh, linear spacing at most 0.06 1/Angstrom (2 pi included) on the smallest volume, same mesh for all 7 volumes | n_i = max(1, ceil(round(\|b_i\|/0.06, 5))) on the 0.94 cell, `kshift = [0,0,0]`, `[symmetry] mode = "auto"` for reduction | same rule. The rounding guard follows the AiiDA k-points-from-distance convention |
| Pseudopotentials | AE: none. PseudoDojo runs: nc-sr-04 PBE standard (QE: UPF, plain and "trim"; ABINIT: psp8) | nc-sr-04 PBE standard UPF, unmodified (`nc-sr-04_pbe_standard_upf.tgz`) | same as QE's untrimmed set. The trimmed UPF variant is not built (see "Known pseudopotential issue") |
| Cutoff | PseudoDojo runs: the "high" hint (paper S13.6) | max over species of the `high` hint, x 2 for Ry, constant over the 7 volumes (`--cutoff-level normal` available) | same rule. BAANDI has no separate density cutoff; its density grid is alias-free for the 2 G_max sphere, the NC equivalent of ecutrho = 4 x ecutwfc |
| SCF stop | code-dependent | BAANDI default: standard stop rule 5e-9 Ha with fixed-point verification | BAANDI's own rule |
| Fit | third-order BM (Eq. 1), non-iterative fit | least-squares cubic in V^(-2/3) (exact for BM data), closed-form V0, B0, B1 | same model |
| Metrics | epsilon (Eq. 5), nu (Eq. 7: weights 1, 1/20, 1/400, prefactor 100), Delta (Eq. 3), over [0.94, 1.06] x V~0, curves aligned at their minima | the same, with V~0 = XSF cell volume (`--range-center mean-v0` to use the mean of the two V0) | implemented from the paper's equations |
| Classes | excellent: epsilon <= 0.06 or nu <= 0.10. good: <= 0.20 / <= 0.33. different: > 1.0 / > 1.65 (paper S7) | the same; the band between good and different is called "intermediate" | same thresholds |

Elements: PseudoDojo nc-sr-04 standard covers 72 of the 96 elements. It has no Ce to Yb
(La and Lu are included), At, Fr, Ra, or Ac to Cm. `make_inputs.py` skips these 24 elements and
lists them, which leaves 288 unaries and 432 oxides (720 systems, 5040 inputs).

What a result does and does not mean. A comparison with the AE average measures the whole
chain: BAANDI plus the PseudoDojo pseudopotential plus the cutoff. The pseudopotential error is
the same as in the published PseudoDojo runs. A comparison with the published QE and ABINIT
PseudoDojo results (same pseudopotentials, same structures, same protocol) isolates the code.
`analyze.py` therefore reports BAANDI against the AE average, against each published
PseudoDojo run, and each published run against the AE average.

### Known pseudopotential issue (paper S14)

The paper found that Cu, Zn and Ne differ between codes when the PseudoDojo UPF files are used
as distributed. It traced this to the long-range part of the potential on the UPF radial mesh,
which runs to about 10 Bohr. For its tables marked "trim", the mesh was truncated at 6 Bohr,
like the psp8 files. Running `analyze.py` on the published files gives, for the 66 pilot
systems (this harness, reference data only, no BAANDI run):

| Published run vs AE average (pilot, 66 systems) | epsilon median / max | nu median / max | nu classes |
| --- | --- | --- | --- |
| QE 7.0, PseudoDojo 0.4 UPF (untrimmed) | 0.083 / 1.181 | 0.131 / 2.312 | 24 excellent, 28 good, 9 intermediate, 5 different (Cu) |
| QE 7.0, PseudoDojo 0.4 UPF "trim" | 0.056 / 0.279 | 0.088 / 0.435 | 38 excellent, 22 good, 6 intermediate |
| ABINIT, PseudoDojo 0.4 psp8 | 0.053 / 0.279 | 0.086 / 0.435 | 37 excellent, 23 good, 6 intermediate |

The same comparison over all 720 runnable systems gives median nu 0.168 (untrimmed QE),
0.145 (trim) and 0.141 (ABINIT). BAANDI reads the untrimmed UPF files. Its Cu and Zn results
therefore have to be read against both QE variants. The pilot includes Cu and Zn for this
reason. Building a trimmed UPF set for BAANDI is a follow-up that depends on the pilot result.

## How the harness was checked (Mac, 2026-11-30)

- `python3 -I tests/reference/acwf/test_acwf.py`: 14 tests, OK. These cover exact BM data at
  three parameter sets, recovered to 1e-9 relative; B0 and B1 against finite differences of the
  BM function; a constant shift that moves only E0; and a fit that has no minimum, which is
  refused. The metrics are checked as follows: identical curves give 0; nu matches
  hand-computed values (V0 +1 %: 100 x 0.01/1.005); for an energy-scaled curve, Delta and
  epsilon match closed forms with moments from an independent Gauss-Legendre quadrature, and
  epsilon does not change under per-atom normalization. The mean energy is checked against
  analytic integration. The XSF reader is tested with atomic numbers and with symbols, and the
  k rule on hand cases (Si diamond at 0.94 gives 34x34x34). `make_inputs.py` and
  `analyze.py` also run end to end in a temporary directory.
- `ACWF_REFERENCE_DIR=DATA/reference python3 -I tests/reference/acwf/test_acwf.py` also refits
  every published `eos_data` set. That covers the QE untrimmed, QE trim and ABINIT PseudoDojo
  files, 2160 fits in all. The fit reproduces the published `BM_fit_data` with a largest
  relative difference of 5.5e-11 (V0), 4.5e-7 (B0) and 2.5e-7 (B1).
- `fetch_data.py --from-github`: 960 XSF files and the reference files fetched; all hashes match.
- `baandi validate` (debug build, branch base `b3f15500`) accepted generated inputs for
  Si-Diamond, Cu-FCC, Mg-XO2 and Al-X2O5. Examples: Si-Diamond at 0.94 has a 34^3 mesh with
  1059 irreducible points, 48 Ry and a 32^3 FFT; Mg-XO2 has a 38^3 mesh with 1440 points and
  96 Ry; Al-X2O5 has 14 atoms, a 22^3 mesh with 364 points and 96 Ry.
- A mechanism-only Mac run (Al-FCC at 20 Ry with a coarse 0.4 1/Angstrom mesh, so not the
  protocol) went through `run_eos.sh` (no MPI), `results.json` and `analyze.py`. The volume read
  back from `results.json` matched the manifest to 4e-16. These numbers are not evidence and
  are not recorded.

## Running on dev08

Placeholders: `REPO` is a checkout of branch `orch/acwf-harness`, `ZIP` is the Materials Cloud
`ACWF-verification-data-and-scripts.zip` (sha256 `b9225579...9242`), `SIG` is the shared
signal directory, and `W` is a work directory with a few GB free per running job.

```sh
set -euo pipefail
cd $REPO
cargo build --release -p dft-cli --features mpi          # BAANDI binary with MPI
W=/data/sig-dft/acwf; mkdir -p $W/pseudo
# 1. data and pseudopotentials (hash-checked; the UPF archive hash is in sources.json)
python3 -I tests/reference/acwf/fetch_data.py --from-zip $ZIP --out $W/data
curl -L -o $W/pseudo/nc-sr-04_pbe_standard_upf.tgz http://www.pseudo-dojo.org/pseudos/nc-sr-04_pbe_standard_upf.tgz
echo "603d7f07d364b60b321aa5c8eb0ae809aab339c3e884e4b62f31c35370991067  $W/pseudo/nc-sr-04_pbe_standard_upf.tgz" | sha256sum -c
tar xzf $W/pseudo/nc-sr-04_pbe_standard_upf.tgz -C $W/pseudo
# the published comparison runs (same pseudopotentials) if the zip lacks them:
python3 -I tests/reference/acwf/fetch_data.py --from-github --out $W/data-gh && cp $W/data-gh/reference/*.json $W/data/reference/
# 2. smoke: 3 systems x 7 volumes (Si-Diamond, Al-FCC, Mg-XO)
python3 -I tests/reference/acwf/make_inputs.py --data $W/data --pseudo-dir $W/pseudo --out $W/smoke --smoke
target/release/baandi validate $W/smoke/unaries/Si-Diamond/v0_s0.94/input.toml | tail -2   # check memory estimate
BAANDI=$REPO/target/release/baandi NP=8 SIG_DIR=$SIG TASK_ID=acwf-smoke \
  bash tests/reference/acwf/run_eos.sh $W/smoke
python3 -I tests/reference/acwf/analyze.py --run $W/smoke --reference-dir $W/data/reference
# 3. pilot: 11 elements, 66 systems, 462 inputs (only after the smoke is clean)
python3 -I tests/reference/acwf/make_inputs.py --data $W/data --pseudo-dir $W/pseudo --out $W/pilot --pilot
BAANDI=$REPO/target/release/baandi NP=8 SIG_DIR=$SIG TASK_ID=acwf-pilot \
  bash tests/reference/acwf/run_eos.sh $W/pilot
python3 -I tests/reference/acwf/analyze.py --run $W/pilot --reference-dir $W/data/reference
```

`run_eos.sh` runs `mpirun -np $NP --map-by core --bind-to core baandi run input.toml --output-dir out`
for one job at a time. A rerun skips jobs whose `out/rc` is 0; use `RETRY_FAILED=1` to retry the
rest. `JOBS=k` runs k jobs at once, and then `MPI_ARGS` must keep them off each other's cores.
It writes `run-record.txt` (binary SHA-256, version, host, load before and after) and the signal
files `$SIG/<TASK_ID>.started`, then `.done` or `.failed` (one line: time, rc, result path,
failure count). Write `dev08.idle` as usual when the queue is empty.

To report back: `RUN/analysis/acwf-summary.json`, `acwf-metrics.csv`, `acwf-summary.svg`,
`results-*-verification-PBE-v1-baandi.json`, `inputs-manifest.json`, `run-record.txt`, the list of
failed jobs with the tail of their `stderr.log`, and the wall time per job (`out/wall_s`). Raw
outputs stay on dev08. When accepted, the summary, CSV and SVG are committed under
`tests/reference/acwf/<date>-<subset>/` with the BAANDI commit. The README results block then
follows the README rules (generator script, translations).

## Pilot plan

1. **Smoke**: 3 systems, 21 jobs. Si-Diamond, Al-FCC (metal) and Mg-XO (oxide, 96 Ry). Checks:
   every job exits 0, every SCF converges, the memory per rank fits, and the volume from
   `results.json` matches the manifest. `baandi validate` estimates the array payload for all k
   points at 0.8 GB (Si-Diamond), 2.4 GB (Mg-XO2) and 5.3 GB (Al-X2O5, full set). These figures
   are orbital payload only, not peak RSS. Measure the RSS per rank in the smoke run before
   choosing NP and JOBS.
2. **Pilot**: Li, Na, Mg (s), Al, Si, S (p), Ti, Cu, Zn, Mo, Ag (d). That is the 4 unary
   structures plus XO and XO2: 66 systems, 462 jobs. Cutoffs run from 48 Ry (Si) to 104 Ry (Cu,
   high hint). Meshes run from 25^3 to 53^3 (protocol 0.06 1/Angstrom, reduced by the full
   cubic group).
   Read the results in this order:
   (a) BAANDI against QE untrimmed and ABINIT PseudoDojo (the code check, same pseudopotential).
   (b) BAANDI against the AE average, next to the published PseudoDojo rows in the table above.
   (c) Cu and Zn, against QE untrimmed and against QE trim.
   Criteria, fixed before the run: against ABINIT PseudoDojo, nu <= 0.10 (excellent) on every
   pilot system except Cu and Zn. Every row is reported, including failures. A
   miss is traced in the order of AGENTS.md (units, FFT normalization, G = 0, projectors, double
   counting, XC) before any tolerance is changed.
3. **Full set**: 720 systems, 5040 jobs, only after the pilot passes. Plan memory for the large
   oxides (X2O5 and X2O3 have 10 to 14 atoms at 96 Ry or more). The 24 elements without a
   PseudoDojo standard pseudopotential stay out, and the summary reports them as skipped.

## Limits

- The verification covers BAANDI together with PseudoDojo nc-sr-04 at the high hint. It does
  not cover other pseudopotential libraries, and it makes no claim about agreement with
  experiment, which the paper also excludes.
- Magnetic configurations are out of scope, as in the paper's main set.
- Untrimmed UPF files only, for now (see S14 above).
- The integration range uses V~0 = the XSF central volume, as stated in the paper. If another
  ACWF implementation centers it differently, epsilon and Delta change slightly; nu does not.
