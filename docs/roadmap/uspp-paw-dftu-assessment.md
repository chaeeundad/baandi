# DFT+U with ultrasoft (USPP) and PAW datasets: assessment (stage S5-DFTU)

Status: **assessment only, 2026-12-14** (base `origin/main` `70e79fac`). No code,
no tolerance change, no guard lifted. Ticket: [`tickets/USPP-PAW-DFTU.md`](../../tickets/USPP-PAW-DFTU.md).
Owner instruction: DFT+U on USPP/PAW is assessed separately as stage S5, not
bundled with other S5 lanes, and the existing guards are not weakened.

Sources: ADR 0067 decision 10 (`docs/decisions/0067-uspp-paw.md:69-76`) and its
S2c-S4c amendments; design `docs/roadmap/uspp-paw-design.md` §9 (row "DFT+U",
line 380); ADR 0066 and `docs/roadmap/dftu-design.md` (§3, §5.3, §8, §10,
§11.3); tickets DFTU-1, DFTU-2; `docs/research/hubbard-formal-verification-map.md`;
`tests/reference/hubbard/`; code cited below. QE behaviour is taken only from
public documentation and method papers (Cococcioni and de Gironcoli, PRB 71,
035105 (2005); Timrov et al., PRB 102, 235159 (2020)); no QE source was read.
Note: ADR 0067 and design §9 cite "ADR 0066 §5.3"; the section is
`dftu-design.md` §5.3 (ADR 0066 decision 4).

## 1. What exists today

### 1.1 DFT+U (norm-conserving only)

| Item | State on `main` | Where |
| --- | --- | --- |
| Functional | Dudarev `U_eff`, FLL contained, `U_eff < 0` rejected | `dft-physics/src/hubbard/energy.rs`, ADR 0066 d.1 |
| Projectors | `atomic` and `ortho-atomic` (Loewdin of the full AO set per k, singular guard 1e-10) from UPF `PP_CHI`, `l <= 3`, chi scaled to unit **plain** radial norm, input norm required within 1e-6 | `hubbard/projectors.rs:64-118, 210-272`, `hubbard/mod.rs:37-39` |
| Operator | `HubbardOperator<P: ProjectorSpace>`; the trait already carries a metric `M` (`project_into = Phi^H M x`, `expand_add: y += M Phi w`); only `PlaneWaveProjectors` (`M = I`) exists | `hubbard/operator.rs:1-60` |
| Drivers | reference spin/FD driver only (`electronic`, `electronic_map`); unpolarized insulators run as zero-moment collinear; `k_map` and real-Gamma reject; no k pools | ADR 0066 implementation amendment; `refscf/hubbard.rs`, `electronic.rs:1171` |
| Solver hook | `MapOperator::{Plain, Hubbard(WithHubbard)}` wraps the NC `DistributedComplexHamiltonian` only | `refscf/hubbard.rs:265-360` |
| Mixing | joint Broyden block, weight `abs(U_eff)` (Ry), `lagged` A/B | `refscf/metric.rs:193`, `broyden.rs:202` |
| Symmetry | `D^l(R)` group average of `n` | `hubbard/rotation.rs` |
| Forces | released for serial NC pure-PW active-U (PR #208, merged) | `forces.rs:741-791, 797-893, 2131-2137` |
| Stress | released for serial NC pure-PW fixed-occupation active-U with fixed-point verification (PR #261, merged) | `stress.rs:735-791` |
| Lean H1-H6 | **not on main** (no `Hubbard.lean`; map says "full Lean proof pending" for every item) | `docs/research/hubbard-formal-verification-map.md` |
| QE 7.6 level-2 (NiO, MnO, FeO/CoO, ZnO, SrVO3) | **not executed**; same-projector protocol only proposed | `tests/reference/hubbard/README.md:6`, `serial-readiness/qe-normalization-proof.md:4` |

Active DFT+U lanes of other agents (read only, `gh pr view`): #255 (draft,
PW+AO collinear frozen-`V_U` bands/DOS/NSCF and opt-in pure-PW parity), #230
(draft, frozen Hubbard NSCF), #243 (draft, PW+AO active-U forces/stress/relax),
#262 (docs/README status for #208/#261). Files they touch that this work also
needs: `refscf/hubbard.rs`, `electronic.rs`, `electronic_map.rs`, `api.rs`,
`nscf.rs`, `stepper.rs` (#255, #230); `forces.rs`, `stress.rs` (#243);
`dft-cli/src/{config,run,preflight,relax}.rs` (#255, #243).

### 1.2 USPP/PAW machinery that DFT+U would reuse

`S(k) = 1 + sum |beta> q <beta|` with SPD check (`ScfError::NonPositiveOverlap`),
generalized Davidson (`dft-solvers/src/ref_davidson_generalized.rs:53-75`,
`apply_h_and_s_block`, `apply_s_block`), `OverlapOperator::projections`
(`dft-physics/src/uspp/overlap.rs:292`), `D^eff = D^0 + int V_eff Q (+ D^PAW)`,
becsum, dual grid, PAW one-centre layer with joint `rho_ij` mixing
(`metric.rs:204`, `broyden.rs:219`: the PAW block reuses the Hubbard block
appender), collinear spin on `electronic` (S3), forces and stress with the
`(D^eff - eps q)` kernel (S4a/S4b, QE 7.6 oracles S4c), Lean L1-L5 built.
The augmented UPF reader parses `PP_PSWFC`/`PP_CHI` for USPP and PAW files
(`dft-upf/src/upf2.rs:910-958`), so the Hubbard orbitals are available.

### 1.3 Guards that reject USPP/PAW + `[hubbard]` today (all stay in force)

| # | Site | Message |
| --- | --- | --- |
| G-a | `dft-cli/src/config.rs:2830, 2839-2841` (`validate_uspp_scope`; called from `run.rs:2197`, `preflight.rs:715`, `relax.rs:1182`, `bands.rs:256`) | `hubbard: [hubbard] is not supported with ultrasoft (USPP) and PAW pseudopotentials in USPP-S3 (stage S4/S5)` |
| G-b | `dft-engine/src/refscf/uspp.rs:111-112` (`validate`, called from `refstart.rs:2798`) | `USPP (S2): DFT+U is not supported with ultrasoft pseudopotentials (stage S5)` |
| G-c | `dft-engine/src/refscf/electronic.rs:1201-1206` | `PAW (S3): DFT+U, external traces and REFSCF_SPIN_PULAY are unsupported with PAW datasets` |
| G-d | `dft-engine/src/model/options.rs:214-217` (dual grid) | `dual density grid (ecutrho_ry > 4 * ecutwfc_ry or smooth_fft_grid) is not supported with DFT+U in USPP-S2a` |
| G-e | `dft-cli/src/run.rs:2382-2395` | `hubbard forces: requires norm-conserving datasets; USPP/PAW remain unqualified` and `hubbard stress: requires norm-conserving datasets; USPP/PAW remain unqualified` |
| G-f | `dft-engine/src/forces.rs:762-771` (`uspp::active` at 763) | `observables.forces: active-U requires serial NC pure PW without symmetry, solvation or embedding; other routes remain gated` |
| G-g | `dft-engine/src/stress.rs:754-763` (`uspp::active` at 755) | `observables.stress: active-U requires serial NC fixed-occupation pure PW without symmetry, solvation or embedding; other routes remain gated` |
| G-h (implicit) | `dft-physics/src/hubbard/projectors.rs:91-95` | `{what}: int chi^2 dr = {norm} differs from 1 by more than 1e-6` (plain norm; expected to reject augmented `PP_CHI` whose normalization includes the augmentation charge, see 2.6) |

G-a names "USPP-S3" and "stage S4/S5", which is stale after S4; changing the
text is cosmetic and belongs to the stage that lifts the guard, not to this
assessment. Each stage below lifts exactly the guards it validates and leaves
the rest; G-h is replaced, not loosened (2.6).

## 2. Physics changes for `S != 1`

Notation: `Phi` the Hubbard AO columns at k (`N_pw x N_hub`), `S = S(k)`,
`psi` S-orthonormal (`psi^H S psi = 1`), `p = <phi | S | psi>`.

### 2.1 Projections and occupations

`n^{Is}_{mm'} = sum_k w_k sum_n f_nks <psi|S|phi_m'> <phi_m|S|psi>`, i.e.
`p = Phi^H S psi = (S Phi)^H psi`. Because `S` depends on geometry only, the
columns `S Phi` (or `S Phi~` for ortho-atomic) are formed **once per k per
geometry** through the existing `OverlapOperator` (one projector GEMM against
all augmented atoms' `beta`). The occupation accumulation, Hermitization,
symmetrization and the deterministic order of `dftu-design.md` §4.2 are then
unchanged: the existing `PlaneWaveProjectors` with columns `S Phi` gives
`project_into = (S Phi)^H x` bit-for-bit the same code. With `q = 0`,
`S Phi = Phi` exactly.

### 2.2 Hubbard term in `H c = eps S c`

`dE_U / d<psi| = S |phi> V <phi| S |psi>`, so
`V_U^s = sum_I sum_mm' S|phi_m> V^{Is}_mm' <phi_m'|S`, Hermitian and added to
`H` only (the `S` side of the generalized problem is unchanged). With columns
`S Phi`, `V_U` is the existing `HubbardOperator` (two GEMMs). New code: a
generalized wrapper around `DistributedGeneralizedComplexHamiltonian` that
adds `V_U X` to the `H X` half of `apply_h_and_s_block` and leaves `S X` and
`apply_s_block` untouched (counterpart of `WithHubbard`, `refscf/hubbard.rs:265`).
`KeptHx` is already off for both features. The generalized Davidson needs no
change: `V_U` is part of `H`, and eigenvalues include it, which the S4 force
kernel `(D^eff - eps q)` then uses automatically (2.7).

### 2.3 Ortho-atomic with the S metric

`O(k) = Phi^H S Phi` over the **full** AO set of all atoms,
`Phi~ = Phi O^{-1/2}`, so `Phi~^H S Phi~ = 1` (Timrov et al. 2020 define the
USPP/PAW case this way). The operator columns are `S Phi~`. The existing
`hubbard_columns` (`projectors.rs:210`) forms `O = Phi^H Phi`; it needs a
metric argument (`O = Phi^H (S Phi)`, same EVD, same 1e-10 singular guard) and
the orthonormality diagnostic becomes `max |Phi~^H S Phi~ - 1|` (gate 1e-12).
With `Phi~` S-orthonormal and `psi` S-orthonormal, `0 <= n <= 1` holds again
(Lean H7 below). `atomic` keeps raw `Phi`; excursions outside [0, 1] are
reported, never clipped (ADR 0066 owner decision 1).

### 2.4 Energy and double counting

`E = E_KS[USPP/PAW] + E_U[n_out]`; the Dudarev expression contains the FLL
double counting, independent of the dataset class. Band form and
Harris-Foulkes keep their ADR 0066 d.6 form in terms of `n_in`, `n_out`
(`Re Tr[V(n_in) n_out]` subtracted once) and add to the L3/L4 ledger of the
augmented density and PAW one-centre terms; `R_U = -(U_eff/2)||n_out - n_in||_F^2`
is still exact. No cross term exists between `E_U` and the PAW one-centre
energies (the QE-style projector acts on pseudo-wavefunctions through `S`),
so `EnergyAudit.hubbard` and `EnergyAudit.paw` are independent additive
records. Gate: the band-form and Harris-Foulkes totals agree at convergence
to the stated class.

### 2.5 Joint mixing

The Broyden vector becomes `[rho(G) | n^{Is} (weight abs(U_eff), Ry) | rho_ij^{I,s} (weight 2 max K^AE, Ry)]`.
The appenders are already generic (`metric.rs:193-206`, `broyden.rs:202-221`);
what is new is the slicing of the mixed vector in `electronic.rs` (two
non-density blocks in a fixed order, both counted once on rank 0), and the
stop rule over the joint norm with the per-site `tau_n` check and the
Hubbard energy budget of ADR 0066 d.5 unchanged. Both `lagged` switches stay
(four A/B combinations); joint/joint is the default by the owner's
consistency rule (ADR 0067 owner decision 4).

### 2.6 Which orbital, and its normalization

- USPP and PAW: the pseudo-atomic `PP_CHI` of the file (QE-style, matches the
  QE oracle). For a dataset generated with the generalized atomic problem, the
  expected normalization is `<chi|S_atom|chi> = int chi^2 dr + sum_ij <chi|beta_i> q_ij <beta_j|chi> = 1`
  (same-`l` pairs), so the plain norm differs from 1 by the augmentation
  charge of that orbital and G-h would reject it. This is an expectation, not
  a measured fact: stage U0 measures both norms on every pinned file.
- Proposed rule (owner decision Q2): for augmented species the norm check and
  the one-time scaling use the generalized radial norm, with the same 1e-6
  tolerance (no relaxation); a file that fails it rejects by name; NC files
  keep the plain norm bit-identically.
- **U0 outcome (2026-12-14, `tests/reference/uspp-paw/dftu-u0-2026-12-14/`).**
  Measured on 59 channels of GBRV v1.x USPP and PSlibrary PAW files (Ni, Mn,
  Zn, Sr, V, O): the plain norm misses 1 by 3.7e-3 to 0.66 in every channel,
  so G-h would reject them all. GBRV: generalized norm within 9.6e-8 of 1
  (2.3e-12 with the stored `PP_Q`), all pass 1e-6. PSlibrary PAW: generalized
  norm off by up to 2.7e-4 and every 3d channel fails 1e-6 (Mn 6.6e-5,
  Ni 2.3e-4 / 6.3e-6, Zn 1.4e-5, V 2.7e-4), with `PP_Q` and `int Q^0 dr`
  agreeing to 1e-7. Q2 is decided for USPP (generalized norm, 1e-6); the PAW
  rule is a new owner decision recorded in the ticket (options A-C,
  recommendation B: one-time scaling to unit generalized norm with the
  deviation recorded, a pre-registered corrupt-file bound, and the QE U = 0
  occupation check).
- PAW alternative (not proposed first): projecting the all-electron partial
  waves through `rho_ij` inside the sphere (the convention of ABINIT and other
  PAW codes) is a different model with a different oracle; ABINIT 10.8.3 on
  dev08 cannot read the PSL UPF files (ADR 0067 S4c), so it has no oracle now.

### 2.7 Forces (`dp/dR`)

`p_m = <phi_m|psi> + sum_J sum_ij <phi_m|beta^J_i> q^J_ij <beta^J_j|psi>`, so
for a displacement of atom `I`:
1. Hubbard-atom AO motion: `S (dPhi/dR_I)` (existing `atomic_displacement`
   kernel, then `S`);
2. overlap motion: `(dS/dR_I) Phi` with `dS/dR_I = |dbeta^I> q <beta^I| + |beta^I> q <dbeta^I|`,
   nonzero for **every augmented atom**, also non-Hubbard neighbours
   (e.g. O in NiO);
3. ortho-atomic: `dO = dPhi^H S Phi + Phi^H dS Phi + Phi^H S dPhi`, then the
   unchanged Loewdin term `Y_ab = -[W^H dO W]_ab / (s_a s_b (s_a + s_b))` (H6).
The Hubbard force is `-sum w f 2 Re(p^H V dp)` (H5) with this `dp`. The
`-eps <psi|dS|psi>` Pulay term is already in the S4 kernel with eigenvalues of
the full `H` (Lean L5); a gate checks that the force pass uses the delivered
eigenvalues including `V_U`. No PAW one-centre force term arises for the
QE-style projector (the one-centre energy enters only through `D^PAW`).

### 2.8 Stress

Frozen-Miller strain of `S Phi` (and `O`): AO radial slope and harmonic
gradient (existing NC Hubbard stress kernel, `hubbard/stress.rs`), the
`Omega^{-1/2}` factor of both `Phi` and `beta`, and the strain derivative of
`beta` inside `S` (existing `projector_transform_slope` and `stress::harmonic`
of S4b). Fixed occupations first, as for NC (`stress.rs:770-774`).

## 3. Reuse and new code per crate

| Crate | Reuse unchanged | New or changed |
| --- | --- | --- |
| `dft-upf` | augmented reader with `PP_CHI` | none (norm probe is a read-only tool) |
| `dft-physics::hubbard` | energy, potential, occupations, rotation, `HubbardOperator`, `PlaneWaveProjectors`, Loewdin derivative | metric-aware `hubbard_columns` (`O = Phi^H S Phi`), generalized radial norm (new function, NC path untouched), `dp/dR` and strain kernels with the `dS` terms (new file, e.g. `hubbard/augmented.rs`) |
| `dft-physics::uspp` | `OverlapOperator`, `S` apply, derivative tables | an exported helper `apply S` / `dS/dR` to an AO block (if not already reachable) |
| `dft-engine::refscf` | USPP/PAW map, becsum, `D^eff`, PAW block | `Hubbard::new` takes the k operators' `S`; generalized `MapOperator` arm; mixed-vector slicing with both blocks; guards G-b, G-c, G-d lifted per stage |
| `dft-engine` forces/stress | S4 augmented passes, NC Hubbard passes | augmented Hubbard term and ledger release per class and projector type (G-f, G-g) |
| `dft-cli` | `[hubbard]`, outputs | G-a, G-e lifted per stage; `results.json` records the projector metric (`"S"` vs `"I"`) in the projector fingerprint |
| `formal/BaandiMath` | `UsppPaw.lean` L1-L5 | `Hubbard.lean` H1-H6 (DFTU-2, not yet on main) plus H7-H8 below |

Ownership conflict: every engine and CLI file of U1-U3 is open in #255, #230
or #243. New `dft-physics` files and the Lean module do not collide.

## 4. Staged plan with pre-registered gates

Common identical-condition rules: `dftu-design.md` §11.3 items 1-13, plus the
USPP/PAW conditions of ADR 0067 S4c (same UPF files and SHA-256, `ecutwfc`,
`ecutrho`, smooth and dense FFT grids, full k mesh with symmetry off on both
sides, bands, starting magnetization per label). QE 7.6 runs are remote
black-box runs on dev08 through the master session (signal files on the NFS
dir), with command, version, binary SHA-256, input and UPF SHA-256; no QE
source; no UPF committed; no number called "QE reference" otherwise.

### S5-U0 prerequisites and decisions (docs plus one read-only probe)

- Owner answers Q1-Q5 (section 6); ADR 0066 and ADR 0067 amendments record them.
- Pin datasets (indicative, final names fixed with SHA-256 in the dev08
  request): GBRV USPP Ni, Mn, Zn, O (PBE); PSlibrary 1.0.0 PAW Ni, Mn, Zn, O in
  LDA-PZ and PBE. A file without a `PP_CHI` 3d channel disqualifies its case.
- Probe (BAANDI parser only, on dev08/H200): per file and channel, plain and
  generalized radial norms; decides Q2 on data.
- Entry conditions for U1 engine wiring: NC DFT+U QE 7.6 level-2 G0-G5
  (DFTU-2) recorded and passing for at least NiO and ZnO; #255/#230/#243
  merged or closed.

### S5-U1 SCF energy (USPP and PAW, collinear and zero-moment, serial and G-distributed)

Scope: `electronic` driver, fixed and Fermi-Dirac, both projector types,
single and dual grid, symmetry off, no k pools (as NC DFT+U), no forces or
stress (G-e, G-f, G-g stay). Lifts G-a (SCF only), G-b, G-c, G-d.

| Gate | Threshold |
| --- | --- |
| `[hubbard]` absent or all `U_eff = 0` vs plain USPP/PAW run | bit-identical energy, density, `rho_ij`, eigenvalues, iteration count |
| `Q = 0` USPP + U vs NC + U (synthetic, skewed and slab cells) | `abs(dE) <= 1e-12 Ha`, `n` `<= 1e-10` (USPP-S2 gate class) |
| Equal-potential operator identity at `q = 0` | `V_U X` bitwise equal to the NC wrapper |
| `max abs(Phi~^H S Phi~ - 1)` (ortho-atomic) | `<= 1e-12`; occupation eigenvalues in `[-1e-12, 1 + 1e-12]` |
| Independent numpy oracle (extend `scripts/oracles/hubbard_matrix.py` with `S` from dumped `beta`, `q`) | `n` and `E_U` `<= 1e-12` |
| `E_U` central FD along Hermitian directions; orbital FD of `dE/d<psi| = S Phi V Phi^H S psi` | `<= 1e-10 Ha`; best `<= 1e-9` rel. with `h^2` trend |
| `V_U` Hermiticity | `<= 1e-13` rel. |
| `dE/dU_eff` vs FD | `<= 1e-6` |
| Band form vs Harris-Foulkes at convergence; `R_U` identity | strict class 1e-10 Ha; `<= 1e-14` rel. |
| joint/joint vs lagged variants, same fixed point | `<= 1e-10 Ha` |
| Single vs dual grid (`smooth_fft_grid` = dense) | `<= 1e-10 Ha` |
| Threads bit-identical; np 2/4 vs 1 | bitwise; `<= 1e-12` rel. |
| Per-site `tau_n`, energy budget (ADR 0066 d.5) | as DFTU-1 |
| Lean H7, H8 (below) | `scripts/check_lean.sh` PASS on dev08, exit code and toolchain recorded |
| QE 7.6 (NiO AFM-II, ZnO wurtzite, SrVO3 FD; GBRV USPP and PSL PAW; ortho-atomic primary, atomic secondary; `U = 0` and `U > 0`) | G0 eigenvalues `<= 1e-5 Ha` at U = 0; G1 U-induced energy `<= 1e-5 Ha`/cell (USPP and LDA PAW; PBE PAW recorded, per owner decision 2026-12-02); G2 `E_U <= 1e-5 Ha`; G3 occupation eigenvalues `<= 1e-4`, traces `<= 2e-4`; G4 moments `<= 1e-3 mu_B`; G5 gap `<= 0.01 eV`, edges `<= 1e-4 Ha` after the U = 0 offset; branch mismatch reported, not gated |

### S5-U2 forces

Scope: serial (as NC active-U, G-f), fixed and FD occupations, both projector
types; ledger entry `hubbard` released per class and projector type only after
its gates; `ortho-atomic` stays rejected if its Loewdin `dS` term fails while
`atomic` may be released. Lifts G-e (forces) and G-f for augmented runs.

| Gate | Threshold |
| --- | --- |
| Term-isolated frozen-orbital FD, separately for AO motion, `dS/dR` of a displaced non-Hubbard augmented neighbour, and the ortho-atomic `dO` | `<= 1e-8` rel. on the Richardson value, `h^2` trend (owner decision 2026-12-07) |
| `dX` vs FD of `O^{-1/2}` with the `S` metric | `<= 1e-10` rel. |
| Full-SCF central FD | synthetic `<= 1e-6 Ha/Bohr`; real `<= 1e-4 Ha/Bohr`, uncertainty `<= 1/3` cap |
| Net force | equals `-dE/d(rigid translation)` within its FD error (ADR 0067 S4a owner decision) |
| `U_eff = 0` | force record bit-identical to the S4 USPP/PAW force |
| Lean H8 force part | PASS (as above) |
| QE 7.6 G6 (one O displaced 0.05 Bohr in NiO and ZnO, USPP and PAW) | `<= 1e-4 Ha/Bohr` per component, sign and unit conversion verified first |

### S5-U3 stress

Scope: serial, fixed occupations (as NC, G-g); lifts G-e (stress) and G-g for
augmented runs. Relaxation stays rejected until a separate decision.

| Gate | Threshold |
| --- | --- |
| Term-isolated strain FD (isotropic and shear), including `beta` strain inside `S` | `<= 1e-8` rel. (Richardson) |
| Full-SCF strain FD | synthetic `<= 1e-7 Ha/Bohr^3`; real `<= 1e-5 Ha/Bohr^3`; antisymmetric part `<= 1e-10` |
| `U_eff = 0` | stress bit-identical to S4b |
| QE 7.6 G7 (NiO, ZnO at input cell and 0.5 % shear) | `<= 1e-5 Ha/Bohr^3` after sign (QE compression-positive) and kbar conversion |

### Later, separate tickets (not planned here)

Relaxation with augmented U, crystal symmetry (needs spin-polarized USPP/PAW
symmetry first), k pools, MPI derivatives, augmented frozen-`V_U` NSCF (after
#255/#230), checkpoints, U from cRPA (`u_source`) on augmented runs, the PAW
one-centre projector model.

### Lean obligations (formal policy 2026-11-28)

Prerequisite: H1-H6 of DFTU-2 (not yet on main). New, consequential items only:
- **H7 (generalized compression).** If `S` is Hermitian positive definite,
  `Phi~^H S Phi~ = 1` and `rho = sum f psi psi^H` with `psi^H S psi = delta`,
  `0 <= f <= 1`, then `n = Phi~^H S rho S Phi~` satisfies `0 <= n <= 1`
  (reduces to H3 via `S^{1/2}`). Rust: S-orthonormality gates of the Davidson
  and of `Phi~`.
- **H8 (generalized Hubbard derivative).** For `p(lambda) = Phi(lambda)^H S(lambda) psi(lambda)`,
  `d E_U = sum f 2 Re(p^H V dp)` with `dp = dPhi^H S psi + Phi^H dS psi + Phi^H S dpsi`;
  at fixed `psi` the `dpsi` part vanishes from the force through L5
  (generalized Hellmann-Feynman with `V_U` inside `H`). Composition of H5 and
  L5; Rust: the U2 kernels.
Each gets a row in `docs/research/hubbard-formal-verification-map.md`;
floating-point, PW truncation and SCF tolerance stay with the numerical gates.

## 5. Effort (implementer days, plus orchestrator review)

| Stage | Implementer | dev08/remote wall |
| --- | --- | --- |
| U0 | 1-2 (docs, probe, request) | under 1 h |
| U1 | 7-10 | 1-2 days (QE + BAANDI, 4-5-atom cells, dual grid) |
| U2 | 4-6 | 0.5-1 day |
| U3 | 3-5 | 0.5 day |
| Lean H7-H8 | 2-3 (after H1-H6) | about 1 h build |

Total about 17-26 implementer days. Not counted: DFTU-2 QE level-2 and H1-H6,
which are prerequisites owned by the DFT+U lane.

## 6. Risks and open questions for the owner

Risks:
- No NC DFT+U QE oracle exists yet; an augmented mismatch could not be traced
  to the projector, the dataset or the NC Hubbard core. Hence the U0 entry
  condition.
- `PP_CHI` normalization differs between dataset families (GBRV, PSlibrary);
  a wrong norm moves `n` at the 1e-2 level, far above G3.
- Whether QE 7.6 delivers ortho-atomic forces and stress on USPP/PAW is
  checked as a black-box run; if it rejects, those cases gate on `atomic`
  only and the ortho-atomic augmented derivatives rest on FD gates alone.
- PBE PAW total energies carry the known one-centre offset (owner decision
  2026-12-02); U-induced differences mostly cancel it, but G1 is gated only
  for USPP and LDA PAW.
- Branch selection in AFM oxides (FeO, CoO): fingerprints are compared before
  any gate (dftu-design §11.3 item 12).
- File collisions with #255/#230/#243 (section 3).

Open questions:
- **Q1** Projection type first: both in U1 with ortho-atomic primary (BAANDI
  default, recommended) or atomic only first.
- **Q2** (owner accepted the recommendation 2026-12-14; decided on U0 data for
  USPP, PAW rule open, see 2.6) Normalization of augmented `PP_CHI`: generalized radial norm with the
  unchanged 1e-6 tolerance (recommended, decided on U0 data) or plain norm.
- **Q3** PAW Hubbard orbital: QE-style pseudo-atomic `PP_CHI` with `S`
  (recommended; oracle exists) or one-centre all-electron partial waves via
  `rho_ij` (separate later model).
- **Q4** Timing: wait for the NC QE level-2 (DFTU-2) and the PW+AO lanes before
  engine wiring (recommended), or start U1 now on new files only.
- **Q5** Mixing: joint/joint default with both `lagged` switches (recommended,
  owner consistency rule) or lagged PAW block under DFT+U.

## 7. Recommendation

Approve S5-U0 now and start S5-U1 only on new `dft-physics` files (metric-aware
projector columns, generalized norm, `dS` derivative kernels with their
term-isolated tests) and Lean H7-H8; wire the engine and lift guards G-a to
G-d only after the NC DFT+U QE 7.6 level-2 comparison passes and #255, #230 and
#243 are merged or closed. Use the QE-style `S`-weighted pseudo-atomic
projector for both USPP and PAW, ortho-atomic primary and atomic secondary,
and keep every other guard (G-e to G-h and all S5 combinations) unchanged
until its own stage gate passes.
