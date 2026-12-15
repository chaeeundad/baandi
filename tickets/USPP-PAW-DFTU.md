TASK_ID: USPP-PAW-DFTU
STATUS: assessment only, not started (2026-12-14, base `70e79fac`, branch `claude-main/uspp-paw-dftu-assess`). No code. Waits for the owner's answers to Q1-Q5 of the assessment and for the entry conditions of stage U0.
DESIGN: assessment `docs/roadmap/uspp-paw-dftu-assessment.md`; ADR `docs/decisions/0067-uspp-paw.md` decision 10 (S5 "DFT+U projectors with S"); ADR `docs/decisions/0066-dft-plus-u.md`; `docs/roadmap/dftu-design.md` §3, §5.3, §8, §10, §11.3; `docs/roadmap/uspp-paw-design.md` §9.

GOAL: DFT+U (Dudarev, ADR 0066) on ultrasoft and PAW datasets with S-weighted projections `p = Phi^H S psi`, the Hubbard term `V_U = S Phi V Phi^H S` in `H c = eps S c`, metric-aware ortho-atomic (`O = Phi^H S Phi`), joint mixing of `(rho(G), n^{Is}, rho_ij^{I,s})`, then forces and stress with the `dS/dR` terms; validated by internal identities, Lean H7-H8 and QE 7.6 black-box runs. Separate S5 lane: not bundled with other S5 features; no guard weakened.

STAGES (gates: assessment section 4):
- U0 prerequisites: owner decisions; dataset pinning (GBRV USPP and PSlibrary 1.0.0 PAW for Ni, Mn, Zn, O, V, Sr; LDA-PZ and PBE PAW; SHA-256 pinned in the dev08 request); read-only parser probe of plain and generalized `PP_CHI` norms. Entry to U1 engine work: NC DFT+U QE 7.6 level-2 G0-G5 (DFTU-2) recorded and passing for NiO and ZnO; PRs #255, #230, #243 merged or closed.
- U1 SCF energy: `electronic` driver, collinear and zero-moment, fixed and Fermi-Dirac, both projector types, single and dual grid, symmetry off, no k pools; lifts guards G-a (SCF only), G-b, G-c, G-d.
- U2 forces: serial, both projector types, ledger released per class and projector type; lifts G-e (forces), G-f for augmented runs.
- U3 stress: serial, fixed occupations; lifts G-e (stress), G-g for augmented runs.
- Not planned here: relaxation, symmetry, k pools, MPI derivatives, augmented frozen-`V_U` NSCF, checkpoints, `u_source`, PAW one-centre projector model.

GUARDS IN FORCE (unchanged until their stage passes):
- G-a `crates/dft-cli/src/config.rs:2830,2839-2841`: `hubbard: [hubbard] is not supported with ultrasoft (USPP) and PAW pseudopotentials in USPP-S3 (stage S4/S5)`
- G-b `crates/dft-engine/src/refscf/uspp.rs:111-112`: `USPP (S2): DFT+U is not supported with ultrasoft pseudopotentials (stage S5)`
- G-c `crates/dft-engine/src/refscf/electronic.rs:1201-1206`: `PAW (S3): DFT+U, external traces and REFSCF_SPIN_PULAY are unsupported with PAW datasets`
- G-d `crates/dft-engine/src/model/options.rs:214-217`: `dual density grid (ecutrho_ry > 4 * ecutwfc_ry or smooth_fft_grid) is not supported with DFT+U in USPP-S2a`
- G-e `crates/dft-cli/src/run.rs:2382-2395`: `hubbard forces: requires norm-conserving datasets; USPP/PAW remain unqualified` / `hubbard stress: requires norm-conserving datasets; USPP/PAW remain unqualified`
- G-f `crates/dft-engine/src/forces.rs:762-771`: `observables.forces: active-U requires serial NC pure PW without symmetry, solvation or embedding; other routes remain gated`
- G-g `crates/dft-engine/src/stress.rs:754-763`: `observables.stress: active-U requires serial NC fixed-occupation pure PW without symmetry, solvation or embedding; other routes remain gated`
- G-h (implicit) `crates/dft-physics/src/hubbard/projectors.rs:91-95`: plain `int chi^2 dr` within 1e-6 of 1; replaced for augmented species by the generalized norm at the same tolerance (Q2), never loosened.

OWNED_FILES (proposed for the implementation tickets; this assessment owns only the two docs files):
- U1 (physics, collision-free): crates/dft-physics/src/hubbard/augmented.rs (new; metric-aware columns, generalized norm), crates/dft-physics/src/hubbard/mod.rs (module line), crates/dft-physics/tests/hubbard_augmented.rs (new), scripts/oracles/hubbard_matrix.py and scripts/tests/test_hubbard_oracle.py (S extension), formal/BaandiMath/BaandiMath/Hubbard.lean (H7-H8, after DFTU-2 H1-H6), docs/research/hubbard-formal-verification-map.md (rows H7-H8).
- U1 (engine/CLI, after #255/#230/#243): crates/dft-engine/src/refscf/hubbard.rs, crates/dft-engine/src/refscf/uspp.rs (G-b), crates/dft-engine/src/refscf/electronic.rs (G-c, mixed-vector slicing), crates/dft-engine/src/refscf/electronic_map.rs (generalized operator arm), crates/dft-engine/src/model/options.rs (G-d), crates/dft-cli/src/config.rs (G-a), crates/dft-cli/src/hubbard_out.rs (projector metric in the fingerprint), crates/dft-engine/tests/uspp_paw_hubbard_scf.rs (new), crates/dft-cli/tests/uspp_paw_hubbard_cli.rs (new).
- U2/U3: crates/dft-physics/src/hubbard/augmented.rs (derivative kernels), crates/dft-engine/src/forces.rs, crates/dft-engine/src/stress.rs, crates/dft-cli/src/run.rs (G-e), tests `uspp_paw_hubbard_derivatives.rs` (new, physics and engine).
- Evidence: tests/reference/uspp-paw/dftu-<date>/ (new); ADR 0066 and ADR 0067 amendments; this ticket.

CONTRACTS:
- No `[hubbard]` or all `U_eff = 0` on USPP/PAW: bit-identical to the plain USPP/PAW run (energy, density, `rho_ij`, eigenvalues, iteration count, forces, stress).
- NC runs with or without `[hubbard]`: unchanged code paths, bit-identical.
- `q = 0` ultrasoft + U reduces to NC + U within 1e-12 Ha.
- Ledger first: no augmented Hubbard force or stress is returned before its entry is released; never a partial force or stress; a failing ortho-atomic `dS` Loewdin term keeps ortho-atomic rejected while atomic may be released.
- Every out-of-scope combination keeps a named rejection; no tolerance relaxed to pass a gate.
- Core crates free of I/O, serde and logging; no allocation in operator applies; Hartree internally.

GATES: assessment section 4 (U1 table: bit identity, `q = 0` 1e-12 Ha, S-orthonormality 1e-12, matrix oracle 1e-12, `E_U` FD 1e-10 Ha, orbital FD 1e-9 rel., Hermiticity 1e-13, band form vs Harris-Foulkes 1e-10 Ha, determinism, Lean H7/H8, QE 7.6 G0-G5 on NiO, ZnO, SrVO3 with GBRV USPP and PSL PAW; U2: term-isolated FD 1e-8 rel. (Richardson), synthetic 1e-6 and real 1e-4 Ha/Bohr, net force by rigid translation, QE G6 1e-4 Ha/Bohr; U3: term-isolated 1e-8 rel., synthetic 1e-7 and real 1e-5 Ha/Bohr^3, antisymmetric 1e-10, QE G7 1e-5 Ha/Bohr^3). G1 (U-induced total energy) gated for USPP and LDA PAW; recorded for PBE PAW (owner decision 2026-12-02).

RISKS: no NC DFT+U QE oracle yet; `PP_CHI` normalization differs between dataset families; QE ortho-atomic derivative support on USPP/PAW to be confirmed by a black-box run; PBE PAW one-centre offset; AFM branch selection; file collisions with #255/#230/#243.

ESTIMATE: U0 1-2 days; U1 7-10; U2 4-6; U3 3-5; Lean H7-H8 2-3 (after H1-H6). Total about 17-26 implementer days plus 2-4 days of dev08 wall.

RULES:
- No QE source read or copied; QE 7.6 only as a remote black-box program on dev08 through the master session (start/done/failed/idle signal files); every QE number with command, version, binary SHA-256, input and UPF SHA-256.
- No UPF files committed; no README or translation edits by the task (managing session only).
- Stay inside OWNED_FILES of the stage ticket; changes left uncommitted for review; report per `docs/schemas/report.schema.json`.
- Do not modify files of the open DFT+U lanes (#255, #230, #243) while they are open.
