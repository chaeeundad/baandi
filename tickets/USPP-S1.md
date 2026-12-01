TASK_ID: USPP-S1
STATUS: design written 2026-11-30 (Issue #82, stage S0). Implemented 2026-12-01 on branch `orch/uspp-s1` (Issue #104) with Q2 = Option A (both `q_with_l` dialects); synthetic and oracle gates PASS (numbers in `docs/upf-support.md`, "USPP and PAW reader"); dev08 real-dataset sweep and dev08 full gate pending.
IMPLEMENTATION NOTES (2026-12-01):
- Contract conflict resolved in favour of NC bit identity: existing tests assert that `spherical_bessel(4, ..)`, `real_spherical_harmonics_upto(4, ..)` and `projector_transform(.., 4, ..)` are rejected, so those l <= 3 functions are unchanged; the high-L versions are new functions (`spherical_bessel_extended`, `spherical_bessel_upto`, `spherical_bessel_derivative`, `real_spherical_harmonic_extended`, `real_spherical_harmonics_extended_upto`, `real_spherical_harmonic_gradient`), bit-identical to the old ones for l <= 3.
- `parse_upf` stays NC-only (fail closed for every engine entry point outside OWNED_FILES); the augmented reader is `parse_upf_any_class`.
- Named rejections are `UpfError::UnsupportedFeature(UnsupportedFeature::*)` with stable `code()` strings shared with the Python oracle.
- 2026-12-01, after the first dev08 sweep of PR #107 (214 files, 0 oracle disagreements, coverage failures): (1) scalar-relativistic USPP/PAW with `has_gipaw` / `paw_as_gipaw` are read with the GIPAW data ignored (`gipaw_data_ignored`), replacing the design's rejection; SOC still rejected; (2) UPF v1 NC and USPP files (GBRV v1.5) are read through an equivalent v2 document, `parse_upf` accepts NC v1; (3) `PP_INFO` / `PP_INPUTFILE` are opaque text (unescaped `&input`, `<`). Details in `docs/upf-support.md`.
- 2026-12-01, second dev08 round (`f468df5e`): PAW `cutoff_r < 0` sentinel uses r(`cutoff_r_index`, one-based); tail/charge checks start at max(r_aug, max `ultrasoft_cutoff_radius`); v1 `lmax = -1` local-only accepted; v1 `PP_ADDINFO` rejected as `spin_orbit` up front; clearer v1 errors. Monopole bound 1e-5 unchanged (owner decision pending for mg/sn GBRV v1.4).
- 2026-12-01, owner decision option A (after the `ce9a9e67` dev08 gate): monopole defect above 1e-5 is a recorded warning (`monopole_defect_warning`), above 1e-3 or non-finite a named corrupt-file rejection (`UpfError::CorruptAugmentation`); from S2 on the engine uses `int Q_ij^0 dr` from the file's Q(r), never the stored `PP_Q`.
DESIGN: `docs/roadmap/uspp-paw-design.md` sections 1–3, 11.1; ADR `docs/decisions/0067-uspp-paw.md` decisions 1–3.

GOAL: Implement native UPF v2 USPP and PAW parsing in `dft-upf` (zero new crate dependencies), extend radial transforms and real spherical harmonics up to $L \le 6$ ($j_L$ up to $L = 7$ for derivatives) plus real-harmonic Gaunt coefficient tables, update `baandi inspect-upf` / `pseudo.rs` to report USPP/PAW metadata cleanly while keeping SCF fail-closed until S2, and validate against an independent Python UPF reader and real GBRV / PSlibrary / PseudoDojo-PAW files on `dev08` (never committed).

SCOPE:
1. `dft-upf`: add `PseudopotentialClass::{NormConserving, Ultrasoft, Paw}`, `AugmentationData`, `AugmentationShape`, `AugmentationChannel`, and `PawData` (`Option<Box<...>>` on `Pseudopotential`; `None` for NC).
2. Native UPF v2 augmentation & PAW parser (`crates/dft-upf/src/upf2.rs`):
   - Parse `PP_AUGMENTATION` (`PP_Q`, `q_with_l = "T"` `PP_QIJL.i.j.L`, `q_with_l = "F"` `PP_QIJ.i.j` + `PP_RINNER` + `PP_QFCOEF` polynomial core replacement into uniform $L$-resolved `qfuncl`, `nqf`, `nqlc`, `shape`).
   - Parse `PP_PAW` and `PP_FULL_WFC` (`PP_AEWFC.*`, `PP_PSWFC.*`, `PP_AE_RHO_ATC`, `PP_PS_RHO_ATC` / `PP_NLCC`, `PP_AE_VLOC`, `PP_OCCUPATIONS`, `core_energy` converted `Ry -> Ha`, `raug`, `iraug`, `lmax_aug`).
   - Support arbitrary projector counts (`number_of_proj > 3`, `l <= 3`).
   - Validate header-flag consistency, symmetry of `PP_DIJ` and `PP_Q` (`<= 1e-12`), zero cross-$l$ bare `PP_DIJ`/`PP_Q`, monopole integral identity $|q_{ij} - \int Q_{ij}^{L=0}(r)\,dr| \le 10^{-5}$, and PAW tail matching beyond $r_{\mathrm{aug}}$ (`<= 1e-5`).
   - Reject with named `UpfError::Unsupported`: UPF v1, `has_so = true` / `relativistic = "full"` / `PP_SPIN_ORB`, `has_gipaw` / `paw_as_gipaw` / `PP_GIPAW`, `is_coulomb = true`, `l > 3`, unknown `shape`, and explicit non-nominal `units`.
3. `dft-upf::radial` & `gaunt.rs`:
   - Extend `spherical_bessel` / `spherical_bessel_upto` to $L \le 7$ with Taylor series / Miller downward recurrence for $x < L + 4$ (eliminating upward-recurrence instability).
   - Extend `real_spherical_harmonic` / `real_spherical_harmonics_upto` (and gradients) to $L \le 6$ matching `docs/physics-conventions.md` and ADR 0059 phase conventions.
   - Add `dft_upf::gaunt` computing exact real-harmonic Gaunt coefficients $G(l_1 m_1, l_2 m_2; L M)$ for $l_1, l_2 \le 3, L \le 6$ via exact product quadrature of degree $\ge 14$ with sparsity pruning ($|G| < 10^{-14}$).
   - Add augmentation radial transform $Q_{ij}^L(q) = 4\pi \int Q_{ij}^L(r) j_L(qr)\,dr$ and slope $dQ_{ij}^L/dq = 4\pi \int r Q_{ij}^L(r) j_L'(qr)\,dr$.
4. `dft-cli`: update `inspect-upf` and `pseudo.rs` to inspect and report USPP/PAW metadata (class, projector count, `q_with_l`, `nqf`, `nqlc`, `max_q_integral_defect`, PAW `raug`/`core_energy_ha`), while keeping SCF preflight (`preflight.rs`) fail-closed for `Ultrasoft` and `Paw` until S2/S3.
5. Independent Python oracle `scripts/oracles/parse_uspp_paw_upf.py` (stdlib XML + math only, no BAANDI import) and `scripts/oracles/check_bessel_gaunt.py` (independent Wigner-$3j$ & Bessel check).

OWNED_FILES:
- crates/dft-upf/src/lib.rs
- crates/dft-upf/src/parser.rs
- crates/dft-upf/src/upf2.rs (new)
- crates/dft-upf/src/radial.rs
- crates/dft-upf/src/gaunt.rs (new)
- crates/dft-upf/tests/uspp_paw_parser.rs (new)
- crates/dft-upf/tests/radial_high_l_and_gaunt.rs (new)
- crates/dft-cli/src/pseudo.rs
- crates/dft-cli/src/inspect.rs
- crates/dft-cli/src/preflight.rs (named USPP/PAW SCF rejection until S2/S3)
- crates/dft-cli/tests/inspect_uspp_paw.rs (new)
- scripts/oracles/parse_uspp_paw_upf.py (new)
- scripts/oracles/check_bessel_gaunt.py (new)
- scripts/tests/test_uspp_paw_oracles.py (new)
- docs/upf-support.md (document USPP/PAW reader support and rejections)
- docs/decisions/0067-uspp-paw.md (S1 status note)
- tickets/USPP-S1.md

CONTRACTS:
- Every existing NC + NLCC `dft-upf` test and `Pseudopotential` field remains bit-identical (`class == NormConserving`, `augmentation == None`, `paw == None`).
- Zero new crate dependencies (`Cargo.toml` and `ownership.toml` untouched).
- `dft-upf` remains I/O-free except `from_file`; all internal energies converted `Ry -> Ha` via `dft-units`.
- Every unsupported UPF flag/section fails with a named `UpfError::Unsupported` variant; never silently drops augmentation or PAW data.

GATES (pre-registered, design 11.1):
- NC bit-identity: all existing `dft-upf` and workspace NC tests pass unchanged.
- Synthetic USPP (`q_with_l = T` and `q_with_l = F` with `nqf = 8`) and synthetic PAW round-trip vs `scripts/oracles/parse_uspp_paw_upf.py`: `<= 1e-14` relative across all arrays and converted energies; exact monopole integral `<= 1e-11` on synthetic meshes.
- `spherical_bessel` ($L \le 7$, $x \in [0, 200]$), `real_spherical_harmonic` ($L \le 6$), and Gaunt coefficients ($l_1, l_2 \le 3, L \le 6$) vs independent Python oracle: `<= 1e-14`.
- Named rejections tested for UPF v1, `has_so`, `relativistic="full"`, `has_gipaw`, `paw_as_gipaw`, `is_coulomb`, `l > 3`, unknown `shape`, mismatched header flags, and SCF preflight rejection of USPP/PAW.
- `dev08` real-dataset reader sweep (GBRV USPP, PSlibrary USPP, PSlibrary PAW, PseudoDojo-PAW for `Si, O, Mg, Ga, N, Cu, Fe, Sr, V, Ni, Al`; files never committed, SHA-256 recorded): 100% parse PASS on supported scalar-relativistic files, `q_ij` integral defect `<= 1e-5`, PAW tail defect `<= 1e-5`, and 100% named rejection on SOC/GIPAW files.
- `scripts/check.sh full` PASS + `dev08` full gate PASS.

RISKS:
- Real UPF v2 generators exhibit subtle formatting quirks (e.g., `PP_QIJL` uppercase/lowercase indices, `PP_PAW_FORMAT` attribute differences across PSlibrary vs PseudoDojo vs GBRV, missing optional `PP_RHOATOM` or `PP_AE_VLOC`). Test early on `dev08` dataset inventory without committing UPF files.
- `PP_AE_RHO_ATC` vs `PP_NLCC` $4\pi r^2$ convention ambiguity: verify explicitly against integrated core electron count $Z_{\mathrm{nuc}} - Z_{\mathrm{val}}$ on real PAW files on `dev08`.

ESTIMATE: 5 to 7 implementer days plus 0.5 day `dev08` dataset sweep & gate.

RULES:
- Do not read QE, ABINIT, or any other DFT source code; use published UPF v2.0.1 specs and papers only.
- Never commit UPF/PAW dataset files; stay inside `OWNED_FILES`; no `Signed-off-by` on agent commits; PR only (owner merges).
