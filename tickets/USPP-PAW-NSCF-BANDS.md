TASK_ID: USPP-PAW-NSCF-BANDS
STATUS: implemented 2026-12-13 on branch `claude-main/uspp-paw-nscf-bands` (base `b6df0274`, lane C of the USPP/PAW S5 lanes); EC2 gates and the QE 7.6 black-box comparison recorded in `tests/reference/uspp-paw/nscf-bands-2026-12-13/README.md`. Awaiting orchestrator review.
DESIGN: ADR `docs/decisions/0067-uspp-paw.md` decision 10 (NSCF, bands and DOS are S5 per-feature work); `docs/roadmap/uspp-paw-design.md` 6.3-6.4, 7.1-7.3.

GOAL: Fixed-density NSCF, band structure and DOS for ultrasoft (USPP) and PAW datasets through the engine and the CLI/TOML (`baandi bands`, `baandi dos`, `baandi nscf` with `[bands]`, `[dos]`, `[nscf]`), unpolarized, on the single and the dual density grid, with in-run checks and a QE 7.6 black-box comparison on real GBRV / PSlibrary files.

METHOD (engine `crates/dft-engine/src/refscf/nscf_uspp.rs`):
1. The supplied density is the SCF's delivered TOTAL density `n = ~n + n_aug` on the SCF dense grid; `V_eff = V_loc + V_H[n] + V_xc[n (+ n_core)]` from the same field kernel as the SCF map.
2. `D_eff = D0 + int V_eff Q` (`uspp::update_couplings`); a PAW run sets the one-centre input occupancy to the SCF's delivered `rho_ij` (`PawReport::rho_out`) and adds `D_PAW[rho_ij]`, held frozen. `rho_ij` is never recomputed from the NSCF bands.
3. The ordinary k start (`refstart::start_electronic`, no pools) builds the projectors, `S` and the generalized operators at the new k points, with the SCF's dense grid and (dual grid) smooth grid pinned, so `V_eff` is restricted exactly as in the SCF.
4. `H x = eps S x` by the generalized reference Davidson (`uspp::solve`) on `width = min(bands + max(4, bands/10), smallest k basis)` bands, repeated until every REQUESTED band's FRESH `||H x - eps S x||` (independent `H`/`S` application on the requested block) is within the tolerance; only the requested bands are certified and returned. The buffer is a general rule: without it a requested count that cut a degenerate cluster stalled the last band (synthetic fixture, residual floor 1e-6 to 1e-8 Ha after 64 calls).

IN-RUN CHECKS (fail closed or reported; `NscfResult::augmented`, `augmented` in bands.json / dos.json / nscf.json / results.json):
- fresh `max |X^H S X - I|` (fail closed above 1e-10; the gates require <= 1e-12) and `lambda_min(S)`;
- per-band soft norm `x^H x` and augmentation charge `sum_ab Re(conj(b_a) b_b) q_ab` (their sum is 1); electron count `sum_k w_k sum_{n<occ} 2 (soft + aug)` against `2 occ sum_k w_k`;
- even electron count: `rho_ij` (becsum) and augmentation charge of the lowest N/2 bands with the NSCF k weights, reported with the SCF's delivered augmentation charge;
- the SCF eigenvalue reproduction (largest occupied-band deviation) when the NSCF points equal the SCF points bit for bit (`baandi nscf` without `k_mesh`);
- input density charge against the electron count (1e-8 relative), SCF dense grid equal to the supplied density grid.

NAMED REJECTIONS (unchanged guards stay): PAW without the SCF's `rho_ij` (engine entry without the frozen state); `band_solver` dense / chebyshev with USPP/PAW; collinear spin (engine and CLI context); `baandi nscf --checkpoint-dir` with USPP/PAW (bands are not persisted on this path); a cached workflow SCF density without the augmented record; every other post-SCF command (dielectric, rpa, subspace, crpa, wannier) keeps the norm-conserving UPF reader; DFT+U, solvation, embedding, mixed basis, symmetry `auto`, strict oracle and RMM keep their USPP rejections; the norm-conserving fixed-density start keeps its dual-grid rejection (now also a named config error at the post-SCF context, `validate_nc_dual_grid_derivatives`). Fermi-Dirac bands/DOS stay rejected by the existing fixed-occupation post-SCF context for NC and USPP/PAW alike.

OWNED_FILES:
- crates/dft-engine/src/refscf/nscf_uspp.rs (new)
- crates/dft-engine/src/refscf/nscf.rs (types `AugmentedScfState`, `AugmentedNscfReport`, `NscfResult::augmented`, entries `nscf_bands_augmented[_with]`, USPP dispatch)
- crates/dft-engine/src/refscf/mod.rs (module line)
- crates/dft-engine/src/mixed_basis_nscf.rs (`augmented: None`)
- crates/dft-engine/tests/uspp_paw_nscf.rs (new)
- crates/dft-cli/src/bands.rs (augmented reader in the band/DOS/NSCF context, scope checks, `Scf::augmented`, augmented spectrum and JSON record)
- crates/dft-cli/src/nscf.rs (Davidson default and rejections for USPP/PAW, augmented record)
- crates/dft-cli/src/config.rs (`[bands]`/`[dos]`/`[nscf]` released from the USPP scope and dual-grid lists; NC dual-grid rejection moved to `validate_nc_dual_grid_derivatives`)
- crates/dft-cli/src/workflow.rs (`augmented: None` for cached SCF densities)
- crates/dft-cli/tests/uspp_cli.rs (representative rejected section `[dos]` -> `[rpa]`)
- crates/dft-cli/tests/uspp_paw_bands_cli.rs (new)
- tests/reference/uspp-paw/nscf-bands-2026-12-13/ (new evidence)

DEFAULTS AND NC PATHS: no default or schema key changed; norm-conserving runs take the unchanged code paths (`NscfResult::augmented` is `None`, the JSON outputs carry no `augmented` key). `nscf.band_solver` keeps its documented default `dense` for NC; with USPP/PAW an absent key means `davidson` (an explicit other value is a named error).

LIMITS: unpolarized only; Davidson only (no dense / Chebyshev generalized solver); no band persistence/resume on the augmented path; SCF eigenvalue reproduction is first order in the SCF residual (the delivered density is the last map's output); band paths use the fixed-occupation post-SCF context (insulators; Fermi-Dirac bands/DOS remain unsupported as for NC).
