TASK_ID: DFTU-2
STATUS: design written 2026-11-30 (task DFTU-DESIGN); starts after DFTU-1 is merged.
DESIGN: `docs/roadmap/dftu-design.md` sections 8, 10, 11.2, 11.3, 12; ADR `docs/decisions/0066-dft-plus-u.md`.

GOAL: Complete DFT+U slice 1 for derivatives and independent validation: Hellmann-Feynman Hubbard forces and stress for `atomic` and `ortho-atomic` projectors (including the Loewdin derivative term), released through the derivative ledger only when their gates pass; Lean 4 items H1-H6 with a theorem-to-Rust map; QE 7.6 DFT+U comparison on dev08 for NiO, MnO, FeO (or CoO), ZnO and SrVO3 under identical conditions.

SCOPE:
1. `dft_physics::hubbard::forces`: `F = -2 sum w f Re(dp^H V p)`; `atomic` derivative `-i(k+G)` on the moving atom's columns; `ortho-atomic` with `dO` and `dX` (eigenbasis formula, design 8.3); fixed accumulation order (design 4.2).
2. `dft_physics::hubbard::stress`: strain derivative of the AO columns (radial slope of the `chi` transform, harmonic gradient, `Omega^{-1/2}` factor) and of `O`; tensile-positive full tensor.
3. Engine: `ForceResult.hubbard`, stress Hubbard term, ledger flags per projector type set only after the gates pass; relaxation accepts Hubbard inputs once forces are released; symmetrization of forces and stress uses the existing paths; MPI-DERIV ordering.
4. Lean: `formal/BaandiMath/BaandiMath/Hubbard.lean` with H1-H6 (design section 10), import in `BaandiMath.lean`, `#print axioms` audit; theorem-to-Rust map `docs/research/hubbard-formal-verification-map.md`; build on dev08 with `bash scripts/check_lean.sh`, exit code and toolchain recorded.
5. QE 7.6 oracle (through the master session on dev08): cases and identical conditions of design 11.3 (both projector types, U = 0 and U > 0, branch check), forces on displaced NiO and ZnO, stress on NiO and ZnO; evidence under `tests/reference/hubbard/dev08-<date>/` with commands, versions, inputs, UPF SHA-256 and binary SHA-256; extraction script with an independent parser test.
6. README validation block extended through `scripts/make_readme_figures.py` (Hubbard result type) and the five translations updated in the same change.

OWNED_FILES:
- crates/dft-physics/src/hubbard/forces.rs (new)
- crates/dft-physics/src/hubbard/stress.rs (new)
- crates/dft-physics/src/hubbard/mod.rs (module declarations only)
- crates/dft-physics/tests/hubbard_derivatives.rs (new)
- crates/dft-engine/src/forces.rs (Hubbard term and ledger flags)
- crates/dft-engine/src/stress.rs (Hubbard term and ledger flags)
- crates/dft-engine/src/refscf/api.rs (derivative wiring only)
- crates/dft-engine/tests/hubbard_derivatives.rs (new)
- crates/dft-cli/src/relax.rs and crates/dft-cli/src/relax/* (lift the Hubbard rejection only)
- crates/dft-cli/src/hubbard_out.rs (force/stress term output)
- crates/dft-cli/tests/hubbard_forces.rs (new)
- formal/BaandiMath/BaandiMath/Hubbard.lean (new)
- formal/BaandiMath/BaandiMath.lean (import line only)
- docs/research/hubbard-formal-verification-map.md (new)
- scripts/oracles/extract_qe_hubbard.py (new; reads pw.x output text from public format only)
- scripts/tests/test_extract_qe_hubbard.py (new)
- scripts/make_readme_figures.py (Hubbard result type) and scripts/tests/test_readme_figures.py (if needed)
- README.md validation block and docs/img/ (generated only); README.ko.md, README.ja.md, README.zh.md, README.es.md, README.pt.md (translated validation block copies only)
- tests/reference/hubbard/README.md and tests/reference/hubbard/dev08-<date>/* (real runs only)
- docs/decisions/0066-dft-plus-u.md (amendment and status)
- docs/roadmap/dftu-design.md (status line)
- docs/validation/forces.md (Hubbard scope line)
- artifacts/task_titles.json
- tickets/DFTU-2.md

CONTRACTS:
- Ledger first: no Hubbard force or stress is returned unless the entry for the active projector type is released; a failing `ortho-atomic` Loewdin term keeps that type rejected while `atomic` may be released; never a partial force or stress.
- Inactive Hubbard: `ForceResult.hubbard = None`, all existing forces and stresses bit-identical.
- Lean proofs pass `scripts/check_lean.sh` (only `propext`, `Classical.choice`, `Quot.sound`); no claim without the recorded exit code and toolchain.
- QE numbers only from real runs with command, version, input and UPF SHA-256; no UPF committed; no QE source read.

GATES (pre-registered):
- Level 1 (design 11.2): term-isolated Hubbard force FD best <= 1e-8 rel. with h^2 trend (both projector types); Loewdin-only displacement and `dX` vs FD of `O^{-1/2}` <= 1e-10 rel.; term-isolated stress FD <= 1e-8 rel.; total forces synthetic <= 1e-6 Ha/Bohr, real <= 1e-4 Ha/Bohr with uncertainty <= 1/3 cap, net force <= 1e-8 Ha/Bohr; total stress synthetic <= 1e-7 Ha/Bohr^3, real <= 1e-5 Ha/Bohr^3, antisymmetric part <= 1e-10; symmetry full vs reduced and determinism as DFTU-1.
- Level 2 (design 11.3): G0 eigenvalues <= 1e-5 Ha at U = 0; G1 U-induced energy <= 1e-5 Ha per cell; G2 `E_U` <= 1e-5 Ha; G3 occupation eigenvalues <= 1e-4 (traces <= 2e-4); G4 moments <= 1e-3 mu_B; G5 gap <= 0.01 eV and band edges <= 1e-4 Ha after the U = 0 offset; G6 forces <= 1e-4 Ha/Bohr; G7 stress <= 1e-5 Ha/Bohr^3. Branch mismatch is reported, not gated. Failure tracing order of design 11.3.
- `scripts/check.sh` PASS; dev08 full gate; Lean audit PASS on dev08.

RISKS:
- Loewdin derivative cost or accuracy for large AO sets (semicore channels): measured; fallback per contract.
- QE ortho-atomic AO set may include channels BAANDI filters (`l > 3`) or vice versa: compare the printed count first (identical condition 9).
- Branch differences in FeO/CoO; use CoO or a matched start if FeO does not reproduce the branch.
- Pseudopotential suitability (PP_PSWFC present for Ni, Mn, Fe/Co, Zn, V, Sr, O); a missing file blocks only its case.
- Lean: Mathlib API for Loewner order and matrix calculus may need extra lemmas; state the minimal finite-dimensional forms of design section 10.

ESTIMATE: 6 to 9 implementer days plus 1 to 2 days of dev08 wall (QE and BAANDI runs of 4-5-atom cells, minutes each; Lean build about 1 hour on a fresh cache).

RULES:
- Do not read QE or any DFT+U source; QE runs only as an external program on dev08 through the master session (start/done/failed/idle signal files on the shared NFS dir).
- Stay inside OWNED_FILES; leave changes uncommitted (sandbox); report per `docs/schemas/report.schema.json`.

## DFTU2-START implementation checkpoint (2026-12-09)

Author: Codex (OpenAI Codex, implementer). Branch: codex/dftu2-nc-derivatives.
Base: b3bccc86f0d4b74a4cb3c3765e0d235a8dd474fb.
Owner's current instruction supersedes historical README and remote-run clauses:
root README* and paper SHAs are immutable; no remote experiment before
coordination. Shared CLI/schema/relax changes require coordination first.

First slice: fixed-orbital atomic displacement and full-AO Loewdin derivative
kernels, Hermitian potential contraction, independent central differences with
three steps including displacement of a non-Hubbard neighbour. Production
engine ledger remains unavailable; no public support claim. H1-H6 full matrix
proofs, radial/strain derivatives, certified SCF derivative wiring, MPI and QE
acceptance remain open. New scoped theorem-to-Rust map explicitly tracks this.

Read C12 at the original #58 branch orch/codex-handoff-c4 because the current
main handoff file contains only C1-C3. No duplicate derivative implementation
found in current main/open PRs; #200 is PW+AO follow-up, excluded here.

## Draft public CLI force checkpoint

Written by: Codex (OpenAI Codex, implementer). The reviewed publication slice
adds serial NC pure-PW force delivery and reconverged CLI regression evidence.
See `tests/reference/hubbard/cli-force-checkpoint/validation.md` and
`evidence.json` for exact provenance, limits and failed local gates.
Stress/relax remain fail-closed; experimental stress and unverified Lean
sources are excluded. MPI/QE checks remain missing. Read-only #209/#210
coordination preserves their Hubbard rejection. No #200, paper or README
changes; no HPC jobs or merge. PR #208 remains Draft.
