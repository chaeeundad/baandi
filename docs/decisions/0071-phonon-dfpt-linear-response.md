# ADR 0071: Native Phonon DFPT Linear Response for Norm-Conserving Plane-Wave Insulators

Status: Proposed for Issue #228 (Phase 1 native DFPT).
Written by: spec-architect (Antigravity, specification architect)

## Context

Issue #210 established native central finite-displacement lattice dynamics (`dft_engine::phonon`, `baandi phonon`) on BAANDI's norm-conserving (NC) pure plane-wave (PW) reference SCF and analytic force path. Finite displacements validate harmonic force constants cleanly at $\Gamma$ and small commensurate supercells, but evaluating arbitrary wavevectors $\mathbf{q}$ requires constructing large supercells whose cost scales cubically with supercell volume.

Density Functional Perturbation Theory (DFPT; Baroni et al., *Rev. Mod. Phys.* **73**, 515 (2001)) computes the exact harmonic dynamical matrix $D(\mathbf{q})$ directly on the primitive unit cell at any wavevector $\mathbf{q}$ by solving the self-consistent projected Sternheimer linear-response equations. A clean Phase 1 implementation must keep `#210` finite-displacement defaults untouched, stay strictly separated from `#21` SCF preconditioning research, introduce zero workspace dependency or `ownership.toml` changes, and fail closed on every out-of-scope electronic or pseudopotential feature.

## Decision

1. **Crate boundaries (zero `Cargo.toml` or `ownership.toml` changes):**
   - `crates/dft-physics` owns pure mathematical DFPT primitives (no SCF driver, no I/O):
     - `src/xc.rs`: analytic unpolarized LDA exchange-correlation kernel $f_{\text{xc}}(n) = dv_{\text{xc}}/dn$ (`Ha * Bohr^3`) for PZ81 (`Functional::LdaPz`) and PW92 (`Functional::LdaPw`), matching existing density thresholds and branch rules, rejecting non-LDA functionals fail-closed.
     - `src/ewald.rs`: exact C-type Ewald dynamical matrix $C_{\text{ewald}}(\mathbf{q})$ (`Ha / Bohr^2`) for $\mathbf{q} = \mathbf{0}$ and general $\mathbf{q} \ne \mathbf{0}$, including the exact $\mathbf{q} = \mathbf{0}$ on-site acoustic-sum-rule subtraction.
     - `src/dfpt_terms.rs`: bare first-order local potential $\partial_{\kappa\alpha}^{\mathbf{q}} V_{\text{loc}}(\mathbf{q}+\mathbf{G})$, on-site second-order local matrix $C_{\text{loc,onsite}}$, first-order Kleinman–Bylander nonlocal operator $\partial_{\kappa\alpha}^{\mathbf{q}} V_{\text{NL}}(\mathbf{k}+\mathbf{q}, \mathbf{k})$, and on-site second-order nonlocal matrix $C_{\text{NL,onsite}}$, derived directly from BAANDI's existing `hamiltonian.rs` and `forces.rs` conventions.
   - `crates/dft-engine` owns the DFPT linear-response orchestration in a new isolated module tree `src/dfpt/` (`pub mod dfpt;` in `src/lib.rs`):
     - Fail-closed scope guard `validate_dfpt_scope`.
     - Ground-state SCF + $\mathbf{k}+\mathbf{q} = \mathbf{k}' + \mathbf{G}_0$ Bloch wrapping (reusing converged SCF orbitals for commensurate $\mathbf{q}$ and calling `refscf::nscf` for incommensurate $\mathbf{q}$).
     - Shifted Hermitian SPD projected Sternheimer solver $A_{n,\mathbf{k},\mathbf{q}} = H_{\mathbf{k}'} + \alpha P_v^{(\mathbf{k}')} - \varepsilon_{n\mathbf{k}} I$ with diagonal kinetic preconditioning, explicit conduction-subspace re-projection, and dual residual/gauge-leakage audits.
     - Self-consistent complex induced density $\Delta^{\mathbf{q}} n(\mathbf{r})$ (on full inversion-symmetric $\mathbf{k}$-meshes via time-reversal pairing, preserving complex density at $\mathbf{q} \ne \mathbf{0}$), induced Hartree + LDA XC screening, and complex Anderson/Broyden mixing.
     - Raw C-type force-constant matrix $C(\mathbf{q})$ and mass-weighted $D(\mathbf{q})$ assembly reusing `dft_engine::phonon::{diagonalize_dynamical_matrix, apply_asr_detailed, PhononModeSet}` without modifying `phonon.rs` defaults.
   - `crates/dft-cli` (Stage 5, after Stage 1–4 numerical gates pass) exposes DFPT strictly as an opt-in method (e.g., `[phonon] method = "dfpt"` with existing `"fd"` / finite-displacement as the unchanged default), writing raw and post-ASR spectra and provenance JSON/CSV files. No I/O or logging lives in `dft-physics` or `dft-engine`.

2. **Phase 1 fail-closed scope:**
   - Supported: serial single-rank CPU, spin-unpolarized insulating norm-conserving pure-PW systems with `Functional::LdaPz` or `Functional::LdaPw`, no NLCC, `symmetry.mode = "off"`, and inversion-symmetric $\mathbf{k}$-meshes (expanding TR-reduced uniform grids automatically or rejecting asymmetric custom meshes).
   - Rejected fail-closed before any SCF/Sternheimer work: metals/smearing/insufficient gap, spin polarization, USPP/PAW, NLCC (`core_density().is_some()`), non-LDA XC (PBE/GGA), DFT+$U$, PW+AO mixed basis, solvation/embedding, dual density grids, `symmetry != off`, polar nonanalytic LO–TO splitting ($\mathbf{q} \to \mathbf{0}$ macroscopic field / $Z^*$), and multi-rank MPI.

3. **Raw transparency & imaginary-mode preservation:**
   - Raw Hermiticity defect $\max |C - C^\dagger|$, raw $\Gamma$ translational ASR residual (before ASR), and $\mathbf{q}/-\mathbf{q}$ conjugation defect $\max |D(-\mathbf{q}) - D(\mathbf{q})^*|$ are always computed and reported verbatim.
   - Both pre-ASR (`raw`) and post-ASR (`asr`) `PhononModeSet` results are reported separately; negative eigenvalues ($\omega^2 < 0$) are never clamped to zero or flipped positive.

4. **Strict isolation:**
   - `#21` SCF preconditioning research remains completely separate from `#228` DFPT.
   - `#210` finite-displacement defaults and existing test suites remain bit-for-bit untouched.

## Consequences and Verification Gates

Full mathematical definitions live in [`docs/research/phonon-dfpt-spec.md`](../research/phonon-dfpt-spec.md); formal Level-1 Lean 4 proofs live in `formal/BaandiMath/BaandiMath/PhononDfpt.lean` mapped in [`docs/research/phonon-dfpt-formal-map.md`](../research/phonon-dfpt-formal-map.md); pre-registered blind tolerances and oracle receipts live in [`docs/validation/phonon-dfpt-acceptance.md`](../validation/phonon-dfpt-acceptance.md) and `tests/reference/phonon_dfpt/`.

Acceptance requires all five verification levels:
- **Level 1 (Formal):** `scripts/check_lean.sh` passes on `PhononDfpt.lean` with zero `sorry`/`admit`/custom axioms (`{propext, Classical.choice, Quot.sound}` only).
- **Stage 1 (Dense Sternheimer oracle):** Matrix-free PCG matches explicit `faer` dense solve on small PW bases ($\mathbf{q}=\mathbf{0}$ and $\mathbf{q}\ne\mathbf{0}$ with $\mathbf{G}_0 \ne \mathbf{0}$) to $< 10^{-11}$, with occupied-gauge leakage $< 10^{-13}$.
- **Stage 2 (Physics + displacement-ladder oracle):** Analytic `f_xc` matches central FD of `v_xc` to $< 10^{-9}$; `C_ewald(q)` passes Hermiticity, ASR, $\mathbf{q}/-\mathbf{q}$, non-TRIM $\eta$-invariance, and FD of `ewald::forces` to $< 10^{-9}$; full self-consistent DFPT $\Delta^{\mathbf{q}} n$, $\Delta^{\mathbf{q}} V_{\text{SCF}}$, and $P_c \Delta^{\mathbf{q}}\psi$ exhibit quadratic $O(\delta^2)$ convergence against central FD of converged SCF runs.
- **Stage 3 (Dynamical matrix & synthetic FD equivalence):** Raw Hermiticity, raw $\Gamma$ ASR residual, $\mathbf{q}/-\mathbf{q}$ conjugation, and agreement with `run_fd_phonons` on synthetic local + multi-projector NC crystals at $\Gamma$ and commensurate nonzero $\mathbf{q}$.
- **Stage 4 (Blind diamond Si validation):** Matched `Si.pz-vbc.UPF` (`ecutwfc = 16 Ry`, `kgrid = [2,2,2]`, `symmetry = off`) comparison against BAANDI `#210` FD (`1x1x1` $\Gamma$ and `2x1x1` $\mathbf{q}=(0.5,0,0)$) and independent black-box QE 7.6 `ph.x` receipts within the pre-frozen tolerances of `docs/validation/phonon-dfpt-acceptance.md`.
- **Stage 5 (CLI opt-in & regression):** End-to-end opt-in CLI tests plus full `cargo fmt`, `cargo clippy --all-targets -- -D warnings`, and regression verification that `#210` FD behavior is unchanged.
