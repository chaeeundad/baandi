# ADR 0072: NEGF Phase 2 — Real-Space $H(\mathbf{R})$ to Principal-Layer Bulk Transport (P2a) and Supercell Device Interface Contract (P2b)

- **Status:** Proposed for Issue `#222` (NEGF Phase 2).
- **Written by:** `negf-spec-lean` (Antigravity, Lane A specification & Lean 4 formal verification).
- **Relates to:** [`docs/research/negf-phase1-design.md`](../research/negf-phase1-design.md) (Phase 1 `dft-negf`, merged in `#223`), [`docs/research/negf-phase2-design.md`](../research/negf-phase2-design.md) (frozen P2a/P2b specification), [`docs/research/negf-phase2-formal-map.md`](../research/negf-phase2-formal-map.md) (Level-1 Lean 4 verification), ADR 0017 (zero I/O in numerical core), ADR 0059 (R4a atomic-orbital subspace `RealSpaceHamiltonian`), ADR 0060 (R4b Wannier90 `*_hr.dat` interface), and Owner Comment `#7605321412` on Issue `#222`.

## Context

Issue `#222` Phase 1 (`#223`) delivered a verified, self-contained two-terminal coherent NEGF solver (`crates/dft-negf/src/{greens.rs,two_terminal.rs}`) for nearest-neighbor principal-layer tight-binding blocks $(H_D, H_{L00}, H_{L01}, V_{LD}, H_{R00}, H_{R01}, V_{DR})$. Meanwhile, Stages R4a/R4b (ADR 0059, ADR 0060) construct localized orthonormal Wannier/atomic-orbital tight-binding Hamiltonians $H(\mathbf{R})$ with Wigner–Seitz degeneracies $g(\mathbf{R})$ in Hartree atomic units (`dft_response::subspace::RealSpaceHamiltonian`) and export them in Wannier90 `*_hr.dat` format (eV).

Connecting $H(\mathbf{R})$ to Phase 1 NEGF introduces subtle failure modes that must be locked down architecturally and mathematically:
1. Double-applying or omitting the Wigner–Seitz degeneracy weight $1/g(\mathbf{R})$, or reversing the Bloch phase sign relative to ADR 0059/0060 and Phase 1 `Lead::h01`.
2. Silently truncating long-range longitudinal hoppings $|R_t| > 1$, which can change open-channel counts by $O(1)$ even when dropped hopping norms look small.
3. Confusing unfolded band count with propagating channel count (e.g., a single non-monotonic band with next-nearest-neighbor hopping supporting two right-moving modes at the same energy).
4. Conflating bulk lead transport (P2a) with separate-supercell junction coupling (P2b), where mismatched electrostatic potential offsets, hidden Wannier gauge rotations, or periodic wrap-around errors create spurious interface reflections.

## Decision

### 1. Stage split: P2a first, P2b deferred to a dependent PR

- **P2a (implemented now):** Periodic bulk / uniform-lead transport from any validated orthonormal real-space Hamiltonian $H(\mathbf{R})$ at zero bias, feeding the **unchanged** Phase 1 solver (`dft_negf::two_terminal` and `dft_negf::greens`).
- **P2b (design frozen in `docs/research/negf-phase2-design.md` §7, implemented only after P2a passes and merges):** Device-from-separate-supercell coupling requiring single-scalar potential alignment $\Delta E_X$, fail-closed outer-layer $H_{00}$ and $H_{01}$ basis/gauge verification, periodic wrap-around isolation, and a mandatory pristine-supercell zero-reflection gate prior to studying any defect.

### 2. Crate boundaries (ADR 0017 preserved strictly)

- **`crates/dft-negf` (zero I/O, zero `serde`, zero logging, zero new external crates):**
  - Adds `pub mod principal_layer;` implementing `RealSpaceTightBinding`, fail-closed Hermiticity/degeneracy validation, exact transverse $\mathbf{k}_\perp$ folding (`1/g(R)` applied once), exact principal-layer packing ($n_{\text{PL}} = \max(1, \max |R_t|)$ with zero dropped terms by default), explicit opt-in truncation with Frobenius and spectral/1-norm reporting and fail-closed cutoff, direct Fourier band evaluation for the independent folded-band parity gate, pristine bulk `TwoTerminalSystem` assembly, and normalized $\mathbf{k}_\perp$-mesh averaging.
  - Remains unit-agnostic internally (carrying `energy_unit: String`); Phase 1 `greens.rs` and `two_terminal.rs` are untouched.
- **`crates/dft-response` (projection only, unchanged):**
  - Continues to own atomic-orbital / Wannier subspace projection and `RealSpaceHamiltonian` in Hartree atomic units (ADR 0059/0060).
- **`crates/dft-cli` (file I/O and unit boundaries only):**
  - Adds dependency on workspace crate `dft-negf` (zero external crates).
  - Owns the Wannier90 `*_hr.dat` parser (converting `eV` $\to$ `Ha` via `dft_units::HARTREE_IN_EV = 27.211386245988` without pre-dividing by $g(\mathbf{R})$), the Wannier90 `seedname_htB.dat` writer (`Ha` $\to$ `eV`, public `tran_read_ht = .true.` format), and the bulk transport CLI entry point / JSON+CSV outputs.

### 3. Frozen P2a conventions

- **Bloch & degeneracy convention (1:1 with ADR 0059/0060):**
  $$H_{\text{direct}}(\mathbf{k}) = \sum_{\mathbf{R} \in \mathcal{R}} \frac{1}{g(\mathbf{R})} e^{+i 2\pi \mathbf{k}\cdot\mathbf{R}} H(\mathbf{R}), \qquad \langle \mathbf{0}, i | \hat{H} | \mathbf{R}, j \rangle = \frac{1}{g(\mathbf{R})} H_{ij}(\mathbf{R}).$$
  `1/g(R)` is applied **exactly once** during transverse folding along transport axis $t \in \{0, 1, 2\}$ with ascending transverse axes $(p_0, p_1)$.
- **Fail-closed validation:** Rejects missing $-\mathbf{R}$, $g(\mathbf{R}) = 0$, $g(\mathbf{R}) \ne g(-\mathbf{R})$, duplicate $\mathbf{R}$, non-finite entries, shape mismatches, and $H(\mathbf{R}) \ne H(-\mathbf{R})^\dagger$ (default relative Frobenius tolerance $10^{-12}$).
- **Exact packing by default; explicit fail-closed truncation only on request:** $n_{\text{PL}} = \max(1, R_{\max})$ with $[H_{00}]_{a,b} = H_{1\text{D}}(b - a; \mathbf{k}_\perp)$ and $[H_{01}]_{a,b} = H_{1\text{D}}(n_{\text{PL}} + b - a; \mathbf{k}_\perp)$ matching Phase 1 `Lead::h01` (`<n|H|n+1>`). Opt-in truncation (`max_layer_cells`, `max_dropped_norm`) always reports dropped Frobenius and spectral/1-norm sums, fails closed above threshold, and explicitly documents that dropped-hopping norms bound band error (Weyl) but do **not** bound transmission error.

## Consequences and Verification Gates

Acceptance of P2a requires all verification levels specified in [`docs/research/negf-phase2-design.md`](../research/negf-phase2-design.md):
- **Level 1 (Formal Lean 4):** `formal/BaandiMath/BaandiMath/NegfPrincipalLayer.lean` passes `scripts/check_lean.sh` with zero `sorry`/`admit`/custom axioms (`{propext, Classical.choice, Quot.sound}` only), proving folded/principal-layer Hermiticity, exact unitary Bloch-folding equivalence, $\mathbf{k}_\perp$-averaging channel/transmission bounds, and exact two-right-moving-root analysis of the owner-mandated `t_1 = 1/2, t_2 = 1` scalar chain.
- **Level 2–4 (Numerical & Holdout Gates):** Independent folded-band parity $\le 10^{-10}$ Ha across all fixtures (exact mode); owner-mandated `t_1 = 1/2, t_2 = 1` chain $T(0) \to 2$ with certified `open_channels == Some(2)`; multi-orbital $|R_t| = 2, 3$ complex chains (including $g(R) > 1$ and singular $H_{01}$ decimation fallback); 3D fcc Al `[001]` with `4x4` dev and `6x6` frozen holdout $\mathbf{k}_\perp$ meshes; H-passivated armchair GNR (`W = 4, 5` dev and `W = 7, 8` frozen holdout widths); real BAANDI `subspace` `H(R)` $\to$ `dft-negf` pipeline and `*_hr.dat` / `*_htB.dat` CLI round trips.
- **Zero regressions:** Phase 1 `dft-negf` tests, Kwant/TBtrans references, and ADR 0059/0060 `subspace` behavior remain unchanged.
