# NEGF Phase 2: Real-Space $H(\mathbf{R})$ to Principal-Layer Bulk Transport (P2a) and Supercell Device Interface Design (P2b)

- **Status:** Design specification for BAANDI Issue `#222` Phase 2, written and frozen **before** inspecting any Phase 2 solver outputs.
- **Written by:** `negf-spec-lean` (Antigravity, Lane A specification & Lean 4 formal verification).
- **Relates to:** [`docs/research/negf-phase1-design.md`](negf-phase1-design.md) (Phase 1 frozen solver contract), [`docs/decisions/0072-negf-phase2-principal-layer-transport.md`](../decisions/0072-negf-phase2-principal-layer-transport.md) (ADR 0072), [`docs/research/negf-phase2-formal-map.md`](negf-phase2-formal-map.md) (Level-1 Lean 4 proofs), [`docs/decisions/0059-subspace-atomic-projection.md`](../decisions/0059-subspace-atomic-projection.md) (R4a `RealSpaceHamiltonian`), [`docs/decisions/0060-wannier90-file-interface.md`](../decisions/0060-wannier90-file-interface.md) (R4b `*_hr.dat` I/O), and Owner Comment `#7605321412` on Issue `#222`.
- **Freeze rule:** Every item marked **frozen** below is locked prior to running any Phase 2 transport solver. Changing a frozen convention, tolerance, or holdout definition after solver results are viewed requires a dated entry in the **Amendments** section stating the reason and before/after numbers.

---

## 1. Phase Split and Crate Boundaries (**frozen**)

Phase 2 bridges BAANDI's localized real-space tight-binding Hamiltonians $H(\mathbf{R})$ (produced by `dft_response::subspace::RealSpaceHamiltonian`, ADR 0059, or imported from Wannier90 `*_hr.dat`, ADR 0060) to the Phase 1 coherent two-terminal NEGF solver in `crates/dft-negf`. Following Owner Comment `#7605321412`, Phase 2 is strictly split into two stages:

1. **P2a (Implemented in this stage — Periodic Bulk / Uniform Lead Transport from $H(\mathbf{R})$):**
   - Zero bias, coherent, orthonormal tight-binding basis (no overlap matrix $S(\mathbf{R}) \ne I$), spinless or single collinear spin channel at a time.
   - Exact transverse $\mathbf{k}_\perp$ folding and principal-layer packing $H(\mathbf{R}) \mapsto (H_{00}(\mathbf{k}_\perp), H_{01}(\mathbf{k}_\perp))$ feeding the **unchanged** Phase 1 solver (`dft_negf::two_terminal` and `dft_negf::greens`).
   - Normalized $\mathbf{k}_\perp$-mesh averaged bulk transmission $T(E)$.
2. **P2b (Design frozen in Section 7; implementation deferred until P2a passes and merges):**
   - Two-terminal device constructed from a **separate** DFT + subspace supercell calculation coupled to bulk leads, with single-scalar potential alignment, outer-layer $H_{00}$ and $H_{01}$ basis/gauge matching checks, mandatory pristine-supercell zero-reflection gate, and fail-closed interface-mismatch rejection before studying defects.

### Architectural boundaries (ADR 0017)

| Crate | P2a Responsibility | Forbidden in Crate |
|---|---|---|
| `crates/dft-negf` | Pure numerical core: `principal_layer` module (`RealSpaceTightBinding`, validation, transverse folding, exact & explicit-truncated packing, direct Fourier bands, $\mathbf{k}_\perp$-mesh averaging, pristine bulk `TwoTerminalSystem` builder). Unit-agnostic internally (carries `energy_unit: String`). Phase 1 `greens.rs` and `two_terminal.rs` stay unchanged. | No file I/O, no `serde`, no logging, no `dft-units` or runtime Kwant dependency (`deps = []` in `ownership.toml`). |
| `crates/dft-response` | Existing `subspace::RealSpaceHamiltonian` (ADR 0059, Hartree a.u. internally). Unchanged in P2a. | No file I/O, no NEGF logic. |
| `crates/dft-cli` | All file I/O and unit conversion at boundaries: Wannier90 `*_hr.dat` parser (`eV` $\to$ `Ha` via `dft_units::HARTREE_IN_EV = 27.211386245988`), Wannier90 `seedname_htB.dat` writer (`Ha` $\to$ `eV`, `tran_read_ht = .true.` public layout), `baandi negf-bulk` driver, and JSON/CSV/`.dat` reports. | No numerical Green-function or decimation loops. |

---

## 2. P2a Mathematical Conventions (**frozen**)

All conventions below match BAANDI's existing `crates/dft-response/src/subspace.rs` (ADR 0059/0060) and `crates/dft-negf/src/{greens.rs,two_terminal.rs}` (Phase 1) 1:1.

### 2.1 Real-space Hamiltonian $H(\mathbf{R})$ and Wigner–Seitz degeneracy $g(\mathbf{R})$

A periodic 3D tight-binding Hamiltonian consists of:
- Orbital count per primitive cell $n_{\text{orb}} \ge 1$.
- A finite set $\mathcal{R} \subset \mathbb{Z}^3$ of **distinct** integer lattice vectors $\mathbf{R} = (R_0, R_1, R_2)$ (duplicate $\mathbf{R}$ entries are rejected fail-closed).
- For each $\mathbf{R} \in \mathcal{R}$, an integer Wigner–Seitz boundary degeneracy $g(\mathbf{R}) \in \mathbb{Z}_{\ge 1}$ (for explicit analytic tight-binding models without WS boundary sharing, $g(\mathbf{R}) = 1$) and a dense complex matrix $H(\mathbf{R}) \in \mathbb{C}^{n_{\text{orb}} \times n_{\text{orb}}}$.

**Direct Fourier interpolation convention** (exact match to `RealSpaceHamiltonian::interpolate_matrix` in `crates/dft-response/src/subspace.rs`):
$$
H_{\text{direct}}(\mathbf{k}) = \sum_{\mathbf{R} \in \mathcal{R}} \frac{1}{g(\mathbf{R})} \, e^{+i 2\pi \mathbf{k} \cdot \mathbf{R}} \, H(\mathbf{R}), \qquad \mathbf{k} = (k_0, k_1, k_2) \in \mathbb{R}^3 \text{ (fractional)}.
$$
Equivalently, with Bloch states $|\phi_{j,\mathbf{k}}\rangle = N^{-1/2} \sum_{\mathbf{R}} e^{+i 2\pi \mathbf{k}\cdot\mathbf{R}} |\mathbf{R}, j\rangle$, the physical real-space hopping matrix element between home cell $\mathbf{0}$ and cell $\mathbf{R}$ is:
$$
\langle \mathbf{0}, i | \hat{H} | \mathbf{R}, j \rangle = \frac{1}{g(\mathbf{R})} \, H_{ij}(\mathbf{R}).
$$

**Single-application rule for $1/g(\mathbf{R})$ (frozen):**
- Stored $H(\mathbf{R})$ matrices (both in `RealSpaceHamiltonian` and in `*_hr.dat`) are **unweighted** by $1/g(\mathbf{R})$.
- The factor $1/g(\mathbf{R})$ is applied **exactly once**, during transverse folding (Section 2.3). Parsers in `dft-cli` MUST preserve raw $H(\mathbf{R})$ and $g(\mathbf{R})$ separately and MUST NOT pre-divide by $g(\mathbf{R})$.

### 2.2 Fail-closed input validation

Before any folding or transport solve, `RealSpaceTightBinding` validation MUST reject with a typed error (never silently symmetrizing, dropping, or repairing invalid inputs):
1. Empty orbital count ($n_{\text{orb}} = 0$) or empty hopping list ($\mathcal{R} = \emptyset$).
2. Any matrix with shape $\ne (n_{\text{orb}}, n_{\text{orb}})$ or any non-finite (`NaN` or `±inf`) entry.
3. Any duplicate lattice vector $\mathbf{R}$.
4. Any zero degeneracy $g(\mathbf{R}) = 0$.
5. Missing inversion partner: any $\mathbf{R} \in \mathcal{R}$ for which $-\mathbf{R} \notin \mathcal{R}$.
6. Asymmetric degeneracy: any $\mathbf{R} \in \mathcal{R}$ with $g(\mathbf{R}) \ne g(-\mathbf{R})$.
7. Non-Hermitian hopping pair: let $s_{\text{ref}} = \max_{\mathbf{R}' \in \mathcal{R}} \|H(\mathbf{R}')\|_F$ (falling back to $1.0$ if $s_{\text{ref}} = 0$). Every $\mathbf{R} \in \mathcal{R}$ must satisfy:
   $$
   \frac{\|H(\mathbf{R}) - H(-\mathbf{R})^\dagger\|_F}{\max\!\left(\|H(\mathbf{R})\|_F,\, \|H(-\mathbf{R})\|_F,\, s_{\text{ref}}\right)} \le \tau_{\text{herm}}, \qquad \tau_{\text{herm}} = 10^{-12} \text{ (default)}.
   $$
   (In particular, for $\mathbf{R} = \mathbf{0}$, $H(\mathbf{0})$ must be Hermitian within $\tau_{\text{herm}}$.)

### 2.3 Transport axis and exact transverse $\mathbf{k}_\perp$ folding

The caller selects a lattice transport axis $t \in \{0, 1, 2\}$ (primitive vector $\mathbf{a}_t$). The two remaining transverse axes $(p_0, p_1)$ are ordered **strictly ascending**:
- `TransportAxis::A0` ($t = 0$): $(p_0, p_1) = (1, 2)$, $\mathbf{k}_\perp = (k_1, k_2)$, $\mathbf{R}_\perp = (R_1, R_2)$.
- `TransportAxis::A1` ($t = 1$): $(p_0, p_1) = (0, 2)$, $\mathbf{k}_\perp = (k_0, k_2)$, $\mathbf{R}_\perp = (R_0, R_2)$.
- `TransportAxis::A2` ($t = 2$): $(p_0, p_1) = (0, 1)$, $\mathbf{k}_\perp = (k_0, k_1)$, $\mathbf{R}_\perp = (R_0, R_1)$.

For any finite fractional transverse wavevector $\mathbf{k}_\perp = (k_{p_0}, k_{p_1}) \in \mathbb{R}^2$, the exact transverse-folded 1D tight-binding hopping at longitudinal displacement $R_t \in \mathbb{Z}$ is:
$$
H_{1\text{D}}(R_t; \mathbf{k}_\perp) = \sum_{\substack{\mathbf{R} \in \mathcal{R} \\ R[t] = R_t}} \frac{1}{g(\mathbf{R})} \, H(\mathbf{R}) \, \exp\!\big(+i 2\pi (k_{p_0} R_{p_0} + k_{p_1} R_{p_1})\big).
$$
Under $H(-\mathbf{R}) = H(\mathbf{R})^\dagger$ and $g(-\mathbf{R}) = g(\mathbf{R})$, this satisfies the exact Hermiticity identity (formally verified in `BaandiMath.NegfPrincipalLayer.folded1D_conjTranspose`):
$$
H_{1\text{D}}(-R_t; \mathbf{k}_\perp) = H_{1\text{D}}(R_t; \mathbf{k}_\perp)^\dagger.
$$

### 2.4 Exact principal-layer packing (default, zero dropped terms)

Let the active longitudinal range be:
$$
R_{\max} = \max\!\left(\{0\} \cup \left\{|R_t| : \mathbf{R} \in \mathcal{R},\, \|H(\mathbf{R})\|_F > 0\right\}\right).
$$
In the **default exact packing mode** (`TruncationPolicy::Exact`):
- Principal-layer thickness (primitive cells per layer):
  $$
  n_{\text{PL}} = \max(1, R_{\max}).
  $$
- Principal-layer matrix dimension: $N_{\text{PL}} = n_{\text{PL}} \cdot n_{\text{orb}}$.
- Orbital ordering inside a principal layer: flat index `idx(a, alpha) = a * n_orb + alpha` for primitive cell $a \in \{0, \dots, n_{\text{PL}} - 1\}$ along $+\mathbf{a}_t$ and orbital $\alpha \in \{0, \dots, n_{\text{orb}} - 1\}$.
- Principal-layer on-site and nearest-neighbor forward coupling blocks ($0 \le a, b < n_{\text{PL}}$):
  $$
  \big[H_{00}(\mathbf{k}_\perp)\big]_{(a,\alpha),(b,\beta)} = \big[H_{1\text{D}}(b - a; \mathbf{k}_\perp)\big]_{\alpha\beta},
  $$
  $$
  \big[H_{01}(\mathbf{k}_\perp)\big]_{(a,\alpha),(b,\beta)} = \big[H_{1\text{D}}(n_{\text{PL}} + b - a; \mathbf{k}_\perp)\big]_{\alpha\beta}.
  $$
  Here $H_{1\text{D}}(r; \mathbf{k}_\perp) \equiv 0$ whenever $r$ has no terms in $\mathcal{R}$.

**Exact properties (formally verified in Lean 4, Section 6):**
1. **Zero dropped terms:** Because $|b - a| \le n_{\text{PL}} - 1$ and every longitudinal coupling $|r| \le n_{\text{PL}}$ appears in either $H_{00}$ (for $|r| < n_{\text{PL}}$), $H_{01}$ (for $1 \le r \le n_{\text{PL}}$), or $H_{10} = H_{01}^\dagger$ (for $-n_{\text{PL}} \le r \le -1$), all couplings to second-nearest and farther principal layers ($|s| \ge 2$) vanish identically: $|s n_{\text{PL}} + b - a| \ge n_{\text{PL}} + 1 > R_{\max}$.
2. **Hermiticity:** $H_{00}(\mathbf{k}_\perp)^\dagger = H_{00}(\mathbf{k}_\perp)$ and $H_{10}(\mathbf{k}_\perp) = H_{01}(\mathbf{k}_\perp)^\dagger$.
3. **Sign parity with Phase 1 `dft-negf`:** $H_{01}(\mathbf{k}_\perp) = \langle P | \hat{H} | P + 1 \rangle$ couples principal layer $P$ to $P + 1$ in the $+\mathbf{a}_t$ direction, matching `Lead::h01` in `crates/dft-negf/src/two_terminal.rs`. With Bloch factor $l = e^{+i 2\pi n_{\text{PL}} k_t}$, the folded Bloch Hamiltonian is
   $$
   H_{\text{PL}}(k_t; \mathbf{k}_\perp) = H_{00}(\mathbf{k}_\perp) + e^{+i 2\pi n_{\text{PL}} k_t} H_{01}(\mathbf{k}_\perp) + e^{-i 2\pi n_{\text{PL}} k_t} H_{01}(\mathbf{k}_\perp)^\dagger,
   $$
   and its phase derivative $\frac{dH_{\text{PL}}}{d\theta} = i(l H_{01} - l^* H_{01}^\dagger)$ ($\theta = 2\pi n_{\text{PL}} k_t$) matches `open_channels` in `two_terminal.rs` line 455 identically.
4. **Pristine bulk two-terminal system:** For a pristine bulk lead of $M \ge 1$ device principal layers (default $M = 1$): `left = Lead { h00, h01 }`, `right = Lead { h00, h01 }`, `device = h00` (or block-tridiagonal $M$-layer stack with `h00` on diagonal and `h01` on superdiagonal), `v_left_device = h01` (first block column for $M > 1$), `v_device_right = h01` (last block row for $M > 1$).
5. **Singular $H_{01}$ note:** Because $n_{\text{PL}} + b - a \le n_{\text{PL}} \iff b \le a$, in exact packing $H_{01}$ is block lower-triangular with diagonal blocks $H_{1\text{D}}(n_{\text{PL}}; \mathbf{k}_\perp)$. Whenever only a proper subset of orbitals hops at distance $R_{\max}$ (common in multi-orbital and DFT/Wannier90 Hamiltonians), $H_{01}$ is singular; Phase 1 `SurfaceMethod::Auto` automatically falls back from Bloch modes to checked Lopez Sancho–Rubio decimation gated by `dyson_tol = 1e-8`.

### 2.5 Explicit optional truncation mode (never silent)

When a caller explicitly opts into `TruncationPolicy::Truncated { max_layer_cells, max_dropped_norm }` (requiring `max_layer_cells >= 1` and finite `max_dropped_norm >= 0.0`):
- The layer size is capped at $n_{\text{PL}} = \min(\max(1, R_{\max}), \text{max\_layer\_cells})$ (or `max_layer_cells` when smaller than $R_{\max}$), and all terms with $|R_t| > n_{\text{PL}}$ are omitted from $(H_{00}, H_{01})$.
- Every pack call returns a `PackingReport` recording:
  - `n_pl: usize` and `r_max_input: usize`,
  - `dropped_terms_count: usize` (number of dropped longitudinal $R_t$ entries with $|R_t| > n_{\text{PL}}$ and nonzero norm),
  - `dropped_frobenius_norm: f64` $= \sqrt{\sum_{|R_t| > n_{\text{PL}}} \|H_{1\text{D}}(R_t; \mathbf{k}_\perp)\|_F^2}$,
  - `dropped_spectral_sum: f64` $= \sum_{|R_t| > n_{\text{PL}}} \|H_{1\text{D}}(R_t; \mathbf{k}_\perp)\|_2$ (spectral / operator 2-norm sum, i.e., $\ell_1$-in-$R_t$ spectral norm),
  - `dropped_frobenius_sum: f64` $= \sum_{|R_t| > n_{\text{PL}}} \|H_{1\text{D}}(R_t; \mathbf{k}_\perp)\|_F$ (upper bound on `dropped_spectral_sum`).
- **Fail-closed gate:** If `dropped_frobenius_norm > max_dropped_norm` OR `dropped_spectral_sum > max_dropped_norm`, packing returns a typed `PrincipalLayerError::DroppedNormExceeded` error rather than proceeding.
- **Explicit physical warning (frozen):** By Weyl's eigenvalue perturbation theorem, `dropped_spectral_sum` $= \sum_{|R_t| > n_{\text{PL}}} \|H_{1\text{D}}(R_t; \mathbf{k}_\perp)\|_2$ rigorously bounds the Bloch band error:
  $$
  \max_{k_t,\, \nu} \left| E_{\text{trunc},\nu}(k_t, \mathbf{k}_\perp) - E_{\text{exact},\nu}(k_t, \mathbf{k}_\perp) \right| \le \sum_{|R_t| > n_{\text{PL}}} \|H_{1\text{D}}(R_t; \mathbf{k}_\perp)\|_2.
  $$
  **However, the dropped-hopping norm does NOT bound the transmission error $|T_{\text{trunc}}(E) - T_{\text{exact}}(E)|$!** Near a band edge, Van Hove singularity, flat band, or narrow avoided crossing, an arbitrarily small perturbation $\delta H$ can open or close an entire propagating channel ($\Delta T = \pm 1$) or shift a sharp resonance by $O(1)$. Exact packing (`TruncationPolicy::Exact`) is therefore always the default.

### 2.6 Exact unitary Bloch-folding equivalence and independent band gate

Define the $n_{\text{PL}} \times n_{\text{PL}}$ Bloch-DFT matrix $U(k_t)$ tensored with $I_{n_{\text{orb}}}$,
$$
\big[U(k_t) \otimes I_{n_{\text{orb}}}\big]_{(a,\alpha),(m,\beta)} = \frac{\delta_{\alpha\beta}}{\sqrt{n_{\text{PL}}}} \, \exp\!\left(+i 2\pi \left(k_t + \frac{m}{n_{\text{PL}}}\right) a\right), \qquad a, m \in \{0, \dots, n_{\text{PL}}-1\}.
$$
Under exact packing ($H_{1\text{D}}(r) = 0$ for $|r| > n_{\text{PL}}$) and Hermiticity, $U(k_t) \otimes I_{n_{\text{orb}}}$ is unitary and satisfies (formally proved in `BaandiMath.NegfPrincipalLayer.principalLayer_unitary_bloch_folding_equivalence`):
$$
\big(U(k_t) \otimes I_{n_{\text{orb}}}\big)^\dagger \, H_{\text{PL}}(k_t; \mathbf{k}_\perp) \, \big(U(k_t) \otimes I_{n_{\text{orb}}}\big) = \operatorname{blockdiag}_{m=0}^{n_{\text{PL}}-1} H_{\text{direct}}\!\left(k_t + \frac{m}{n_{\text{PL}}},\, \mathbf{k}_\perp\right).
$$
In radian notation $\kappa_t = 2\pi k_t$, the unfolded wavevectors are $\kappa_t + 2\pi m / n_{\text{PL}}$ ($m = 0, \dots, n_{\text{PL}} - 1$).

**Independent folded-band parity gate (frozen):**
- For every fixture under exact packing, the sorted eigenvalues of $H_{\text{PL}}(k_t; \mathbf{k}_\perp)$ MUST agree with the sorted union of eigenvalues of $H_{\text{direct}}(k_t + m/n_{\text{PL}}, \mathbf{k}_\perp)$ ($m = 0, \dots, n_{\text{PL}} - 1$) evaluated directly from the original 3D $H(\mathbf{R})$ to:
  $$
  \max_{k_t,\, \mathbf{k}_\perp,\, \nu} \left| \lambda_{\text{PL},\nu}(k_t, \mathbf{k}_\perp) - \lambda_{\text{direct},\nu}(k_t, \mathbf{k}_\perp) \right| \le 10^{-10} \text{ Ha}
  $$
  (or $10^{-10}$ in model energy units for dimensionless tight-binding fixtures).

### 2.7 Transverse $\mathbf{k}_\perp$-mesh averaging

Given a finite transverse mesh $\{(\mathbf{k}_{\perp, q}, w_q)\}_{q=1}^{N_\perp}$ validated fail-closed ($N_\perp \ge 1$, every $\mathbf{k}_{\perp, q}$ finite, every $w_q > 0$ finite, $|\sum_{q=1}^{N_\perp} w_q - 1| \le 10^{-12}$; default uniform Gamma-centered $M_0 \times M_1$ mesh with $k_{p_0} = i_0 / M_0$, $k_{p_1} = i_1 / M_1$, $w_q = 1 / (M_0 M_1)$):
$$
T(E) = \sum_{q=1}^{N_\perp} w_q \, T(E, \mathbf{k}_{\perp, q}) \;\xrightarrow{\text{uniform}}\; \frac{1}{N_\perp} \sum_{q=1}^{N_\perp} T(E, \mathbf{k}_{\perp, q}).
$$
Diagnostic reporting per energy $E$:
- `transmission`: $T(E)$ (weighted average).
- `transmission_reverse`: $\sum_q w_q T_{RL}(E, \mathbf{k}_{\perp, q})$.
- `max_reverse_diff`: $\max_q |T_{LR}(E, \mathbf{k}_{\perp, q}) - T_{RL}(E, \mathbf{k}_{\perp, q})|$.
- `max_ward_error`: $\max_q \text{ward\_relative\_error}(E, \mathbf{k}_{\perp, q})$.
- `certified_channels_avg: Option<f64>`: $\sum_q w_q N_{\text{ch}}(E, \mathbf{k}_{\perp, q})$ if **every** $q$ has certified `open_channels_left == open_channels_right == Some(N_q)`, otherwise `None` together with `unresolved_kperp_count: usize` (never silently dropping or zeroing unresolved $\mathbf{k}_\perp$ points!).
- Exact bounds (formally proved in `BaandiMath.NegfPrincipalLayer`): $0 \le T(E) \le \max_q N_{\text{ch}}(E, \mathbf{k}_{\perp, q})$, and constant integer channel counts across $\mathbf{k}_\perp$ are preserved identically.

### 2.8 Energy units and I/O formats (**frozen**)

- Internal BAANDI energy unit: **Hartree (`Ha`)** (matching `docs/physics-conventions.md` and ADR 0059/0060).
- `dft-negf` internal API: unit-agnostic (`energy_unit: String`), matching Phase 1.
- `dft-cli` Wannier90 `*_hr.dat` parser: reads `num_wann`, `nrpts`, `nrpts` whitespace-separated integer degeneracies $g(\mathbf{R}_p)$ (15 per line in writer, arbitrary whitespace in reader), and `nrpts * num_wann * num_wann` records `R0 R1 R2 m n Re Im` (1-based $m, n \in [1, n_{\text{orb}}]$, energies in `eV`), converting `eV` $\to$ `Ha` via `dft_units::HARTREE_IN_EV = 27.211386245988`, validating completeness/uniqueness of all `(R, m, n)` entries, and storing raw $H(\mathbf{R})$ (Ha) alongside $g(\mathbf{R})$ without dividing by $g(\mathbf{R})$.
- `dft-cli` Wannier90 `seedname_htB.dat` writer (for external Wannier90 3.x `tran_read_ht = .true.` interoperability, public format specification): writes a documented header line stating energy unit (`eV`), $\mathbf{k}_\perp$, and $n_{\text{PL}}$, followed by $N_{\text{PL}}$ and the `H00` and `H01` blocks converted `Ha` $\to$ `eV` via `dft_units::HARTREE_IN_EV`.

---

## 3. Owner-Mandated First No-DFT Regression: Scalar Chain (`t_1 = 1/2, t_2 = 1`) (**frozen**)

Per Owner Comment `#7605321412` on `#222`, the very first no-DFT regression tests a 1D scalar chain with next-nearest-neighbor hopping whose single unfolded band supports **two** right-moving modes at $E = 0$:

- **Hamiltonian ($n_{\text{orb}} = 1$, $g(R) = 1$, model unit `"t"`):**
  $$
  H(0) = 0, \qquad H(\pm 1) = t_1 = \frac{1}{2}, \qquad H(\pm 2) = t_2 = 1.
  $$
- **Unfolded 1-band dispersion** ($\kappa = 2\pi k_t \in (-\pi, \pi]$):
  $$
  E(\kappa) = \cos\kappa + 2\cos(2\kappa) = 4\cos^2\kappa + \cos\kappa - 2,
  $$
  with group velocity
  $$
  v(\kappa) = \frac{dE}{d\kappa} = -\sin\kappa - 4\sin(2\kappa) = -\sin\kappa\,(1 + 8\cos\kappa).
  $$
- **Exact extrema (band edges / Van Hove singularities):**
  - $\kappa = 0$ ($\cos\kappa = 1$): $E = +3$ (global maximum).
  - $\kappa = \pi$ ($\cos\kappa = -1$): $E = +1$ (local maximum).
  - $\cos\kappa = -1/8$ ($\kappa = \pm\arccos(-1/8) \approx \pm 1.696124\text{ rad}$): $E_{\min} = -33/16 = -2.0625$ (global minimum).
- **Exact propagating roots and velocities at $E = 0$:**
  Setting $4c^2 + c - 2 = 0$ ($c = \cos\kappa$) gives:
  $$
  c_+ = \frac{-1 + \sqrt{33}}{8} \approx +0.5930703308172536, \qquad c_- = \frac{-1 - \sqrt{33}}{8} \approx -0.8430703308172536,
  $$
  both strictly inside $(-1, 1)$, yielding **four** distinct propagating roots in $(-\pi, \pi]$:
  - **Two right-moving modes ($v > 0$):**
    1. $\kappa_1 = -\arccos(c_+) \approx -0.935933731352\text{ rad}$, $v(\kappa_1) = +\sqrt{33}\sin(\arccos c_+) > 0$;
    2. $\kappa_2 = +\arccos(c_-) \approx +2.573802592953\text{ rad}$, $v(\kappa_2) = +\sqrt{33}\sin(\arccos c_-) > 0$.
  - **Two left-moving modes ($v < 0$):** $-\kappa_1$ and $-\kappa_2$.
  - **Key channel-counting contract:** There is only **1** unfolded band label, yet **2** propagating right-moving modes at $E = 0$! Channel counting MUST count propagating roots with positive group velocity and multiplicity, NEVER distinct band labels.
- **Exact channel count $N_{\text{ch}}(E)$ and pristine transmission $T(E)$ ($\eta \to 0^+$):**
  - $E \in (-2.0625, +1)$: $N_{\text{ch}}(E) = 2$, $T(E) = 2$ (including $T(0) \to 2$).
  - $E \in (+1, +3)$: $N_{\text{ch}}(E) = 1$, $T(E) = 1$.
  - $E < -2.0625$ or $E > +3$: $N_{\text{ch}}(E) = 0$, $T(E) = 0$.
- **Exact principal-layer packing ($R_{\max} = 2 \implies n_{\text{PL}} = 2$, $N_{\text{PL}} = 2$):**
  $$
  H_{00} = \begin{pmatrix} 0 & 1/2 \\ 1/2 & 0 \end{pmatrix}, \qquad H_{01} = \begin{pmatrix} 1 & 0 \\ 1/2 & 1 \end{pmatrix}.
  $$
  The folded eigenvalues of $H_{\text{PL}}(\theta) = H_{00} + e^{i\theta} H_{01} + e^{-i\theta} H_{01}^\dagger$ ($\theta = 2\kappa$) are $2\cos(2\kappa) \pm \cos\kappa = E(\kappa)$ and $E(\kappa + \pi)$.

---

## 4. Test Systems, Tolerances, and Frozen Holdouts (**frozen**)

All default Phase 1 solver settings remain unchanged (`eta = 1e-9`, `decimation_tol = 1e-13`, `max_decimation_steps = 200`, `solve_residual_tol = 1e-9`, `hermiticity_tol = 1e-12`, `surface_method = SurfaceMethod::Auto`, `dyson_tol = 1e-8`).

### Global P2a Gate Tolerances (**frozen**)

| Gate | Requirement | Frozen Bound |
|---|---|---|
| Folded-band parity (exact packing) | $\max |\lambda_{\text{PL}} - \lambda_{\text{direct}}|$ vs original $H(\mathbf{R})$ | $\le 10^{-10}$ (Ha or model unit) |
| Pristine bulk transmission (in-band/gap, $\ge 0.05$ band-width unit from edges) | $|T(E) - N_{\text{ch}}(E)|$ at $\eta = 10^{-9}$ | $\le 10^{-6}$ |
| Left/right reciprocity | $|T_{LR} - T_{RL}|$ | $\le 10^{-9}$ |
| Imaginary part of Caroli trace | $|\operatorname{Im} T|$ | $\le 10^{-12}$ |
| Channel upper bound & positivity | $-10^{-9} \le T \le N_{\text{ch}} + 10^{-9}$ | exact per point & averaged |
| Lossless Ward identity | relative error at $\eta = 10^{-9}$ | $\le 10^{-6}$ |
| Retarded signs | $\lambda_{\min}(\Gamma_{L,R}) \ge -10^{-10} \max|\lambda|$; $\operatorname{Im}\operatorname{Tr} g_{L,R} \le 0$ | every point |
| Fail-closed validation & truncation | missing $-R$, $g(R)\ne g(-R)$, $g=0$, duplicate $R$, non-Hermitian $H(R)$, dropped norm $> \text{max\_dropped\_norm}$ | typed `Err(...)`, never a value |

### Fixture A: Scalar chain (`t_1 = 1/2, t_2 = 1`, `n_PL = 2`)

- **Development energies (8 points):** `[-2.5, -1.5, -0.5, 0.0, 0.5, 1.5, 2.5, 3.5]`.
- **$\eta$-convergence ladder at $E = 0$:** $\eta \in \{10^{-4}, 10^{-6}, 10^{-9}\}$, verifying monotonic convergence to $2$ with $|T(0) - 2| \le 10^{-6}$ at $\eta = 10^{-9}$ and certified `open_channels == Some(2)`.
- **Folded-band check points:** $k_t \in \{0.0, 0.13, 0.25, 0.37, 0.50, 0.71\}$.
- **Explicit truncation negative & positive controls:**
  - `max_layer_cells = 1, max_dropped_norm = 0.5` $\to$ typed `DroppedNormExceeded` error.
  - `max_layer_cells = 1, max_dropped_norm = 2.5` $\to$ succeeds, reports `dropped_frobenius_norm = sqrt(2)` and `dropped_spectral_sum = 2.0`, and produces $T_{\text{trunc}}(0) = 1 \ne 2$ (demonstrating that a bounded hopping norm does not bound $\Delta T$).
- **Frozen Holdout A (10 energies, evaluated once after dev passes):** `[-3.0, -1.9, -1.1, -0.25, 0.35, 0.85, 1.25, 2.15, 2.85, 4.0]`.

### Fixture B: 1D multi-orbital complex chains (`|R_t| = 2, 3`, singular $H_{01}$, $g(R) > 1$)

- **B1 (`|R_t| = 2`, $n_{\text{orb}} = 2$, $n_{\text{PL}} = 2$, $N_{\text{PL}} = 4$):**
  - On-site $H(0) = \begin{pmatrix} -0.2 & 0.15 e^{i\phi} \\ 0.15 e^{-i\phi} & 0.25 \end{pmatrix}$, nearest $H(+1) = \begin{pmatrix} -0.6 e^{i 0.17} & 0.25 i \\ -0.2 i & -0.45 e^{-i 0.11} \end{pmatrix}$ ($g(\pm 1) = 1$), next-nearest $H(+2) = \begin{pmatrix} 0.7 & 0.1 e^{i\phi} \\ 0.05 & -0.5 \end{pmatrix}$ with synthetic WS boundary degeneracy $g(\pm 2) = 2$ (so effective hopping is $H(\pm 2)/2$), and $H(-R) = H(R)^\dagger$.
  - Dev phase: $\phi_{\text{dev}} = 0.23\text{ rad}$.
- **B2 (`|R_t| = 3`, $n_{\text{orb}} = 2$, $n_{\text{PL}} = 3$, $N_{\text{PL}} = 6$, rank-1 singular $H_{01}$):**
  - Same $H(0), H(\pm 1), H(\pm 2)$ (with $g = 1$) plus rank-1 third-neighbor hopping $H(+3) = \begin{pmatrix} 0.3 e^{i\phi} & 0 \\ 0 & 0 \end{pmatrix}$, $H(-3) = H(+3)^\dagger$. Because $H_{1\text{D}}(+3)$ has rank $1 < 2$, $H_{01}$ is strictly singular and exercises `SurfaceMethod::Auto` decimation fallback with Dyson residual $\le 10^{-8}$.
- **Dev energies (B1 & B2):** 11-point uniform grid `[-2.0, -1.6, -1.2, -0.8, -0.4, 0.0, 0.4, 0.8, 1.2, 1.6, 2.0]` (excluding points within $0.05$ of any unfolded-band extremum; reported separately if edge-adjacent).
- **Frozen Holdout B (evaluated once after dev passes):**
  - Alternate Peierls phase $\phi_{\text{holdout}} = 0.41\text{ rad}$ on both B1 and B2,
  - Holdout energies `[-1.85, -1.05, -0.35, 0.25, 0.95, 1.55]`,
  - Direction-reversal check $H'(R) = H(-R)$ verifying $|T'(E) - T(E)| \le 10^{-9}$.

### Fixture C: 3D oriented fcc Al `[001]` tight-binding cell with explicit $\mathbf{k}_\perp$ mesh (`4x4` dev, `6x6` holdout)

- **Geometry:** Conventional cubic fcc `[001]` cell (4 atoms/cell at $(0,0,0), (0, \tfrac{1}{2}, \tfrac{1}{2}), (\tfrac{1}{2}, 0, \tfrac{1}{2}), (\tfrac{1}{2}, \tfrac{1}{2}, 0)$, transport along `[001]` axis $t = 2$, transverse axes $(0, 1)$).
- **Analytic 3D multi-orbital fcc `[001]` benchmark (Hartree units, no-DFT fast gate):** 1 $s$-like orbital per fcc atom ($n_{\text{orb}} = 4$), 12 nearest-neighbor hoppings $t_{\text{NN}} = -0.04\text{ Ha}$ (covering $R_t \in \{-1, 0, +1\}$ and transverse neighbors $R_\perp \in \{-1, 0, +1\}^2$) and 6 next-nearest-neighbor hoppings $t_{\text{NNN}} = -0.008\text{ Ha}$ (at $\pm \mathbf{a}_0, \pm \mathbf{a}_1, \pm \mathbf{a}_2$, giving $R_{\max} = 1$ or with a second-shell `[002]` coupling $t_2 = 0.004\text{ Ha}$ giving $n_{\text{PL}} = 2$!). Let's include the `[002]` next-layer coupling $t_2 = 0.004\text{ Ha}$ along all three cubic axes (preserving full cubic symmetry and testing $n_{\text{PL}} = 2$ in 3D!).
- **Dev $\mathbf{k}_\perp$ mesh:** Gamma-centered $4 \times 4$ (`16` points), dev energies `[-0.20, -0.10, 0.0, +0.10, +0.20]` Ha. (Note: at high-symmetry $\mathbf{k}_\perp$ such as $\Gamma$ or $X$, exact cubic degeneracies intentionally cause Phase 1 `open_channels` to return `None` per Amendment 7 while Caroli $T(E, \mathbf{k}_\perp)$ remains exact; the gate verifies $T(E)$ against the independent unfolded-band positive-velocity root counter across all $\mathbf{k}_\perp$ and records `unresolved_kperp_count` verbatim.)
- **Frozen Holdout C (evaluated once after dev passes):**
  - Gamma-centered $6 \times 6$ (`36` points) transverse mesh,
  - Holdout energies `[-0.15, -0.05, +0.05, +0.15]` Ha,
  - Cubic axis-permutation invariance check: transport along $t = 0$, $t = 1$, and $t = 2$ produces identical $\mathbf{k}_\perp$-averaged $T(E)$ within $10^{-9}$.
- **Real DFT fcc Al `[001]` (EC2 validation when Al UPF is present):** When an Al norm-conserving UPF is available in the EC2 validation environment, run BAANDI SCF + `subspace` ($s+p$ atomic projection) on oriented fcc Al `[001]` and evaluate `4x4` dev and `6x6` holdout $\mathbf{k}_\perp$-averaged bulk $T(E)$ through the identical P2a pipeline (recording UPF SHA-256 and never committing UPFs).

### Fixture D: H-passivated Armchair Graphene Nanoribbon (AGNR, elongated cell; dev width vs holdout width)

- **Model:** Armchair graphene nanoribbon of width $W$ dimer lines ($n_{\text{orb}} = 2W$ carbon $p_z$ orbitals per 1D periodic cell of length $3 a_{\text{CC}}$ along transport axis $t = 0$; transverse directions vacuum-padded so $R_\perp = (0, 0)$, $\mathbf{k}_\perp = (0, 0)$). Nearest-neighbor carbon–carbon hopping $t_1 = -2.7\text{ eV}$ converted to Hartree (`-2.7 / 27.211386245988 Ha`, spanning $R_0 \in \{-1, 0, +1\}$). To test $n_{\text{PL}} = 2$ on the elongated ribbon cell without shifting the $W = 4, 7$ band edges into $E = 0$, the optional second-cell longitudinal hopping is $H_{\text{long}}(R_0 = \pm 2) = t_{\text{long}} I_{2W}$ with $t_{\text{long}} = -0.05\text{ eV}$ (`-0.05 / 27.211386245988 Ha`, shifting every band by $2 t_{\text{long}} \cos(2\kappa) \in [-0.1, +0.1]\text{ eV}$, keeping $E = 0$ deep inside the $W = 4, 7$ gaps while strictly requiring $|R_0| = 2 \implies n_{\text{PL}} = 2$).
- **Development widths:**
  - $W_{\text{dev}} = 5$ ($10$ orbitals/cell, $3p+2$ metallic class: $T(0) = 1$ for $t_{\text{long}} = 0$), tested with both $t_{\text{long}} = 0$ ($n_{\text{PL}} = 1$) and $t_{\text{long}} = -0.05\text{ eV}$ ($n_{\text{PL}} = 2$).
  - $W_{\text{dev}} = 4$ ($8$ orbitals/cell, $3p+1$ semiconducting class: $T(0) = 0$ inside the gap), tested with $t_{\text{long}} = 0$ and $t_{\text{long}} = -0.05\text{ eV}$.
  - Dev energies: `[-0.10, -0.05, 0.0, +0.05, +0.10]` Ha.
- **Frozen Holdout D (evaluated once after dev passes):**
  - Holdout widths $W_{\text{holdout}} = 7$ ($14$ orbitals/cell, semiconducting, $t_{\text{long}} = -0.05\text{ eV}$, $n_{\text{PL}} = 2$) and $W_{\text{holdout}} = 8$ ($16$ orbitals/cell, metallic for $t_{\text{long}} = 0$, $n_{\text{PL}} = 1$),
  - Holdout energies: `[-0.08, -0.03, 0.0, +0.03, +0.08]` Ha.
- **Gates:** Folded-band parity $\le 10^{-10}$ Ha; integer Landauer plateaus matching independent unfolded-band positive-velocity root counts to $|T(E) - N_{\text{ch}}(E)| \le 10^{-6}$ at $\eta = 10^{-9}$; gap suppression $T(0) \le 10^{-6}$ for $W = 4, 7$; metallic conductance $|T(0) - 1| \le 10^{-6}$ for $W = 5, 8$ ($t_{\text{long}} = 0$).

### Fixture E: Real BAANDI `subspace` $H(\mathbf{R})$ $\to$ `dft-negf` End-to-End Bulk Pipeline

- **Fast deterministic integration test (always runs in `cargo test`):**
  - Build a real `dft_response::subspace::RealSpaceHamiltonian` (Hartree a.u., with authentic Wigner–Seitz $g(\mathbf{R}) > 1$ boundary degeneracies from `wigner_seitz_points` on a 3D mesh, e.g. $2 \times 2 \times 2$ or $4 \times 2 \times 2$ synthetic SCF/NSCF or BAANDI synthetic-UPF `subspace` run).
  - Verify BOTH paths:
    1. Direct in-memory `RealSpaceHamiltonian` (Ha) $\to$ `dft-negf::principal_layer`: folded-band parity vs `RealSpaceHamiltonian::interpolate_eigenvalues` $\le 10^{-10}$ Ha!
    2. `dft-cli` `subspace_hr.dat` (`eV`, 8-decimal Wannier90 text) write $\to$ parse $\to$ `dft-negf::principal_layer`: folded-band parity $\le 10^{-7}$ Ha (reflecting the 8-decimal text quantization $\sim 3.7 \times 10^{-10}$ Ha per entry $\times \sqrt{N_{\text{pts}}}$) and identical pristine channel counts at non-edge energies!
  - Verify `seedname_htB.dat` writer round-trip with an independent parser (checking header, $N_{\text{PL}}$, `eV` conversion, `H00` Hermiticity, and `H01` exact entry match to `1e-10` eV).
- **Real DFT UPF bulk validation (EC2, `#[ignore]` release test when UPFs are present on disk; UPFs never committed):**
  - Real BAANDI SCF + `subspace` (e.g., diamond Si $sp^3$ on a `4x4x4` mesh and/or fcc Al `[001]` $s+p$) $\to$ `subspace_hr.dat` $\to$ `baandi negf-bulk` bulk transmission with folded-band parity $\le 10^{-10}$ Ha (in-memory) and $\le 10^{-7}$ Ha (from `hr.dat`), full conservation checks, and frozen holdout energies.

---

## 5. Independent Oracles and Honest Environment Availability (**frozen**)

1. **Primary algebraic & scattering oracle (always available natively, zero external deps):**
   - Independent direct Fourier evaluator $H_{\text{direct}}(k_t, \mathbf{k}_\perp)$ from raw $(R, g(R), H(R))$ verifying the folded-band eigenvalue gate ($\le 10^{-10}$ Ha).
   - Independent unfolded-band dense root-and-velocity counter (counting roots of $\det(E I - H_{\text{direct}}(\kappa_t, \mathbf{k}_\perp)) = 0$ with $v = \partial E / \partial \kappa_t > 0$ and multiplicity) PLUS independent Phase 1 `two_terminal::open_channels` certification and scattering/transfer-matrix bulk check on the same $H(\mathbf{R})$.
2. **Kwant / TBtrans (optional external oracle):**
   - Where Kwant 1.5+ or TBtrans (SIESTA 5.4+) is installed in the validation environment (EC2 or `dev08`), compare $T(E, \mathbf{k}_\perp)$ on the exact packed $(H_{00}, H_{01})$ blocks against `kwant.smatrix` at the Phase 1 gate ($|\Delta T| \le 10^{-6}$ away from band edges). If neither binary is installed on the target host, report `not_installed` honestly in the validation ledger — never fabricate oracle numbers.
3. **Wannier90 (`seedname_htB.dat`, `tran_read_ht = .true.`):**
   - `dft-cli` writes standard `seedname_htB.dat` from the public Wannier90 3.x format documentation so external `wannier90.x` transport runs can cross-check identical principal-layer blocks when available.
4. **Quantum ESPRESSO `pwcond.x` (informational only):**
   - When `pwcond.x` is available on `dev08` for a matching bulk crystal (e.g., fcc Al `[001]`), bulk integer channel counts $N_{\text{ch}}(E, \mathbf{k}_\perp)$ may be recorded as an **informational** physical comparison. Because `pwcond.x` solves the full plane-wave scattering problem while P2a solves the projected localized subspace $H(\mathbf{R})$ (which has finite projection spilling and band-window truncation), `pwcond.x` is not a tight algebraic parity gate.

---

## 6. Level-1 Formal Verification (Lean 4)

The exact mathematical guarantees of P2a are machine-checked in Lean 4 + Mathlib in [`formal/BaandiMath/BaandiMath/NegfPrincipalLayer.lean`](../../formal/BaandiMath/BaandiMath/NegfPrincipalLayer.lean) and mapped hypothesis-by-hypothesis to Rust in [`docs/research/negf-phase2-formal-map.md`](negf-phase2-formal-map.md):

1. **Transverse-folded & principal-layer Hermiticity:** $H(-\mathbf{R}) = H(\mathbf{R})^\dagger$ and $g(-\mathbf{R}) = g(\mathbf{R}) \implies H_{1\text{D}}(-R_t; \mathbf{k}_\perp) = H_{1\text{D}}(R_t; \mathbf{k}_\perp)^\dagger$, $H_{00}(\mathbf{k}_\perp)^\dagger = H_{00}(\mathbf{k}_\perp)$, $H_{10}(\mathbf{k}_\perp) = H_{01}(\mathbf{k}_\perp)^\dagger$, and $H_{\text{PL}}(k_t; \mathbf{k}_\perp)^\dagger = H_{\text{PL}}(k_t; \mathbf{k}_\perp)$, with all $|s| \ge 2$ principal-layer couplings identically zero under exact support $|R_t| \le n_{\text{PL}}$.
2. **Exact unitary Bloch-folding equivalence:** $(U(k_t) \otimes I)^\dagger H_{\text{PL}}(k_t; \mathbf{k}_\perp) (U(k_t) \otimes I) = \operatorname{blockdiag}_{m=0}^{n_{\text{PL}}-1} H_{\text{direct}}(k_t + m/n_{\text{PL}}, \mathbf{k}_\perp)$ for any $n_{\text{PL}} \ge 1$, proving exact eigenvalue equivalence and single-application 3D-to-1D $1/g(\mathbf{R})$ factorization.
3. **Normalized $\mathbf{k}_\perp$-mesh averaging bounds:** $0 \le T_{\text{avg}}(E) \le \max_q N_{\text{ch}}(E, \mathbf{k}_{\perp, q})$ and exact preservation of constant integer channel counts across $\mathbf{k}_\perp$.
4. **Owner-mandated scalar chain exact root & velocity proof:** Exact proof that $E(\kappa) = \cos\kappa + 2\cos(2\kappa)$ attains global minimum $-33/16$ and global maximum $3$, and possesses two distinct right-moving ($dE/d\kappa > 0$) roots at $E = 0$.

---

## 7. P2b Design: Device from Separate Supercell (**frozen design; implementation deferred until P2a merges**)

Per Owner Comment `#7605321412` on Issue `#222`, P2b extends P2a to realistic scattering junctions (vacancies, substitutional impurities, interfaces, adsorbates) where the central device Hamiltonian $H^{(\text{sc})}$ is extracted from a **separate** periodic supercell DFT + subspace calculation and coupled to semi-infinite bulk leads $(H_{00}^{(L)}, H_{01}^{(L)})$ and $(H_{00}^{(R)}, H_{01}^{(R)})$ extracted from bulk lead calculations. **No P2b code lands in P2a**; P2b will be implemented on a dedicated dependent branch after P2a passes all gates and merges.

### 7.1 Supercell geometry and block partitioning

The device supercell contains, along the transport axis $+\mathbf{a}_t$:
$$
\underbrace{\text{PL}_{L,1},\, \dots,\, \text{PL}_{L,N_{\text{buf},L}}}_{\text{left bulk-like buffer } (N_{\text{buf},L} \ge 2)}
\;\Big|\;
\underbrace{\text{central scattering region } C}_{\text{defect / interface}}
\;\Big|\;
\underbrace{\text{PL}_{R,N_{\text{buf},R}},\, \dots,\, \text{PL}_{R,1}}_{\text{right bulk-like buffer } (N_{\text{buf},R} \ge 2)}.
$$
At least $N_{\text{buf}, X} \ge 2$ bulk-like principal layers per side are required so that BOTH an outermost on-site block $H_{00}^{(\text{sc, out-}X)}$ AND an outermost interlayer coupling block $H_{01}^{(\text{sc, out-}X)}$ (between $\text{PL}_{X,1}$ and $\text{PL}_{X,2}$) exist cleanly inside the supercell away from the defect!

### 7.2 Single scalar potential / energy alignment (**frozen**)

In periodic plane-wave DFT, the $\mathbf{G} = \mathbf{0}$ average electrostatic potential is set to zero independently in every cell, so a defect supercell and a bulk lead cell differ by an arbitrary constant potential offset $\Delta E_X \in \mathbb{R}$ ($X \in \{L, R\}$).

- P2b aligns each lead $X \in \{L, R\}$ to the device supercell using **strictly one real scalar energy shift** computed from the outermost buffer principal layer of the supercell:
  $$
  \Delta E_X = \frac{1}{N_{\text{PL}, X}} \operatorname{Re}\operatorname{Tr}\!\left(H_{00}^{(\text{sc, out-}X)}(\mathbf{k}_\perp) - H_{00}^{(X)}(\mathbf{k}_\perp)\right)
  $$
  (or the $\mathbf{k}_\perp$-averaged / $\mathbf{R} = \mathbf{0}$ trace average so one global scalar $\Delta E_X$ is shared across all $\mathbf{k}_\perp$ of lead $X$ — **frozen choice: one global $\mathbf{k}_\perp$-independent scalar $\Delta E_X$ computed from the $\mathbf{R}_\perp = \mathbf{0}$ (equivalently $\mathbf{k}_\perp$-averaged) outermost buffer block**, because a true electrostatic potential shift is constant in $\mathbf{k}_\perp$!).
- The aligned lead Hamiltonian is:
  $$
  H_{00}^{(X, \text{aligned})}(\mathbf{k}_\perp) = H_{00}^{(X)}(\mathbf{k}_\perp) + \Delta E_X \, I_{N_{\text{PL}, X}}, \qquad H_{01}^{(X, \text{aligned})}(\mathbf{k}_\perp) = H_{01}^{(X)}(\mathbf{k}_\perp).
  $$
- **Strict prohibition:** Never apply orbital-dependent diagonal shifts, never project out or symmetrize away off-diagonal mismatches, and never silently overwrite outer supercell blocks with bulk lead blocks to force agreement.

### 7.3 Basis and gauge matching verification on BOTH $H_{00}$ and $H_{01}$ (**frozen**)

**Critical principle (Owner Comment `#7605321412`):** Running the bulk lead and the device supercell with identical trial atomic orbitals (identical UPF `PSWFC` radial channels and `(l, m)` ordering) does **NOT** prove that the final orthonormal Wannier bases match! Band-window entanglement, supercell k-mesh folding, Loewdin overlap differences near the defect, or independent MLWF gauge minimization can introduce a nontrivial unitary rotation $Q \ne I$ or orbital spread change in the outer buffer layer.

Therefore, P2b MUST verify **all three** interface invariants at every $\mathbf{k}_\perp$ (and report their exact values in the output record):
1. **Outer-layer on-site match (after single scalar shift $\Delta E_X$):**
   $$
   \delta_{00}^{(X)}(\mathbf{k}_\perp) = \frac{\left\|H_{00}^{(\text{sc, out-}X)}(\mathbf{k}_\perp) - \left(H_{00}^{(X)}(\mathbf{k}_\perp) + \Delta E_X I\right)\right\|_F}{\max\!\left(\|H_{00}^{(X)}(\mathbf{k}_\perp)\|_F,\, 1\right)} \le \tau_{\text{iface}, 00}.
   $$
2. **Outer-layer interlayer hopping match (invariant to $\Delta E_X$, sensitive to relative gauge/phase/ordering across layers!):**
   $$
   \delta_{01}^{(X)}(\mathbf{k}_\perp) = \frac{\left\|H_{01}^{(\text{sc, out-}X)}(\mathbf{k}_\perp) - H_{01}^{(X)}(\mathbf{k}_\perp)\right\|_F}{\max\!\left(\|H_{01}^{(X)}(\mathbf{k}_\perp)\|_F,\, 1\right)} \le \tau_{\text{iface}, 01}.
   $$
3. **Periodic supercell wrap-around isolation:** Direct coupling between the left outer buffer and right outer buffer across the periodic supercell boundary ($R_t^{\text{sc}} \ne 0$) must satisfy:
   $$
   \delta_{\text{wrap}}(\mathbf{k}_\perp) = \frac{\|H_{\text{wrap}}^{(\text{sc})}(\mathbf{k}_\perp)\|_F}{\max\!\left(\|H_{01}^{(L)}(\mathbf{k}_\perp)\|_F,\, \|H_{01}^{(R)}(\mathbf{k}_\perp)\|_F,\, 1\right)} \le \tau_{\text{wrap}}.
   $$

- **Pre-registered default P2b tolerances:**
  - Exact tight-binding supercell fixtures: $\tau_{\text{iface}, 00} = \tau_{\text{iface}, 01} = \tau_{\text{wrap}} = 10^{-10}$.
  - Real DFT projected-subspace supercells: explicit caller-configured physical convergence tolerances (default $\tau_{\text{iface}, 00} = 10^{-3}$, $\tau_{\text{iface}, 01} = 10^{-3}$, $\tau_{\text{wrap}} = 10^{-4}$), always recorded verbatim in output metadata.
- **Fail-closed rejection:** If ANY of $\delta_{00}^{(X)}$, $\delta_{01}^{(X)}$, or $\delta_{\text{wrap}}$ exceeds its threshold, the P2b builder MUST return a typed `InterfaceMismatchError` detailing the exact defect norm and failing block — NEVER proceeding to compute a polluted transmission curve.

### 7.4 Mandatory pristine-supercell zero-reflection gate (**frozen**)

Before evaluating any defect or scattering junction, the exact same supercell size, DFT settings, subspace projection, and buffer thickness MUST be run on a **pristine (defect-free) supercell** coupled to the aligned bulk leads:
$$
\max_{E \in \mathcal{E}_{\text{in-band}}} \left| T_{\text{pristine supercell}}(E) - T_{\text{bulk lead}}(E) \right| \le \tau_{\text{pristine}},
$$
with pre-registered gates $\tau_{\text{pristine}} \le 10^{-6}$ for analytic tight-binding supercells and $\tau_{\text{pristine}} \le 10^{-3}$ for real DFT projected-subspace supercells (away from band edges). Any nonzero reflection on a pristine supercell directly exposes insufficient buffer screening, basis mismatch, or gauge discontinuity.

### 7.5 Mandatory P2b fail-closed negative controls (**frozen**)

P2b acceptance tests MUST include deliberate broken-interface fixtures that all fail closed with `InterfaceMismatchError`:
1. Unitary basis rotation $Q \ne I$ applied to the outer buffer orbitals of the supercell (preserves $\operatorname{Tr}(H_{00})$ and eigenvalues of $H_{00}$, caught by $\delta_{00}$ and $\delta_{01}$!).
2. Orbital permutation in the supercell relative to the bulk lead (caught by $\delta_{00}$ and $\delta_{01}$).
3. Phase twist $e^{i\alpha}$ applied to one buffer layer only (leaves $H_{00}$ identical, caught **exclusively** by $\delta_{01}$ — proving why checking $H_{00}$ alone is insufficient!).
4. Non-scalar (orbital-dependent) potential distortion in the buffer layer (caught by $\delta_{00}$ after single-scalar $\Delta E_X$ removal).
5. Insufficiently long supercell with significant periodic wrap-around coupling (caught by $\delta_{\text{wrap}}$).

---

## 8. Amendments

### Amendment 1 (2026-12-12, dev Fixture B1, before any holdout run): broken-TRS finite-$\eta$ reciprocity

- **Observation:** On dev Fixture B1 ($\phi_{\text{dev}} = 0.23\text{ rad}$, $n_{\text{PL}} = 2$, broken time-reversal symmetry $E(k) \ne E(-k)$) at $E = -1.2$ (`0.111` away from any band extremum) and $\eta = 10^{-9}$:
  - $T_{LR} = 0.9999999958357525$, $T_{RL} = 0.9999999936382260$, $|T_{LR} - T_{RL}| = 2.198 \times 10^{-9} > 10^{-9}$.
- **Exact physical cause:** At $\eta = 0^+$, $S$-matrix unitarity guarantees $T_{LR} = T_{RL}$ even without TRS. At finite absorptive broadening $z = E + i\eta$ across a device of length $L = n_{\text{PL}}$ primitive cells, a propagating mode of group velocity $v$ undergoes exact dwell-time attenuation $|t|^2 \approx 1 - (2 n_{\text{PL}} / |v|) \eta$. Without TRS, the right- and left-moving velocities differ ($v_+ = +0.628755$, $v_- = -0.960558$ at $E = -1.2$), yielding $1 - T_{RL} = (4/|v_+|)\eta = 6.361774 \times 10^{-9}$, $1 - T_{LR} = (4/|v_-|)\eta = 4.164247 \times 10^{-9}$, and $|T_{LR} - T_{RL}| = 2.197527 \times 10^{-9}$ (matching the numerical solver to 6 significant digits).
- **Change:** Keep $|T_{LR} - T_{RL}| \le 10^{-9}$ unchanged for all TRS-preserving systems ($H(\mathbf{R}) = H(\mathbf{R})^*$, where $|v_+| = |v_-|$ cancels the $O(\eta)$ term identically). For broken-TRS systems at finite $\eta = 10^{-9}$, gate $|T_{LR} - T_{RL}| \le 10^{-6}$ (matching the lossless $|T - N_{\text{ch}}| \le 10^{-6}$ and Ward $\le 10^{-6}$ scale) **and** require an explicit $\eta$-ladder check verifying linear $O(\eta)$ convergence of $|T_{LR} - T_{RL}| \to 0$ as $\eta \to 0^+$. No $|T - N_{\text{ch}}|$ or folded-band tolerance was changed.

### Amendment 2 (2026-12-12, dev Fixture D, before any holdout run): singular-$H_{01}$ chiral band-center decimation conditioning

- **Observation:** On dev Fixture D bipartite chiral-symmetric AGNR ($t_{\text{long}} = 0$, $n_{\text{PL}} = 1$, singular $H_{01}$) at the exact chiral symmetry center $E = 0.0\text{ Ha}$:
  - At $\eta = 10^{-9}\text{ Ha}$, `SurfaceMethod::Auto` fell back to Lopez Sancho–Rubio decimation because $H_{01}$ is strictly singular, and failed closed with `SolveFailed { what: "decimation bulk", residual: 6.66e-9, tolerance: 1e-9 }` on $W = 5$ and `residual: 5.33e-9` on $W = 4$.
  - At $\eta = 2 \times 10^{-8}\text{ Ha}$ on $W = 5$, decimation still hit Phase 1 Amendment 1's exact band-center precision loss and failed closed with `SolveFailed { what: "surface Dyson residual (decimation)", residual: 2.689e-6, tolerance: 1e-8 }`.
- **Exact numerical cause:** This is the exact band-center decimation instability documented in Phase 1 Amendment 1 (where decimation loses accuracy at the exact particle–hole symmetry center $E = 0$ even when the hopping-norm convergence criterion is satisfied, so the LU/Dyson residual checks reject it fail-closed). Unlike invertible-$H_{01}$ leads (which use the Bloch-mode solver unaffected at $E = 0$), singular-$H_{01}$ leads fall back to decimation in Phase 1 `SurfaceMethod::Auto`.
- **Change:** Retain the fail-closed `SolveFailed` rejection at exact $E = 0.0\text{ Ha}, \eta = 10^{-9}\text{ Ha}$ on all singular-$H_{01}$ ($t_{\text{long}} = 0$, $W = 4, 5, 8$) AGNR cases as an explicit regression check, and evaluate the near-zero-energy gap/Dirac-plateau gate ($|T - N_{\text{ch}}| \le 10^{-6}$) for singular-$H_{01}$ ($t_{\text{long}} = 0$, $W = 4, 5, 8$) just off the exact chiral center at $E = +0.001\text{ Ha}$ ($\approx 27\text{ meV}$, deep inside the $W = 4$ gap and $W = 5, 8$ $T = 1$ Dirac plateau) at **default $\eta = 10^{-9}\text{ Ha}$**. All non-zero dev/holdout energies and all invertible-$H_{01}$ ($t_{\text{long}} = -0.05\text{ eV}$, including exact $E = 0.0\text{ Ha}$ on $W = 4, 5, 7$) cases remain at default $\eta = 10^{-9}\text{ Ha}$. No transmission tolerance, folded-band tolerance, or default $\eta$ was changed.
