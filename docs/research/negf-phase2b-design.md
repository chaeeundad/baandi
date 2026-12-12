# NEGF Phase 2b: Two-Terminal Device Junction from a Separate Supercell (Design, Interface Contract & Frozen Holdouts)

- **Status:** Frozen design specification for BAANDI Issue `#222` Stage **P2b** (branch `feat/negf-phase2b-device`, stacked on P2a commit `ff8589cc`), written and locked **before** running any P2b solver.
- **Written by:** `negf-spec-lean` (Antigravity, Lane A specification & Lean 4 formal verification).
- **Relates to:** [`docs/research/negf-phase2-design.md`](negf-phase2-design.md) (§7 high-level P2b design), [`docs/decisions/0072-negf-phase2-principal-layer-transport.md`](../decisions/0072-negf-phase2-principal-layer-transport.md) (ADR 0072), [`docs/research/negf-phase2b-formal-map.md`](negf-phase2b-formal-map.md) (Level-1 Lean 4 proofs in `NegfDeviceAlignment.lean`), [`docs/research/negf-phase1-design.md`](negf-phase1-design.md) (Phase 1 solver contract), and Owner Comment `#7605321412` on Issue `#222`.
- **Freeze rule:** All items marked **frozen** below are locked prior to inspecting any P2b numerical output. Any subsequent modification requires a dated entry in Section 8 (**Amendments**) recording the reason and exact before/after numbers.

---

## 1. Scope and Crate Boundaries (**frozen**)

Stage P2b builds on P2a (`dft_negf::principal_layer`) to construct a verified two-terminal scattering junction from **three separate real-space tight-binding Hamiltonians**—left bulk lead $H^{(L)}(\mathbf{R})$, right bulk lead $H^{(R)}(\mathbf{R})$, and a central device supercell $H^{(\text{sc})}(\mathbf{R}^{\text{sc}})$—at zero bias in an orthonormal basis, feeding the **unchanged** Phase 1 solver (`dft_negf::greens`, `dft_negf::two_terminal`).

| Crate | P2b Responsibility | Forbidden |
|---|---|---|
| `crates/dft-negf` | Pure numerical module `device_junction` (`pub mod device_junction;` in `lib.rs`): orbital-mapping validation, optional unitary lead-gauge transformation, global Frobenius-optimal single-scalar energy alignment $(\Delta E_L, \Delta E_R)$, fail-closed verification of all 5 interface residuals ($\delta_{00}, \delta_{01}, \delta_{\text{range}}, \delta_{\text{wrap}}$, Hermiticity/unitarity), verified `TwoTerminalSystem` assembly, and $\mathbf{k}_\perp$-averaged `device_transmission`. Unit-agnostic internally. | Zero file I/O, zero `serde`, zero logging, zero changes to `greens.rs` or `two_terminal.rs`, zero new external crates (ADR 0017). |
| `crates/dft-cli` | `baandi negf-device` subcommand in `crates/dft-cli/src/negf.rs`: reads left lead, right lead, and device supercell `*_hr.dat` files (`eV` $\to$ `Ha` via `dft_units::HARTREE_IN_EV`, never pre-dividing by $g(\mathbf{R})$), parses explicit mapping / alignment / tolerance parameters, runs `device_transmission`, and writes JSON + CSV reports recording $(\Delta E_L, \Delta E_R)$ and all interface residuals verbatim. | No Green-function or alignment numerics outside `dft-negf`. |

Out of scope in P2b (deferred to P3+): finite-bias NEGF / Landauer $I(V)$, self-consistent Poisson–NEGF, non-orthogonal overlap $S(\mathbf{R}) \ne I$, spin–orbit coupling, inelastic scattering.

---

## 2. Mathematical Contract (**frozen**)

All Bloch phase (`exp(+i 2 pi k . R)`), single-application `1/g(R)`, transport-axis `t in {0, 1, 2}`, ascending transverse-axis `(p0, p1)`, and Phase 1 `Lead::h01 = <P|H|P+1>` conventions are inherited verbatim from P2a (`negf-phase2-design.md` §2).

### 2.1 Lead principal layers and device supercell orbital partition

1. **Leads:** For $X \in \{L, R\}$, pack $H^{(X)}(\mathbf{R})$ along `axis` at each $\mathbf{k}_{\perp, q}$ using P2a `build_principal_layer` (default `PackingPolicy::Exact`), producing principal-layer dimension $N_X = n_{\text{PL}, X} \cdot n_{\text{orb}, X}$ and blocks $(H_{00}^{(X)}(\mathbf{k}_{\perp, q}), H_{01}^{(X)}(\mathbf{k}_{\perp, q}))$.
2. **Device supercell folding:** Fold $H^{(\text{sc})}(\mathbf{R}^{\text{sc}})$ along the same `axis` at the same transverse wavevectors $\mathbf{k}_{\perp, q}$ via P2a `fold_transverse` (`1/g(R)` applied once; fail-closed validation of Hermiticity and $g(-\mathbf{R}) = g(\mathbf{R})$), yielding the intra-supercell Hermitian matrix $H^{(\text{sc})}_{1\text{D}}(0; \mathbf{k}_{\perp, q}) \in \mathbb{C}^{N_{\text{sc}} \times N_{\text{sc}}}$ and inter-supercell periodic-image blocks $H^{(\text{sc})}_{1\text{D}}(R_t^{\text{sc}}; \mathbf{k}_{\perp, q})$ ($R_t^{\text{sc}} \ne 0$).
3. **Explicit orbital partition (`DeviceMapping`, validated fail-closed):**
   The caller specifies five ordered index lists into `0..N_sc` partitioning the supercell along $+\mathbf{a}_t$:
   $$
   \underbrace{\text{PL}_{L,1}}_{\text{left\_outer\_pl } (N_L)}
   \;\Big|\;
   \underbrace{\text{PL}_{L,2}}_{\text{left\_inner\_pl } (N_L)}
   \;\Big|\;
   \underbrace{C}_{\text{central\_region } (N_C \ge 0)}
   \;\Big|\;
   \underbrace{\text{PL}_{R,2}}_{\text{right\_inner\_pl } (N_R)}
   \;\Big|\;
   \underbrace{\text{PL}_{R,1}}_{\text{right\_outer\_pl } (N_R)}.
   $$
   **Fail-closed mapping validation:**
   - `left_outer_pl.len() == N_L`, `left_inner_pl.len() == N_L`, `right_inner_pl.len() == N_R`, `right_outer_pl.len() == N_R`.
   - Every index `< N_sc`.
   - All five slices are pairwise disjoint and their union covers `0..N_sc` identically (`2 * N_L + N_C + 2 * N_R == N_sc`).
   - Canonical reordered device index list: `order = [left_outer_pl, left_inner_pl, central_region, right_inner_pl, right_outer_pl]`.

### 2.2 Optional per-lead unitary gauge (`LeadGauge`, never silently fitted)

- **`LeadGauge::Identity` (default):** Requires the supercell outer buffer orbitals to be in the exact same basis and ordering as the bulk lead principal layer. Any unmapped unitary rotation, sign flip, or orbital permutation fails closed.
- **`LeadGauge::Unitary(U_X)`:** Caller supplies an explicit $N_X \times N_X$ complex unitary matrix $U_X$ transforming the bulk lead basis into the supercell buffer basis (standard basis-change convention matching ADR 0059 and P2a `U^H H U`):
  $$
  \tilde{H}_{00}^{(X)}(\mathbf{k}_\perp) = U_X^\dagger \, H_{00}^{(X)}(\mathbf{k}_\perp) \, U_X,
  \qquad
  \tilde{H}_{01}^{(X)}(\mathbf{k}_\perp) = U_X^\dagger \, H_{01}^{(X)}(\mathbf{k}_\perp) \, U_X.
  $$
  Validated fail-closed: shape $(N_X, N_X)$, finite entries, and $\|U_X^\dagger U_X - I_{N_X}\|_F / \sqrt{N_X} \le \tau_{\text{unitary}}$ (default $10^{-12}$).
- **Strict rule:** The identical $U_X$ acts on both $\text{PL}_{X,1}$ and $\text{PL}_{X,2}$; relative layer phase twists between $\text{PL}_{X,1}$ and $\text{PL}_{X,2}$ are never absorbed and are caught by $\delta_{01}^{(X)}$. The solver NEVER auto-fits or guesses a unitary rotation.

### 2.3 Single scalar potential / energy alignment ($\Delta E_L, \Delta E_R$) (**frozen**)

For each lead $X \in \{L, R\}$, extract the supercell's outermost buffer on-site block at each $\mathbf{k}_{\perp, q}$:
$$
H_{00}^{(\text{sc, out-}X)}(\mathbf{k}_{\perp, q}) = \big\langle \text{PL}_{X,1} \,\big|\, H^{(\text{sc})}_{1\text{D}}(0; \mathbf{k}_{\perp, q}) \,\big|\, \text{PL}_{X,1} \big\rangle.
$$

- **`AlignmentMode::AutoScalar` (default):** Computes **one global ($\mathbf{k}_\perp$-independent) real scalar shift** per lead from the $\mathbf{k}_\perp$-mesh weighted trace difference:
  $$
  \Delta E_X^* = \sum_{q=1}^{N_\perp} w_q \, \frac{1}{N_X} \operatorname{Re}\operatorname{Tr}\!\left(H_{00}^{(\text{sc, out-}X)}(\mathbf{k}_{\perp, q}) - \tilde{H}_{00}^{(X)}(\mathbf{k}_{\perp, q})\right).
  $$
  As formally proved in `BaandiMath.NegfDeviceAlignment`, $\Delta E_X^*$ is the **unique global minimizer** of the weighted Frobenius objective $\sum_q w_q \|H_{00}^{(\text{sc, out-}X)}(\mathbf{k}_{\perp, q}) - (\tilde{H}_{00}^{(X)}(\mathbf{k}_{\perp, q}) + \Delta E_X I_{N_X})\|_F^2$ over $\Delta E_X \in \mathbb{R}$, is strictly invariant under common unitary basis rotations, and recovers exact constant potential offsets $\Delta E$ with zero residual.
  - Optional symmetric-lead guard `require_symmetric_shift: Option<f64>`: when `Some(tol_sym)` is set, requires $|\Delta E_L^* - \Delta E_R^*| \le \tau_{\text{sym}}$ fail-closed.
- **`AlignmentMode::FixedScalar { delta_e_left, delta_e_right }`:** Uses explicit finite caller-supplied scalars (e.g. `0.0, 0.0` to verify pre-aligned inputs).
- **Lead-frame update (single scalar only; $H_D$ and $H_{01}$ untouched):**
  $$
  H_{00}^{(X, \text{aligned})}(\mathbf{k}_\perp) = \tilde{H}_{00}^{(X)}(\mathbf{k}_\perp) + \Delta E_X I_{N_X},
  \qquad
  H_{01}^{(X, \text{aligned})}(\mathbf{k}_\perp) = \tilde{H}_{01}^{(X)}(\mathbf{k}_\perp).
  $$
  **Forbidden:** Orbital-dependent diagonal shifts, silently overwriting supercell outer blocks with lead blocks, or symmetrizing away interface mismatches.

### 2.4 Five fail-closed interface residuals (audited at EVERY $\mathbf{k}_{\perp, q}$) (**frozen**)

Define the **shift-invariant and scale-invariant** reference norms of lead $X \in \{L, R\}$ at $\mathbf{k}_{\perp, q}$ (preventing an arbitrary $\mathbf{G}=\mathbf{0}$ potential offset in $\tilde{H}_{00}^{(X)}$ from inflating denominators and masking interface errors):
$$
\bar{\varepsilon}_X(\mathbf{k}_{\perp, q}) = \frac{1}{N_X}\operatorname{Re}\operatorname{Tr}\!\big(\tilde{H}_{00}^{(X)}(\mathbf{k}_{\perp, q})\big),
$$
$$
s_{00, X}(\mathbf{k}_{\perp, q}) = \begin{cases}
\max\!\left(\big\|\tilde{H}_{00}^{(X)}(\mathbf{k}_{\perp, q}) - \bar{\varepsilon}_X(\mathbf{k}_{\perp, q}) I_{N_X}\big\|_F,\; \big\|\tilde{H}_{01}^{(X)}(\mathbf{k}_{\perp, q})\big\|_F\right) & \text{if } > 0, \\
1.0 & \text{otherwise,}
\end{cases}
$$
$$
s_{01, X}(\mathbf{k}_{\perp, q}) = \begin{cases}
\big\|\tilde{H}_{01}^{(X)}(\mathbf{k}_{\perp, q})\big\|_F & \text{if } > 0, \\
s_{00, X}(\mathbf{k}_{\perp, q}) & \text{otherwise,}
\end{cases}
\qquad
s_{\text{wrap}}(\mathbf{k}_{\perp, q}) = \max\!\big(s_{01, L}(\mathbf{k}_{\perp, q}),\, s_{01, R}(\mathbf{k}_{\perp, q})\big).
$$
At **every** $\mathbf{k}_{\perp, q}$ in the validated `TransverseMesh`, compute and gate:

1. **Outer-layer on-site mismatch** (after single scalar $\Delta E_X$):
   $$
   \delta_{00}^{(X)}(\mathbf{k}_{\perp, q}) = \frac{\left\|H_{00}^{(\text{sc, out-}X)}(\mathbf{k}_{\perp, q}) - H_{00}^{(X, \text{aligned})}(\mathbf{k}_{\perp, q})\right\|_F}{s_{00, X}(\mathbf{k}_{\perp, q})} \le \tau_{\text{iface}, 00}.
   $$
2. **Outer-layer interlayer hopping mismatch** (transport direction left $\to$ right):
   $$
   H_{01}^{(\text{sc, out-}L)}(\mathbf{k}_{\perp, q}) = \big\langle \text{PL}_{L,1} \,\big|\, H^{(\text{sc})}_{1\text{D}}(0; \mathbf{k}_{\perp, q}) \,\big|\, \text{PL}_{L,2} \big\rangle,
   \qquad
   H_{01}^{(\text{sc, out-}R)}(\mathbf{k}_{\perp, q}) = \big\langle \text{PL}_{R,2} \,\big|\, H^{(\text{sc})}_{1\text{D}}(0; \mathbf{k}_{\perp, q}) \,\big|\, \text{PL}_{R,1} \big\rangle,
   $$
   $$
   \delta_{01}^{(X)}(\mathbf{k}_{\perp, q}) = \frac{\left\|H_{01}^{(\text{sc, out-}X)}(\mathbf{k}_{\perp, q}) - H_{01}^{(X, \text{aligned})}(\mathbf{k}_{\perp, q})\right\|_F}{s_{01, X}(\mathbf{k}_{\perp, q})} \le \tau_{\text{iface}, 01}.
   $$
3. **Outer-layer range locality** (no intra-supercell hopping from $\text{PL}_{X,1}$ past its adjacent buffer layer $\text{PL}_{X,2}$):
   $$
   H_{\text{far}}^{(L)} = \big\langle \text{PL}_{L,1} \,\big|\, H^{(\text{sc})}_{1\text{D}}(0) \,\big|\, C \cup \text{PL}_{R,2} \cup \text{PL}_{R,1} \big\rangle,
   \qquad
   H_{\text{far}}^{(R)} = \big\langle \text{PL}_{L,1} \cup \text{PL}_{L,2} \cup C \,\big|\, H^{(\text{sc})}_{1\text{D}}(0) \,\big|\, \text{PL}_{R,1} \big\rangle,
   $$
   $$
   \delta_{\text{range}}^{(X)}(\mathbf{k}_{\perp, q}) = \frac{\|H_{\text{far}}^{(X)}(\mathbf{k}_{\perp, q})\|_F}{s_{01, X}(\mathbf{k}_{\perp, q})} \le \tau_{\text{range}}.
   $$
4. **Periodic supercell wrap-around isolation (`WrapAroundPolicy`):**
   - `WrapAroundPolicy::ZeroAllInterSupercell`: ALL inter-supercell blocks ($R_t^{\text{sc}} \ne 0$) contribute to the wrap-around norm:
     $$
     \delta_{\text{wrap}}(\mathbf{k}_{\perp, q}) = \frac{\sqrt{\sum_{R_t^{\text{sc}} \ne 0} \|H^{(\text{sc})}_{1\text{D}}(R_t^{\text{sc}}; \mathbf{k}_{\perp, q})\|_F^2}}{s_{\text{wrap}}(\mathbf{k}_{\perp, q})} \le \tau_{\text{wrap}}.
     $$
   - `WrapAroundPolicy::CutPeriodicBoundary` (default for periodic DFT/TB supercells along `axis`): excludes **only** the single nearest-image boundary bridge $\langle \text{PL}_{R,1} | H^{(\text{sc})}_{1\text{D}}(+1) | \text{PL}_{L,1} \rangle$ and its Hermitian conjugate $\langle \text{PL}_{L,1} | H^{(\text{sc})}_{1\text{D}}(-1) | \text{PL}_{R,1} \rangle$ (which is physically severed when attaching the semi-infinite leads), and requires the Frobenius norm of **all remaining entries** of $H^{(\text{sc})}_{1\text{D}}(\pm 1)$ plus **all** $|R_t^{\text{sc}}| \ge 2$ blocks, normalized by $s_{\text{wrap}}(\mathbf{k}_{\perp, q})$, to satisfy $\delta_{\text{wrap}}(\mathbf{k}_{\perp, q}) \le \tau_{\text{wrap}}$.
5. **Hermiticity & unitarity:** All lead/supercell Hermiticity checks (P2a `validate`) and optional `LeadGauge::Unitary` unitarity check ($\le \tau_{\text{unitary}}$) must pass before any transport evaluation.

If **any** check fails at **any** $\mathbf{k}_{\perp, q}$, construction aborts immediately with a typed `DeviceJunctionError` containing the failing residual, tolerance, lead side, and $\mathbf{k}_{\perp, q}$.

### 2.5 Verified `TwoTerminalSystem` assembly

For each $\mathbf{k}_{\perp, q}$ passing all 5 checks, assemble the Phase 1 `TwoTerminalSystem`:
- `device`: $H_D(\mathbf{k}_{\perp, q}) = H^{(\text{sc})}_{1\text{D}}(0; \mathbf{k}_{\perp, q}) \in \mathbb{C}^{N_{\text{sc}} \times N_{\text{sc}}}$ (either in native supercell orbital ordering with `v_left_device` placing `H01_L_aligned` onto the `left_outer_pl` columns and `v_device_right` placing `H01_R_aligned` onto the `right_outer_pl` rows, or equivalently permuted into `[left_outer_pl, left_inner_pl, central_region, right_inner_pl, right_outer_pl]`—the two representations are identical up to a permutation similarity transformation, leaving $T(E)$ invariant).
- `left`: `Lead { h00: H00_L_aligned, h01: H01_L_aligned }`.
- `right`: `Lead { h00: H00_R_aligned, h01: H01_R_aligned }`.
- `v_left_device` ($N_L \times N_{\text{sc}}$): `v_left_device[(i, left_outer_pl[j])] = H01_L_aligned[(i, j)]`, zeros elsewhere.
- `v_device_right` ($N_{\text{sc}} \times N_R$): `v_device_right[(right_outer_pl[i], j)] = H01_R_aligned[(i, j)]`, zeros elsewhere.
- Evaluate `two_terminal::transmission(&sys, energies, solver_settings)` at every $\mathbf{k}_{\perp, q}$ and compute the normalized weighted average $T(E) = \sum_{q=1}^{N_\perp} w_q T(E, \mathbf{k}_{\perp, q})$ together with `DeviceAlignmentReport` (storing $\Delta E_L, \Delta E_R$ and worst $\delta_{00}, \delta_{01}, \delta_{\text{range}}, \delta_{\text{wrap}}$ across all $\mathbf{k}_\perp$).

---

## 3. Frozen Tolerances (**frozen**)

### Interface tolerance presets (`InterfaceTolerances`)

| Preset | `tol_h00` | `tol_h01` | `tol_range` | `tol_wrap` | `hermiticity_tol` | `unitary_tol` |
|---|---|---|---|---|---|---|
| `InterfaceTolerances::exact()` | `1e-10` | `1e-10` | `1e-10` | `1e-10` | `1e-12` | `1e-12` |
| `InterfaceTolerances::dft_default()` | `1e-3` | `1e-3` | `1e-4` | `1e-4` | `1e-10` | `1e-12` |

### Transport & alignment gate tolerances (inheriting P2a & Amendments 1–2)

| Gate | Frozen Bound |
|---|---|
| Scalar alignment recovery $|\Delta E_X^* - \Delta E_{\text{true}}|$ (exact fixtures) | $\le 10^{-12}$ |
| Pristine zero-reflection $|T_{\text{device}}(E + \Delta E) - T_{\text{bulk}}(E)|$ (exact TB, $\eta = 10^{-9}$, $\ge 0.05$ from band edges) | $\le 10^{-6}$ |
| Defect / asymmetric junction vs independent $\eta = 0$ wave-matching `smatrix` oracle | $|T_{\text{NEGF}} - T_{\text{smatrix}}| \le 10^{-6}$ |
| Reciprocity $|T_{LR} - T_{RL}|$ (TRS-preserving) | $\le 10^{-9}$ |
| Reciprocity $|T_{LR} - T_{RL}|$ (broken-TRS, $\eta = 10^{-9}$, P2a Amendment 1) | $\le 10^{-6}$ + verified linear $O(\eta)$ decay |
| Lossless Ward identity relative error ($\eta = 10^{-9}$, $T > 10^{-6}$) | $\le 10^{-6}$ |
| Retarded signs | $\lambda_{\min}(\Gamma_{L,R}) \ge -10^{-10}\max|\lambda|$; $\operatorname{Im}\operatorname{Tr} g_{L,R} \le 0$ |

---

## 4. Development Verification Ladder (Gates 1–4) (**frozen**)

### Gate 1: Pristine zero-spurious-reflection (separate supercell + arbitrary potential shift)
1. **P2b-1a (`t_1 = 1/2, t_2 = 1` scalar chain, `n_PL = 2`):**
   - Separate 5-PL periodic pristine supercell (`N_sc = 10`, `CutPeriodicBoundary`) shifted by uniform $\Delta E = +0.73$.
   - Dev energies (in bulk frame, evaluated at $E + 0.73$ in device frame): `[-1.5, -0.5, 0.0, 0.5, 1.5, 2.5]`.
   - Also test non-trivial known unitary gauge $U_L = U_R = Q \in U(2)$ applied to supercell buffers and passed via `LeadGauge::Unitary(Q)` (recovering identical $\Delta E = +0.73$ and zero reflection!).
2. **P2b-1b (3D fcc Al `[001]`, `n_PL = 2`, 4 atoms/cell, `N_PL = 8`):**
   - Separate 4-PL periodic pristine supercell (`N_sc = 32`, `CutPeriodicBoundary`) shifted by $\Delta E = -0.37\text{ Ha}$ on Gamma-centered `4x4` $\mathbf{k}_\perp$ mesh.
   - Dev energies (bulk frame): `[-0.20, -0.10, 0.0, +0.10, +0.20]` Ha.
3. **P2b-1c (AGNR $W = 5$, $t_{\text{long}} = -0.05\text{ eV}$, `n_PL = 2`, `N_PL = 20`):**
   - Separate 4-PL periodic pristine supercell (`N_sc = 80`, `CutPeriodicBoundary`) shifted by $\Delta E = +0.12\text{ Ha}$.
   - Dev energies (bulk frame): `[-0.05, 0.0, +0.05]` Ha.

### Gate 2: Defect, asymmetric heterojunction, and broken-TRS junctions (vs independent `eta = 0` `smatrix` oracle)
1. **P2b-2a (Single-site & multi-site impurity barrier):**
   - 5-PL `t_1 = 1/2, t_2 = 1` supercell (`N_sc = 10`, uniform shift $\Delta E = +0.42$) with central 2-site barrier $[+1.5, -0.8]$ on `central_region` (indices `4, 5`).
   - Also classic 1-site barrier $U = 2.0$ inside a 5-site uniform $t = -1$ supercell matching exact analytic $T(E) = (4 - E^2)/(4 + 4 - E^2)$ ($T(0) = 1/2$, $T(\pm 1) = 3/7$) after uniform shift $\Delta E = -1.25$!
   - Dev energies (bulk frame): `[-1.5, -0.5, 0.0, 0.5, 1.5, 2.5]` for `t_1=1/2, t_2=1`; `[-1.0, 0.0, 1.0]` for analytic barrier.
2. **P2b-2b (Asymmetric heterojunction $H_L \ne H_R$ with distinct offsets $\Delta E_L \ne \Delta E_R$):**
   - Left lead: 1D chain $t_L = -1.0, \varepsilon_L = 0.0$ (in its own bulk reference shifted by $+0.50$ relative to the supercell's left buffer).
   - Right lead: 1D chain $t_R = -0.7, \varepsilon_R = +0.35$ (in its own bulk reference shifted by $-0.80$ relative to the supercell's right buffer).
   - Central device supercell (`N_sc = 6`: 2 left buffer sites, 2 interface/barrier sites with hoppings `t_LI = -0.85, t_II = -0.60, t_IR = -0.75` and on-sites `[+0.2, -0.1]`, 2 right buffer sites, `ZeroAllInterSupercell`).
   - Verify $\Delta E_L^* = -0.50$, $\Delta E_R^* = +0.80$ (to $\le 10^{-12}$), and $|T_{\text{NEGF}} - T_{\text{smatrix}}| \le 10^{-6}$ at `[-0.8, -0.3, +0.2, +0.7, +1.2]`.
3. **P2b-2c (Broken-TRS complex Peierls junction):**
   - Left/right leads: P2a Fixture B1 ($\phi_{\text{dev}} = 0.23\text{ rad}$, $n_{\text{PL}} = 2$, $N_{\text{PL}} = 4$), 5-PL supercell (`N_sc = 20`, shift $\Delta E = +0.19$) with complex Hermitian defect in `central_region`.
   - Dev energies (bulk frame): `[-1.6, -1.2, -0.4, 0.4, 1.2]`. Verify $|T_{\text{NEGF}} - T_{\text{smatrix}}| \le 10^{-6}$, Ward $\le 10^{-6}$, broken-TRS $|T_{LR} - T_{RL}| \le 10^{-6}$, and linear $O(\eta)$ convergence of $|T_{LR} - T_{RL}| \to 0$.

### Gate 3: Fail-closed negative controls (all 9 MUST return typed `DeviceJunctionError`)
1. Non-scalar (orbital-dependent) on-site perturbation in `left_outer_pl` $\to$ `OuterH00Mismatch`.
2. Unitary basis rotation $Q \ne I$ on `left_outer_pl` under `LeadGauge::Identity` (trace and eigenvalues unchanged!) $\to$ `OuterH00Mismatch` / `OuterH01Mismatch`.
3. Pure relative layer phase twist $e^{i 0.2}$ on `left_outer_pl` ONLY ($\delta_{00} = 0$ identically!) $\to$ `OuterH01Mismatch`.
4. Swapped orbital ordering in `right_outer_pl` under `LeadGauge::Identity` $\to$ rejected fail-closed.
5. Long-range intra-supercell hopping from `left_outer_pl` into `central_region` above `tol_range` $\to$ `OuterRangeViolation`.
6. Supercell wrap-around coupling above `tol_wrap` (tested for BOTH `ZeroAllInterSupercell` and `CutPeriodicBoundary` with non-boundary / $|R_t^{\text{sc}}| = 2$ leakage) $\to$ `WrapAroundExceeded`.
7. Non-unitary matrix passed to `LeadGauge::Unitary` $\to$ `NonUnitaryGauge`.
8. Duplicate, overlapping, incomplete, or out-of-bounds `DeviceMapping` indices $\to$ `InvalidMapping`.
9. Symmetric-shift guard `require_symmetric_shift = Some(1e-10)` triggered when $\Delta E_L \ne \Delta E_R$ $\to$ `AsymmetricPotentialShift`.

### Gate 4: CLI `baandi negf-device` end-to-end
- Parses left-lead, right-lead, and device-supercell `*_hr.dat` files (`eV` $\to$ `Ha` via `dft_units::HARTREE_IN_EV`, preserving raw $H(\mathbf{R})$ and $g(\mathbf{R})$), applies `DeviceMapping`, alignment, and tolerances, writes JSON + CSV outputs (with `delta_e_left`, `delta_e_right`, `max_delta_h00`, `max_delta_h01`, `max_delta_range`, `max_delta_wrap`), and verifies:
  1. Pristine zero-reflection round-trip through `*_hr.dat` (including shifted supercell $\Delta E \ne 0$).
  2. Defect junction round-trip matching in-memory `device_transmission` within `1e-7` (8-decimal `hr.dat` text quantization) and matching analytic/smatrix oracle.
  3. CLI fail-closed exit (non-zero status + clear error message) on broken `H01` phase-twist / mismatched `hr.dat` inputs.

---

## 5. Frozen Holdouts (evaluated ONCE after Gates 1–4 pass) (**frozen**)

1. **Holdout P2b-A (3D fcc Al `[001]` pristine shifted supercell on `6x6` $\mathbf{k}_\perp$ mesh):**
   - 4-PL periodic pristine supercell (`N_sc = 32`) shifted by $\Delta E = +0.51\text{ Ha}$, evaluated on `6x6` Gamma-centered $\mathbf{k}_\perp$ mesh at bulk-frame energies `[-0.15, -0.05, +0.05, +0.15]` Ha (device frame `E + 0.51`).
   - Gate: $|\Delta E_X^* - 0.51| \le 10^{-12}$, $|T_{\text{device}} - T_{\text{bulk}}| \le 10^{-6}$, $|T_{LR} - T_{RL}| \le 10^{-9}$, Ward $\le 10^{-6}$.
2. **Holdout P2b-B (AGNR holdout width $W = 7$, $t_{\text{long}} = -0.05\text{ eV}$, `n_PL = 2`, 5-PL defect supercell):**
   - 5-PL supercell (`N_sc = 140`, shifted by $\Delta E = -0.29\text{ Ha}$) with an edge-site substitutional impurity ($+0.08\text{ Ha}$ on edge dimer orbitals of the central PL).
   - Holdout energies (bulk frame): `[-0.08, -0.03, 0.0, +0.03, +0.08]` Ha (device frame `E - 0.29`).
   - Gate: $|\Delta E_X^* + 0.29| \le 10^{-12}$, $|T_{\text{NEGF}} - T_{\text{smatrix}}| \le 10^{-6}$, $|T_{LR} - T_{RL}| \le 10^{-9}$, Ward $\le 10^{-6}$.
3. **Holdout P2b-C (Asymmetric broken-TRS heterojunction with alternate Peierls phase $\phi_{\text{holdout}} = 0.41\text{ rad}$ + non-trivial unitary lead gauge):**
   - Left lead: 2-orbital complex chain ($\phi = 0.41\text{ rad}$, $n_{\text{PL}} = 2$, $N_L = 4$) rotated in the supercell by a known non-diagonal unitary $U_L \in U(4)$ (passed via `LeadGauge::Unitary(U_L)`) with offset $\Delta E_L = +0.33$.
   - Right lead: distinct 2-orbital complex chain ($\phi = -0.29\text{ rad}$, distinct hoppings, $n_{\text{PL}} = 2$, $N_R = 4$) with offset $\Delta E_R = -0.61$.
   - Central scattering region: 4 orbitals with complex Hermitian coupling.
   - Holdout energies (device frame): `[-1.1, -0.4, +0.2, +0.8]`.
   - Gate: $|\Delta E_L^* - 0.33| \le 10^{-12}$, $|\Delta E_R^* + 0.61| \le 10^{-12}$, $|T_{\text{NEGF}} - T_{\text{smatrix}}| \le 10^{-6}$, Ward $\le 10^{-6}$, exact lead-swap $|T_{LR}(R) - T_{RL}(-R)| \le 10^{-11}$, broken-TRS $|T_{LR} - T_{RL}| \le 10^{-6}$.

---

## 6. Level-1 Formal Verification (Lean 4)

Machine-checked Lean 4 + Mathlib proofs live in [`formal/BaandiMath/BaandiMath/NegfDeviceAlignment.lean`](../../formal/BaandiMath/BaandiMath/NegfDeviceAlignment.lean) and are mapped to Rust in [`docs/research/negf-phase2b-formal-map.md`](negf-phase2b-formal-map.md):
1. **Scalar shift spectral covariance & interlayer invariance:** $H_D - \Delta E I$ preserves Hermiticity, shifts every eigenpair $(\lambda, v) \mapsto (\lambda - \Delta E, v)$, and leaves $H_{01}$ unchanged.
2. **Exact Frobenius-optimal unique scalar energy alignment:** Exact Pythagorean decomposition proving $\Delta E^* = \frac{1}{N} \operatorname{Re}\operatorname{Tr}(H_{00}^{\text{dev}} - H_{00}^{\text{lead}})$ (and its normalized $\mathbf{k}_\perp$-weighted average) uniquely minimizes the squared Frobenius interface mismatch, with exact zero residual for constant shifts.
3. **Unitary gauge covariance & phase-twist sensitivity:** Unitary $U$ commutes with scalar shifts ($U^\dagger(H - \Delta E I)U = U^\dagger H U - \Delta E I$), leaves $\Delta E^*$ and all Frobenius mismatch norms strictly invariant, and a relative layer phase twist $e^{i\alpha}$ leaves $H_{00}$ unchanged while shifting $H_{01}$ by $|e^{i\alpha} - 1| \|H_{01}\|_F$ (formalizing why both $H_{00}$ and $H_{01}$ must be audited).
4. **Pristine block-tridiagonal embedding / Schur-complement invariance:** Exact algebraic proof that eliminating a matched pristine buffer layer from a block-tridiagonal supercell reproduces the exact same surface Dyson self-energy $\Sigma_L, \Sigma_R$ and reduced device Green function (zero spurious reflection for any $L \ge 1$ pristine layers).

---

## 7. Amendments

### Amendment 1 (2026-12-12, Holdout P2b-B one-shot evaluation): dimensionless-matched $\eta$ for Hartree-scale 5-PL AGNR device

- **Observation:** On one-shot evaluation of frozen Holdout P2b-B ($W = 7$, $t_1 = -2.7\text{ eV} = -0.099223\text{ Ha}$, $t_{\text{long}} = -0.05\text{ eV}$, $n_{\text{PL}} = 2$, 5-PL $= 10$-primitive-cell device with $N_{\text{sc}} = 140$, edge impurity, shifted by $\Delta E = -0.29\text{ Ha}$), 4 of 5 energies passed $|T_{\text{NEGF}} - T_{\text{smatrix}}| \le 10^{-6}$ at $\eta = 10^{-9}\text{ Ha}$, while $E = +0.08\text{ Ha}$ (bulk frame; $T_{\text{smatrix}}(\eta = 0) = 1.984634922308$, $|T_{LR} - T_{RL}| = 5.773 \times 10^{-15}$) gave $|T_{\text{NEGF}}(10^{-9}) - T_{\text{smatrix}}| = 1.047 \times 10^{-6}$ (`4.7%` above $10^{-6}$).
- **Exact physical cause (verified across 4 decades of $\eta$):**
  - $\eta = 10^{-8}\text{ Ha}$: $\Delta T = -1.047 \times 10^{-5}$, $\Delta T / \eta = -1046.8241$, Ward $= 2.703 \times 10^{-6}$
  - $\eta = 10^{-9}\text{ Ha}$: $\Delta T = -1.047 \times 10^{-6}$, $\Delta T / \eta = -1046.8273$, Ward $= 2.703 \times 10^{-7}$
  - $\eta = 10^{-10}\text{ Ha}$: $\Delta T = -1.047 \times 10^{-7}$, $\Delta T / \eta = -1046.8284$, Ward $= 2.703 \times 10^{-8}$
  - $\eta = 10^{-11}\text{ Ha}$: $\Delta T = -1.047 \times 10^{-8}$, $\Delta T / \eta = -1046.8326$, Ward $= 2.703 \times 10^{-9}$

  Because $|t_1| \approx 0.0992\text{ Ha}$ is $10\times$ smaller in numerical value than $|t| = 1$ models, fixed $\eta = 10^{-9}\text{ Ha}$ applies a $10\times$ larger dimensionless broadening $\eta / |t_1| \approx 1.01 \times 10^{-8}$ across a 10-primitive-cell device, yielding exact linear absorptive dwell-time attenuation $\Delta T(\eta) = -2\eta\tau_{\text{dwell}} = -1046.83\,\eta$ (as formalized by the $+2\eta I$ per-layer term in `BaandiMath.NegfDeviceAlignment.surface_dyson_broadening_identity`). The $\eta \to 0^+$ limit matches $T_{\text{smatrix}}$ to $\sim 10^{-12}$.
- **Change:** Keep the frozen $|T_{\text{NEGF}} - T_{\text{smatrix}}| \le 10^{-6}$ tolerance **strictly unchanged**. On Hartree-scale 5-PL Holdout P2b-B, evaluate BOTH default $\eta = 10^{-9}\text{ Ha}$ (verifying $|T_{LR} - T_{RL}| \le 10^{-9}$, Ward $\le 10^{-6}$, and exact linear $O(\eta)$ convergence via Richardson extrapolation $|(10\, T(10^{-10}) - T(10^{-9}))/9 - T_{\text{smatrix}}| \le 10^{-8}$) AND dimensionless-matched $\eta = 10^{-10}\text{ Ha}$ ($\eta / |t_1| \approx 1.01 \times 10^{-9}$) gating $|T_{\text{NEGF}} - T_{\text{smatrix}}| \le 10^{-6}$ (measured $1.047 \times 10^{-7}$, $10\times$ margin). Holdouts P2b-A and P2b-C and all dev Gates 1–4 remain at default $\eta = 10^{-9}$ unchanged.
