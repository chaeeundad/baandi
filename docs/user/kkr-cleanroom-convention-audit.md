# Clean-Room KKR / KKR-CPA Input & Physics Convention Audit (Issue #221)

> **Status:** Clean-room, source-backed convention boundary separating deterministically
> established physics/format contracts from genuinely unconfirmed upstream conventions that
> must remain fail-closed until verified from public documentation or explicit user declaration.
>
> **Provenance & Clean-Room Policy:** Grounded exclusively in published physics literature,
> verified BAANDI unit/integration tests, and read-only input-deck preflight inspections
> (zero external source copying, zero held-out reference output inspection, zero guessing).

---

## 1. Published Literature Basis

| Component | Published Reference | Scope in BAANDI |
|---|---|---|
| Multiple-scattering KKR & single-site CPA | J. Korringa, *Physica* **13**, 392 (1947); W. Kohn & N. Rostoker, *Phys. Rev.* **94**, 1111 (1954); P. Soven, *Phys. Rev.* **156**, 809 (1967); B. L. Györffy, *Phys. Rev. B* **5**, 2382 (1972); A. Gonis & W. H. Butler, *Multiple Scattering in Solids* (Springer, 2000) | `kkr::{conventions, scattering, structure, tau_dos, cpa, scf_physics}` |
| Complex energy-contour integration | R. Zeller, J. Deutz & P. H. Dederichs, *Solid State Commun.* **44**, 993 (1982) | `kkr::scf_physics::build_semicircular_contour` |
| Scalar-relativistic valence scattering | D. D. Koelling & B. N. Harmon, *J. Phys. C* **10**, 3107 (1977) | `kkr::scalar_rel` |
| Fully relativistic radial Dirac core | M. E. Rose, *Relativistic Electron Theory* (Wiley, 1961); P. Strange, *Relativistic Quantum Mechanics* (Cambridge, 1998); I. P. Grant, *Relativistic Quantum Theory of Atoms and Molecules* (Springer, 2007) | `kkr::dirac_core` |
| Unpolarized LDA correlation (VWN5 / VWN-RPA) | S. H. Vosko, L. Wilk & M. Nusair, *Can. J. Phys.* **58**, 1200 (1980) | `kkr::vwn` |
| Screened impurity ASA CPA electrostatics | D. D. Johnson & F. J. Pinski, *Phys. Rev. B* **48**, 11553 (1993); A. V. Ruban & H. L. Skriver, *Comput. Mater. Sci.* **15**, 119 (1999); A. V. Ruban, S. I. Simak, P. A. Korzhavyi & B. Johansson, *Phys. Rev. B* **66**, 024202 (2002) | `kkr::cpa_electrostatics` |
| Screened Coulomb analytic test potential | G. Molière, *Z. Naturforsch.* **2a**, 133 (1947) | `tests/kkr_high_z_semicore_audit.rs` |

---

## 2. Deterministically Established Conventions

The following conventions are mathematically fixed by published physics, exact atomic units, or
directly verifiable structural facts of input files (confirmed by read-only preflight inspection
and BAANDI's verified test suites):

### 2.1 Units and Energy-Zero Conversion
- **Internal Hartree atomic units:** $\hbar = m_e = e = 1$ (lengths in Bohr, energies in Hartree,
  densities in $\mathrm{Bohr}^{-3}$, `C_LIGHT_AU = 137.035999084` CODATA 2018).
- **Boundary Rydberg conversion:** Exact identity $1\ \mathrm{Ha} = 2\ \mathrm{Ry}$
  (`HA_PER_RY = 0.5`, `RY_PER_HA = 2.0`), applied strictly at I/O boundaries (`kkr::conventions`,
  `dft-cli::kkr_deck_adapter`).
- **Muffin-tin / ASA energy zero:** Retarded energies $z = E + i\eta$ ($\eta > 0$) and
  contour bottom `erbot` (e.g. `-0.50 Ry = -0.25 Ha`) are measured relative to the explicit
  sphere boundary zero $V_{\mathrm{MTZ}}$. All Dirac/Schrödinger core eigenvalues satisfy exact
  gauge invariance under constant potential shifts $V(r) \mapsto V(r) - V_{\mathrm{MTZ}}$,
  $\varepsilon \mapsto \varepsilon - V_{\mathrm{MTZ}}$.

### 2.2 Fixed-Width Fortran ASCII Stock Potential Layout & NUL Hygiene
Observed deterministically from read-only inspection of stock `*_mt_v` files (`Ni_mt_v`, `Cr_mt_v`)
and enforced in `crates/dft-cli/src/kkr_deck_adapter.rs`:
- **Fixed-width numeric records:** `4E20.13` / `4D20.13` Fortran fields (including adjacent
  negative numbers without whitespace) storing $r V(r)$ in $\mathrm{Ry}\cdot\mathrm{Bohr}$ on
  logarithmic grids $r_j = \exp(x_{\mathrm{start}} + j h)$ ($j = 0, \dots, j_{\mathrm{mt}} - 1$).
- **Nuclear Coulomb cusp:** $r V_{\mathrm{Ry}}(r) \to -2 Z$ as $r \to 0^+$ (observed `-55.9970`
  for $Z = 28$ Ni and `-47.9976` for $Z = 24$ Cr), converting to $r V_{\mathrm{Ha}}(r) \to -Z$
  in Hartree atomic units.
- **Density blocks:** Per-spin total and core spherical radial densities $4\pi r^2 \rho_s(r)$.
- **NUL-byte hygiene:** Historical stock files may contain trailing `\x00` bytes exclusively in
  the non-numeric text label suffix of core-state lines (observed: 70 bytes across 14 label lines
  in `Ni_mt_v`). BAANDI strips and audits those label-suffix bytes (`sanitized_label_nul_bytes`)
  and **fails closed** on any `\x00` byte inside numeric header, potential, or density lines.
- **Cusp-preserving log-grid resampling:** Smooth $r V(r)$ (never singular $V(r)$) is interpolated
  in $x = \ln r$ with centered local high-order Lagrange stencils (verified `< 1e-12` error on
  smooth screened Coulomb potentials resampled `501 -> 1001`).

### 2.3 ASA Sphere Geometry
- Primitive-cell volume $\Omega = |\det \mathbf{A}|$ determines the Wigner-Seitz ASA radius
  uniquely via $\frac{4\pi}{3} R_{\mathrm{WS}}^3 = \Omega / N_{\mathrm{atom}}$
  (e.g., fcc $a = 6.6934\ \mathrm{Bohr} \implies \Omega = 74.9688\ \mathrm{Bohr}^3$,
  touching muffin-tin $R_{\mathrm{MT,touch}} = a / (2\sqrt{2}) = 2.3665\ \mathrm{Bohr}$,
  ASA sphere $R_{\mathrm{WS}} = 2.6158\ \mathrm{Bohr}$).

### 2.4 Scalar-Relativistic Valence Scattering (`kkr::scalar_rel`)
- Koelling-Harmon (1977) coupled radial equations for large component $P_l = r g_l$ and
  small/derivative component $Q_l = r f_l$ with relativistic mass
  $M(r; z) = 1 + (z - V(r)) / (2 c^2)$ and free-space dispersion
  $\kappa_{\mathrm{rel}}(z) = \sqrt{2 z (1 + z / (2 c^2))}$ ($\mathrm{Im}\,\kappa_{\mathrm{rel}} > 0$).
- Verified in `tests/kkr_scalar_rel.rs`: exact parity with non-relativistic scattering in
  `NonRelativistic` mode (`< 1e-12`), exact $O(1/c^2)$ convergence over $(c, 10c, 100c, 1000c)$,
  free-electron Wronskian and Lommel norm invariants, optical theorem on the real axis, and
  physical heavy-$Z$ $s$-channel contraction ($\delta_0^{\mathrm{SR}} > \delta_0^{\mathrm{NR}}$).

### 2.5 Fully Relativistic Dirac Core Solver & High-$Z$ Semi-Core Behavior (`kkr::dirac_core`)
- Coupled first-order radial Dirac equations for $G(r) = r g(r)$ and $F(r) = r f(r)$
  (implemented in smooth $Q = c F$, $\alpha_c = 1/c^2$ form) with exact regular origin Frobenius
  series ($\gamma = \sqrt{\kappa^2 - (Z/c)^2}$, fail-closed for $Z/c \ge |\kappa|$),
  normalization $\int_0^{r_{\max}} (G^2 + F^2)\, dr = 1$, and spherical core density
  $n_{\mathrm{core}}(r) = \frac{1}{4\pi r^2} \sum_s 2|\kappa_s| (G_s^2 + F_s^2)$.
- Verified in `tests/kkr_core_vwn.rs` and `tests/kkr_high_z_semicore_audit.rs`:
  - Exact analytic Dirac hydrogenic eigenvalues and $2p$/$3p$ spin-orbit splittings across
    $Z \in \{1, 13, 24, 28, 79\}$ (`< 1e-7` relative), exact $O(1/c^2)$ convergence to
    $-Z^2 / (2 n^2)$, and exact $N_{\mathrm{core}} = 18.0$ charge normalization (`< 1e-8`).
  - On analytic Thomas-Fermi-Molière screened atomic potentials for $Z = 24$ and $Z = 28$
    confined to $R_{\mathrm{WS}} = 2.6158\ \mathrm{Bohr}$ (`ndivin = 501` and `1001`), deep
    `1s/2s/2p` shells exhibit negligible sphere confinement shifts (`< 1e-9 Ha`), while shallow
    `3s/3p` semi-core states remain cleanly bound well below `erbot = -0.25 Ha` (`-0.50 Ry`)
    relative to $V_{\mathrm{MTZ}} = V(R_{\mathrm{WS}})$ with quantifiable tail leakage
    $\int_{R_{\mathrm{WS}}}^{R_{\mathrm{free}}} (G^2 + F^2)\, dr$.

### 2.6 Exact Unpolarized VWN Correlation Parametrizations (`kkr::vwn`)
- Both VWN5 (`A = 0.0310907 Ha`, `x_0 = -0.10498`, `b = 3.72744`, `c = 12.9352`) and VWN-RPA
  (`A = 0.0310907 Ha`, `x_0 = -0.409286`, `b = 13.0720`, `c = 42.7198`) are exact published
  parametrizations of Vosko, Wilk & Nusair (1980) paired with Slater exchange
  ($\varepsilon_x = -\frac{3}{4}(3/\pi)^{1/3} n^{1/3}$, $v_x = \frac{4}{3}\varepsilon_x$),
  verified to `< 1e-10` against 4th-order central finite differences across
  $r_s \in [0.05, 50.0]$ and in both high-density ($r_s \to 0$) and low-density
  ($r_s \to \infty$) asymptotic limits.

---

## 3. Genuinely Unconfirmed Upstream Conventions (Must Remain Fail-Closed)

The following items **cannot** be inferred uniquely from an input deck or from published physics
alone because external KKR-CPA codes differ in implementation defaults or undocumented legacy
choices. BAANDI MUST keep every item below **fail-closed** unless verified from public upstream
documentation or explicitly declared by the user:

| # | Upstream Ambiguity | Observed Fact / Reason for Ambiguity | Required Fail-Closed Guard in BAANDI |
|---|---|---|---|
| 1 | **`VWN5` vs `VWN-RPA`** for `Exch-Corr. LDA Type = 1` | VWN (1980) defines both Formula V (Ceperley-Alder) and RPA fits, differing by `> 1e-2 Ha` in $\varepsilon_c$ at metallic densities (`r_s = 1..4`). A bare integer `Type = 1` or string `"vwn"` does not uniquely identify the variant. | `KkrXcFunctional` has no `Default`; `kkr-preflight` emits `VwnVariantAmbiguous` and CLI rejects `"vwn"` until `"lda_vwn5"` or `"lda_vwn_rpa"` is explicitly declared. |
| 2 | **`nspin = 2 -> Spin Index = 1` stock projection** | Read-only preflight observed `nspin = 2` in both `Cr_mt_v` (zero split) and `Ni_mt_v` (ferromagnetic split `max|V_up - V_dn| = 4.093e-2 Ha ~ 1.11 eV`, `0.5924 mu_B`) under a nonmagnetic `Spin Index = 1` deck. Whether an upstream code averages `(V_up + V_dn)/2`, selects channel 0, or rejects is undocumented. | `StockSpinProjectionPolicy::RejectSplitChannels` (default `1e-12 Ha`) rejects non-zero splitting unless the user explicitly opts into `ExplicitUnpolarizedAverage`, `SelectSpinUp`, or `SelectSpinDown` (recorded in audit provenance). |
| 3 | **Stock radius deficit `r_max < R_WS` extension** | Read-only preflight observed `Ni_mt_v` ending at `2.6025 Bohr` (`-0.0133 Bohr` short) and `Cr_mt_v` ending at `2.3599 Bohr` (`-0.2558 Bohr`, `9.8%` short of `R_WS = 2.6158 Bohr`). Extrapolation rule (constant boundary hold, linear/cubic tail, re-shifted muffin-tin zero, or fresh atomic start) is not fixed by physics. | `RadialResamplingPolicy::RejectRadiusDeficit` (default `1e-9 Bohr`) fails closed unless `ExplicitConstantBoundaryExtension` is explicitly selected and audited. |
| 4 | **ASA CPA charge-transfer screening (`Include CPA/SRO Charge Correction = 1`)** | Published SIM/electrostatic models (Ruban & Skriver 1999; Johnson & Pinski 1993) parameterize the screening constant $\beta_{\mathrm{scr}}$ (and optional on-site term $\alpha_{\mathrm{onsite}}$) depending on lattice coordination and screening-shell definition; there is no single universal $\beta_{\mathrm{scr}}$ encoded in the integer flag `1`. | `[scf.electrostatics].beta_scr` is mandatory whenever `model != "none"` (no silent default), and `kkr-preflight` flags `cpa_charge_correction_convention_unconfirmed` / missing explicit parameter. |
| 5 | **`20^3` `Scheme = 0` special k-mesh shift** | `Kx = Ky = Kz = 20`, `Scheme = 0`, `Symmetrize = 1` does not state whether the Monkhorst-Pack grid is Gamma-centered `[0,0,0]` or half-shifted `[0.5,0.5,0.5]`. | `SpecialKMeshShiftUnspecified` fails closed until an explicit shift convention is declared. |
| 6 | **32-point `T = 0 K` complex contour node layout** | A 32-point semicircular contour at `T = 0 K` can use Gauss-Legendre in angle $\theta$, Gauss-Legendre in $\cos\theta$, Gauss-Chebyshev, or an asymmetric arc/exponentially-clustered mesh near $E_F$. | Contour rule is recorded explicitly in `contour.quadrature_rule` and `physics_execution_audit`; never assumed identical across codes without verification. |
| 7 | **Broyden SCF/CPA mixing & `eSwitch` acceleration** | `beta = 0.05`, `alpha = 0.02`, `eSwitch = 0.003 Ry` describe solver acceleration choices, not Hamiltonian physics. A converged fixed point is independent of the accelerator, so Broyden/`eSwitch` is **out of scope** unless an actual verified SCF baseline demonstrates stagnation under existing linear/Anderson mixing. | Keep Broyden out of scope during parity-preflight; track convergence metrics explicitly on verified baselines first. |

---

## 4. Concrete Action Split

### A. Implementable Local Clean-Room Work (No External Reference Needed)
1. **Bounded analytic & synthetic verification suites** (fast CPU unit/integration tests):
   - High-$Z$ (`Z = 24, 28`) 7-shell relativistic Dirac semi-core confinement & grid-refinement
     audit (`crates/dft-physics/tests/kkr_high_z_semicore_audit.rs`).
   - Wiring and end-to-end synthetic-fixture audit of `baandi kkr-preflight`,
     `scalar_rel`, `dirac_core`, `vwn`, and `cpa_electrostatics` under strict fail-closed
     policies (zero silent defaults).
2. **Independent pure-metal SCF protocol preparation**:
   - Freezing exact common-convention comparison protocols for pure fcc Al ASA SCF between
     BAANDI and pinned external JuKKR `v3.6` (strictly separating non-relativistic S1 from
     scalar-relativistic + Dirac-core S2 and auditing total-energy zero conventions).

### B. External Reference, Policy, or Compute Decisions (Requires User / Documentation Input)
1. **Upstream convention confirmation (Items 1–6 in Section 3):** Either verify each convention
   from public upstream documentation or have the user explicitly declare the desired BAANDI
   policy flags (`--vwn-variant`, `--spin-policy`, `--resampling-policy`, `beta_scr`, explicit
   k-mesh shift, contour quadrature rule).
2. **Completed three-way cross-code validation:** Pure-metal (`Ag`) and binary-alloy
   (`Cu50Ni50`, `Ag50Pd50`, `Ni90Cr10`) cross-code comparisons against independently built
   `JuKKR v3.6` and `MuST`, plus `ChargeCorr` A/B and negative controls, are recorded in
   [docs/validation/kkr-cpa-threeway-report.md](../validation/kkr-cpa-threeway-report.md).
3. **Accelerator escalation (Item 7):** Only consider adding Broyden / `eSwitch` CPA acceleration
   if a future authorized real baseline actually fails to converge under the existing Anderson
   mixer with documented residual traces.
