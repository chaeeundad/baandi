//! Linearized Boltzmann electronic transport in the constant relaxation time
//! approximation (CRTA, Transport T1).
//!
//! Numerical core only: Hartree atomic units throughout, no file I/O, serde, or
//! logging. Orchestration (SCF/NSCF, scope guards, reference chemical potential)
//! lives in `dft-engine::transport`, and SI boundary formatting / CSV+JSON
//! writers live in `dft-cli`.
//!
//! Conventions (non-magnetic, spin-unpolarized):
//! - Transport moments:
//!   `L_m = (2 / Omega) sum_{k, n} w_k (v_{nk} outer v_{nk}) (e_{nk} - mu)^m (-df/de)`
//!   with spin factor 2 applied once, `sum_k w_k = 1` on a uniform full-BZ mesh,
//!   and `v_{nk}` in Hartree atomic units (`Ha * Bohr`) from
//!   `crate::velocity::velocity` (kinetic `k + G` plus nonlocal commutator
//!   `i [V_NL, r]`).
//! - Open-circuit sign convention (`e > 0`, `E = S grad T`):
//!   - `sigma / tau = e^2 L_0`
//!   - `L_0 X = L_1` solved via Cholesky factorization (never forming `L_0^-1`),
//!     giving `-e T S = X` (`S = -X / (e T)`).
//!   - `T kappa_e / tau = L_2 - L_1 X` (symmetric PSD Schur complement).
//! - Transport-significant degeneracies or near-degeneracies are never silently
//!   evaluated with individual-band diagonal velocities; they return an explicit
//!   diagnostic (`PointStatus::DegenerateStates`).

use crate::{ResponseError, input, numerical, velocity::velocity};
use dft_numerics::{
    RealMatrix,
    linalg::{ComplexMatrix, real_cholesky},
    symmetric_eigh,
};
use dft_physics::stress::ProjectorKGradient;

/// Default eigenvalue spacing (Ha) below which adjacent bands at the same k
/// point are treated as degenerate or near-degenerate (~0.272 meV).
pub const DEFAULT_DEGENERACY_TOLERANCE_HA: f64 = 1e-5;

/// Default minimum required headroom `(e_top(k) - mu) / (k_B T)` above `mu`
/// so truncated upper bands contribute negligibly to `L_0, L_1, L_2`.
pub const DEFAULT_THERMAL_WINDOW_KT: f64 = 20.0;

/// Default minimum reciprocal condition number `lambda_min / lambda_max` of
/// `L_0` required to solve `L_0 X = L_1`.
pub const DEFAULT_SINGULAR_RCOND: f64 = 1e-12;

/// Relative thermal activity threshold for declaring a degenerate cluster
/// transport-significant (`(1 + x^2) sech^2(x/2) >= tol * max_activity`).
pub const DEFAULT_THERMAL_ACTIVITY_REL_TOL: f64 = 1e-10;

/// Absolute thermal-activity floor below which a `(mu, T)` point sits deep
/// inside an insulating band gap (`|e - mu| > ~70 k_B T` from every band in
/// the BZ, carrier density `< 1e-30` per cell) and is reported as point-level
/// `SingularL0` rather than triggering a whole-run degeneracy abort.
pub const DEEP_GAP_ACTIVITY_FLOOR: f64 = 1e-30;

/// Maximum permitted imaginary part on diagonal velocity elements
/// `<u_n | dH_k/dk_a | u_n>` (Ha * Bohr) for a Hermitian velocity operator.
pub const MAX_VELOCITY_IMAG_DIAG_AU: f64 = 1e-9;

/// Default per-axis sub-cell subdivisions for [`TransportQuadrature::TricubicHermite`]
/// (matches the `sub = 12` setting verified on bulk bcc Na and n-type rocksalt MgO).
pub const DEFAULT_TRICUBIC_SUBDIVISIONS: usize = 12;

/// Default maximum binary subdivision depth per k-cell for continuous Bernstein
/// interval band-crossing certification (`2^-30` resolution along a single axis).
pub const DEFAULT_CROSSING_CERT_MAX_DEPTH: usize = 30;

/// Default maximum sub-boxes evaluated per `(band_pair, cell)` during continuous
/// Bernstein band-crossing certification before failing closed as unresolved.
pub const DEFAULT_CROSSING_CERT_MAX_BOXES: usize = 4096;

/// Budget controlling adaptive Bernstein subdivision during continuous
/// adjacent-band crossing certification. Exhausting either limit on an
/// uncertified box fails closed with [`PointStatus::UncertifiedBandCrossing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrossingCertBudget {
    pub max_depth: usize,
    pub max_boxes: usize,
}

impl Default for CrossingCertBudget {
    fn default() -> Self {
        Self {
            max_depth: DEFAULT_CROSSING_CERT_MAX_DEPTH,
            max_boxes: DEFAULT_CROSSING_CERT_MAX_BOXES,
        }
    }
}

/// Brillouin-zone k-space quadrature scheme for CRTA transport moments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransportQuadrature {
    /// Uninterpolated uniform sum over the NSCF full-BZ k-mesh points
    /// (diagnostic/same-grid reference only; unconverged for 300 K bulk real materials).
    Direct,
    /// Periodic 3D tricubic Hermite interpolation using exact NSCF eigenvalues
    /// `e_{nk}` and Hellmann-Feynman velocities `v_{nk} = d e_{nk} / dk`,
    /// evaluated on a midpoint-centered `subdivisions^3` sub-grid per k-cell.
    /// Default qualified route for tested 3D non-magnetic NC pure-PW fixed-mu
    /// bcc Na and n-type rocksalt MgO only.
    TricubicHermite { subdivisions: usize },
}

impl Default for TransportQuadrature {
    fn default() -> Self {
        Self::TricubicHermite {
            subdivisions: DEFAULT_TRICUBIC_SUBDIVISIONS,
        }
    }
}

impl TransportQuadrature {
    pub fn name(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::TricubicHermite { .. } => "tricubic_hermite",
        }
    }

    pub fn subdivisions(self) -> Option<usize> {
        match self {
            Self::Direct => None,
            Self::TricubicHermite { subdivisions } => Some(subdivisions),
        }
    }

    /// True when the quadrature mode is diagnostic/unconverged only and must
    /// never be treated as supported production accuracy for real materials.
    pub fn is_diagnostic_only(self) -> bool {
        matches!(self, Self::Direct)
    }

    /// Machine-readable qualification label separating diagnostic/unconverged
    /// direct summation from the qualified tricubic Hermite route for tested
    /// Na and n-type MgO only.
    pub fn qualification_label(self) -> &'static str {
        match self {
            Self::Direct => "direct_diagnostic_unconverged_unqualified",
            Self::TricubicHermite { .. } => "tricubic_hermite_qualified_tested_na_ntype_mgo_only",
        }
    }

    /// Machine-readable scope boundary recorded in transport provenance outputs.
    pub fn qualified_scope(self) -> &'static str {
        match self {
            Self::Direct => "diagnostic_unconverged_formula_and_same_grid_only_not_for_production",
            Self::TricubicHermite { .. } => {
                "tested_fixed_mu_3d_nonmagnetic_nc_pw_na_and_ntype_mgo_only"
            }
        }
    }

    /// Human-readable qualification note recorded in transport provenance outputs.
    pub fn qualification_note(self) -> &'static str {
        match self {
            Self::Direct => {
                "diagnostic/unconverged uninterpolated full-BZ nodal sum: formula and same-grid reference checks only; NOT supported production accuracy for 300 K bulk real-material transport (Na 20^3->24^3 Seebeck sign flip; MgO 24^3 unconverged)"
            }
            Self::TricubicHermite { .. } => {
                "default qualified route for tested 3D non-magnetic NC pure-PW fixed-mu CRTA bulk bcc Na and n-type rocksalt MgO only (unpruned periodic C^1 tricubic Hermite; p-type/degenerate VBM and unverified radial rules rejected fail-closed; not general all-material production; independent replay sign-off pending)"
            }
        }
    }
}

/// Evaluation parameters for a CRTA transport point (Hartree atomic units).
#[derive(Clone, Copy, Debug)]
pub struct TransportPointConfig {
    pub degeneracy_tolerance_ha: f64,
    pub thermal_window_kt: f64,
    pub singular_rcond: f64,
    pub thermal_activity_rel_tol: f64,
}

impl Default for TransportPointConfig {
    fn default() -> Self {
        Self {
            degeneracy_tolerance_ha: DEFAULT_DEGENERACY_TOLERANCE_HA,
            thermal_window_kt: DEFAULT_THERMAL_WINDOW_KT,
            singular_rcond: DEFAULT_SINGULAR_RCOND,
            thermal_activity_rel_tol: DEFAULT_THERMAL_ACTIVITY_REL_TOL,
        }
    }
}

/// A cluster of two or more consecutive bands at one k point whose adjacent
/// eigenvalue gaps are at or below `degeneracy_tolerance_ha`.
#[derive(Clone, Copy, Debug)]
pub struct DegenerateCluster {
    /// 0-based inclusive start band index.
    pub band_start: usize,
    /// 0-based inclusive end band index (`band_end > band_start`).
    pub band_end: usize,
    pub min_energy_ha: f64,
    pub max_energy_ha: f64,
    pub max_adjacent_gap_ha: f64,
    /// Frobenius norm of off-diagonal velocity elements inside the cluster
    /// across all three Cartesian directions (Ha * Bohr), when available from
    /// wavefunctions.
    pub offdiag_velocity_norm_au: Option<f64>,
    /// Maximum spread `|v_{i,a} - v_{j,a}|` of diagonal velocities in the
    /// cluster (Ha * Bohr).
    pub diag_velocity_spread_au: f64,
}

/// Per-k eigenvalues, diagonal group velocities (Ha * Bohr), and degeneracy
/// cluster records.
#[derive(Clone, Debug)]
pub struct KBandVelocities {
    pub fractional: [f64; 3],
    pub weight: f64,
    pub eigenvalues_ha: Vec<f64>,
    pub velocities_au: Vec<[f64; 3]>,
    pub degenerate_clusters: Vec<DegenerateCluster>,
    pub max_velocity_imag_diag_au: f64,
}

/// Symmetric 3x3 Onsager transport moments `L_0, L_1, L_2` in Hartree atomic
/// units (`Bohr^-1 Ha^{m+1}`).
#[derive(Clone, Copy, Debug)]
pub struct OnsagerMomentsAu {
    pub l0: [[f64; 3]; 3],
    pub l1: [[f64; 3]; 3],
    pub l2: [[f64; 3]; 3],
}

/// Linear-system solution of the Onsager moments in Hartree atomic units
/// (or consistent dimensionless units when called on synthetic pairs).
#[derive(Clone, Copy, Debug)]
pub struct OnsagerSolutionAu {
    pub moments: OnsagerMomentsAu,
    /// Solution `X` of `L_0 X = L_1` (`-e T S = X`, Ha in atomic units).
    /// Note that `X` is NOT symmetric in general anisotropic crystals.
    pub x_ha: [[f64; 3]; 3],
    /// Schur complement `K = T * kappa_e / tau` (`Bohr^-1 Ha^3`), symmetric
    /// positive semidefinite (in `evaluate_transport_point_au` and
    /// `solve_onsager_from_pairs`, accumulated directly via the Lean-verified
    /// squared-sum identity `K = (2/Omega) sum_i w_i (-df/de)_i r_i outer r_i`
    /// with `r_i = (e_i - mu) v_i - X^T v_i`).
    pub schur_k_au: [[f64; 3]; 3],
    pub l0_min_eigenvalue_au: f64,
    pub l0_max_eigenvalue_au: f64,
    pub l0_condition_number: f64,
    pub l0_solve_rel_residual: f64,
    pub schur_max_asymmetry_au: f64,
    /// Unclamped minimum eigenvalue of `schur_k_au` (`Bohr^-1 Ha^3`) from
    /// `symmetric_eigh`, reported directly without clamping negative values.
    pub schur_min_eigenvalue_au: f64,
}

/// Successful evaluation of CRTA transport at one `(mu, T)` point in atomic units.
#[derive(Clone, Copy, Debug)]
pub struct TransportEvaluationAu {
    pub solution: OnsagerSolutionAu,
    /// Integrated electron count `2 * sum_{k, n} w_k f(e_{nk}; mu, T)`.
    pub electron_count: f64,
    /// Minimum headroom `min_k (e_top(k) - mu) / (k_B T)` across the k mesh.
    pub min_top_headroom_kt: f64,
}

/// Diagnostic when the computed bands do not cover the upper thermal window.
#[derive(Clone, Copy, Debug)]
pub struct InsufficientBandsInfo {
    pub k_index: usize,
    pub k_fractional: [f64; 3],
    pub top_energy_ha: f64,
    pub required_energy_ha: f64,
    pub headroom_kt: f64,
    pub required_window_kt: f64,
}

/// Diagnostic returned when continuous Bernstein interval certification of
/// highest-band thermal-window headroom (`e_top(k) >= mu + thermal_window_kt * k_B T`)
/// exhausts its budget (or hits floating-point rounding uncertainty) without
/// either certifying the cell safe or locating a concrete `InsufficientBands`
/// witness. Distinct from both `Ok` and confirmed `InsufficientBands`.
#[derive(Clone, Copy, Debug)]
pub struct UncertifiedTopBandInfo {
    pub k_index: usize,
    pub k_fractional: [f64; 3],
    pub min_top_lower_bound_ha: f64,
    pub min_top_upper_bound_ha: f64,
    pub required_energy_ha: f64,
    pub required_window_kt: f64,
    pub boxes_evaluated: usize,
    pub max_depth_reached: usize,
}

/// Diagnostic when a degenerate or near-degenerate band cluster carries
/// transport-significant thermal weight.
#[derive(Clone, Copy, Debug)]
pub struct DegenerateStateInfo {
    pub k_index: usize,
    pub k_fractional: [f64; 3],
    pub band_start: usize,
    pub band_end: usize,
    pub min_energy_ha: f64,
    pub max_energy_ha: f64,
    pub max_adjacent_gap_ha: f64,
    pub degeneracy_tolerance_ha: f64,
    pub min_distance_from_mu_kt: f64,
    pub thermal_activity: f64,
    pub relative_thermal_activity: f64,
    pub offdiag_velocity_norm_au: Option<f64>,
    pub diag_velocity_spread_au: f64,
}

/// Diagnostic returned when continuous Bernstein interval certification of
/// adjacent-band separation and thermal-window exclusion exhausts its budget
/// (or hits floating-point uncertainty) without either certifying the cell safe
/// or locating a concrete degenerate/crossing witness. Distinct from both `Ok`
/// and confirmed `DegenerateStates`.
#[derive(Clone, Copy, Debug)]
pub struct UncertifiedCrossingInfo {
    pub k_index: usize,
    pub k_fractional: [f64; 3],
    pub band_start: usize,
    pub band_end: usize,
    pub min_gap_lower_bound_ha: f64,
    pub min_gap_upper_bound_ha: f64,
    pub degeneracy_tolerance_ha: f64,
    pub max_activity_upper_bound: f64,
    pub relative_activity_upper_bound: f64,
    pub boxes_evaluated: usize,
    pub max_depth_reached: usize,
}

/// Diagnostic when `L_0` is zero, indefinite, singular, or ill-conditioned.
#[derive(Clone, Copy, Debug)]
pub struct SingularL0Info {
    pub l0_min_eigenvalue_au: f64,
    pub l0_max_eigenvalue_au: f64,
    pub rcond: f64,
    pub required_rcond: f64,
    pub reason: &'static str,
}

/// Diagnostic returned when automatic charge-neutral Fermi-level solving
/// (`mu_reference = "fermi"`) hits a wide-gap floating-point plateau where
/// `|N(mu, T) - N_e| <= electron_tol` holds across a non-trivial interval,
/// leaving `mu_0(T)` numerically underdetermined in IEEE-754 `f64`.
#[derive(Clone, Copy, Debug)]
pub struct UnresolvedFermiPlateauInfo {
    pub target_electrons: f64,
    pub candidate_mu_ha: f64,
    pub ne_at_candidate: f64,
    pub dn_dmu_at_candidate_ha: f64,
    pub probe_half_width_kt: f64,
    pub ne_at_minus_probe: f64,
    pub ne_at_plus_probe: f64,
    pub electron_tol: f64,
}

impl UnresolvedFermiPlateauInfo {
    /// Human-readable error guidance directing callers to explicit `vbm` or
    /// `absolute` chemical-potential references on wide-gap insulators.
    pub fn format_guidance(&self, quadrature: &str) -> String {
        format!(
            "unresolved automatic Fermi level on wide-gap plateau (quadrature={quadrature}, \
             target_electrons={:.6}, candidate_mu={:.6} Ha, N(mu)={:.15}, dN/dmu={:.3e} Ha^-1, \
             N(mu-{:.2} kBT)={:.15}, N(mu+{:.2} kBT)={:.15}, tol={:.2e}): chemical potential \
             is numerically underdetermined in f64 even when rounded N matches; specify \
             mu_reference = \"vbm\" or \"absolute\"",
            self.target_electrons,
            self.candidate_mu_ha,
            self.ne_at_candidate,
            self.dn_dmu_at_candidate_ha,
            self.probe_half_width_kt,
            self.ne_at_minus_probe,
            self.probe_half_width_kt,
            self.ne_at_plus_probe,
            self.electron_tol,
        )
    }
}

/// Outcome of solving `N(mu_0, T) = N_e` for automatic `mu_reference = "fermi"`.
#[derive(Clone, Copy, Debug)]
pub enum FermiLevelStatus {
    /// Uniquely resolved chemical potential `mu_0(T)` (Ha): `|N(mu_0) - N_e| <= tol`
    /// and `N(mu_0 +/- probe)` strictly separate outside `tol`.
    Resolved(f64),
    /// Numerically underdetermined wide-gap `f64` plateau where total `N` rounds
    /// to `N_e` across at least one probe half-width; callers must not report
    /// success and should direct users to `mu_reference = "vbm"` or `"absolute"`.
    UnresolvedGapPlateau(UnresolvedFermiPlateauInfo),
}

/// Half-width in `k_B T` used to certify that `N(mu_0 +/- probe)` strictly
/// separates outside `tol_n`, rejecting flat wide-gap `f64` plateaus.
const FERMI_PLATEAU_PROBE_HALF_WIDTH_KT: f64 = 0.05;

/// Outcome of evaluating CRTA transport at one `(mu, T)` point.
#[derive(Clone, Copy, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum PointStatus {
    Ok(TransportEvaluationAu),
    InsufficientBands(InsufficientBandsInfo),
    UncertifiedTopBandHeadroom(UncertifiedTopBandInfo),
    DegenerateStates(DegenerateStateInfo),
    UncertifiedBandCrossing(UncertifiedCrossingInfo),
    SingularL0(SingularL0Info),
}

/// Overflow-safe Fermi-Dirac occupation `f(e; mu, T) = 1 / (exp((e - mu) / kBT) + 1)`.
pub fn fermi_dirac(de_ha: f64, kbt_ha: f64) -> f64 {
    let x = de_ha / kbt_ha;
    let a = x.abs();
    if a > 700.0 {
        return if x > 0.0 { 0.0 } else { 1.0 };
    }
    let t = (-a).exp();
    if x >= 0.0 {
        t / (1.0 + t)
    } else {
        1.0 / (1.0 + t)
    }
}

/// Overflow-safe Fermi-Dirac derivative `-df/de = (1 / kBT) * f * (1 - f)` in
/// `Ha^-1`. Always finite and non-negative for `kbt_ha > 0`.
pub fn minus_df_de_au(de_ha: f64, kbt_ha: f64) -> f64 {
    let x = de_ha / kbt_ha;
    let a = x.abs();
    if a > 700.0 {
        return 0.0;
    }
    let t = (-a).exp();
    let denom = 1.0 + t;
    t / (kbt_ha * denom * denom)
}

/// Dimensionless thermal activity `(1 + x^2) * 4 * kBT * (-df/de)` where
/// `x = (e - mu) / kBT`. Peaks near 1 at `e = mu` and decays exponentially.
pub fn thermal_activity(de_ha: f64, kbt_ha: f64) -> f64 {
    let x = de_ha / kbt_ha;
    let a = x.abs();
    if a > 700.0 {
        return 0.0;
    }
    let t = (-a).exp();
    let denom = 1.0 + t;
    (1.0 + x * x) * (4.0 * t / (denom * denom))
}

fn pairwise_sum(values: &[f64]) -> f64 {
    match values.len() {
        0 => 0.0,
        1 => values[0],
        n => {
            let (l, r) = values.split_at(n / 2);
            pairwise_sum(l) + pairwise_sum(r)
        }
    }
}

fn wrap_unit(x: f64) -> f64 {
    let y = x - x.floor();
    if (1.0 - y).abs() < 1e-11 || y.abs() < 1e-11 {
        0.0
    } else {
        y
    }
}

/// Validate that `points` (`(fractional, weight)`) form a uniform full-BZ 3D
/// mesh with equal positive weights summing to 1 (no symmetry reduction, no
/// band-plot k-path). Returns the inferred `[nx, ny, nz]` mesh dimensions.
pub fn validate_uniform_full_bz_mesh(
    points: &[([f64; 3], f64)],
    expected_mesh: Option<[usize; 3]>,
    expected_shift: Option<[f64; 3]>,
) -> Result<[usize; 3], ResponseError> {
    if points.is_empty() {
        return Err(input("transport: k-point set is empty"));
    }
    for (i, &(k, w)) in points.iter().enumerate() {
        if k.iter().any(|x| !x.is_finite()) {
            return Err(input(format!(
                "transport: non-finite k-point coordinate at index {i}"
            )));
        }
        if !w.is_finite() || w <= 0.0 {
            return Err(input(format!(
                "transport: k-point weight must be positive (index {i}, weight {w}); band-plot k-paths are rejected"
            )));
        }
    }
    let weights: Vec<f64> = points.iter().map(|&(_, w)| w).collect();
    let wsum = pairwise_sum(&weights);
    if (wsum - 1.0).abs() > 1e-14 {
        return Err(input(format!(
            "transport: k-point weights must sum to 1 (got {wsum:.16}, diff {:.3e})",
            (wsum - 1.0).abs()
        )));
    }
    let n = points.len();
    let uniform_w = 1.0 / n as f64;
    for (i, &w) in weights.iter().enumerate() {
        if (w - uniform_w).abs() > 1e-12 * uniform_w {
            return Err(input(format!(
                "transport: non-uniform k-point weights detected (index {i}: {w:.12e} != 1/{n} = {uniform_w:.12e}); symmetry-reduced meshes and k-paths are not supported in T1"
            )));
        }
    }

    // Collect distinct wrapped coordinates along each axis (tolerance 1e-9).
    let mut axes: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let wrapped: Vec<[f64; 3]> = points
        .iter()
        .map(|&(k, _)| [wrap_unit(k[0]), wrap_unit(k[1]), wrap_unit(k[2])])
        .collect();
    for k in &wrapped {
        for a in 0..3 {
            if !axes[a].iter().any(|&v| (v - k[a]).abs() <= 1e-9) {
                axes[a].push(k[a]);
            }
        }
    }
    for axis in &mut axes {
        axis.sort_by(|a, b| a.total_cmp(b));
    }
    let inferred = [axes[0].len(), axes[1].len(), axes[2].len()];
    let prod = inferred[0]
        .checked_mul(inferred[1])
        .and_then(|v| v.checked_mul(inferred[2]))
        .ok_or_else(|| input("transport: k-mesh dimension overflow"))?;
    if prod != n {
        return Err(input(format!(
            "transport: k-point set ({n} points) is not a complete 3D uniform full-BZ product grid (axis counts {:?}, product {prod}); band-plot k-paths and reduced meshes are rejected",
            inferred
        )));
    }
    // Verify uniform spacing `1 / n_a` on every axis.
    for a in 0..3 {
        let m = inferred[a];
        let step = 1.0 / m as f64;
        let base = axes[a][0];
        if base < -1e-9 || base >= step + 1e-9 {
            return Err(input(format!(
                "transport: axis {a} k coordinates are not uniformly spaced across [0, 1)"
            )));
        }
        for (idx, &coord) in axes[a].iter().enumerate() {
            let expected = base + idx as f64 * step;
            if (coord - expected).abs() > 1e-8 {
                return Err(input(format!(
                    "transport: non-uniform k spacing on axis {a} (coordinate {coord:.9} != expected {expected:.9}); band-plot k-paths are rejected"
                )));
            }
        }
    }
    // Verify no duplicate grid points exist.
    let mut seen = vec![false; n];
    for (pt_idx, k) in wrapped.iter().enumerate() {
        let mut idx3 = [0usize; 3];
        for a in 0..3 {
            idx3[a] = axes[a]
                .iter()
                .position(|&v| (v - k[a]).abs() <= 1e-9)
                .ok_or_else(|| input("transport: internal k-mesh indexing error"))?;
        }
        let flat = (idx3[0] * inferred[1] + idx3[1]) * inferred[2] + idx3[2];
        if seen[flat] {
            return Err(input(format!(
                "transport: duplicate k point at index {pt_idx}"
            )));
        }
        seen[flat] = true;
    }

    if let Some(exp) = expected_mesh
        && inferred != exp
    {
        return Err(input(format!(
            "transport: k-point grid {:?} disagrees with requested mesh {:?}",
            inferred, exp
        )));
    }
    if let Some(shift) = expected_shift {
        for a in 0..3 {
            let step = 1.0 / inferred[a] as f64;
            let expected_base = wrap_unit(shift[a] * step);
            let actual_base = axes[a][0];
            let d = (actual_base - expected_base).abs();
            let wrap_d = d.min((d - step).abs());
            if wrap_d > 1e-8 {
                return Err(input(format!(
                    "transport: k-mesh shift on axis {a} disagrees with expected shift {}",
                    shift[a]
                )));
            }
        }
    }
    Ok(inferred)
}

/// Detect consecutive degenerate/near-degenerate clusters in sorted `eigenvalues`.
pub fn detect_degenerate_clusters(
    eigenvalues_ha: &[f64],
    velocities_au: &[[f64; 3]],
    full_velocity_matrices: Option<&[ComplexMatrix; 3]>,
    degeneracy_tolerance_ha: f64,
) -> Result<Vec<DegenerateCluster>, ResponseError> {
    if eigenvalues_ha.len() != velocities_au.len() {
        return Err(input(
            "transport: eigenvalues and velocities length mismatch",
        ));
    }
    if !degeneracy_tolerance_ha.is_finite() || degeneracy_tolerance_ha < 0.0 {
        return Err(input(
            "transport: degeneracy_tolerance_ha must be finite and non-negative",
        ));
    }
    for w in eigenvalues_ha.windows(2) {
        if !w[0].is_finite() || !w[1].is_finite() || w[0] > w[1] {
            return Err(input(
                "transport: eigenvalues at each k point must be finite and ascending",
            ));
        }
    }
    let nb = eigenvalues_ha.len();
    let mut clusters = Vec::new();
    let mut i = 0;
    while i < nb {
        let start = i;
        let mut max_gap = 0.0_f64;
        while i + 1 < nb && (eigenvalues_ha[i + 1] - eigenvalues_ha[i]) <= degeneracy_tolerance_ha {
            max_gap = max_gap.max(eigenvalues_ha[i + 1] - eigenvalues_ha[i]);
            i += 1;
        }
        let end = i;
        if end > start {
            let mut diag_spread = 0.0_f64;
            for b1 in start..=end {
                for b2 in (b1 + 1)..=end {
                    for (&v1, &v2) in velocities_au[b1].iter().zip(velocities_au[b2].iter()) {
                        diag_spread = diag_spread.max((v1 - v2).abs());
                    }
                }
            }
            let offdiag_norm = full_velocity_matrices.map(|p| {
                let mut sum_sq = 0.0_f64;
                for m in p {
                    for b1 in start..=end {
                        for b2 in start..=end {
                            if b1 != b2 {
                                sum_sq += m[(b1, b2)].norm_sqr();
                            }
                        }
                    }
                }
                sum_sq.sqrt()
            });
            clusters.push(DegenerateCluster {
                band_start: start,
                band_end: end,
                min_energy_ha: eigenvalues_ha[start],
                max_energy_ha: eigenvalues_ha[end],
                max_adjacent_gap_ha: max_gap,
                offdiag_velocity_norm_au: offdiag_norm,
                diag_velocity_spread_au: diag_spread,
            });
        }
        i += 1;
    }
    Ok(clusters)
}

/// Extract diagonal group velocities `<u_n | dH_k/dk | u_n>` (Ha * Bohr) and
/// degeneracy diagnostics for one k point, reusing `dft_response::velocity`.
pub fn extract_band_velocities(
    fractional: [f64; 3],
    weight: f64,
    momenta: &[[f64; 3]],
    projectors: Option<&ProjectorKGradient>,
    eigenvectors: &ComplexMatrix,
    eigenvalues_ha: &[f64],
    degeneracy_tolerance_ha: f64,
) -> Result<KBandVelocities, ResponseError> {
    let nb = eigenvectors.cols();
    if eigenvalues_ha.len() != nb {
        return Err(input(
            "transport: eigenvalue count disagrees with eigenvector columns",
        ));
    }
    let p = velocity(momenta, projectors, eigenvectors, eigenvectors)?;
    let mut velocities_au = Vec::with_capacity(nb);
    let mut max_imag = 0.0_f64;
    for b in 0..nb {
        let mut v = [0.0; 3];
        for a in 0..3 {
            let z = p[a][(b, b)];
            max_imag = max_imag.max(z.im.abs());
            v[a] = z.re;
        }
        velocities_au.push(v);
    }
    if !max_imag.is_finite() || max_imag > MAX_VELOCITY_IMAG_DIAG_AU {
        return Err(numerical(format!(
            "transport: diagonal velocity element has non-negligible imaginary part {max_imag:.3e} Ha*Bohr (limit {MAX_VELOCITY_IMAG_DIAG_AU:.1e})"
        )));
    }
    let degenerate_clusters = detect_degenerate_clusters(
        eigenvalues_ha,
        &velocities_au,
        Some(&p),
        degeneracy_tolerance_ha,
    )?;
    Ok(KBandVelocities {
        fractional,
        weight,
        eigenvalues_ha: eigenvalues_ha.to_vec(),
        velocities_au,
        degenerate_clusters,
        max_velocity_imag_diag_au: max_imag,
    })
}

/// Construct per-k transport data directly from eigenvalues and velocities
/// (for analytic models and unit tests without plane-wave wavefunctions).
pub fn from_band_data(
    fractional: [f64; 3],
    weight: f64,
    eigenvalues_ha: Vec<f64>,
    velocities_au: Vec<[f64; 3]>,
    degeneracy_tolerance_ha: f64,
) -> Result<KBandVelocities, ResponseError> {
    for v in &velocities_au {
        if v.iter().any(|x| !x.is_finite()) {
            return Err(input("transport: non-finite band velocity"));
        }
    }
    let degenerate_clusters = detect_degenerate_clusters(
        &eigenvalues_ha,
        &velocities_au,
        None,
        degeneracy_tolerance_ha,
    )?;
    Ok(KBandVelocities {
        fractional,
        weight,
        eigenvalues_ha,
        velocities_au,
        degenerate_clusters,
        max_velocity_imag_diag_au: 0.0,
    })
}

/// Accumulate symmetric 3x3 moments `L_m = prefactor * sum_i weight_i * (v_i outer v_i) * delta_i^m`
/// for `m = 0, 1, 2`. Used by both the production CRTA evaluator and the
/// anisotropic matrix verification test.
pub fn accumulate_moments_from_pairs(
    pairs: &[([f64; 3], f64, f64)],
    prefactor: f64,
) -> Result<OnsagerMomentsAu, ResponseError> {
    if !prefactor.is_finite() || prefactor <= 0.0 {
        return Err(input(
            "transport: moment prefactor must be finite and positive",
        ));
    }
    let mut l0 = [[0.0_f64; 3]; 3];
    let mut l1 = [[0.0_f64; 3]; 3];
    let mut l2 = [[0.0_f64; 3]; 3];
    for &(v, delta, weight) in pairs {
        if v.iter().any(|x| !x.is_finite())
            || !delta.is_finite()
            || !weight.is_finite()
            || weight < 0.0
        {
            return Err(input(
                "transport: non-finite velocity/energy or negative thermal weight",
            ));
        }
        if weight == 0.0 {
            continue;
        }
        let w0 = weight;
        let w1 = weight * delta;
        let w2 = w1 * delta;
        for a in 0..3 {
            for b in a..3 {
                let vv = v[a] * v[b];
                l0[a][b] += w0 * vv;
                l1[a][b] += w1 * vv;
                l2[a][b] += w2 * vv;
            }
        }
    }
    for a in 0..3 {
        for b in a..3 {
            l0[a][b] *= prefactor;
            l1[a][b] *= prefactor;
            l2[a][b] *= prefactor;
            if a != b {
                l0[b][a] = l0[a][b];
                l1[b][a] = l1[a][b];
                l2[b][a] = l2[a][b];
            }
        }
    }
    Ok(OnsagerMomentsAu { l0, l1, l2 })
}

fn mat3_to_real_matrix(m: &[[f64; 3]; 3]) -> Result<RealMatrix, ResponseError> {
    let mut data = Vec::with_capacity(9);
    // Column-major order for `RealMatrix`.
    for col in 0..3 {
        for row in m {
            data.push(row[col]);
        }
    }
    RealMatrix::new(3, 3, data).map_err(numerical)
}

fn real_matrix_to_mat3(m: &RealMatrix) -> [[f64; 3]; 3] {
    std::array::from_fn(|r| std::array::from_fn(|c| m[(r, c)]))
}

/// Solve `L_0 X = L_1` via Cholesky factorization (never forming `L_0^-1`) and
/// assemble the Schur complement `K = L_2 - L_1 X`.
pub fn solve_onsager_moments(
    moments: OnsagerMomentsAu,
    singular_rcond: f64,
) -> Result<Result<OnsagerSolutionAu, SingularL0Info>, ResponseError> {
    if !singular_rcond.is_finite() || singular_rcond <= 0.0 || singular_rcond >= 1.0 {
        return Err(input(
            "transport: singular_rcond must lie strictly in (0, 1)",
        ));
    }
    for m in [&moments.l0, &moments.l1, &moments.l2] {
        if m.iter().flatten().any(|v| !v.is_finite()) {
            return Err(numerical("transport: non-finite Onsager moment"));
        }
    }
    let l0_mat = mat3_to_real_matrix(&moments.l0)?;
    let (evals, _) = symmetric_eigh(&l0_mat).map_err(numerical)?;
    let l0_min = evals[0];
    let l0_max = evals[2];
    if !l0_min.is_finite() || !l0_max.is_finite() || l0_max <= 0.0 {
        return Ok(Err(SingularL0Info {
            l0_min_eigenvalue_au: l0_min,
            l0_max_eigenvalue_au: l0_max,
            rcond: 0.0,
            required_rcond: singular_rcond,
            reason: "L_0 has no positive spectral weight (zero carrier density or velocity in thermal window)",
        }));
    }
    let rcond = l0_min / l0_max;
    if l0_min <= 0.0 || rcond <= singular_rcond {
        return Ok(Err(SingularL0Info {
            l0_min_eigenvalue_au: l0_min,
            l0_max_eigenvalue_au: l0_max,
            rcond,
            required_rcond: singular_rcond,
            reason: "L_0 is singular or ill-conditioned (rank-deficient conductivity tensor)",
        }));
    }
    let Some(chol) = real_cholesky(&l0_mat).map_err(numerical)? else {
        return Ok(Err(SingularL0Info {
            l0_min_eigenvalue_au: l0_min,
            l0_max_eigenvalue_au: l0_max,
            rcond,
            required_rcond: singular_rcond,
            reason: "Cholesky factorization of L_0 failed (not numerically positive definite)",
        }));
    };
    let mut x_mat = mat3_to_real_matrix(&moments.l1)?;
    chol.solve_in_place(&mut x_mat).map_err(numerical)?;
    let x_ha = real_matrix_to_mat3(&x_mat);

    // Relative residual ||L_0 X - L_1||_max / max(||L_1||_max, 1e-30).
    let l1_scale = moments
        .l1
        .iter()
        .flatten()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        .max(1e-30);
    let mut max_res = 0.0_f64;
    for (l0_row, l1_row) in moments.l0.iter().zip(moments.l1.iter()) {
        for (j, &l1_ij) in l1_row.iter().enumerate() {
            let prod: f64 = l0_row
                .iter()
                .zip(x_ha.iter())
                .map(|(&l0_ik, x_k)| l0_ik * x_k[j])
                .sum();
            max_res = max_res.max((prod - l1_ij).abs());
        }
    }
    let l0_solve_rel_residual = max_res / l1_scale;

    // Schur complement K = L_2 - L_1 X (exact order L_1 * X).
    let mut raw_k = [[0.0_f64; 3]; 3];
    for ((raw_row, l1_row), l2_row) in raw_k
        .iter_mut()
        .zip(moments.l1.iter())
        .zip(moments.l2.iter())
    {
        for (j, (raw_ij, &l2_ij)) in raw_row.iter_mut().zip(l2_row.iter()).enumerate() {
            let l1x: f64 = l1_row
                .iter()
                .zip(x_ha.iter())
                .map(|(&l1_ik, x_k)| l1_ik * x_k[j])
                .sum();
            *raw_ij = l2_ij - l1x;
        }
    }
    let mut schur_max_asymmetry_au = 0.0_f64;
    let mut schur_k_au = raw_k;
    for i in 0..3 {
        for j in (i + 1)..3 {
            schur_max_asymmetry_au = schur_max_asymmetry_au.max((raw_k[i][j] - raw_k[j][i]).abs());
            let avg = 0.5 * (raw_k[i][j] + raw_k[j][i]);
            schur_k_au[i][j] = avg;
            schur_k_au[j][i] = avg;
        }
    }

    let k_mat = mat3_to_real_matrix(&schur_k_au)?;
    let (k_evals, _) = symmetric_eigh(&k_mat).map_err(numerical)?;
    let schur_min_eigenvalue_au = k_evals[0];

    Ok(Ok(OnsagerSolutionAu {
        moments,
        x_ha,
        schur_k_au,
        l0_min_eigenvalue_au: l0_min,
        l0_max_eigenvalue_au: l0_max,
        l0_condition_number: l0_max / l0_min,
        l0_solve_rel_residual,
        schur_max_asymmetry_au,
        schur_min_eigenvalue_au,
    }))
}

/// Accumulate `K = T * kappa_e / tau` directly via the Lean-verified squared-sum
/// identity (`BaandiMath.Transport.schur_complement_quad_form`):
/// `K = prefactor * sum_i weight_i * (r_i outer r_i)` where
/// `r_i = delta_i * v_i - X^T * v_i`, reusing the existing solution `X` of
/// `L_0 X = L_1` without forming the cancellation-prone subtraction `L_2 - L_1 X`.
///
/// Returns `(schur_k_au, schur_max_asymmetry_au, schur_min_eigenvalue_au)` with
/// no eigenvalue clamping.
pub fn accumulate_schur_squared_sum_from_pairs(
    pairs: &[([f64; 3], f64, f64)],
    prefactor: f64,
    x_ha: &[[f64; 3]; 3],
) -> Result<([[f64; 3]; 3], f64, f64), ResponseError> {
    if !prefactor.is_finite() || prefactor <= 0.0 {
        return Err(input(
            "transport: Schur squared-sum prefactor must be finite and positive",
        ));
    }
    if x_ha.iter().flatten().any(|v| !v.is_finite()) {
        return Err(numerical("transport: non-finite X in Schur squared-sum"));
    }
    let mut raw_k = [[0.0_f64; 3]; 3];
    for &(v, delta, weight) in pairs {
        if v.iter().any(|x| !x.is_finite())
            || !delta.is_finite()
            || !weight.is_finite()
            || weight < 0.0
        {
            return Err(input(
                "transport: non-finite velocity/energy or negative thermal weight",
            ));
        }
        if weight == 0.0 {
            continue;
        }
        // r_a = delta * v_a - (X^T v)_a = delta * v_a - sum_k X[k][a] * v[k]
        let mut r = [0.0_f64; 3];
        for (a, ra) in r.iter_mut().enumerate() {
            let xtv = x_ha[0][a] * v[0] + x_ha[1][a] * v[1] + x_ha[2][a] * v[2];
            *ra = delta * v[a] - xtv;
        }
        for a in 0..3 {
            let wr_a = weight * r[a];
            for b in 0..3 {
                raw_k[a][b] += wr_a * r[b];
            }
        }
    }
    for row in &mut raw_k {
        for val in row {
            *val *= prefactor;
        }
    }
    let mut max_asym = 0.0_f64;
    let mut schur_k_au = raw_k;
    for i in 0..3 {
        for j in (i + 1)..3 {
            max_asym = max_asym.max((raw_k[i][j] - raw_k[j][i]).abs());
            let avg = 0.5 * (raw_k[i][j] + raw_k[j][i]);
            schur_k_au[i][j] = avg;
            schur_k_au[j][i] = avg;
        }
    }
    if schur_k_au.iter().flatten().any(|v| !v.is_finite()) {
        return Err(numerical("transport: non-finite Schur squared-sum tensor"));
    }
    let k_mat = mat3_to_real_matrix(&schur_k_au)?;
    let (k_evals, _) = symmetric_eigh(&k_mat).map_err(numerical)?;
    Ok((schur_k_au, max_asym, k_evals[0]))
}

/// Accumulate `L_0, L_1, L_2` from `(v, delta, weight)` pairs, solve `L_0 X = L_1`,
/// and accumulate `K = T * kappa_e / tau` via the squared-sum identity
/// `accumulate_schur_squared_sum_from_pairs` reusing `X`.
pub fn solve_onsager_from_pairs(
    pairs: &[([f64; 3], f64, f64)],
    prefactor: f64,
    singular_rcond: f64,
) -> Result<Result<OnsagerSolutionAu, SingularL0Info>, ResponseError> {
    let moments = accumulate_moments_from_pairs(pairs, prefactor)?;
    match solve_onsager_moments(moments, singular_rcond)? {
        Ok(mut sol) => {
            let (schur_k_au, schur_max_asymmetry_au, schur_min_eigenvalue_au) =
                accumulate_schur_squared_sum_from_pairs(pairs, prefactor, &sol.x_ha)?;
            sol.schur_k_au = schur_k_au;
            sol.schur_max_asymmetry_au = schur_max_asymmetry_au;
            sol.schur_min_eigenvalue_au = schur_min_eigenvalue_au;
            Ok(Ok(sol))
        }
        Err(singular) => Ok(Err(singular)),
    }
}

/// Shared point-level input validation and upper-band headroom guard for both
/// direct summation and periodic tricubic Hermite quadrature.
fn check_point_inputs_and_headroom(
    k_data: &[KBandVelocities],
    volume_bohr3: f64,
    mu_ha: f64,
    kbt_ha: f64,
    config: TransportPointConfig,
) -> Result<Result<f64, PointStatus>, ResponseError> {
    if k_data.is_empty() {
        return Err(input("transport: empty k-point data"));
    }
    if !volume_bohr3.is_finite() || volume_bohr3 <= 0.0 {
        return Err(input("transport: cell volume must be finite and positive"));
    }
    if !mu_ha.is_finite() || !kbt_ha.is_finite() || kbt_ha <= 0.0 {
        return Err(input(
            "transport: chemical potential must be finite and temperature k_B T > 0",
        ));
    }
    if !config.degeneracy_tolerance_ha.is_finite() || config.degeneracy_tolerance_ha < 0.0 {
        return Err(input(
            "transport: degeneracy_tolerance_ha must be finite and non-negative",
        ));
    }
    if !config.thermal_window_kt.is_finite() || config.thermal_window_kt <= 0.0 {
        return Err(input(
            "transport: thermal_window_kt must be finite and positive",
        ));
    }
    if !config.thermal_activity_rel_tol.is_finite() || config.thermal_activity_rel_tol <= 0.0 {
        return Err(input(
            "transport: thermal_activity_rel_tol must be finite and positive",
        ));
    }
    if !config.singular_rcond.is_finite()
        || config.singular_rcond <= 0.0
        || config.singular_rcond >= 1.0
    {
        return Err(input(
            "transport: singular_rcond must lie strictly in (0, 1)",
        ));
    }

    // Check band-window sufficiency above mu at every k point.
    let required_top_ha = mu_ha + config.thermal_window_kt * kbt_ha;
    let mut min_headroom_kt = f64::INFINITY;
    for (k_idx, kd) in k_data.iter().enumerate() {
        let Some(&top) = kd.eigenvalues_ha.last() else {
            return Err(input("transport: k point has zero bands"));
        };
        let headroom_kt = (top - mu_ha) / kbt_ha;
        min_headroom_kt = min_headroom_kt.min(headroom_kt);
        if top < required_top_ha {
            return Ok(Err(PointStatus::InsufficientBands(InsufficientBandsInfo {
                k_index: k_idx,
                k_fractional: kd.fractional,
                top_energy_ha: top,
                required_energy_ha: required_top_ha,
                headroom_kt,
                required_window_kt: config.thermal_window_kt,
            })));
        }
    }
    Ok(Ok(min_headroom_kt))
}

/// Check for transport-significant degeneracies or near-degeneracies on the
/// NSCF k-nodes relative to `reference_max_activity`.
fn check_nodal_degeneracy(
    k_data: &[KBandVelocities],
    mu_ha: f64,
    kbt_ha: f64,
    reference_max_activity: f64,
    config: TransportPointConfig,
) -> Option<PointStatus> {
    if reference_max_activity <= 0.0 {
        return None;
    }
    let mut worst: Option<DegenerateStateInfo> = None;
    for (k_idx, kd) in k_data.iter().enumerate() {
        for cluster in &kd.degenerate_clusters {
            let mut cluster_act = 0.0_f64;
            let mut min_dist_kt = f64::INFINITY;
            for &e in &kd.eigenvalues_ha[cluster.band_start..=cluster.band_end] {
                cluster_act = cluster_act.max(thermal_activity(e - mu_ha, kbt_ha));
                min_dist_kt = min_dist_kt.min(((e - mu_ha) / kbt_ha).abs());
            }
            let rel_act = cluster_act / reference_max_activity;
            if rel_act >= config.thermal_activity_rel_tol {
                let info = DegenerateStateInfo {
                    k_index: k_idx,
                    k_fractional: kd.fractional,
                    band_start: cluster.band_start,
                    band_end: cluster.band_end,
                    min_energy_ha: cluster.min_energy_ha,
                    max_energy_ha: cluster.max_energy_ha,
                    max_adjacent_gap_ha: cluster.max_adjacent_gap_ha,
                    degeneracy_tolerance_ha: config.degeneracy_tolerance_ha,
                    min_distance_from_mu_kt: min_dist_kt,
                    thermal_activity: cluster_act,
                    relative_thermal_activity: rel_act,
                    offdiag_velocity_norm_au: cluster.offdiag_velocity_norm_au,
                    diag_velocity_spread_au: cluster.diag_velocity_spread_au,
                };
                if worst.is_none_or(|w| info.thermal_activity > w.thermal_activity) {
                    worst = Some(info);
                }
            }
        }
    }
    worst.map(PointStatus::DegenerateStates)
}

fn max_nodal_thermal_activity(k_data: &[KBandVelocities], mu_ha: f64, kbt_ha: f64) -> f64 {
    let mut max_activity = 0.0_f64;
    for kd in k_data {
        for &e in &kd.eigenvalues_ha {
            max_activity = max_activity.max(thermal_activity(e - mu_ha, kbt_ha));
        }
    }
    max_activity
}

/// Evaluate CRTA Boltzmann transport moments and linear-system solution at one
/// `(mu_ha, kbt_ha)` point in Hartree atomic units.
///
/// Precondition: `k_data` comes from a validated uniform full-BZ mesh whose
/// weights sum to 1 (`validate_uniform_full_bz_mesh`), non-magnetic spin factor
/// `2.0 / volume_bohr3` is applied once.
pub fn evaluate_transport_point_au(
    k_data: &[KBandVelocities],
    volume_bohr3: f64,
    mu_ha: f64,
    kbt_ha: f64,
    config: TransportPointConfig,
) -> Result<PointStatus, ResponseError> {
    let min_headroom_kt =
        match check_point_inputs_and_headroom(k_data, volume_bohr3, mu_ha, kbt_ha, config)? {
            Ok(h) => h,
            Err(status) => return Ok(status),
        };

    // Direct quadrature evaluates only the NSCF nodes, so nodal max_activity
    // below DEEP_GAP_ACTIVITY_FLOOR certifies a deep band gap with zero
    // carriers on the direct mesh (reported as point-level SingularL0 rather
    // than a whole-run degeneracy abort).
    let max_activity = max_nodal_thermal_activity(k_data, mu_ha, kbt_ha);
    if max_activity < DEEP_GAP_ACTIVITY_FLOOR {
        return Ok(PointStatus::SingularL0(SingularL0Info {
            l0_min_eigenvalue_au: 0.0,
            l0_max_eigenvalue_au: 0.0,
            rcond: 0.0,
            required_rcond: config.singular_rcond,
            reason: "no thermally active carriers near mu (max thermal activity < 1e-30, deep inside band gap)",
        }));
    }
    if let Some(status) = check_nodal_degeneracy(k_data, mu_ha, kbt_ha, max_activity, config) {
        return Ok(status);
    }

    // 3. Accumulate L_0, L_1, L_2 with spin factor 2 applied exactly once,
    //    and integrate electron count N(mu, T) with compensated summation.
    let mut pairs = Vec::with_capacity(k_data.iter().map(|kd| kd.eigenvalues_ha.len()).sum());
    let (electron_count, _) = direct_electron_count_and_dn_dmu(k_data, mu_ha, kbt_ha)?;
    for kd in k_data {
        for (&e, &v) in kd.eigenvalues_ha.iter().zip(&kd.velocities_au) {
            let de = e - mu_ha;
            let w_therm = kd.weight * minus_df_de_au(de, kbt_ha);
            if w_therm > 0.0 {
                pairs.push((v, de, w_therm));
            }
        }
    }
    // 4. Accumulate moments, solve L_0 X = L_1, and accumulate K = T * kappa_e / tau
    //    via the Lean-verified squared-sum identity reusing X (no subtraction cancellation).
    match solve_onsager_from_pairs(&pairs, 2.0 / volume_bohr3, config.singular_rcond)? {
        Ok(solution) => Ok(PointStatus::Ok(TransportEvaluationAu {
            solution,
            electron_count,
            min_top_headroom_kt: min_headroom_kt,
        })),
        Err(singular) => Ok(PointStatus::SingularL0(singular)),
    }
}

/// Evaluate direct-mesh electron count `N(mu, T)` and derivative `dN/dmu`
/// using per-band Neumaier compensated summation to avoid `O(N_k)` drift.
pub fn direct_electron_count_and_dn_dmu(
    k_data: &[KBandVelocities],
    mu_ha: f64,
    kbt_ha: f64,
) -> Result<(f64, f64), ResponseError> {
    if k_data.is_empty() {
        return Err(input("transport direct: empty k-point data"));
    }
    if !mu_ha.is_finite() || !kbt_ha.is_finite() || kbt_ha <= 0.0 {
        return Err(input(
            "transport direct: chemical potential must be finite and k_B T > 0",
        ));
    }
    let bands = k_data[0].eigenvalues_ha.len();
    if bands == 0 || k_data.iter().any(|kd| kd.eigenvalues_ha.len() != bands) {
        return Err(input(
            "transport direct: inconsistent or empty band counts across k points",
        ));
    }
    let mut n_e = 0.0_f64;
    let mut dn_dmu = 0.0_f64;
    for b in 0..bands {
        let mut sum_f = 0.0_f64;
        let mut comp_f = 0.0_f64;
        let mut sum_df = 0.0_f64;
        let mut comp_df = 0.0_f64;
        for kd in k_data {
            let de = kd.eigenvalues_ha[b] - mu_ha;
            let tf = kd.weight * fermi_dirac(de, kbt_ha);
            let s_f = sum_f + tf;
            comp_f += if sum_f.abs() >= tf.abs() {
                (sum_f - s_f) + tf
            } else {
                (tf - s_f) + sum_f
            };
            sum_f = s_f;

            let tdf = kd.weight * minus_df_de_au(de, kbt_ha);
            let s_df = sum_df + tdf;
            comp_df += if sum_df.abs() >= tdf.abs() {
                (sum_df - s_df) + tdf
            } else {
                (tdf - s_df) + sum_df
            };
            sum_df = s_df;
        }
        n_e += 2.0 * (sum_f + comp_f);
        dn_dmu += 2.0 * (sum_df + comp_df);
    }
    Ok((n_e, dn_dmu))
}

fn solve_monotone_fermi_level_status<F>(
    e_min: f64,
    e_max: f64,
    target_electrons: f64,
    kbt_ha: f64,
    mut eval_n_dn: F,
) -> Result<FermiLevelStatus, ResponseError>
where
    F: FnMut(f64) -> Result<(f64, f64), ResponseError>,
{
    let mut lo = e_min - 40.0 * kbt_ha;
    let mut hi = e_max + 40.0 * kbt_ha;
    let mut step = 40.0 * kbt_ha;
    for _ in 0..16 {
        let (n_lo, _) = eval_n_dn(lo)?;
        if n_lo <= target_electrons {
            break;
        }
        lo -= step;
        step *= 2.0;
    }
    step = 40.0 * kbt_ha;
    for _ in 0..16 {
        let (n_hi, _) = eval_n_dn(hi)?;
        if n_hi >= target_electrons {
            break;
        }
        hi += step;
        step *= 2.0;
    }

    let tol_n = 1e-12 * target_electrons.max(1.0);
    let polish_tol = 1e-14 * target_electrons.max(1.0);
    let mut mu = 0.5 * (lo + hi);
    let mut best_n = target_electrons;
    let mut best_dn = 0.0_f64;
    for _ in 0..120 {
        let (n_cur, dn_dmu) = eval_n_dn(mu)?;
        best_n = n_cur;
        best_dn = dn_dmu;
        let err = n_cur - target_electrons;
        if err.abs() <= polish_tol || (hi - lo) <= 1e-14 * (1.0 + mu.abs()) {
            break;
        }
        if err < 0.0 {
            lo = mu;
        } else {
            hi = mu;
        }
        let mid = 0.5 * (lo + hi);
        let next = if dn_dmu > 1e-30 {
            let newton = mu - err / dn_dmu;
            if newton > lo && newton < hi {
                newton
            } else {
                mid
            }
        } else {
            mid
        };
        mu = next;
    }

    // Certify that mu is genuinely constrained rather than sitting on a flat
    // wide-gap f64 plateau where rounded N matches across a wide energy span.
    let probe_ha = FERMI_PLATEAU_PROBE_HALF_WIDTH_KT * kbt_ha;
    let (ne_at_minus_probe, _) = eval_n_dn(mu - probe_ha)?;
    let (ne_at_plus_probe, _) = eval_n_dn(mu + probe_ha)?;
    let left_separated = ne_at_minus_probe < target_electrons - tol_n;
    let right_separated = ne_at_plus_probe > target_electrons + tol_n;
    if !mu.is_finite() || !left_separated || !right_separated {
        return Ok(FermiLevelStatus::UnresolvedGapPlateau(
            UnresolvedFermiPlateauInfo {
                target_electrons,
                candidate_mu_ha: mu,
                ne_at_candidate: best_n,
                dn_dmu_at_candidate_ha: best_dn,
                probe_half_width_kt: FERMI_PLATEAU_PROBE_HALF_WIDTH_KT,
                ne_at_minus_probe,
                ne_at_plus_probe,
                electron_tol: tol_n,
            },
        ));
    }
    Ok(FermiLevelStatus::Resolved(mu))
}

/// Solve `N_direct(mu_0, T) = target_electrons` under direct NSCF-node
/// quadrature, returning `UnresolvedGapPlateau` instead of a spurious plateau
/// midpoint when `mu_0` is numerically underdetermined in `f64`.
pub fn solve_direct_fermi_level_status_ha(
    k_data: &[KBandVelocities],
    target_electrons: f64,
    kbt_ha: f64,
) -> Result<FermiLevelStatus, ResponseError> {
    if k_data.is_empty() {
        return Err(input("transport direct: empty k-point data"));
    }
    if !kbt_ha.is_finite() || kbt_ha <= 0.0 {
        return Err(input(
            "transport direct: temperature k_B T must be finite and positive",
        ));
    }
    let bands = k_data[0].eigenvalues_ha.len();
    let max_capacity = 2.0 * bands as f64;
    if !target_electrons.is_finite() || target_electrons <= 0.0 || target_electrons >= max_capacity
    {
        return Err(input(format!(
            "transport direct: target_electrons {target_electrons} must lie strictly in (0, {max_capacity})"
        )));
    }
    let mut e_min = f64::INFINITY;
    let mut e_max = f64::NEG_INFINITY;
    for kd in k_data {
        for &e in &kd.eigenvalues_ha {
            e_min = e_min.min(e);
            e_max = e_max.max(e);
        }
    }
    if !e_min.is_finite() || !e_max.is_finite() {
        return Err(numerical(
            "transport direct: non-finite nodal energy during Fermi root bracket",
        ));
    }
    solve_monotone_fermi_level_status(e_min, e_max, target_electrons, kbt_ha, |mu| {
        direct_electron_count_and_dn_dmu(k_data, mu, kbt_ha)
    })
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn hermite_basis(t: f64) -> [f64; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        2.0 * t3 - 3.0 * t2 + 1.0,
        -2.0 * t3 + 3.0 * t2,
        t3 - 2.0 * t2 + t,
        t3 - t2,
    ]
}

#[inline]
fn hermite_dbasis(t: f64) -> [f64; 4] {
    let t2 = t * t;
    [
        6.0 * t2 - 6.0 * t,
        -6.0 * t2 + 6.0 * t,
        3.0 * t2 - 4.0 * t + 1.0,
        3.0 * t2 - 2.0 * t,
    ]
}

/// Precomputed periodic 3D tricubic Hermite band/velocity grid built from exact
/// BAANDI NSCF eigenvalues `e_{nk}` and Hellmann-Feynman velocities
/// `v_{nk} = d e_{nk} / dk` on a uniform full-BZ k-mesh.
///
/// Exact for all quadratic and separable cubic band dispersions (including
/// quadratic band extrema such as parabolic conduction-band minima), strictly
/// local (`C^1`) without global Fourier ringing, and reusable across multiple
/// `(T, mu)` evaluations.
#[derive(Clone, Debug)]
pub struct TricubicHermiteGrid {
    k_mesh: [usize; 3],
    origin_frac: [f64; 3],
    bands: usize,
    /// `v_cart = M_grad_to_v * [df/du, df/dv, df/dw]`, stored column-wise
    /// (`m_cols[j] = (n_j / (2*pi)) * a_j`).
    m_cols: [[f64; 3]; 3],
    /// Nodal fields stored as `[band][((ix * ny + iy) * nz + iz)]`.
    e_val: Vec<Vec<f64>>,
    fx: Vec<Vec<f64>>,
    fy: Vec<Vec<f64>>,
    fz: Vec<Vec<f64>>,
    fxy: Vec<Vec<f64>>,
    fxz: Vec<Vec<f64>>,
    fyz: Vec<Vec<f64>>,
    fxyz: Vec<Vec<f64>>,
}

impl TricubicHermiteGrid {
    /// Build a periodic 3D tricubic Hermite grid from uniform full-BZ NSCF
    /// `k_data` (`nx * ny * nz` points) and direct lattice columns
    /// `lattice_columns_bohr = [a0, a1, a2]`.
    pub fn from_uniform_mesh(
        k_mesh: [usize; 3],
        lattice_columns_bohr: [[f64; 3]; 3],
        k_data: &[KBandVelocities],
    ) -> Result<Self, ResponseError> {
        let [nx, ny, nz] = k_mesh;
        if nx < 2 || ny < 2 || nz < 2 {
            return Err(input(format!(
                "transport tricubic_hermite: each k_mesh dimension must be >= 2 (got {k_mesh:?})"
            )));
        }
        let n_tot = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or_else(|| input("transport tricubic_hermite: k_mesh size overflow"))?;
        if k_data.len() != n_tot {
            return Err(input(format!(
                "transport tricubic_hermite: k_data length {} disagrees with k_mesh {:?} ({n_tot})",
                k_data.len(),
                k_mesh
            )));
        }
        let bands = k_data[0].eigenvalues_ha.len();
        if bands == 0 {
            return Err(input("transport tricubic_hermite: zero bands in k_data"));
        }
        if k_data
            .iter()
            .any(|kd| kd.eigenvalues_ha.len() != bands || kd.velocities_au.len() != bands)
        {
            return Err(input(
                "transport tricubic_hermite: inconsistent band counts across k points",
            ));
        }

        // Reciprocal lattice columns b_j satisfying b_j . a_k = 2*pi*delta_jk.
        let [a0, a1, a2] = lattice_columns_bohr;
        if lattice_columns_bohr
            .iter()
            .flatten()
            .any(|v| !v.is_finite())
        {
            return Err(input(
                "transport tricubic_hermite: non-finite lattice columns",
            ));
        }
        let c12 = cross3(a1, a2);
        let det = dot3(a0, c12);
        if !det.is_finite() || det.abs() < 1e-12 {
            return Err(input(
                "transport tricubic_hermite: singular direct lattice matrix",
            ));
        }
        let scale = (2.0 * std::f64::consts::PI) / det;
        let b_cols = [
            [c12[0] * scale, c12[1] * scale, c12[2] * scale],
            {
                let c = cross3(a2, a0);
                [c[0] * scale, c[1] * scale, c[2] * scale]
            },
            {
                let c = cross3(a0, a1);
                [c[0] * scale, c[1] * scale, c[2] * scale]
            },
        ];
        let inv_2pi = 1.0 / (2.0 * std::f64::consts::PI);
        let m_cols = [
            [
                a0[0] * (nx as f64) * inv_2pi,
                a0[1] * (nx as f64) * inv_2pi,
                a0[2] * (nx as f64) * inv_2pi,
            ],
            [
                a1[0] * (ny as f64) * inv_2pi,
                a1[1] * (ny as f64) * inv_2pi,
                a1[2] * (ny as f64) * inv_2pi,
            ],
            [
                a2[0] * (nz as f64) * inv_2pi,
                a2[1] * (nz as f64) * inv_2pi,
                a2[2] * (nz as f64) * inv_2pi,
            ],
        ];

        // Detect uniform grid origin along each fractional axis so both Gamma-centered
        // and shifted Monkhorst-Pack meshes map cleanly onto 0..n_a.
        let mut origin_frac = [f64::INFINITY; 3];
        for kd in k_data {
            for (orig, &frac) in origin_frac.iter_mut().zip(&kd.fractional) {
                *orig = orig.min(wrap_unit(frac));
            }
        }

        let mut filled = vec![false; n_tot];
        let mut e_val = vec![vec![0.0_f64; n_tot]; bands];
        let mut fx = vec![vec![0.0_f64; n_tot]; bands];
        let mut fy = vec![vec![0.0_f64; n_tot]; bands];
        let mut fz = vec![vec![0.0_f64; n_tot]; bands];

        for kd in k_data {
            let mut idx = [0usize; 3];
            for a in 0..3 {
                let n_f = k_mesh[a] as f64;
                let u = wrap_unit(kd.fractional[a] - origin_frac[a]) * n_f;
                let rounded = u.round();
                if (u - rounded).abs() > 1e-6 {
                    return Err(input(format!(
                        "transport tricubic_hermite: k point {:?} does not lie on uniform mesh {:?} (origin {:?})",
                        kd.fractional, k_mesh, origin_frac
                    )));
                }
                idx[a] = (rounded as isize).rem_euclid(k_mesh[a] as isize) as usize;
            }
            let flat = (idx[0] * ny + idx[1]) * nz + idx[2];
            if filled[flat] {
                return Err(input(format!(
                    "transport tricubic_hermite: duplicate k-mesh cell {idx:?}"
                )));
            }
            filled[flat] = true;
            for b in 0..bands {
                let e = kd.eigenvalues_ha[b];
                let v = kd.velocities_au[b];
                if !e.is_finite() || v.iter().any(|x| !x.is_finite()) {
                    return Err(input(
                        "transport tricubic_hermite: non-finite eigenvalue or velocity",
                    ));
                }
                if b > 0 && e < kd.eigenvalues_ha[b - 1] {
                    return Err(input(format!(
                        "transport tricubic_hermite: nodal eigenvalues must be in ascending order at k={idx:?} (band {b}: {} < band {}: {})",
                        e,
                        b - 1,
                        kd.eigenvalues_ha[b - 1]
                    )));
                }
                e_val[b][flat] = e;
                fx[b][flat] = dot3(b_cols[0], v) / (nx as f64);
                fy[b][flat] = dot3(b_cols[1], v) / (ny as f64);
                fz[b][flat] = dot3(b_cols[2], v) / (nz as f64);
            }
        }
        if filled.iter().any(|&ok| !ok) {
            return Err(input(
                "transport tricubic_hermite: incomplete uniform full-BZ k-mesh",
            ));
        }

        // Symmetric periodic centered finite differences for mixed nodal derivatives.
        let idx_of = |ix: usize, iy: usize, iz: usize| (ix * ny + iy) * nz + iz;
        let mut fxy = vec![vec![0.0_f64; n_tot]; bands];
        let mut fxz = vec![vec![0.0_f64; n_tot]; bands];
        let mut fyz = vec![vec![0.0_f64; n_tot]; bands];
        let mut fxyz = vec![vec![0.0_f64; n_tot]; bands];

        for b in 0..bands {
            for ix in 0..nx {
                let ixp = (ix + 1) % nx;
                let ixm = (ix + nx - 1) % nx;
                for iy in 0..ny {
                    let iyp = (iy + 1) % ny;
                    let iym = (iy + ny - 1) % ny;
                    for iz in 0..nz {
                        let izp = (iz + 1) % nz;
                        let izm = (iz + nz - 1) % nz;
                        let flat = idx_of(ix, iy, iz);
                        fxy[b][flat] = 0.25
                            * ((fx[b][idx_of(ix, iyp, iz)] - fx[b][idx_of(ix, iym, iz)])
                                + (fy[b][idx_of(ixp, iy, iz)] - fy[b][idx_of(ixm, iy, iz)]));
                        fxz[b][flat] = 0.25
                            * ((fx[b][idx_of(ix, iy, izp)] - fx[b][idx_of(ix, iy, izm)])
                                + (fz[b][idx_of(ixp, iy, iz)] - fz[b][idx_of(ixm, iy, iz)]));
                        fyz[b][flat] = 0.25
                            * ((fy[b][idx_of(ix, iy, izp)] - fy[b][idx_of(ix, iy, izm)])
                                + (fz[b][idx_of(ix, iyp, iz)] - fz[b][idx_of(ix, iym, iz)]));
                    }
                }
            }
            for ix in 0..nx {
                let ixp = (ix + 1) % nx;
                let ixm = (ix + nx - 1) % nx;
                for iy in 0..ny {
                    let iyp = (iy + 1) % ny;
                    let iym = (iy + ny - 1) % ny;
                    for iz in 0..nz {
                        let izp = (iz + 1) % nz;
                        let izm = (iz + nz - 1) % nz;
                        let flat = idx_of(ix, iy, iz);
                        fxyz[b][flat] = (1.0 / 6.0)
                            * ((fxy[b][idx_of(ix, iy, izp)] - fxy[b][idx_of(ix, iy, izm)])
                                + (fxz[b][idx_of(ix, iyp, iz)] - fxz[b][idx_of(ix, iym, iz)])
                                + (fyz[b][idx_of(ixp, iy, iz)] - fyz[b][idx_of(ixm, iy, iz)]));
                    }
                }
            }
        }

        Ok(Self {
            k_mesh,
            origin_frac,
            bands,
            m_cols,
            e_val,
            fx,
            fy,
            fz,
            fxy,
            fxz,
            fyz,
            fxyz,
        })
    }

    #[inline]
    fn cell_corner_tensor(
        &self,
        band: usize,
        ix: usize,
        iy: usize,
        iz: usize,
    ) -> [[[f64; 4]; 4]; 4] {
        let [nx, ny, nz] = self.k_mesh;
        let xs = [ix, (ix + 1) % nx];
        let ys = [iy, (iy + 1) % ny];
        let zs = [iz, (iz + 1) % nz];
        let mut c = [[[0.0_f64; 4]; 4]; 4];
        let e_b = &self.e_val[band];
        let fx_b = &self.fx[band];
        let fy_b = &self.fy[band];
        let fz_b = &self.fz[band];
        let fxy_b = &self.fxy[band];
        let fxz_b = &self.fxz[band];
        let fyz_b = &self.fyz[band];
        let fxyz_b = &self.fxyz[band];
        for dx in 0..2 {
            let x_off = xs[dx] * ny;
            for dy in 0..2 {
                let xy_off = (x_off + ys[dy]) * nz;
                for dz in 0..2 {
                    let flat = xy_off + zs[dz];
                    c[dx][dy][dz] = e_b[flat];
                    c[dx + 2][dy][dz] = fx_b[flat];
                    c[dx][dy + 2][dz] = fy_b[flat];
                    c[dx][dy][dz + 2] = fz_b[flat];
                    c[dx + 2][dy + 2][dz] = fxy_b[flat];
                    c[dx + 2][dy][dz + 2] = fxz_b[flat];
                    c[dx][dy + 2][dz + 2] = fyz_b[flat];
                    c[dx + 2][dy + 2][dz + 2] = fxyz_b[flat];
                }
            }
        }
        c
    }

    #[inline]
    fn grad_to_velocity(&self, du: f64, dv: f64, dw: f64) -> [f64; 3] {
        [
            self.m_cols[0][0] * du + self.m_cols[1][0] * dv + self.m_cols[2][0] * dw,
            self.m_cols[0][1] * du + self.m_cols[1][1] * dv + self.m_cols[2][1] * dw,
            self.m_cols[0][2] * du + self.m_cols[1][2] * dv + self.m_cols[2][2] * dw,
        ]
    }

    /// Evaluate interpolated `(energy_ha, velocity_au)` for one band at an
    /// arbitrary fractional k-point (useful for held-out `(e, v)` validation).
    pub fn eval_at_fractional(
        &self,
        fractional: [f64; 3],
        band: usize,
    ) -> Result<(f64, [f64; 3]), ResponseError> {
        if band >= self.bands {
            return Err(input(format!(
                "transport tricubic_hermite: band index {band} out of range (bands={})",
                self.bands
            )));
        }
        if fractional.iter().any(|v| !v.is_finite()) {
            return Err(input(
                "transport tricubic_hermite: non-finite fractional k coordinate",
            ));
        }
        let mut cell = [0usize; 3];
        let mut t = [0.0_f64; 3];
        for a in 0..3 {
            let u = wrap_unit(fractional[a] - self.origin_frac[a]) * (self.k_mesh[a] as f64);
            let fl = u.floor();
            cell[a] = (fl as usize) % self.k_mesh[a];
            t[a] = u - fl;
        }
        let c = self.cell_corner_tensor(band, cell[0], cell[1], cell[2]);
        let hx = hermite_basis(t[0]);
        let dhx = hermite_dbasis(t[0]);
        let hy = hermite_basis(t[1]);
        let dhy = hermite_dbasis(t[1]);
        let hz = hermite_basis(t[2]);
        let dhz = hermite_dbasis(t[2]);

        let mut e = 0.0_f64;
        let mut du = 0.0_f64;
        let mut dv = 0.0_f64;
        let mut dw = 0.0_f64;
        for i in 0..4 {
            let mut yz_e = 0.0_f64;
            let mut yz_dv = 0.0_f64;
            let mut yz_dw = 0.0_f64;
            for j in 0..4 {
                let mut z_e = 0.0_f64;
                let mut z_dw = 0.0_f64;
                for k in 0..4 {
                    let cij = c[i][j][k];
                    z_e += cij * hz[k];
                    z_dw += cij * dhz[k];
                }
                yz_e += z_e * hy[j];
                yz_dv += z_e * dhy[j];
                yz_dw += z_dw * hy[j];
            }
            e += yz_e * hx[i];
            du += yz_e * dhx[i];
            dv += yz_dv * hx[i];
            dw += yz_dw * hx[i];
        }
        Ok((e, self.grad_to_velocity(du, dv, dw)))
    }

    /// Evaluate unpruned Hermite sub-grid electron count `N(mu, T)` and its
    /// exact derivative `dN/dmu = 2 * sum w_sub * (-df/de) >= 0` in O(1) memory.
    pub fn electron_count_and_dn_dmu(
        &self,
        mu_ha: f64,
        kbt_ha: f64,
        subdivisions: usize,
    ) -> Result<(f64, f64), ResponseError> {
        if subdivisions == 0 {
            return Err(input(
                "transport tricubic_hermite: subdivisions must be >= 1",
            ));
        }
        if !mu_ha.is_finite() || !kbt_ha.is_finite() || kbt_ha <= 0.0 {
            return Err(input(
                "transport tricubic_hermite: chemical potential must be finite and k_B T > 0",
            ));
        }
        let [nx, ny, nz] = self.k_mesh;
        let sub_f = subdivisions as f64;
        let total_subpts = (nx * ny * nz) as f64 * (sub_f * sub_f * sub_f);
        let h_tab: Vec<[f64; 4]> = (0..subdivisions)
            .map(|m| hermite_basis((m as f64 + 0.5) / sub_f))
            .collect();
        let mut tz = vec![[[0.0_f64; 4]; 4]; subdivisions];
        let mut n_e = 0.0_f64;
        let mut dn_dmu = 0.0_f64;

        for b in 0..self.bands {
            // Hierarchical cell -> band accumulation avoids O(N_sub) floating-point
            // drift on filled bands (e.g. 1e-8 drift over 191M points on MgO 24^3 sub=12).
            let mut band_f = 0.0_f64;
            let mut band_df = 0.0_f64;
            for ix in 0..nx {
                for iy in 0..ny {
                    for iz in 0..nz {
                        let c = self.cell_corner_tensor(b, ix, iy, iz);
                        for (s, hz) in h_tab.iter().enumerate() {
                            for i in 0..4 {
                                for j in 0..4 {
                                    let row = c[i][j];
                                    tz[s][i][j] = row[0] * hz[0]
                                        + row[1] * hz[1]
                                        + row[2] * hz[2]
                                        + row[3] * hz[3];
                                }
                            }
                        }
                        let mut cell_f = 0.0_f64;
                        let mut cell_df = 0.0_f64;
                        for tzs in &tz {
                            for hy in &h_tab {
                                let mut yz_e = [0.0_f64; 4];
                                for i in 0..4 {
                                    let r_e = tzs[i];
                                    yz_e[i] = r_e[0] * hy[0]
                                        + r_e[1] * hy[1]
                                        + r_e[2] * hy[2]
                                        + r_e[3] * hy[3];
                                }
                                for hx in &h_tab {
                                    let e_sub = yz_e[0] * hx[0]
                                        + yz_e[1] * hx[1]
                                        + yz_e[2] * hx[2]
                                        + yz_e[3] * hx[3];
                                    let de = e_sub - mu_ha;
                                    cell_f += fermi_dirac(de, kbt_ha);
                                    cell_df += minus_df_de_au(de, kbt_ha);
                                }
                            }
                        }
                        band_f += cell_f;
                        band_df += cell_df;
                    }
                }
            }
            n_e += 2.0 * (band_f / total_subpts);
            dn_dmu += 2.0 * (band_df / total_subpts);
        }
        Ok((n_e, dn_dmu))
    }

    /// Solve for the intrinsic chemical potential `mu_0(T)` (Ha) satisfying
    /// exact charge neutrality `N_hermite(mu_0, T) = target_electrons` under
    /// the unpruned periodic tricubic Hermite quadrature, returning a
    /// structured `UnresolvedGapPlateau` status when `mu_0` is numerically
    /// underdetermined on a wide-gap `f64` plateau.
    pub fn solve_fermi_level_status_ha(
        &self,
        target_electrons: f64,
        kbt_ha: f64,
        subdivisions: usize,
    ) -> Result<FermiLevelStatus, ResponseError> {
        if subdivisions == 0 {
            return Err(input(
                "transport tricubic_hermite: subdivisions must be >= 1",
            ));
        }
        if !kbt_ha.is_finite() || kbt_ha <= 0.0 {
            return Err(input(
                "transport tricubic_hermite: temperature k_B T must be finite and positive",
            ));
        }
        let max_capacity = 2.0 * self.bands as f64;
        if !target_electrons.is_finite()
            || target_electrons <= 0.0
            || target_electrons >= max_capacity
        {
            return Err(input(format!(
                "transport tricubic_hermite: target_electrons {target_electrons} must lie strictly in (0, {max_capacity})"
            )));
        }

        // Scan unpruned sub-grid min/max energy so the bracket is guaranteed
        // even when derivative overshoot extends outside nodal energies.
        let [nx, ny, nz] = self.k_mesh;
        let sub_f = subdivisions as f64;
        let h_tab: Vec<[f64; 4]> = (0..subdivisions)
            .map(|m| hermite_basis((m as f64 + 0.5) / sub_f))
            .collect();
        let mut tz = vec![[[0.0_f64; 4]; 4]; subdivisions];
        let mut e_min = f64::INFINITY;
        let mut e_max = f64::NEG_INFINITY;
        for b in 0..self.bands {
            for ix in 0..nx {
                for iy in 0..ny {
                    for iz in 0..nz {
                        let c = self.cell_corner_tensor(b, ix, iy, iz);
                        for (s, hz) in h_tab.iter().enumerate() {
                            for i in 0..4 {
                                for j in 0..4 {
                                    let row = c[i][j];
                                    tz[s][i][j] = row[0] * hz[0]
                                        + row[1] * hz[1]
                                        + row[2] * hz[2]
                                        + row[3] * hz[3];
                                }
                            }
                        }
                        for tzs in &tz {
                            for hy in &h_tab {
                                let mut yz_e = [0.0_f64; 4];
                                for i in 0..4 {
                                    let r_e = tzs[i];
                                    yz_e[i] = r_e[0] * hy[0]
                                        + r_e[1] * hy[1]
                                        + r_e[2] * hy[2]
                                        + r_e[3] * hy[3];
                                }
                                for hx in &h_tab {
                                    let e_sub = yz_e[0] * hx[0]
                                        + yz_e[1] * hx[1]
                                        + yz_e[2] * hx[2]
                                        + yz_e[3] * hx[3];
                                    e_min = e_min.min(e_sub);
                                    e_max = e_max.max(e_sub);
                                }
                            }
                        }
                    }
                }
            }
        }
        if !e_min.is_finite() || !e_max.is_finite() {
            return Err(numerical(
                "transport tricubic_hermite: non-finite interpolated energy during Fermi root bracket",
            ));
        }

        solve_monotone_fermi_level_status(e_min, e_max, target_electrons, kbt_ha, |mu| {
            self.electron_count_and_dn_dmu(mu, kbt_ha, subdivisions)
        })
    }

    /// Solve for a uniquely resolved intrinsic chemical potential `mu_0(T)` (Ha)
    /// under unpruned periodic tricubic Hermite quadrature. Refuses unresolved
    /// wide-gap plateaus with explicit `mu_reference = "vbm"` or `"absolute"`
    /// guidance instead of returning an arbitrary plateau point.
    pub fn solve_fermi_level_ha(
        &self,
        target_electrons: f64,
        kbt_ha: f64,
        subdivisions: usize,
    ) -> Result<f64, ResponseError> {
        match self.solve_fermi_level_status_ha(target_electrons, kbt_ha, subdivisions)? {
            FermiLevelStatus::Resolved(mu) => Ok(mu),
            FermiLevelStatus::UnresolvedGapPlateau(info) => {
                Err(numerical(info.format_guidance("tricubic_hermite")))
            }
        }
    }
}

/// IEEE-754 binary64 unit roundoff `u = 2^-53`.
const UNIT_ROUNDOFF: f64 = 0.5 * f64::EPSILON;

type CornerTensor3 = [[[f64; 4]; 4]; 4];
type Bernstein3 = [[[f64; 4]; 4]; 4];

#[inline]
fn wrap_unit_exact(x: f64) -> f64 {
    let y = x - x.floor();
    if y >= 1.0 || y == 0.0 { 0.0 } else { y }
}

/// Conservative certified lower bound on `thermal_activity(e - mu_ha, kbt_ha)`
/// given a computed energy `e_hat` with certified error bound `|e - e_hat| <= err_e`.
///
/// Uses the strict quasiconcavity of `A(a) = (1 + a^2) * 4 * e^{-a} / (1 + e^{-a})^2`
/// on `[0, inf)` (rises from `1` at `a = 0` to a single peak near `a* ~= 2.185`,
/// then strictly decreases): its exact minimum over any closed `[a_lo, a_hi]`
/// is `min(A(a_lo), A(a_hi))`.
fn thermal_activity_lower_bound(e_hat: f64, err_e: f64, mu_ha: f64, kbt_ha: f64) -> f64 {
    if !e_hat.is_finite()
        || !err_e.is_finite()
        || err_e < 0.0
        || !mu_ha.is_finite()
        || !kbt_ha.is_finite()
        || kbt_ha <= 0.0
    {
        return 0.0;
    }
    let raw_de = (e_hat - mu_ha).abs();
    let sub_err = 2.0 * UNIT_ROUNDOFF * (e_hat.abs() + mu_ha.abs()) + f64::MIN_POSITIVE;
    let de_lo = (raw_de - err_e - sub_err).max(0.0);
    let de_hi = raw_de + err_e + sub_err;
    let a_lo = ((de_lo / kbt_ha) * (1.0 - 8.0 * UNIT_ROUNDOFF) - f64::MIN_POSITIVE).max(0.0);
    let a_hi = (de_hi / kbt_ha) * (1.0 + 8.0 * UNIT_ROUNDOFF) + f64::MIN_POSITIVE;
    if !a_lo.is_finite() || !a_hi.is_finite() || a_hi > 700.0 {
        return 0.0;
    }
    let eval_a = |a: f64| -> f64 {
        let t = (-a).exp();
        let d = 1.0 + t;
        (1.0 + a * a) * (4.0 * t / (d * d))
    };
    let min_val = eval_a(a_lo).min(eval_a(a_hi));
    if !min_val.is_finite() {
        return 0.0;
    }
    (min_val * (1.0 - 16.0 * UNIT_ROUNDOFF) - f64::MIN_POSITIVE).max(0.0)
}

/// Conservative certified upper bound on `sup_{e in [b_min - err, b_max + err]} A((e - mu)/kBT)`
/// via the globally monotone non-increasing envelope `E(s) = 4 (1 + s^2) e^{-s}`
/// (`E'(s) = -4 (s - 1)^2 e^{-s} <= 0` for all `s >= 0`, and `A(a) <= E(a)` for all `a >= 0`).
///
/// Snaps to `0.0` only for `s_lo > 701.0` so `fl(|e - mu|/kBT) > 700.0` is
/// strictly guaranteed without relying on rounding near the `700.0` cutoff.
fn thermal_activity_upper_bound(
    b_min: f64,
    b_max: f64,
    err: f64,
    mu_ha: f64,
    kbt_ha: f64,
) -> Result<f64, ResponseError> {
    if !b_min.is_finite()
        || !b_max.is_finite()
        || !err.is_finite()
        || err < 0.0
        || !mu_ha.is_finite()
        || !kbt_ha.is_finite()
        || kbt_ha <= 0.0
    {
        return Err(numerical(
            "transport tricubic_hermite: non-finite input to thermal activity enclosure",
        ));
    }
    let lo_pad = 2.0 * UNIT_ROUNDOFF * (b_min.abs() + err) + f64::MIN_POSITIVE;
    let hi_pad = 2.0 * UNIT_ROUNDOFF * (b_max.abs() + err) + f64::MIN_POSITIVE;
    let lo = (b_min - err) - lo_pad;
    let hi = (b_max + err) + hi_pad;
    if !lo.is_finite() || !hi.is_finite() {
        return Err(numerical(
            "transport tricubic_hermite: non-finite energy interval in thermal activity enclosure",
        ));
    }
    let dist_ha = if mu_ha < lo {
        let raw = lo - mu_ha;
        let round_err = 2.0 * UNIT_ROUNDOFF * (lo.abs() + mu_ha.abs()) + f64::MIN_POSITIVE;
        (raw - round_err).max(0.0)
    } else if mu_ha > hi {
        let raw = mu_ha - hi;
        let round_err = 2.0 * UNIT_ROUNDOFF * (hi.abs() + mu_ha.abs()) + f64::MIN_POSITIVE;
        (raw - round_err).max(0.0)
    } else {
        0.0
    };
    let s_lo = ((dist_ha / kbt_ha) * (1.0 - 4.0 * UNIT_ROUNDOFF) - f64::MIN_POSITIVE).max(0.0);
    if !s_lo.is_finite() {
        return Err(numerical(
            "transport tricubic_hermite: non-finite scaled distance in thermal activity enclosure",
        ));
    }
    if s_lo > 701.0 {
        return Ok(0.0);
    }
    let env = 4.0 * (1.0 + s_lo * s_lo) * (-s_lo).exp();
    let ub = env * (1.0 + 16.0 * UNIT_ROUNDOFF) + f64::MIN_POSITIVE;
    if !ub.is_finite() {
        return Err(numerical(
            "transport tricubic_hermite: non-finite thermal activity upper bound",
        ));
    }
    Ok(ub)
}

#[inline]
fn hermite_to_bernstein_1d(h: [f64; 4]) -> [f64; 4] {
    [h[0], h[0] + h[2] / 3.0, h[1] - h[3] / 3.0, h[1]]
}

#[inline]
fn tensor_max_abs(t: &CornerTensor3) -> Result<f64, ResponseError> {
    let mut max_abs = 0.0_f64;
    for plane in t {
        for row in plane {
            for &v in row {
                if !v.is_finite() {
                    return Err(numerical(
                        "transport tricubic_hermite: non-finite corner tensor entry",
                    ));
                }
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
        }
    }
    Ok(max_abs)
}

fn hermite_to_bernstein_3d(c: &CornerTensor3) -> Result<(Bernstein3, f64, f64), ResponseError> {
    let max_c = tensor_max_abs(c)?;
    let mut tmp_z = [[[0.0_f64; 4]; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            tmp_z[i][j] = hermite_to_bernstein_1d(c[i][j]);
        }
    }
    let mut tmp_yz = [[[0.0_f64; 4]; 4]; 4];
    for i in 0..4 {
        for k in 0..4 {
            let col = hermite_to_bernstein_1d([
                tmp_z[i][0][k],
                tmp_z[i][1][k],
                tmp_z[i][2][k],
                tmp_z[i][3][k],
            ]);
            for j in 0..4 {
                tmp_yz[i][j][k] = col[j];
            }
        }
    }
    let mut b = [[[0.0_f64; 4]; 4]; 4];
    for j in 0..4 {
        for k in 0..4 {
            let col = hermite_to_bernstein_1d([
                tmp_yz[0][j][k],
                tmp_yz[1][j][k],
                tmp_yz[2][j][k],
                tmp_yz[3][j][k],
            ]);
            for i in 0..4 {
                if !col[i].is_finite() {
                    return Err(numerical(
                        "transport tricubic_hermite: non-finite Bernstein control point",
                    ));
                }
                b[i][j][k] = col[i];
            }
        }
    }
    let err = 32.0 * UNIT_ROUNDOFF * max_c + f64::MIN_POSITIVE;
    if !err.is_finite() {
        return Err(numerical(
            "transport tricubic_hermite: non-finite Bernstein conversion error bound",
        ));
    }
    Ok((b, err, max_c))
}

fn gap_bernstein_3d(
    c_lo: &CornerTensor3,
    c_hi: &CornerTensor3,
    max_c_lo: f64,
    max_c_hi: f64,
) -> Result<(CornerTensor3, Bernstein3, f64), ResponseError> {
    let mut c_gap = [[[0.0_f64; 4]; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            for k in 0..4 {
                let d = c_hi[i][j][k] - c_lo[i][j][k];
                if !d.is_finite() {
                    return Err(numerical(
                        "transport tricubic_hermite: non-finite gap corner tensor entry",
                    ));
                }
                c_gap[i][j][k] = d;
            }
        }
    }
    let (d_gap, _, _) = hermite_to_bernstein_3d(&c_gap)?;
    // Conservatively bound conversion rounding AND full band energy-difference cancellation.
    let err_gap = 64.0 * UNIT_ROUNDOFF * (max_c_lo + max_c_hi) + f64::MIN_POSITIVE;
    if !err_gap.is_finite() {
        return Err(numerical(
            "transport tricubic_hermite: non-finite gap error bound",
        ));
    }
    Ok((c_gap, d_gap, err_gap))
}

#[inline]
fn bernstein_min_max_abs(b: &Bernstein3) -> Result<(f64, f64, f64), ResponseError> {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut max_abs = 0.0_f64;
    for plane in b {
        for row in plane {
            for &v in row {
                if !v.is_finite() {
                    return Err(numerical(
                        "transport tricubic_hermite: non-finite Bernstein control value",
                    ));
                }
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
        }
    }
    Ok((lo, hi, max_abs))
}

#[inline]
fn de_casteljau_mid_1d(p: [f64; 4]) -> ([f64; 4], [f64; 4]) {
    // Use `0.5 * a + 0.5 * b` to prevent intermediate overflow on extreme scales.
    let m01 = 0.5 * p[0] + 0.5 * p[1];
    let m12 = 0.5 * p[1] + 0.5 * p[2];
    let m23 = 0.5 * p[2] + 0.5 * p[3];
    let m012 = 0.5 * m01 + 0.5 * m12;
    let m123 = 0.5 * m12 + 0.5 * m23;
    let mid = 0.5 * m012 + 0.5 * m123;
    ([p[0], m01, m012, mid], [mid, m123, m23, p[3]])
}

fn bernstein_split_axis(b: &Bernstein3, axis: usize) -> (Bernstein3, Bernstein3) {
    let mut left = [[[0.0_f64; 4]; 4]; 4];
    let mut right = [[[0.0_f64; 4]; 4]; 4];
    match axis {
        0 => {
            for j in 0..4 {
                for k in 0..4 {
                    let (l, r) =
                        de_casteljau_mid_1d([b[0][j][k], b[1][j][k], b[2][j][k], b[3][j][k]]);
                    for i in 0..4 {
                        left[i][j][k] = l[i];
                        right[i][j][k] = r[i];
                    }
                }
            }
        }
        1 => {
            for i in 0..4 {
                for k in 0..4 {
                    let (l, r) =
                        de_casteljau_mid_1d([b[i][0][k], b[i][1][k], b[i][2][k], b[i][3][k]]);
                    for j in 0..4 {
                        left[i][j][k] = l[j];
                        right[i][j][k] = r[j];
                    }
                }
            }
        }
        _ => {
            for i in 0..4 {
                for j in 0..4 {
                    let (l, r) = de_casteljau_mid_1d(b[i][j]);
                    left[i][j] = l;
                    right[i][j] = r;
                }
            }
        }
    }
    (left, right)
}

fn bernstein_axis_variations(b: &Bernstein3) -> [f64; 3] {
    let mut v0 = 0.0_f64;
    let mut v1 = 0.0_f64;
    let mut v2 = 0.0_f64;
    for i in 0..4 {
        for j in 0..4 {
            for k in 0..4 {
                if i < 3 {
                    v0 = v0.max((b[i + 1][j][k] - b[i][j][k]).abs());
                }
                if j < 3 {
                    v1 = v1.max((b[i][j + 1][k] - b[i][j][k]).abs());
                }
                if k < 3 {
                    v2 = v2.max((b[i][j][k + 1] - b[i][j][k]).abs());
                }
            }
        }
    }
    [v0, v1, v2]
}

fn eval_cell_local_energy(c: &CornerTensor3, t: [f64; 3]) -> f64 {
    let hx = hermite_basis(t[0]);
    let hy = hermite_basis(t[1]);
    let hz = hermite_basis(t[2]);
    let mut e = 0.0_f64;
    for i in 0..4 {
        let mut yz = 0.0_f64;
        for j in 0..4 {
            let r = c[i][j];
            let z = r[0] * hz[0] + r[1] * hz[1] + r[2] * hz[2] + r[3] * hz[3];
            yz += z * hy[j];
        }
        e += yz * hx[i];
    }
    e
}

fn max_nodal_thermal_activity_lower_bound(
    k_data: &[KBandVelocities],
    mu_ha: f64,
    kbt_ha: f64,
) -> f64 {
    let mut best = 0.0_f64;
    for kd in k_data {
        for &e in &kd.eigenvalues_ha {
            let raw = thermal_activity(e - mu_ha, kbt_ha);
            if raw > best {
                best = best.max(thermal_activity_lower_bound(e, 0.0, mu_ha, kbt_ha));
            }
        }
    }
    best
}

struct CertBox {
    b_lo: Bernstein3,
    b_hi: Bernstein3,
    d_gap: Bernstein3,
    err_lo: f64,
    err_hi: f64,
    err_gap: f64,
    t0: [f64; 3],
    t1: [f64; 3],
    depth: usize,
}

struct DeepGapBox {
    b: Bernstein3,
    err: f64,
    t0: [f64; 3],
    t1: [f64; 3],
    depth: usize,
}

struct TopHeadroomBox {
    b: Bernstein3,
    err: f64,
    t0: [f64; 3],
    t1: [f64; 3],
    depth: usize,
}

impl TricubicHermiteGrid {
    fn eval_cell_local_energy_vel(&self, c: &CornerTensor3, t: [f64; 3]) -> (f64, [f64; 3]) {
        let hx = hermite_basis(t[0]);
        let dhx = hermite_dbasis(t[0]);
        let hy = hermite_basis(t[1]);
        let dhy = hermite_dbasis(t[1]);
        let hz = hermite_basis(t[2]);
        let dhz = hermite_dbasis(t[2]);

        let mut e = 0.0_f64;
        let mut du = 0.0_f64;
        let mut dv = 0.0_f64;
        let mut dw = 0.0_f64;
        for i in 0..4 {
            let mut yz_e = 0.0_f64;
            let mut yz_dv = 0.0_f64;
            let mut yz_dw = 0.0_f64;
            for j in 0..4 {
                let row = c[i][j];
                let z_e = row[0] * hz[0] + row[1] * hz[1] + row[2] * hz[2] + row[3] * hz[3];
                let z_dw = row[0] * dhz[0] + row[1] * dhz[1] + row[2] * dhz[2] + row[3] * dhz[3];
                yz_e += z_e * hy[j];
                yz_dv += z_e * dhy[j];
                yz_dw += z_dw * hy[j];
            }
            e += yz_e * hx[i];
            du += yz_e * dhx[i];
            dv += yz_dv * hx[i];
            dw += yz_dw * hx[i];
        }
        (e, self.grad_to_velocity(du, dv, dw))
    }

    #[inline]
    fn cell_local_to_fractional(&self, ix: usize, iy: usize, iz: usize, t: [f64; 3]) -> [f64; 3] {
        let [nx, ny, nz] = self.k_mesh;
        [
            wrap_unit_exact(self.origin_frac[0] + (ix as f64 + t[0]) / nx as f64),
            wrap_unit_exact(self.origin_frac[1] + (iy as f64 + t[1]) / ny as f64),
            wrap_unit_exact(self.origin_frac[2] + (iz as f64 + t[2]) / nz as f64),
        ]
    }

    /// Adaptive Bernstein verifier invoked only when sampled `ref_act_lo < DEEP_GAP_ACTIVITY_FLOOR`.
    ///
    /// Returns `(deep_gap_certified, updated_ref_act_lo)`:
    /// - If every `(band, cell)` is certified `E(s_lo) < DEEP_GAP_ACTIVITY_FLOOR`, returns `(true, ref_act_lo)`.
    /// - If any concrete probe point has `thermal_activity_lower_bound >= DEEP_GAP_ACTIVITY_FLOOR`,
    ///   stops early and returns `(false, updated_ref_act_lo)` (catching spectator-less hidden crossings).
    /// - If budget runs out without certifying deep gap, returns `(false, ref_act_lo)` so callers
    ///   never falsely declare a deep gap.
    fn certify_deep_gap_or_find_activity(
        &self,
        mu_ha: f64,
        kbt_ha: f64,
        mut ref_act_lo: f64,
        budget: CrossingCertBudget,
    ) -> Result<(bool, f64), ResponseError> {
        let [nx, ny, nz] = self.k_mesh;
        let global_split_cap = budget.max_boxes.saturating_mul(16).max(budget.max_boxes);
        let mut total_splits = 0usize;
        let mut deep_gap_certified = true;
        let mut stack: Vec<DeepGapBox> = Vec::with_capacity(64);

        for b in 0..self.bands {
            for ix in 0..nx {
                for iy in 0..ny {
                    for iz in 0..nz {
                        let c = self.cell_corner_tensor(b, ix, iy, iz);
                        let (b_net, err, max_c) = hermite_to_bernstein_3d(&c)?;
                        let (b_min, b_max, _) = bernstein_min_max_abs(&b_net)?;
                        let act_ub =
                            thermal_activity_upper_bound(b_min, b_max, err, mu_ha, kbt_ha)?;
                        if act_ub < DEEP_GAP_ACTIVITY_FLOOR {
                            continue;
                        }
                        let eval_err = 256.0 * UNIT_ROUNDOFF * max_c + f64::MIN_POSITIVE;
                        stack.clear();
                        stack.push(DeepGapBox {
                            b: b_net,
                            err,
                            t0: [0.0, 0.0, 0.0],
                            t1: [1.0, 1.0, 1.0],
                            depth: 0,
                        });
                        let mut cell_boxes = 0usize;
                        while let Some(bx) = stack.pop() {
                            cell_boxes += 1;
                            let (lo, hi, max_abs) = bernstein_min_max_abs(&bx.b)?;
                            let ub = thermal_activity_upper_bound(lo, hi, bx.err, mu_ha, kbt_ha)?;
                            if ub < DEEP_GAP_ACTIVITY_FLOOR {
                                continue;
                            }
                            let mid = [
                                0.5 * bx.t0[0] + 0.5 * bx.t1[0],
                                0.5 * bx.t0[1] + 0.5 * bx.t1[1],
                                0.5 * bx.t0[2] + 0.5 * bx.t1[2],
                            ];
                            let e_mid = eval_cell_local_energy(&c, mid);
                            let act_lo =
                                thermal_activity_lower_bound(e_mid, eval_err, mu_ha, kbt_ha);
                            if act_lo > ref_act_lo {
                                ref_act_lo = act_lo;
                            }
                            if ref_act_lo >= DEEP_GAP_ACTIVITY_FLOOR {
                                return Ok((false, ref_act_lo));
                            }
                            if bx.depth == 0 {
                                for probe in [
                                    [0.0, 0.0, 0.0],
                                    [0.0, 0.5, 0.5],
                                    [1.0, 0.5, 0.5],
                                    [0.5, 0.0, 0.5],
                                    [0.5, 1.0, 0.5],
                                    [0.5, 0.5, 0.0],
                                    [0.5, 0.5, 1.0],
                                ] {
                                    let ep = eval_cell_local_energy(&c, probe);
                                    let ap =
                                        thermal_activity_lower_bound(ep, eval_err, mu_ha, kbt_ha);
                                    if ap > ref_act_lo {
                                        ref_act_lo = ap;
                                    }
                                    if ref_act_lo >= DEEP_GAP_ACTIVITY_FLOOR {
                                        return Ok((false, ref_act_lo));
                                    }
                                }
                            }
                            let vars = bernstein_axis_variations(&bx.b);
                            let max_var = vars[0].max(vars[1]).max(vars[2]);
                            if max_var == 0.0
                                || bx.depth >= budget.max_depth
                                || cell_boxes >= budget.max_boxes
                                || total_splits >= global_split_cap
                            {
                                deep_gap_certified = false;
                                break;
                            }
                            let mut axis = 0usize;
                            if vars[1] > vars[axis] {
                                axis = 1;
                            }
                            if vars[2] > vars[axis] {
                                axis = 2;
                            }
                            let (bl, br) = bernstein_split_axis(&bx.b, axis);
                            let child_err =
                                bx.err + 4.0 * UNIT_ROUNDOFF * max_abs + f64::MIN_POSITIVE;
                            if !child_err.is_finite() {
                                deep_gap_certified = false;
                                break;
                            }
                            let mut t_mid = bx.t1;
                            t_mid[axis] = mid[axis];
                            let mut t_mid_r = bx.t0;
                            t_mid_r[axis] = mid[axis];
                            let left_box = DeepGapBox {
                                b: bl,
                                err: child_err,
                                t0: bx.t0,
                                t1: t_mid,
                                depth: bx.depth + 1,
                            };
                            let right_box = DeepGapBox {
                                b: br,
                                err: child_err,
                                t0: t_mid_r,
                                t1: bx.t1,
                                depth: bx.depth + 1,
                            };
                            let (l_min, l_max, _) = bernstein_min_max_abs(&left_box.b)?;
                            let (r_min, r_max, _) = bernstein_min_max_abs(&right_box.b)?;
                            let l_ub = thermal_activity_upper_bound(
                                l_min, l_max, child_err, mu_ha, kbt_ha,
                            )?;
                            let r_ub = thermal_activity_upper_bound(
                                r_min, r_max, child_err, mu_ha, kbt_ha,
                            )?;
                            total_splits += 1;
                            // Push higher-activity child on top (DFS explores suspicious region first).
                            if l_ub >= r_ub {
                                stack.push(right_box);
                                stack.push(left_box);
                            } else {
                                stack.push(left_box);
                                stack.push(right_box);
                            }
                        }
                    }
                }
            }
        }
        Ok((deep_gap_certified, ref_act_lo))
    }

    /// Certify continuous adjacent-band separation and thermal-window exclusion
    /// across EVERY `(b, b + 1)` pair and EVERY uniform periodic k-cell using
    /// 3D Bernstein interval enclosures and adaptive de Casteljau subdivision.
    ///
    /// Does **not** consult sampled `active_cells` flags or quadrature midpoints.
    /// Returns:
    /// - `Ok(None)` ONLY when every `(band_pair, cell)` is soundly certified
    ///   either strictly separated (`e_{b+1} - e_b > degeneracy_tolerance_ha`)
    ///   or thermally inactive across BOTH bands.
    /// - `Ok(Some(PointStatus::DegenerateStates(_)))` when a concrete thermally
    ///   active crossing or near-degenerate witness is located.
    /// - `Ok(Some(PointStatus::UncertifiedBandCrossing(_)))` when subdivision
    ///   budget/depth or floating-point precision runs out without certifying
    ///   the cell safe or confirming a concrete witness.
    pub fn certify_band_crossings_with_budget(
        &self,
        mu_ha: f64,
        kbt_ha: f64,
        mut ref_act_lo: f64,
        config: TransportPointConfig,
        budget: CrossingCertBudget,
    ) -> Result<Option<PointStatus>, ResponseError> {
        if !mu_ha.is_finite() || !kbt_ha.is_finite() || kbt_ha <= 0.0 {
            return Err(input(
                "transport tricubic_hermite: chemical potential must be finite and k_B T > 0",
            ));
        }
        if !config.degeneracy_tolerance_ha.is_finite() || config.degeneracy_tolerance_ha < 0.0 {
            return Err(input(
                "transport tricubic_hermite: degeneracy_tolerance_ha must be finite and non-negative",
            ));
        }
        if !config.thermal_activity_rel_tol.is_finite() || config.thermal_activity_rel_tol <= 0.0 {
            return Err(input(
                "transport tricubic_hermite: thermal_activity_rel_tol must be finite and positive",
            ));
        }
        if !ref_act_lo.is_finite() || ref_act_lo < 0.0 {
            return Err(input(
                "transport tricubic_hermite: reference activity lower bound must be finite and non-negative",
            ));
        }
        if budget.max_boxes == 0 {
            return Err(input(
                "transport tricubic_hermite: crossing certification max_boxes must be >= 1",
            ));
        }
        if self.bands < 2 {
            return Ok(None);
        }

        let [nx, ny, nz] = self.k_mesh;
        let tol = config.degeneracy_tolerance_ha;
        let tol_upper = tol + 4.0 * UNIT_ROUNDOFF * tol.abs() + f64::MIN_POSITIVE;
        let global_split_cap = budget.max_boxes.saturating_mul(16).max(budget.max_boxes);
        let mut total_splits = 0usize;
        let mut worst_deg: Option<DegenerateStateInfo> = None;
        let mut first_uncert: Option<UncertifiedCrossingInfo> = None;
        let mut stack: Vec<CertBox> = Vec::with_capacity(64);

        for b in 0..(self.bands - 1) {
            for ix in 0..nx {
                for iy in 0..ny {
                    for iz in 0..nz {
                        let cell = (ix * ny + iy) * nz + iz;
                        let c_lo = self.cell_corner_tensor(b, ix, iy, iz);
                        let c_hi = self.cell_corner_tensor(b + 1, ix, iy, iz);
                        let (b_lo, err_lo, max_c_lo) = hermite_to_bernstein_3d(&c_lo)?;
                        let (b_hi, err_hi, max_c_hi) = hermite_to_bernstein_3d(&c_hi)?;
                        let (c_gap, d_gap, err_gap) =
                            gap_bernstein_3d(&c_lo, &c_hi, max_c_lo, max_c_hi)?;

                        // Fast-path root exclusion BEFORE any witness probe (sound & O(1)):
                        // (a) Certified positive gap across entire cell.
                        let (d_min0, d_max0, _) = bernstein_min_max_abs(&d_gap)?;
                        if d_min0 - err_gap > tol_upper {
                            continue;
                        }
                        // (b) Certified thermal inactivity across BOTH bands on entire cell.
                        let (lo_min0, lo_max0, _) = bernstein_min_max_abs(&b_lo)?;
                        let (hi_min0, hi_max0, _) = bernstein_min_max_abs(&b_hi)?;
                        let act_ub0 =
                            thermal_activity_upper_bound(lo_min0, lo_max0, err_lo, mu_ha, kbt_ha)?
                                .max(thermal_activity_upper_bound(
                                    hi_min0, hi_max0, err_hi, mu_ha, kbt_ha,
                                )?);
                        let eff_ref0 = ref_act_lo.max(DEEP_GAP_ACTIVITY_FLOOR);
                        let active_thresh0 = (config.thermal_activity_rel_tol
                            * eff_ref0
                            * (1.0 - 8.0 * UNIT_ROUNDOFF)
                            - f64::MIN_POSITIVE)
                            .max(0.0);
                        if act_ub0 == 0.0 || act_ub0 < active_thresh0 {
                            continue;
                        }
                        if let Some(w) = worst_deg
                            && act_ub0 <= w.thermal_activity
                        {
                            continue;
                        }

                        // Cell is not excluded at root: run adaptive Bernstein subdivision
                        // with exact cell-local witness probes.
                        let eval_err_lo = 256.0 * UNIT_ROUNDOFF * max_c_lo + f64::MIN_POSITIVE;
                        let eval_err_hi = 256.0 * UNIT_ROUNDOFF * max_c_hi + f64::MIN_POSITIVE;
                        stack.clear();
                        stack.push(CertBox {
                            b_lo,
                            b_hi,
                            d_gap,
                            err_lo,
                            err_hi,
                            err_gap,
                            t0: [0.0, 0.0, 0.0],
                            t1: [1.0, 1.0, 1.0],
                            depth: 0,
                        });
                        let mut cell_boxes = 0usize;
                        let mut cell_max_depth = 0usize;
                        let mut cell_confirmed = false;

                        while let Some(bx) = stack.pop() {
                            cell_boxes += 1;
                            if bx.depth > cell_max_depth {
                                cell_max_depth = bx.depth;
                            }
                            let (d_min, d_max, d_abs) = bernstein_min_max_abs(&bx.d_gap)?;
                            if d_min - bx.err_gap > tol_upper {
                                continue;
                            }
                            let (lo_min, lo_max, lo_abs) = bernstein_min_max_abs(&bx.b_lo)?;
                            let (hi_min, hi_max, hi_abs) = bernstein_min_max_abs(&bx.b_hi)?;
                            let act_ub = thermal_activity_upper_bound(
                                lo_min, lo_max, bx.err_lo, mu_ha, kbt_ha,
                            )?
                            .max(thermal_activity_upper_bound(
                                hi_min, hi_max, bx.err_hi, mu_ha, kbt_ha,
                            )?);
                            let eff_ref = ref_act_lo.max(DEEP_GAP_ACTIVITY_FLOOR);
                            let active_thresh = (config.thermal_activity_rel_tol
                                * eff_ref
                                * (1.0 - 8.0 * UNIT_ROUNDOFF)
                                - f64::MIN_POSITIVE)
                                .max(0.0);
                            if act_ub == 0.0 || act_ub < active_thresh {
                                continue;
                            }
                            if let Some(w) = worst_deg
                                && act_ub <= w.thermal_activity
                            {
                                continue;
                            }

                            // Probe exact cell-local center (and at root: corner + 6 face centers)
                            // to confirm concrete crossing/near-degeneracy witnesses.
                            let mid = [
                                0.5 * bx.t0[0] + 0.5 * bx.t1[0],
                                0.5 * bx.t0[1] + 0.5 * bx.t1[1],
                                0.5 * bx.t0[2] + 0.5 * bx.t1[2],
                            ];
                            let root_probes: [[f64; 3]; 8] = [
                                mid,
                                [0.0, 0.0, 0.0],
                                [0.0, 0.5, 0.5],
                                [1.0, 0.5, 0.5],
                                [0.5, 0.0, 0.5],
                                [0.5, 1.0, 0.5],
                                [0.5, 0.5, 0.0],
                                [0.5, 0.5, 1.0],
                            ];
                            let probes: &[[f64; 3]] = if bx.depth == 0 {
                                &root_probes[..]
                            } else {
                                std::slice::from_ref(&mid)
                            };
                            let mut mid_gap = f64::INFINITY;
                            let mut mid_act = 0.0_f64;
                            for (p_idx, &probe) in probes.iter().enumerate() {
                                let gap_p = eval_cell_local_energy(&c_gap, probe);
                                let e_lo_p = eval_cell_local_energy(&c_lo, probe);
                                let e_hi_p = eval_cell_local_energy(&c_hi, probe);
                                if !gap_p.is_finite() || !e_lo_p.is_finite() || !e_hi_p.is_finite()
                                {
                                    return Err(numerical(
                                        "transport tricubic_hermite: non-finite witness evaluation",
                                    ));
                                }
                                let act_lo_p = thermal_activity_lower_bound(
                                    e_lo_p,
                                    eval_err_lo,
                                    mu_ha,
                                    kbt_ha,
                                )
                                .max(thermal_activity_lower_bound(
                                    e_hi_p,
                                    eval_err_hi,
                                    mu_ha,
                                    kbt_ha,
                                ));
                                if act_lo_p > ref_act_lo {
                                    ref_act_lo = act_lo_p;
                                }
                                let act_raw_p = thermal_activity(e_lo_p - mu_ha, kbt_ha)
                                    .max(thermal_activity(e_hi_p - mu_ha, kbt_ha));
                                if p_idx == 0 {
                                    mid_gap = gap_p;
                                    mid_act = act_raw_p;
                                }
                                let witness_ref = ref_act_lo.max(act_raw_p);
                                if gap_p <= tol
                                    && witness_ref >= DEEP_GAP_ACTIVITY_FLOOR
                                    && act_raw_p >= config.thermal_activity_rel_tol * witness_ref
                                {
                                    let (_, v_lo) = self.eval_cell_local_energy_vel(&c_lo, probe);
                                    let (_, v_hi) = self.eval_cell_local_energy_vel(&c_hi, probe);
                                    let v_spread = ((v_hi[0] - v_lo[0]).powi(2)
                                        + (v_hi[1] - v_lo[1]).powi(2)
                                        + (v_hi[2] - v_lo[2]).powi(2))
                                    .sqrt();
                                    let min_dist_kt = ((e_lo_p - mu_ha) / kbt_ha)
                                        .abs()
                                        .min(((e_hi_p - mu_ha) / kbt_ha).abs());
                                    let rel_act = act_raw_p / witness_ref;
                                    let info = DegenerateStateInfo {
                                        k_index: cell,
                                        k_fractional: self
                                            .cell_local_to_fractional(ix, iy, iz, probe),
                                        band_start: b,
                                        band_end: b + 1,
                                        min_energy_ha: e_lo_p.min(e_hi_p),
                                        max_energy_ha: e_lo_p.max(e_hi_p),
                                        max_adjacent_gap_ha: gap_p.max(0.0),
                                        degeneracy_tolerance_ha: tol,
                                        min_distance_from_mu_kt: min_dist_kt,
                                        thermal_activity: act_raw_p,
                                        relative_thermal_activity: rel_act,
                                        offdiag_velocity_norm_au: None,
                                        diag_velocity_spread_au: v_spread,
                                    };
                                    if worst_deg
                                        .is_none_or(|w| info.thermal_activity > w.thermal_activity)
                                    {
                                        worst_deg = Some(info);
                                    }
                                    cell_confirmed = true;
                                    break;
                                }
                            }
                            if cell_confirmed {
                                break;
                            }

                            // Choose split axis by Bernstein control-net variation (never split a
                            // zero-variation axis; immediately report unresolved if constant).
                            let vg = bernstein_axis_variations(&bx.d_gap);
                            let v_lo_a = bernstein_axis_variations(&bx.b_lo);
                            let v_hi_a = bernstein_axis_variations(&bx.b_hi);
                            let vb = [
                                v_lo_a[0].max(v_hi_a[0]),
                                v_lo_a[1].max(v_hi_a[1]),
                                v_lo_a[2].max(v_hi_a[2]),
                            ];
                            let max_vg = vg[0].max(vg[1]).max(vg[2]);
                            let max_vb = vb[0].max(vb[1]).max(vb[2]);

                            let record_uncert =
                                |first_uncert: &mut Option<UncertifiedCrossingInfo>| {
                                    if first_uncert.is_none() {
                                        let denom = ref_act_lo.max(DEEP_GAP_ACTIVITY_FLOOR);
                                        *first_uncert = Some(UncertifiedCrossingInfo {
                                            k_index: cell,
                                            k_fractional: self
                                                .cell_local_to_fractional(ix, iy, iz, mid),
                                            band_start: b,
                                            band_end: b + 1,
                                            min_gap_lower_bound_ha: d_min - bx.err_gap,
                                            min_gap_upper_bound_ha: d_max + bx.err_gap,
                                            degeneracy_tolerance_ha: tol,
                                            max_activity_upper_bound: act_ub,
                                            relative_activity_upper_bound: act_ub / denom,
                                            boxes_evaluated: cell_boxes,
                                            max_depth_reached: cell_max_depth,
                                        });
                                    }
                                };

                            if (max_vg == 0.0 && max_vb == 0.0)
                                || bx.depth >= budget.max_depth
                                || cell_boxes >= budget.max_boxes
                                || total_splits >= global_split_cap
                            {
                                record_uncert(&mut first_uncert);
                                break;
                            }

                            let eff_ref_now = ref_act_lo.max(DEEP_GAP_ACTIVITY_FLOOR);
                            let mid_active =
                                mid_act >= config.thermal_activity_rel_tol * eff_ref_now;
                            let axis = if mid_active && max_vg > 0.0 {
                                // Box center is already thermally active: tighten gap variation.
                                let mut a = 0usize;
                                if vg[1] > vg[a] {
                                    a = 1;
                                }
                                if vg[2] > vg[a] {
                                    a = 2;
                                }
                                a
                            } else if mid_gap <= tol_upper && max_vb > 0.0 {
                                // Box center is already near-degenerate: tighten energy variation.
                                let mut a = 0usize;
                                if vb[1] > vb[a] {
                                    a = 1;
                                }
                                if vb[2] > vb[a] {
                                    a = 2;
                                }
                                a
                            } else {
                                let mut best_a = 0usize;
                                let mut best_score = -1.0_f64;
                                for a in 0..3 {
                                    let s_g = if max_vg > 0.0 { vg[a] / max_vg } else { 0.0 };
                                    let s_b = if max_vb > 0.0 { vb[a] / max_vb } else { 0.0 };
                                    let score = s_g + s_b;
                                    if score > best_score {
                                        best_score = score;
                                        best_a = a;
                                    }
                                }
                                best_a
                            };

                            let (b_lo_l, b_lo_r) = bernstein_split_axis(&bx.b_lo, axis);
                            let (b_hi_l, b_hi_r) = bernstein_split_axis(&bx.b_hi, axis);
                            let (d_gap_l, d_gap_r) = bernstein_split_axis(&bx.d_gap, axis);
                            let child_err_lo =
                                bx.err_lo + 4.0 * UNIT_ROUNDOFF * lo_abs + f64::MIN_POSITIVE;
                            let child_err_hi =
                                bx.err_hi + 4.0 * UNIT_ROUNDOFF * hi_abs + f64::MIN_POSITIVE;
                            let child_err_gap = bx.err_gap
                                + 4.0 * UNIT_ROUNDOFF * (d_abs + lo_abs + hi_abs)
                                + f64::MIN_POSITIVE;
                            if !child_err_lo.is_finite()
                                || !child_err_hi.is_finite()
                                || !child_err_gap.is_finite()
                            {
                                record_uncert(&mut first_uncert);
                                break;
                            }
                            let mut t_left_1 = bx.t1;
                            t_left_1[axis] = mid[axis];
                            let mut t_right_0 = bx.t0;
                            t_right_0[axis] = mid[axis];
                            let left = CertBox {
                                b_lo: b_lo_l,
                                b_hi: b_hi_l,
                                d_gap: d_gap_l,
                                err_lo: child_err_lo,
                                err_hi: child_err_hi,
                                err_gap: child_err_gap,
                                t0: bx.t0,
                                t1: t_left_1,
                                depth: bx.depth + 1,
                            };
                            let right = CertBox {
                                b_lo: b_lo_r,
                                b_hi: b_hi_r,
                                d_gap: d_gap_r,
                                err_lo: child_err_lo,
                                err_hi: child_err_hi,
                                err_gap: child_err_gap,
                                t0: t_right_0,
                                t1: bx.t1,
                                depth: bx.depth + 1,
                            };
                            let (l_dmin, _, _) = bernstein_min_max_abs(&left.d_gap)?;
                            let (r_dmin, _, _) = bernstein_min_max_abs(&right.d_gap)?;
                            total_splits += 1;
                            // DFS: push more suspicious child (smaller gap lower bound) on top.
                            if l_dmin <= r_dmin {
                                stack.push(right);
                                stack.push(left);
                            } else {
                                stack.push(left);
                                stack.push(right);
                            }
                        }
                        if first_uncert.is_some()
                            && worst_deg.is_none()
                            && total_splits >= global_split_cap
                        {
                            return Ok(first_uncert.map(PointStatus::UncertifiedBandCrossing));
                        }
                        let _ = d_max0;
                    }
                }
            }
        }
        if let Some(deg) = worst_deg {
            return Ok(Some(PointStatus::DegenerateStates(deg)));
        }
        if let Some(uncert) = first_uncert {
            return Ok(Some(PointStatus::UncertifiedBandCrossing(uncert)));
        }
        Ok(None)
    }

    /// Certify continuous highest-band thermal-window headroom
    /// (`e_top(k) >= mu + thermal_window_kt * k_B T`) across EVERY uniform
    /// periodic k-cell using 3D Bernstein interval enclosures and adaptive
    /// de Casteljau subdivision.
    ///
    /// Does **not** consult quadrature midpoints or sampled active-cell flags.
    /// Returns:
    /// - `Ok(Ok(certified_min_headroom_kt))` ONLY when every periodic cell of
    ///   `top_band = self.bands - 1` is soundly certified above the required
    ///   thermal-window energy with explicit outward floating-point margins.
    /// - `Ok(Err(PointStatus::InsufficientBands(_)))` when a concrete witness
    ///   point is confirmed strictly below the required thermal-window energy.
    /// - `Ok(Err(PointStatus::UncertifiedTopBandHeadroom(_)))` when subdivision
    ///   budget/depth or floating-point rounding margin runs out without
    ///   certifying safety or confirming a concrete witness.
    pub fn certify_top_band_headroom_with_budget(
        &self,
        mu_ha: f64,
        kbt_ha: f64,
        config: TransportPointConfig,
        budget: CrossingCertBudget,
    ) -> Result<Result<f64, PointStatus>, ResponseError> {
        if !mu_ha.is_finite() || !kbt_ha.is_finite() || kbt_ha <= 0.0 {
            return Err(input(
                "transport tricubic_hermite: chemical potential must be finite and k_B T > 0",
            ));
        }
        if !config.thermal_window_kt.is_finite() || config.thermal_window_kt <= 0.0 {
            return Err(input(
                "transport tricubic_hermite: thermal_window_kt must be finite and positive",
            ));
        }
        if budget.max_boxes == 0 {
            return Err(input(
                "transport tricubic_hermite: top-band headroom certification max_boxes must be >= 1",
            ));
        }
        let window_ha = config.thermal_window_kt * kbt_ha;
        let required_top_ha = mu_ha + window_ha;
        if !window_ha.is_finite() || !required_top_ha.is_finite() {
            return Err(numerical(
                "transport tricubic_hermite: non-finite required top-band energy",
            ));
        }
        let req_pad = 4.0 * UNIT_ROUNDOFF * (mu_ha.abs() + window_ha.abs()) + f64::MIN_POSITIVE;
        let req_upper = required_top_ha + req_pad;
        let req_lower = required_top_ha - req_pad;
        if !req_upper.is_finite() || !req_lower.is_finite() {
            return Err(numerical(
                "transport tricubic_hermite: non-finite top-band threshold rounding envelope",
            ));
        }

        let top_band = self.bands - 1;
        let [nx, ny, nz] = self.k_mesh;
        let global_split_cap = budget.max_boxes.saturating_mul(16).max(budget.max_boxes);
        let mut total_splits = 0usize;
        let mut certified_min_top_ha = f64::INFINITY;
        let mut worst_insuff: Option<InsufficientBandsInfo> = None;
        let mut first_uncert: Option<UncertifiedTopBandInfo> = None;
        let mut stack: Vec<TopHeadroomBox> = Vec::with_capacity(64);

        'cells: for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    let cell = (ix * ny + iy) * nz + iz;
                    let c = self.cell_corner_tensor(top_band, ix, iy, iz);
                    let (b_net, err, max_c) = hermite_to_bernstein_3d(&c)?;
                    let (b_min0, _, _) = bernstein_min_max_abs(&b_net)?;
                    let lo_pad0 = 2.0 * UNIT_ROUNDOFF * (b_min0.abs() + err) + f64::MIN_POSITIVE;
                    let bx_lo0 = (b_min0 - err) - lo_pad0;
                    if !bx_lo0.is_finite() {
                        return Err(numerical(
                            "transport tricubic_hermite: non-finite top-band Bernstein lower bound",
                        ));
                    }
                    // O(1) sound fast-path: entire cell certified above required headroom.
                    if bx_lo0 >= req_upper {
                        if bx_lo0 < certified_min_top_ha {
                            certified_min_top_ha = bx_lo0;
                        }
                        continue;
                    }
                    // If a worse concrete InsufficientBands witness was already confirmed,
                    // any cell whose lower bound cannot beat it can be skipped soundly.
                    if let Some(w) = worst_insuff
                        && bx_lo0 >= w.top_energy_ha
                    {
                        continue;
                    }

                    let eval_err = 256.0 * UNIT_ROUNDOFF * max_c + f64::MIN_POSITIVE;
                    if !eval_err.is_finite() {
                        return Err(numerical(
                            "transport tricubic_hermite: non-finite top-band evaluation error bound",
                        ));
                    }
                    stack.clear();
                    stack.push(TopHeadroomBox {
                        b: b_net,
                        err,
                        t0: [0.0, 0.0, 0.0],
                        t1: [1.0, 1.0, 1.0],
                        depth: 0,
                    });
                    let mut cell_boxes = 0usize;
                    let mut cell_max_depth = 0usize;

                    while let Some(bx) = stack.pop() {
                        cell_boxes += 1;
                        if bx.depth > cell_max_depth {
                            cell_max_depth = bx.depth;
                        }
                        let (b_min, b_max, max_abs) = bernstein_min_max_abs(&bx.b)?;
                        let lo_pad =
                            2.0 * UNIT_ROUNDOFF * (b_min.abs() + bx.err) + f64::MIN_POSITIVE;
                        let hi_pad =
                            2.0 * UNIT_ROUNDOFF * (b_max.abs() + bx.err) + f64::MIN_POSITIVE;
                        let bx_lo = (b_min - bx.err) - lo_pad;
                        let bx_hi = (b_max + bx.err) + hi_pad;
                        if !bx_lo.is_finite() || !bx_hi.is_finite() {
                            return Err(numerical(
                                "transport tricubic_hermite: non-finite top-band Bernstein enclosure",
                            ));
                        }
                        if bx_lo >= req_upper {
                            if bx_lo < certified_min_top_ha {
                                certified_min_top_ha = bx_lo;
                            }
                            continue;
                        }
                        if let Some(w) = worst_insuff
                            && bx_lo >= w.top_energy_ha
                        {
                            continue;
                        }

                        let mid = [
                            0.5 * bx.t0[0] + 0.5 * bx.t1[0],
                            0.5 * bx.t0[1] + 0.5 * bx.t1[1],
                            0.5 * bx.t0[2] + 0.5 * bx.t1[2],
                        ];
                        let root_probes: [[f64; 3]; 8] = [
                            mid,
                            [0.0, 0.0, 0.0],
                            [0.0, 0.5, 0.5],
                            [1.0, 0.5, 0.5],
                            [0.5, 0.0, 0.5],
                            [0.5, 1.0, 0.5],
                            [0.5, 0.5, 0.0],
                            [0.5, 0.5, 1.0],
                        ];
                        let probes: &[[f64; 3]] = if bx.depth == 0 {
                            &root_probes[..]
                        } else {
                            std::slice::from_ref(&mid)
                        };
                        let mut box_confirmed = false;
                        for &probe in probes {
                            let e_p = eval_cell_local_energy(&c, probe);
                            if !e_p.is_finite() {
                                return Err(numerical(
                                    "transport tricubic_hermite: non-finite top-band witness evaluation",
                                ));
                            }
                            if e_p + eval_err < req_lower {
                                let info = InsufficientBandsInfo {
                                    k_index: cell,
                                    k_fractional: self.cell_local_to_fractional(ix, iy, iz, probe),
                                    top_energy_ha: e_p,
                                    required_energy_ha: required_top_ha,
                                    headroom_kt: (e_p - mu_ha) / kbt_ha,
                                    required_window_kt: config.thermal_window_kt,
                                };
                                if worst_insuff.is_none_or(|w| info.top_energy_ha < w.top_energy_ha)
                                {
                                    worst_insuff = Some(info);
                                }
                                box_confirmed = true;
                            }
                        }
                        if box_confirmed {
                            break;
                        }

                        let vars = bernstein_axis_variations(&bx.b);
                        let max_var = vars[0].max(vars[1]).max(vars[2]);
                        if max_var == 0.0
                            || bx.depth >= budget.max_depth
                            || cell_boxes >= budget.max_boxes
                            || total_splits >= global_split_cap
                        {
                            if first_uncert.is_none() {
                                first_uncert = Some(UncertifiedTopBandInfo {
                                    k_index: cell,
                                    k_fractional: self.cell_local_to_fractional(ix, iy, iz, mid),
                                    min_top_lower_bound_ha: bx_lo,
                                    min_top_upper_bound_ha: bx_hi,
                                    required_energy_ha: required_top_ha,
                                    required_window_kt: config.thermal_window_kt,
                                    boxes_evaluated: cell_boxes,
                                    max_depth_reached: cell_max_depth,
                                });
                            }
                            break;
                        }
                        let mut axis = 0usize;
                        if vars[1] > vars[axis] {
                            axis = 1;
                        }
                        if vars[2] > vars[axis] {
                            axis = 2;
                        }
                        let (bl, br) = bernstein_split_axis(&bx.b, axis);
                        let child_err = bx.err + 4.0 * UNIT_ROUNDOFF * max_abs + f64::MIN_POSITIVE;
                        if !child_err.is_finite() {
                            if first_uncert.is_none() {
                                first_uncert = Some(UncertifiedTopBandInfo {
                                    k_index: cell,
                                    k_fractional: self.cell_local_to_fractional(ix, iy, iz, mid),
                                    min_top_lower_bound_ha: bx_lo,
                                    min_top_upper_bound_ha: bx_hi,
                                    required_energy_ha: required_top_ha,
                                    required_window_kt: config.thermal_window_kt,
                                    boxes_evaluated: cell_boxes,
                                    max_depth_reached: cell_max_depth,
                                });
                            }
                            break;
                        }
                        let mut t_left_1 = bx.t1;
                        t_left_1[axis] = mid[axis];
                        let mut t_right_0 = bx.t0;
                        t_right_0[axis] = mid[axis];
                        let left = TopHeadroomBox {
                            b: bl,
                            err: child_err,
                            t0: bx.t0,
                            t1: t_left_1,
                            depth: bx.depth + 1,
                        };
                        let right = TopHeadroomBox {
                            b: br,
                            err: child_err,
                            t0: t_right_0,
                            t1: bx.t1,
                            depth: bx.depth + 1,
                        };
                        let (l_min, _, _) = bernstein_min_max_abs(&left.b)?;
                        let (r_min, _, _) = bernstein_min_max_abs(&right.b)?;
                        total_splits += 1;
                        // DFS: push smaller-b_min child on top to locate dips immediately.
                        if l_min <= r_min {
                            stack.push(right);
                            stack.push(left);
                        } else {
                            stack.push(left);
                            stack.push(right);
                        }
                    }
                    if total_splits >= global_split_cap
                        && (worst_insuff.is_some() || first_uncert.is_some())
                    {
                        break 'cells;
                    }
                }
            }
        }

        if let Some(insuff) = worst_insuff {
            return Ok(Err(PointStatus::InsufficientBands(insuff)));
        }
        if let Some(uncert) = first_uncert {
            return Ok(Err(PointStatus::UncertifiedTopBandHeadroom(uncert)));
        }
        let certified_headroom_kt = (certified_min_top_ha - mu_ha) / kbt_ha;
        if !certified_headroom_kt.is_finite() {
            return Err(numerical(
                "transport tricubic_hermite: non-finite certified top-band headroom",
            ));
        }
        Ok(Ok(certified_headroom_kt))
    }

    /// Evaluate CRTA Boltzmann transport tensors at one `(mu_ha, kbt_ha)` point
    /// using midpoint-centered `subdivisions^3` quadrature per uniform k-cell,
    /// the Lean-verified squared-sum `kappa_e / tau` kernel, and continuous
    /// Bernstein interval certification of adjacent-band separation/exclusion.
    pub fn evaluate_point_au(
        &self,
        k_data: &[KBandVelocities],
        volume_bohr3: f64,
        mu_ha: f64,
        kbt_ha: f64,
        subdivisions: usize,
        config: TransportPointConfig,
    ) -> Result<PointStatus, ResponseError> {
        self.evaluate_point_au_with_cert_budget(
            k_data,
            volume_bohr3,
            mu_ha,
            kbt_ha,
            subdivisions,
            config,
            CrossingCertBudget::default(),
        )
    }

    /// Same as [`Self::evaluate_point_au`] with an explicit [`CrossingCertBudget`]
    /// controlling continuous Bernstein subdivision depth and box limits.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_point_au_with_cert_budget(
        &self,
        k_data: &[KBandVelocities],
        volume_bohr3: f64,
        mu_ha: f64,
        kbt_ha: f64,
        subdivisions: usize,
        config: TransportPointConfig,
        cert_budget: CrossingCertBudget,
    ) -> Result<PointStatus, ResponseError> {
        if subdivisions == 0 {
            return Err(input(
                "transport tricubic_hermite: subdivisions must be >= 1",
            ));
        }
        if cert_budget.max_boxes == 0 {
            return Err(input(
                "transport tricubic_hermite: crossing certification max_boxes must be >= 1",
            ));
        }
        let mut min_headroom_kt =
            match check_point_inputs_and_headroom(k_data, volume_bohr3, mu_ha, kbt_ha, config)? {
                Ok(h) => h,
                Err(status) => return Ok(status),
            };
        let certified_headroom_kt =
            match self.certify_top_band_headroom_with_budget(mu_ha, kbt_ha, config, cert_budget)? {
                Ok(h) => h,
                Err(status) => return Ok(status),
            };
        min_headroom_kt = min_headroom_kt.min(certified_headroom_kt);

        let [nx, ny, nz] = self.k_mesh;
        let sub_f = subdivisions as f64;
        let total_subpts = (nx * ny * nz) as f64 * (sub_f * sub_f * sub_f);
        let w_sub = 1.0 / total_subpts;

        let h_tab: Vec<[f64; 4]> = (0..subdivisions)
            .map(|m| hermite_basis((m as f64 + 0.5) / sub_f))
            .collect();
        let dh_tab: Vec<[f64; 4]> = (0..subdivisions)
            .map(|m| hermite_dbasis((m as f64 + 0.5) / sub_f))
            .collect();

        let n_cells_usize = nx * ny * nz;
        let mut electron_count = 0.0_f64;
        let mut max_subgrid_activity = 0.0_f64;
        let mut max_subgrid_activity_lo = 0.0_f64;
        let required_top_ha = mu_ha + config.thermal_window_kt * kbt_ha;
        let mut min_top_subgrid_ha = f64::INFINITY;
        let mut min_top_subgrid_loc = (0usize, [0.0_f64; 3]);
        let mut l0 = [[0.0_f64; 3]; 3];
        let mut l1 = [[0.0_f64; 3]; 3];
        let mut l2 = [[0.0_f64; 3]; 3];
        // Compact 1-byte-per-cell bitmask recording cells where Pass 1 actually
        // observed at least one `minus_df_de_au > 0.0` sub-point, used ONLY to
        // stream Pass 2 squared-sum `K` in O(1) memory (NEVER used to skip
        // continuous crossing certification). Pass 1 itself is 100% unpruned.
        let mut active_cells = vec![false; self.bands * n_cells_usize];

        // Completely unpruned Pass 1 over every band and every cell: nodal/corner
        // energies do not bound a cubic Hermite polynomial when derivatives
        // are large, so every sub-point energy `e_sub` is evaluated without
        // band-level or cell-level energy skipping (zero discarded Fermi tail).
        let mut tz = vec![[[0.0_f64; 4]; 4]; subdivisions];
        let mut dtz = vec![[[0.0_f64; 4]; 4]; subdivisions];

        for b in 0..self.bands {
            let band_off = b * n_cells_usize;
            let is_top_band = b + 1 == self.bands;
            let mut band_f = 0.0_f64;
            for ix in 0..nx {
                for iy in 0..ny {
                    for iz in 0..nz {
                        let c = self.cell_corner_tensor(b, ix, iy, iz);
                        for s in 0..subdivisions {
                            let hz = h_tab[s];
                            for i in 0..4 {
                                for j in 0..4 {
                                    let row = c[i][j];
                                    tz[s][i][j] = row[0] * hz[0]
                                        + row[1] * hz[1]
                                        + row[2] * hz[2]
                                        + row[3] * hz[3];
                                }
                            }
                        }
                        let mut cell_f = 0.0_f64;
                        let mut dtz_ready = false;
                        let mut cell_eval_err = 0.0_f64;
                        for s in 0..subdivisions {
                            let tzs = &tz[s];
                            for r in 0..subdivisions {
                                let hy = h_tab[r];
                                let mut yz_e = [0.0_f64; 4];
                                for i in 0..4 {
                                    let r_e = tzs[i];
                                    yz_e[i] = r_e[0] * hy[0]
                                        + r_e[1] * hy[1]
                                        + r_e[2] * hy[2]
                                        + r_e[3] * hy[3];
                                }
                                let mut row_deriv_ready = false;
                                let mut yz_dv = [0.0_f64; 4];
                                let mut yz_dw = [0.0_f64; 4];
                                for q in 0..subdivisions {
                                    let hx = h_tab[q];
                                    let e_sub = yz_e[0] * hx[0]
                                        + yz_e[1] * hx[1]
                                        + yz_e[2] * hx[2]
                                        + yz_e[3] * hx[3];
                                    if is_top_band && e_sub < min_top_subgrid_ha {
                                        min_top_subgrid_ha = e_sub;
                                        min_top_subgrid_loc = (
                                            (ix * ny + iy) * nz + iz,
                                            self.cell_local_to_fractional(
                                                ix,
                                                iy,
                                                iz,
                                                [
                                                    (q as f64 + 0.5) / sub_f,
                                                    (r as f64 + 0.5) / sub_f,
                                                    (s as f64 + 0.5) / sub_f,
                                                ],
                                            ),
                                        );
                                    }
                                    let de = e_sub - mu_ha;
                                    cell_f += fermi_dirac(de, kbt_ha);
                                    let df = minus_df_de_au(de, kbt_ha);
                                    if df > 0.0 {
                                        let raw_act = thermal_activity(de, kbt_ha);
                                        if raw_act > max_subgrid_activity {
                                            max_subgrid_activity = raw_act;
                                        }
                                        if !dtz_ready {
                                            for ss in 0..subdivisions {
                                                let dhz = dh_tab[ss];
                                                for i in 0..4 {
                                                    for j in 0..4 {
                                                        let row = c[i][j];
                                                        dtz[ss][i][j] = row[0] * dhz[0]
                                                            + row[1] * dhz[1]
                                                            + row[2] * dhz[2]
                                                            + row[3] * dhz[3];
                                                    }
                                                }
                                            }
                                            let max_c = tensor_max_abs(&c)?;
                                            cell_eval_err =
                                                256.0 * UNIT_ROUNDOFF * max_c + f64::MIN_POSITIVE;
                                            dtz_ready = true;
                                            active_cells[band_off + (ix * ny + iy) * nz + iz] =
                                                true;
                                        }
                                        if raw_act > max_subgrid_activity_lo {
                                            let act_lo = thermal_activity_lower_bound(
                                                e_sub,
                                                cell_eval_err,
                                                mu_ha,
                                                kbt_ha,
                                            );
                                            if act_lo > max_subgrid_activity_lo {
                                                max_subgrid_activity_lo = act_lo;
                                            }
                                        }
                                        if !row_deriv_ready {
                                            let dhy = dh_tab[r];
                                            let dtzs = &dtz[s];
                                            for i in 0..4 {
                                                let r_e = tzs[i];
                                                let r_dw = dtzs[i];
                                                yz_dv[i] = r_e[0] * dhy[0]
                                                    + r_e[1] * dhy[1]
                                                    + r_e[2] * dhy[2]
                                                    + r_e[3] * dhy[3];
                                                yz_dw[i] = r_dw[0] * hy[0]
                                                    + r_dw[1] * hy[1]
                                                    + r_dw[2] * hy[2]
                                                    + r_dw[3] * hy[3];
                                            }
                                            row_deriv_ready = true;
                                        }
                                        let dhx = dh_tab[q];
                                        let du = yz_e[0] * dhx[0]
                                            + yz_e[1] * dhx[1]
                                            + yz_e[2] * dhx[2]
                                            + yz_e[3] * dhx[3];
                                        let dv = yz_dv[0] * hx[0]
                                            + yz_dv[1] * hx[1]
                                            + yz_dv[2] * hx[2]
                                            + yz_dv[3] * hx[3];
                                        let dw = yz_dw[0] * hx[0]
                                            + yz_dw[1] * hx[1]
                                            + yz_dw[2] * hx[2]
                                            + yz_dw[3] * hx[3];
                                        let v = self.grad_to_velocity(du, dv, dw);
                                        let wt = w_sub * df;
                                        let wt1 = wt * de;
                                        let wt2 = wt1 * de;
                                        for a in 0..3 {
                                            let va = v[a];
                                            for bb in 0..3 {
                                                let vv = va * v[bb];
                                                l0[a][bb] += wt * vv;
                                                l1[a][bb] += wt1 * vv;
                                                l2[a][bb] += wt2 * vv;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        band_f += cell_f;
                    }
                }
            }
            electron_count += 2.0 * (band_f / total_subpts);
        }

        // Enforce top-band thermal headroom on the interpolated Hermite domain too,
        // catching interior top-band dips that nodal headroom alone misses.
        if min_top_subgrid_ha.is_finite() {
            let subgrid_headroom_kt = (min_top_subgrid_ha - mu_ha) / kbt_ha;
            min_headroom_kt = min_headroom_kt.min(subgrid_headroom_kt);
            if min_top_subgrid_ha < required_top_ha {
                let (k_index, k_fractional) = min_top_subgrid_loc;
                return Ok(PointStatus::InsufficientBands(InsufficientBandsInfo {
                    k_index,
                    k_fractional,
                    top_energy_ha: min_top_subgrid_ha,
                    required_energy_ha: required_top_ha,
                    headroom_kt: subgrid_headroom_kt,
                    required_window_kt: config.thermal_window_kt,
                }));
            }
        }

        // Certify deep-gap inactivity continuously via Bernstein envelopes before
        // returning point-level SingularL0, preventing spectator-less steep bands
        // that dip into the thermal window between midpoints from bypassing guards.
        let max_nodal_activity_lo = max_nodal_thermal_activity_lower_bound(k_data, mu_ha, kbt_ha);
        let mut ref_act_lo = max_subgrid_activity_lo.max(max_nodal_activity_lo);
        let mut deep_gap_certified = false;
        if ref_act_lo < DEEP_GAP_ACTIVITY_FLOOR {
            let (certified, updated_ref) =
                self.certify_deep_gap_or_find_activity(mu_ha, kbt_ha, ref_act_lo, cert_budget)?;
            deep_gap_certified = certified;
            ref_act_lo = updated_ref;
        }
        if ref_act_lo < DEEP_GAP_ACTIVITY_FLOOR && deep_gap_certified {
            return Ok(PointStatus::SingularL0(SingularL0Info {
                l0_min_eigenvalue_au: 0.0,
                l0_max_eigenvalue_au: 0.0,
                rcond: 0.0,
                required_rcond: config.singular_rcond,
                reason: "no thermally active carriers near mu on interpolated Hermite domain (certified thermal activity < 1e-30, deep inside band gap)",
            }));
        }
        let max_nodal_activity = max_nodal_thermal_activity(k_data, mu_ha, kbt_ha);
        let nodal_ref = ref_act_lo.max(max_subgrid_activity.max(max_nodal_activity));
        if let Some(status) = check_nodal_degeneracy(k_data, mu_ha, kbt_ha, nodal_ref, config) {
            return Ok(status);
        }
        if let Some(status) =
            self.certify_band_crossings_with_budget(mu_ha, kbt_ha, ref_act_lo, config, cert_budget)?
        {
            return Ok(status);
        }

        let prefactor = 2.0 / volume_bohr3;
        for m in [&mut l0, &mut l1, &mut l2] {
            for row in m.iter_mut() {
                for val in row.iter_mut() {
                    *val *= prefactor;
                }
            }
            for (i, j) in [(0, 1), (0, 2), (1, 2)] {
                let avg = 0.5 * (m[i][j] + m[j][i]);
                m[i][j] = avg;
                m[j][i] = avg;
            }
            if m.iter().flatten().any(|v| !v.is_finite()) {
                return Err(numerical("transport: non-finite Onsager moment"));
            }
        }
        let moments = OnsagerMomentsAu { l0, l1, l2 };
        let mut solution = match solve_onsager_moments(moments, config.singular_rcond)? {
            Ok(sol) => sol,
            Err(singular) => return Ok(PointStatus::SingularL0(singular)),
        };

        // Streaming Pass 2: accumulate squared-sum K = (2/Omega) sum wt r r^T
        // reusing X from `L_0 X = L_1`, over the exact active cells observed in Pass 1.
        let x_ha = solution.x_ha;
        let mut raw_k = [[0.0_f64; 3]; 3];
        for b in 0..self.bands {
            let band_off = b * n_cells_usize;
            for ix in 0..nx {
                for iy in 0..ny {
                    for iz in 0..nz {
                        if !active_cells[band_off + (ix * ny + iy) * nz + iz] {
                            continue;
                        }
                        let c = self.cell_corner_tensor(b, ix, iy, iz);
                        for s in 0..subdivisions {
                            let hz = h_tab[s];
                            let dhz = dh_tab[s];
                            for i in 0..4 {
                                for j in 0..4 {
                                    let row = c[i][j];
                                    tz[s][i][j] = row[0] * hz[0]
                                        + row[1] * hz[1]
                                        + row[2] * hz[2]
                                        + row[3] * hz[3];
                                    dtz[s][i][j] = row[0] * dhz[0]
                                        + row[1] * dhz[1]
                                        + row[2] * dhz[2]
                                        + row[3] * dhz[3];
                                }
                            }
                        }
                        for s in 0..subdivisions {
                            let tzs = &tz[s];
                            let dtzs = &dtz[s];
                            for r in 0..subdivisions {
                                let hy = h_tab[r];
                                let dhy = dh_tab[r];
                                let mut yz_e = [0.0_f64; 4];
                                let mut yz_dv = [0.0_f64; 4];
                                let mut yz_dw = [0.0_f64; 4];
                                for i in 0..4 {
                                    let r_e = tzs[i];
                                    let r_dw = dtzs[i];
                                    yz_e[i] = r_e[0] * hy[0]
                                        + r_e[1] * hy[1]
                                        + r_e[2] * hy[2]
                                        + r_e[3] * hy[3];
                                    yz_dv[i] = r_e[0] * dhy[0]
                                        + r_e[1] * dhy[1]
                                        + r_e[2] * dhy[2]
                                        + r_e[3] * dhy[3];
                                    yz_dw[i] = r_dw[0] * hy[0]
                                        + r_dw[1] * hy[1]
                                        + r_dw[2] * hy[2]
                                        + r_dw[3] * hy[3];
                                }
                                for q in 0..subdivisions {
                                    let hx = h_tab[q];
                                    let e_sub = yz_e[0] * hx[0]
                                        + yz_e[1] * hx[1]
                                        + yz_e[2] * hx[2]
                                        + yz_e[3] * hx[3];
                                    let de = e_sub - mu_ha;
                                    let df = minus_df_de_au(de, kbt_ha);
                                    if df > 0.0 {
                                        let dhx = dh_tab[q];
                                        let du = yz_e[0] * dhx[0]
                                            + yz_e[1] * dhx[1]
                                            + yz_e[2] * dhx[2]
                                            + yz_e[3] * dhx[3];
                                        let dv = yz_dv[0] * hx[0]
                                            + yz_dv[1] * hx[1]
                                            + yz_dv[2] * hx[2]
                                            + yz_dv[3] * hx[3];
                                        let dw = yz_dw[0] * hx[0]
                                            + yz_dw[1] * hx[1]
                                            + yz_dw[2] * hx[2]
                                            + yz_dw[3] * hx[3];
                                        let v = self.grad_to_velocity(du, dv, dw);
                                        let wt = w_sub * df;
                                        let mut res = [0.0_f64; 3];
                                        for (a, ra) in res.iter_mut().enumerate() {
                                            let xtv = x_ha[0][a] * v[0]
                                                + x_ha[1][a] * v[1]
                                                + x_ha[2][a] * v[2];
                                            *ra = de * v[a] - xtv;
                                        }
                                        for a in 0..3 {
                                            let wra = wt * res[a];
                                            for bb in 0..3 {
                                                raw_k[a][bb] += wra * res[bb];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        for row in &mut raw_k {
            for val in row {
                *val *= prefactor;
            }
        }
        let mut max_asym = 0.0_f64;
        let mut schur_k_au = raw_k;
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            max_asym = max_asym.max((raw_k[i][j] - raw_k[j][i]).abs());
            let avg = 0.5 * (raw_k[i][j] + raw_k[j][i]);
            schur_k_au[i][j] = avg;
            schur_k_au[j][i] = avg;
        }
        if schur_k_au.iter().flatten().any(|v| !v.is_finite()) {
            return Err(numerical("transport: non-finite Schur squared-sum tensor"));
        }
        let k_mat = mat3_to_real_matrix(&schur_k_au)?;
        let (k_evals, _) = symmetric_eigh(&k_mat).map_err(numerical)?;
        solution.schur_k_au = schur_k_au;
        solution.schur_max_asymmetry_au = max_asym;
        solution.schur_min_eigenvalue_au = k_evals[0];

        Ok(PointStatus::Ok(TransportEvaluationAu {
            solution,
            electron_count,
            min_top_headroom_kt: min_headroom_kt,
        }))
    }
}

/// Maximum permitted Hermiticity defect `max_{i,j} |V_a(i,j) - conj(V_a(j,i))|`
/// (scaled by `max(1, max |V|)`) for a degenerate-subspace velocity matrix
/// passed to [`subspace_velocity_trace_tensor`].
pub const MAX_SUBSPACE_VELOCITY_HERMITICITY_ERR_AU: f64 = 1e-9;

/// Maximum permitted imaginary part of `Tr[V_a V_b]` (scaled by
/// `max(1, d * max(|V|)^2)`) in [`subspace_velocity_trace_tensor`].
pub const MAX_SUBSPACE_TRACE_IMAG_TOL_AU: f64 = 1e-9;

/// Maximum permitted negative rounding excursion `lambda_min / max(|lambda_max|, 1)`
/// when auditing positive semidefiniteness of `W_{ab} = Re Tr[V_a V_b]`.
pub const MAX_SUBSPACE_PSD_TOL: f64 = 1e-11;

/// Detailed result and Hermiticity/symmetry/PSD audit diagnostics from
/// [`subspace_velocity_trace_tensor_detailed`].
#[derive(Clone, Copy, Debug)]
pub struct SubspaceVelocityTraceDiagnostics {
    /// Symmetric positive semidefinite velocity trace tensor `W_{ab} = Re Tr[V_a V_b]`
    /// in `(Ha * Bohr)^2`.
    pub tensor: [[f64; 3]; 3],
    /// Subspace degeneracy dimension `d >= 1`.
    pub dimension: usize,
    /// Observed maximum Hermiticity defect `max_{a,i,j} |V_a(i,j) - conj(V_a(j,i))|`.
    pub max_hermiticity_err_au: f64,
    /// Observed maximum `|Im Tr[V_a V_b]|` across all `(a, b)`.
    pub max_trace_imag_au: f64,
    /// Observed maximum pre-symmetrization asymmetry `|Re Tr[V_a V_b] - Re Tr[V_b V_a]|`.
    pub max_asymmetry_au: f64,
    /// Unclamped minimum eigenvalue of `tensor` from `symmetric_eigh`.
    pub min_eigenvalue_au: f64,
    /// Maximum eigenvalue of `tensor` from `symmetric_eigh`.
    pub max_eigenvalue_au: f64,
}

/// One degenerate-subspace cluster contribution for opt-in T2 basis-invariant
/// CRTA transport assembly ([`solve_subspace_crta`]).
///
/// Opt-in Deferred Item B building block only: does NOT alter or relax any T1
/// default path or `PointStatus::DegenerateStates` guard.
#[derive(Clone, Debug)]
pub struct SubspaceClusterTerm {
    /// Degenerate cluster energy `e_cluster` in Hartree.
    pub energy_ha: f64,
    /// Brillouin-zone k-point weight `w_k >= 0` (summing to 1 over the full BZ).
    pub k_weight: f64,
    /// Full `d x d` Hermitian velocity matrices `[V_x, V_y, V_z]` inside the
    /// degenerate subspace in Hartree atomic units (`Ha * Bohr`).
    pub velocity_matrices: [ComplexMatrix; 3],
}

/// Compute the basis-invariant degenerate-subspace velocity trace tensor
/// `W_{ab} = Re Tr[V_a V_b]` (`(Ha * Bohr)^2`) together with explicit
/// Hermiticity, imaginary-part, symmetry, and PSD audit diagnostics.
///
/// Formal Level-1 guarantees (`BaandiMath.Transport`):
/// - Unitary invariance (`subspaceVelocityTrace_unitary_invariant`):
///   `Tr((U^H V_a U)(U^H V_b U)) = Tr(V_a V_b)` for all `U in U(d)`.
/// - Hermitian reality & symmetry (`trace_hermitian_mul_im_zero`,
///   `subspaceVelocityTrace_symm`): `Im Tr[V_a V_b] = 0` and `W_{ab} = W_{ba}`.
/// - Positive semidefiniteness (`subspaceVelocityTrace_psd`):
///   `u^T W u = Tr((sum_a u_a V_a)^2) >= 0` for all `u in R^3`.
/// - Diagonal reduction (`subspaceVelocityTrace_diagonal`): for diagonal
///   `V_a = diag(v_{m,a})`, `W_{ab} = sum_m v_{m,a} v_{m,b}`.
///
/// Standalone Deferred Item B (Transport T2) building block: does NOT relax or
/// bypass any existing T1 `PointStatus::DegenerateStates` guard.
pub fn subspace_velocity_trace_tensor_detailed(
    v_sub: &[ComplexMatrix; 3],
) -> Result<SubspaceVelocityTraceDiagnostics, ResponseError> {
    let d = v_sub[0].rows();
    if d == 0 {
        return Err(input(
            "transport subspace: velocity matrix dimension must be >= 1",
        ));
    }
    for (axis, mat) in v_sub.iter().enumerate() {
        if mat.rows() != d || mat.cols() != d {
            return Err(input(format!(
                "transport subspace: V_{axis} has shape {}x{}, expected {d}x{d}",
                mat.rows(),
                mat.cols()
            )));
        }
        mat.validate_finite().map_err(numerical)?;
    }

    let mut scale = 0.0_f64;
    for mat in v_sub {
        for &z in mat.as_slice() {
            let n = z.norm();
            if !n.is_finite() {
                return Err(numerical(
                    "transport subspace: non-finite velocity matrix norm",
                ));
            }
            if n > scale {
                scale = n;
            }
        }
    }

    let herm_tol = MAX_SUBSPACE_VELOCITY_HERMITICITY_ERR_AU * scale.max(1.0);
    let mut global_max_herm_err = 0.0_f64;
    for (axis, mat) in v_sub.iter().enumerate() {
        let mut max_herm_err = 0.0_f64;
        for i in 0..d {
            for j in i..d {
                let err = (mat[(i, j)] - mat[(j, i)].conj()).norm();
                if !err.is_finite() {
                    return Err(numerical(format!(
                        "transport subspace: non-finite Hermiticity defect in V_{axis}"
                    )));
                }
                if err > max_herm_err {
                    max_herm_err = err;
                }
            }
        }
        if max_herm_err > herm_tol {
            return Err(input(format!(
                "transport subspace: V_{axis} violates Hermiticity (max |V - V^H| = {max_herm_err:.3e} > {herm_tol:.3e})"
            )));
        }
        global_max_herm_err = global_max_herm_err.max(max_herm_err);
    }

    let trace_scale = ((d as f64) * scale * scale).max(1.0);
    let imag_tol = MAX_SUBSPACE_TRACE_IMAG_TOL_AU * trace_scale;
    let mut raw = [[0.0_f64; 3]; 3];
    let mut max_trace_imag_au = 0.0_f64;
    for a in 0..3 {
        for b in 0..3 {
            let mut tr_re = 0.0_f64;
            let mut tr_im = 0.0_f64;
            for i in 0..d {
                for j in 0..d {
                    let prod = v_sub[a][(i, j)] * v_sub[b][(j, i)];
                    tr_re += prod.re;
                    tr_im += prod.im;
                }
            }
            if !tr_re.is_finite() || !tr_im.is_finite() {
                return Err(numerical(format!(
                    "transport subspace: non-finite Tr[V_{a} V_{b}]"
                )));
            }
            let imag_abs = tr_im.abs();
            if imag_abs > imag_tol {
                return Err(numerical(format!(
                    "transport subspace: Tr[V_{a} V_{b}] has non-negligible imaginary part {tr_im:.3e} (limit {imag_tol:.3e})"
                )));
            }
            max_trace_imag_au = max_trace_imag_au.max(imag_abs);
            raw[a][b] = tr_re;
        }
    }

    let mut w = raw;
    let mut max_asymmetry_au = 0.0_f64;
    for a in 0..3 {
        for b in (a + 1)..3 {
            let asym = (raw[a][b] - raw[b][a]).abs();
            if asym > imag_tol {
                return Err(numerical(format!(
                    "transport subspace: Tr[V_{a} V_{b}] asymmetry {asym:.3e} exceeds {imag_tol:.3e}"
                )));
            }
            max_asymmetry_au = max_asymmetry_au.max(asym);
            let avg = 0.5 * (raw[a][b] + raw[b][a]);
            w[a][b] = avg;
            w[b][a] = avg;
        }
    }

    let w_mat = mat3_to_real_matrix(&w)?;
    let (evals, _) = symmetric_eigh(&w_mat).map_err(numerical)?;
    let min_ev = evals[0];
    let max_ev = evals[2];
    let psd_tol = MAX_SUBSPACE_PSD_TOL * max_ev.abs().max(1.0);
    if !min_ev.is_finite() || !max_ev.is_finite() || min_ev < -psd_tol {
        return Err(numerical(format!(
            "transport subspace: velocity trace tensor W failed PSD audit (lambda_min = {min_ev:.3e}, lambda_max = {max_ev:.3e}, tol = -{psd_tol:.3e})"
        )));
    }

    Ok(SubspaceVelocityTraceDiagnostics {
        tensor: w,
        dimension: d,
        max_hermiticity_err_au: global_max_herm_err,
        max_trace_imag_au,
        max_asymmetry_au,
        min_eigenvalue_au: min_ev,
        max_eigenvalue_au: max_ev,
    })
}

/// Compute the basis-invariant degenerate-subspace velocity trace tensor
/// `W_{ab} = Re Tr[V_a V_b]` (`(Ha * Bohr)^2`) after fail-closed Hermiticity,
/// imaginary-trace, symmetry, and PSD verification.
///
/// See [`subspace_velocity_trace_tensor_detailed`] for full diagnostics and
/// Level-1 Lean 4 guarantees. Standalone Deferred Item B building block only;
/// does NOT relax any existing T1 `PointStatus::DegenerateStates` guard.
pub fn subspace_velocity_trace_tensor(
    v_sub: &[ComplexMatrix; 3],
) -> Result<[[f64; 3]; 3], ResponseError> {
    Ok(subspace_velocity_trace_tensor_detailed(v_sub)?.tensor)
}

/// Opt-in Deferred Item B helper: accumulate symmetric 3x3 Onsager transport
/// moments `L_0, L_1, L_2` from basis-invariant degenerate-subspace velocity
/// trace tensors `W_{ab} = Re Tr[V_a V_b]`.
///
/// Each term is `(w_tensor, delta_ha, weight)` with `delta_ha = e_cluster - mu`
/// and `weight = w_k * (-df/de) >= 0`. Does NOT modify or relax any T1 default
/// path or `PointStatus::DegenerateStates` guard.
pub fn accumulate_subspace_onsager(
    terms: &[([[f64; 3]; 3], f64, f64)],
    prefactor: f64,
) -> Result<OnsagerMomentsAu, ResponseError> {
    if !prefactor.is_finite() || prefactor <= 0.0 {
        return Err(input(
            "transport subspace: moment prefactor must be finite and positive",
        ));
    }
    let mut l0 = [[0.0_f64; 3]; 3];
    let mut l1 = [[0.0_f64; 3]; 3];
    let mut l2 = [[0.0_f64; 3]; 3];
    for &(w_tensor, delta, weight) in terms {
        if !delta.is_finite() || !weight.is_finite() || weight < 0.0 {
            return Err(input(
                "transport subspace: non-finite energy offset or negative thermal weight",
            ));
        }
        let mut max_abs = 0.0_f64;
        for row in &w_tensor {
            for &val in row {
                if !val.is_finite() {
                    return Err(input(
                        "transport subspace: non-finite entry in velocity trace tensor",
                    ));
                }
                max_abs = max_abs.max(val.abs());
            }
        }
        let sym_tol = 1e-12 * max_abs.max(1.0);
        for (a, b) in [(0, 1), (0, 2), (1, 2)] {
            let asym = (w_tensor[a][b] - w_tensor[b][a]).abs();
            if asym > sym_tol {
                return Err(input(format!(
                    "transport subspace: velocity trace tensor is asymmetric (|W_{a}{b} - W_{b}{a}| = {asym:.3e} > {sym_tol:.3e})"
                )));
            }
        }
        if weight == 0.0 {
            continue;
        }
        let w0 = weight;
        let w1 = weight * delta;
        let w2 = w1 * delta;
        for a in 0..3 {
            for b in a..3 {
                let wab = 0.5 * (w_tensor[a][b] + w_tensor[b][a]);
                l0[a][b] += w0 * wab;
                l1[a][b] += w1 * wab;
                l2[a][b] += w2 * wab;
            }
        }
    }
    for a in 0..3 {
        for b in a..3 {
            l0[a][b] *= prefactor;
            l1[a][b] *= prefactor;
            l2[a][b] *= prefactor;
            if a != b {
                l0[b][a] = l0[a][b];
                l1[b][a] = l1[a][b];
                l2[b][a] = l2[a][b];
            }
        }
    }
    Ok(OnsagerMomentsAu { l0, l1, l2 })
}

/// Opt-in Deferred Item B solver: assemble basis-invariant Onsager moments
/// `L_0, L_1, L_2`, solve `L_0 X = L_1` via Cholesky factorization, and compute
/// the Schur complement `K = T * kappa_e / tau` directly via the Lean-verified
/// Hermitian squared-trace identity (`BaandiMath.Transport.subspaceSchurComplement_psd`).
///
/// Explicitly opt-in T2 building block only: MUST NOT be used to relax T1's
/// default fail-closed `PointStatus::DegenerateStates` guard until Deferred Item B
/// Exit Gates 2 and 3 (independent near-VBM p-type MgO verification) pass.
pub fn solve_subspace_crta(
    clusters: &[SubspaceClusterTerm],
    volume_bohr3: f64,
    mu_ha: f64,
    kbt_ha: f64,
    singular_rcond: f64,
) -> Result<Result<OnsagerSolutionAu, SingularL0Info>, ResponseError> {
    if !volume_bohr3.is_finite() || volume_bohr3 <= 0.0 {
        return Err(input(
            "transport subspace: cell volume must be finite and positive",
        ));
    }
    if !mu_ha.is_finite() || !kbt_ha.is_finite() || kbt_ha <= 0.0 {
        return Err(input(
            "transport subspace: chemical potential must be finite and k_B T > 0",
        ));
    }
    let prefactor = 2.0 / volume_bohr3;
    let mut trace_terms = Vec::with_capacity(clusters.len());
    for cluster in clusters {
        let energy = cluster.energy_ha;
        let kw = cluster.k_weight;
        if !energy.is_finite() || !kw.is_finite() || kw < 0.0 {
            return Err(input(
                "transport subspace: cluster energy must be finite and k_weight >= 0",
            ));
        }
        let w_tensor = subspace_velocity_trace_tensor(&cluster.velocity_matrices)?;
        let delta = cluster.energy_ha - mu_ha;
        let weight = cluster.k_weight * minus_df_de_au(delta, kbt_ha);
        trace_terms.push((w_tensor, delta, weight));
    }
    let moments = accumulate_subspace_onsager(&trace_terms, prefactor)?;
    let mut solution = match solve_onsager_moments(moments, singular_rcond)? {
        Ok(sol) => sol,
        Err(singular) => return Ok(Err(singular)),
    };

    // Accumulate Schur complement K = (2 / Omega) sum_c w_c (-df/de)_c Re Tr[R_{c,a} R_{c,b}]
    // where R_{c,a} = delta_c V_{c,a} - sum_g X_{g,a} V_{c,g} is Hermitian, matching
    // `BaandiMath.Transport.subspaceSchurComplement_psd` without L_2 - L_1 X cancellation.
    let x_ha = solution.x_ha;
    let mut raw_k = [[0.0_f64; 3]; 3];
    for (cluster, &(_, delta, weight)) in clusters.iter().zip(trace_terms.iter()) {
        if weight == 0.0 {
            continue;
        }
        let d = cluster.velocity_matrices[0].rows();
        let mut r_sub = [
            ComplexMatrix::zeros(d, d).map_err(numerical)?,
            ComplexMatrix::zeros(d, d).map_err(numerical)?,
            ComplexMatrix::zeros(d, d).map_err(numerical)?,
        ];
        for (a, r_mat) in r_sub.iter_mut().enumerate() {
            for i in 0..d {
                for j in 0..d {
                    let mut val = cluster.velocity_matrices[a][(i, j)] * delta;
                    for (v_g, x_g) in cluster.velocity_matrices.iter().zip(x_ha.iter()) {
                        val -= v_g[(i, j)] * x_g[a];
                    }
                    r_mat[(i, j)] = val;
                }
            }
        }
        let w_res = subspace_velocity_trace_tensor(&r_sub)?;
        for a in 0..3 {
            for b in 0..3 {
                raw_k[a][b] += weight * w_res[a][b];
            }
        }
    }
    for row in &mut raw_k {
        for val in row {
            *val *= prefactor;
        }
    }
    let mut max_asym = 0.0_f64;
    let mut schur_k_au = raw_k;
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        max_asym = max_asym.max((raw_k[i][j] - raw_k[j][i]).abs());
        let avg = 0.5 * (raw_k[i][j] + raw_k[j][i]);
        schur_k_au[i][j] = avg;
        schur_k_au[j][i] = avg;
    }
    if schur_k_au.iter().flatten().any(|v| !v.is_finite()) {
        return Err(numerical(
            "transport subspace: non-finite Schur squared-trace tensor",
        ));
    }
    let k_mat = mat3_to_real_matrix(&schur_k_au)?;
    let (k_evals, _) = symmetric_eigh(&k_mat).map_err(numerical)?;
    solution.schur_k_au = schur_k_au;
    solution.schur_max_asymmetry_au = max_asym;
    solution.schur_min_eigenvalue_au = k_evals[0];

    Ok(Ok(solution))
}
