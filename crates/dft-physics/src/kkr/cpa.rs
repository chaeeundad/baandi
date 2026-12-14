//! Single-site Coherent Potential Approximation (CPA) self-consistency solver
//! (WS2: cpa-solver, Issue #221).
//!
//! Independently derived from published single-site CPA theory:
//! - P. Soven, *Phys. Rev.* **156**, 809 (1967)
//! - B. Velický, S. Kirkpatrick, and H. Ehrenreich, *Phys. Rev.* **175**, 747 (1968)
//! - B. L. Györffy, *Phys. Rev. B* **5**, 2382 (1972)
//! - R. Mills and P. Ratanavararaksa, *Phys. Rev. B* **18**, 5291 (1978)
//! - A. Gonis and W. H. Butler, *Multiple Scattering in Solids* (Springer, 2000)
//!
//! ## Conventions and Sign Structure
//!
//! All quantities use Hartree atomic units and the frozen `lmmax x lmmax` row-major
//! real-spherical-harmonic layout defined in [`super::conventions`].
//!
//! For retarded complex energies `z = E + i eta` with `eta = Im(z) > 0`:
//! - The site-diagonal scattering-path operator is
//!   `tau_eff(z) = (1 / N_k) sum_k [ t_eff(z)^{-1} - G^0(k; z) ]^{-1}`.
//! - Defining the effective-medium cavity (interactor) matrix
//!   `Delta = t_eff^{-1} - tau_eff^{-1}`, replacing site `0` by species `alpha`
//!   gives the embedded component scattering-path operator
//!   `tau_alpha = [ t_alpha^{-1} - Delta ]^{-1} = [ t_alpha^{-1} - t_eff^{-1} + tau_eff^{-1} ]^{-1}`.
//! - Factoring `t_alpha` out yields the singularity-free form valid even when `t_alpha`
//!   is singular or zero (e.g., an empty-sphere component):
//!   `W = t_eff^{-1} (tau_eff - t_eff)`,
//!   `M_alpha = t_eff + (t_eff - t_alpha) W`,
//!   `tau_alpha = tau_eff M_alpha^{-1} t_alpha`.
//! - The single-site CPA self-consistency condition is
//!   `tau_bar = sum_alpha c_alpha tau_alpha = tau_eff`.
//! - The Mills-Ratanavararaksa / Györffy-Stocks fixed-point map is
//!   `(t_eff_new)^{-1} = t_eff^{-1} + tau_bar^{-1} - tau_eff^{-1} = t_eff^{-1} + delta_t_inv`,
//!   where `delta_t_inv = tau_bar^{-1} (tau_eff - tau_bar) tau_eff^{-1}` avoids
//!   catastrophic cancellation near convergence, giving
//!   `t_eff_new = [ I + t_eff delta_t_inv ]^{-1} t_eff`.
//!   Damping with `mixing_alpha in (0, 1]` updates in `t^{-1}` space:
//!   `t_eff^{(k+1)} = [ I + mixing_alpha * t_eff^{(k)} delta_t_inv ]^{-1} t_eff^{(k)}`,
//!   which preserves Herglotz causality on the upper half-plane.
//! - Retarded causality sign convention (`Im(z) > 0`): causal scattering-path
//!   operators satisfy `Im(tau_{LL}(z)) <= 0` on the diagonal, corresponding to
//!   non-negative channel spectral weight `-(1 / pi) Im(tau_{LL}(z)) >= 0`.

use std::f64::consts::PI;

use nalgebra::DMatrix;
use num_complex::Complex64;

use super::conventions::{
    ComplexEnergy, KkrConventions, KkrError, SingleSiteScatterer, SiteTMatrix, TauIntegrator,
    lmmax_for,
};
use super::scalar_rel::{ScalarRelativisticScatterer, ValenceRelativityMode};
use super::scattering::SphericalMuffinTinPotential;
use super::tau_dos::BrillouinZoneTau;

/// Tolerance for verifying that component concentrations sum to 1.0.
pub const CONCENTRATION_SUM_TOL: f64 = 1e-12;

/// Small numerical roundoff slack allowed when checking `Im(tau_{LL}) <= 0`.
const CAUSALITY_IMAG_TOL: f64 = 1e-12;

/// Tolerance for physical ASA sphere DOS causality check (`dos >= -ASA_DOS_CAUSALITY_TOL`).
const ASA_DOS_CAUSALITY_TOL: f64 = 1e-9;

/// Opt-in dual-start (`ATA` vs `VCA`) CPA branch-uniqueness configuration.
///
/// Default is disabled (`dual_start_check: false`, `dual_start_tol: 1e-6`) so existing
/// callers remain bit-identical.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CpaDualStartConfig {
    /// When true, solve CPA from both ATA (`sum_a c_a t_a`) and VCA (`(sum_a c_a t_a^-1)^-1`)
    /// initial guesses and fail closed with [`KkrError::CpaNonUniqueSolution`] if they converge
    /// to distinct fixed points exceeding `dual_start_tol`.
    pub dual_start_check: bool,
    /// Elementwise infinity-norm tolerance comparing converged ATA and VCA fixed points
    /// (`t_eff` and `tau_eff`).
    pub dual_start_tol: f64,
}

impl Default for CpaDualStartConfig {
    fn default() -> Self {
        Self {
            dual_start_check: false,
            dual_start_tol: 1e-6,
        }
    }
}

impl CpaDualStartConfig {
    /// Construct a validated dual-start configuration.
    pub fn new(dual_start_check: bool, dual_start_tol: f64) -> Result<Self, KkrError> {
        if !dual_start_tol.is_finite() || dual_start_tol <= 0.0 {
            return Err(KkrError::InvalidInput(format!(
                "CpaDualStartConfig::dual_start_tol must be finite and > 0, got {dual_start_tol}"
            )));
        }
        Ok(Self {
            dual_start_check,
            dual_start_tol,
        })
    }

    /// Enable dual-start checking with the default tolerance (`1e-6`).
    pub const fn enabled() -> Self {
        Self {
            dual_start_check: true,
            dual_start_tol: 1e-6,
        }
    }

    /// Validate fields fail-closed.
    pub fn validate(&self) -> Result<(), KkrError> {
        if !self.dual_start_tol.is_finite() || self.dual_start_tol <= 0.0 {
            return Err(KkrError::InvalidInput(format!(
                "CpaDualStartConfig::dual_start_tol must be finite and > 0, got {}",
                self.dual_start_tol
            )));
        }
        Ok(())
    }
}

/// Borrowed alloy component input for ASA sphere-integrated CPA DOS evaluation
/// (supports both non-relativistic and Koelling-Harmon scalar-relativistic valence modes).
pub struct AsaCpaComponent<'a> {
    /// Human-readable species label (e.g. `"Cu"`, `"Ni"`).
    pub label: String,
    /// Atomic concentration `c_alpha in [0, 1]`.
    pub concentration: f64,
    /// Atomic number `Z >= 0` (used by scalar-relativistic valence scattering validation).
    pub atomic_number_z: f64,
    /// Spherical ASA muffin-tin potential on the component radial grid.
    pub potential: &'a SphericalMuffinTinPotential,
}

impl<'a> AsaCpaComponent<'a> {
    /// Construct a validated ASA CPA DOS component.
    pub fn new(
        label: impl Into<String>,
        concentration: f64,
        atomic_number_z: f64,
        potential: &'a SphericalMuffinTinPotential,
    ) -> Result<Self, KkrError> {
        if !concentration.is_finite() || !(0.0..=1.0).contains(&concentration) {
            return Err(KkrError::InvalidInput(format!(
                "component concentration must be finite and in [0, 1], got {concentration}"
            )));
        }
        if !atomic_number_z.is_finite() || atomic_number_z < 0.0 {
            return Err(KkrError::InvalidInput(format!(
                "component atomic_number_z must be finite and >= 0, got {atomic_number_z}"
            )));
        }
        Ok(Self {
            label: label.into(),
            concentration,
            atomic_number_z,
            potential,
        })
    }
}

/// Species- and `l`-resolved on-site ASA sphere DOS at a single complex energy point.
#[derive(Clone, Debug, PartialEq)]
pub struct AsaCpaDosComponentPoint {
    /// Species label.
    pub label: String,
    /// Atomic concentration `c_alpha`.
    pub concentration: f64,
    /// Species-resolved ASA sphere DOS `sum_l dos_by_l_per_ha[l]` in `states / (Ha * site)`.
    pub total_dos_per_ha: f64,
    /// Angular-momentum-resolved ASA sphere DOS `l = 0..=lmax` in `states / (Ha * site)`.
    pub dos_by_l_per_ha: Vec<f64>,
}

/// Concentration-averaged and component-resolved on-site ASA sphere CPA DOS at a single
/// complex energy `z = E + i eta` (Hartree atomic units).
#[derive(Clone, Debug, PartialEq)]
pub struct AsaCpaDosPoint {
    /// Real energy `E` in Hartree relative to `conventions.v_mtz_ha`.
    pub energy_ha: f64,
    /// Absolute real energy `E + conventions.v_mtz_ha` in Hartree.
    pub energy_abs_ha: f64,
    /// Retarded broadening `eta > 0` in Hartree.
    pub eta_ha: f64,
    /// Concentration-averaged total ASA sphere DOS `sum_alpha c_alpha * comp.total_dos_per_ha`.
    pub total_dos_per_ha: f64,
    /// Concentration-averaged `l`-resolved ASA sphere DOS `l = 0..=lmax`.
    pub dos_by_l_per_ha: Vec<f64>,
    /// Per-component ASA sphere DOS contributions (same order as input components).
    pub components: Vec<AsaCpaDosComponentPoint>,
    /// Number of CPA self-consistency iterations executed at this energy point.
    pub cpa_iterations: usize,
    /// Final converged CPA t-matrix infinity residual.
    pub cpa_t_residual: f64,
    /// Final converged CPA tau-matrix infinity residual.
    pub cpa_tau_residual: f64,
}

/// Single alloy species entering the single-site CPA average.
#[derive(Clone, Debug, PartialEq)]
pub struct CpaComponent {
    /// Human-readable species label (e.g., `"Cu"`, `"Ni"`, `"Vac"`).
    pub label: String,
    /// Atomic concentration `c_alpha in [0, 1]`.
    pub concentration: f64,
    /// Single-site scattering t-matrix `t_alpha(z)` at the target energy `z`.
    pub t_matrix: SiteTMatrix,
}

impl CpaComponent {
    /// Construct a validated CPA component.
    pub fn new(
        label: impl Into<String>,
        concentration: f64,
        t_matrix: SiteTMatrix,
    ) -> Result<Self, KkrError> {
        if !concentration.is_finite() || concentration < 0.0 || concentration > 1.0 {
            return Err(KkrError::InvalidInput(format!(
                "component concentration must be finite and in [0, 1], got {concentration}"
            )));
        }
        Ok(Self {
            label: label.into(),
            concentration,
            t_matrix,
        })
    }
}

/// Borrowed alloy species backed by a [`SingleSiteScatterer`] trait object.
pub struct ScattererComponent<'a> {
    /// Human-readable species label.
    pub label: String,
    /// Atomic concentration `c_alpha in [0, 1]`.
    pub concentration: f64,
    /// Single-site scatterer evaluated at complex energy `z`.
    pub scatterer: &'a dyn SingleSiteScatterer,
}

impl<'a> ScattererComponent<'a> {
    /// Construct a validated scatterer-backed CPA component.
    pub fn new(
        label: impl Into<String>,
        concentration: f64,
        scatterer: &'a dyn SingleSiteScatterer,
    ) -> Result<Self, KkrError> {
        if !concentration.is_finite() || concentration < 0.0 || concentration > 1.0 {
            return Err(KkrError::InvalidInput(format!(
                "component concentration must be finite and in [0, 1], got {concentration}"
            )));
        }
        Ok(Self {
            label: label.into(),
            concentration,
            scatterer,
        })
    }
}

/// Borrowed alloy species backed by a native [`SphericalMuffinTinPotential`].
pub struct MuffinTinCpaComponent<'a> {
    /// Human-readable species label (e.g., `"Al"`, `"Mg"`).
    pub label: String,
    /// Atomic concentration `c_alpha in [0, 1]`.
    pub concentration: f64,
    /// Native spherical muffin-tin potential evaluated on a radial grid.
    pub potential: &'a SphericalMuffinTinPotential,
}

impl<'a> MuffinTinCpaComponent<'a> {
    /// Construct a validated muffin-tin CPA component.
    pub fn new(
        label: impl Into<String>,
        concentration: f64,
        potential: &'a SphericalMuffinTinPotential,
    ) -> Result<Self, KkrError> {
        if !concentration.is_finite() || !(0.0..=1.0).contains(&concentration) {
            return Err(KkrError::InvalidInput(format!(
                "component concentration must be finite and in [0, 1], got {concentration}"
            )));
        }
        Ok(Self {
            label: label.into(),
            concentration,
            potential,
        })
    }
}

/// Numerical control parameters for single-site CPA self-consistency.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CpaConfig {
    /// Maximum number of self-consistency iterations before failing closed.
    pub max_iterations: usize,
    /// Convergence tolerance applied to both `t_residual_inf` and `tau_residual_inf`.
    pub tolerance: f64,
    /// Mixing parameter `alpha in (0, 1]` applied to the `t^{-1}` fixed-point update.
    pub mixing_alpha: f64,
    /// If true, assert retarded causality (`Im(tau_{LL}) <= 0` within `1e-12`) for
    /// `tau_eff` and every component `tau_alpha` at every iteration.
    pub check_causality: bool,
}

impl Default for CpaConfig {
    fn default() -> Self {
        Self {
            max_iterations: 200,
            tolerance: 1e-10,
            mixing_alpha: 0.5,
            check_causality: true,
        }
    }
}

/// Converged single-site CPA effective medium and species-resolved path operators.
#[derive(Clone, Debug, PartialEq)]
pub struct CpaSolution {
    /// Self-consistent effective-medium single-site t-matrix `t_eff(z)`.
    pub t_eff: SiteTMatrix,
    /// Self-consistent site-diagonal scattering-path operator `tau_eff(z)` (`lmmax x lmmax`, row-major).
    pub tau_eff: Vec<Complex64>,
    /// Species-resolved embedded scattering-path operators `tau_alpha(z)` (same order as `components`).
    pub component_taus: Vec<Vec<Complex64>>,
    /// Number of CPA iterations executed.
    pub iterations: usize,
    /// Elementwise infinity-norm `max_{i,j} |t_eff_new[i,j] - t_eff[i,j]|` of the unmixed update.
    pub t_residual_inf: f64,
    /// Elementwise infinity-norm `max_{i,j} |(sum_alpha c_alpha tau_alpha - tau_eff)[i,j]|`.
    pub tau_residual_inf: f64,
    /// True when both residuals satisfied `<= config.tolerance`.
    pub converged: bool,
}

impl CpaSolution {
    /// Per-spin total spectral trace `-(1 / pi) Im Tr(tau_eff)` in `states / (Ha * spin * site)`.
    pub fn total_spectral_weight(&self) -> Result<f64, KkrError> {
        spectral_weight_from_tau(&self.tau_eff, self.t_eff.lmmax)
    }

    /// Per-spin species-resolved spectral traces `-(1 / pi) Im Tr(tau_alpha)`.
    pub fn component_spectral_weights(&self) -> Result<Vec<f64>, KkrError> {
        self.component_taus
            .iter()
            .map(|tau| spectral_weight_from_tau(tau, self.t_eff.lmmax))
            .collect()
    }
}

/// Single energy point of a single-site KKR-CPA calculation combining the converged
/// effective medium, stationary CPA Lloyd DOS, species-resolved spectral traces, and
/// convergence residuals (Hartree atomic units).
#[derive(Clone, Debug, PartialEq)]
pub struct CpaDosPoint {
    /// Real energy `E` in Hartree relative to `v_mtz_ha`.
    pub energy_ha: f64,
    /// Retarded broadening `eta > 0` in Hartree (`z = E + i eta`).
    pub eta_ha: f64,
    /// Free-electron empty-lattice DOS `n_0(z)` in `states / (Ha * cell)` (with spin factor).
    pub free_dos_per_ha: f64,
    /// Stationary CPA Lloyd correction `Delta n_CPA(z)` in `states / (Ha * cell)`.
    pub delta_dos_per_ha: f64,
    /// Total CPA Lloyd DOS `n_CPA(z) = n_0(z) + Delta n_CPA(z)` in `states / (Ha * cell)`.
    pub total_dos_per_ha: f64,
    /// Spin-normalized effective-medium spectral trace `-(s_spin / pi) Im Tr(tau_eff)`
    /// in `states / (Ha * cell)`.
    pub total_spectral_weight: f64,
    /// Spin-normalized species-resolved spectral traces `-(s_spin / pi) Im Tr(tau_alpha)`
    /// (same order as `components`).
    pub component_spectral_weights: Vec<f64>,
    /// Converged CPA effective-medium solution carrying residuals and path operators.
    pub solution: CpaSolution,
}

/// Compute the per-spin spectral trace `-(1 / pi) Im Tr(tau)` from an `lmmax x lmmax`
/// row-major scattering-path operator matrix.
pub fn spectral_weight_from_tau(tau: &[Complex64], lmmax: usize) -> Result<f64, KkrError> {
    if tau.len() != lmmax * lmmax {
        return Err(KkrError::DimensionMismatch {
            expected: lmmax * lmmax,
            got: tau.len(),
        });
    }
    let mut im_trace = 0.0_f64;
    for i in 0..lmmax {
        let diag = tau[i * lmmax + i];
        if !diag.re.is_finite() || !diag.im.is_finite() {
            return Err(KkrError::NonFinite(
                "tau diagonal contains non-finite value".into(),
            ));
        }
        im_trace += diag.im;
    }
    Ok(-im_trace / PI)
}

fn canonical_component_order(components: &[CpaComponent]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..components.len()).collect();
    order.sort_by(|&a, &b| {
        components[a]
            .label
            .cmp(&components[b].label)
            .then_with(|| a.cmp(&b))
    });
    order
}

/// Compute the Average T-Matrix Approximation (ATA) initial guess
/// `t_ATA = sum_alpha c_alpha t_alpha`.
///
/// If a component has exact pure-endpoint concentration `c_alpha == 1.0`, or if all
/// active (`c_alpha > 0`) components share identical `t_matrix` entries, that matrix
/// is returned directly without floating-point rounding.
pub fn average_t_matrix(components: &[CpaComponent]) -> Result<SiteTMatrix, KkrError> {
    let lmax = validate_components(components, None)?;
    let lmmax = lmmax_for(lmax);

    if let Some(first) = components.iter().find(|c| c.concentration > 0.0)
        && components
            .iter()
            .filter(|c| c.concentration > 0.0)
            .all(|c| c.t_matrix.data == first.t_matrix.data)
    {
        return Ok(first.t_matrix.clone());
    }

    let mut data = vec![Complex64::new(0.0, 0.0); lmmax * lmmax];
    for &idx in &canonical_component_order(components) {
        let comp = &components[idx];
        if comp.concentration == 0.0 {
            continue;
        }
        let weight = comp.concentration;
        for (dst, &src) in data.iter_mut().zip(comp.t_matrix.data.iter()) {
            *dst += src * weight;
        }
    }
    SiteTMatrix::from_dense(lmax, data)
}

/// Compute the inverse-t Virtual Crystal Approximation (VCA) initial guess
/// `t_VCA = (sum_alpha c_alpha t_alpha^{-1})^{-1}`.
///
/// If all active (`c_alpha > 0`) components share identical `t_matrix` entries, that matrix
/// is returned directly without floating-point rounding. Fails closed with
/// [`KkrError::SingularMatrix`] if any active `t_alpha` or the weighted sum of inverses is
/// singular.
pub fn vca_t_matrix(components: &[CpaComponent]) -> Result<SiteTMatrix, KkrError> {
    let lmax = validate_components(components, None)?;
    let lmmax = lmmax_for(lmax);

    if let Some(first) = components.iter().find(|c| c.concentration > 0.0)
        && components
            .iter()
            .filter(|c| c.concentration > 0.0)
            .all(|c| c.t_matrix.data == first.t_matrix.data)
    {
        return Ok(first.t_matrix.clone());
    }

    let identity = DMatrix::<Complex64>::identity(lmmax, lmmax);
    let mut inv_avg = DMatrix::<Complex64>::zeros(lmmax, lmmax);
    for &idx in &canonical_component_order(components) {
        let comp = &components[idx];
        if comp.concentration == 0.0 {
            continue;
        }
        let t_mat = row_major_to_dmatrix(&comp.t_matrix.data, lmmax)?;
        let t_inv = solve_linear(
            &t_mat,
            &identity,
            &format!("VCA t_alpha inverse for component '{}'", comp.label),
        )?;
        inv_avg += t_inv * Complex64::new(comp.concentration, 0.0);
    }
    let t_vca = solve_linear(&inv_avg, &identity, "VCA inverse-averaged t-matrix")?;
    SiteTMatrix::from_dense(lmax, dmatrix_to_row_major(&t_vca))
}

/// Compute the embedded single-site scattering-path operator `tau_alpha` for a species
/// with t-matrix `t_alpha` embedded in an effective medium `(t_eff, tau_eff)`.
///
/// Uses the inverse-safe identity (valid even if `t_alpha` is singular or zero):
/// `tau_alpha = tau_eff [ t_eff + (t_eff - t_alpha) t_eff^{-1} (tau_eff - t_eff) ]^{-1} t_alpha`.
pub fn embed_component_tau(
    t_alpha: &SiteTMatrix,
    t_eff: &SiteTMatrix,
    tau_eff: &[Complex64],
) -> Result<Vec<Complex64>, KkrError> {
    if t_alpha.lmax != t_eff.lmax || t_alpha.lmmax != t_eff.lmmax {
        return Err(KkrError::DimensionMismatch {
            expected: t_eff.lmmax,
            got: t_alpha.lmmax,
        });
    }
    let n = t_eff.lmmax;
    let t_alpha_mat = row_major_to_dmatrix(&t_alpha.data, n)?;
    let t_eff_mat = row_major_to_dmatrix(&t_eff.data, n)?;
    let tau_eff_mat = row_major_to_dmatrix(tau_eff, n)?;

    if max_abs_entry(&(&t_eff_mat - &t_alpha_mat)) == 0.0 {
        return Ok(tau_eff.to_vec());
    }

    let w_mat = solve_linear(&t_eff_mat, &(&tau_eff_mat - &t_eff_mat), "t_eff")?;
    let m_alpha = &t_eff_mat + (&t_eff_mat - &t_alpha_mat) * &w_mat;
    let y_alpha = solve_linear(&m_alpha, &t_alpha_mat, "embedded impurity matrix")?;
    let tau_alpha = &tau_eff_mat * &y_alpha;
    Ok(dmatrix_to_row_major(&tau_alpha))
}

/// Solve the single-site CPA self-consistency equations at complex energy `z`
/// using pre-evaluated species `SiteTMatrix` values, starting from the ATA guess.
pub fn solve_cpa<T: TauIntegrator + ?Sized>(
    z: ComplexEnergy,
    components: &[CpaComponent],
    integrator: &T,
    config: &CpaConfig,
) -> Result<CpaSolution, KkrError> {
    validate_config(config)?;
    let _lmax = validate_components(components, Some(integrator.lmax()))?;
    let t_eff_init = average_t_matrix(components)?;
    solve_cpa_from_initial(z, components, integrator, config, &t_eff_init)
}

/// Solve the single-site CPA self-consistency equations starting from an explicit
/// initial effective-medium t-matrix `initial_t_eff`.
pub fn solve_cpa_from_initial<T: TauIntegrator + ?Sized>(
    z: ComplexEnergy,
    components: &[CpaComponent],
    integrator: &T,
    config: &CpaConfig,
    initial_t_eff: &SiteTMatrix,
) -> Result<CpaSolution, KkrError> {
    validate_config(config)?;
    let lmax = validate_components(components, Some(integrator.lmax()))?;
    let lmmax = lmmax_for(lmax);
    if initial_t_eff.lmax != lmax || initial_t_eff.lmmax != lmmax {
        return Err(KkrError::DimensionMismatch {
            expected: lmmax,
            got: initial_t_eff.lmmax,
        });
    }

    let t_mats: Vec<DMatrix<Complex64>> = components
        .iter()
        .map(|c| row_major_to_dmatrix(&c.t_matrix.data, lmmax))
        .collect::<Result<_, _>>()?;

    let mut t_eff_mat = row_major_to_dmatrix(&initial_t_eff.data, lmmax)?;
    if let Some(proj_data) = integrator.project_site_matrix(&dmatrix_to_row_major(&t_eff_mat)) {
        t_eff_mat = row_major_to_dmatrix(&proj_data, lmmax)?;
    }
    let identity = DMatrix::<Complex64>::identity(lmmax, lmmax);

    let mut last_residual = f64::INFINITY;

    for iter in 1..=config.max_iterations {
        let t_eff_site = SiteTMatrix::from_dense(lmax, dmatrix_to_row_major(&t_eff_mat))?;
        let tau_eff_vec = integrator.integrate_tau(z, &t_eff_site)?;
        let tau_eff_mat = row_major_to_dmatrix(&tau_eff_vec, lmmax)?;

        if config.check_causality {
            check_retarded_causality(&tau_eff_mat, "tau_eff")?;
        }

        // W = t_eff^{-1} (tau_eff - t_eff)
        let w_mat = solve_linear(&t_eff_mat, &(&tau_eff_mat - &t_eff_mat), "t_eff")?;

        let mut component_taus = Vec::with_capacity(components.len());
        let mut tau_alpha_mats = Vec::with_capacity(components.len());

        for (idx, comp) in components.iter().enumerate() {
            let diff_t = &t_eff_mat - &t_mats[idx];
            let tau_alpha_mat = if max_abs_entry(&diff_t) == 0.0 {
                tau_eff_mat.clone()
            } else {
                // M_alpha = t_eff + (t_eff - t_alpha) W;  tau_alpha = tau_eff M_alpha^{-1} t_alpha
                let m_alpha = &t_eff_mat + &diff_t * &w_mat;
                let y_alpha = solve_linear(
                    &m_alpha,
                    &t_mats[idx],
                    &format!("CPA impurity matrix for component '{}'", comp.label),
                )?;
                &tau_eff_mat * &y_alpha
            };

            ensure_finite(&tau_alpha_mat, &format!("tau_alpha('{}')", comp.label))?;
            if config.check_causality {
                check_retarded_causality(&tau_alpha_mat, &format!("tau_alpha('{}')", comp.label))?;
            }

            component_taus.push(dmatrix_to_row_major(&tau_alpha_mat));
            tau_alpha_mats.push(tau_alpha_mat);
        }

        let mut tau_bar_mat = DMatrix::<Complex64>::zeros(lmmax, lmmax);
        for &idx in &canonical_component_order(components) {
            let c_w = components[idx].concentration;
            if c_w > 0.0 {
                tau_bar_mat += &tau_alpha_mats[idx] * Complex64::new(c_w, 0.0);
            }
        }

        // Soven residual: ||sum_alpha c_alpha tau_alpha - tau_eff||_inf
        let delta_tau = &tau_eff_mat - &tau_bar_mat;
        let tau_residual_inf = max_abs_entry(&delta_tau);

        // Mills-Ratanavararaksa / Györffy-Stocks fixed-point map:
        // (t_eff_new)^{-1} = t_eff^{-1} + tau_bar^{-1} - tau_eff^{-1}
        //                  = t_eff^{-1} + tau_bar^{-1} (tau_eff - tau_bar) tau_eff^{-1}
        // => t_eff_new = [I + t_eff * delta_t_inv]^{-1} t_eff.
        let u_mat = solve_linear(&tau_bar_mat, &delta_tau, "tau_bar (CPA average tau)")?;
        let tau_eff_inv = solve_linear(&tau_eff_mat, &identity, "tau_eff")?;
        let delta_t_inv = &u_mat * &tau_eff_inv;
        let t_eff_delta = &t_eff_mat * &delta_t_inv;

        let lhs_unmixed = &identity + &t_eff_delta;
        let t_eff_new_mat = solve_linear(&lhs_unmixed, &t_eff_mat, "CPA t_eff fixed-point update")?;
        let t_residual_inf = max_abs_entry(&(&t_eff_new_mat - &t_eff_mat));

        last_residual = t_residual_inf.max(tau_residual_inf);

        if t_residual_inf <= config.tolerance && tau_residual_inf <= config.tolerance {
            return Ok(CpaSolution {
                t_eff: t_eff_site,
                tau_eff: tau_eff_vec,
                component_taus,
                iterations: iter,
                t_residual_inf,
                tau_residual_inf,
                converged: true,
            });
        }

        // Damped update in t^{-1} space to preserve Herglotz causality.
        if (config.mixing_alpha - 1.0).abs() <= f64::EPSILON {
            t_eff_mat = t_eff_new_mat;
        } else {
            let lhs_mixed = &identity + &t_eff_delta * Complex64::new(config.mixing_alpha, 0.0);
            t_eff_mat = solve_linear(&lhs_mixed, &t_eff_mat, "CPA damped t_eff update")?;
        }
        // Keep `t_eff` strictly inside the integrator's point-group invariant subspace
        // (no-op when `project_site_matrix` returns `None`, preventing exponential growth
        // of non-`O_h` rounding perturbations under IBZ projection).
        if let Some(proj_data) = integrator.project_site_matrix(&dmatrix_to_row_major(&t_eff_mat)) {
            t_eff_mat = row_major_to_dmatrix(&proj_data, lmmax)?;
        }
    }

    Err(KkrError::CpaNotConverged {
        iterations: config.max_iterations,
        residual: last_residual,
        tolerance: config.tolerance,
    })
}

/// Solve the single-site CPA equations with an opt-in dual-start (`ATA` vs `VCA`)
/// fixed-point branch-uniqueness guard.
///
/// - When `dual_start.dual_start_check == false`, delegates directly to [`solve_cpa`]
///   (bit-identical to the default route).
/// - When `dual_start.dual_start_check == true`, solves CPA from BOTH `t_ATA` and `t_VCA`.
///   Fails closed if either starting guess fails to converge or if the converged `t_eff` or
///   `tau_eff` fixed points differ by more than `dual_start.dual_start_tol` in infinity norm
///   ([`KkrError::CpaNonUniqueSolution`]).
pub fn solve_cpa_with_dual_start<T: TauIntegrator + ?Sized>(
    z: ComplexEnergy,
    components: &[CpaComponent],
    integrator: &T,
    config: &CpaConfig,
    dual_start: CpaDualStartConfig,
) -> Result<CpaSolution, KkrError> {
    dual_start.validate()?;
    if !dual_start.dual_start_check {
        return solve_cpa(z, components, integrator, config);
    }

    validate_config(config)?;
    let _lmax = validate_components(components, Some(integrator.lmax()))?;

    let t_ata = average_t_matrix(components)?;
    let sol_ata = solve_cpa_from_initial(z, components, integrator, config, &t_ata)?;

    let t_vca = vca_t_matrix(components)?;
    let sol_vca = solve_cpa_from_initial(z, components, integrator, config, &t_vca)?;

    let t_diff_inf = sol_ata
        .t_eff
        .data
        .iter()
        .zip(sol_vca.t_eff.data.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    let tau_diff_inf = sol_ata
        .tau_eff
        .iter()
        .zip(sol_vca.tau_eff.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);

    if !t_diff_inf.is_finite() || !tau_diff_inf.is_finite() {
        return Err(KkrError::NonFinite(
            "non-finite dual-start CPA fixed-point comparison".into(),
        ));
    }
    if t_diff_inf > dual_start.dual_start_tol || tau_diff_inf > dual_start.dual_start_tol {
        return Err(KkrError::CpaNonUniqueSolution {
            t_diff_inf,
            tau_diff_inf,
            tolerance: dual_start.dual_start_tol,
        });
    }

    Ok(sol_ata)
}

/// Convenience entry point evaluating [`SingleSiteScatterer`] trait objects at `z`
/// and delegating to [`solve_cpa`].
pub fn solve_cpa_from_scatterers<T: TauIntegrator + ?Sized>(
    z: ComplexEnergy,
    components: &[ScattererComponent<'_>],
    integrator: &T,
    config: &CpaConfig,
) -> Result<CpaSolution, KkrError> {
    if components.is_empty() {
        return Err(KkrError::InvalidInput(
            "CPA requires at least one component".into(),
        ));
    }
    let expected_lmax = integrator.lmax();
    let mut evaluated = Vec::with_capacity(components.len());
    for comp in components {
        if comp.scatterer.lmax() != expected_lmax {
            return Err(KkrError::DimensionMismatch {
                expected: lmmax_for(expected_lmax),
                got: lmmax_for(comp.scatterer.lmax()),
            });
        }
        let t_matrix = comp.scatterer.t_matrix(z)?;
        evaluated.push(CpaComponent::new(
            comp.label.clone(),
            comp.concentration,
            t_matrix,
        )?);
    }
    solve_cpa(z, &evaluated, integrator, config)
}

/// Solve the single-site CPA self-consistency equations and evaluate the stationary
/// CPA Lloyd-formula density of states at complex energy `z` for native
/// [`SphericalMuffinTinPotential`] components on a 3D Bravais [`BrillouinZoneTau`] mesh.
///
/// Because the CPA integrated-DOS functional is stationary with respect to both
/// `t_eff` and `tau_eff` at the CPA fixed point `sum_alpha c_alpha tau_alpha = tau_eff`,
/// the exact energy derivative reduces to three closed terms:
/// 1. Concentration-weighted single-site Jost derivative
///    `sum_alpha c_alpha sum_l (2 l + 1) alpha'_{alpha,l}(z) / alpha_{alpha,l}(z)`,
/// 2. Multiple-scattering structure-constant derivative at fixed `t_eff`:
///    `-sum_k w_k Tr( tau(k; z) * dG^0(k; z)/dz )`,
/// 3. Singularity-free single-site `dt_alpha/dz` coupling:
///    `-sum_alpha c_alpha Tr( W M_alpha^{-1} * dt_alpha(z)/dz )`,
///    where `W = t_eff^{-1} (tau_eff - t_eff)` and `M_alpha = t_eff + (t_eff - t_alpha) W`.
///
/// At pure endpoints (`c_alpha = 1`) and identical components (`V_A == V_B`), this
/// reproduces [`super::tau_dos::KkrDosCalculator::dos_muffin_tin`] identically.
pub fn cpa_dos_muffin_tin(
    conventions: KkrConventions,
    bz_tau: &BrillouinZoneTau,
    components: &[MuffinTinCpaComponent<'_>],
    z: ComplexEnergy,
    config: &CpaConfig,
) -> Result<CpaDosPoint, KkrError> {
    if conventions.lmax != bz_tau.lmax() {
        return Err(KkrError::DimensionMismatch {
            expected: conventions.lmax,
            got: bz_tau.lmax(),
        });
    }
    if components.is_empty() {
        return Err(KkrError::InvalidInput(
            "CPA requires at least one component".into(),
        ));
    }
    for comp in components {
        if comp.potential.lmax() != conventions.lmax {
            return Err(KkrError::DimensionMismatch {
                expected: conventions.lmax,
                got: comp.potential.lmax(),
            });
        }
    }

    let scatterers: Vec<ScattererComponent<'_>> = components
        .iter()
        .map(|c| ScattererComponent::new(c.label.clone(), c.concentration, c.potential))
        .collect::<Result<_, _>>()?;
    let solution = solve_cpa_from_scatterers(z, &scatterers, bz_tau, config)?;

    let vol = bz_tau.cell().volume_bohr3();
    let spin = conventions.spin.factor();
    let n0 = spin * (vol / (2.0 * PI * PI)) * z.kappa_bohr_inv().re;

    // Energy step strictly preserving Im(z) > 0 for holomorphic central differences.
    let delta = (1e-5_f64).min(0.1 * z.z_ha.im);
    let z_plus = ComplexEnergy::retarded_ha(z.z_ha.re + delta, z.z_ha.im)?;
    let z_minus = ComplexEnergy::retarded_ha(z.z_ha.re - delta, z.z_ha.im)?;
    let inv_2delta = 0.5 / delta;

    let lmmax = conventions.lmmax();
    let t_eff_mat = row_major_to_dmatrix(&solution.t_eff.data, lmmax)?;
    let tau_eff_mat = row_major_to_dmatrix(&solution.tau_eff, lmmax)?;
    let w_mat = solve_linear(&t_eff_mat, &(&tau_eff_mat - &t_eff_mat), "CPA Lloyd t_eff")?;

    let mut ss_jost_trace = Complex64::new(0.0, 0.0);
    let mut ss_dt_trace = Complex64::new(0.0, 0.0);
    for comp in components {
        if comp.concentration == 0.0 {
            continue;
        }
        let c_weight = Complex64::new(comp.concentration, 0.0);

        let alpha_c = comp.potential.jost_alpha_channels(z)?;
        let alpha_p = comp.potential.jost_alpha_channels(z_plus)?;
        let alpha_m = comp.potential.jost_alpha_channels(z_minus)?;
        for l in 0..=conventions.lmax {
            if alpha_c[l].norm() == 0.0 {
                return Err(KkrError::SingularMatrix(format!(
                    "vanishing Jost function for component '{}' at l={l}",
                    comp.label
                )));
            }
            let d_alpha = (alpha_p[l] - alpha_m[l]) * inv_2delta;
            ss_jost_trace +=
                c_weight * Complex64::new((2 * l + 1) as f64, 0.0) * (d_alpha / alpha_c[l]);
        }

        let t_c = row_major_to_dmatrix(&comp.potential.t_matrix(z)?.data, lmmax)?;
        let t_p = row_major_to_dmatrix(&comp.potential.t_matrix(z_plus)?.data, lmmax)?;
        let t_m = row_major_to_dmatrix(&comp.potential.t_matrix(z_minus)?.data, lmmax)?;
        let dt_dz = (&t_p - &t_m) * Complex64::new(inv_2delta, 0.0);

        let diff_t = &t_eff_mat - &t_c;
        let m_alpha = if max_abs_entry(&diff_t) == 0.0 {
            t_eff_mat.clone()
        } else {
            &t_eff_mat + &diff_t * &w_mat
        };
        // Tr( W M_alpha^{-1} dt_dz ) = Tr( M_alpha^{-1} (dt_dz * W) ) by cyclic invariance.
        let rhs = &dt_dz * &w_mat;
        let solved = solve_linear(
            &m_alpha,
            &rhs,
            &format!("CPA Lloyd single-site matrix for '{}'", comp.label),
        )?;
        ss_dt_trace -= c_weight * solved.trace();
    }

    let structure = bz_tau.structure();
    let mut ms_g0_trace = Complex64::new(0.0, 0.0);
    for kp in bz_tau.kpoints() {
        let k_cart = structure.k_fractional_to_cartesian(kp.fractional);
        let tau_k_vec = bz_tau.tau_at_k(k_cart, z, &solution.t_eff)?;
        let tau_k = row_major_to_dmatrix(&tau_k_vec, lmmax)?;
        let g0_p = structure.matrix_dmatrix_cartesian(k_cart, z_plus)?;
        let g0_m = structure.matrix_dmatrix_cartesian(k_cart, z_minus)?;
        let dg0_dz = (&g0_p - &g0_m) * Complex64::new(inv_2delta, 0.0);
        ms_g0_trace -= (&tau_k * &dg0_dz).trace() * Complex64::new(kp.weight, 0.0);
    }

    let delta_dos = -(spin / PI) * (ss_jost_trace + ss_dt_trace + ms_g0_trace).im;
    let total_dos = n0 + delta_dos;
    let total_spectral_weight = spin * solution.total_spectral_weight()?;
    let component_spectral_weights = solution
        .component_spectral_weights()?
        .into_iter()
        .map(|w| spin * w)
        .collect();

    if !delta_dos.is_finite() || !total_dos.is_finite() {
        return Err(KkrError::NonFinite(
            "CPA Lloyd DOS produced non-finite value".into(),
        ));
    }

    Ok(CpaDosPoint {
        energy_ha: z.z_ha.re,
        eta_ha: z.z_ha.im,
        free_dos_per_ha: n0,
        delta_dos_per_ha: delta_dos,
        total_dos_per_ha: total_dos,
        total_spectral_weight,
        component_spectral_weights,
        solution,
    })
}

/// Evaluate [`cpa_dos_muffin_tin`] across a fixed real-energy grid at constant
/// retarded broadening `eta_ha > 0`.
pub fn cpa_dos_grid_muffin_tin(
    conventions: KkrConventions,
    bz_tau: &BrillouinZoneTau,
    components: &[MuffinTinCpaComponent<'_>],
    energies_ha: &[f64],
    eta_ha: f64,
    config: &CpaConfig,
) -> Result<Vec<CpaDosPoint>, KkrError> {
    let mut out = Vec::with_capacity(energies_ha.len());
    for &e in energies_ha {
        let z = ComplexEnergy::retarded_ha(e, eta_ha)?;
        out.push(cpa_dos_muffin_tin(
            conventions,
            bz_tau,
            components,
            z,
            config,
        )?);
    }
    Ok(out)
}

/// Trapezoidal integration of `total_dos_per_ha` over a sorted [`CpaDosPoint`] energy grid
/// (`states / cell`).
pub fn integrate_cpa_dos_trapezoid(points: &[CpaDosPoint]) -> f64 {
    if points.len() < 2 {
        return 0.0;
    }
    let mut sum = 0.0;
    for w in points.windows(2) {
        let de = w[1].energy_ha - w[0].energy_ha;
        sum += 0.5 * de * (w[0].total_dos_per_ha + w[1].total_dos_per_ha);
    }
    sum
}

/// Trapezoidal integration of `total_dos_per_ha` over a sorted [`AsaCpaDosPoint`] energy grid
/// (`states / cell`).
pub fn integrate_asa_cpa_dos_trapezoid(points: &[AsaCpaDosPoint]) -> f64 {
    if points.len() < 2 {
        return 0.0;
    }
    let mut sum = 0.0;
    for w in points.windows(2) {
        let de = w[1].energy_ha - w[0].energy_ha;
        sum += 0.5 * de * (w[0].total_dos_per_ha + w[1].total_dos_per_ha);
    }
    sum
}

/// Compute component- and `l`-resolved on-site ASA sphere-integrated CPA DOS at a single
/// complex energy `z = E + i eta` (relative to `conventions.v_mtz_ha`) for `N >= 1` components
/// under either [`ValenceRelativityMode::NonRelativistic`] or
/// [`ValenceRelativityMode::ScalarRelativistic`].
///
/// Uses the exact same radial Green-function sphere integrals (`single_site_integral`,
/// `regular_integral`, `m0`, `z_eff`, and embedded back-scattering matrix
/// `G_{back,alpha} = [I + G_{back,eff} (t_eff - t_alpha)]^{-1} G_{back,eff}`) as
/// [`super::scf_physics::evaluate_contour_valence_charge_with_relativity`], guaranteeing exact
/// SCF-to-DOS consistency. Fails closed on non-converged, non-finite, or non-causal CPA points.
pub fn compute_asa_cpa_dos_point(
    conventions: KkrConventions,
    bz_tau: &BrillouinZoneTau,
    components: &[AsaCpaComponent<'_>],
    mode: ValenceRelativityMode,
    z: ComplexEnergy,
    config: &CpaConfig,
) -> Result<AsaCpaDosPoint, KkrError> {
    compute_asa_cpa_dos_point_with_dual_start(
        conventions,
        bz_tau,
        components,
        mode,
        z,
        config,
        CpaDualStartConfig::default(),
    )
}

/// Same as [`compute_asa_cpa_dos_point`] with an opt-in dual-start (`ATA` vs `VCA`) CPA
/// branch-uniqueness guard.
pub fn compute_asa_cpa_dos_point_with_dual_start(
    conventions: KkrConventions,
    bz_tau: &BrillouinZoneTau,
    components: &[AsaCpaComponent<'_>],
    mode: ValenceRelativityMode,
    z: ComplexEnergy,
    config: &CpaConfig,
    dual_start: CpaDualStartConfig,
) -> Result<AsaCpaDosPoint, KkrError> {
    validate_config(config)?;
    dual_start.validate()?;
    if conventions.lmax != bz_tau.lmax() {
        return Err(KkrError::DimensionMismatch {
            expected: conventions.lmax,
            got: bz_tau.lmax(),
        });
    }
    if components.is_empty() {
        return Err(KkrError::InvalidInput(
            "ASA CPA DOS requires at least one component".into(),
        ));
    }

    let lmax = conventions.lmax;
    let lmmax = conventions.lmmax();
    let n_comp = components.len();
    let mut c_sum = 0.0_f64;
    for comp in components {
        if comp.potential.lmax() != lmax {
            return Err(KkrError::DimensionMismatch {
                expected: lmax,
                got: comp.potential.lmax(),
            });
        }
        if !comp.concentration.is_finite() || !(0.0..=1.0).contains(&comp.concentration) {
            return Err(KkrError::InvalidInput(format!(
                "component '{}' concentration must be finite in [0, 1], got {}",
                comp.label, comp.concentration
            )));
        }
        mode.validate(comp.atomic_number_z)?;
        c_sum += comp.concentration;
    }
    if (c_sum - 1.0).abs() > CONCENTRATION_SUM_TOL {
        return Err(KkrError::InvalidInput(format!(
            "component concentrations must sum to 1.0 within {CONCENTRATION_SUM_TOL:.1e}, got {c_sum:.15}"
        )));
    }

    // Per-component radial integrals matching `scf_physics.rs` identically.
    let mut ss_integrals: Vec<Vec<Complex64>> = Vec::with_capacity(n_comp);
    let mut reg_integrals: Vec<Vec<Complex64>> = Vec::with_capacity(n_comp);
    let mut t_sites: Vec<SiteTMatrix> = Vec::with_capacity(n_comp);

    let (m0, z_g0) = match mode {
        ValenceRelativityMode::NonRelativistic => {
            for comp in components {
                let mut ss_l = Vec::with_capacity(lmax + 1);
                let mut reg_l = Vec::with_capacity(lmax + 1);
                let mut t_l = Vec::with_capacity(lmax + 1);
                for l in 0..=lmax {
                    let ch = comp.potential.solve_channel_with_integrals(l, z)?;
                    t_l.push(ch.channel.t_l);
                    ss_l.push(ch.single_site_integral);
                    reg_l.push(ch.regular_integral);
                }
                t_sites.push(SiteTMatrix::from_spherical_l(&t_l)?);
                ss_integrals.push(ss_l);
                reg_integrals.push(reg_l);
            }
            (Complex64::new(1.0, 0.0), z)
        }
        ValenceRelativityMode::ScalarRelativistic { .. } => {
            let m0 = mode.free_mass(z)?;
            let z_eff = mode.effective_free_energy(z)?;
            for comp in components {
                let scatterer =
                    ScalarRelativisticScatterer::new(comp.potential, comp.atomic_number_z, mode)?;
                let mut ss_l = Vec::with_capacity(lmax + 1);
                let mut reg_l = Vec::with_capacity(lmax + 1);
                let mut t_l = Vec::with_capacity(lmax + 1);
                for l in 0..=lmax {
                    let prof = scatterer.solve_channel_with_profile(l, z)?;
                    t_l.push(prof.channel.t_l);
                    ss_l.push(prof.single_site_integral);
                    reg_l.push(prof.regular_integral);
                }
                t_sites.push(SiteTMatrix::from_spherical_l(&t_l)?);
                ss_integrals.push(ss_l);
                reg_integrals.push(reg_l);
            }
            (m0, z_eff)
        }
        ValenceRelativityMode::FullyRelativistic => {
            unreachable!("FullyRelativistic rejected by mode.validate")
        }
    };

    let (t_eff_site, cpa_iterations, cpa_t_residual, cpa_tau_residual) = if n_comp == 1 {
        (t_sites[0].clone(), 0usize, 0.0_f64, 0.0_f64)
    } else {
        let mut cpa_components = Vec::with_capacity(n_comp);
        for (comp, t_site) in components.iter().zip(t_sites.iter()) {
            cpa_components.push(CpaComponent::new(
                comp.label.clone(),
                comp.concentration,
                t_site.clone(),
            )?);
        }
        // `Im(tau_{LL}) <= 0` holds only in the tight-binding or real-axis `eta -> 0+` limit;
        // at finite `eta > 0` or `Re(z) <= 0` in continuum KKR, `j_l(kappa r)` is complex and
        // `Im(tau_{LL})` can legitimately be positive even for exact causal potentials (same
        // invariant as `scf_physics.rs`). Physical Herglotz causality is enforced directly on
        // the component- and `l`-resolved on-site ASA sphere DOS below.
        let mut solve_cfg = *config;
        solve_cfg.check_causality = false;
        let sol = solve_cpa_with_dual_start(z_g0, &cpa_components, bz_tau, &solve_cfg, dual_start)?;
        if !sol.converged {
            return Err(KkrError::CpaNotConverged {
                iterations: sol.iterations,
                residual: sol.t_residual_inf.max(sol.tau_residual_inf),
                tolerance: config.tolerance,
            });
        }
        (
            sol.t_eff,
            sol.iterations,
            sol.t_residual_inf,
            sol.tau_residual_inf,
        )
    };

    let t_eff_mat = row_major_to_dmatrix(&t_eff_site.data, lmmax)?;
    let identity = DMatrix::<Complex64>::identity(lmmax, lmmax);
    let g0_list = bz_tau.g0_matrices_for_energy(z_g0)?;

    // Exact BZ-integrated effective-medium back-scattering matrix:
    // G_back_eff^{00}(z_g0) = sum_k w_k [I - G^0(k; z_g0) t_eff]^{-1} G^0(k; z_g0).
    let mut g_back_eff = DMatrix::<Complex64>::zeros(lmmax, lmmax);
    for (kp, g0) in bz_tau.kpoints().iter().zip(g0_list.iter()) {
        let lhs = &identity - g0 * &t_eff_mat;
        let g_back_k = solve_linear(&lhs, g0, "ASA CPA G_back_eff(k; z)")?;
        g_back_eff += g_back_k * Complex64::new(kp.weight, 0.0);
    }
    let g_back_eff = bz_tau.apply_site_projection(g_back_eff)?;
    ensure_finite(&g_back_eff, "ASA CPA G_back_eff")?;

    let spin = conventions.spin.factor();
    let mut component_points = Vec::with_capacity(n_comp);
    let mut total_dos_by_l = vec![0.0_f64; lmax + 1];
    let mut total_dos_per_ha = 0.0_f64;

    for (alpha, comp) in components.iter().enumerate() {
        let t_alpha_mat = row_major_to_dmatrix(&t_sites[alpha].data, lmmax)?;
        let diff_t = &t_eff_mat - &t_alpha_mat;
        let g_back_alpha = if max_abs_entry(&diff_t) == 0.0 {
            g_back_eff.clone()
        } else {
            // Singularity-free embedded CPA back-scattering operator:
            // G_{back,alpha} = [I + G_{back,eff} (t_eff - t_alpha)]^{-1} G_{back,eff}.
            let lhs = &identity + &g_back_eff * &diff_t;
            solve_linear(
                &lhs,
                &g_back_eff,
                &format!("ASA CPA embedded G_back for component '{}'", comp.label),
            )?
        };
        ensure_finite(&g_back_alpha, &format!("ASA CPA G_back('{}')", comp.label))?;

        let mut dos_by_l_per_ha = Vec::with_capacity(lmax + 1);
        for l in 0..=lmax {
            let start = l * l;
            let end = (l + 1) * (l + 1);
            let mut g_back_l = Complex64::new(0.0, 0.0);
            for idx in start..end {
                g_back_l += g_back_alpha[(idx, idx)];
            }
            let g_tr = Complex64::new((2 * l + 1) as f64, 0.0) * ss_integrals[alpha][l]
                + reg_integrals[alpha][l] * m0 * g_back_l;
            let dos_l = -(spin / PI) * g_tr.im;
            if !dos_l.is_finite() {
                return Err(KkrError::NonFinite(format!(
                    "non-finite ASA CPA DOS for component '{}' at l={l}, E={}",
                    comp.label, z.z_ha.re
                )));
            }
            if config.check_causality && dos_l < -ASA_DOS_CAUSALITY_TOL {
                return Err(KkrError::CausalityViolation(format!(
                    "negative ASA CPA l={l} DOS {:.6e} < -{ASA_DOS_CAUSALITY_TOL:.1e} for component '{}' at E={:.6e} Ha",
                    dos_l, comp.label, z.z_ha.re
                )));
            }
            dos_by_l_per_ha.push(dos_l);
            total_dos_by_l[l] += comp.concentration * dos_l;
        }
        let comp_total: f64 = dos_by_l_per_ha.iter().sum();
        if !comp_total.is_finite() {
            return Err(KkrError::NonFinite(format!(
                "non-finite total ASA CPA DOS for component '{}' at E={}",
                comp.label, z.z_ha.re
            )));
        }
        if config.check_causality && comp_total < -ASA_DOS_CAUSALITY_TOL {
            return Err(KkrError::CausalityViolation(format!(
                "negative ASA CPA DOS {:.6e} < -{ASA_DOS_CAUSALITY_TOL:.1e} for component '{}' at E={:.6e} Ha",
                comp_total, comp.label, z.z_ha.re
            )));
        }
        total_dos_per_ha += comp.concentration * comp_total;
        component_points.push(AsaCpaDosComponentPoint {
            label: comp.label.clone(),
            concentration: comp.concentration,
            total_dos_per_ha: comp_total,
            dos_by_l_per_ha,
        });
    }

    if !total_dos_per_ha.is_finite() || total_dos_by_l.iter().any(|v| !v.is_finite()) {
        return Err(KkrError::NonFinite(format!(
            "non-finite alloy ASA CPA DOS at E={}",
            z.z_ha.re
        )));
    }
    if config.check_causality && total_dos_per_ha < -ASA_DOS_CAUSALITY_TOL {
        return Err(KkrError::CausalityViolation(format!(
            "negative total ASA CPA DOS {:.6e} < -{ASA_DOS_CAUSALITY_TOL:.1e} at E={:.6e} Ha",
            total_dos_per_ha, z.z_ha.re
        )));
    }

    Ok(AsaCpaDosPoint {
        energy_ha: z.z_ha.re,
        energy_abs_ha: z.z_ha.re + conventions.v_mtz_ha,
        eta_ha: z.z_ha.im,
        total_dos_per_ha,
        dos_by_l_per_ha: total_dos_by_l,
        components: component_points,
        cpa_iterations,
        cpa_t_residual,
        cpa_tau_residual,
    })
}

/// Evaluate [`compute_asa_cpa_dos_point`] across a fixed energy grid (energies in Hartree
/// relative to `conventions.v_mtz_ha`) at constant retarded broadening `eta_ha > 0`.
pub fn compute_asa_cpa_dos(
    conventions: KkrConventions,
    bz_tau: &BrillouinZoneTau,
    components: &[AsaCpaComponent<'_>],
    mode: ValenceRelativityMode,
    energies_ha: &[f64],
    eta_ha: f64,
    config: &CpaConfig,
) -> Result<Vec<AsaCpaDosPoint>, KkrError> {
    compute_asa_cpa_dos_with_dual_start(
        conventions,
        bz_tau,
        components,
        mode,
        energies_ha,
        eta_ha,
        config,
        CpaDualStartConfig::default(),
    )
}

/// Same as [`compute_asa_cpa_dos`] with an opt-in dual-start (`ATA` vs `VCA`) CPA
/// branch-uniqueness guard.
#[allow(clippy::too_many_arguments)]
pub fn compute_asa_cpa_dos_with_dual_start(
    conventions: KkrConventions,
    bz_tau: &BrillouinZoneTau,
    components: &[AsaCpaComponent<'_>],
    mode: ValenceRelativityMode,
    energies_ha: &[f64],
    eta_ha: f64,
    config: &CpaConfig,
    dual_start: CpaDualStartConfig,
) -> Result<Vec<AsaCpaDosPoint>, KkrError> {
    validate_config(config)?;
    dual_start.validate()?;
    let mut out = Vec::with_capacity(energies_ha.len());
    for &e in energies_ha {
        let z = ComplexEnergy::retarded_ha(e, eta_ha)?;
        out.push(compute_asa_cpa_dos_point_with_dual_start(
            conventions,
            bz_tau,
            components,
            mode,
            z,
            config,
            dual_start,
        )?);
    }
    Ok(out)
}

fn validate_config(config: &CpaConfig) -> Result<(), KkrError> {
    if config.max_iterations == 0 {
        return Err(KkrError::InvalidInput(
            "CpaConfig::max_iterations must be at least 1".into(),
        ));
    }
    if !config.tolerance.is_finite() || config.tolerance <= 0.0 {
        return Err(KkrError::InvalidInput(format!(
            "CpaConfig::tolerance must be finite and > 0, got {}",
            config.tolerance
        )));
    }
    if !config.mixing_alpha.is_finite() || config.mixing_alpha <= 0.0 || config.mixing_alpha > 1.0 {
        return Err(KkrError::InvalidInput(format!(
            "CpaConfig::mixing_alpha must be finite and in (0, 1], got {}",
            config.mixing_alpha
        )));
    }
    Ok(())
}

fn validate_components(
    components: &[CpaComponent],
    expected_lmax: Option<usize>,
) -> Result<usize, KkrError> {
    if components.is_empty() {
        return Err(KkrError::InvalidInput(
            "CPA requires at least one component".into(),
        ));
    }

    let lmax = expected_lmax.unwrap_or(components[0].t_matrix.lmax);
    let lmmax = lmmax_for(lmax);
    let mut c_sum = 0.0_f64;

    for comp in components {
        if !comp.concentration.is_finite() || comp.concentration < 0.0 {
            return Err(KkrError::InvalidInput(format!(
                "component '{}' has invalid concentration {}",
                comp.label, comp.concentration
            )));
        }
        c_sum += comp.concentration;

        if comp.t_matrix.lmax != lmax || comp.t_matrix.lmmax != lmmax {
            return Err(KkrError::DimensionMismatch {
                expected: lmmax,
                got: comp.t_matrix.lmmax,
            });
        }
        if comp.t_matrix.data.len() != lmmax * lmmax {
            return Err(KkrError::DimensionMismatch {
                expected: lmmax * lmmax,
                got: comp.t_matrix.data.len(),
            });
        }
        if comp
            .t_matrix
            .data
            .iter()
            .any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err(KkrError::NonFinite(format!(
                "component '{}' t-matrix contains non-finite value",
                comp.label
            )));
        }
    }

    if (c_sum - 1.0).abs() > CONCENTRATION_SUM_TOL {
        return Err(KkrError::InvalidInput(format!(
            "component concentrations must sum to 1.0 within {CONCENTRATION_SUM_TOL:.1e}, got {c_sum:.15}"
        )));
    }

    Ok(lmax)
}

fn row_major_to_dmatrix(data: &[Complex64], n: usize) -> Result<DMatrix<Complex64>, KkrError> {
    if data.len() != n * n {
        return Err(KkrError::DimensionMismatch {
            expected: n * n,
            got: data.len(),
        });
    }
    if data.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
        return Err(KkrError::NonFinite(
            "matrix contains non-finite complex entry".into(),
        ));
    }
    Ok(DMatrix::from_row_slice(n, n, data))
}

fn dmatrix_to_row_major(mat: &DMatrix<Complex64>) -> Vec<Complex64> {
    let n = mat.nrows();
    debug_assert_eq!(n, mat.ncols());
    let mut out = Vec::with_capacity(n * n);
    for r in 0..n {
        for c in 0..n {
            out.push(mat[(r, c)]);
        }
    }
    out
}

fn ensure_finite(mat: &DMatrix<Complex64>, context: &str) -> Result<(), KkrError> {
    if mat.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
        return Err(KkrError::NonFinite(format!(
            "{context} contains non-finite complex entry"
        )));
    }
    Ok(())
}

fn check_retarded_causality(mat: &DMatrix<Complex64>, label: &str) -> Result<(), KkrError> {
    let n = mat.nrows();
    for i in 0..n {
        let diag = mat[(i, i)];
        if !diag.re.is_finite() || !diag.im.is_finite() {
            return Err(KkrError::NonFinite(format!(
                "{label}[{i},{i}] is non-finite"
            )));
        }
        if diag.im > CAUSALITY_IMAG_TOL {
            return Err(KkrError::CausalityViolation(format!(
                "{label}[{i},{i}] has positive imaginary part {:.6e} > {CAUSALITY_IMAG_TOL:.1e} in retarded upper half-plane",
                diag.im
            )));
        }
    }
    Ok(())
}

fn max_abs_entry(mat: &DMatrix<Complex64>) -> f64 {
    mat.iter().map(|v| v.norm()).fold(0.0_f64, f64::max)
}

fn solve_linear(
    a: &DMatrix<Complex64>,
    b: &DMatrix<Complex64>,
    context: &str,
) -> Result<DMatrix<Complex64>, KkrError> {
    let lu = a.clone().lu();
    let u = lu.u();
    let mut max_diag = 0.0_f64;
    let mut min_diag = f64::INFINITY;
    for i in 0..u.nrows().min(u.ncols()) {
        let d = u[(i, i)].norm();
        if !d.is_finite() {
            return Err(KkrError::NonFinite(format!(
                "non-finite LU pivot during {context}"
            )));
        }
        max_diag = max_diag.max(d);
        min_diag = min_diag.min(d);
    }
    if max_diag == 0.0 || min_diag <= f64::MIN_POSITIVE {
        return Err(KkrError::SingularMatrix(context.to_string()));
    }
    let sol = lu
        .solve(b)
        .ok_or_else(|| KkrError::SingularMatrix(context.to_string()))?;
    if sol.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
        return Err(KkrError::SingularMatrix(format!(
            "{context} produced non-finite solution"
        )));
    }
    Ok(sol)
}
