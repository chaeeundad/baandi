//! Nonmagnetic fixed-lattice KKR-ASA and single-site CPA SCF physics backend
//! (Workstream B, Issue #221).
//!
//! Independently derived from published KKR-ASA and single-site CPA theory
//! (Korringa 1947, Kohn & Rostoker 1954, Soven 1967, Györffy 1972, Zeller et al.
//! 1982 complex energy-contour integration, Gonis & Butler 2000).
//!
//! ## Physics Conventions (Hartree Atomic Units)
//!
//! - All energies are in Hartree (`1 Ha = 2 Ry`), lengths in Bohr, densities in `Bohr^-3`.
//! - Retarded complex energies `z = E + i eta` (`eta > 0`) are measured relative to the
//!   explicit ASA sphere boundary zero `v_mtz_ha`.
//! - Along an upper-half-plane semicircular Gauss-Legendre contour `C` connecting
//!   `E_bot + i eta_shift` to `E_F + i eta_shift` (where `eta_shift >= 0` guarantees
//!   `Im(z_j) >= min_imag_ha` at every quadrature node without breaking holomorphy):
//!   - On-site angular-integrated Green's function at radius `r <= R_WS`:
//!     ```text
//!     Gamma_alpha(r; z) = sum_{l=0}^{lmax} [
//!         (2 l + 1) * (-2 i kappa R_{alpha,l}^scatt(r; z) H_{alpha,l}^scatt(r; z))
//!       + [R_{alpha,l}^scatt(r; z)]^2 * Tr_l G_{back,alpha}^{00}(z)
//!     ]
//!     ```
//!   - Spherically-averaged valence density (`Bohr^-3`):
//!     `n_val_alpha(r) = -(s_spin / (4 pi^2)) * Im int_C Gamma_alpha(r; z) dz`.
//!   - Sphere-integrated valence electron count:
//!     `N_val_alpha(E_F) = int_0^{R_WS} 4 pi r^2 n_val_alpha(r) dr
//!                       = -(s_spin / pi) * Im int_C G_ASA_alpha(z) dz`.
//!   - Relative valence band energy:
//!     `E_band_alpha^rel(E_F) = -(s_spin / pi) * Im int_C z * G_ASA_alpha(z) dz`.
//! - Single-site CPA back-scattering Green's function (singularity-free even if `t_alpha = 0`):
//!   `G_{back,alpha}^{00}(z) = [I + G_{back,eff}^{00}(z) * (t_eff(z) - t_alpha(z))]^{-1} G_{back,eff}^{00}(z)`.
//! - Spherical ASA Hartree + Slater/PZ81 LDA XC potential update (via `crate::xc::lda_pz`):
//!   `V_raw_alpha(r) = -Z_alpha / r + V_{H,alpha}(r) + v_xc(n_tot_alpha(r))`,
//!   with explicit boundary zero `v_mtz_ha = sum_alpha c_alpha V_raw_alpha(R_WS)` and
//!   `V_out_alpha(r) = V_raw_alpha(r) - v_mtz_ha`.
//! - Shift-invariant variational ASA total energy per site (frozen-core kinetic reference):
//!   `E_tot_alpha = T_val_alpha + E_nuc_alpha + E_H_alpha + E_xc_alpha`,
//!   where `T_val_alpha = E_band_alpha^rel - int_0^{R_WS} 4 pi r^2 n_val_alpha(r) V_in_alpha(r) dr`,
//!   `E_nuc_alpha = -Z_alpha int_0^{R_WS} 4 pi r n_tot_alpha(r) dr`,
//!   `E_H_alpha = (1/2) int_0^{R_WS} 4 pi r^2 n_tot_alpha(r) V_H_alpha(r) dr`,
//!   `E_xc_alpha = int_0^{R_WS} 4 pi r^2 n_tot_alpha(r) eps_xc(n_tot_alpha(r)) dr`.

use std::f64::consts::PI;
use std::sync::Arc;

use nalgebra::{DMatrix, DVector};
use num_complex::Complex64;

use crate::kkr::conventions::{
    ComplexEnergy, KkrConventions, KkrError, SingleSiteScatterer, SiteTMatrix, SpinNormalization,
    TauIntegrator, lmmax_for,
};
use crate::kkr::cpa::{CpaComponent, CpaConfig, CpaDualStartConfig, solve_cpa_with_dual_start};
use crate::kkr::cpa_electrostatics::{
    CpaElectrostaticsModel, CpaMadelungResult, CpaSiteCharge, apply_madelung_potential_shifts,
    evaluate_cpa_madelung,
};
use crate::kkr::dirac_core::{DiracCoreShellsSolution, solve_dirac_core_shells};
use crate::kkr::scalar_rel::{
    ScalarRelativisticProfile, ScalarRelativisticScatterer, ValenceRelativityMode,
};
use crate::kkr::scattering::{RadialScatteringProfile, SphericalMuffinTinPotential};
use crate::kkr::scf_contract::{
    CpaContourSummary, KKR_SCF_STATE_SCHEMA_VERSION, KkrContourConfig, KkrScfAcceptedState,
    KkrScfComponentState, KkrScfError, KkrScfMixing, KkrScfResiduals, KkrScfStepEvaluator,
    KkrScfStepProposal,
};
use crate::kkr::scf_control::MAX_ALLOWED_NEGATIVE_DENSITY_BOHR3;
use crate::kkr::tau_dos::BrillouinZoneTau;
use crate::kkr::vwn::{KkrXcFunctional, VwnVariant, evaluate_kkr_xc_point};
use crate::kkr::w2_contract::{
    CoreEigenvalueAudit, KkrCoreUpdateMode, KkrEnergyBreakdownAudit, KkrPhysicsExecutionAudit,
    KkrWeek2PhysicsOptions,
};

/// Threshold on `min_i |t_{ii}|` below which `G_back^{00}` is evaluated directly
/// from `sum_k w_k (I - G^0(k) t)^{-1} G^0(k)` instead of `t^{-1} (tau^{00} - t) t^{-1}`
/// to prevent cancellation in weak-scattering or empty-lattice channels.
const T_DIAG_DIRECT_GBACK_THRESHOLD: f64 = 1e-6;

/// Tolerance for tiny negative density roundoff before failing closed.
const NEGATIVE_DENSITY_FAIL_TOL: f64 = 1e-6;

/// Single quadrature node and complex differential weight `W_j = w_j * (dz/du)_j`
/// along a complex energy contour in the upper half-plane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContourNode {
    pub z: ComplexEnergy,
    pub weight: Complex64,
}

/// Upper-half-plane semicircular Gauss-Legendre energy contour from
/// `e_bot_ha + i imag_shift_ha` to `e_fermi_ha + i imag_shift_ha`.
#[derive(Clone, Debug, PartialEq)]
pub struct SemicircularContour {
    pub e_bot_ha: f64,
    pub e_fermi_ha: f64,
    pub imag_shift_ha: f64,
    pub nodes: Vec<ContourNode>,
}

/// Compute `n`-point Gauss-Legendre quadrature nodes `u_j in (-1, 1)` (strictly
/// increasing and exactly symmetric) and positive weights `w_j` summing to `2.0`.
pub fn gauss_legendre_nodes_weights(n: usize) -> Result<(Vec<f64>, Vec<f64>), KkrScfError> {
    if n == 0 {
        return Err(KkrScfError::InvalidConfig(
            "Gauss-Legendre quadrature requires n >= 1".into(),
        ));
    }
    let mut nodes = vec![0.0_f64; n];
    let mut weights = vec![0.0_f64; n];
    let half = n.div_ceil(2);
    let nf = n as f64;

    for i in 0..half {
        // Negative half of [-1, 1] ordered from -1 toward 0.
        let mut x = -((PI * ((i as f64) + 0.75)) / (nf + 0.5)).cos();
        let mut dp = 0.0_f64;
        for _ in 0..64 {
            let mut p0 = 1.0_f64;
            let mut p1 = x;
            for k in 2..=n {
                let kf = k as f64;
                let pk = ((2.0 * kf - 1.0) * x * p1 - (kf - 1.0) * p0) / kf;
                p0 = p1;
                p1 = pk;
            }
            dp = nf * (x * p1 - p0) / (x * x - 1.0);
            let dx = p1 / dp;
            x -= dx;
            if dx.abs() <= 1e-15 * (1.0 + x.abs()) {
                break;
            }
        }
        let w = 2.0 / ((1.0 - x * x) * dp * dp);
        if !x.is_finite() || !w.is_finite() || w <= 0.0 {
            return Err(KkrScfError::NonFiniteState(
                "Gauss-Legendre node computation produced non-finite value".into(),
            ));
        }
        let mirror = n - 1 - i;
        if i == mirror {
            nodes[i] = 0.0;
            weights[i] = w;
        } else {
            nodes[i] = x;
            weights[i] = w;
            nodes[mirror] = -x;
            weights[mirror] = w;
        }
    }
    Ok((nodes, weights))
}

/// Build an upper-half-plane semicircular Gauss-Legendre contour connecting
/// `config.e_bot_ha` to `e_fermi_ha` with every node satisfying `Im(z_j) >= config.min_imag_ha`.
///
/// Whenever the natural semicircular arc already satisfies `R * sin(theta_min) >= min_imag_ha`,
/// `imag_shift_ha = 0.0` (exact zero-temperature contour). Otherwise the entire semicircle is
/// lifted uniformly by `i * imag_shift_ha` so the path remains strictly holomorphic and causal.
pub fn build_semicircular_contour(
    config: KkrContourConfig,
    e_fermi_ha: f64,
) -> Result<SemicircularContour, KkrScfError> {
    config.validate()?;
    if !e_fermi_ha.is_finite() {
        return Err(KkrScfError::NonFiniteState(
            "contour e_fermi_ha must be finite".into(),
        ));
    }
    if e_fermi_ha <= config.e_bot_ha + 1e-12 {
        return Err(KkrScfError::InvalidConfig(format!(
            "contour e_fermi_ha={e_fermi_ha} must exceed e_bot_ha={}",
            config.e_bot_ha
        )));
    }

    let (gl_u, gl_w) = gauss_legendre_nodes_weights(config.n_points)?;
    let center = 0.5 * (config.e_bot_ha + e_fermi_ha);
    let radius = 0.5 * (e_fermi_ha - config.e_bot_ha);

    let min_sin = gl_u
        .iter()
        .map(|&u| (0.5 * PI * (1.0 - u)).sin())
        .fold(f64::INFINITY, f64::min);
    let imag_shift_ha = (config.min_imag_ha - radius * min_sin).max(0.0);

    let mut nodes = Vec::with_capacity(config.n_points);
    for (&u, &w) in gl_u.iter().zip(gl_w.iter()) {
        let theta = 0.5 * PI * (1.0 - u);
        let cos_t = theta.cos();
        let sin_t = theta.sin();
        let re_z = center + radius * cos_t;
        let im_z = (imag_shift_ha + radius * sin_t).max(config.min_imag_ha);
        let z = ComplexEnergy::retarded_ha(re_z, im_z)?;
        // z(u) = center + i * imag_shift + radius * exp(i * theta(u)), dtheta/du = -pi / 2
        // => dz/du = (pi / 2) * radius * (sin(theta) - i * cos(theta)).
        let dz_du = Complex64::new(0.5 * PI * radius * sin_t, -0.5 * PI * radius * cos_t);
        nodes.push(ContourNode {
            z,
            weight: dz_du * w,
        });
    }

    Ok(SemicircularContour {
        e_bot_ha: config.e_bot_ha,
        e_fermi_ha,
        imag_shift_ha,
        nodes,
    })
}

/// Integrate `int_0^{R_WS} 4 pi r^2 f(r) dr` on a general (uniform or logarithmic) radial mesh
/// using 4th-order cubic Hermite interpolation and exact 3-point Gauss-Legendre panel quadrature.
pub fn integrate_radial_sphere(r_bohr: &[f64], f_r: &[f64]) -> Result<f64, KkrScfError> {
    validate_radial_pair(r_bohr, f_r)?;
    let slopes = radial_lagrange_slopes(r_bohr, f_r);
    let mut sum = origin_tail_r2(r_bohr, f_r);
    for i in 0..(r_bohr.len() - 1) {
        let (dq, _) = hermite_panel_moments(
            r_bohr[i],
            r_bohr[i + 1],
            f_r[i],
            f_r[i + 1],
            slopes[i],
            slopes[i + 1],
        );
        sum += dq;
    }
    if !sum.is_finite() {
        return Err(KkrScfError::NonFiniteState(
            "non-finite radial sphere integral".into(),
        ));
    }
    Ok(sum)
}

/// Integrate `int_0^{R_WS} 4 pi r f(r) dr` on a general (uniform or logarithmic) radial mesh
/// using 4th-order cubic Hermite interpolation and exact 3-point Gauss-Legendre panel quadrature.
pub fn integrate_radial_potential_moment(r_bohr: &[f64], f_r: &[f64]) -> Result<f64, KkrScfError> {
    validate_radial_pair(r_bohr, f_r)?;
    let slopes = radial_lagrange_slopes(r_bohr, f_r);
    let mut sum = origin_tail_r1(r_bohr, f_r);
    for i in 0..(r_bohr.len() - 1) {
        let (_, dw) = hermite_panel_moments(
            r_bohr[i],
            r_bohr[i + 1],
            f_r[i],
            f_r[i + 1],
            slopes[i],
            slopes[i + 1],
        );
        sum += dw;
    }
    if !sum.is_finite() {
        return Err(KkrScfError::NonFiniteState(
            "non-finite radial potential moment integral".into(),
        ));
    }
    Ok(sum)
}

/// Result of solving the spherical Poisson (Hartree) integral on `[0, R_WS]`.
#[derive(Clone, Debug, PartialEq)]
pub struct RadialHartreeResult {
    /// Spherical Hartree potential `V_H(r)` in Hartree on `r_bohr`.
    pub v_hartree_ha: Vec<f64>,
    /// Electron-electron Hartree self-energy `E_H = (1/2) int_0^{R_WS} 4 pi r^2 n(r) V_H(r) dr` (Ha).
    pub hartree_energy_ha: f64,
    /// Total integrated charge `Q = int_0^{R_WS} 4 pi r^2 n(r) dr` (electrons).
    pub total_charge: f64,
    /// Origin electrostatic moment `W(0) = int_0^{R_WS} 4 pi r n(r) dr` (`electrons / Bohr`),
    /// so nuclear attraction energy is `-Z * nuclear_moment`.
    pub nuclear_moment: f64,
}

/// Compute the spherical Hartree potential on `[0, R_WS]` (Hartree atomic units):
///
/// ```text
/// V_H(r) = (1 / r) int_0^r 4 pi r'^2 n_tot(r') dr' + int_r^{R_WS} 4 pi r' n_tot(r') dr'.
/// ```
///
/// Uses 4th-order cubic Hermite interpolation with exact 3-point Gauss-Legendre moments on
/// every panel `[r_i, r_{i+1}]` and an exact linear origin tail on `[0, r_0]`, making uniform
/// and low-order polynomial sphere densities exact to machine precision on both uniform and
/// logarithmic meshes.
pub fn spherical_hartree_potential(
    r_bohr: &[f64],
    n_tot_r: &[f64],
) -> Result<RadialHartreeResult, KkrScfError> {
    validate_radial_pair(r_bohr, n_tot_r)?;
    let n = r_bohr.len();
    let slopes = radial_lagrange_slopes(r_bohr, n_tot_r);

    let mut dq_panels = vec![0.0_f64; n - 1];
    let mut dw_panels = vec![0.0_f64; n - 1];
    for i in 0..(n - 1) {
        let (dq, dw) = hermite_panel_moments(
            r_bohr[i],
            r_bohr[i + 1],
            n_tot_r[i],
            n_tot_r[i + 1],
            slopes[i],
            slopes[i + 1],
        );
        dq_panels[i] = dq;
        dw_panels[i] = dw;
    }

    let q_origin = origin_tail_r2(r_bohr, n_tot_r);
    let w_origin = origin_tail_r1(r_bohr, n_tot_r);

    let mut q_inner = vec![0.0_f64; n];
    q_inner[0] = q_origin;
    for i in 0..(n - 1) {
        q_inner[i + 1] = q_inner[i] + dq_panels[i];
    }

    let mut w_outer = vec![0.0_f64; n];
    for i in (0..(n - 1)).rev() {
        w_outer[i] = w_outer[i + 1] + dw_panels[i];
    }

    let mut v_hartree_ha = vec![0.0_f64; n];
    for i in 0..n {
        let r = r_bohr[i];
        v_hartree_ha[i] = if r == 0.0 {
            w_outer[i]
        } else {
            q_inner[i] / r + w_outer[i]
        };
        if !v_hartree_ha[i].is_finite() {
            return Err(KkrScfError::NonFiniteState(format!(
                "non-finite Hartree potential at index {i}"
            )));
        }
    }

    let n_times_vh: Vec<f64> = n_tot_r
        .iter()
        .zip(v_hartree_ha.iter())
        .map(|(&nr, &vh)| nr * vh)
        .collect();
    let hartree_energy_ha = 0.5 * integrate_radial_sphere(r_bohr, &n_times_vh)?;
    let total_charge = q_inner[n - 1];
    let nuclear_moment = w_origin + w_outer[0];

    if !hartree_energy_ha.is_finite() || !total_charge.is_finite() || !nuclear_moment.is_finite() {
        return Err(KkrScfError::NonFiniteState(
            "non-finite Hartree energy or charge integral".into(),
        ));
    }

    Ok(RadialHartreeResult {
        v_hartree_ha,
        hartree_energy_ha,
        total_charge,
        nuclear_moment,
    })
}

/// Output of a single-component radial Hartree + Slater/PZ81 LDA XC potential evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct RadialPotentialUpdate {
    /// Unshifted Kohn-Sham ASA potential `V_raw(r) = -Z / r + V_H(r) + v_xc(r)` (Ha).
    pub v_raw_ha: Vec<f64>,
    /// Spherical Hartree potential `V_H(r)` (Ha).
    pub v_hartree_ha: Vec<f64>,
    /// LDA-PZ exchange-correlation potential `v_xc(r)` (Ha).
    pub v_xc_ha: Vec<f64>,
    /// Unshifted ASA sphere boundary potential `V_raw(R_WS)` (Ha).
    pub v_boundary_ha: f64,
    /// Hartree self-energy `E_H` (Ha).
    pub hartree_energy_ha: f64,
    /// Nuclear attraction energy `E_nuc = -Z * int_0^{R_WS} 4 pi r n_tot(r) dr` (Ha).
    pub nuclear_energy_ha: f64,
    /// LDA-PZ XC energy `E_xc = int_0^{R_WS} 4 pi r^2 n_tot(r) eps_xc(r) dr` (Ha).
    pub xc_energy_ha: f64,
    /// Integrated total sphere charge `int_0^{R_WS} 4 pi r^2 n_tot(r) dr` (electrons).
    pub total_charge: f64,
}

/// Evaluate the spherical Hartree + Slater/PZ81 LDA XC potential and energy terms
/// for total radial density `n_tot_r = n_core_r + n_val_r` inside an ASA sphere.
///
/// Preserves exact Week-1 default (`KkrXcFunctional::LdaPz81`). Use
/// [`evaluate_radial_hartree_xc_with_functional`] to select `LdaVwn5` or `LdaVwnRpa`.
pub fn evaluate_radial_hartree_xc(
    r_bohr: &[f64],
    atomic_number_z: f64,
    n_tot_r: &[f64],
) -> Result<RadialPotentialUpdate, KkrScfError> {
    evaluate_radial_hartree_xc_with_functional(
        r_bohr,
        atomic_number_z,
        n_tot_r,
        KkrXcFunctional::LdaPz81,
    )
}

/// Evaluate the spherical Hartree + explicitly selected LDA XC functional (`LdaPz81`,
/// `LdaVwn5`, or `LdaVwnRpa`) potential and energy terms for total radial density
/// `n_tot_r = n_core_r + n_val_r` inside an ASA sphere.
pub fn evaluate_radial_hartree_xc_with_functional(
    r_bohr: &[f64],
    atomic_number_z: f64,
    n_tot_r: &[f64],
    xc_functional: KkrXcFunctional,
) -> Result<RadialPotentialUpdate, KkrScfError> {
    if !atomic_number_z.is_finite() || atomic_number_z < 0.0 {
        return Err(KkrScfError::InvalidState(format!(
            "atomic_number_z must be finite and >= 0, got {atomic_number_z}"
        )));
    }
    validate_radial_pair(r_bohr, n_tot_r)?;
    if atomic_number_z > 0.0 && r_bohr[0] == 0.0 {
        return Err(KkrScfError::InvalidState(
            "radial mesh with Z > 0 must start at r_bohr[0] > 0 to avoid -Z/0 singularity".into(),
        ));
    }

    let hartree = spherical_hartree_potential(r_bohr, n_tot_r)?;
    let n = r_bohr.len();
    let mut v_xc_ha = Vec::with_capacity(n);
    let mut n_eps_xc = Vec::with_capacity(n);
    let mut v_raw_ha = Vec::with_capacity(n);

    for i in 0..n {
        let nr = n_tot_r[i];
        if !nr.is_finite() {
            return Err(KkrScfError::NonFiniteState(format!(
                "non-finite total radial density at index {i}"
            )));
        }
        if nr < -NEGATIVE_DENSITY_FAIL_TOL {
            return Err(KkrScfError::NonFiniteState(format!(
                "strongly negative total radial density {nr:.3e} at index {i}"
            )));
        }
        let n_eval = if nr < 0.0 { 0.0 } else { nr };
        let xc_pt = evaluate_kkr_xc_point(xc_functional, n_eval).map_err(|e| {
            KkrScfError::NonFiniteState(format!(
                "LDA XC ({xc_functional:?}) evaluation failed at index {i}: {e}"
            ))
        })?;
        let v_xc = xc_pt.v_xc();
        let eps_xc = xc_pt.eps_xc();
        let v_nuc = if atomic_number_z == 0.0 {
            0.0
        } else {
            -atomic_number_z / r_bohr[i]
        };
        let v_raw = v_nuc + hartree.v_hartree_ha[i] + v_xc;
        if !v_xc.is_finite() || !eps_xc.is_finite() || !v_raw.is_finite() {
            return Err(KkrScfError::NonFiniteState(format!(
                "non-finite XC or raw potential at index {i}"
            )));
        }
        v_xc_ha.push(v_xc);
        n_eps_xc.push(n_eval * eps_xc);
        v_raw_ha.push(v_raw);
    }

    let xc_energy_ha = integrate_radial_sphere(r_bohr, &n_eps_xc)?;
    let nuclear_energy_ha = -atomic_number_z * hartree.nuclear_moment;
    let v_boundary_ha = *v_raw_ha.last().expect("validated len >= 2");

    if !xc_energy_ha.is_finite() || !nuclear_energy_ha.is_finite() || !v_boundary_ha.is_finite() {
        return Err(KkrScfError::NonFiniteState(
            "non-finite radial potential energy or boundary value".into(),
        ));
    }

    Ok(RadialPotentialUpdate {
        v_raw_ha,
        v_hartree_ha: hartree.v_hartree_ha,
        v_xc_ha,
        v_boundary_ha,
        hartree_energy_ha: hartree.hartree_energy_ha,
        nuclear_energy_ha,
        xc_energy_ha,
        total_charge: hartree.total_charge,
    })
}

/// Per-component valence density and contour-integrated quantities.
#[derive(Clone, Debug, PartialEq)]
pub struct ComponentContourDensity {
    /// Spherically-averaged valence electron density `n_val(r)` (`Bohr^-3`) on `r_bohr`.
    pub n_val_r: Vec<f64>,
    /// Sphere-integrated valence electrons `N_val(E_F)` from exact on-site radial integrals.
    pub valence_electrons: f64,
    /// Relative valence band energy `E_band^rel(E_F) = int_{E_bot}^{E_F} E D_ASA(E) dE` (Ha).
    pub band_energy_rel_ha: f64,
}

/// Result of evaluating a semicircular complex energy contour for pure metal or CPA.
#[derive(Clone, Debug, PartialEq)]
pub struct ContourChargeEvaluation {
    pub e_fermi_ha: f64,
    pub imag_shift_ha: f64,
    pub components: Vec<ComponentContourDensity>,
    /// Concentration-weighted valence electrons `sum_alpha c_alpha N_val_alpha(E_F)`.
    pub total_valence_electrons: f64,
    /// Contour-wide CPA convergence summary (`CpaContourSummary::pure_metal()` for 1 component).
    pub cpa_summary: CpaContourSummary,
}

/// Deterministic per-node test hook for contour-worker verification (out-of-order
/// completion delays, forced indexed failures, and atomic invocation counting).
///
/// Always `None` in production runs (zero overhead).
#[doc(hidden)]
pub type ContourNodeTestHook = Arc<dyn Fn(usize) -> Result<(), KkrScfError> + Send + Sync>;

/// Validate `contour_workers` fail-closed:
/// - `0` is always rejected;
/// - `>= 1` is permitted for both single-component pure-metal and multicomponent
///   single-site CPA calculations (effective thread count is capped at `n_nodes`).
fn validate_contour_workers(contour_workers: usize, _n_comp: usize) -> Result<(), KkrScfError> {
    if contour_workers == 0 {
        return Err(KkrScfError::InvalidConfig(
            "contour_workers must be >= 1, got 0".into(),
        ));
    }
    Ok(())
}

/// Lock-free per-contour-node [`TauIntegrator`] holding immutable precomputed
/// `G^0(k; z_g0)` matrices for a single complex energy node `z_g0`.
///
/// Avoids contention and cache thrashing on `BrillouinZoneTau`'s shared single-entry
/// `Mutex<G0EnergyCache>` while keeping bit-for-bit identical k-point accumulation order
/// across all CPA iterations (including dual-start `ATA` vs `VCA` checks).
struct PerNodeG0TauIntegrator<'a> {
    bz_tau: &'a BrillouinZoneTau,
    expected_z_ha: Complex64,
    g0_mats: Vec<DMatrix<Complex64>>,
}

impl TauIntegrator for PerNodeG0TauIntegrator<'_> {
    fn lmax(&self) -> usize {
        self.bz_tau.lmax()
    }

    fn integrate_tau(
        &self,
        z: ComplexEnergy,
        t_eff: &SiteTMatrix,
    ) -> Result<Vec<Complex64>, KkrError> {
        if z.z_ha != self.expected_z_ha {
            return Err(KkrError::InvalidInput(format!(
                "per-node G^0 cache energy mismatch: expected {:?}, got {:?}",
                self.expected_z_ha, z.z_ha
            )));
        }
        self.bz_tau
            .integrate_tau_from_g0_matrices(&self.g0_mats, t_eff)
    }

    fn project_site_matrix(&self, data: &[Complex64]) -> Option<Vec<Complex64>> {
        self.bz_tau.project_site_matrix(data)
    }
}

/// Immutable per-node contribution computed independently by a multicomponent CPA
/// contour worker and reduced in exact ascending node order `0..n_nodes` only after
/// every node succeeds.
struct CpaContourNodeContribution {
    g_asa_terms: Vec<Complex64>,
    z_g_asa_terms: Vec<Complex64>,
    gamma_terms: Vec<Vec<Complex64>>,
    cpa_iterations: usize,
    cpa_t_residual: f64,
    cpa_tau_residual: f64,
}

/// Immutable per-node contribution computed independently by a pure-metal contour worker
/// and reduced in exact ascending node order `0..n_nodes` only after all nodes succeed.
struct PureMetalContourNodeContribution {
    g_asa_term: Complex64,
    z_g_asa_term: Complex64,
    gamma_terms: Vec<Complex64>,
}

/// Evaluate a single pure-metal (`n_comp == 1`) contour node `node_idx` without mutating
/// any shared state.
#[allow(clippy::too_many_arguments)]
fn evaluate_pure_metal_contour_node(
    node_idx: usize,
    node: ContourNode,
    bz_tau: &BrillouinZoneTau,
    potential: &SphericalMuffinTinPotential,
    z_atom: f64,
    valence_relativity: ValenceRelativityMode,
    lmax: usize,
    lmmax: usize,
    hook: Option<&ContourNodeTestHook>,
) -> Result<PureMetalContourNodeContribution, KkrScfError> {
    if let Some(h) = hook {
        h(node_idx)?;
    }

    let z = node.z;
    let w = node.weight;
    let r_bohr = potential.r_bohr();
    let n_r = r_bohr.len();
    let start_idx = usize::from(r_bohr[0] == 0.0);
    let mut gamma_terms = vec![Complex64::new(0.0, 0.0); n_r];

    let g_asa_z = match valence_relativity {
        ValenceRelativityMode::NonRelativistic => {
            let kappa = z.kappa_bohr_inv();
            let neg_2i_kappa = Complex64::new(0.0, -2.0) * kappa;

            let mut ch_profiles = Vec::with_capacity(lmax + 1);
            let mut t_l = Vec::with_capacity(lmax + 1);
            for l in 0..=lmax {
                let prof = potential.solve_channel_with_profile(l, z)?;
                t_l.push(prof.integrals.channel.t_l);
                ch_profiles.push(prof);
            }
            let t_site = SiteTMatrix::from_spherical_l(&t_l)?;
            let tau_eff_vec = bz_tau.integrate_tau_uncached(z, &t_site)?;
            let g_back = compute_g_back_eff(bz_tau, z, &t_site, &tau_eff_vec, lmmax)?;
            let g_back_l_trace = g_back_l_traces(&g_back, lmax);

            let mut g_asa = Complex64::new(0.0, 0.0);
            for (l, prof) in ch_profiles.iter().enumerate() {
                let ch = &prof.integrals;
                g_asa += Complex64::new((2 * l + 1) as f64, 0.0) * ch.single_site_integral
                    + ch.regular_integral * g_back_l_trace[l];
            }

            for (i, &r) in r_bohr.iter().enumerate().skip(start_idx) {
                let mut gamma_r = Complex64::new(0.0, 0.0);
                for (l, prof) in ch_profiles.iter().enumerate() {
                    let deg = (2 * l + 1) as f64;
                    let ss_r = (Complex64::new(deg, 0.0)
                        * neg_2i_kappa
                        * prof.r_times_regular_irregular[i]
                        + Complex64::new(2.0, 0.0))
                        / r;
                    let reg_val = prof.regular_r[i];
                    gamma_r += ss_r + (reg_val * reg_val) * g_back_l_trace[l];
                }
                gamma_terms[i] = w * gamma_r;
            }
            g_asa
        }
        ValenceRelativityMode::ScalarRelativistic { .. } => {
            let scatterer =
                ScalarRelativisticScatterer::new(potential, z_atom, valence_relativity)?;
            let m0 = valence_relativity.free_mass(z)?;
            let z_eff = valence_relativity.effective_free_energy(z)?;

            let mut ch_profiles = Vec::with_capacity(lmax + 1);
            let mut t_l = Vec::with_capacity(lmax + 1);
            for l in 0..=lmax {
                let prof = scatterer.solve_channel_with_profile(l, z)?;
                t_l.push(prof.channel.t_l);
                ch_profiles.push(prof);
            }
            let t_site = SiteTMatrix::from_spherical_l(&t_l)?;
            let tau_eff_vec = bz_tau.integrate_tau_uncached(z_eff, &t_site)?;
            let g_back = compute_g_back_eff(bz_tau, z_eff, &t_site, &tau_eff_vec, lmmax)?;
            let g_back_l_trace = g_back_l_traces(&g_back, lmax);

            let mut g_asa = Complex64::new(0.0, 0.0);
            for (l, prof) in ch_profiles.iter().enumerate() {
                g_asa += Complex64::new((2 * l + 1) as f64, 0.0) * prof.single_site_integral
                    + prof.regular_integral * m0 * g_back_l_trace[l];
            }

            for (i, _r) in r_bohr.iter().enumerate().skip(start_idx) {
                let mut gamma_r = Complex64::new(0.0, 0.0);
                for (l, prof) in ch_profiles.iter().enumerate() {
                    let deg = (2 * l + 1) as f64;
                    gamma_r += Complex64::new(deg, 0.0) * prof.single_site_density_integrand[i]
                        + prof.radial_density_integrand[i] * m0 * g_back_l_trace[l];
                }
                gamma_terms[i] = w * gamma_r;
            }
            g_asa
        }
        ValenceRelativityMode::FullyRelativistic => {
            unreachable!("FullyRelativistic rejected by valence_relativity.validate")
        }
    };

    let g_asa_term = w * g_asa_z;
    let z_g_asa_term = w * z.z_ha * g_asa_z;

    if !g_asa_term.re.is_finite()
        || !g_asa_term.im.is_finite()
        || !z_g_asa_term.re.is_finite()
        || !z_g_asa_term.im.is_finite()
        || gamma_terms
            .iter()
            .any(|v| !v.re.is_finite() || !v.im.is_finite())
    {
        return Err(KkrScfError::NonFiniteState(format!(
            "non-finite contour contribution at node {node_idx}"
        )));
    }

    Ok(PureMetalContourNodeContribution {
        g_asa_term,
        z_g_asa_term,
        gamma_terms,
    })
}

/// Evaluate a single multicomponent CPA (`n_comp >= 2`) contour node `node_idx` without
/// mutating any shared state.
///
/// Computes `G^0(k; z_g0)` once per node in a stack-local [`PerNodeG0TauIntegrator`],
/// solves single-site CPA (with optional dual-start `ATA` vs `VCA` check), constructs
/// singularity-free embedded back-scattering operators `G_{back,alpha}^{00}(z_g0)`, and
/// returns immutable per-component weighted contour terms for ordered `0..n_nodes`
/// serial reduction.
#[allow(clippy::too_many_arguments)]
fn evaluate_cpa_contour_node(
    node_idx: usize,
    node: ContourNode,
    bz_tau: &BrillouinZoneTau,
    potentials: &[SphericalMuffinTinPotential],
    z_atoms: &[f64],
    labels: &[String],
    concentrations: &[f64],
    cpa_config: &CpaConfig,
    cpa_dual_start: CpaDualStartConfig,
    valence_relativity: ValenceRelativityMode,
    lmax: usize,
    lmmax: usize,
    iteration: usize,
    hook: Option<&ContourNodeTestHook>,
) -> Result<CpaContourNodeContribution, KkrScfError> {
    if let Some(h) = hook {
        h(node_idx)?;
    }

    let n_comp = potentials.len();
    let z = node.z;
    let w = node.weight;
    let mut g_asa_terms = Vec::with_capacity(n_comp);
    let mut z_g_asa_terms = Vec::with_capacity(n_comp);
    let mut gamma_terms: Vec<Vec<Complex64>> = potentials
        .iter()
        .map(|p| vec![Complex64::new(0.0, 0.0); p.r_bohr().len()])
        .collect();

    let (cpa_iterations, cpa_t_residual, cpa_tau_residual) = match valence_relativity {
        ValenceRelativityMode::NonRelativistic => {
            let kappa = z.kappa_bohr_inv();
            let neg_2i_kappa = Complex64::new(0.0, -2.0) * kappa;

            let mut profiles: Vec<Vec<RadialScatteringProfile>> = Vec::with_capacity(n_comp);
            let mut t_sites: Vec<SiteTMatrix> = Vec::with_capacity(n_comp);
            for pot in potentials {
                let mut ch_profiles = Vec::with_capacity(lmax + 1);
                let mut t_l = Vec::with_capacity(lmax + 1);
                for l in 0..=lmax {
                    let prof = pot.solve_channel_with_profile(l, z)?;
                    t_l.push(prof.integrals.channel.t_l);
                    ch_profiles.push(prof);
                }
                t_sites.push(SiteTMatrix::from_spherical_l(&t_l)?);
                profiles.push(ch_profiles);
            }

            let (g_back_components, iters, t_res, tau_res) = solve_contour_node_g_back_lockfree(
                bz_tau,
                z,
                &t_sites,
                labels,
                concentrations,
                cpa_config,
                cpa_dual_start,
                lmmax,
                iteration,
            )?;

            for alpha in 0..n_comp {
                let g_back_l_trace = g_back_l_traces(&g_back_components[alpha], lmax);
                let mut g_asa_z = Complex64::new(0.0, 0.0);
                for (l, prof) in profiles[alpha].iter().enumerate() {
                    let ch = &prof.integrals;
                    g_asa_z += Complex64::new((2 * l + 1) as f64, 0.0) * ch.single_site_integral
                        + ch.regular_integral * g_back_l_trace[l];
                }
                g_asa_terms.push(w * g_asa_z);
                z_g_asa_terms.push(w * z.z_ha * g_asa_z);

                let r_bohr = potentials[alpha].r_bohr();
                let start_idx = usize::from(r_bohr[0] == 0.0);
                let gamma_out = &mut gamma_terms[alpha];
                for (i, &r) in r_bohr.iter().enumerate().skip(start_idx) {
                    let mut gamma_r = Complex64::new(0.0, 0.0);
                    for (l, prof) in profiles[alpha].iter().enumerate() {
                        let deg = (2 * l + 1) as f64;
                        let ss_r = (Complex64::new(deg, 0.0)
                            * neg_2i_kappa
                            * prof.r_times_regular_irregular[i]
                            + Complex64::new(2.0, 0.0))
                            / r;
                        let reg_val = prof.regular_r[i];
                        gamma_r += ss_r + (reg_val * reg_val) * g_back_l_trace[l];
                    }
                    gamma_out[i] = w * gamma_r;
                }
            }
            (iters, t_res, tau_res)
        }
        ValenceRelativityMode::ScalarRelativistic { .. } => {
            let m0 = valence_relativity.free_mass(z)?;
            let z_eff = valence_relativity.effective_free_energy(z)?;

            let mut profiles: Vec<Vec<ScalarRelativisticProfile>> = Vec::with_capacity(n_comp);
            let mut t_sites: Vec<SiteTMatrix> = Vec::with_capacity(n_comp);
            for (pot, &z_atom) in potentials.iter().zip(z_atoms.iter()) {
                let sc = ScalarRelativisticScatterer::new(pot, z_atom, valence_relativity)?;
                let mut ch_profiles = Vec::with_capacity(lmax + 1);
                let mut t_l = Vec::with_capacity(lmax + 1);
                for l in 0..=lmax {
                    let prof = sc.solve_channel_with_profile(l, z)?;
                    t_l.push(prof.channel.t_l);
                    ch_profiles.push(prof);
                }
                t_sites.push(SiteTMatrix::from_spherical_l(&t_l)?);
                profiles.push(ch_profiles);
            }

            let (g_back_components, iters, t_res, tau_res) = solve_contour_node_g_back_lockfree(
                bz_tau,
                z_eff,
                &t_sites,
                labels,
                concentrations,
                cpa_config,
                cpa_dual_start,
                lmmax,
                iteration,
            )?;

            for alpha in 0..n_comp {
                let g_back_l_trace = g_back_l_traces(&g_back_components[alpha], lmax);
                let mut g_asa_z = Complex64::new(0.0, 0.0);
                for (l, prof) in profiles[alpha].iter().enumerate() {
                    g_asa_z += Complex64::new((2 * l + 1) as f64, 0.0) * prof.single_site_integral
                        + prof.regular_integral * m0 * g_back_l_trace[l];
                }
                g_asa_terms.push(w * g_asa_z);
                z_g_asa_terms.push(w * z.z_ha * g_asa_z);

                let r_bohr = potentials[alpha].r_bohr();
                let start_idx = usize::from(r_bohr[0] == 0.0);
                let gamma_out = &mut gamma_terms[alpha];
                for (i, _r) in r_bohr.iter().enumerate().skip(start_idx) {
                    let mut gamma_r = Complex64::new(0.0, 0.0);
                    for (l, prof) in profiles[alpha].iter().enumerate() {
                        let deg = (2 * l + 1) as f64;
                        gamma_r += Complex64::new(deg, 0.0) * prof.single_site_density_integrand[i]
                            + prof.radial_density_integrand[i] * m0 * g_back_l_trace[l];
                    }
                    gamma_out[i] = w * gamma_r;
                }
            }
            (iters, t_res, tau_res)
        }
        ValenceRelativityMode::FullyRelativistic => {
            unreachable!("FullyRelativistic rejected by valence_relativity.validate")
        }
    };

    for alpha in 0..n_comp {
        if !g_asa_terms[alpha].re.is_finite()
            || !g_asa_terms[alpha].im.is_finite()
            || !z_g_asa_terms[alpha].re.is_finite()
            || !z_g_asa_terms[alpha].im.is_finite()
            || gamma_terms[alpha]
                .iter()
                .any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err(KkrScfError::NonFiniteState(format!(
                "non-finite CPA contour contribution at node {node_idx} for component '{}'",
                labels[alpha]
            )));
        }
    }

    Ok(CpaContourNodeContribution {
        g_asa_terms,
        z_g_asa_terms,
        gamma_terms,
        cpa_iterations,
        cpa_t_residual,
        cpa_tau_residual,
    })
}

/// Evaluate spherically-averaged valence radial densities `n_val_alpha(r)`, sphere-integrated
/// valence counts `N_val_alpha(E_F)`, and relative band energies along `contour` using the
/// Week-1 non-relativistic radial scattering solver.
///
/// - For `potentials.len() == 1`, calls `BrillouinZoneTau::integrate_tau` directly.
/// - For `potentials.len() >= 2`, solves single-site CPA via `cpa::solve_cpa` at every
///   contour node (reusing `BrillouinZoneTau`'s per-energy `G^0(k; z)` cache) and fails
///   closed with `KkrScfError::CpaStepRejected` on any capped or non-finite CPA point.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_contour_valence_charge(
    conventions: KkrConventions,
    bz_tau: &BrillouinZoneTau,
    potentials: &[SphericalMuffinTinPotential],
    labels: &[String],
    concentrations: &[f64],
    contour: &SemicircularContour,
    cpa_config: &CpaConfig,
    iteration: usize,
) -> Result<ContourChargeEvaluation, KkrScfError> {
    let zeros = vec![0.0_f64; potentials.len()];
    evaluate_contour_valence_charge_with_relativity(
        conventions,
        bz_tau,
        potentials,
        &zeros,
        labels,
        concentrations,
        contour,
        cpa_config,
        ValenceRelativityMode::NonRelativistic,
        iteration,
    )
}

/// Evaluate spherically-averaged valence radial densities `n_val_alpha(r)`, sphere-integrated
/// valence counts `N_val_alpha(E_F)`, and relative band energies along `contour` under an
/// explicit [`ValenceRelativityMode`].
///
/// - [`ValenceRelativityMode::NonRelativistic`] executes the bit-identical Week-1 path.
/// - [`ValenceRelativityMode::ScalarRelativistic`] uses Koelling-Harmon radial scattering
///   profiles (`ScalarRelativisticScatterer`), evaluates `G^0(k; z_eff)` at the consistent
///   relativistic free-space energy `z_eff = z * M_0(z)` (`Im(z_eff) > 0` checked fail-closed),
///   and applies the exact `M_0(z)` propagator factor to `G_back^{00}(z_eff)`.
/// - [`ValenceRelativityMode::FullyRelativistic`] fails closed with `KkrScfError::Physics(KkrError::InvalidInput(_))`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_contour_valence_charge_with_relativity(
    conventions: KkrConventions,
    bz_tau: &BrillouinZoneTau,
    potentials: &[SphericalMuffinTinPotential],
    z_atoms: &[f64],
    labels: &[String],
    concentrations: &[f64],
    contour: &SemicircularContour,
    cpa_config: &CpaConfig,
    valence_relativity: ValenceRelativityMode,
    iteration: usize,
) -> Result<ContourChargeEvaluation, KkrScfError> {
    evaluate_contour_valence_charge_with_workers_and_hook(
        conventions,
        bz_tau,
        potentials,
        z_atoms,
        labels,
        concentrations,
        contour,
        cpa_config,
        valence_relativity,
        iteration,
        1,
        None,
    )
}

/// Evaluate spherically-averaged valence radial densities `n_val_alpha(r)`, sphere-integrated
/// valence counts `N_val_alpha(E_F)`, and relative band energies along `contour` with opt-in
/// bounded contour workers (`contour_workers >= 1`) for both pure-metal (`n_comp == 1`) and
/// multicomponent single-site CPA (`n_comp >= 2`) calculations.
///
/// - `contour_workers == 0` fails closed with [`KkrScfError::InvalidConfig`].
/// - Uses bounded `std::thread::scope` workers (`W = contour_workers.min(n_nodes)`) with
///   per-node lock-free `G^0(k; z)` caches (for CPA), indexed immutable per-node slots, and
///   all-or-nothing transactional reduction in exact `0..n_nodes` order, guaranteeing
///   bit-for-bit (`to_bits()`) identity with `contour_workers == 1` and lowest-index
///   deterministic error reporting with zero silent retries.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_contour_valence_charge_with_workers(
    conventions: KkrConventions,
    bz_tau: &BrillouinZoneTau,
    potentials: &[SphericalMuffinTinPotential],
    z_atoms: &[f64],
    labels: &[String],
    concentrations: &[f64],
    contour: &SemicircularContour,
    cpa_config: &CpaConfig,
    valence_relativity: ValenceRelativityMode,
    iteration: usize,
    contour_workers: usize,
) -> Result<ContourChargeEvaluation, KkrScfError> {
    evaluate_contour_valence_charge_with_workers_and_hook(
        conventions,
        bz_tau,
        potentials,
        z_atoms,
        labels,
        concentrations,
        contour,
        cpa_config,
        valence_relativity,
        iteration,
        contour_workers,
        None,
    )
}

/// Internal/test entry point supporting deterministic per-node fault/delay injection.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn evaluate_contour_valence_charge_with_workers_and_hook(
    conventions: KkrConventions,
    bz_tau: &BrillouinZoneTau,
    potentials: &[SphericalMuffinTinPotential],
    z_atoms: &[f64],
    labels: &[String],
    concentrations: &[f64],
    contour: &SemicircularContour,
    cpa_config: &CpaConfig,
    valence_relativity: ValenceRelativityMode,
    iteration: usize,
    contour_workers: usize,
    hook: Option<&ContourNodeTestHook>,
) -> Result<ContourChargeEvaluation, KkrScfError> {
    evaluate_contour_valence_charge_internal(
        conventions,
        bz_tau,
        potentials,
        z_atoms,
        labels,
        concentrations,
        contour,
        cpa_config,
        CpaDualStartConfig::default(),
        valence_relativity,
        iteration,
        contour_workers,
        hook,
    )
}

#[allow(clippy::too_many_arguments)]
fn evaluate_contour_valence_charge_internal(
    conventions: KkrConventions,
    bz_tau: &BrillouinZoneTau,
    potentials: &[SphericalMuffinTinPotential],
    z_atoms: &[f64],
    labels: &[String],
    concentrations: &[f64],
    contour: &SemicircularContour,
    cpa_config: &CpaConfig,
    cpa_dual_start: CpaDualStartConfig,
    valence_relativity: ValenceRelativityMode,
    iteration: usize,
    contour_workers: usize,
    hook: Option<&ContourNodeTestHook>,
) -> Result<ContourChargeEvaluation, KkrScfError> {
    if potentials.is_empty() {
        return Err(KkrScfError::InvalidState(
            "contour evaluation requires at least one component".into(),
        ));
    }
    cpa_dual_start.validate()?;
    validate_contour_workers(contour_workers, potentials.len())?;
    if potentials.len() != labels.len()
        || potentials.len() != concentrations.len()
        || potentials.len() != z_atoms.len()
    {
        return Err(KkrScfError::InvalidState(
            "component potentials, z_atoms, labels, and concentrations length mismatch".into(),
        ));
    }
    if conventions.lmax != bz_tau.lmax() {
        return Err(KkrScfError::Physics(KkrError::DimensionMismatch {
            expected: conventions.lmax,
            got: bz_tau.lmax(),
        }));
    }
    for (pot, &z_atom) in potentials.iter().zip(z_atoms.iter()) {
        if pot.lmax() != conventions.lmax {
            return Err(KkrScfError::Physics(KkrError::DimensionMismatch {
                expected: conventions.lmax,
                got: pot.lmax(),
            }));
        }
        valence_relativity.validate(z_atom)?;
    }

    let n_comp = potentials.len();
    let lmax = conventions.lmax;
    let lmmax = lmmax_for(lmax);
    let spin = conventions.spin.factor();

    let mut g_asa_int = vec![Complex64::new(0.0, 0.0); n_comp];
    let mut z_g_asa_int = vec![Complex64::new(0.0, 0.0); n_comp];
    let mut gamma_int: Vec<Vec<Complex64>> = potentials
        .iter()
        .map(|p| vec![Complex64::new(0.0, 0.0); p.r_bohr().len()])
        .collect();

    let mut cpa_summary = CpaContourSummary::pure_metal();

    if n_comp == 1 {
        let pot = &potentials[0];
        let z_atom = z_atoms[0];
        let n_nodes = contour.nodes.len();
        let w_count = contour_workers.min(n_nodes);

        let slots: Vec<Result<PureMetalContourNodeContribution, KkrScfError>> = if w_count <= 1 {
            let mut out = Vec::with_capacity(n_nodes);
            for (idx, &node) in contour.nodes.iter().enumerate() {
                let res = evaluate_pure_metal_contour_node(
                    idx,
                    node,
                    bz_tau,
                    pot,
                    z_atom,
                    valence_relativity,
                    lmax,
                    lmmax,
                    hook,
                );
                let is_err = res.is_err();
                out.push(res);
                if is_err {
                    break;
                }
            }
            out
        } else {
            let nodes = &contour.nodes;
            let worker_batches: Vec<
                Vec<(usize, Result<PureMetalContourNodeContribution, KkrScfError>)>,
            > = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(w_count);
                for worker_id in 0..w_count {
                    handles.push(scope.spawn(move || {
                        let mut local = Vec::with_capacity(n_nodes.div_ceil(w_count));
                        for idx in (worker_id..n_nodes).step_by(w_count) {
                            let res = evaluate_pure_metal_contour_node(
                                idx,
                                nodes[idx],
                                bz_tau,
                                pot,
                                z_atom,
                                valence_relativity,
                                lmax,
                                lmmax,
                                hook,
                            );
                            local.push((idx, res));
                        }
                        local
                    }));
                }
                handles
                    .into_iter()
                    .enumerate()
                    .map(|(worker_id, h)| {
                        h.join().map_err(|_| {
                            KkrScfError::InvalidState(format!(
                                "contour worker thread {worker_id} panicked"
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>, KkrScfError>>()
            })?;

            let mut ordered: Vec<Option<Result<PureMetalContourNodeContribution, KkrScfError>>> =
                (0..n_nodes).map(|_| None).collect();
            for batch in worker_batches {
                for (idx, res) in batch {
                    ordered[idx] = Some(res);
                }
            }
            ordered
                .into_iter()
                .enumerate()
                .map(|(idx, slot)| {
                    slot.unwrap_or_else(|| {
                        Err(KkrScfError::InvalidState(format!(
                            "contour node {idx} missing worker result"
                        )))
                    })
                })
                .collect()
        };

        // All-or-nothing transactional check in exact 0..n_nodes order BEFORE any reduction:
        // guarantees lowest-index deterministic error reporting and zero partial accumulation.
        let mut verified = Vec::with_capacity(slots.len());
        for slot in slots {
            verified.push(slot?);
        }

        let r_bohr = pot.r_bohr();
        let n_r = r_bohr.len();
        let start_idx = usize::from(r_bohr[0] == 0.0);
        let gamma_acc = &mut gamma_int[0];
        for contrib in verified {
            g_asa_int[0] += contrib.g_asa_term;
            z_g_asa_int[0] += contrib.z_g_asa_term;
            for (acc, &term) in gamma_acc[start_idx..n_r]
                .iter_mut()
                .zip(&contrib.gamma_terms[start_idx..n_r])
            {
                *acc += term;
            }
        }
    } else {
        // Multicomponent single-site CPA with bounded contour workers and lock-free
        // per-node G^0(k; z_g0) caches; all-or-nothing transactional 0..n_nodes reduction.
        let n_nodes = contour.nodes.len();
        let w_count = contour_workers.min(n_nodes);

        let slots: Vec<Result<CpaContourNodeContribution, KkrScfError>> = if w_count <= 1 {
            let mut out = Vec::with_capacity(n_nodes);
            for (idx, &node) in contour.nodes.iter().enumerate() {
                let res = evaluate_cpa_contour_node(
                    idx,
                    node,
                    bz_tau,
                    potentials,
                    z_atoms,
                    labels,
                    concentrations,
                    cpa_config,
                    cpa_dual_start,
                    valence_relativity,
                    lmax,
                    lmmax,
                    iteration,
                    hook,
                );
                let is_err = res.is_err();
                out.push(res);
                if is_err {
                    break;
                }
            }
            out
        } else {
            let nodes = &contour.nodes;
            let worker_batches: Vec<Vec<(usize, Result<CpaContourNodeContribution, KkrScfError>)>> =
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(w_count);
                    for worker_id in 0..w_count {
                        handles.push(scope.spawn(move || {
                            let mut local = Vec::with_capacity(n_nodes.div_ceil(w_count));
                            for idx in (worker_id..n_nodes).step_by(w_count) {
                                let res = evaluate_cpa_contour_node(
                                    idx,
                                    nodes[idx],
                                    bz_tau,
                                    potentials,
                                    z_atoms,
                                    labels,
                                    concentrations,
                                    cpa_config,
                                    cpa_dual_start,
                                    valence_relativity,
                                    lmax,
                                    lmmax,
                                    iteration,
                                    hook,
                                );
                                local.push((idx, res));
                            }
                            local
                        }));
                    }
                    handles
                        .into_iter()
                        .enumerate()
                        .map(|(worker_id, h)| {
                            h.join().map_err(|_| {
                                KkrScfError::InvalidState(format!(
                                    "CPA contour worker thread {worker_id} panicked"
                                ))
                            })
                        })
                        .collect::<Result<Vec<_>, KkrScfError>>()
                })?;

            let mut ordered: Vec<Option<Result<CpaContourNodeContribution, KkrScfError>>> =
                (0..n_nodes).map(|_| None).collect();
            for batch in worker_batches {
                for (idx, res) in batch {
                    ordered[idx] = Some(res);
                }
            }
            ordered
                .into_iter()
                .enumerate()
                .map(|(idx, slot)| {
                    slot.unwrap_or_else(|| {
                        Err(KkrScfError::InvalidState(format!(
                            "CPA contour node {idx} missing worker result"
                        )))
                    })
                })
                .collect()
        };

        // All-or-nothing transactional check in exact 0..n_nodes order BEFORE any reduction:
        // guarantees lowest-index deterministic error reporting and zero partial accumulation.
        let mut verified = Vec::with_capacity(slots.len());
        for slot in slots {
            verified.push(slot?);
        }

        for contrib in verified {
            cpa_summary.points_evaluated += 1;
            cpa_summary.max_cpa_iterations =
                cpa_summary.max_cpa_iterations.max(contrib.cpa_iterations);
            cpa_summary.max_cpa_t_residual =
                cpa_summary.max_cpa_t_residual.max(contrib.cpa_t_residual);
            cpa_summary.max_cpa_tau_residual = cpa_summary
                .max_cpa_tau_residual
                .max(contrib.cpa_tau_residual);

            for alpha in 0..n_comp {
                g_asa_int[alpha] += contrib.g_asa_terms[alpha];
                z_g_asa_int[alpha] += contrib.z_g_asa_terms[alpha];
                let r_bohr = potentials[alpha].r_bohr();
                let n_r = r_bohr.len();
                let start_idx = usize::from(r_bohr[0] == 0.0);
                let gamma_acc = &mut gamma_int[alpha];
                for (acc, &term) in gamma_acc[start_idx..n_r]
                    .iter_mut()
                    .zip(&contrib.gamma_terms[alpha][start_idx..n_r])
                {
                    *acc += term;
                }
            }
        }
    }

    let density_pref = -(spin / (4.0 * PI * PI));
    let dos_pref = -(spin / PI);

    let mut components = Vec::with_capacity(n_comp);
    let mut total_valence_electrons = 0.0_f64;

    for alpha in 0..n_comp {
        let r_bohr = potentials[alpha].r_bohr();
        let n_r = r_bohr.len();
        let mut n_val_r = vec![0.0_f64; n_r];
        let start_idx = usize::from(r_bohr[0] == 0.0);
        for i in start_idx..n_r {
            n_val_r[i] = density_pref * gamma_int[alpha][i].im;
        }
        if start_idx == 1 {
            n_val_r[0] = extrapolate_to_origin(r_bohr, &n_val_r);
        }
        let valence_electrons = dos_pref * g_asa_int[alpha].im;
        let band_energy_rel_ha = dos_pref * z_g_asa_int[alpha].im;

        if !valence_electrons.is_finite()
            || !band_energy_rel_ha.is_finite()
            || n_val_r.iter().any(|v| !v.is_finite())
        {
            return Err(KkrScfError::NonFiniteState(format!(
                "non-finite contour density or band energy for component '{}'",
                labels[alpha]
            )));
        }

        components.push(ComponentContourDensity {
            n_val_r,
            valence_electrons,
            band_energy_rel_ha,
        });
    }

    for &alpha in &canonical_label_order(labels, String::as_str) {
        total_valence_electrons += concentrations[alpha] * components[alpha].valence_electrons;
    }

    Ok(ContourChargeEvaluation {
        e_fermi_ha: contour.e_fermi_ha,
        imag_shift_ha: contour.imag_shift_ha,
        components,
        total_valence_electrons,
        cpa_summary,
    })
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn solve_contour_node_g_back_lockfree(
    bz_tau: &BrillouinZoneTau,
    z_g0: ComplexEnergy,
    t_sites: &[SiteTMatrix],
    labels: &[String],
    concentrations: &[f64],
    cpa_config: &CpaConfig,
    cpa_dual_start: CpaDualStartConfig,
    lmmax: usize,
    iteration: usize,
) -> Result<(Vec<DMatrix<Complex64>>, usize, f64, f64), KkrScfError> {
    let n_comp = t_sites.len();
    let g0_mats = bz_tau.compute_g0_matrices_uncached(z_g0)?;
    let node_integrator = PerNodeG0TauIntegrator {
        bz_tau,
        expected_z_ha: z_g0.z_ha,
        g0_mats,
    };

    let mut cpa_components = Vec::with_capacity(n_comp);
    for idx in 0..n_comp {
        cpa_components.push(CpaComponent::new(
            labels[idx].clone(),
            concentrations[idx],
            t_sites[idx].clone(),
        )?);
    }
    // Note: `cpa::CpaConfig::check_causality` checks `Im(tau_{LL}) <= 0`, which holds
    // only on the positive real axis (`Re(z) > 0, Im(z) -> 0+`) where `j_l(kappa r)` is
    // real. On a complex energy contour extending to `Re(z) < 0` or large `Im(z)`,
    // `j_l(kappa r)` is complex and an attractive potential legitimately yields
    // `Im(tau_{LL}(z)) > 0` even for exact pure-metal scattering. Physical causality is
    // enforced directly via non-negativity of the contour-integrated radial density
    // `n_val(r)` and strict CPA residual/cap/finiteness audits.
    let mut contour_cpa_config = *cpa_config;
    contour_cpa_config.check_causality = false;
    let sol = match solve_cpa_with_dual_start(
        z_g0,
        &cpa_components,
        &node_integrator,
        &contour_cpa_config,
        cpa_dual_start,
    ) {
        Ok(sol) => sol,
        Err(KkrError::CpaNotConverged {
            residual,
            tolerance,
            ..
        }) => {
            return Err(KkrScfError::CpaStepRejected {
                iteration,
                any_capped: true,
                any_nonfinite: !residual.is_finite(),
                max_cpa_t_residual: residual,
                max_cpa_tau_residual: residual,
                cpa_tol: tolerance,
            });
        }
        Err(KkrError::NonFinite(_)) => {
            return Err(KkrScfError::CpaStepRejected {
                iteration,
                any_capped: false,
                any_nonfinite: true,
                max_cpa_t_residual: f64::NAN,
                max_cpa_tau_residual: f64::NAN,
                cpa_tol: cpa_config.tolerance,
            });
        }
        Err(other) => return Err(KkrScfError::Physics(other)),
    };

    let sol_finite = sol.t_residual_inf.is_finite()
        && sol.tau_residual_inf.is_finite()
        && sol
            .t_eff
            .data
            .iter()
            .all(|v| v.re.is_finite() && v.im.is_finite())
        && sol
            .tau_eff
            .iter()
            .all(|v| v.re.is_finite() && v.im.is_finite())
        && sol
            .component_taus
            .iter()
            .all(|tau| tau.iter().all(|v| v.re.is_finite() && v.im.is_finite()));
    if !sol_finite || !sol.converged {
        return Err(KkrScfError::CpaStepRejected {
            iteration,
            any_capped: !sol.converged,
            any_nonfinite: !sol_finite,
            max_cpa_t_residual: sol.t_residual_inf,
            max_cpa_tau_residual: sol.tau_residual_inf,
            cpa_tol: cpa_config.tolerance,
        });
    }

    let g_back_eff = compute_g_back_eff_with_g0(
        bz_tau,
        &node_integrator.g0_mats,
        &sol.t_eff,
        &sol.tau_eff,
        lmmax,
    )?;
    let t_eff_mat = site_t_to_dmatrix(&sol.t_eff);
    let identity = DMatrix::<Complex64>::identity(lmmax, lmmax);

    let mut out = Vec::with_capacity(n_comp);
    for t_alpha in t_sites {
        let t_alpha_mat = site_t_to_dmatrix(t_alpha);
        let diff_t = &t_eff_mat - &t_alpha_mat;
        let g_back_alpha = if matrix_max_abs(&diff_t) == 0.0 {
            g_back_eff.clone()
        } else {
            // Exact singularity-free CPA embedded back-scattering operator:
            // G_{back,alpha} = [I + G_{back,eff} (t_eff - t_alpha)]^{-1} G_{back,eff}.
            let lhs = &identity + &g_back_eff * &diff_t;
            lhs.lu().solve(&g_back_eff).ok_or_else(|| {
                KkrScfError::Physics(KkrError::SingularMatrix(
                    "solve [I + G_back_eff (t_eff - t_alpha)] G_back_alpha = G_back_eff".into(),
                ))
            })?
        };
        out.push(g_back_alpha);
    }
    Ok((
        out,
        sol.iterations,
        sol.t_residual_inf,
        sol.tau_residual_inf,
    ))
}

fn g_back_l_traces(g_back: &DMatrix<Complex64>, lmax: usize) -> Vec<Complex64> {
    let mut g_back_l_trace = vec![Complex64::new(0.0, 0.0); lmax + 1];
    for (l, slot) in g_back_l_trace.iter_mut().enumerate() {
        let start = l * l;
        let end = (l + 1) * (l + 1);
        let mut tr = Complex64::new(0.0, 0.0);
        for idx in start..end {
            tr += g_back[(idx, idx)];
        }
        *slot = tr;
    }
    g_back_l_trace
}

/// Control parameters for the Fermi-level charge-neutrality root finder.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FermiSolveConfig {
    /// Target neutrality tolerance `|Q_val(E_F) - Q_target|` in electrons.
    pub charge_tol: f64,
    /// Hard ceiling on total contour evaluations during bracketing + refinement.
    pub max_evaluations: usize,
    /// Initial energy probe step in Hartree when bracketing `E_F`.
    pub initial_step_ha: f64,
    /// Maximum geometric bracket expansions before failing closed.
    pub max_bracket_expansions: usize,
}

impl Default for FermiSolveConfig {
    fn default() -> Self {
        Self {
            charge_tol: 1e-9,
            max_evaluations: 40,
            initial_step_ha: 0.1,
            max_bracket_expansions: 20,
        }
    }
}

impl FermiSolveConfig {
    pub fn validate(&self) -> Result<(), KkrScfError> {
        if !self.charge_tol.is_finite() || self.charge_tol <= 0.0 {
            return Err(KkrScfError::InvalidConfig(format!(
                "fermi_solve.charge_tol must be finite and > 0, got {}",
                self.charge_tol
            )));
        }
        if self.max_evaluations < 4 {
            return Err(KkrScfError::InvalidConfig(format!(
                "fermi_solve.max_evaluations must be >= 4, got {}",
                self.max_evaluations
            )));
        }
        if !self.initial_step_ha.is_finite() || self.initial_step_ha <= 0.0 {
            return Err(KkrScfError::InvalidConfig(format!(
                "fermi_solve.initial_step_ha must be finite and > 0, got {}",
                self.initial_step_ha
            )));
        }
        if self.max_bracket_expansions == 0 {
            return Err(KkrScfError::InvalidConfig(
                "fermi_solve.max_bracket_expansions must be >= 1".into(),
            ));
        }
        Ok(())
    }
}

/// Bracket and solve `sum_alpha c_alpha * (core_electrons_alpha + N_val_alpha(E_F)) =
/// sum_alpha c_alpha * Z_alpha` for `E_F` using safeguarded Illinois/secant-bisection over
/// the semicircular complex energy contour.
///
/// Returns `(final_contour_evaluation, charge_neutrality_err)` directly from the converged
/// contour evaluation without redundant recomputation.
#[allow(clippy::too_many_arguments)]
pub fn solve_fermi_level_neutrality(
    conventions: KkrConventions,
    bz_tau: &BrillouinZoneTau,
    potentials: &[SphericalMuffinTinPotential],
    labels: &[String],
    concentrations: &[f64],
    target_valence_electrons: f64,
    initial_e_fermi_ha: f64,
    contour_config: KkrContourConfig,
    cpa_config: &CpaConfig,
    fermi_config: FermiSolveConfig,
    iteration: usize,
) -> Result<(ContourChargeEvaluation, f64), KkrScfError> {
    let zeros = vec![0.0_f64; potentials.len()];
    solve_fermi_level_neutrality_with_relativity(
        conventions,
        bz_tau,
        potentials,
        &zeros,
        labels,
        concentrations,
        target_valence_electrons,
        initial_e_fermi_ha,
        contour_config,
        cpa_config,
        fermi_config,
        ValenceRelativityMode::NonRelativistic,
        iteration,
    )
}

/// Bracket and solve charge neutrality for `E_F` under an explicit [`ValenceRelativityMode`].
#[allow(clippy::too_many_arguments)]
pub fn solve_fermi_level_neutrality_with_relativity(
    conventions: KkrConventions,
    bz_tau: &BrillouinZoneTau,
    potentials: &[SphericalMuffinTinPotential],
    z_atoms: &[f64],
    labels: &[String],
    concentrations: &[f64],
    target_valence_electrons: f64,
    initial_e_fermi_ha: f64,
    contour_config: KkrContourConfig,
    cpa_config: &CpaConfig,
    fermi_config: FermiSolveConfig,
    valence_relativity: ValenceRelativityMode,
    iteration: usize,
) -> Result<(ContourChargeEvaluation, f64), KkrScfError> {
    solve_fermi_level_neutrality_with_workers_and_hook(
        conventions,
        bz_tau,
        potentials,
        z_atoms,
        labels,
        concentrations,
        target_valence_electrons,
        initial_e_fermi_ha,
        contour_config,
        cpa_config,
        CpaDualStartConfig::default(),
        fermi_config,
        valence_relativity,
        iteration,
        1,
        None,
    )
}

/// Bracket and solve charge neutrality for `E_F` under an explicit [`ValenceRelativityMode`]
/// with opt-in bounded contour workers (`contour_workers >= 1`) for both pure-metal and
/// multicomponent CPA calculations.
#[allow(clippy::too_many_arguments)]
pub fn solve_fermi_level_neutrality_with_workers(
    conventions: KkrConventions,
    bz_tau: &BrillouinZoneTau,
    potentials: &[SphericalMuffinTinPotential],
    z_atoms: &[f64],
    labels: &[String],
    concentrations: &[f64],
    target_valence_electrons: f64,
    initial_e_fermi_ha: f64,
    contour_config: KkrContourConfig,
    cpa_config: &CpaConfig,
    fermi_config: FermiSolveConfig,
    valence_relativity: ValenceRelativityMode,
    iteration: usize,
    contour_workers: usize,
) -> Result<(ContourChargeEvaluation, f64), KkrScfError> {
    solve_fermi_level_neutrality_with_workers_and_hook(
        conventions,
        bz_tau,
        potentials,
        z_atoms,
        labels,
        concentrations,
        target_valence_electrons,
        initial_e_fermi_ha,
        contour_config,
        cpa_config,
        CpaDualStartConfig::default(),
        fermi_config,
        valence_relativity,
        iteration,
        contour_workers,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_fermi_level_neutrality_with_workers_and_hook(
    conventions: KkrConventions,
    bz_tau: &BrillouinZoneTau,
    potentials: &[SphericalMuffinTinPotential],
    z_atoms: &[f64],
    labels: &[String],
    concentrations: &[f64],
    target_valence_electrons: f64,
    initial_e_fermi_ha: f64,
    contour_config: KkrContourConfig,
    cpa_config: &CpaConfig,
    cpa_dual_start: CpaDualStartConfig,
    fermi_config: FermiSolveConfig,
    valence_relativity: ValenceRelativityMode,
    iteration: usize,
    contour_workers: usize,
    hook: Option<&ContourNodeTestHook>,
) -> Result<(ContourChargeEvaluation, f64), KkrScfError> {
    contour_config.validate()?;
    fermi_config.validate()?;
    cpa_dual_start.validate()?;
    validate_contour_workers(contour_workers, potentials.len())?;
    if !target_valence_electrons.is_finite() || target_valence_electrons < 0.0 {
        return Err(KkrScfError::InvalidState(format!(
            "target_valence_electrons must be finite and >= 0, got {target_valence_electrons}"
        )));
    }
    if target_valence_electrons == 0.0 {
        let components = potentials
            .iter()
            .map(|p| ComponentContourDensity {
                n_val_r: vec![0.0_f64; p.r_bohr().len()],
                valence_electrons: 0.0,
                band_energy_rel_ha: 0.0,
            })
            .collect();
        return Ok((
            ContourChargeEvaluation {
                e_fermi_ha: contour_config.e_bot_ha,
                imag_shift_ha: contour_config.min_imag_ha,
                components,
                total_valence_electrons: 0.0,
                cpa_summary: CpaContourSummary::pure_metal(),
            },
            0.0,
        ));
    }

    let min_ef = contour_config.e_bot_ha + 1e-4;
    let mut eval_count = 0usize;

    let eval_at =
        |eval_count: &mut usize, ef: f64| -> Result<(ContourChargeEvaluation, f64), KkrScfError> {
            *eval_count += 1;
            let contour = build_semicircular_contour(contour_config, ef)?;
            let eval = evaluate_contour_valence_charge_internal(
                conventions,
                bz_tau,
                potentials,
                z_atoms,
                labels,
                concentrations,
                &contour,
                cpa_config,
                cpa_dual_start,
                valence_relativity,
                iteration,
                contour_workers,
                hook,
            )?;
            let err = eval.total_valence_electrons - target_valence_electrons;
            Ok((eval, err))
        };

    let e0 = if initial_e_fermi_ha.is_finite() && initial_e_fermi_ha > min_ef {
        initial_e_fermi_ha
    } else {
        contour_config.e_bot_ha + 0.5
    };

    let (ev0, f0) = eval_at(&mut eval_count, e0)?;
    if f0.abs() <= fermi_config.charge_tol {
        return Ok((ev0, f0.abs()));
    }

    // Track best evaluation seen so far and bracket [e_lo, e_hi] with f_lo <= 0 <= f_hi.
    let mut best_eval = ev0;
    let mut best_abs_err = f0.abs();

    let mut e_lo;
    let f_lo;
    let mut e_hi;
    let f_hi;

    if f0 < 0.0 {
        e_lo = e0;
        let mut last_f_lo = f0;
        let mut step = (f0.abs() * 0.5).clamp(1e-4, fermi_config.initial_step_ha);
        let mut found_hi = None;
        for _ in 0..fermi_config.max_bracket_expansions {
            if eval_count >= fermi_config.max_evaluations {
                break;
            }
            let e_try = e_lo + step;
            let (ev_try, f_try) = eval_at(&mut eval_count, e_try)?;
            if f_try.abs() < best_abs_err {
                best_abs_err = f_try.abs();
                best_eval = ev_try.clone();
            }
            if f_try.abs() <= fermi_config.charge_tol {
                return Ok((ev_try, f_try.abs()));
            }
            if f_try >= 0.0 {
                found_hi = Some((e_try, f_try));
                break;
            }
            e_lo = e_try;
            last_f_lo = f_try;
            step = (step * 2.0).min(2.0);
        }
        let Some((hi_e, hi_f)) = found_hi else {
            return Err(KkrScfError::InvalidConfig(format!(
                "failed to bracket upper Fermi energy for Q_target={target_valence_electrons:.6} (reached E={e_lo:.6}, Q={:.6})",
                target_valence_electrons + last_f_lo
            )));
        };
        f_lo = last_f_lo;
        e_hi = hi_e;
        f_hi = hi_f;
    } else {
        e_hi = e0;
        let mut last_f_hi = f0;
        let mut step = (f0.abs() * 0.5).clamp(1e-4, fermi_config.initial_step_ha);
        let mut found_lo = None;
        for _ in 0..fermi_config.max_bracket_expansions {
            if eval_count >= fermi_config.max_evaluations {
                break;
            }
            let e_try = (e_hi - step).max(min_ef);
            let (ev_try, f_try) = eval_at(&mut eval_count, e_try)?;
            if f_try.abs() < best_abs_err {
                best_abs_err = f_try.abs();
                best_eval = ev_try.clone();
            }
            if f_try.abs() <= fermi_config.charge_tol {
                return Ok((ev_try, f_try.abs()));
            }
            if f_try <= 0.0 {
                found_lo = Some((e_try, f_try));
                break;
            }
            if (e_try - min_ef).abs() <= 1e-12 {
                return Err(KkrScfError::InvalidConfig(format!(
                    "contour e_bot_ha={} lies above target valence charge Q_target={target_valence_electrons:.6} (Q(e_bot+1e-4)={:.6})",
                    contour_config.e_bot_ha,
                    target_valence_electrons + f_try
                )));
            }
            e_hi = e_try;
            last_f_hi = f_try;
            step = (step * 2.0).min(2.0);
        }
        let Some((lo_e, lo_f)) = found_lo else {
            return Err(KkrScfError::InvalidConfig(format!(
                "failed to bracket lower Fermi energy above e_bot_ha={} for Q_target={target_valence_electrons:.6}",
                contour_config.e_bot_ha
            )));
        };
        e_lo = lo_e;
        f_lo = lo_f;
        f_hi = last_f_hi;
    }

    // Safeguarded Illinois (modified regula falsi) + bisection fallback on [e_lo, e_hi].
    let mut w_lo = f_lo;
    let mut w_hi = f_hi;
    let mut last_side: i8 = 0;

    while eval_count < fermi_config.max_evaluations {
        let width = e_hi - e_lo;
        if width <= 1e-12 * (1.0 + e_lo.abs() + e_hi.abs()) {
            break;
        }
        let denom = w_hi - w_lo;
        let secant = if denom.abs() > 1e-30 {
            e_hi - w_hi * width / denom
        } else {
            0.5 * (e_lo + e_hi)
        };
        let margin = 0.05 * width;
        let e_next = if secant.is_finite() && secant > e_lo + margin && secant < e_hi - margin {
            secant
        } else {
            0.5 * (e_lo + e_hi)
        };

        let (ev_next, f_next) = eval_at(&mut eval_count, e_next)?;
        if f_next.abs() < best_abs_err {
            best_abs_err = f_next.abs();
            best_eval = ev_next.clone();
        }
        if f_next.abs() <= fermi_config.charge_tol {
            return Ok((ev_next, f_next.abs()));
        }

        if f_next < 0.0 {
            e_lo = e_next;
            w_lo = f_next;
            if last_side == -1 {
                w_hi *= 0.5;
            }
            last_side = -1;
        } else {
            e_hi = e_next;
            w_hi = f_next;
            if last_side == 1 {
                w_lo *= 0.5;
            }
            last_side = 1;
        }
    }

    Ok((best_eval, best_abs_err))
}

/// Site-averaged ASA total energy decomposition (Hartree per site).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AsaEnergyBreakdown {
    /// Concentration-weighted relative valence band energy `sum_a c_a E_band_a^rel`.
    pub band_energy_rel_ha: f64,
    /// Concentration-weighted valence potential expectation `sum_a c_a int 4 pi r^2 n_val V_in dr`.
    pub potential_expectation_ha: f64,
    /// Shift-invariant valence kinetic energy `T_val = E_band^rel - int n_val V_in`.
    pub kinetic_valence_ha: f64,
    /// Nuclear attraction energy `sum_a c_a (-Z_a int 4 pi r n_tot dr)`.
    pub nuclear_energy_ha: f64,
    /// Electron-electron Hartree self-energy `sum_a c_a (1/2) int 4 pi r^2 n_tot V_H dr`.
    pub hartree_energy_ha: f64,
    /// LDA exchange-correlation energy `sum_a c_a int 4 pi r^2 n_tot eps_xc dr`.
    pub xc_energy_ha: f64,
    /// ASA CPA charge-transfer Madelung energy `E_M` (`0.0` in Week-1 default / pure metal).
    pub madelung_energy_ha: f64,
    /// Total ASA energy `T_val + E_nuc + E_H + E_xc + E_M`.
    pub total_energy_ha: f64,
    /// Concentration-weighted core eigenvalue sum relative to `v_mtz_ha` (present only for live core).
    pub core_band_energy_rel_ha: Option<f64>,
    /// Shift-invariant live core kinetic energy `T_core` (present only for live core; `None` for `FrozenCore`).
    pub core_kinetic_energy_ha: Option<f64>,
    /// All-electron ASA total energy `total_energy_ha + core_kinetic_energy_ha` (present only for live core).
    pub total_energy_all_electron_ha: Option<f64>,
}

/// Compute the strictly gauge-invariant live core kinetic energy `T_core` (Hartree)
/// from a solved [`DiracCoreShellsSolution`] and the exact radial potential `v_core_ha(r)`
/// passed to [`solve_dirac_core_shells`]:
///
/// ```text
/// T_core = sum_s g_s * int_0^{R_max} [eps_s - v_core(r)] * (G_s(r)^2 + F_s(r)^2) dr.
/// ```
///
/// Because `eps_s - v_core(r)` cancels any constant potential shift `V -> V + C`
/// pointwise before integration, `T_core` is strictly invariant under gauge shifts
/// on any radial mesh, and equals `sum_s g_s * (eps_s - v_mtz) - int 4 pi r^2 n_core V_in dr`
/// when `v_core = V_in + v_mtz`. Works identically for both non-relativistic Schrödinger
/// (`F_s = 0`) and fully relativistic Dirac core solutions.
pub fn compute_live_core_kinetic_energy_ha(
    r_bohr: &[f64],
    v_core_ha: &[f64],
    atomic_number_z: f64,
    solution: &DiracCoreShellsSolution,
) -> Result<f64, KkrScfError> {
    validate_radial_pair(r_bohr, v_core_ha)?;
    if !atomic_number_z.is_finite() || atomic_number_z < 0.0 {
        return Err(KkrScfError::InvalidState(format!(
            "atomic_number_z must be finite and >= 0, got {atomic_number_z}"
        )));
    }
    let n = r_bohr.len();
    let mut t_core = 0.0_f64;
    let mut integrand = vec![0.0_f64; n];

    for state in &solution.states {
        if state.g_r.len() != n || state.f_r.len() != n {
            return Err(KkrScfError::InvalidState(format!(
                "core state {} radial length mismatch (expected {n}, got G={}, F={})",
                state.spec.label(),
                state.g_r.len(),
                state.f_r.len()
            )));
        }
        if !state.epsilon_ha.is_finite() {
            return Err(KkrScfError::NonFiniteState(format!(
                "non-finite core eigenvalue for {}",
                state.spec.label()
            )));
        }
        for i in 0..n {
            let p_i = state.g_r[i] * state.g_r[i] + state.f_r[i] * state.f_r[i];
            let val = (state.epsilon_ha - v_core_ha[i]) * p_i;
            if !val.is_finite() {
                return Err(KkrScfError::NonFiniteState(format!(
                    "non-finite core kinetic integrand for {} at index {i}",
                    state.spec.label()
                )));
            }
            integrand[i] = val;
        }
        let origin_power = if atomic_number_z > 0.0 {
            (2.0 * state.gamma - 1.0).max(0.0)
        } else {
            2.0 * state.gamma
        };
        let t_state = integrate_core_radial_density_expectation(r_bohr, &integrand, origin_power);
        t_core += (state.spec.degeneracy() as f64) * t_state;
    }

    if !t_core.is_finite() {
        return Err(KkrScfError::NonFiniteState(
            "non-finite live core kinetic energy".into(),
        ));
    }
    Ok(t_core)
}

/// High-order 4th-order cubic Hermite quadrature of `int_0^{r_max} f(r) dr` for
/// radially peaked core probability expectations: transforms to `x = ln(r)` (`r f(r) dx`)
/// when `r[0] > 0` so exponential meshes achieve uniform-step 4th-order accuracy, with
/// analytic power-law origin tail `r_0 f(r_0) / (origin_power + 1)`.
fn integrate_core_radial_density_expectation(r: &[f64], f: &[f64], origin_power: f64) -> f64 {
    let n = r.len();
    if r[0] > 0.0 && n >= 4 {
        let x: Vec<f64> = r.iter().map(|&ri| ri.ln()).collect();
        let g: Vec<f64> = r.iter().zip(f.iter()).map(|(&ri, &fi)| ri * fi).collect();
        let gp = radial_lagrange_slopes(&x, &g);
        let mut sum = g[0] / (origin_power + 1.0);
        for i in 0..(n - 1) {
            let dx = x[i + 1] - x[i];
            sum += 0.5 * dx * (g[i] + g[i + 1]) + (dx * dx / 12.0) * (gp[i] - gp[i + 1]);
        }
        return sum;
    }
    let mut sum = if r[0] > 0.0 {
        (r[0] * f[0]) / (origin_power + 1.0)
    } else {
        0.0
    };
    if n >= 4 {
        let fp = radial_lagrange_slopes(r, f);
        for i in 0..(n - 1) {
            let dr = r[i + 1] - r[i];
            sum += 0.5 * dr * (f[i] + f[i + 1]) + (dr * dr / 12.0) * (fp[i] - fp[i + 1]);
        }
    } else {
        for i in 0..(n - 1) {
            let dr = r[i + 1] - r[i];
            sum += 0.5 * dr * (f[i] + f[i + 1]);
        }
    }
    sum
}

/// Configuration for [`AsaKkrScfEvaluator`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AsaKkrScfConfig {
    pub lmax: usize,
    pub spin: SpinNormalization,
    pub contour: KkrContourConfig,
    pub mixing: KkrScfMixing,
    pub cpa: CpaConfig,
    pub fermi_solve: FermiSolveConfig,
}

impl AsaKkrScfConfig {
    pub fn validate(&self) -> Result<(), KkrScfError> {
        self.contour.validate()?;
        self.mixing.validate()?;
        self.fermi_solve.validate()?;
        if self.cpa.max_iterations == 0 {
            return Err(KkrScfError::InvalidConfig(
                "cpa.max_iterations must be >= 1".into(),
            ));
        }
        if !self.cpa.tolerance.is_finite() || self.cpa.tolerance <= 0.0 {
            return Err(KkrScfError::InvalidConfig(format!(
                "cpa.tolerance must be finite and > 0, got {}",
                self.cpa.tolerance
            )));
        }
        if !self.cpa.mixing_alpha.is_finite()
            || self.cpa.mixing_alpha <= 0.0
            || self.cpa.mixing_alpha > 1.0
        {
            return Err(KkrScfError::InvalidConfig(format!(
                "cpa.mixing_alpha must be finite and in (0, 1], got {}",
                self.cpa.mixing_alpha
            )));
        }
        Ok(())
    }
}

/// Construct a validated initial (iteration `0`) [`KkrScfAcceptedState`].
pub fn make_initial_scf_state(
    e_fermi_ha: f64,
    v_mtz_ha: f64,
    components: Vec<KkrScfComponentState>,
) -> Result<KkrScfAcceptedState, KkrScfError> {
    let state = KkrScfAcceptedState {
        schema_version: KKR_SCF_STATE_SCHEMA_VERSION,
        iteration: 0,
        e_fermi_ha,
        v_mtz_ha,
        total_energy_ha: 0.0,
        residuals: KkrScfResiduals {
            energy_diff_ha: None,
            charge_neutrality_err: 0.0,
            density_rms: 0.0,
            potential_rms_ha: 0.0,
            max_cpa_t_residual: 0.0,
            max_cpa_tau_residual: 0.0,
        },
        components,
        converged: false,
        lmax: None,
        k_mesh: None,
    };
    state.validate()?;
    Ok(state)
}

/// Nonmagnetic fixed-lattice KKR-ASA / single-site CPA SCF physics step evaluator
/// implementing [`KkrScfStepEvaluator`].
pub struct AsaKkrScfEvaluator {
    config: AsaKkrScfConfig,
    week2: KkrWeek2PhysicsOptions,
    bz_tau: BrillouinZoneTau,
    contour_workers: usize,
    cpa_dual_start: CpaDualStartConfig,
    contour_node_test_hook: Option<ContourNodeTestHook>,
    /// Ring buffer of `(v_in_flat, residual_flat = v_out - v_in)` pairs for Anderson/Pulay mixing.
    anderson_history: Vec<(Vec<f64>, Vec<f64>)>,
    mixing_beta_override: Option<f64>,
    last_iteration: Option<usize>,
    last_contour_workers_executed: Option<usize>,
    last_energy_breakdown: Option<AsaEnergyBreakdown>,
    last_execution_audit: Option<KkrPhysicsExecutionAudit>,
    /// Pre-step snapshots restored by `rollback_to_accepted` so rejected trial potentials never
    /// poison mixing history or audit state.
    accepted_anderson_history: Vec<(Vec<f64>, Vec<f64>)>,
    accepted_last_iteration: Option<usize>,
    accepted_last_contour_workers_executed: Option<usize>,
    accepted_last_energy_breakdown: Option<AsaEnergyBreakdown>,
    accepted_last_execution_audit: Option<KkrPhysicsExecutionAudit>,
}

impl AsaKkrScfEvaluator {
    /// Construct a validated KKR-ASA SCF step evaluator using the exact Week-1 default
    /// physics route (`NonRelativistic`, `LdaPz81`, `FrozenCore`, `CpaElectrostaticsModel::None`).
    pub fn new(bz_tau: BrillouinZoneTau, config: AsaKkrScfConfig) -> Result<Self, KkrScfError> {
        Self::new_with_week2(bz_tau, config, KkrWeek2PhysicsOptions::week1_default())
    }

    /// Construct a validated KKR-ASA SCF step evaluator with explicit opt-in Week-2
    /// physical compatibility options ([`KkrWeek2PhysicsOptions`]).
    ///
    /// Fails closed immediately on invalid relativity mode (e.g. `FullyRelativistic`),
    /// invalid electrostatics parameters, invalid neutrality tolerance, or invalid
    /// live-core solver/shell specifications.
    pub fn new_with_week2(
        bz_tau: BrillouinZoneTau,
        config: AsaKkrScfConfig,
        week2: KkrWeek2PhysicsOptions,
    ) -> Result<Self, KkrScfError> {
        config.validate()?;
        if config.lmax != bz_tau.lmax() {
            return Err(KkrScfError::Physics(KkrError::DimensionMismatch {
                expected: config.lmax,
                got: bz_tau.lmax(),
            }));
        }
        week2.valence_relativity.validate(0.0)?;
        week2.electrostatics.validate()?;
        if !week2.neutrality_tol.is_finite() || week2.neutrality_tol <= 0.0 {
            return Err(KkrScfError::InvalidConfig(format!(
                "week2.neutrality_tol must be finite and > 0, got {}",
                week2.neutrality_tol
            )));
        }
        if let KkrCoreUpdateMode::LiveCore {
            solver,
            component_shells,
        } = &week2.core_update
        {
            solver.validate()?;
            for shells in component_shells {
                for spec in shells {
                    spec.validate()?;
                }
            }
        }
        Ok(Self {
            config,
            week2,
            bz_tau,
            contour_workers: 1,
            cpa_dual_start: CpaDualStartConfig::default(),
            contour_node_test_hook: None,
            anderson_history: Vec::new(),
            mixing_beta_override: None,
            last_iteration: None,
            last_contour_workers_executed: None,
            last_energy_breakdown: None,
            last_execution_audit: None,
            accepted_anderson_history: Vec::new(),
            accepted_last_iteration: None,
            accepted_last_contour_workers_executed: None,
            accepted_last_energy_breakdown: None,
            accepted_last_execution_audit: None,
        })
    }

    /// Configure opt-in bounded contour worker count (`>= 1`; default `1`) for both
    /// pure-metal and multicomponent single-site CPA contour integration.
    ///
    /// Fails closed immediately on `contour_workers == 0`. Effective concurrency is
    /// capped at `contour.n_points` and reduced in exact ascending `0..n_nodes` order.
    pub fn with_contour_workers(mut self, contour_workers: usize) -> Result<Self, KkrScfError> {
        if contour_workers == 0 {
            return Err(KkrScfError::InvalidConfig(
                "contour_workers must be >= 1, got 0".into(),
            ));
        }
        self.contour_workers = contour_workers;
        Ok(self)
    }

    /// Configure opt-in dual-start (`ATA` vs `VCA`) CPA branch-uniqueness guard (`default: false`).
    pub fn with_cpa_dual_start_check(mut self, enabled: bool) -> Self {
        self.cpa_dual_start.dual_start_check = enabled;
        self
    }

    /// Configure explicit dual-start (`ATA` vs `VCA`) CPA guard settings (including tolerance).
    pub fn with_cpa_dual_start(mut self, cfg: CpaDualStartConfig) -> Result<Self, KkrScfError> {
        cfg.validate()?;
        self.cpa_dual_start = cfg;
        Ok(self)
    }

    #[inline]
    pub fn cpa_dual_start_check(&self) -> bool {
        self.cpa_dual_start.dual_start_check
    }

    #[inline]
    pub fn cpa_dual_start(&self) -> CpaDualStartConfig {
        self.cpa_dual_start
    }

    /// Attach a deterministic per-node test hook for out-of-order delay or forced failure
    /// testing (always `None` in production runs).
    #[doc(hidden)]
    pub fn with_contour_node_test_hook(mut self, hook: ContourNodeTestHook) -> Self {
        self.contour_node_test_hook = Some(hook);
        self
    }

    #[inline]
    pub fn contour_workers(&self) -> usize {
        self.contour_workers
    }

    #[inline]
    pub fn last_contour_workers_executed(&self) -> Option<usize> {
        self.last_contour_workers_executed
    }

    #[inline]
    pub fn config(&self) -> &AsaKkrScfConfig {
        &self.config
    }

    #[inline]
    pub fn week2_options(&self) -> &KkrWeek2PhysicsOptions {
        &self.week2
    }

    #[inline]
    pub fn bz_tau(&self) -> &BrillouinZoneTau {
        &self.bz_tau
    }

    #[inline]
    pub fn last_energy_breakdown(&self) -> Option<AsaEnergyBreakdown> {
        self.last_energy_breakdown
    }

    #[inline]
    pub fn last_execution_audit(&self) -> Option<&KkrPhysicsExecutionAudit> {
        self.last_execution_audit.as_ref()
    }

    /// Clear Anderson mixing history (e.g. before restarting from an older checkpoint).
    pub fn reset_mixing_history(&mut self) {
        self.anderson_history.clear();
        self.last_iteration = None;
    }

    fn mix_potentials(
        &mut self,
        iteration: usize,
        v_in_flat: &[f64],
        v_out_flat: &[f64],
        components: &[AndersonComponentSpec],
    ) -> Result<Vec<f64>, KkrScfError> {
        let n = v_in_flat.len();
        let residual_flat: Vec<f64> = v_out_flat
            .iter()
            .zip(v_in_flat.iter())
            .map(|(&vo, &vi)| vo - vi)
            .collect();

        if self.last_iteration.is_some_and(|prev| iteration <= prev)
            || self
                .anderson_history
                .first()
                .is_some_and(|(x, _)| x.len() != n)
        {
            self.anderson_history.clear();
        }

        let mixed = match self.config.mixing {
            KkrScfMixing::Linear { beta } => {
                let eff_beta = self.mixing_beta_override.unwrap_or(beta);
                v_in_flat
                    .iter()
                    .zip(residual_flat.iter())
                    .map(|(&vi, &r)| vi + eff_beta * r)
                    .collect()
            }
            KkrScfMixing::Anderson { beta, history } => {
                let eff_beta = self.mixing_beta_override.unwrap_or(beta);
                self.anderson_history
                    .push((v_in_flat.to_vec(), residual_flat.clone()));
                if self.anderson_history.len() > history {
                    let excess = self.anderson_history.len() - history;
                    self.anderson_history.drain(0..excess);
                }

                mix_anderson_step(&self.anderson_history, components, eff_beta)
                    .map(|(next, _)| next)
                    .unwrap_or_else(|| {
                        v_in_flat
                            .iter()
                            .zip(residual_flat.iter())
                            .map(|(&vi, &r)| vi + eff_beta * r)
                            .collect()
                    })
            }
        };

        self.last_iteration = Some(iteration);
        Ok(mixed)
    }
}

impl KkrScfStepEvaluator for AsaKkrScfEvaluator {
    fn evaluate_step(
        &mut self,
        iteration: usize,
        current: &KkrScfAcceptedState,
    ) -> Result<KkrScfStepProposal, KkrScfError> {
        if iteration == 0 {
            return Err(KkrScfError::InvalidState(
                "evaluate_step requires iteration >= 1".into(),
            ));
        }
        current.validate()?;

        // Snapshot pre-step mixer & audit state so rollback_to_accepted restores exact clean state.
        self.accepted_anderson_history = self.anderson_history.clone();
        self.accepted_last_iteration = self.last_iteration;
        self.accepted_last_contour_workers_executed = self.last_contour_workers_executed;
        self.accepted_last_energy_breakdown = self.last_energy_breakdown;
        self.accepted_last_execution_audit = self.last_execution_audit.clone();

        let n_comp = current.components.len();
        validate_contour_workers(self.contour_workers, n_comp)?;
        let mut potentials = Vec::with_capacity(n_comp);
        let mut z_atoms = Vec::with_capacity(n_comp);
        let mut core_electrons = Vec::with_capacity(n_comp);
        let mut labels = Vec::with_capacity(n_comp);
        let mut concentrations = Vec::with_capacity(n_comp);
        let mut target_valence = 0.0_f64;
        let mut target_z_bar = 0.0_f64;

        for comp in &current.components {
            if comp.r_bohr.len() < 3 {
                return Err(KkrScfError::InvalidState(format!(
                    "component '{}' radial mesh requires >= 3 points for scattering solver, got {}",
                    comp.label,
                    comp.r_bohr.len()
                )));
            }
            if comp.atomic_number_z > 0.0 && comp.r_bohr[0] == 0.0 {
                return Err(KkrScfError::InvalidState(format!(
                    "component '{}' has Z={} > 0 with r_bohr[0] == 0.0",
                    comp.label, comp.atomic_number_z
                )));
            }
            potentials.push(SphericalMuffinTinPotential::new(
                comp.r_bohr.clone(),
                comp.v_in_ha.clone(),
                self.config.lmax,
            )?);
            z_atoms.push(comp.atomic_number_z);
            core_electrons.push(comp.core_electrons);
            labels.push(comp.label.clone());
            concentrations.push(comp.concentration);
            target_valence += comp.concentration * (comp.atomic_number_z - comp.core_electrons);
            target_z_bar += comp.concentration * comp.atomic_number_z;
        }

        // Validate Week-2 opt-in physics against actual component Z and core_electrons fail-closed.
        self.week2.validate(&z_atoms, &core_electrons)?;

        if target_valence < -1e-12 {
            return Err(KkrScfError::InvalidState(format!(
                "average core electrons exceed average Z (target_valence={target_valence:.6})"
            )));
        }
        let target_valence = target_valence.max(0.0);

        // 1. Core density update: FrozenCore keeps `comp.n_core_r` untouched; LiveCore solves
        //    Dirac or non-relativistic bound core shells on the component's spherical potential.
        let mut active_n_core_r: Vec<Vec<f64>> = Vec::with_capacity(n_comp);
        let mut component_core_eigenvalues: Vec<Vec<CoreEigenvalueAudit>> =
            Vec::with_capacity(n_comp);
        let mut core_shells_solved = 0usize;
        let mut core_band_energy_rel_ha: Option<f64> = None;
        let mut core_kinetic_energy_ha: Option<f64> = None;

        match &self.week2.core_update {
            KkrCoreUpdateMode::FrozenCore => {
                for comp in &current.components {
                    active_n_core_r.push(comp.n_core_r.clone());
                    component_core_eigenvalues.push(Vec::new());
                }
            }
            KkrCoreUpdateMode::LiveCore {
                solver,
                component_shells,
            } => {
                let mut e_core_band_rel_sum = 0.0_f64;
                let mut t_core_sum = 0.0_f64;
                for (alpha, comp) in current.components.iter().enumerate() {
                    let shells = &component_shells[alpha];
                    if shells.is_empty() {
                        active_n_core_r.push(vec![0.0_f64; comp.r_bohr.len()]);
                        component_core_eigenvalues.push(Vec::new());
                        continue;
                    }
                    let v_core_ha: Vec<f64> =
                        comp.v_in_ha.iter().map(|&v| v + current.v_mtz_ha).collect();
                    let sol = solve_dirac_core_shells(
                        &comp.r_bohr,
                        &v_core_ha,
                        comp.atomic_number_z,
                        shells,
                        *solver,
                    )?;
                    if (sol.integrated_core_electrons - comp.core_electrons).abs() > 1e-4 {
                        return Err(KkrScfError::InvalidState(format!(
                            "component '{}' live core density integral {:.8} deviates from core_electrons {:.8}",
                            comp.label, sol.integrated_core_electrons, comp.core_electrons
                        )));
                    }
                    let e_core_band_rel_alpha: f64 = sol
                        .states
                        .iter()
                        .map(|s| (s.spec.degeneracy() as f64) * (s.epsilon_ha - current.v_mtz_ha))
                        .sum();
                    let t_core_alpha = compute_live_core_kinetic_energy_ha(
                        &comp.r_bohr,
                        &v_core_ha,
                        comp.atomic_number_z,
                        &sol,
                    )?;
                    e_core_band_rel_sum += comp.concentration * e_core_band_rel_alpha;
                    t_core_sum += comp.concentration * t_core_alpha;

                    let audits: Vec<CoreEigenvalueAudit> = sol
                        .states
                        .iter()
                        .map(|s| CoreEigenvalueAudit {
                            n: s.spec.n,
                            kappa: s.spec.kappa,
                            degeneracy: s.spec.degeneracy(),
                            eigenvalue_ha: s.epsilon_ha,
                        })
                        .collect();
                    core_shells_solved += audits.len();
                    active_n_core_r.push(sol.n_core_bohr3);
                    component_core_eigenvalues.push(audits);
                }
                if !e_core_band_rel_sum.is_finite() || !t_core_sum.is_finite() {
                    return Err(KkrScfError::NonFiniteState(
                        "non-finite live core band or kinetic energy".into(),
                    ));
                }
                core_band_energy_rel_ha = Some(e_core_band_rel_sum);
                core_kinetic_energy_ha = Some(t_core_sum);
            }
        }

        // 2. Complex-contour valence density & Fermi-level neutrality solve.
        let conventions = KkrConventions::new(self.config.lmax, 0.0, self.config.spin)?;
        let (contour_eval, _) = solve_fermi_level_neutrality_with_workers_and_hook(
            conventions,
            &self.bz_tau,
            &potentials,
            &z_atoms,
            &labels,
            &concentrations,
            target_valence,
            current.e_fermi_ha,
            self.config.contour,
            &self.config.cpa,
            self.cpa_dual_start,
            self.config.fermi_solve,
            self.week2.valence_relativity,
            iteration,
            self.contour_workers,
            self.contour_node_test_hook.as_ref(),
        )?;

        // Fail-closed outer-SCF negative-density anomaly guard before radial update or mixing.
        for (alpha, comp) in current.components.iter().enumerate() {
            for (name, slice) in [
                ("n_val_r", &contour_eval.components[alpha].n_val_r),
                ("n_core_r", &active_n_core_r[alpha]),
            ] {
                for (idx, &val) in slice.iter().enumerate() {
                    if !val.is_finite() {
                        return Err(KkrScfError::NonFiniteState(format!(
                            "step {iteration} component '{}' has non-finite {name}[{idx}]",
                            comp.label
                        )));
                    }
                    if val < MAX_ALLOWED_NEGATIVE_DENSITY_BOHR3 {
                        return Err(KkrScfError::InvalidState(format!(
                            "step {iteration} component '{}' has negative radial density {name}[{idx}]={val:.3e} < {MAX_ALLOWED_NEGATIVE_DENSITY_BOHR3:.1e} Bohr^-3",
                            comp.label
                        )));
                    }
                }
            }
        }

        // 3. Spherical Hartree + explicitly selected LDA XC functional update.
        let canonical_order = canonical_label_order(&current.components, |c| c.label.as_str());
        let mut updates = Vec::with_capacity(n_comp);
        let mut site_charges = Vec::with_capacity(n_comp);
        let mut q_tot_per_comp = Vec::with_capacity(n_comp);
        for (alpha, comp) in current.components.iter().enumerate() {
            let n_val = &contour_eval.components[alpha].n_val_r;
            let n_tot: Vec<f64> = active_n_core_r[alpha]
                .iter()
                .zip(n_val.iter())
                .map(|(&nc, &nv)| nc + nv)
                .collect();
            let update = evaluate_radial_hartree_xc_with_functional(
                &comp.r_bohr,
                comp.atomic_number_z,
                &n_tot,
                self.week2.xc_functional,
            )?;
            let q_tot_alpha =
                comp.core_electrons + contour_eval.components[alpha].valence_electrons;
            q_tot_per_comp.push(q_tot_alpha);
            site_charges.push(CpaSiteCharge::new(
                comp.label.clone(),
                comp.concentration,
                comp.atomic_number_z,
                q_tot_alpha.max(0.0),
            )?);
            updates.push(update);
        }

        let mut total_electrons_bar = 0.0_f64;
        let mut v_mtz_out = 0.0_f64;
        for &alpha in &canonical_order {
            let c_w = current.components[alpha].concentration;
            total_electrons_bar += c_w * q_tot_per_comp[alpha];
            v_mtz_out += c_w * updates[alpha].v_boundary_ha;
        }
        let charge_neutrality_err = (total_electrons_bar - target_z_bar).abs();

        let v_out_base: Vec<Vec<f64>> = updates
            .iter()
            .map(|upd| upd.v_raw_ha.iter().map(|&vr| vr - v_mtz_out).collect())
            .collect();

        // 4. Optional ASA CPA charge-transfer electrostatics (Screened Impurity Model).
        let r_ws_bohr = *current.components[0]
            .r_bohr
            .last()
            .expect("validated len >= 3");
        let (v_out_all, madelung_result): (Vec<Vec<f64>>, CpaMadelungResult) = if matches!(
            self.week2.electrostatics,
            CpaElectrostaticsModel::None
        ) {
            let delta_q: Vec<f64> = site_charges
                .iter()
                .map(CpaSiteCharge::excess_electrons)
                .collect();
            (
                v_out_base,
                CpaMadelungResult {
                    delta_q,
                    potential_shift_ha: vec![0.0; n_comp],
                    madelung_energy_ha: 0.0,
                    weighted_mean_shift_ha: 0.0,
                    global_neutrality_err: charge_neutrality_err,
                },
            )
        } else {
            for comp in &current.components {
                let r_comp = *comp.r_bohr.last().expect("validated len >= 3");
                if (r_comp - r_ws_bohr).abs() > 1e-6 {
                    return Err(KkrScfError::InvalidState(format!(
                        "ASA CPA electrostatics requires uniform R_WS across components (got {r_ws_bohr} vs {r_comp} for '{}')",
                        comp.label
                    )));
                }
            }
            let madelung = evaluate_cpa_madelung(
                self.week2.electrostatics,
                r_ws_bohr,
                &site_charges,
                self.week2.neutrality_tol,
            )?;
            let shifted = apply_madelung_potential_shifts(&v_out_base, &madelung)?;
            (shifted, madelung)
        };

        let mut v_in_flat = Vec::new();
        let mut v_out_flat = Vec::new();
        let mut anderson_specs = Vec::with_capacity(n_comp);

        let mut pot_exp_per_comp = Vec::with_capacity(n_comp);
        let mut dens_mse_per_comp = Vec::with_capacity(n_comp);
        let mut pot_mse_per_comp = Vec::with_capacity(n_comp);

        for (alpha, comp) in current.components.iter().enumerate() {
            let n_val = &contour_eval.components[alpha].n_val_r;
            let v_out = &v_out_all[alpha];

            // Compute int_0^{R_WS} 4 pi r^2 n_val(r) V_in(r) dr = int_0^{R_WS} 4 pi r [n_val(r) * r V_in(r)] dr
            // so the nuclear -Z/r singularity cancels analytically in r * V_in(r).
            let r_vin_nval: Vec<f64> = comp
                .r_bohr
                .iter()
                .zip(comp.v_in_ha.iter())
                .zip(n_val.iter())
                .map(|((&r, &vin), &nv)| nv * (r * vin))
                .collect();
            let pot_exp_alpha = integrate_radial_potential_moment(&comp.r_bohr, &r_vin_nval)?;

            let inv_m = 1.0 / (comp.r_bohr.len() as f64);
            let dens_sq: f64 = n_val
                .iter()
                .zip(comp.n_val_r.iter())
                .map(|(&n_new, &n_old)| {
                    let d = n_new - n_old;
                    d * d
                })
                .sum();
            let pot_sq: f64 = v_out
                .iter()
                .zip(comp.v_in_ha.iter())
                .map(|(&vo, &vi)| {
                    let d = vo - vi;
                    d * d
                })
                .sum();

            pot_exp_per_comp.push(pot_exp_alpha);
            dens_mse_per_comp.push(dens_sq * inv_m);
            pot_mse_per_comp.push(pot_sq * inv_m);

            let offset = v_in_flat.len();
            let shell_weights = normalized_spherical_shell_weights(&comp.r_bohr)?;
            anderson_specs.push(AndersonComponentSpec {
                label: comp.label.clone(),
                concentration: comp.concentration,
                offset,
                shell_weights,
            });
            v_in_flat.extend_from_slice(&comp.v_in_ha);
            v_out_flat.extend_from_slice(v_out);
        }

        let mut band_energy_rel_ha = 0.0_f64;
        let mut potential_expectation_ha = 0.0_f64;
        let mut nuclear_energy_ha = 0.0_f64;
        let mut hartree_energy_ha = 0.0_f64;
        let mut xc_energy_ha = 0.0_f64;
        let mut density_mse_sum = 0.0_f64;
        let mut potential_mse_sum = 0.0_f64;
        for &alpha in &canonical_order {
            let c_w = current.components[alpha].concentration;
            let upd = &updates[alpha];
            band_energy_rel_ha += c_w * contour_eval.components[alpha].band_energy_rel_ha;
            potential_expectation_ha += c_w * pot_exp_per_comp[alpha];
            nuclear_energy_ha += c_w * upd.nuclear_energy_ha;
            hartree_energy_ha += c_w * upd.hartree_energy_ha;
            xc_energy_ha += c_w * upd.xc_energy_ha;
            density_mse_sum += dens_mse_per_comp[alpha];
            potential_mse_sum += pot_mse_per_comp[alpha];
        }

        let madelung_energy_ha = madelung_result.madelung_energy_ha;
        let kinetic_valence_ha = band_energy_rel_ha - potential_expectation_ha;
        let total_energy_ha = kinetic_valence_ha
            + nuclear_energy_ha
            + hartree_energy_ha
            + xc_energy_ha
            + madelung_energy_ha;
        if !total_energy_ha.is_finite() || !v_mtz_out.is_finite() {
            return Err(KkrScfError::NonFiniteState(
                "non-finite ASA total energy or muffin-tin zero".into(),
            ));
        }

        let total_energy_all_electron_ha =
            core_kinetic_energy_ha.map(|t_core| total_energy_ha + t_core);
        if total_energy_all_electron_ha.is_some_and(|e_ae| !e_ae.is_finite()) {
            return Err(KkrScfError::NonFiniteState(
                "non-finite all-electron ASA total energy".into(),
            ));
        }

        let density_rms = (density_mse_sum / (n_comp as f64)).sqrt();
        let potential_rms_ha = (potential_mse_sum / (n_comp as f64)).sqrt();
        let energy_diff_ha = Some((total_energy_ha - current.total_energy_ha).abs());

        let v_next_flat =
            self.mix_potentials(iteration, &v_in_flat, &v_out_flat, &anderson_specs)?;

        let mut next_components = Vec::with_capacity(n_comp);
        let mut offset = 0usize;
        for (alpha, comp) in current.components.iter().enumerate() {
            let m = comp.r_bohr.len();
            let v_next = v_next_flat[offset..(offset + m)].to_vec();
            offset += m;

            next_components.push(KkrScfComponentState {
                label: comp.label.clone(),
                concentration: comp.concentration,
                atomic_number_z: comp.atomic_number_z,
                core_electrons: comp.core_electrons,
                r_bohr: comp.r_bohr.clone(),
                v_in_ha: v_next,
                v_out_ha: v_out_all[alpha].clone(),
                n_val_r: contour_eval.components[alpha].n_val_r.clone(),
                n_core_r: active_n_core_r[alpha].clone(),
                valence_electrons: contour_eval.components[alpha].valence_electrons,
            });
        }

        let breakdown = AsaEnergyBreakdown {
            band_energy_rel_ha,
            potential_expectation_ha,
            kinetic_valence_ha,
            nuclear_energy_ha,
            hartree_energy_ha,
            xc_energy_ha,
            madelung_energy_ha,
            total_energy_ha,
            core_band_energy_rel_ha,
            core_kinetic_energy_ha,
            total_energy_all_electron_ha,
        };
        self.last_contour_workers_executed =
            Some(self.contour_workers.min(self.config.contour.n_points));
        self.last_energy_breakdown = Some(breakdown);

        let (valence_relativity_executed, speed_of_light_au) = match self.week2.valence_relativity {
            ValenceRelativityMode::NonRelativistic => ("non_relativistic".to_string(), None),
            ValenceRelativityMode::ScalarRelativistic { speed_of_light_au } => {
                ("scalar_relativistic".to_string(), Some(speed_of_light_au))
            }
            ValenceRelativityMode::FullyRelativistic => ("fully_relativistic".to_string(), None),
        };
        let (xc_functional_executed, vwn_variant_executed) = match self.week2.xc_functional {
            KkrXcFunctional::LdaPz81 => ("lda_pz81".to_string(), None),
            KkrXcFunctional::LdaVwn5 => ("lda_vwn5".to_string(), Some(VwnVariant::Vwn5)),
            KkrXcFunctional::LdaVwnRpa => ("lda_vwn_rpa".to_string(), Some(VwnVariant::VwnRpa)),
        };
        let electrostatics_executed = match self.week2.electrostatics {
            CpaElectrostaticsModel::None => "none",
            CpaElectrostaticsModel::ScreenedImpurityAsa { .. } => "screened_impurity_asa",
            CpaElectrostaticsModel::ScreenedImpurityWithOnSite { .. } => {
                "screened_impurity_with_onsite"
            }
        }
        .to_string();

        self.last_execution_audit = Some(KkrPhysicsExecutionAudit {
            valence_relativity_executed,
            speed_of_light_au,
            xc_functional_executed,
            vwn_variant_executed,
            core_mode_executed: self.week2.core_update.as_str().to_string(),
            core_shells_solved,
            component_core_eigenvalues,
            electrostatics_executed,
            madelung_energy_ha,
            component_madelung_shifts_ha: madelung_result.potential_shift_ha,
            component_delta_q: madelung_result.delta_q,
            total_energy_breakdown_ha: Some(KkrEnergyBreakdownAudit {
                band_energy_rel_ha: breakdown.band_energy_rel_ha,
                potential_expectation_ha: breakdown.potential_expectation_ha,
                kinetic_valence_ha: breakdown.kinetic_valence_ha,
                nuclear_energy_ha: breakdown.nuclear_energy_ha,
                hartree_energy_ha: breakdown.hartree_energy_ha,
                xc_energy_ha: breakdown.xc_energy_ha,
                madelung_energy_ha: breakdown.madelung_energy_ha,
                total_energy_ha: breakdown.total_energy_ha,
                core_band_energy_rel_ha: breakdown.core_band_energy_rel_ha,
                core_kinetic_energy_ha: breakdown.core_kinetic_energy_ha,
                total_energy_all_electron_ha: breakdown.total_energy_all_electron_ha,
            }),
        });

        let next_state = KkrScfAcceptedState {
            schema_version: KKR_SCF_STATE_SCHEMA_VERSION,
            iteration,
            e_fermi_ha: contour_eval.e_fermi_ha,
            v_mtz_ha: v_mtz_out,
            total_energy_ha,
            residuals: KkrScfResiduals {
                energy_diff_ha,
                charge_neutrality_err,
                density_rms,
                potential_rms_ha,
                max_cpa_t_residual: contour_eval.cpa_summary.max_cpa_t_residual,
                max_cpa_tau_residual: contour_eval.cpa_summary.max_cpa_tau_residual,
            },
            components: next_components,
            converged: false,
            lmax: Some(self.config.lmax),
            k_mesh: current.k_mesh,
        };
        next_state.validate()?;

        Ok(KkrScfStepProposal {
            next_state,
            cpa_summary: contour_eval.cpa_summary,
        })
    }

    fn rollback_to_accepted(&mut self, accepted: &KkrScfAcceptedState) {
        if accepted.iteration == 0 {
            self.anderson_history.clear();
            self.last_iteration = None;
        } else {
            self.anderson_history = self.accepted_anderson_history.clone();
            self.last_iteration = self.accepted_last_iteration;
        }
        self.last_contour_workers_executed = self.accepted_last_contour_workers_executed;
        self.last_energy_breakdown = self.accepted_last_energy_breakdown;
        self.last_execution_audit = self.accepted_last_execution_audit.clone();
    }

    fn set_mixing_beta_override(&mut self, beta: Option<f64>) -> Result<(), KkrScfError> {
        if let Some(b) = beta
            && (!b.is_finite() || b <= 0.0 || b > 1.0)
        {
            return Err(KkrScfError::InvalidConfig(format!(
                "mixing_beta_override must be finite in (0, 1], got {b}"
            )));
        }
        self.mixing_beta_override = beta;
        Ok(())
    }

    fn current_mixing_beta(&self) -> Option<f64> {
        let base = match self.config.mixing {
            KkrScfMixing::Linear { beta } | KkrScfMixing::Anderson { beta, .. } => beta,
        };
        Some(self.mixing_beta_override.unwrap_or(base))
    }
}

/// Compute `G_back_eff^{00}(z) = sum_k w_k (I - G^0(k; z) t_eff)^{-1} G^0(k; z)`.
///
/// Uses the exact algebraic identity `G_back_eff = t_eff^{-1} (tau_eff - t_eff) t_eff^{-1}`
/// directly from `tau_eff` whenever `t_eff` is well-conditioned, and falls back to direct
/// BZ summation when any diagonal channel has `|t_ii| < T_DIAG_DIRECT_GBACK_THRESHOLD`
/// (including the empty-lattice limit `t_eff = 0`).
fn compute_g_back_eff(
    bz_tau: &BrillouinZoneTau,
    z: ComplexEnergy,
    t_eff: &SiteTMatrix,
    tau_eff_vec: &[Complex64],
    lmmax: usize,
) -> Result<DMatrix<Complex64>, KkrScfError> {
    let t_mat = site_t_to_dmatrix(t_eff);
    let min_diag = (0..lmmax)
        .map(|i| t_mat[(i, i)].norm())
        .fold(f64::INFINITY, f64::min);

    if min_diag >= T_DIAG_DIRECT_GBACK_THRESHOLD {
        let tau_mat = DMatrix::from_row_slice(lmmax, lmmax, tau_eff_vec);
        let diff = &tau_mat - &t_mat;
        let t_lu = t_mat.clone().lu();
        if let Some(left) = t_lu.solve(&diff) {
            // Solve right * t_mat = left  <=>  t_mat^T * right^T = left^T.
            if let Some(right_t) = t_mat.transpose().lu().solve(&left.transpose()) {
                let g_back = right_t.transpose();
                if g_back.iter().all(|v| v.re.is_finite() && v.im.is_finite()) {
                    return Ok(g_back);
                }
            }
        }
    }

    // Direct BZ summation (singularity-free for t = 0 and tiny high-l channels).
    let structure = bz_tau.structure();
    let eye = DMatrix::<Complex64>::identity(lmmax, lmmax);
    let t_is_zero = matrix_max_abs(&t_mat) == 0.0;
    let mut g_back_sum = DMatrix::<Complex64>::zeros(lmmax, lmmax);

    for kp in bz_tau.kpoints() {
        let k_cart = structure.k_fractional_to_cartesian(kp.fractional);
        let g0 = structure.matrix_dmatrix_cartesian(k_cart, z)?;
        let g_back_k = if t_is_zero {
            g0
        } else {
            let lhs = &eye - &g0 * &t_mat;
            lhs.lu().solve(&g0).ok_or_else(|| {
                KkrScfError::Physics(KkrError::SingularMatrix(
                    "solve (I - G^0 t_eff) G_back = G^0".into(),
                ))
            })?
        };
        g_back_sum += g_back_k * Complex64::new(kp.weight, 0.0);
    }
    bz_tau
        .apply_site_projection(g_back_sum)
        .map_err(KkrScfError::Physics)
}

/// Lock-free variant of [`compute_g_back_eff`] reusing a per-node precomputed `G^0(k; z)`
/// slice in the direct-BZ fallback path (`t == 0` or tiny high-`l` channels).
fn compute_g_back_eff_with_g0(
    bz_tau: &BrillouinZoneTau,
    g0_mats: &[DMatrix<Complex64>],
    t_eff: &SiteTMatrix,
    tau_eff_vec: &[Complex64],
    lmmax: usize,
) -> Result<DMatrix<Complex64>, KkrScfError> {
    let t_mat = site_t_to_dmatrix(t_eff);
    let min_diag = (0..lmmax)
        .map(|i| t_mat[(i, i)].norm())
        .fold(f64::INFINITY, f64::min);

    if min_diag >= T_DIAG_DIRECT_GBACK_THRESHOLD {
        let tau_mat = DMatrix::from_row_slice(lmmax, lmmax, tau_eff_vec);
        let diff = &tau_mat - &t_mat;
        let t_lu = t_mat.clone().lu();
        if let Some(left) = t_lu.solve(&diff)
            && let Some(right_t) = t_mat.transpose().lu().solve(&left.transpose())
        {
            let g_back = right_t.transpose();
            if g_back.iter().all(|v| v.re.is_finite() && v.im.is_finite()) {
                return Ok(g_back);
            }
        }
    }

    if g0_mats.len() != bz_tau.kpoints().len() {
        return Err(KkrScfError::Physics(KkrError::DimensionMismatch {
            expected: bz_tau.kpoints().len(),
            got: g0_mats.len(),
        }));
    }

    let eye = DMatrix::<Complex64>::identity(lmmax, lmmax);
    let t_is_zero = matrix_max_abs(&t_mat) == 0.0;
    let mut g_back_sum = DMatrix::<Complex64>::zeros(lmmax, lmmax);

    for (kp, g0) in bz_tau.kpoints().iter().zip(g0_mats.iter()) {
        let g_back_k = if t_is_zero {
            g0.clone()
        } else {
            let lhs = &eye - g0 * &t_mat;
            lhs.lu().solve(g0).ok_or_else(|| {
                KkrScfError::Physics(KkrError::SingularMatrix(
                    "solve (I - G^0 t_eff) G_back = G^0".into(),
                ))
            })?
        };
        g_back_sum += g_back_k * Complex64::new(kp.weight, 0.0);
    }
    bz_tau
        .apply_site_projection(g_back_sum)
        .map_err(KkrScfError::Physics)
}

/// Maximum allowed absolute Pulay / Anderson DIIS weight before falling back cleanly
/// to damped linear mixing (`v_in + eff_beta * residual`), preserving full `beta = 0.1`
/// linear-tail acceleration (`|alpha| <= 1/beta = 10` with 20% headroom) while rejecting
/// runaway near-singular extrapolations.
pub const ANDERSON_MAX_WEIGHT_ABS: f64 = 12.0;

/// Maximum allowed `W`-weighted step norm (`Ha`) for an extrapolative Anderson DIIS step
/// (`alpha_j < 0`) during large-residual nonlinear startup, capped at
/// `ANDERSON_EXTRAP_MAX_STEP_HA.max(|beta| * ||f_last||_W)` so linear mixing is never
/// undercut and small-residual contraction tails (`||dx||_W <= 0.50 Ha`) retain full
/// Anderson acceleration.
pub const ANDERSON_EXTRAP_MAX_STEP_HA: f64 = 0.50;

/// Per-component radial (`r dr`) and concentration weighting metadata for Coulomb-regularized,
/// component-order-invariant Pulay / Anderson DIIS mixing.
#[derive(Clone, Debug)]
pub struct AndersonComponentSpec {
    pub label: String,
    pub concentration: f64,
    pub offset: usize,
    pub shell_weights: Vec<f64>,
}

/// Canonical component accumulation order sorted by `(label, index)` so multi-component
/// scalar sums and Anderson Gram dot products are `0-ULP` invariant under component swaps.
fn canonical_label_order<T, F>(items: &[T], label_of: F) -> Vec<usize>
where
    F: Fn(&T) -> &str,
{
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by(|&a, &b| {
        label_of(&items[a])
            .cmp(label_of(&items[b]))
            .then_with(|| a.cmp(&b))
    });
    order
}

/// Compute normalized trapezoidal Coulomb-regularized radial weights on a radial mesh:
/// `w_k = (r_k * dr_k) / sum_j (r_j * dr_j)` with
/// `dr_0 = 0.5*(r_1 - r_0)`, `dr_k = 0.5*(r_{k+1} - r_{k-1})`, `dr_{m-1} = 0.5*(r_{m-1} - r_{m-2})`.
///
/// The `r dr` measure matches the `L^2` norm of `r * dV(r) / r^{1/2}` (cancelling the `1/r`
/// nuclear Coulomb cusp), suppresses deep-core logarithmic-mesh clustering (`r < 0.05 Bohr`)
/// by `~3500x` (`w_core ~ 2.9e-4`), and retains healthy inner-valence weight across
/// `[0.05, 1.0] Bohr` so Anderson DIIS neither over-weights deep-core screening nor
/// concentrates `>93%` of weight on the outermost few mesh points.
pub fn normalized_spherical_shell_weights(r_bohr: &[f64]) -> Result<Vec<f64>, KkrScfError> {
    let m = r_bohr.len();
    if m < 2 {
        return Err(KkrScfError::InvalidState(format!(
            "spherical shell weights require at least 2 radial points, got {m}"
        )));
    }
    for (i, &r) in r_bohr.iter().enumerate() {
        if !r.is_finite() || r < 0.0 || (i > 0 && r <= r_bohr[i - 1]) {
            return Err(KkrScfError::InvalidState(format!(
                "spherical shell weights require finite, non-negative, strictly increasing r_bohr (failed at index {i})"
            )));
        }
    }

    let mut raw = Vec::with_capacity(m);
    let mut sum_raw = 0.0_f64;
    for k in 0..m {
        let dr = if k == 0 {
            0.5 * (r_bohr[1] - r_bohr[0])
        } else if k + 1 == m {
            0.5 * (r_bohr[m - 1] - r_bohr[m - 2])
        } else {
            0.5 * (r_bohr[k + 1] - r_bohr[k - 1])
        };
        let w = r_bohr[k] * dr;
        raw.push(w);
        sum_raw += w;
    }
    if !sum_raw.is_finite() || sum_raw <= 0.0 {
        return Err(KkrScfError::InvalidState(
            "spherical shell weights normalization sum must be finite and positive".into(),
        ));
    }
    Ok(raw.into_iter().map(|w| w / sum_raw).collect())
}

/// Solve the constrained Pulay / Anderson DIIS normal equations:
/// `min_{sum_j alpha_j = 1} || sum_j alpha_j f_j ||_{W}^2`
/// under the Coulomb-regularized radial (`r dr`), concentration-weighted (`c_alpha`),
/// canonical label-sorted-commutative inner product:
/// `<f_i, f_j>_W = sum_{alpha in label_order} c_alpha * sum_k w_{alpha,k} * f_{alpha,i}[k] * f_{alpha,j}[k]`.
///
/// Guarantees:
/// - `0-ULP` component-swap invariance (`(A, B)` <-> `(B, A)` and arbitrary `N`-component permutations),
/// - exact pure-endpoint identity (`[(A, 1.0), (B, 0.0)] == [(A, 1.0)]`),
/// - clean `None` fallback to damped linear mixing if ill-conditioned or any `|alpha_j| > ANDERSON_MAX_WEIGHT_ABS`.
pub fn solve_weighted_anderson_weights(
    history: &[(Vec<f64>, Vec<f64>)],
    components: &[AndersonComponentSpec],
) -> Option<Vec<f64>> {
    let m = history.len();
    if m < 2 || components.is_empty() {
        return None;
    }
    let expected_len = history[0].1.len();
    if history
        .iter()
        .any(|(x, f)| x.len() != expected_len || f.len() != expected_len)
    {
        return None;
    }
    for spec in components {
        if !spec.concentration.is_finite()
            || spec.concentration < 0.0
            || spec.shell_weights.is_empty()
            || spec.offset.checked_add(spec.shell_weights.len())? > expected_len
        {
            return None;
        }
    }

    let canonical_order = canonical_label_order(components, |c| c.label.as_str());
    let mut mat = DMatrix::<f64>::zeros(m + 1, m + 1);
    let mut max_diag = 0.0_f64;
    for i in 0..m {
        for j in i..m {
            let mut dot = 0.0_f64;
            for &comp_idx in &canonical_order {
                let spec = &components[comp_idx];
                if spec.concentration == 0.0 {
                    continue;
                }
                let end = spec.offset + spec.shell_weights.len();
                let fi = &history[i].1[spec.offset..end];
                let fj = &history[j].1[spec.offset..end];
                let mut dot_alpha = 0.0_f64;
                for ((&w, &a), &b) in spec.shell_weights.iter().zip(fi.iter()).zip(fj.iter()) {
                    dot_alpha += w * a * b;
                }
                dot += spec.concentration * dot_alpha;
            }
            mat[(i, j)] = dot;
            mat[(j, i)] = dot;
            if i == j {
                max_diag = max_diag.max(dot.abs());
            }
        }
        mat[(i, m)] = -1.0;
        mat[(m, i)] = -1.0;
    }
    if !max_diag.is_finite() || max_diag == 0.0 {
        return None;
    }
    let reg = 1e-12 * max_diag;
    for i in 0..m {
        mat[(i, i)] += reg;
    }

    let mut rhs = DVector::<f64>::zeros(m + 1);
    rhs[m] = -1.0;

    let sol = mat.lu().solve(&rhs)?;
    let weights: Vec<f64> = (0..m).map(|i| sol[i]).collect();
    if weights
        .iter()
        .any(|w| !w.is_finite() || w.abs() > ANDERSON_MAX_WEIGHT_ABS)
    {
        return None;
    }
    Some(weights)
}

/// Compute the canonical label-sorted `W`-weighted L2 norm of `a` (when `b` is `None`)
/// or `a - b` (when `b` is `Some`), using the exact same `r * dr` radial weights,
/// `c_alpha` concentration weighting, and `c_alpha == 0.0` skip as
/// [`solve_weighted_anderson_weights`] for `0-ULP` component-swap invariance and exact
/// pure-endpoint identity.
fn weighted_anderson_diff_norm(
    a: &[f64],
    b: Option<&[f64]>,
    components: &[AndersonComponentSpec],
) -> Option<f64> {
    let canonical_order = canonical_label_order(components, |c| c.label.as_str());
    let mut sum_sq = 0.0_f64;
    for &comp_idx in &canonical_order {
        let spec = &components[comp_idx];
        if !spec.concentration.is_finite() || spec.concentration < 0.0 {
            return None;
        }
        if spec.concentration == 0.0 {
            continue;
        }
        let end = spec.offset.checked_add(spec.shell_weights.len())?;
        if end > a.len() {
            return None;
        }
        let a_slice = &a[spec.offset..end];
        let mut comp_sq = 0.0_f64;
        match b {
            Some(b_all) => {
                if end > b_all.len() {
                    return None;
                }
                let b_slice = &b_all[spec.offset..end];
                for ((&w, &av), &bv) in spec
                    .shell_weights
                    .iter()
                    .zip(a_slice.iter())
                    .zip(b_slice.iter())
                {
                    let d = av - bv;
                    comp_sq += w * d * d;
                }
            }
            None => {
                for (&w, &av) in spec.shell_weights.iter().zip(a_slice.iter()) {
                    comp_sq += w * av * av;
                }
            }
        }
        sum_sq += spec.concentration * comp_sq;
    }
    let norm = sum_sq.sqrt();
    norm.is_finite().then_some(norm)
}

/// Apply one radially weighted Anderson DIIS mixing step (returning `(v_next_flat, used_weights)`),
/// falling back cleanly to damped linear mixing (`x_last + beta * f_last`, `used_weights = None`)
/// whenever `history.len() < 2`, the Gram system is ill-conditioned, any weight exceeds
/// [`ANDERSON_MAX_WEIGHT_ABS`], or an extrapolative step (`alpha_j < 0`) exceeds the `W`-weighted
/// startup step safeguard ([`ANDERSON_EXTRAP_MAX_STEP_HA`]).
pub fn mix_anderson_step(
    history: &[(Vec<f64>, Vec<f64>)],
    components: &[AndersonComponentSpec],
    beta: f64,
) -> Option<(Vec<f64>, Option<Vec<f64>>)> {
    let (x_last, f_last) = history.last()?;
    let n = x_last.len();
    if f_last.len() != n || !beta.is_finite() {
        return None;
    }
    let linear_fallback = || -> Vec<f64> {
        x_last
            .iter()
            .zip(f_last.iter())
            .map(|(&vi, &r)| vi + beta * r)
            .collect()
    };

    if history.len() < 2 {
        return Some((linear_fallback(), None));
    }
    if let Some(weights) = solve_weighted_anderson_weights(history, components) {
        let mut next = vec![0.0_f64; n];
        for ((x_j, f_j), &alpha_j) in history.iter().zip(weights.iter()) {
            for (dst, (&xj, &fj)) in next.iter_mut().zip(x_j.iter().zip(f_j.iter())) {
                *dst += alpha_j * (xj + beta * fj);
            }
        }
        if next.iter().all(|v| v.is_finite()) {
            let is_extrapolating = weights.iter().any(|&a| a < 0.0);
            let step_safe = if is_extrapolating {
                match (
                    weighted_anderson_diff_norm(&next, Some(x_last), components),
                    weighted_anderson_diff_norm(f_last, None, components),
                ) {
                    (Some(dx_norm_w), Some(f_norm_w)) => {
                        dx_norm_w <= ANDERSON_EXTRAP_MAX_STEP_HA.max(beta.abs() * f_norm_w)
                    }
                    _ => false,
                }
            } else {
                true
            };
            if step_safe {
                return Some((next, Some(weights)));
            }
        }
    }
    Some((linear_fallback(), None))
}

fn validate_radial_pair(r_bohr: &[f64], f_r: &[f64]) -> Result<(), KkrScfError> {
    if r_bohr.len() != f_r.len() {
        return Err(KkrScfError::InvalidState(format!(
            "radial array length mismatch: r={}, f={}",
            r_bohr.len(),
            f_r.len()
        )));
    }
    if r_bohr.len() < 2 {
        return Err(KkrScfError::InvalidState(format!(
            "radial mesh requires at least 2 points, got {}",
            r_bohr.len()
        )));
    }
    for (i, (&r, &f)) in r_bohr.iter().zip(f_r.iter()).enumerate() {
        if !r.is_finite() || !f.is_finite() {
            return Err(KkrScfError::NonFiniteState(format!(
                "non-finite radial mesh or function value at index {i}"
            )));
        }
        if r < 0.0 || (i > 0 && r <= r_bohr[i - 1]) {
            return Err(KkrScfError::InvalidState(format!(
                "radial mesh must be non-negative and strictly increasing at index {i}"
            )));
        }
    }
    Ok(())
}

/// High-order Lagrange derivative estimate at every node of a general (possibly nonuniform) mesh.
/// Uses 4-point cubic Lagrange stencils when `r.len() >= 4` (exact for all cubics `a + b r + c r^2 + d r^3`)
/// and 3-point quadratic stencils for `r.len() == 3`.
fn radial_lagrange_slopes(r: &[f64], f: &[f64]) -> Vec<f64> {
    let n = r.len();
    let mut slopes = vec![0.0_f64; n];
    if n == 2 {
        let s = (f[1] - f[0]) / (r[1] - r[0]);
        slopes[0] = s;
        slopes[1] = s;
        return slopes;
    }
    if n == 3 {
        let h1 = r[1] - r[0];
        let h2 = r[2] - r[0];
        let h12 = r[2] - r[1];
        slopes[0] =
            -((h1 + h2) / (h1 * h2)) * f[0] + (h2 / (h1 * h12)) * f[1] - (h1 / (h2 * h12)) * f[2];
        slopes[1] = (h1 / h2) * ((f[2] - f[1]) / h12) + (h12 / h2) * ((f[1] - f[0]) / h1);
        slopes[2] =
            ((h12 + h2) / (h12 * h2)) * f[2] - (h2 / (h12 * h1)) * f[1] + (h12 / (h2 * h1)) * f[0];
        return slopes;
    }

    for i in 0..n {
        let start = i.saturating_sub(1).min(n - 4);
        let rk = r[i];
        let stencil = &r[start..(start + 4)];
        let mut d_sum = 0.0_f64;
        let mut diag_coeff = 0.0_f64;
        for (j_off, &rj) in stencil.iter().enumerate() {
            let j = start + j_off;
            if j == i {
                continue;
            }
            let mut num = 1.0_f64;
            let mut den = 1.0_f64;
            for (m_off, &rm) in stencil.iter().enumerate() {
                let m = start + m_off;
                if m == j {
                    continue;
                }
                den *= rj - rm;
                if m != i {
                    num *= rk - rm;
                }
            }
            let coeff = num / den;
            d_sum += coeff * f[j];
            diag_coeff -= coeff;
        }
        slopes[i] = d_sum + diag_coeff * f[i];
    }
    slopes
}

/// Exact 3-point Gauss-Legendre integration of `4 pi r^2 p(r)` and `4 pi r p(r)` over `[r_a, r_b]`,
/// where `p(r)` is the cubic Hermite interpolant of `(f_a, f_b, fp_a, fp_b)`.
fn hermite_panel_moments(
    r_a: f64,
    r_b: f64,
    f_a: f64,
    f_b: f64,
    fp_a: f64,
    fp_b: f64,
) -> (f64, f64) {
    // 3-point Gauss-Legendre nodes and weights on [0, 1] (exact through polynomial degree 5).
    const SQRT_3_5: f64 = 0.774_596_669_241_483_4;
    const T_NODES: [f64; 3] = [0.5 * (1.0 - SQRT_3_5), 0.5, 0.5 * (1.0 + SQRT_3_5)];
    const W_NODES: [f64; 3] = [5.0 / 18.0, 4.0 / 9.0, 5.0 / 18.0];

    let dr = r_b - r_a;
    let four_pi_dr = 4.0 * PI * dr;
    let mut int_r2 = 0.0_f64;
    let mut int_r1 = 0.0_f64;

    for (&t, &wt) in T_NODES.iter().zip(W_NODES.iter()) {
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        let p = h00 * f_a + h10 * dr * fp_a + h01 * f_b + h11 * dr * fp_b;
        let r = r_a + t * dr;
        let base = wt * r * p;
        int_r1 += base;
        int_r2 += base * r;
    }

    (four_pi_dr * int_r2, four_pi_dr * int_r1)
}

/// Linear origin tail `int_0^{r_0} 4 pi r^2 (a + b r) dr` when `r_0 > 0`.
fn origin_tail_r2(r: &[f64], f: &[f64]) -> f64 {
    let r0 = r[0];
    if r0 == 0.0 {
        return 0.0;
    }
    let slope = (f[1] - f[0]) / (r[1] - r0);
    let f0 = f[0] - slope * r0;
    4.0 * PI * r0 * r0 * r0 * (f0 / 3.0 + slope * r0 / 4.0)
}

/// Linear origin tail `int_0^{r_0} 4 pi r (a + b r) dr` when `r_0 > 0`.
fn origin_tail_r1(r: &[f64], f: &[f64]) -> f64 {
    let r0 = r[0];
    if r0 == 0.0 {
        return 0.0;
    }
    let slope = (f[1] - f[0]) / (r[1] - r0);
    let f0 = f[0] - slope * r0;
    4.0 * PI * r0 * r0 * (f0 / 2.0 + slope * r0 / 3.0)
}

/// Lagrange extrapolation of `f(r)` to `r = 0.0` from the first positive nodes (`r_1, r_2[, r_3]`).
fn extrapolate_to_origin(r: &[f64], f: &[f64]) -> f64 {
    if r.len() >= 4 {
        let (x1, x2, x3) = (r[1], r[2], r[3]);
        let l1 = (x2 * x3) / ((x1 - x2) * (x1 - x3));
        let l2 = (x1 * x3) / ((x2 - x1) * (x2 - x3));
        let l3 = (x1 * x2) / ((x3 - x1) * (x3 - x2));
        l1 * f[1] + l2 * f[2] + l3 * f[3]
    } else {
        let slope = (f[2] - f[1]) / (r[2] - r[1]);
        f[1] - slope * r[1]
    }
}

fn site_t_to_dmatrix(t_eff: &SiteTMatrix) -> DMatrix<Complex64> {
    let n = t_eff.lmmax;
    DMatrix::from_fn(n, n, |r, c| t_eff.get(r, c))
}

fn matrix_max_abs(mat: &DMatrix<Complex64>) -> f64 {
    mat.iter().map(|v| v.norm()).fold(0.0_f64, f64::max)
}
