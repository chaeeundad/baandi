//! Unpolarized Vosko-Wilk-Nusair (VWN, 1980) LDA exchange-correlation parametrization
//! and explicit KKR functional dispatch in Hartree atomic units.
//!
//! Independently derived from published theory:
//! - S. H. Vosko, L. Wilk, and M. Nusair, *Can. J. Phys.* **58**, 1200 (1980).
//! - Slater exchange (`alpha = 2/3`): `eps_x(n) = -(3/4) (3/pi)^(1/3) n^(1/3)`,
//!   `v_x(n) = (4/3) eps_x(n)`.
//!
//! ## Units and Conventions
//!
//! - Electron density `n` in `Bohr^-3`, Wigner-Seitz radius `r_s = (3 / (4 pi n))^(1/3)` in Bohr,
//!   `x = sqrt(r_s)`.
//! - Correlation energy per electron `eps_c(n)` and potential `v_c(n) = d(n eps_c)/dn` in Hartree
//!   (`1 Ha = 2 Ry`; VWN Table 5 lists `A` in Rydbergs, so `A_Ha = 0.5 * A_Ry = 0.0310907 Ha`).
//! - Explicit variant distinction (no silent default guessing):
//!   - [`VwnVariant::Vwn5`]: Formula V Ceperley-Alder paramagnetic fit
//!     (`A = 0.0310907 Ha`, `x_0 = -0.10498`, `b = 3.72744`, `c = 12.9352`).
//!   - [`VwnVariant::VwnRpa`]: RPA paramagnetic fit
//!     (`A = 0.0310907 Ha`, `x_0 = -0.409286`, `b = 13.0720`, `c = 42.7198`).
//!
//! ## Analytic Formulas
//!
//! With `X(x) = x^2 + b x + c` and `Q = sqrt(4 c - b^2) > 0`:
//!
//! ```text
//! eps_c(x) = A * {
//!     ln(x^2 / X(x))
//!   + (2 b / Q) * atan(Q / (2 x + b))
//!   - (b x_0 / X(x_0)) * [
//!         ln((x - x_0)^2 / X(x))
//!       + (2 (b + 2 x_0) / Q) * atan(Q / (2 x + b))
//!     ]
//! }
//! ```
//!
//! Differentiating analytically with respect to `x` yields the exact rational Padé form
//! (Vosko-Wilk-Nusair Eq. 4.4):
//!
//! ```text
//! x * d(eps_c)/dx = 2 A * [ c (x - x_0) - b x_0 x ] / [ (x - x_0) * X(x) ],
//! v_c(x)          = eps_c(x) - (x / 6) * d(eps_c)/dx
//!                 = eps_c(x) - (A / 3) * [ c (x - x_0) - b x_0 x ] / [ (x - x_0) * X(x) ].
//! ```

use std::f64::consts::PI;

use crate::kkr::conventions::KkrError;
use crate::xc::{NEGATIVE_ROUNDOFF, XcPoint, lda_pz};

/// Tolerated tiny negative numerical roundoff (`-1e-14 Bohr^-3`) clamped to `0.0`.
/// Any density strictly below `-NEGATIVE_DENSITY_TOL_BOHR3` fails closed.
pub const NEGATIVE_DENSITY_TOL_BOHR3: f64 = NEGATIVE_ROUNDOFF;

/// Density below which VWN evaluates cleanly to zero (`XcPoint::default()`) without
/// singular `1 / n^(1/3)` overflow.
pub const VWN_ZERO_DENSITY_CUTOFF_BOHR3: f64 = 1e-30;

/// VWN5 paramagnetic amplitude `A` in Hartree (`0.0621814 Ry / 2`).
pub const VWN5_A_HA: f64 = 0.0310907;
/// VWN5 paramagnetic parameter `x_0`.
pub const VWN5_X0: f64 = -0.10498;
/// VWN5 paramagnetic parameter `b`.
pub const VWN5_B: f64 = 3.72744;
/// VWN5 paramagnetic parameter `c`.
pub const VWN5_C: f64 = 12.9352;

/// VWN-RPA paramagnetic amplitude `A` in Hartree (`0.0621814 Ry / 2`).
pub const VWN_RPA_A_HA: f64 = 0.0310907;
/// VWN-RPA paramagnetic parameter `x_0`.
pub const VWN_RPA_X0: f64 = -0.409286;
/// VWN-RPA paramagnetic parameter `b`.
pub const VWN_RPA_B: f64 = 13.0720;
/// VWN-RPA paramagnetic parameter `c`.
pub const VWN_RPA_C: f64 = 42.7198;

/// Explicit unpolarized VWN (1980) parametrization variant.
///
/// Intentionally does not implement `Default`: callers must choose [`VwnVariant::Vwn5`]
/// or [`VwnVariant::VwnRpa`] explicitly so Ceperley-Alder and RPA parametrizations are
/// never silently conflated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VwnVariant {
    /// Formula V (VWN5): Ceperley-Alder Monte Carlo paramagnetic fit.
    Vwn5,
    /// VWN-RPA: Random Phase Approximation paramagnetic fit.
    VwnRpa,
}

/// Published Vosko-Wilk-Nusair (1980) paramagnetic correlation parameters in Hartree units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VwnParameters {
    pub a_ha: f64,
    pub x0: f64,
    pub b: f64,
    pub c: f64,
}

impl VwnVariant {
    /// Return the published Hartree-unit parameter set for this VWN variant.
    #[inline]
    pub const fn parameters(self) -> VwnParameters {
        match self {
            Self::Vwn5 => VwnParameters {
                a_ha: VWN5_A_HA,
                x0: VWN5_X0,
                b: VWN5_B,
                c: VWN5_C,
            },
            Self::VwnRpa => VwnParameters {
                a_ha: VWN_RPA_A_HA,
                x0: VWN_RPA_X0,
                b: VWN_RPA_B,
                c: VWN_RPA_C,
            },
        }
    }
}

/// Explicit unpolarized LDA exchange-correlation functional choice for KKR kernels.
///
/// Intentionally does not implement `Default` to prohibit silent functional fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KkrXcFunctional {
    /// Perdew-Zunger 1981 (PZ81), delegated to [`crate::xc::lda_pz`].
    LdaPz81,
    /// Vosko-Wilk-Nusair 1980 Formula V (Ceperley-Alder fit).
    LdaVwn5,
    /// Vosko-Wilk-Nusair 1980 RPA parametrization.
    LdaVwnRpa,
}

/// Validate a scalar density `n` in `Bohr^-3`: reject non-finite values and densities
/// strictly below `-NEGATIVE_DENSITY_TOL_BOHR3` (`-1e-14`), clamping tiny roundoff in
/// `[-1e-14, 0.0]` to `0.0`.
#[inline]
pub fn validate_density(n_bohr3: f64) -> Result<f64, KkrError> {
    if !n_bohr3.is_finite() {
        return Err(KkrError::NonFinite(format!(
            "XC density must be finite, got {n_bohr3}"
        )));
    }
    if n_bohr3 < -NEGATIVE_DENSITY_TOL_BOHR3 {
        return Err(KkrError::InvalidInput(format!(
            "XC density {n_bohr3:.6e} Bohr^-3 is below negative roundoff tolerance -{NEGATIVE_DENSITY_TOL_BOHR3:.1e}"
        )));
    }
    Ok(n_bohr3.max(0.0))
}

/// Compute the Wigner-Seitz radius `r_s = (3 / (4 pi n))^(1/3)` in Bohr for `n > 0`.
#[inline]
pub fn wigner_seitz_radius(n_bohr3: f64) -> Result<f64, KkrError> {
    if !n_bohr3.is_finite() {
        return Err(KkrError::NonFinite(format!(
            "density must be finite, got {n_bohr3}"
        )));
    }
    if n_bohr3 <= 0.0 {
        return Err(KkrError::InvalidInput(format!(
            "Wigner-Seitz radius requires strictly positive density, got {n_bohr3:.6e}"
        )));
    }
    let rs = (3.0 / (4.0 * PI)).cbrt() / n_bohr3.cbrt();
    if !rs.is_finite() {
        return Err(KkrError::NonFinite(format!(
            "Wigner-Seitz radius overflowed for density {n_bohr3:.6e}"
        )));
    }
    Ok(rs)
}

/// Compute unpolarized VWN correlation `(eps_c_ha, v_c_ha)` directly from the Wigner-Seitz
/// radius `rs_bohr > 0` in Hartree atomic units.
pub fn vwn_correlation_from_rs(rs_bohr: f64, variant: VwnVariant) -> Result<(f64, f64), KkrError> {
    if !rs_bohr.is_finite() {
        return Err(KkrError::NonFinite(format!(
            "Wigner-Seitz radius r_s must be finite, got {rs_bohr}"
        )));
    }
    if rs_bohr <= 0.0 {
        return Err(KkrError::InvalidInput(format!(
            "Wigner-Seitz radius r_s must be > 0, got {rs_bohr:.6e}"
        )));
    }

    let p = variant.parameters();
    let x = rs_bohr.sqrt();
    let x2 = rs_bohr;
    let big_x = x2 + p.b * x + p.c;
    let big_x0 = p.x0 * p.x0 + p.b * p.x0 + p.c;
    let q = (4.0 * p.c - p.b * p.b).sqrt();

    let atan_term = (q / (2.0 * x + p.b)).atan();
    let dx = x - p.x0;
    let bx0_over_x0 = (p.b * p.x0) / big_x0;

    let eps_c = p.a_ha
        * ((x2 / big_x).ln() + (2.0 * p.b / q) * atan_term
            - bx0_over_x0
                * (((dx * dx) / big_x).ln() + (2.0 * (p.b + 2.0 * p.x0) / q) * atan_term));

    // Exact analytic derivative:
    //   x * d(eps_c)/dx = 2 A * [ c * (x - x_0) - b * x_0 * x ] / [ (x - x_0) * X(x) ]
    //   v_c = eps_c - (x / 6) * d(eps_c)/dx
    let v_c = eps_c - (p.a_ha / 3.0) * (p.c * dx - p.b * p.x0 * x) / (dx * big_x);

    if !eps_c.is_finite() || !v_c.is_finite() {
        return Err(KkrError::NonFinite(format!(
            "VWN correlation evaluation produced non-finite output at r_s={rs_bohr:.6e}"
        )));
    }

    Ok((eps_c, v_c))
}

/// Evaluate unpolarized Slater exchange + VWN correlation at electron density `n_bohr3`
/// (`Bohr^-3`), returning [`XcPoint`] in Hartree atomic units.
///
/// - Returns `XcPoint::default()` (all zeros) cleanly for `n == 0.0` (and densities within
///   `[-1e-14, 1e-30]`).
/// - Fails closed on non-finite density or `n < -1e-14 Bohr^-3`.
pub fn lda_vwn(n_bohr3: f64, variant: VwnVariant) -> Result<XcPoint, KkrError> {
    let n = validate_density(n_bohr3)?;
    if n <= VWN_ZERO_DENSITY_CUTOFF_BOHR3 {
        return Ok(XcPoint::default());
    }

    let n_cbrt = n.cbrt();
    let eps_x = -0.75 * (3.0 / PI).cbrt() * n_cbrt;
    let v_x = (4.0 / 3.0) * eps_x;
    let rs = (3.0 / (4.0 * PI)).cbrt() / n_cbrt;
    let (eps_c, v_c) = vwn_correlation_from_rs(rs, variant)?;

    if !eps_x.is_finite() || !v_x.is_finite() {
        return Err(KkrError::NonFinite(format!(
            "Slater exchange produced non-finite output at n={n_bohr3:.6e}"
        )));
    }

    Ok(XcPoint {
        eps_x,
        eps_c,
        v_x,
        v_c,
    })
}

/// Evaluate unpolarized Slater exchange + VWN5 (Formula V, Ceperley-Alder fit) correlation.
#[inline]
pub fn lda_vwn5(n_bohr3: f64) -> Result<XcPoint, KkrError> {
    lda_vwn(n_bohr3, VwnVariant::Vwn5)
}

/// Evaluate unpolarized Slater exchange + VWN-RPA correlation.
#[inline]
pub fn lda_vwn_rpa(n_bohr3: f64) -> Result<XcPoint, KkrError> {
    lda_vwn(n_bohr3, VwnVariant::VwnRpa)
}

/// Evaluate an explicitly selected [`KkrXcFunctional`] at electron density `n_bohr3`
/// (`Bohr^-3`), returning [`XcPoint`] in Hartree atomic units.
///
/// [`KkrXcFunctional::LdaPz81`] validates `n_bohr3` fail-closed and delegates directly
/// to [`crate::xc::lda_pz`].
pub fn evaluate_kkr_xc_point(
    functional: KkrXcFunctional,
    n_bohr3: f64,
) -> Result<XcPoint, KkrError> {
    let n = validate_density(n_bohr3)?;
    match functional {
        KkrXcFunctional::LdaPz81 => lda_pz(n).map_err(|e| KkrError::InvalidInput(e.to_string())),
        KkrXcFunctional::LdaVwn5 => lda_vwn5(n),
        KkrXcFunctional::LdaVwnRpa => lda_vwn_rpa(n),
    }
}

/// Evaluate an explicitly selected [`KkrXcFunctional`] on a radial density array `n_bohr3`.
pub fn evaluate_kkr_xc_radial(
    functional: KkrXcFunctional,
    n_bohr3: &[f64],
) -> Result<Vec<XcPoint>, KkrError> {
    let mut out = Vec::with_capacity(n_bohr3.len());
    for &n in n_bohr3 {
        out.push(evaluate_kkr_xc_point(functional, n)?);
    }
    Ok(out)
}
