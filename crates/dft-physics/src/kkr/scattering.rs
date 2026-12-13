//! Single-site muffin-tin radial scattering and imported `t(E)` adapter (WS1: kkr-core).
//!
//! # Physics and Sign Conventions (Hartree Atomic Units)
//!
//! Internally all quantities use Hartree atomic units (`hbar = m_e = e = 1`, Bohr,
//! Hartree; `1 Ha = 2 Ry`). The free-electron Hamiltonian is `H_0 = -1/2 nabla^2`,
//! the retarded free Green's function `G_0(z) = (z - H_0)^{-1}` for `Im(z) > 0` is
//!
//! ```text
//! G_0(r, r'; z) = -1/(2 pi) * exp(i kappa |r - r'|) / |r - r'|
//!               = -2 i kappa * sum_L j_l(kappa r_<) h_l^(+)(kappa r_>) Y_L(r_hat) Y_L(r'_hat),
//! ```
//!
//! where `kappa = sqrt(2 z)` (`Im(kappa) > 0`), `j_l` is the spherical Bessel
//! function, and `h_l^(+)(z) = j_l(z) + i y_l(z)` is the outgoing spherical Hankel
//! function (`h_0^(+)(z) = -i exp(i z) / z`, Wronskian `j_l h_l^(+)' - j_l' h_l^(+) = i / z^2`).
//!
//! Outside a spherical muffin-tin potential `V(r)` (`V(r) = 0` for `r > r_mt`),
//! the Lippmann-Schwinger scattering wavefunction for angular momentum `l` is
//!
//! ```text
//! R_l^scatt(r) = j_l(kappa r) - 2 i kappa * t_l(z) * h_l^(+)(kappa r),
//! ```
//!
//! where the single-site scattering matrix element `t_l(z) = <j_l | T(z) | j_l>`
//! matches the logarithmic derivative `L_l = R'_l(r_mt) / R_l(r_mt)` of the regular
//! interior radial solution `R_l(r)` via
//!
//! ```text
//! t_l(z) = -i / (2 kappa) * [ (d/dr j_l - L_l j_l) / (d/dr h_l^(+) - L_l h_l^(+)) ]_{r=r_mt}
//!        = -1 / (2 kappa) * [ (d/dr j_l - L_l j_l) / (d/dr h_tilde_l^(+) - L_l h_tilde_l^(+)) ]_{r=r_mt},
//! ```
//!
//! where `h_tilde_l^(+) = y_l - i j_l = -i h_l^(+)` is the KKR textbook Hankel
//! convention. On the real energy axis (`E > 0`, `eta -> 0+`, real phase shift `delta_l`):
//!
//! ```text
//! t_l(E)      = -(1 / (2 kappa)) * exp(i delta_l) * sin(delta_l)
//!             = -(1 / (2 kappa)) / (cot(delta_l) - i),
//! Im(t_l^-1)  = +2 kappa,
//! Im(t_l)     = -2 kappa |t_l|^2 <= 0.
//! ```
//!
//! Relation to Rydberg-unit KKR (`H_0 = -nabla^2`, same `kappa = sqrt(z_Ry) = sqrt(2 z_Ha)`):
//! `t_l^Ha = (1/2) t_l^Ry = HA_PER_RY * t_l^Ry`, while `G^0_Ha = 2 G^0_Ry`, so the
//! dimensionless product `G^0 * t` is unit-invariant and `tau(k; z) = [t(z)^{-1} - G^0(k; z)]^{-1}`
//! pairs consistently with `structure.rs` and `tau_dos.rs`.

use std::fmt::Write as _;

use num_complex::Complex64;

use crate::kkr::conventions::{
    ComplexEnergy, HA_PER_RY, KkrConventions, KkrError, SingleSiteScatterer, SiteTMatrix,
    SpinNormalization, ha_to_ry, lmmax_for, ry_to_ha,
};

/// Maximum angular momentum supported by the Bessel/Hankel special functions.
pub const MAX_BESSEL_L: usize = 16;
/// Maximum angular momentum supported by the single-site muffin-tin radial solver.
pub const MAX_SCATTERING_LMAX: usize = 8;
/// Default tolerance (`Ha * Bohr`) for verifying the nuclear Coulomb cusp
/// `lim_{r -> 0+} r * V_total_Ha(r) = -Z` in Pathway A common potentials.
pub const DEFAULT_NUCLEAR_CUSP_TOL_HA_BOHR: f64 = 1e-3;
/// Relative/absolute tolerance (Bohr) for verifying `r_bohr.last() == r_mt_bohr`.
pub const R_MT_MATCH_TOL_BOHR: f64 = 1e-9;

/// Evaluate spherical Bessel functions `j_l(z)` for `l = 0..=lmax` at complex `z`.
///
/// Uses an exact Taylor series for small `|z|` (`|z| <= 1.0`) and Miller's
/// downward recurrence normalized against `j_0(z)` / `j_1(z)` for larger `|z|`.
pub fn spherical_bessel_j(lmax: usize, z: Complex64) -> Result<Vec<Complex64>, KkrError> {
    let (j, _) = spherical_bessel_j_and_deriv(lmax, z)?;
    Ok(j)
}

/// Evaluate spherical Bessel functions `j_l(z)` and their derivatives `d/dz j_l(z)`
/// for `l = 0..=lmax` at complex `z`.
pub fn spherical_bessel_j_and_deriv(
    lmax: usize,
    z: Complex64,
) -> Result<(Vec<Complex64>, Vec<Complex64>), KkrError> {
    if lmax > MAX_BESSEL_L {
        return Err(KkrError::InvalidInput(format!(
            "lmax={lmax} exceeds MAX_BESSEL_L={MAX_BESSEL_L}"
        )));
    }
    if !z.re.is_finite() || !z.im.is_finite() {
        return Err(KkrError::NonFinite(
            "non-finite complex argument in spherical_bessel_j".into(),
        ));
    }

    let mut j = vec![Complex64::new(0.0, 0.0); lmax + 1];
    let mut dj = vec![Complex64::new(0.0, 0.0); lmax + 1];
    let abs_z = z.norm();

    if abs_z <= 1.5 {
        for l in 0..=lmax {
            let (jl, djl) = bessel_j_taylor(l, z);
            j[l] = jl;
            dj[l] = djl;
        }
        return Ok((j, dj));
    }

    // Miller's downward recurrence for j_l(z).
    let l_start = (lmax + 28).max((1.5 * abs_z).ceil() as usize + 28);
    let mut f_next = Complex64::new(0.0, 0.0);
    let mut f_curr = Complex64::new(1e-30, 0.0);
    let mut vals = vec![Complex64::new(0.0, 0.0); lmax + 2];
    let inv_z = Complex64::new(1.0, 0.0) / z;

    for n in (1..=l_start).rev() {
        let f_prev = Complex64::new((2 * n + 1) as f64, 0.0) * inv_z * f_curr - f_next;
        // Rescale dynamically to prevent overflow for large l_start.
        if f_prev.norm() > 1e100 {
            let scale = 1e-100;
            f_next = f_curr * scale;
            f_curr = f_prev * scale;
            for v in vals.iter_mut() {
                *v *= scale;
            }
        } else {
            f_next = f_curr;
            f_curr = f_prev;
        }
        let idx = n - 1;
        if idx <= lmax + 1 {
            vals[idx] = f_curr;
        }
    }

    let sin_z = z.sin();
    let cos_z = z.cos();
    let j0_exact = sin_z * inv_z;
    let j1_exact = (sin_z * inv_z - cos_z) * inv_z;

    let norm_factor = if j0_exact.norm_sqr() >= j1_exact.norm_sqr() {
        j0_exact / vals[0]
    } else {
        j1_exact / vals[1]
    };

    for l in 0..=lmax {
        j[l] = vals[l] * norm_factor;
    }
    let j_lmax_plus_1 = vals[lmax + 1] * norm_factor;

    // Derivatives: j'_0(z) = -j_1(z), j'_l(z) = j_{l-1}(z) - (l+1)/z * j_l(z).
    dj[0] = if lmax >= 1 { -j[1] } else { -j_lmax_plus_1 };
    for l in 1..=lmax {
        dj[l] = j[l - 1] - Complex64::new((l + 1) as f64, 0.0) * inv_z * j[l];
    }

    if j.iter().any(|v| !v.re.is_finite() || !v.im.is_finite())
        || dj.iter().any(|v| !v.re.is_finite() || !v.im.is_finite())
    {
        return Err(KkrError::NonFinite(
            "non-finite output in spherical_bessel_j".into(),
        ));
    }

    Ok((j, dj))
}

fn bessel_j_taylor(l: usize, z: Complex64) -> (Complex64, Complex64) {
    // j_l(z) = z^l / (2l+1)!! * sum_{k=0}^inf (-z^2/2)^k / [k! (2l+3)(2l+5)...(2l+2k+1)]
    let mut double_fact = 1.0_f64;
    for k in 0..=l {
        double_fact *= (2 * k + 1) as f64;
    }
    let neg_half_z2 = -0.5 * z * z;
    let mut sum = Complex64::new(1.0, 0.0);
    let mut dsum_dz = Complex64::new(0.0, 0.0);
    let mut term = Complex64::new(1.0, 0.0);
    for k in 1..=32 {
        let denom = (k as f64) * ((2 * l + 2 * k + 1) as f64);
        term = term * neg_half_z2 / denom;
        sum += term;
        // d/dz [ (-z^2/2)^k ] = 2k / z * (-z^2/2)^k; handle separately to stay regular at z=0.
        if k == 1 {
            dsum_dz += -z / ((2 * l + 3) as f64);
        } else {
            // Avoid dividing by z: rebuild using factor (2k) * term / z when |z| > 0.
            if z.norm_sqr() > 0.0 {
                dsum_dz += term * Complex64::new((2 * k) as f64, 0.0) / z;
            }
        }
        if term.norm_sqr() < 1e-34 * sum.norm_sqr().max(1e-30) {
            break;
        }
    }
    let z_pow_l = if l == 0 {
        Complex64::new(1.0, 0.0)
    } else {
        z.powu(l as u32)
    };
    let inv_df = 1.0 / double_fact;
    let jl = z_pow_l * inv_df * sum;
    let djl = if l == 0 {
        dsum_dz * inv_df
    } else {
        let z_pow_lm1 = if l == 1 {
            Complex64::new(1.0, 0.0)
        } else {
            z.powu((l - 1) as u32)
        };
        (Complex64::new(l as f64, 0.0) * z_pow_lm1 * sum + z_pow_l * dsum_dz) * inv_df
    };
    (jl, djl)
}

/// Evaluate outgoing spherical Hankel functions `h_l^(+)(z) = j_l(z) + i y_l(z)`
/// for `l = 0..=lmax` at nonzero complex `z`.
///
/// Uses the exact finite expansion
/// `h_l^(+)(z) = (-i)^(l+1) * (exp(i z) / z) * sum_{k=0}^l [(l+k)! / (k!(l-k)!)] * (i / (2 z))^k`,
/// which is free of recurrence loss and cancellation for all `z != 0` and `l <= 16`.
pub fn spherical_hankel_plus(lmax: usize, z: Complex64) -> Result<Vec<Complex64>, KkrError> {
    let (h, _) = spherical_hankel_plus_and_deriv(lmax, z)?;
    Ok(h)
}

/// Evaluate outgoing spherical Hankel functions `h_l^(+)(z)` and their derivatives
/// `d/dz h_l^(+)(z)` for `l = 0..=lmax` at nonzero complex `z`.
pub fn spherical_hankel_plus_and_deriv(
    lmax: usize,
    z: Complex64,
) -> Result<(Vec<Complex64>, Vec<Complex64>), KkrError> {
    if lmax > MAX_BESSEL_L {
        return Err(KkrError::InvalidInput(format!(
            "lmax={lmax} exceeds MAX_BESSEL_L={MAX_BESSEL_L}"
        )));
    }
    if !z.re.is_finite() || !z.im.is_finite() {
        return Err(KkrError::NonFinite(
            "non-finite complex argument in spherical_hankel_plus".into(),
        ));
    }
    if z.norm() == 0.0 {
        return Err(KkrError::InvalidInput(
            "spherical_hankel_plus is singular at z = 0".into(),
        ));
    }

    let i_unit = Complex64::new(0.0, 1.0);
    let neg_i = Complex64::new(0.0, -1.0);
    let inv_z = Complex64::new(1.0, 0.0) / z;
    let exp_iz_over_z = (i_unit * z).exp() * inv_z;
    let step = i_unit * 0.5 * inv_z;

    let mut h = vec![Complex64::new(0.0, 0.0); lmax + 2];
    let mut neg_i_pow = neg_i; // (-i)^(l+1) starting at l=0
    for (l, slot) in h.iter_mut().enumerate() {
        let mut poly = Complex64::new(1.0, 0.0);
        let mut term = Complex64::new(1.0, 0.0);
        for k in 1..=l {
            let factor = ((l + k) * (l + 1 - k)) as f64 / (k as f64);
            term = term * step * factor;
            poly += term;
        }
        *slot = neg_i_pow * exp_iz_over_z * poly;
        neg_i_pow *= neg_i;
    }

    let mut dh = vec![Complex64::new(0.0, 0.0); lmax + 1];
    dh[0] = -h[1];
    for l in 1..=lmax {
        dh[l] = h[l - 1] - Complex64::new((l + 1) as f64, 0.0) * inv_z * h[l];
    }
    h.truncate(lmax + 1);

    if h.iter().any(|v| !v.re.is_finite() || !v.im.is_finite())
        || dh.iter().any(|v| !v.re.is_finite() || !v.im.is_finite())
    {
        return Err(KkrError::NonFinite(
            "non-finite output in spherical_hankel_plus".into(),
        ));
    }

    Ok((h, dh))
}

/// Output of a single angular-momentum radial scattering solve at `r = r_mt`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RadialScatteringChannel {
    /// Angular momentum quantum number `l`.
    pub l: usize,
    /// Logarithmic derivative `L_l = R'_l(r_mt) / R_l(r_mt)` in `Bohr^-1`
    /// (`Complex64::new(f64::INFINITY, 0.0)` only at an exact radial node `R_l(r_mt) == 0`).
    pub log_deriv_bohr_inv: Complex64,
    /// Single-site scattering matrix element `t_l(z)` in Hartree atomic units.
    pub t_l: Complex64,
    /// Single-site Jost function `alpha_l(z)` normalized to `1.0` for `V(r) = 0`.
    pub jost_alpha: Complex64,
}

/// Extended single-site radial scattering output including on-site sphere integrals
/// over `[0, r_mt]` required for ASA / local sphere-integrated Green's function DOS.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RadialScatteringIntegrals {
    /// Base channel scattering result (`l`, `log_deriv_bohr_inv`, `t_l`, `jost_alpha`).
    pub channel: RadialScatteringChannel,
    /// Single-site radial Green's function integral
    /// `I_l^ss(z) = -2 i kappa * int_0^{r_mt} R_l^scatt(r; z) H_l^scatt(r; z) r^2 dr`.
    pub single_site_integral: Complex64,
    /// Regular scattering radial overlap integral
    /// `I_l^reg(z) = int_0^{r_mt} [R_l^scatt(r; z)]^2 r^2 dr`.
    pub regular_integral: Complex64,
}

/// Extended single-site radial scattering output exposing both on-site sphere integrals
/// and the radial scattering wavefunctions `R_l^scatt(r; z)` and `H_l^scatt(r; z)` on
/// the potential's radial mesh `r_bohr`.
#[derive(Clone, Debug, PartialEq)]
pub struct RadialScatteringProfile {
    /// Base channel scattering result and sphere integrals over `[0, r_mt]`.
    pub integrals: RadialScatteringIntegrals,
    /// Regular scattering radial wavefunction `R_l^scatt(r_i; z)` on `r_bohr`.
    pub regular_r: Vec<Complex64>,
    /// Outgoing irregular scattering radial wavefunction `H_l^scatt(r_i; z)` on `r_bohr`
    /// (`0.0` at an exact origin node `r_0 == 0.0` where `H_l` is singular; use
    /// `r_times_regular_irregular` or `r > 0` nodes for radial Green's function densities).
    pub irregular_h: Vec<Complex64>,
    /// Finite scaled product `r_i * R_l^scatt(r_i; z) * H_l^scatt(r_i; z)` on `r_bohr`,
    /// computed directly from reduced radial variables without dividing by `r_i^{l+1}`.
    pub r_times_regular_irregular: Vec<Complex64>,
}

/// Spherical muffin-tin potential `V(r)` on a radial grid `r_bohr` measured relative
/// to the muffin-tin zero `v_mtz_ha = 0` (`V(r) = 0` for `r > r_mt`).
#[derive(Clone, Debug, PartialEq)]
pub struct SphericalMuffinTinPotential {
    r_bohr: Vec<f64>,
    v_ha: Vec<f64>,
    lmax: usize,
}

impl SphericalMuffinTinPotential {
    /// Construct a validated spherical muffin-tin potential.
    ///
    /// Requires `r_bohr.len() == v_ha.len() >= 3`, strictly increasing finite `r_bohr`
    /// with `r_bohr[0] >= 0.0`, finite `v_ha`, and `lmax <= MAX_SCATTERING_LMAX`.
    pub fn new(r_bohr: Vec<f64>, v_ha: Vec<f64>, lmax: usize) -> Result<Self, KkrError> {
        if lmax > MAX_SCATTERING_LMAX {
            return Err(KkrError::InvalidInput(format!(
                "lmax={lmax} exceeds MAX_SCATTERING_LMAX={MAX_SCATTERING_LMAX}"
            )));
        }
        if r_bohr.len() != v_ha.len() {
            return Err(KkrError::DimensionMismatch {
                expected: r_bohr.len(),
                got: v_ha.len(),
            });
        }
        if r_bohr.len() < 3 {
            return Err(KkrError::InvalidInput(
                "radial grid requires at least 3 points".into(),
            ));
        }
        if !r_bohr[0].is_finite() || r_bohr[0] < 0.0 {
            return Err(KkrError::InvalidInput(format!(
                "r_bohr[0] must be finite and >= 0, got {}",
                r_bohr[0]
            )));
        }
        for i in 0..r_bohr.len() {
            if !r_bohr[i].is_finite() || !v_ha[i].is_finite() {
                return Err(KkrError::NonFinite(format!(
                    "non-finite radial mesh/potential at index {i}"
                )));
            }
            if i > 0 && r_bohr[i] <= r_bohr[i - 1] {
                return Err(KkrError::InvalidInput(format!(
                    "r_bohr must be strictly increasing at index {i}: {} <= {}",
                    r_bohr[i],
                    r_bohr[i - 1]
                )));
            }
        }
        Ok(Self { r_bohr, v_ha, lmax })
    }

    /// Construct an empty muffin-tin potential (`V(r) = 0`) on a uniform radial grid `[0, r_mt]`.
    pub fn empty(r_mt_bohr: f64, n_grid: usize, lmax: usize) -> Result<Self, KkrError> {
        Self::square_well(r_mt_bohr, 0.0, n_grid, lmax)
    }

    /// Construct a spherical square well `V(r) = -depth_ha` for `0 <= r <= r_mt`
    /// on a uniform radial grid of `n_grid` points.
    pub fn square_well(
        r_mt_bohr: f64,
        depth_ha: f64,
        n_grid: usize,
        lmax: usize,
    ) -> Result<Self, KkrError> {
        if !r_mt_bohr.is_finite() || r_mt_bohr <= 0.0 {
            return Err(KkrError::InvalidInput(format!(
                "r_mt_bohr must be finite and > 0, got {r_mt_bohr}"
            )));
        }
        if !depth_ha.is_finite() {
            return Err(KkrError::NonFinite("depth_ha must be finite".into()));
        }
        if n_grid < 3 {
            return Err(KkrError::InvalidInput("n_grid must be >= 3".into()));
        }
        let step = r_mt_bohr / (n_grid - 1) as f64;
        let r_bohr: Vec<f64> = (0..n_grid)
            .map(|i| {
                if i + 1 == n_grid {
                    r_mt_bohr
                } else {
                    i as f64 * step
                }
            })
            .collect();
        let v_ha = vec![-depth_ha; n_grid];
        Self::new(r_bohr, v_ha, lmax)
    }

    /// Muffin-tin radius `r_mt = r_bohr[last]` in Bohr.
    #[inline]
    pub fn r_mt_bohr(&self) -> f64 {
        *self.r_bohr.last().expect("validated len >= 3")
    }

    #[inline]
    pub fn r_bohr(&self) -> &[f64] {
        &self.r_bohr
    }

    #[inline]
    pub fn v_ha(&self) -> &[f64] {
        &self.v_ha
    }

    /// Solve the single-site radial Schrödinger equation for channel `l` at complex energy `z`.
    ///
    /// Integrates the singularity-free log-radius form for `y_l(x) = r^{-(l+1)} u_l(r) = r^{-l} R_l(r)`
    /// (`x = ln r`):
    ///
    /// ```text
    /// y''_l(x) + (2 l + 1) y'_l(x) = 2 r^2 (V(r) - z) y_l(x)
    /// ```
    ///
    /// with 4th-order Runge-Kutta (RK4) and Frobenius initialization near `r = 0`,
    /// matching `R_l(r_mt)` and `R'_l(r_mt)` to free spherical waves `j_l(kappa r_mt)`
    /// and `h_l^(+)(kappa r_mt)`.
    pub fn solve_channel(
        &self,
        l: usize,
        z: ComplexEnergy,
    ) -> Result<RadialScatteringChannel, KkrError> {
        if l > self.lmax {
            return Err(KkrError::InvalidInput(format!(
                "requested l={l} exceeds potential lmax={}",
                self.lmax
            )));
        }
        let kappa = z.kappa_bohr_inv();
        let r_mt = self.r_mt_bohr();
        let kr = kappa * r_mt;
        let (j_all, dj_all) = spherical_bessel_j_and_deriv(l, kr)?;
        let (h_all, dh_all) = spherical_hankel_plus_and_deriv(l, kr)?;

        let (y_mt, dy_dx_mt) = self.integrate_reduced_radial(l, z.z_ha)?;

        // Normalize R_l(r) = kappa^l / (2l+1)!! * r^l * y_l(ln r) so that R_l(r) -> j_l(kappa r)
        // as r -> 0 when V = 0; this makes the Jost function alpha_l(z) == 1 identically for V = 0.
        let mut double_fact = 1.0_f64;
        for k in 0..=l {
            double_fact *= (2 * k + 1) as f64;
        }
        let pref = kappa.powu(l as u32) * r_mt.powi(l as i32) / double_fact;
        let r_val = pref * y_mt;
        let dr_val = pref * (Complex64::new(l as f64, 0.0) * y_mt + dy_dx_mt) / r_mt;

        let jl = j_all[l];
        let djl_dr = kappa * dj_all[l];
        let hl = h_all[l];
        let dhl_dr = kappa * dh_all[l];

        // Cross-product matching avoids division by zero at radial nodes R_l(r_mt) = 0.
        let num = djl_dr * r_val - jl * dr_val;
        let den = dhl_dr * r_val - hl * dr_val;
        if den.norm() == 0.0 {
            return Err(KkrError::SingularMatrix(format!(
                "vanishing Hankel matching denominator at l={l}"
            )));
        }

        // t_l(z) = -i / (2 kappa) * (j'_l R_l - j_l R'_l) / (h'^(+)_l R_l - h^(+)_l R'_l)
        let neg_i = Complex64::new(0.0, -1.0);
        let t_l = (neg_i / (2.0 * kappa)) * (num / den);

        // Single-site Jost function: alpha_l(z) = -i kappa r_mt^2 * (h'^(+)_l R_l - h^(+)_l R'_l)
        // Check for V = 0 (R_l = j_l): -i kappa r_mt^2 * (i / (kappa r_mt^2)) = +1.
        let jost_alpha = neg_i * kappa * (r_mt * r_mt) * den;

        let log_deriv_bohr_inv = if r_val.norm() > 1e-300 {
            dr_val / r_val
        } else {
            Complex64::new(f64::INFINITY, 0.0)
        };

        if !t_l.re.is_finite()
            || !t_l.im.is_finite()
            || !jost_alpha.re.is_finite()
            || !jost_alpha.im.is_finite()
        {
            return Err(KkrError::NonFinite(format!(
                "non-finite scattering amplitude at l={l}"
            )));
        }

        Ok(RadialScatteringChannel {
            l,
            log_deriv_bohr_inv,
            t_l,
            jost_alpha,
        })
    }

    /// Compute `t_l(z)` for all `l = 0..=lmax`.
    pub fn t_l_channels(&self, z: ComplexEnergy) -> Result<Vec<Complex64>, KkrError> {
        let mut out = Vec::with_capacity(self.lmax + 1);
        for l in 0..=self.lmax {
            out.push(self.solve_channel(l, z)?.t_l);
        }
        Ok(out)
    }

    /// Compute the single-site Jost functions `alpha_l(z)` for all `l = 0..=lmax`.
    pub fn jost_alpha_channels(&self, z: ComplexEnergy) -> Result<Vec<Complex64>, KkrError> {
        let mut out = Vec::with_capacity(self.lmax + 1);
        for l in 0..=self.lmax {
            out.push(self.solve_channel(l, z)?.jost_alpha);
        }
        Ok(out)
    }

    /// Solve the radial Schrödinger equation for channel `l` at complex energy `z` and
    /// compute the exact on-site sphere radial Green's function integrals over `[0, r_mt]`:
    ///
    /// - `single_site_integral = -2 i kappa * int_0^{r_mt} R_l^scatt(r; z) H_l^scatt(r; z) r^2 dr`
    /// - `regular_integral = int_0^{r_mt} [R_l^scatt(r; z)]^2 r^2 dr`
    ///
    /// Uses outward RK4 integration for `y_l(x) = r^{-l} R_l(r)`, damped inward RK4 integration
    /// in `t = -ln r` for `w_l(t) = r^{l+1} H_l^scatt(r)` (strictly stable as `r -> 0`), and
    /// 4th-order cubic Hermite quadrature in `x = ln r` with analytic origin tail.
    pub fn solve_channel_with_integrals(
        &self,
        l: usize,
        z: ComplexEnergy,
    ) -> Result<RadialScatteringIntegrals, KkrError> {
        let (integrals, _) = self.solve_channel_radial_core(l, z, false)?;
        Ok(integrals)
    }

    /// Solve the radial Schrödinger equation for channel `l` at complex energy `z`,
    /// returning both the on-site sphere integrals and the radial scattering wavefunctions
    /// `R_l^scatt(r; z)` and `H_l^scatt(r; z)` on `self.r_bohr()`.
    pub fn solve_channel_with_profile(
        &self,
        l: usize,
        z: ComplexEnergy,
    ) -> Result<RadialScatteringProfile, KkrError> {
        let (integrals, profile_vecs) = self.solve_channel_radial_core(l, z, true)?;
        let (regular_r, irregular_h, r_times_regular_irregular) =
            profile_vecs.expect("profile requested");
        Ok(RadialScatteringProfile {
            integrals,
            regular_r,
            irregular_h,
            r_times_regular_irregular,
        })
    }

    #[allow(clippy::type_complexity)]
    fn solve_channel_radial_core(
        &self,
        l: usize,
        z: ComplexEnergy,
        want_profile: bool,
    ) -> Result<
        (
            RadialScatteringIntegrals,
            Option<(Vec<Complex64>, Vec<Complex64>, Vec<Complex64>)>,
        ),
        KkrError,
    > {
        if l > self.lmax {
            return Err(KkrError::InvalidInput(format!(
                "requested l={l} exceeds potential lmax={}",
                self.lmax
            )));
        }
        let n = self.r_bohr.len();
        let two_l_plus_1 = (2 * l + 1) as f64;
        let kappa = z.kappa_bohr_inv();
        let r_mt = self.r_mt_bohr();
        let kr = kappa * r_mt;
        let (j_all, dj_all) = spherical_bessel_j_and_deriv(l, kr)?;
        let (h_all, dh_all) = spherical_hankel_plus_and_deriv(l, kr)?;

        let (start_idx, y_nodes, yp_nodes) = self.integrate_reduced_radial_nodes(l, z.z_ha)?;
        let y_mt = y_nodes[n - 1];
        let dy_dx_mt = yp_nodes[n - 1];

        let mut double_fact = 1.0_f64;
        for k in 0..=l {
            double_fact *= (2 * k + 1) as f64;
        }
        let pref = kappa.powu(l as u32) * r_mt.powi(l as i32) / double_fact;
        let r_val = pref * y_mt;
        let dr_val = pref * (Complex64::new(l as f64, 0.0) * y_mt + dy_dx_mt) / r_mt;

        let jl = j_all[l];
        let djl_dr = kappa * dj_all[l];
        let hl = h_all[l];
        let dhl_dr = kappa * dh_all[l];

        let num = djl_dr * r_val - jl * dr_val;
        let den = dhl_dr * r_val - hl * dr_val;
        if den.norm() == 0.0 {
            return Err(KkrError::SingularMatrix(format!(
                "vanishing Hankel matching denominator at l={l}"
            )));
        }
        let neg_i = Complex64::new(0.0, -1.0);
        let t_l = (neg_i / (2.0 * kappa)) * (num / den);
        let jost_alpha = neg_i * kappa * (r_mt * r_mt) * den;
        let log_deriv_bohr_inv = if r_val.norm() > 1e-300 {
            dr_val / r_val
        } else {
            Complex64::new(f64::INFINITY, 0.0)
        };

        // Inward RK4 integration for w_l(t) = r^{l+1} H_l^scatt(r) in t = -ln(r):
        // w''(t) + (2l+1) w'(t) = 2 r^2 (V(r) - z) w(t) (damped inward, strictly stable as r -> 0).
        let mut w_nodes = vec![Complex64::new(0.0, 0.0); n];
        let mut dw_dx_nodes = vec![Complex64::new(0.0, 0.0); n];
        let r_pow_lp1 = r_mt.powi((l + 1) as i32);
        let mut w = hl * r_pow_lp1;
        let dw_dx_mt = (Complex64::new((l + 1) as f64, 0.0) * hl
            + Complex64::new(r_mt, 0.0) * dhl_dr)
            * r_pow_lp1;
        let mut wt = -dw_dx_mt;
        w_nodes[n - 1] = w;
        dw_dx_nodes[n - 1] = dw_dx_mt;

        for i in (start_idx..(n - 1)).rev() {
            let r_a = self.r_bohr[i];
            let r_b = self.r_bohr[i + 1];
            let x_a = r_a.ln();
            let x_b = r_b.ln();
            let dt_total = x_b - x_a;

            let v_mag = self.v_ha[i].abs().max(self.v_ha[i + 1].abs());
            let omega_pot = (2.0 * r_b * r_b * (v_mag + z.z_ha.norm())).sqrt();
            let omega = two_l_plus_1.max(2.0).max(omega_pot);
            let n_sub = ((omega * dt_total) / 0.004).ceil().max(1.0) as usize;
            let h = dt_total / (n_sub as f64);

            for sub in 0..n_sub {
                let x0 = x_b - (sub as f64) * h;
                let xm = x0 - 0.5 * h;
                let x1 = if sub + 1 == n_sub { x_a } else { x0 - h };

                let r0 = x0.exp();
                let rm = xm.exp();
                let r1 = x1.exp();

                let q0 = 2.0 * r0 * r0 * (Complex64::new(self.interp_v(i, r0), 0.0) - z.z_ha);
                let qm = 2.0 * rm * rm * (Complex64::new(self.interp_v(i, rm), 0.0) - z.z_ha);
                let q1 = 2.0 * r1 * r1 * (Complex64::new(self.interp_v(i, r1), 0.0) - z.z_ha);

                let k1_w = wt;
                let k1_p = q0 * w - two_l_plus_1 * wt;

                let w2 = w + 0.5 * h * k1_w;
                let p2 = wt + 0.5 * h * k1_p;
                let k2_w = p2;
                let k2_p = qm * w2 - two_l_plus_1 * p2;

                let w3 = w + 0.5 * h * k2_w;
                let p3 = wt + 0.5 * h * k2_p;
                let k3_w = p3;
                let k3_p = qm * w3 - two_l_plus_1 * p3;

                let w4 = w + h * k3_w;
                let p4 = wt + h * k3_p;
                let k4_w = p4;
                let k4_p = q1 * w4 - two_l_plus_1 * p4;

                w += (h / 6.0) * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w);
                wt += (h / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p);
            }
            w_nodes[i] = w;
            dw_dx_nodes[i] = -wt;
        }

        // Analytic origin tail over [0, r_start] (exact for linear y*w and y^2 near r = 0).
        let r_start = self.r_bohr[start_idx];
        let p_reg = (2 * l + 3) as f64;
        let f_start = y_nodes[start_idx] * w_nodes[start_idx];
        let rfp_start =
            yp_nodes[start_idx] * w_nodes[start_idx] + y_nodes[start_idx] * dw_dx_nodes[start_idx];
        let mut int_yw = (r_start * r_start) * (0.5 * f_start - (1.0 / 6.0) * rfp_start);

        let h_start = y_nodes[start_idx] * y_nodes[start_idx];
        let rhp_start = 2.0 * y_nodes[start_idx] * yp_nodes[start_idx];
        let mut int_yy = r_start.powi((2 * l + 3) as i32)
            * (h_start / p_reg - rhp_start / (p_reg * (p_reg + 1.0)));

        // 4th-order cubic Hermite quadrature in r over [r_{start_idx}, r_{n-1}]
        // (accurate to O(dr^4) on both uniform meshes near r = 0 and exponential meshes).
        let p_reg_r = (2 * l + 2) as f64;
        for i in start_idx..(n - 1) {
            let r_a = self.r_bohr[i];
            let r_b = self.r_bohr[i + 1];
            let dr = r_b - r_a;
            let dr2_over_12 = (dr * dr) / 12.0;

            let g_ss_a = r_a * y_nodes[i] * w_nodes[i];
            let g_ss_b = r_b * y_nodes[i + 1] * w_nodes[i + 1];
            let gp_ss_a =
                y_nodes[i] * w_nodes[i] + yp_nodes[i] * w_nodes[i] + y_nodes[i] * dw_dx_nodes[i];
            let gp_ss_b = y_nodes[i + 1] * w_nodes[i + 1]
                + yp_nodes[i + 1] * w_nodes[i + 1]
                + y_nodes[i + 1] * dw_dx_nodes[i + 1];
            int_yw += 0.5 * dr * (g_ss_a + g_ss_b) + dr2_over_12 * (gp_ss_a - gp_ss_b);

            let r_a_pm1 = r_a.powi((2 * l + 1) as i32);
            let r_b_pm1 = r_b.powi((2 * l + 1) as i32);
            let y_a2 = y_nodes[i] * y_nodes[i];
            let y_b2 = y_nodes[i + 1] * y_nodes[i + 1];
            let g_reg_a = (r_a_pm1 * r_a) * y_a2;
            let g_reg_b = (r_b_pm1 * r_b) * y_b2;
            let gp_reg_a = r_a_pm1 * (p_reg_r * y_a2 + 2.0 * y_nodes[i] * yp_nodes[i]);
            let gp_reg_b = r_b_pm1 * (p_reg_r * y_b2 + 2.0 * y_nodes[i + 1] * yp_nodes[i + 1]);
            int_yy += 0.5 * dr * (g_reg_a + g_reg_b) + dr2_over_12 * (gp_reg_a - gp_reg_b);
        }

        let reg_scale = kappa.powu(l as u32) / (double_fact * jost_alpha);
        let single_site_integral = Complex64::new(0.0, -2.0) * kappa * reg_scale * int_yw;
        let regular_integral = reg_scale * reg_scale * int_yy;

        if !t_l.re.is_finite()
            || !t_l.im.is_finite()
            || !jost_alpha.re.is_finite()
            || !jost_alpha.im.is_finite()
            || !single_site_integral.re.is_finite()
            || !single_site_integral.im.is_finite()
            || !regular_integral.re.is_finite()
            || !regular_integral.im.is_finite()
        {
            return Err(KkrError::NonFinite(format!(
                "non-finite radial scattering integral at l={l}"
            )));
        }

        let integrals = RadialScatteringIntegrals {
            channel: RadialScatteringChannel {
                l,
                log_deriv_bohr_inv,
                t_l,
                jost_alpha,
            },
            single_site_integral,
            regular_integral,
        };

        if !want_profile {
            return Ok((integrals, None));
        }

        let mut regular_r = vec![Complex64::new(0.0, 0.0); n];
        let mut irregular_h = vec![Complex64::new(0.0, 0.0); n];
        let mut r_times_reg_irreg = vec![Complex64::new(0.0, 0.0); n];

        if start_idx == 1 {
            // Exact origin node r_0 == 0.0: R_0(0) = reg_scale, R_{l>0}(0) = 0.
            if l == 0 {
                regular_r[0] = reg_scale;
            }
            // Linear r -> 0 limit of w_l(r) = w_l(r_1) - r_1 * dw_l/dr(r_1).
            let w0_lim = w_nodes[1] - dw_dx_nodes[1];
            r_times_reg_irreg[0] = reg_scale * w0_lim;
        }

        for i in start_idx..n {
            let r = self.r_bohr[i];
            let r_pow_l = r.powi(l as i32);
            let reg_val = reg_scale * r_pow_l * y_nodes[i];
            let irreg_val = w_nodes[i] / (r_pow_l * r);
            let prod_val = reg_scale * y_nodes[i] * w_nodes[i];
            if !reg_val.re.is_finite()
                || !reg_val.im.is_finite()
                || !irreg_val.re.is_finite()
                || !irreg_val.im.is_finite()
                || !prod_val.re.is_finite()
                || !prod_val.im.is_finite()
            {
                return Err(KkrError::NonFinite(format!(
                    "non-finite radial scattering profile at l={l}, i={i}"
                )));
            }
            regular_r[i] = reg_val;
            irregular_h[i] = irreg_val;
            r_times_reg_irreg[i] = prod_val;
        }

        Ok((integrals, Some((regular_r, irregular_h, r_times_reg_irreg))))
    }

    fn integrate_reduced_radial_nodes(
        &self,
        l: usize,
        z: Complex64,
    ) -> Result<(usize, Vec<Complex64>, Vec<Complex64>), KkrError> {
        let n = self.r_bohr.len();
        let two_l_plus_1 = (2 * l + 1) as f64;
        let mut y_nodes = vec![Complex64::new(0.0, 0.0); n];
        let mut yp_nodes = vec![Complex64::new(0.0, 0.0); n];

        let (start_idx, mut y, mut yp) = if self.r_bohr[0] == 0.0 {
            let r1 = self.r_bohr[1];
            let v0 = self.v_ha[0];
            let dv0 = (self.v_ha[1] - v0) / r1;
            let shift = Complex64::new(v0, 0.0) - z;
            let c2 = shift / ((2 * l + 3) as f64);
            let c3 = Complex64::new(dv0 / (3.0 * (l + 2) as f64), 0.0);
            let c4 = shift * c2 / (2.0 * (2 * l + 5) as f64);
            let c6 = shift * c4 / (3.0 * (2 * l + 7) as f64);
            let r1_2 = r1 * r1;
            let r1_3 = r1_2 * r1;
            let r1_4 = r1_2 * r1_2;
            let r1_6 = r1_4 * r1_2;
            let y0 = Complex64::new(1.0, 0.0) + c2 * r1_2 + c3 * r1_3 + c4 * r1_4 + c6 * r1_6;
            let yp0 = 2.0 * c2 * r1_2 + 3.0 * c3 * r1_3 + 4.0 * c4 * r1_4 + 6.0 * c6 * r1_6;
            (1usize, y0, yp0)
        } else {
            let r0 = self.r_bohr[0];
            let r1 = self.r_bohr[1];
            let v0 = self.v_ha[0];
            let v1 = self.v_ha[1];
            let a0 = (r1 * v1 - r0 * v0) / (r1 - r0);
            let z_nuc = -r0 * (v0 - a0);
            let shift = Complex64::new(a0, 0.0) - z;
            let c1 = Complex64::new(-z_nuc / (l + 1) as f64, 0.0);
            let c2 = (Complex64::new(-z_nuc, 0.0) * c1 + shift) / ((2 * l + 3) as f64);
            let c3 = (Complex64::new(-z_nuc, 0.0) * c2 + shift * c1) / (3.0 * (l + 2) as f64);
            let c4 = (Complex64::new(-z_nuc, 0.0) * c3 + shift * c2) / (2.0 * (2 * l + 5) as f64);
            let r0_2 = r0 * r0;
            let r0_3 = r0_2 * r0;
            let r0_4 = r0_2 * r0_2;
            let y0 = Complex64::new(1.0, 0.0) + c1 * r0 + c2 * r0_2 + c3 * r0_3 + c4 * r0_4;
            let yp0 = c1 * r0 + 2.0 * c2 * r0_2 + 3.0 * c3 * r0_3 + 4.0 * c4 * r0_4;
            (0usize, y0, yp0)
        };
        y_nodes[start_idx] = y;
        yp_nodes[start_idx] = yp;

        for i in start_idx..(n - 1) {
            let r_a = self.r_bohr[i];
            let r_b = self.r_bohr[i + 1];
            let x_a = r_a.ln();
            let x_b = r_b.ln();
            let dx_total = x_b - x_a;

            let v_mag = self.v_ha[i].abs().max(self.v_ha[i + 1].abs());
            let omega_pot = (2.0 * r_b * r_b * (v_mag + z.norm())).sqrt();
            let omega = two_l_plus_1.max(2.0).max(omega_pot);
            let n_sub = ((omega * dx_total) / 0.004).ceil().max(1.0) as usize;
            let h = dx_total / (n_sub as f64);

            for sub in 0..n_sub {
                let x0 = x_a + (sub as f64) * h;
                let xm = x0 + 0.5 * h;
                let x1 = if sub + 1 == n_sub { x_b } else { x0 + h };

                let r0 = x0.exp();
                let rm = xm.exp();
                let r1 = x1.exp();

                let q0 = 2.0 * r0 * r0 * (Complex64::new(self.interp_v(i, r0), 0.0) - z);
                let qm = 2.0 * rm * rm * (Complex64::new(self.interp_v(i, rm), 0.0) - z);
                let q1 = 2.0 * r1 * r1 * (Complex64::new(self.interp_v(i, r1), 0.0) - z);

                let k1_y = yp;
                let k1_p = q0 * y - two_l_plus_1 * yp;

                let y2 = y + 0.5 * h * k1_y;
                let p2 = yp + 0.5 * h * k1_p;
                let k2_y = p2;
                let k2_p = qm * y2 - two_l_plus_1 * p2;

                let y3 = y + 0.5 * h * k2_y;
                let p3 = yp + 0.5 * h * k2_p;
                let k3_y = p3;
                let k3_p = qm * y3 - two_l_plus_1 * p3;

                let y4 = y + h * k3_y;
                let p4 = yp + h * k3_p;
                let k4_y = p4;
                let k4_p = q1 * y4 - two_l_plus_1 * p4;

                y += (h / 6.0) * (k1_y + 2.0 * k2_y + 2.0 * k3_y + k4_y);
                yp += (h / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p);
            }
            y_nodes[i + 1] = y;
            yp_nodes[i + 1] = yp;
        }

        if !y.re.is_finite() || !y.im.is_finite() || !yp.re.is_finite() || !yp.im.is_finite() {
            return Err(KkrError::NonFinite(
                "radial RK4 integration overflowed".into(),
            ));
        }

        Ok((start_idx, y_nodes, yp_nodes))
    }

    fn integrate_reduced_radial(
        &self,
        l: usize,
        z: Complex64,
    ) -> Result<(Complex64, Complex64), KkrError> {
        let n = self.r_bohr.len();
        let two_l_plus_1 = (2 * l + 1) as f64;

        // Start at r_0 if r_0 > 0, else at r_1 with 4th-order Frobenius series.
        let (start_idx, mut y, mut yp) = if self.r_bohr[0] == 0.0 {
            let r1 = self.r_bohr[1];
            let v0 = self.v_ha[0];
            let dv0 = (self.v_ha[1] - v0) / r1;
            let shift = Complex64::new(v0, 0.0) - z;
            let c2 = shift / ((2 * l + 3) as f64);
            let c3 = Complex64::new(dv0 / (3.0 * (l + 2) as f64), 0.0);
            let c4 = shift * c2 / (2.0 * (2 * l + 5) as f64);
            let c6 = shift * c4 / (3.0 * (2 * l + 7) as f64);
            let r1_2 = r1 * r1;
            let r1_3 = r1_2 * r1;
            let r1_4 = r1_2 * r1_2;
            let r1_6 = r1_4 * r1_2;
            let y0 = Complex64::new(1.0, 0.0) + c2 * r1_2 + c3 * r1_3 + c4 * r1_4 + c6 * r1_6;
            let yp0 = 2.0 * c2 * r1_2 + 3.0 * c3 * r1_3 + 4.0 * c4 * r1_4 + 6.0 * c6 * r1_6;
            (1usize, y0, yp0)
        } else {
            // Two-point fit V(r) ~ -Z/r + a0 handles both bounded and Coulomb potentials.
            let r0 = self.r_bohr[0];
            let r1 = self.r_bohr[1];
            let v0 = self.v_ha[0];
            let v1 = self.v_ha[1];
            let a0 = (r1 * v1 - r0 * v0) / (r1 - r0);
            let z_nuc = -r0 * (v0 - a0);
            let shift = Complex64::new(a0, 0.0) - z;
            let c1 = Complex64::new(-z_nuc / (l + 1) as f64, 0.0);
            let c2 = (Complex64::new(-z_nuc, 0.0) * c1 + shift) / ((2 * l + 3) as f64);
            let c3 = (Complex64::new(-z_nuc, 0.0) * c2 + shift * c1) / (3.0 * (l + 2) as f64);
            let c4 = (Complex64::new(-z_nuc, 0.0) * c3 + shift * c2) / (2.0 * (2 * l + 5) as f64);
            let r0_2 = r0 * r0;
            let r0_3 = r0_2 * r0;
            let r0_4 = r0_2 * r0_2;
            let y0 = Complex64::new(1.0, 0.0) + c1 * r0 + c2 * r0_2 + c3 * r0_3 + c4 * r0_4;
            let yp0 = c1 * r0 + 2.0 * c2 * r0_2 + 3.0 * c3 * r0_3 + 4.0 * c4 * r0_4;
            (0usize, y0, yp0)
        };

        for i in start_idx..(n - 1) {
            let r_a = self.r_bohr[i];
            let r_b = self.r_bohr[i + 1];
            let x_a = r_a.ln();
            let x_b = r_b.ln();
            let dx_total = x_b - x_a;

            let v_mag = self.v_ha[i].abs().max(self.v_ha[i + 1].abs());
            let omega_pot = (2.0 * r_b * r_b * (v_mag + z.norm())).sqrt();
            let omega = two_l_plus_1.max(2.0).max(omega_pot);
            // Keep RK4 step well inside both accuracy (< 1e-13) and stability limits.
            let n_sub = ((omega * dx_total) / 0.004).ceil().max(1.0) as usize;
            let h = dx_total / (n_sub as f64);

            for sub in 0..n_sub {
                let x0 = x_a + (sub as f64) * h;
                let xm = x0 + 0.5 * h;
                let x1 = if sub + 1 == n_sub { x_b } else { x0 + h };

                let r0 = x0.exp();
                let rm = xm.exp();
                let r1 = x1.exp();

                let q0 = 2.0 * r0 * r0 * (Complex64::new(self.interp_v(i, r0), 0.0) - z);
                let qm = 2.0 * rm * rm * (Complex64::new(self.interp_v(i, rm), 0.0) - z);
                let q1 = 2.0 * r1 * r1 * (Complex64::new(self.interp_v(i, r1), 0.0) - z);

                let k1_y = yp;
                let k1_p = q0 * y - two_l_plus_1 * yp;

                let y2 = y + 0.5 * h * k1_y;
                let p2 = yp + 0.5 * h * k1_p;
                let k2_y = p2;
                let k2_p = qm * y2 - two_l_plus_1 * p2;

                let y3 = y + 0.5 * h * k2_y;
                let p3 = yp + 0.5 * h * k2_p;
                let k3_y = p3;
                let k3_p = qm * y3 - two_l_plus_1 * p3;

                let y4 = y + h * k3_y;
                let p4 = yp + h * k3_p;
                let k4_y = p4;
                let k4_p = q1 * y4 - two_l_plus_1 * p4;

                y += (h / 6.0) * (k1_y + 2.0 * k2_y + 2.0 * k3_y + k4_y);
                yp += (h / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p);
            }
        }

        if !y.re.is_finite() || !y.im.is_finite() || !yp.re.is_finite() || !yp.im.is_finite() {
            return Err(KkrError::NonFinite(
                "radial RK4 integration overflowed".into(),
            ));
        }

        Ok((y, yp))
    }

    /// Interpolate `V(r)` on interval `[r_i, r_{i+1}]` using 4-point Lagrange interpolation
    /// of `r * V(r)` (exact for constant potentials and `-Z/r + a0 + a1 r + a2 r^2`).
    fn interp_v(&self, seg_idx: usize, r: f64) -> f64 {
        let n = self.r_bohr.len();
        if n < 4 {
            let r0 = self.r_bohr[seg_idx];
            let r1 = self.r_bohr[seg_idx + 1];
            let t = (r - r0) / (r1 - r0);
            return self.v_ha[seg_idx] * (1.0 - t) + self.v_ha[seg_idx + 1] * t;
        }
        let i0 = seg_idx.saturating_sub(1).min(n - 4);
        let rs = [
            self.r_bohr[i0],
            self.r_bohr[i0 + 1],
            self.r_bohr[i0 + 2],
            self.r_bohr[i0 + 3],
        ];
        let fs = [
            rs[0] * self.v_ha[i0],
            rs[1] * self.v_ha[i0 + 1],
            rs[2] * self.v_ha[i0 + 2],
            rs[3] * self.v_ha[i0 + 3],
        ];
        let mut rv = 0.0;
        for a in 0..4 {
            let mut basis = 1.0;
            for b in 0..4 {
                if a != b {
                    basis *= (r - rs[b]) / (rs[a] - rs[b]);
                }
            }
            rv += fs[a] * basis;
        }
        rv / r
    }
}

impl SingleSiteScatterer for SphericalMuffinTinPotential {
    fn lmax(&self) -> usize {
        self.lmax
    }

    fn t_matrix(&self, z: ComplexEnergy) -> Result<SiteTMatrix, KkrError> {
        let t_l = self.t_l_channels(z)?;
        SiteTMatrix::from_spherical_l(&t_l)
    }
}

/// External energy unit at the Pathway A common-potential I/O boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PotentialEnergyUnit {
    /// Hartree atomic units (`1 Ha`, kinetic `-1/2 nabla^2`, nuclear `-Z/r`).
    Hartree,
    /// Rydberg atomic units (`1 Ry = 0.5 Ha`, kinetic `-nabla^2`, nuclear `-2Z/r`).
    Rydberg,
}

/// Frozen header metadata for a Pathway A common fixed spherical muffin-tin potential.
///
/// All quantities are stored internally in Hartree atomic units (Bohr, Hartree).
/// The interstitial muffin-tin zero `v_mtz_ha` and optional pre-declared Fermi energy
/// `e_fermi_pot_ha` are anchored strictly from the fixed potential header and are
/// never shifted post-hoc.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CommonPotentialMetadata {
    /// Nuclear charge `Z >= 0` (`Z = 0.0` for empty-lattice or constant potentials).
    pub z_atom: f64,
    /// Muffin-tin or ASA sphere radius in Bohr (validated against `r_bohr.last()`).
    pub r_mt_bohr: f64,
    /// Pre-declared interstitial muffin-tin energy zero `V_MTZ` in Hartree.
    pub v_mtz_ha: f64,
    /// Optional pre-declared Fermi energy `E_F^{pot}` in Hartree (absolute energy scale).
    pub e_fermi_pot_ha: Option<f64>,
    /// Maximum angular momentum `lmax` for single-site radial scattering solves.
    pub lmax: usize,
}

impl CommonPotentialMetadata {
    /// Construct validated Hartree-unit metadata for a Pathway A common potential.
    pub fn new(
        z_atom: f64,
        r_mt_bohr: f64,
        v_mtz_ha: f64,
        e_fermi_pot_ha: Option<f64>,
        lmax: usize,
    ) -> Result<Self, KkrError> {
        if lmax > MAX_SCATTERING_LMAX {
            return Err(KkrError::InvalidInput(format!(
                "lmax={lmax} exceeds MAX_SCATTERING_LMAX={MAX_SCATTERING_LMAX}"
            )));
        }
        if !z_atom.is_finite() || z_atom < 0.0 {
            return Err(KkrError::InvalidInput(format!(
                "z_atom must be finite and >= 0, got {z_atom}"
            )));
        }
        if !r_mt_bohr.is_finite() || r_mt_bohr <= 0.0 {
            return Err(KkrError::InvalidInput(format!(
                "r_mt_bohr must be finite and > 0, got {r_mt_bohr}"
            )));
        }
        if !v_mtz_ha.is_finite() {
            return Err(KkrError::NonFinite("v_mtz_ha must be finite".into()));
        }
        if let Some(ef) = e_fermi_pot_ha
            && !ef.is_finite()
        {
            return Err(KkrError::NonFinite("e_fermi_pot_ha must be finite".into()));
        }
        Ok(Self {
            z_atom,
            r_mt_bohr,
            v_mtz_ha,
            e_fermi_pot_ha,
            lmax,
        })
    }

    /// Construct metadata from Rydberg energy header values (`v_mtz_ry`, `e_fermi_pot_ry`),
    /// applying the exact `1 Ry = 0.5 Ha` I/O boundary conversion.
    pub fn from_ry(
        z_atom: f64,
        r_mt_bohr: f64,
        v_mtz_ry: f64,
        e_fermi_pot_ry: Option<f64>,
        lmax: usize,
    ) -> Result<Self, KkrError> {
        Self::new(
            z_atom,
            r_mt_bohr,
            ry_to_ha(v_mtz_ry),
            e_fermi_pot_ry.map(ry_to_ha),
            lmax,
        )
    }
}

/// Pathway A common fixed spherical muffin-tin potential matching the frozen radial-mesh
/// contract (`r_bohr`, `v_total_ha` or Ry-to-Ha boundary conversion, `r_mt_bohr`,
/// `v_mtz_ha`, and nuclear `-Z/r` cusp verification).
///
/// Internally stores `v_rel_ha(r) = v_total_ha(r) - v_mtz_ha` inside
/// [`SphericalMuffinTinPotential`] while preserving the exact pre-declared `v_mtz_ha`
/// so absolute energies `E_abs` map deterministically to `z_rel = (E_abs - v_mtz_ha) + i eta`
/// with zero post-hoc energy shifting.
#[derive(Clone, Debug, PartialEq)]
pub struct CommonMuffinTinPotential {
    metadata: CommonPotentialMetadata,
    potential: SphericalMuffinTinPotential,
    nuclear_cusp_ha_bohr: f64,
}

impl CommonMuffinTinPotential {
    /// Load a validated Pathway A potential from tabulated `(r_bohr, v_total_ha)` in Hartree.
    ///
    /// Verifies strictly increasing finite `r_bohr`, `r_bohr.last() == metadata.r_mt_bohr`
    /// within [`R_MT_MATCH_TOL_BOHR`], and `lim_{r -> 0+} r * v_total_ha(r) == -z_atom`
    /// within [`DEFAULT_NUCLEAR_CUSP_TOL_HA_BOHR`].
    pub fn from_v_ha(
        r_bohr: Vec<f64>,
        v_total_ha: Vec<f64>,
        metadata: CommonPotentialMetadata,
    ) -> Result<Self, KkrError> {
        let metadata = CommonPotentialMetadata::new(
            metadata.z_atom,
            metadata.r_mt_bohr,
            metadata.v_mtz_ha,
            metadata.e_fermi_pot_ha,
            metadata.lmax,
        )?;
        validate_radial_grid_and_rmt(&r_bohr, v_total_ha.len(), metadata.r_mt_bohr)?;
        if v_total_ha.iter().any(|v| !v.is_finite()) {
            return Err(KkrError::NonFinite(
                "v_total_ha contains non-finite value".into(),
            ));
        }
        if metadata.z_atom > 0.0 && r_bohr[0] == 0.0 {
            return Err(KkrError::InvalidInput(
                "tabulated V(r) with Z > 0 cannot include singular r = 0; use r_bohr[0] > 0 or from_r_times_v_ha"
                    .into(),
            ));
        }

        let cusp = if r_bohr[0] == 0.0 {
            0.0
        } else {
            let f0 = r_bohr[0] * v_total_ha[0];
            let f1 = r_bohr[1] * v_total_ha[1];
            (r_bohr[1] * f0 - r_bohr[0] * f1) / (r_bohr[1] - r_bohr[0])
        };
        verify_nuclear_cusp(cusp, metadata.z_atom)?;

        let v_rel_ha: Vec<f64> = v_total_ha.iter().map(|&v| v - metadata.v_mtz_ha).collect();
        let potential = SphericalMuffinTinPotential::new(r_bohr, v_rel_ha, metadata.lmax)?;
        Ok(Self {
            metadata,
            potential,
            nuclear_cusp_ha_bohr: cusp,
        })
    }

    /// Boundary converter: load a Pathway A potential given in Rydberg atomic units
    /// (`v_total_ry`, `v_mtz_ry`, optional `e_fermi_pot_ry`), converting explicitly to
    /// Hartree (`V_Ha = 0.5 * V_Ry`) before verifying the `-Z/r` nuclear cusp.
    pub fn from_v_ry(
        r_bohr: Vec<f64>,
        v_total_ry: Vec<f64>,
        z_atom: f64,
        r_mt_bohr: f64,
        v_mtz_ry: f64,
        e_fermi_pot_ry: Option<f64>,
        lmax: usize,
    ) -> Result<Self, KkrError> {
        let metadata =
            CommonPotentialMetadata::from_ry(z_atom, r_mt_bohr, v_mtz_ry, e_fermi_pot_ry, lmax)?;
        let v_total_ha: Vec<f64> = v_total_ry.iter().map(|&v| v * HA_PER_RY).collect();
        Self::from_v_ha(r_bohr, v_total_ha, metadata)
    }

    /// Load a validated Pathway A potential from tabulated `r * V_total_Ha(r)` in `Ha * Bohr`.
    ///
    /// Supports both `r_bohr[0] > 0` and exponential grids starting at `r_bohr[0] == 0`
    /// (verifying `r_times_v_ha[0] == -z_atom` before converting interior points `r > 0`).
    pub fn from_r_times_v_ha(
        r_bohr: Vec<f64>,
        r_times_v_ha: Vec<f64>,
        metadata: CommonPotentialMetadata,
    ) -> Result<Self, KkrError> {
        let metadata = CommonPotentialMetadata::new(
            metadata.z_atom,
            metadata.r_mt_bohr,
            metadata.v_mtz_ha,
            metadata.e_fermi_pot_ha,
            metadata.lmax,
        )?;
        validate_radial_grid_and_rmt(&r_bohr, r_times_v_ha.len(), metadata.r_mt_bohr)?;
        if r_times_v_ha.iter().any(|v| !v.is_finite()) {
            return Err(KkrError::NonFinite(
                "r_times_v_ha contains non-finite value".into(),
            ));
        }

        if r_bohr[0] > 0.0 {
            let v_total_ha: Vec<f64> = r_bohr
                .iter()
                .zip(r_times_v_ha.iter())
                .map(|(&r, &rv)| rv / r)
                .collect();
            return Self::from_v_ha(r_bohr, v_total_ha, metadata);
        }

        let cusp = r_times_v_ha[0];
        verify_nuclear_cusp(cusp, metadata.z_atom)?;

        if metadata.z_atom > 0.0 {
            if r_bohr.len() < 4 {
                return Err(KkrError::InvalidInput(
                    "r_times_v_ha starting at r = 0 with Z > 0 requires at least 4 grid points"
                        .into(),
                ));
            }
            let r_pos: Vec<f64> = r_bohr[1..].to_vec();
            let v_rel_ha: Vec<f64> = r_pos
                .iter()
                .zip(r_times_v_ha[1..].iter())
                .map(|(&r, &rv)| rv / r - metadata.v_mtz_ha)
                .collect();
            let potential = SphericalMuffinTinPotential::new(r_pos, v_rel_ha, metadata.lmax)?;
            return Ok(Self {
                metadata,
                potential,
                nuclear_cusp_ha_bohr: cusp,
            });
        }

        let v1 = r_times_v_ha[1] / r_bohr[1];
        let v2 = r_times_v_ha[2] / r_bohr[2];
        let v0 = v1 - r_bohr[1] * (v2 - v1) / (r_bohr[2] - r_bohr[1]);
        let mut v_rel_ha = Vec::with_capacity(r_bohr.len());
        v_rel_ha.push(v0 - metadata.v_mtz_ha);
        for (&r, &rv) in r_bohr[1..].iter().zip(r_times_v_ha[1..].iter()) {
            v_rel_ha.push(rv / r - metadata.v_mtz_ha);
        }
        let potential = SphericalMuffinTinPotential::new(r_bohr, v_rel_ha, metadata.lmax)?;
        Ok(Self {
            metadata,
            potential,
            nuclear_cusp_ha_bohr: cusp,
        })
    }

    /// Boundary converter: load a Pathway A potential from `r * V_total_Ry(r)` in `Ry * Bohr`.
    pub fn from_r_times_v_ry(
        r_bohr: Vec<f64>,
        r_times_v_ry: Vec<f64>,
        z_atom: f64,
        r_mt_bohr: f64,
        v_mtz_ry: f64,
        e_fermi_pot_ry: Option<f64>,
        lmax: usize,
    ) -> Result<Self, KkrError> {
        let metadata =
            CommonPotentialMetadata::from_ry(z_atom, r_mt_bohr, v_mtz_ry, e_fermi_pot_ry, lmax)?;
        let r_times_v_ha: Vec<f64> = r_times_v_ry.iter().map(|&rv| rv * HA_PER_RY).collect();
        Self::from_r_times_v_ha(r_bohr, r_times_v_ha, metadata)
    }

    /// Parse a clean-room Pathway A common fixed potential CSV exchange table.
    ///
    /// Expected header comments (`# key=value`):
    /// - `# unit=hartree` or `# unit=rydberg` (required; never guessed)
    /// - `# z_atom=<Z>` (required)
    /// - `# r_mt_bohr=<R>` (or `# r_sphere_bohr=<R>`, required)
    /// - `# v_mtz_ha=<V>` (for `hartree`) or `# v_mtz_ry=<V>` (for `rydberg`, required)
    /// - `# e_fermi_pot_ha=<Ef>` / `# e_fermi_pot_ry=<Ef>` (optional)
    ///
    /// Supported column headers (must match `# unit=...`):
    /// - Hartree: `r_bohr,v_total_ha`, `r_bohr,v_ha`, `r_bohr,v_total_ha,r_times_v_ha`, or `r_bohr,r_times_v_ha`
    /// - Rydberg: `r_bohr,v_total_ry`, `r_bohr,v_ry`, `r_bohr,v_total_ry,r_times_v_ry`, or `r_bohr,r_times_v_ry`
    pub fn from_csv_str(csv: &str, lmax: usize) -> Result<Self, KkrError> {
        let mut unit: Option<PotentialEnergyUnit> = None;
        let mut z_atom: Option<f64> = None;
        let mut r_mt_bohr: Option<f64> = None;
        let mut v_mtz_ha: Option<f64> = None;
        let mut v_mtz_ry: Option<f64> = None;
        let mut e_fermi_ha: Option<f64> = None;
        let mut e_fermi_ry: Option<f64> = None;

        #[derive(Clone, Copy)]
        enum CsvColumns {
            VOnly,
            VAndRTimesV,
            RTimesVOnly,
            /// Clean-room 5-column Pathway A exchange table:
            /// `index,r_bohr,v_scr_ry,r_times_v_ha,v_total_ha` (row 0 may have `r=0` and empty `v_total_ha`).
            ExchangeBundle5Col,
        }

        let mut columns: Option<CsvColumns> = None;
        let mut r_bohr = Vec::new();
        let mut v_col = Vec::new();
        let mut rv_col = Vec::new();
        let mut v_scr_ry_col = Vec::new();

        for (line_idx, raw_line) in csv.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(comment) = line.strip_prefix('#') {
                if let Some((k_raw, v_raw)) = comment.split_once('=') {
                    let key = k_raw.trim().to_ascii_lowercase();
                    let val = v_raw.trim();
                    match key.as_str() {
                        "unit" => {
                            unit = Some(match val.to_ascii_lowercase().as_str() {
                                "hartree" | "ha" => PotentialEnergyUnit::Hartree,
                                "rydberg" | "ry" => PotentialEnergyUnit::Rydberg,
                                other => {
                                    return Err(KkrError::InvalidInput(format!(
                                        "unknown potential unit '{other}' on line {}",
                                        line_idx + 1
                                    )));
                                }
                            });
                        }
                        "z_atom" => z_atom = Some(parse_finite_f64(val, "z_atom", line_idx + 1)?),
                        "r_mt_bohr" | "r_sphere_bohr" => {
                            r_mt_bohr = Some(parse_finite_f64(val, &key, line_idx + 1)?);
                        }
                        "v_mtz_ha" => {
                            v_mtz_ha = Some(parse_finite_f64(val, "v_mtz_ha", line_idx + 1)?);
                        }
                        "v_mtz_ry" => {
                            v_mtz_ry = Some(parse_finite_f64(val, "v_mtz_ry", line_idx + 1)?);
                        }
                        "e_fermi_pot_ha" => {
                            e_fermi_ha =
                                Some(parse_finite_f64(val, "e_fermi_pot_ha", line_idx + 1)?);
                        }
                        "e_fermi_pot_ry" => {
                            e_fermi_ry =
                                Some(parse_finite_f64(val, "e_fermi_pot_ry", line_idx + 1)?);
                        }
                        _ => {}
                    }
                }
                continue;
            }

            if columns.is_none() {
                let cols: Vec<String> = line
                    .split(',')
                    .map(|c| c.trim().to_ascii_lowercase())
                    .collect();
                let col_refs: Vec<&str> = cols.iter().map(String::as_str).collect();
                if col_refs.as_slice()
                    == ["index", "r_bohr", "v_scr_ry", "r_times_v_ha", "v_total_ha"]
                {
                    if matches!(unit, Some(PotentialEnergyUnit::Rydberg)) {
                        return Err(KkrError::InvalidInput(
                            "5-column exchange CSV uses Hartree r_times_v_ha/v_total_ha; conflicts with unit=rydberg"
                                .into(),
                        ));
                    }
                    unit = Some(PotentialEnergyUnit::Hartree);
                    columns = Some(CsvColumns::ExchangeBundle5Col);
                    continue;
                }
                let u = unit.ok_or_else(|| {
                    KkrError::InvalidInput(
                        "missing '# unit=hartree|rydberg' header before CSV columns".into(),
                    )
                })?;
                columns = Some(match (u, col_refs.as_slice()) {
                    (PotentialEnergyUnit::Hartree, ["r_bohr", "v_total_ha" | "v_ha"])
                    | (PotentialEnergyUnit::Rydberg, ["r_bohr", "v_total_ry" | "v_ry"]) => {
                        CsvColumns::VOnly
                    }
                    (
                        PotentialEnergyUnit::Hartree,
                        ["r_bohr", "v_total_ha" | "v_ha", "r_times_v_ha"],
                    )
                    | (
                        PotentialEnergyUnit::Rydberg,
                        ["r_bohr", "v_total_ry" | "v_ry", "r_times_v_ry"],
                    ) => CsvColumns::VAndRTimesV,
                    (PotentialEnergyUnit::Hartree, ["r_bohr", "r_times_v_ha"])
                    | (PotentialEnergyUnit::Rydberg, ["r_bohr", "r_times_v_ry"]) => {
                        CsvColumns::RTimesVOnly
                    }
                    _ => {
                        return Err(KkrError::InvalidInput(format!(
                            "unsupported or unit-mismatched CSV header '{line}' for unit {u:?}"
                        )));
                    }
                });
                continue;
            }

            let fields: Vec<&str> = line.split(',').map(str::trim).collect();
            match columns.unwrap() {
                CsvColumns::VOnly => {
                    if fields.len() != 2 {
                        return Err(KkrError::InvalidInput(format!(
                            "expected 2 CSV columns on line {}, got {}",
                            line_idx + 1,
                            fields.len()
                        )));
                    }
                    r_bohr.push(parse_finite_f64(fields[0], "r_bohr", line_idx + 1)?);
                    v_col.push(parse_finite_f64(fields[1], "v_total", line_idx + 1)?);
                }
                CsvColumns::VAndRTimesV => {
                    if fields.len() != 3 {
                        return Err(KkrError::InvalidInput(format!(
                            "expected 3 CSV columns on line {}, got {}",
                            line_idx + 1,
                            fields.len()
                        )));
                    }
                    let r = parse_finite_f64(fields[0], "r_bohr", line_idx + 1)?;
                    let v = parse_finite_f64(fields[1], "v_total", line_idx + 1)?;
                    let rv = parse_finite_f64(fields[2], "r_times_v", line_idx + 1)?;
                    if (r * v - rv).abs() > 1e-8 * (rv.abs() + 1.0) {
                        return Err(KkrError::InvalidInput(format!(
                            "inconsistent r * V(r) = {} vs r_times_v = {} on line {}",
                            r * v,
                            rv,
                            line_idx + 1
                        )));
                    }
                    r_bohr.push(r);
                    v_col.push(v);
                    rv_col.push(rv);
                }
                CsvColumns::RTimesVOnly => {
                    if fields.len() != 2 {
                        return Err(KkrError::InvalidInput(format!(
                            "expected 2 CSV columns on line {}, got {}",
                            line_idx + 1,
                            fields.len()
                        )));
                    }
                    r_bohr.push(parse_finite_f64(fields[0], "r_bohr", line_idx + 1)?);
                    rv_col.push(parse_finite_f64(fields[1], "r_times_v", line_idx + 1)?);
                }
                CsvColumns::ExchangeBundle5Col => {
                    if fields.len() != 5 {
                        return Err(KkrError::InvalidInput(format!(
                            "expected 5 CSV columns on line {}, got {}",
                            line_idx + 1,
                            fields.len()
                        )));
                    }
                    let _row_index = fields[0].parse::<usize>().map_err(|_| {
                        KkrError::InvalidInput(format!(
                            "failed to parse index='{}' on line {}",
                            fields[0],
                            line_idx + 1
                        ))
                    })?;
                    let r = parse_finite_f64(fields[1], "r_bohr", line_idx + 1)?;
                    let v_scr_ry = parse_finite_f64(fields[2], "v_scr_ry", line_idx + 1)?;
                    let rv_ha = parse_finite_f64(fields[3], "r_times_v_ha", line_idx + 1)?;
                    if r > 0.0 {
                        if fields[4].is_empty() {
                            return Err(KkrError::InvalidInput(format!(
                                "missing v_total_ha for r > 0 on line {}",
                                line_idx + 1
                            )));
                        }
                        let v_ha = parse_finite_f64(fields[4], "v_total_ha", line_idx + 1)?;
                        if (r * v_ha - rv_ha).abs() > 1e-7 * (rv_ha.abs() + 1.0) {
                            return Err(KkrError::InvalidInput(format!(
                                "inconsistent r * v_total_ha = {} vs r_times_v_ha = {} on line {}",
                                r * v_ha,
                                rv_ha,
                                line_idx + 1
                            )));
                        }
                    } else if !fields[4].is_empty() {
                        let _ = parse_finite_f64(fields[4], "v_total_ha", line_idx + 1)?;
                    }
                    r_bohr.push(r);
                    v_scr_ry_col.push(v_scr_ry);
                    rv_col.push(rv_ha);
                }
            }
        }

        let cols = columns.ok_or_else(|| {
            KkrError::InvalidInput("missing CSV column header and radial data rows".into())
        })?;
        if matches!(cols, CsvColumns::ExchangeBundle5Col) {
            if r_bohr.len() < 4 {
                return Err(KkrError::InvalidInput(
                    "5-column exchange CSV requires at least 4 radial points".into(),
                ));
            }
            let z_inferred = match z_atom {
                Some(z) => z,
                None => {
                    let raw_z = if r_bohr[0] == 0.0 {
                        -rv_col[0]
                    } else {
                        -((r_bohr[1] * rv_col[0] - r_bohr[0] * rv_col[1]) / (r_bohr[1] - r_bohr[0]))
                    };
                    if !raw_z.is_finite() || raw_z < -1e-6 {
                        return Err(KkrError::InvalidInput(format!(
                            "invalid inferred nuclear charge z_atom={raw_z}"
                        )));
                    }
                    let rounded = raw_z.round().max(0.0);
                    if (raw_z - rounded).abs() <= DEFAULT_NUCLEAR_CUSP_TOL_HA_BOHR {
                        rounded
                    } else {
                        raw_z
                    }
                }
            };
            // Cross-check Ry-to-Ha screening identity on every radial point:
            // r_times_v_ha == 0.5 * r_bohr * v_scr_ry - z_atom.
            for (idx, ((&r, &v_scr_ry), &rv_ha)) in r_bohr
                .iter()
                .zip(v_scr_ry_col.iter())
                .zip(rv_col.iter())
                .enumerate()
            {
                let expected_rv = HA_PER_RY * r * v_scr_ry - z_inferred;
                let err = (rv_ha - expected_rv).abs();
                if err > 1e-6 * (rv_ha.abs() + z_inferred + 1.0) {
                    return Err(KkrError::InvalidInput(format!(
                        "5-column exchange CSV Ry-to-Ha screening check failed at row {idx}: r_times_v_ha={rv_ha:.9} vs 0.5*r*v_scr_ry-Z={expected_rv:.9}"
                    )));
                }
            }
            let r_mt = r_mt_bohr.unwrap_or_else(|| *r_bohr.last().expect("validated len >= 4"));
            let v_mtz = v_mtz_ha.unwrap_or(0.0);
            let meta = CommonPotentialMetadata::new(z_inferred, r_mt, v_mtz, e_fermi_ha, lmax)?;
            return Self::from_r_times_v_ha(r_bohr, rv_col, meta);
        }

        let u = unit.ok_or_else(|| {
            KkrError::InvalidInput("missing '# unit=hartree|rydberg' header".into())
        })?;
        let z_atom =
            z_atom.ok_or_else(|| KkrError::InvalidInput("missing '# z_atom=...' header".into()))?;
        let r_mt_bohr = r_mt_bohr
            .ok_or_else(|| KkrError::InvalidInput("missing '# r_mt_bohr=...' header".into()))?;

        match u {
            PotentialEnergyUnit::Hartree => {
                if v_mtz_ry.is_some() || e_fermi_ry.is_some() {
                    return Err(KkrError::InvalidInput(
                        "unit=hartree conflicts with Rydberg header fields (v_mtz_ry/e_fermi_pot_ry)"
                            .into(),
                    ));
                }
                let v_mtz = v_mtz_ha.ok_or_else(|| {
                    KkrError::InvalidInput("missing '# v_mtz_ha=...' header".into())
                })?;
                let meta =
                    CommonPotentialMetadata::new(z_atom, r_mt_bohr, v_mtz, e_fermi_ha, lmax)?;
                match cols {
                    CsvColumns::VOnly | CsvColumns::VAndRTimesV => {
                        Self::from_v_ha(r_bohr, v_col, meta)
                    }
                    CsvColumns::RTimesVOnly => Self::from_r_times_v_ha(r_bohr, rv_col, meta),
                    CsvColumns::ExchangeBundle5Col => unreachable!(),
                }
            }
            PotentialEnergyUnit::Rydberg => {
                if v_mtz_ha.is_some() || e_fermi_ha.is_some() {
                    return Err(KkrError::InvalidInput(
                        "unit=rydberg conflicts with Hartree header fields (v_mtz_ha/e_fermi_pot_ha)"
                            .into(),
                    ));
                }
                let v_mtz = v_mtz_ry.ok_or_else(|| {
                    KkrError::InvalidInput("missing '# v_mtz_ry=...' header".into())
                })?;
                match cols {
                    CsvColumns::VOnly | CsvColumns::VAndRTimesV => {
                        Self::from_v_ry(r_bohr, v_col, z_atom, r_mt_bohr, v_mtz, e_fermi_ry, lmax)
                    }
                    CsvColumns::RTimesVOnly => Self::from_r_times_v_ry(
                        r_bohr, rv_col, z_atom, r_mt_bohr, v_mtz, e_fermi_ry, lmax,
                    ),
                    CsvColumns::ExchangeBundle5Col => unreachable!(),
                }
            }
        }
    }

    /// Serialize this Pathway A potential into the clean-room CSV exchange format
    /// in either Hartree or Rydberg energy units (full `f64` round-trip precision).
    pub fn to_csv_string(&self, unit: PotentialEnergyUnit) -> String {
        let mut out = String::new();
        match unit {
            PotentialEnergyUnit::Hartree => {
                let _ = writeln!(out, "# unit=hartree");
                let _ = writeln!(out, "# z_atom={:.17e}", self.metadata.z_atom);
                let _ = writeln!(out, "# r_mt_bohr={:.17e}", self.metadata.r_mt_bohr);
                let _ = writeln!(out, "# v_mtz_ha={:.17e}", self.metadata.v_mtz_ha);
                if let Some(ef) = self.metadata.e_fermi_pot_ha {
                    let _ = writeln!(out, "# e_fermi_pot_ha={ef:.17e}");
                }
                let _ = writeln!(out, "r_bohr,v_total_ha,r_times_v_ha");
                for (&r, &v_rel) in self
                    .potential
                    .r_bohr()
                    .iter()
                    .zip(self.potential.v_ha().iter())
                {
                    let v_tot = v_rel + self.metadata.v_mtz_ha;
                    let _ = writeln!(out, "{r:.17e},{v_tot:.17e},{:.17e}", r * v_tot);
                }
            }
            PotentialEnergyUnit::Rydberg => {
                let _ = writeln!(out, "# unit=rydberg");
                let _ = writeln!(out, "# z_atom={:.17e}", self.metadata.z_atom);
                let _ = writeln!(out, "# r_mt_bohr={:.17e}", self.metadata.r_mt_bohr);
                let _ = writeln!(out, "# v_mtz_ry={:.17e}", ha_to_ry(self.metadata.v_mtz_ha));
                if let Some(ef) = self.metadata.e_fermi_pot_ha {
                    let _ = writeln!(out, "# e_fermi_pot_ry={:.17e}", ha_to_ry(ef));
                }
                let _ = writeln!(out, "r_bohr,v_total_ry,r_times_v_ry");
                for (&r, &v_rel) in self
                    .potential
                    .r_bohr()
                    .iter()
                    .zip(self.potential.v_ha().iter())
                {
                    let v_tot_ry = ha_to_ry(v_rel + self.metadata.v_mtz_ha);
                    let _ = writeln!(out, "{r:.17e},{v_tot_ry:.17e},{:.17e}", r * v_tot_ry);
                }
            }
        }
        out
    }

    #[inline]
    pub fn metadata(&self) -> CommonPotentialMetadata {
        self.metadata
    }

    #[inline]
    pub fn potential(&self) -> &SphericalMuffinTinPotential {
        &self.potential
    }

    #[inline]
    pub fn r_mt_bohr(&self) -> f64 {
        self.metadata.r_mt_bohr
    }

    #[inline]
    pub fn v_mtz_ha(&self) -> f64 {
        self.metadata.v_mtz_ha
    }

    #[inline]
    pub fn z_atom(&self) -> f64 {
        self.metadata.z_atom
    }

    #[inline]
    pub fn e_fermi_pot_ha(&self) -> Option<f64> {
        self.metadata.e_fermi_pot_ha
    }

    /// Measured nuclear Coulomb cusp `lim_{r -> 0+} r * V_total_Ha(r)` in `Ha * Bohr`.
    #[inline]
    pub fn nuclear_cusp_ha_bohr(&self) -> f64 {
        self.nuclear_cusp_ha_bohr
    }

    /// Reconstruct the absolute total potential `V_total_Ha(r) = V_rel_Ha(r) + v_mtz_ha`.
    pub fn v_total_ha(&self) -> Vec<f64> {
        self.potential
            .v_ha()
            .iter()
            .map(|&v| v + self.metadata.v_mtz_ha)
            .collect()
    }

    /// Convert an absolute Hartree energy `(e_abs_ha, eta_ha)` to the canonical internal
    /// [`ComplexEnergy`] relative to the pre-declared header `v_mtz_ha` (never shifted post-hoc).
    pub fn energy_relative_to_mtz_ha(
        &self,
        e_abs_ha: f64,
        eta_ha: f64,
    ) -> Result<ComplexEnergy, KkrError> {
        ComplexEnergy::retarded_ha(e_abs_ha - self.metadata.v_mtz_ha, eta_ha)
    }

    /// Convert an absolute Rydberg energy `(e_abs_ry, eta_ry)` to the canonical internal
    /// [`ComplexEnergy`] in Hartree relative to `v_mtz_ha`.
    pub fn energy_relative_to_mtz_ry(
        &self,
        e_abs_ry: f64,
        eta_ry: f64,
    ) -> Result<ComplexEnergy, KkrError> {
        self.energy_relative_to_mtz_ha(ry_to_ha(e_abs_ry), ry_to_ha(eta_ry))
    }

    /// Build matching [`KkrConventions`] anchored to this potential's `lmax` and `v_mtz_ha`.
    pub fn conventions(&self, spin: SpinNormalization) -> Result<KkrConventions, KkrError> {
        KkrConventions::new(self.metadata.lmax, self.metadata.v_mtz_ha, spin)
    }
}

impl SingleSiteScatterer for CommonMuffinTinPotential {
    fn lmax(&self) -> usize {
        self.potential.lmax()
    }

    fn t_matrix(&self, z: ComplexEnergy) -> Result<SiteTMatrix, KkrError> {
        self.potential.t_matrix(z)
    }
}

fn validate_radial_grid_and_rmt(
    r_bohr: &[f64],
    val_len: usize,
    r_mt_bohr: f64,
) -> Result<(), KkrError> {
    if r_bohr.len() != val_len {
        return Err(KkrError::DimensionMismatch {
            expected: r_bohr.len(),
            got: val_len,
        });
    }
    if r_bohr.len() < 3 {
        return Err(KkrError::InvalidInput(
            "common potential radial grid requires at least 3 points".into(),
        ));
    }
    if !r_bohr[0].is_finite() || r_bohr[0] < 0.0 {
        return Err(KkrError::InvalidInput(format!(
            "r_bohr[0] must be finite and >= 0, got {}",
            r_bohr[0]
        )));
    }
    for i in 0..r_bohr.len() {
        if !r_bohr[i].is_finite() {
            return Err(KkrError::NonFinite(format!(
                "non-finite r_bohr at index {i}"
            )));
        }
        if i > 0 && r_bohr[i] <= r_bohr[i - 1] {
            return Err(KkrError::InvalidInput(format!(
                "r_bohr must be strictly increasing at index {i}: {} <= {}",
                r_bohr[i],
                r_bohr[i - 1]
            )));
        }
    }
    let r_last = *r_bohr.last().expect("validated len >= 3");
    let r_tol = R_MT_MATCH_TOL_BOHR * r_mt_bohr.max(1.0);
    if (r_last - r_mt_bohr).abs() > r_tol {
        return Err(KkrError::InvalidInput(format!(
            "radial mesh endpoint r_bohr[last]={r_last:.12} does not match declared r_mt_bohr={r_mt_bohr:.12} (tol={r_tol:.3e})"
        )));
    }
    Ok(())
}

fn verify_nuclear_cusp(cusp_ha_bohr: f64, z_atom: f64) -> Result<(), KkrError> {
    let expected = -z_atom;
    let err = (cusp_ha_bohr - expected).abs();
    if err > DEFAULT_NUCLEAR_CUSP_TOL_HA_BOHR {
        return Err(KkrError::InvalidInput(format!(
            "nuclear -Z/r cusp check failed: lim_(r->0+) r*V_Ha(r) = {cusp_ha_bohr:.6} Ha*Bohr, expected {expected:.6} Ha*Bohr (err={err:.3e} > tol={DEFAULT_NUCLEAR_CUSP_TOL_HA_BOHR:.1e}; check Ry-to-Ha factor and nuclear term)"
        )));
    }
    Ok(())
}

fn parse_finite_f64(text: &str, field: &str, line_no: usize) -> Result<f64, KkrError> {
    let val = text.parse::<f64>().map_err(|_| {
        KkrError::InvalidInput(format!(
            "failed to parse {field}='{text}' on line {line_no}"
        ))
    })?;
    if !val.is_finite() {
        return Err(KkrError::NonFinite(format!(
            "non-finite {field} on line {line_no}"
        )));
    }
    Ok(val)
}

/// Closed-form analytic single-site `t_l(z)` for a spherical square well
/// `V(r) = -depth_ha` (`r < r_mt`) and `V(r) = 0` (`r > r_mt`) in Hartree units.
pub fn analytic_square_well_t_l(
    lmax: usize,
    r_mt_bohr: f64,
    depth_ha: f64,
    z: ComplexEnergy,
) -> Result<Vec<Complex64>, KkrError> {
    let (t_l, _) = analytic_square_well_channels(lmax, r_mt_bohr, depth_ha, z)?;
    Ok(t_l)
}

/// Closed-form analytic Jost functions `alpha_l(z)` for a spherical square well
/// `V(r) = -depth_ha` (`r < r_mt`), normalized to `1.0` at `depth_ha = 0`.
pub fn analytic_square_well_jost_alpha(
    lmax: usize,
    r_mt_bohr: f64,
    depth_ha: f64,
    z: ComplexEnergy,
) -> Result<Vec<Complex64>, KkrError> {
    let (_, alpha) = analytic_square_well_channels(lmax, r_mt_bohr, depth_ha, z)?;
    Ok(alpha)
}

fn analytic_square_well_channels(
    lmax: usize,
    r_mt_bohr: f64,
    depth_ha: f64,
    z: ComplexEnergy,
) -> Result<(Vec<Complex64>, Vec<Complex64>), KkrError> {
    if !r_mt_bohr.is_finite() || r_mt_bohr <= 0.0 || !depth_ha.is_finite() {
        return Err(KkrError::InvalidInput(
            "analytic square well requires finite r_mt > 0 and finite depth_ha".into(),
        ));
    }
    let kappa = z.kappa_bohr_inv();
    let k_in_raw = (2.0 * (z.z_ha + Complex64::new(depth_ha, 0.0))).sqrt();
    let k_in = if k_in_raw.im < 0.0 {
        -k_in_raw
    } else {
        k_in_raw
    };

    let (j_out, dj_out) = spherical_bessel_j_and_deriv(lmax, kappa * r_mt_bohr)?;
    let (h_out, dh_out) = spherical_hankel_plus_and_deriv(lmax, kappa * r_mt_bohr)?;
    let (j_in, dj_in) = spherical_bessel_j_and_deriv(lmax, k_in * r_mt_bohr)?;

    let neg_i = Complex64::new(0.0, -1.0);
    let mut t_l = Vec::with_capacity(lmax + 1);
    let mut alpha = Vec::with_capacity(lmax + 1);

    for l in 0..=lmax {
        // Interior solution normalized to match (kappa / k_in)^l * j_l(k_in r) -> kappa^l r^l / (2l+1)!!
        let scale = if l == 0 {
            Complex64::new(1.0, 0.0)
        } else {
            (kappa / k_in).powu(l as u32)
        };
        let r_val = scale * j_in[l];
        let dr_val = scale * k_in * dj_in[l];

        let num = (kappa * dj_out[l]) * r_val - j_out[l] * dr_val;
        let den = (kappa * dh_out[l]) * r_val - h_out[l] * dr_val;
        if den.norm() == 0.0 {
            return Err(KkrError::SingularMatrix(format!(
                "singular analytic square-well matching at l={l}"
            )));
        }
        t_l.push((neg_i / (2.0 * kappa)) * (num / den));
        alpha.push(neg_i * kappa * (r_mt_bohr * r_mt_bohr) * den);
    }

    Ok((t_l, alpha))
}

/// Precomputed single-site `t(E)` lookup table implementing [`SingleSiteScatterer`].
///
/// Supports the 48-hour reusable `t(E)` preflight pathway where external reference
/// single-site scattering matrices (e.g. converted at the I/O boundary from Rydberg
/// atomic units) are fed directly into BAANDI's KKR/CPA engine.
#[derive(Clone, Debug)]
pub struct ImportedTMatrixTable {
    lmax: usize,
    entries: Vec<(ComplexEnergy, SiteTMatrix)>,
    match_tol_ha: f64,
}

impl ImportedTMatrixTable {
    /// Construct a lookup table from `(ComplexEnergy, SiteTMatrix)` entries in Hartree units.
    pub fn new(
        lmax: usize,
        entries: Vec<(ComplexEnergy, SiteTMatrix)>,
        match_tol_ha: f64,
    ) -> Result<Self, KkrError> {
        if entries.is_empty() {
            return Err(KkrError::InvalidInput(
                "ImportedTMatrixTable requires at least one entry".into(),
            ));
        }
        if !match_tol_ha.is_finite() || match_tol_ha <= 0.0 {
            return Err(KkrError::InvalidInput(format!(
                "match_tol_ha must be finite and > 0, got {match_tol_ha}"
            )));
        }
        let expected_lmmax = lmmax_for(lmax);
        for (idx, (_, tm)) in entries.iter().enumerate() {
            if tm.lmax != lmax || tm.lmmax != expected_lmmax {
                return Err(KkrError::DimensionMismatch {
                    expected: expected_lmmax,
                    got: tm.lmmax,
                });
            }
            if tm.data.len() != expected_lmmax * expected_lmmax {
                return Err(KkrError::InvalidInput(format!(
                    "corrupted SiteTMatrix at table entry {idx}"
                )));
            }
        }
        Ok(Self {
            lmax,
            entries,
            match_tol_ha,
        })
    }

    /// Build a spherical `ImportedTMatrixTable` directly from Hartree-unit `(z, t_l)` slices.
    pub fn from_spherical_ha(
        energies: &[ComplexEnergy],
        t_l_rows: &[Vec<Complex64>],
        match_tol_ha: f64,
    ) -> Result<Self, KkrError> {
        if energies.len() != t_l_rows.len() {
            return Err(KkrError::DimensionMismatch {
                expected: energies.len(),
                got: t_l_rows.len(),
            });
        }
        if energies.is_empty() {
            return Err(KkrError::InvalidInput(
                "energies slice must be non-empty".into(),
            ));
        }
        let lmax = t_l_rows[0]
            .len()
            .checked_sub(1)
            .ok_or_else(|| KkrError::InvalidInput("t_l row must be non-empty".into()))?;
        let mut entries = Vec::with_capacity(energies.len());
        for (&z, row) in energies.iter().zip(t_l_rows.iter()) {
            let tm = SiteTMatrix::from_spherical_l(row)?;
            entries.push((z, tm));
        }
        Self::new(lmax, entries, match_tol_ha)
    }

    /// Boundary converter: import spherical `t_l(z)` tables given in Rydberg atomic units
    /// (`E_Ry`, `eta_Ry`, `t_l^Ry = -(1/kappa) exp(i delta_l) sin(delta_l)`), converting
    /// explicitly to Hartree internal units (`z_Ha = HA_PER_RY * z_Ry`, `t_l^Ha = HA_PER_RY * t_l^Ry`).
    pub fn from_spherical_ry(
        energies_ry: &[(f64, f64)],
        t_l_ry_rows: &[Vec<Complex64>],
        match_tol_ha: f64,
    ) -> Result<Self, KkrError> {
        if energies_ry.len() != t_l_ry_rows.len() {
            return Err(KkrError::DimensionMismatch {
                expected: energies_ry.len(),
                got: t_l_ry_rows.len(),
            });
        }
        let mut energies_ha = Vec::with_capacity(energies_ry.len());
        let mut t_l_ha_rows = Vec::with_capacity(t_l_ry_rows.len());
        for (&(e_ry, eta_ry), row_ry) in energies_ry.iter().zip(t_l_ry_rows.iter()) {
            energies_ha.push(ComplexEnergy::retarded_ry(e_ry, eta_ry)?);
            t_l_ha_rows.push(row_ry.iter().map(|&v| v * HA_PER_RY).collect());
        }
        Self::from_spherical_ha(&energies_ha, &t_l_ha_rows, match_tol_ha)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn entries(&self) -> &[(ComplexEnergy, SiteTMatrix)] {
        &self.entries
    }

    #[inline]
    pub fn match_tol_ha(&self) -> f64 {
        self.match_tol_ha
    }

    /// Return `(z_j, &t(z_j), dt/dz(z_j))` at table entry `index`, evaluating the holomorphic
    /// energy derivative `dt/dz = d/dE t(E + i eta)` directly from neighboring table entries
    /// via exact 3-point Lagrange differentiation (2-point when `len() == 2`).
    ///
    /// Requires all stencil points to share the same `eta = Im(z)` within `1e-12 Ha` and
    /// have distinct real energies `Re(z)`.
    pub fn t_matrix_and_deriv_at(
        &self,
        index: usize,
    ) -> Result<(ComplexEnergy, &SiteTMatrix, SiteTMatrix), KkrError> {
        let n = self.entries.len();
        if index >= n {
            return Err(KkrError::InvalidInput(format!(
                "table index {index} out of bounds for ImportedTMatrixTable of length {n}"
            )));
        }
        if n < 2 {
            return Err(KkrError::InvalidInput(
                "ImportedTMatrixTable requires at least 2 energy points to compute dt/dz".into(),
            ));
        }

        let z_c = self.entries[index].0;
        let t_c = &self.entries[index].1;

        if n == 2 {
            let z0 = self.entries[0].0;
            let t0 = &self.entries[0].1;
            let z1 = self.entries[1].0;
            let t1 = &self.entries[1].1;
            if (z1.z_ha.im - z0.z_ha.im).abs() > 1e-12 {
                return Err(KkrError::InvalidInput(
                    "ImportedTMatrixTable stencil points must share constant Im(z)".into(),
                ));
            }
            let de = z1.z_ha.re - z0.z_ha.re;
            if de.abs() <= 1e-15 {
                return Err(KkrError::InvalidInput(
                    "ImportedTMatrixTable contains duplicate real energies".into(),
                ));
            }
            let inv_de = 1.0 / de;
            let deriv_data: Vec<Complex64> = t0
                .data
                .iter()
                .zip(t1.data.iter())
                .map(|(&a, &b)| (b - a) * inv_de)
                .collect();
            let dt_dz = SiteTMatrix::from_dense(self.lmax, deriv_data)?;
            return Ok((z_c, t_c, dt_dz));
        }

        let (i0, i1, i2) = if index == 0 {
            (0, 1, 2)
        } else if index + 1 == n {
            (n - 3, n - 2, n - 1)
        } else {
            (index - 1, index, index + 1)
        };

        let z0 = self.entries[i0].0.z_ha;
        let z1 = self.entries[i1].0.z_ha;
        let z2 = self.entries[i2].0.z_ha;
        if (z0.im - z_c.z_ha.im).abs() > 1e-12
            || (z1.im - z_c.z_ha.im).abs() > 1e-12
            || (z2.im - z_c.z_ha.im).abs() > 1e-12
        {
            return Err(KkrError::InvalidInput(
                "ImportedTMatrixTable stencil points must share constant Im(z) for holomorphic dt/dz"
                    .into(),
            ));
        }

        let x = z_c.z_ha.re;
        let x0 = z0.re;
        let x1 = z1.re;
        let x2 = z2.re;
        let d01 = x0 - x1;
        let d02 = x0 - x2;
        let d12 = x1 - x2;
        if d01.abs() <= 1e-15 || d02.abs() <= 1e-15 || d12.abs() <= 1e-15 {
            return Err(KkrError::InvalidInput(
                "ImportedTMatrixTable stencil contains duplicate real energies".into(),
            ));
        }

        // Exact 3-point Lagrange derivative weights at x in {x0, x1, x2}.
        let w0 = (2.0 * x - x1 - x2) / (d01 * d02);
        let w1 = (2.0 * x - x0 - x2) / ((-d01) * d12);
        let w2 = (2.0 * x - x0 - x1) / ((-d02) * (-d12));

        let t0 = &self.entries[i0].1.data;
        let t1 = &self.entries[i1].1.data;
        let t2 = &self.entries[i2].1.data;
        let deriv_data: Vec<Complex64> = t0
            .iter()
            .zip(t1.iter())
            .zip(t2.iter())
            .map(|((&a, &b), &c)| a * w0 + b * w1 + c * w2)
            .collect();
        let dt_dz = SiteTMatrix::from_dense(self.lmax, deriv_data)?;
        Ok((z_c, t_c, dt_dz))
    }
}

impl SingleSiteScatterer for ImportedTMatrixTable {
    fn lmax(&self) -> usize {
        self.lmax
    }

    fn t_matrix(&self, z: ComplexEnergy) -> Result<SiteTMatrix, KkrError> {
        let mut best_idx = None;
        let mut best_dist = f64::INFINITY;
        for (i, (ez, _)) in self.entries.iter().enumerate() {
            let d = (ez.z_ha - z.z_ha).norm();
            if d < best_dist {
                best_dist = d;
                best_idx = Some(i);
            }
        }
        if best_dist <= self.match_tol_ha {
            Ok(self.entries[best_idx.unwrap()].1.clone())
        } else {
            Err(KkrError::InvalidInput(format!(
                "energy z={:?} Ha not found in ImportedTMatrixTable (nearest distance={best_dist:.3e} > tol={:.3e})",
                z.z_ha, self.match_tol_ha
            )))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bessel_hankel_wronskian_across_complex_plane() {
        let test_args = [
            Complex64::new(1e-3, 2e-4),
            Complex64::new(0.4, 0.1),
            Complex64::new(1.5, 0.05),
            Complex64::new(std::f64::consts::PI, 1e-6), // near zero of j_0
            Complex64::new(4.2, 0.7),
            Complex64::new(12.5, 2.3),
        ];
        for &z in &test_args {
            let (j, dj) = spherical_bessel_j_and_deriv(8, z).unwrap();
            let (h, dh) = spherical_hankel_plus_and_deriv(8, z).unwrap();
            let expected_w = Complex64::new(0.0, 1.0) / (z * z);
            for l in 0..=8 {
                let w = j[l] * dh[l] - dj[l] * h[l];
                let rel_err = (w - expected_w).norm() / expected_w.norm();
                assert!(
                    rel_err < 1e-12,
                    "Wronskian failed at z={z:?}, l={l}: rel_err={rel_err:.3e}"
                );
            }
        }
    }

    #[test]
    fn empty_potential_gives_zero_t_matrix() {
        let pot = SphericalMuffinTinPotential::empty(2.4, 201, 3).unwrap();
        let z = ComplexEnergy::retarded_ha(0.35, 0.01).unwrap();
        let t_l = pot.t_l_channels(z).unwrap();
        let alpha = pot.jost_alpha_channels(z).unwrap();
        let max_t = t_l.iter().map(|v| v.norm()).fold(0.0_f64, f64::max);
        let max_alpha_err = alpha
            .iter()
            .map(|v| (*v - Complex64::new(1.0, 0.0)).norm())
            .fold(0.0_f64, f64::max);
        assert!(
            max_t < 1e-12,
            "empty potential max |t_l| = {max_t:.3e} >= 1e-12"
        );
        assert!(
            max_alpha_err < 1e-10,
            "empty potential max |alpha_l - 1| = {max_alpha_err:.3e}"
        );
        println!("empty_potential: max_|t_l|={max_t:.3e}, max_|alpha_l-1|={max_alpha_err:.3e}");
    }

    #[test]
    fn spherical_square_well_matches_analytic_and_optical_theorem() {
        let r_mt = 2.4;
        let depth_ha = 0.65;
        let pot = SphericalMuffinTinPotential::square_well(r_mt, depth_ha, 251, 3).unwrap();

        // Complex energy comparison against closed-form Bessel matching.
        let z_complex = ComplexEnergy::retarded_ha(0.42, 0.015).unwrap();
        let t_num = pot.t_l_channels(z_complex).unwrap();
        let t_exact = analytic_square_well_t_l(3, r_mt, depth_ha, z_complex).unwrap();
        let a_num = pot.jost_alpha_channels(z_complex).unwrap();
        let a_exact = analytic_square_well_jost_alpha(3, r_mt, depth_ha, z_complex).unwrap();

        let mut max_t_err = 0.0_f64;
        let mut max_a_err = 0.0_f64;
        for l in 0..=3 {
            let err = (t_num[l] - t_exact[l]).norm();
            let a_err = (a_num[l] - a_exact[l]).norm();
            max_t_err = max_t_err.max(err);
            max_a_err = max_a_err.max(a_err);
            assert!(
                err < 1e-8,
                "square well l={l} |t_num - t_exact| = {err:.3e} >= 1e-8"
            );
            assert!(
                a_err < 1e-8,
                "square well l={l} |alpha_num - alpha_exact| = {a_err:.3e} >= 1e-8"
            );
        }

        // Optical theorem on the real axis (eta -> 0+):
        // Im(t_l(E)^-1) = +2 kappa  and  Im(t_l(E)) = -2 kappa |t_l(E)|^2 <= 0.
        let e_real = 0.42;
        let z_real = ComplexEnergy::retarded_ha(e_real, 1e-11).unwrap();
        let kappa_real = (2.0 * e_real).sqrt();
        let t_real = pot.t_l_channels(z_real).unwrap();
        let mut max_opt_inv_err = 0.0_f64;
        let mut max_opt_t_err = 0.0_f64;
        for (l, &tl) in t_real.iter().enumerate() {
            assert!(
                tl.im <= 0.0,
                "causality violated at l={l}: Im(t_l)={}",
                tl.im
            );
            let inv_tl = Complex64::new(1.0, 0.0) / tl;
            let opt_inv_err = (inv_tl.im - 2.0 * kappa_real).abs();
            let opt_t_err = (tl.im + 2.0 * kappa_real * tl.norm_sqr()).abs();
            max_opt_inv_err = max_opt_inv_err.max(opt_inv_err);
            max_opt_t_err = max_opt_t_err.max(opt_t_err);
            assert!(
                opt_inv_err < 1e-8,
                "optical theorem Im(t_l^-1) = +2 kappa failed at l={l}: got {}, expected {}, err={opt_inv_err:.3e}",
                inv_tl.im,
                2.0 * kappa_real
            );
            assert!(
                opt_t_err < 1e-10,
                "optical theorem Im(t_l) = -2 kappa |t_l|^2 failed at l={l}: err={opt_t_err:.3e}"
            );
        }
        println!(
            "square_well: max_|t_num-t_exact|={max_t_err:.3e}, max_|alpha_err|={max_a_err:.3e}, max_opt_inv_err={max_opt_inv_err:.3e}, max_opt_t_err={max_opt_t_err:.3e}"
        );
    }

    #[test]
    fn imported_t_matrix_table_rydberg_boundary_conversion() {
        let r_mt = 2.2;
        let depth_ha = 0.5;
        let z_ha = ComplexEnergy::retarded_ha(0.30, 0.01).unwrap();
        let t_ha = analytic_square_well_t_l(2, r_mt, depth_ha, z_ha).unwrap();
        // Convert to Rydberg external convention (E_Ry = 2 E_Ha, t_Ry = 2 t_Ha) and import back.
        let t_ry: Vec<Complex64> = t_ha.iter().map(|&v| v * 2.0).collect();
        let table =
            ImportedTMatrixTable::from_spherical_ry(&[(0.60, 0.02)], &[t_ry], 1e-12).unwrap();
        let recovered = table.t_matrix(z_ha).unwrap();
        let expected = SiteTMatrix::from_spherical_l(&t_ha).unwrap();
        for (a, b) in recovered.data.iter().zip(expected.data.iter()) {
            assert!((a - b).norm() < 1e-15);
        }
    }

    #[test]
    fn common_muffin_tin_potential_round_trip_and_energy_zero() {
        // Synthetic screened-Coulomb Z = 13 potential on an exponential radial grid.
        let z_atom = 13.0_f64;
        let r_mt = 2.651_767_809_2_f64;
        let v_mtz_ha = -0.425_f64;
        let e_fermi_val = 0.015_f64;
        let e_fermi_pot_ha = Some(e_fermi_val);
        let lambda = 2.1_f64;
        let n_grid = 201usize;
        let r0 = 1e-5_f64;
        let ratio = (r_mt / r0).powf(1.0 / ((n_grid - 1) as f64));
        let r_bohr: Vec<f64> = (0..n_grid)
            .map(|i| {
                if i + 1 == n_grid {
                    r_mt
                } else {
                    r0 * ratio.powi(i as i32)
                }
            })
            .collect();
        let boundary_val = -(z_atom / r_mt) * (-lambda * r_mt).exp();
        let v_total_ha: Vec<f64> = r_bohr
            .iter()
            .map(|&r| -(z_atom / r) * (-lambda * r).exp() - boundary_val + v_mtz_ha)
            .collect();

        let meta = CommonPotentialMetadata::new(z_atom, r_mt, v_mtz_ha, e_fermi_pot_ha, 3).unwrap();
        let pot =
            CommonMuffinTinPotential::from_v_ha(r_bohr.clone(), v_total_ha.clone(), meta).unwrap();
        assert!(
            (pot.nuclear_cusp_ha_bohr() + z_atom).abs() < 1e-5,
            "nuclear cusp = {}, expected -{}",
            pot.nuclear_cusp_ha_bohr(),
            z_atom
        );

        // 1. Round-trip in Hartree and Rydberg CSV formats preserves metadata, mesh, and t_l.
        let z_abs = pot
            .energy_relative_to_mtz_ha(v_mtz_ha + 0.35, 0.005)
            .unwrap();
        let z_abs_ry = pot
            .energy_relative_to_mtz_ry(ha_to_ry(v_mtz_ha + 0.35), ha_to_ry(0.005))
            .unwrap();
        assert!((z_abs.z_ha - z_abs_ry.z_ha).norm() < 1e-15);

        let t_ref = pot.potential().t_l_channels(z_abs).unwrap();
        for unit in [PotentialEnergyUnit::Hartree, PotentialEnergyUnit::Rydberg] {
            let csv = pot.to_csv_string(unit);
            let loaded = CommonMuffinTinPotential::from_csv_str(&csv, 3).unwrap();
            assert!((loaded.z_atom() - z_atom).abs() < 1e-14);
            assert!((loaded.r_mt_bohr() - r_mt).abs() < 1e-14);
            assert!((loaded.v_mtz_ha() - v_mtz_ha).abs() < 1e-14);
            assert!((loaded.e_fermi_pot_ha().unwrap() - e_fermi_val).abs() < 1e-14);
            let t_loaded = loaded.potential().t_l_channels(z_abs).unwrap();
            for (a, b) in t_ref.iter().zip(t_loaded.iter()) {
                assert!(
                    (a - b).norm() < 1e-13,
                    "CSV round-trip ({unit:?}) t_l mismatch: err={:.3e}",
                    (a - b).norm()
                );
            }
        }

        // 2. r * V(r) loader with exponential grid starting at r = 0 (like external KKR meshes).
        let mut r_with_zero = Vec::with_capacity(n_grid + 1);
        let mut rv_ry_with_zero = Vec::with_capacity(n_grid + 1);
        r_with_zero.push(0.0);
        rv_ry_with_zero.push(ha_to_ry(-z_atom));
        for (&r, &v) in r_bohr.iter().zip(v_total_ha.iter()) {
            r_with_zero.push(r);
            rv_ry_with_zero.push(ha_to_ry(r * v));
        }
        let pot_rv = CommonMuffinTinPotential::from_r_times_v_ry(
            r_with_zero,
            rv_ry_with_zero,
            z_atom,
            r_mt,
            ha_to_ry(v_mtz_ha),
            e_fermi_pot_ha.map(ha_to_ry),
            3,
        )
        .unwrap();
        let t_rv = pot_rv.potential().t_l_channels(z_abs).unwrap();
        for (a, b) in t_ref.iter().zip(t_rv.iter()) {
            assert!((a - b).norm() < 1e-13);
        }

        // 3. Exact energy-zero invariance (never shift energy post-hoc):
        //    Shifting both V_total(r) and v_mtz_ha by V_0 = -0.37 Ha must produce identical t_l
        //    when evaluated at E_abs = E_rel + V_0 via energy_relative_to_mtz_ha.
        let r_well = 2.3_f64;
        let depth_ha = 0.55_f64;
        let v0_ha = -0.37_f64;
        let well_unshifted =
            SphericalMuffinTinPotential::square_well(r_well, depth_ha, 151, 3).unwrap();
        let v_shifted: Vec<f64> = well_unshifted.v_ha().iter().map(|&v| v + v0_ha).collect();
        let well_shifted = CommonMuffinTinPotential::from_v_ha(
            well_unshifted.r_bohr().to_vec(),
            v_shifted,
            CommonPotentialMetadata::new(0.0, r_well, v0_ha, None, 3).unwrap(),
        )
        .unwrap();
        let e_rel = 0.28_f64;
        let eta = 0.005_f64;
        let z_unshifted = ComplexEnergy::retarded_ha(e_rel, eta).unwrap();
        let z_shifted = well_shifted
            .energy_relative_to_mtz_ha(e_rel + v0_ha, eta)
            .unwrap();
        let t_unshifted = well_unshifted.t_l_channels(z_unshifted).unwrap();
        let t_shifted = well_shifted.potential().t_l_channels(z_shifted).unwrap();
        for (a, b) in t_unshifted.iter().zip(t_shifted.iter()) {
            assert!((a - b).norm() < 1e-13);
        }

        // 4. Fail-closed checks: unscaled Ry (-2Z/r) passed as Ha, missing nuclear cusp,
        //    mismatched r_mt_bohr, and conflicting CSV unit headers must all fail.
        let v_ry_unconverted: Vec<f64> = v_total_ha.iter().map(|&v| ha_to_ry(v)).collect();
        assert!(matches!(
            CommonMuffinTinPotential::from_v_ha(r_bohr.clone(), v_ry_unconverted, meta),
            Err(KkrError::InvalidInput(_))
        ));
        let v_zero = vec![v_mtz_ha; r_bohr.len()];
        assert!(matches!(
            CommonMuffinTinPotential::from_v_ha(r_bohr.clone(), v_zero, meta),
            Err(KkrError::InvalidInput(_))
        ));
        let bad_rmt_meta =
            CommonPotentialMetadata::new(z_atom, r_mt + 0.05, v_mtz_ha, None, 3).unwrap();
        assert!(matches!(
            CommonMuffinTinPotential::from_v_ha(r_bohr, v_total_ha, bad_rmt_meta),
            Err(KkrError::InvalidInput(_))
        ));
        let bad_csv = "# unit=hartree\n# z_atom=0.0\n# r_mt_bohr=2.0\n# v_mtz_ha=0.0\nr_bohr,v_total_ry\n0.0,0.0\n1.0,0.0\n2.0,0.0\n";
        assert!(matches!(
            CommonMuffinTinPotential::from_csv_str(bad_csv, 2),
            Err(KkrError::InvalidInput(_))
        ));
    }

    #[test]
    fn imported_t_matrix_table_grid_derivative_matches_analytic() {
        let r_mt = 2.3_f64;
        let depth_ha = 0.55_f64;
        let lmax = 2;
        let eta = 0.01_f64;
        let h_ref = 1e-6_f64;

        let max_err_for_step = |de_grid: f64| -> (f64, f64) {
            let n_pts = 7usize;
            let z_list: Vec<ComplexEnergy> = (0..n_pts)
                .map(|i| ComplexEnergy::retarded_ha(0.20 + de_grid * (i as f64), eta).unwrap())
                .collect();
            let t_rows: Vec<Vec<Complex64>> = z_list
                .iter()
                .map(|&z| analytic_square_well_t_l(lmax, r_mt, depth_ha, z).unwrap())
                .collect();
            let table = ImportedTMatrixTable::from_spherical_ha(&z_list, &t_rows, 1e-12).unwrap();

            let mut max_interior = 0.0_f64;
            let mut max_boundary = 0.0_f64;
            for idx in 0..z_list.len() {
                let (z, _, dt_grid) = table.t_matrix_and_deriv_at(idx).unwrap();
                let zp = ComplexEnergy::retarded_ha(z.z_ha.re + h_ref, eta).unwrap();
                let zm = ComplexEnergy::retarded_ha(z.z_ha.re - h_ref, eta).unwrap();
                let tp = analytic_square_well_t_l(lmax, r_mt, depth_ha, zp).unwrap();
                let tm = analytic_square_well_t_l(lmax, r_mt, depth_ha, zm).unwrap();
                for l in 0..=lmax {
                    let dt_ref = (tp[l] - tm[l]) / (2.0 * h_ref);
                    let diag = l * l + l;
                    let dt_num = dt_grid.get(diag, diag);
                    let rel_err = (dt_num - dt_ref).norm() / dt_ref.norm().max(1e-12);
                    if idx == 0 || idx + 1 == z_list.len() {
                        max_boundary = max_boundary.max(rel_err);
                    } else {
                        max_interior = max_interior.max(rel_err);
                    }
                }
            }
            (max_interior, max_boundary)
        };

        let (int_coarse, bnd_coarse) = max_err_for_step(0.005);
        let (int_fine, bnd_fine) = max_err_for_step(0.0025);
        assert!(
            int_coarse < 2e-3 && bnd_coarse < 5e-3,
            "3-point grid dt/dz coarse (dE=0.005) error too large: int={int_coarse:.3e}, bnd={bnd_coarse:.3e}"
        );
        assert!(
            int_fine < 5e-4 && bnd_fine < 1.5e-3,
            "3-point grid dt/dz fine (dE=0.0025) error too large: int={int_fine:.3e}, bnd={bnd_fine:.3e}"
        );
        // Second-order O(dE^2) convergence: halving dE cuts both interior and boundary errors ~4x.
        assert!(
            int_coarse / int_fine > 3.5 && bnd_coarse / bnd_fine > 3.5,
            "expected ~4x O(dE^2) reduction on halving dE: int={:.2}x, bnd={:.2}x",
            int_coarse / int_fine,
            bnd_coarse / bnd_fine
        );
    }

    #[test]
    fn radial_onsite_integrals_match_analytic_lommel_and_optical_identity() {
        // 1. V = 0 empty sphere: exact analytic s-wave Lommel integrals at complex z.
        let r_ws = 2.990_920_551_3_f64;
        let empty = SphericalMuffinTinPotential::empty(r_ws, 201, 3).unwrap();
        let z = ComplexEnergy::retarded_ha(0.32, 0.005).unwrap();
        let kappa = z.kappa_bohr_inv();
        let kr = kappa * r_ws;

        let res0 = empty.solve_channel_with_integrals(0, z).unwrap();
        let expected_reg0 = (2.0 * kr - (2.0 * kr).sin()) / (4.0 * kappa * kappa * kappa);
        let expected_yw0 =
            (kr - (Complex64::new(0.0, 1.0) * kr).exp() * kr.sin()) / (2.0 * kappa * kappa * kappa);
        let expected_ss0 = Complex64::new(0.0, -2.0) * kappa * expected_yw0;

        let err_reg0 = (res0.regular_integral - expected_reg0).norm() / expected_reg0.norm();
        let err_ss0 = (res0.single_site_integral - expected_ss0).norm() / expected_ss0.norm();
        assert!(
            err_reg0 < 1e-9,
            "V=0 l=0 regular_integral rel err={err_reg0:.3e}"
        );
        assert!(
            err_ss0 < 1e-9,
            "V=0 l=0 single_site_integral rel err={err_ss0:.3e}"
        );

        // 2. Strong Z=13 screened potential on the real axis (eta -> 0+):
        //    Im(I_l^ss) == -2 * kappa * |R_l^scatt|^2_int (with Im(e^{2i delta_l} * int_real) check:
        //    on the real axis Im(I_l^ss(E+i0+)) = -2 kappa * int_0^R |R_l^scatt(r)|^2 r^2 dr).
        let mut csv = String::from("index,r_bohr,v_scr_ry,r_times_v_ha,v_total_ha\n");
        let n = 201usize;
        let b = 0.000_5_f64;
        let a_rad = (r_ws / b + 1.0).ln() / ((n - 1) as f64);
        for i in 0..n {
            let r = if i == 0 {
                0.0
            } else if i + 1 == n {
                r_ws
            } else {
                b * ((a_rad * (i as f64)).exp() - 1.0)
            };
            let v_scr_ry = 26.0 * (1.0 - (-2.1 * r).exp()) / r.max(1e-30);
            let v_scr_ry = if i == 0 { 26.0 * 2.1 } else { v_scr_ry };
            let rv_ha = 0.5 * r * v_scr_ry - 13.0;
            if i == 0 {
                let _ = writeln!(csv, "{i},{r:.15e},{v_scr_ry:.15e},{rv_ha:.15e},");
            } else {
                let v_tot_ha = rv_ha / r;
                let _ = writeln!(
                    csv,
                    "{i},{r:.15e},{v_scr_ry:.15e},{rv_ha:.15e},{v_tot_ha:.15e}"
                );
            }
        }
        let loaded = CommonMuffinTinPotential::from_csv_str(&csv, 3).unwrap();
        assert!((loaded.z_atom() - 13.0).abs() < 1e-12);
        assert!((loaded.r_mt_bohr() - r_ws).abs() < 1e-12);

        let e_real = 0.35_f64;
        let z_real = ComplexEnergy::retarded_ha(e_real, 1e-11).unwrap();
        let k_real = (2.0 * e_real).sqrt();
        for l in 0..=3 {
            let ch = loaded
                .potential()
                .solve_channel_with_integrals(l, z_real)
                .unwrap();
            // On the real axis, R_l^scatt = e^{i delta_l} * real, so |I_l^reg| == int |R_l^scatt|^2 r^2 dr,
            // and Im(I_l^ss) == -2 kappa * |I_l^reg|.
            let expected_im = -2.0 * k_real * ch.regular_integral.norm();
            let rel = (ch.single_site_integral.im - expected_im).abs() / expected_im.abs();
            assert!(
                rel < 1e-6,
                "Z=13 l={l} real-axis Im(I_l^ss) vs -2 kappa |I_l^reg| failed: got {}, expected {}, rel={rel:.3e}",
                ch.single_site_integral.im,
                expected_im
            );
        }
    }
}
