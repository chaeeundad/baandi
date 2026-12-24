//! Scalar-relativistic single-site muffin-tin radial scattering solver
//! (Week-2 Workstream W2-1, Issue #221).
//!
//! Independently derived from published scalar-relativistic scattering theory
//! (D. D. Koelling and B. N. Harmon, *J. Phys. C: Solid State Phys.* **10**,
//! 3107 (1977)) in Hartree atomic units (`hbar = m_e = e = 1`, Bohr, Hartree;
//! CODATA 2018 speed of light `c = 137.035999084`).
//!
//! ## Coupled Scalar-Relativistic Equations (Hartree Atomic Units)
//!
//! For angular momentum `l`, spherical muffin-tin potential `V(r)` (`V(r) = 0`
//! for `r > r_mt`), and retarded complex energy `z` (`Im(z) > 0`), the
//! dimensionless relativistic mass function is
//!
//! ```text
//! M(r; z) = 1 + (z - V(r)) / (2 c^2),      M_0(z) = 1 + z / (2 c^2).
//! ```
//!
//! Omitting the spin-orbit coupling term, the large radial component
//! `P_l(r) = r g_l(r)` and auxiliary derivative/small component `Q_l(r) = r f_l(r)`
//! (related to the Dirac radial small component by `phi_r = f_l / c`) satisfy:
//!
//! ```text
//! dP/dr = 2 M(r; z) Q + P / r,
//! dQ/dr = -Q / r + [ l(l + 1) / (2 M(r; z) r^2) + V(r) - z ] P.
//! ```
//!
//! Key exact invariants preserved by this formulation:
//! - **Non-relativistic limit (`c -> inf`, `M -> 1`)**: `Q = (1/2) r g'`, reducing
//!   identically to the radial Schrödinger equation `-(1/2)(r g)'' + [l(l+1)/(2 r^2) + V - z](r g) = 0`.
//! - **Free-space dispersion (`V = 0`, `M = M_0`)**: `kappa_rel(z) = sqrt(2 z M_0)`
//!   with `Im(kappa_rel) > 0`, regular solution `g_l = j_l(kappa_rel r)`,
//!   `f_l = (kappa_rel / (2 M_0)) j'_l(kappa_rel r)`, and outgoing solution
//!   `g_l = h_l^(+)(kappa_rel r)`, `f_l = (kappa_rel / (2 M_0)) h_l^(+)'(kappa_rel r)`.
//! - **Symplectic Wronskian invariance**: for any two solutions `(P_1, Q_1)` and `(P_2, Q_2)`,
//!   `d/dr (P_1 Q_2 - Q_1 P_2) == 0` identically across the entire radial mesh, with
//!   `W[(P^scatt, Q^scatt), (P^irr, Q^irr)] = i / (2 M_0 kappa_rel)`.
//! - **Nuclear Coulomb Frobenius regularity (`V(r) ~ -Z / r`)**: near `r -> 0`,
//!   `P(r), Q(r) ~ r^{gamma_l}` with `gamma_l = sqrt(l(l + 1) + 1 - (Z / c)^2)` (`Z / c < 1`).
//! - **Exact Lommel / Koelling-Harmon relativistic radial density integrand**:
//!   `d/dr (Q dP/dz - P dQ/dz) = r^2 [ g_l(r)^2 + f_l(r)^2 / c^2 + l(l + 1) / (4 c^2 M(r; z)^2 r^2) * g_l(r)^2 ]`.

use num_complex::Complex64;

use crate::kkr::conventions::{ComplexEnergy, KkrError, SingleSiteScatterer, SiteTMatrix};
use crate::kkr::scattering::{
    SphericalMuffinTinPotential, spherical_bessel_j_and_deriv, spherical_hankel_plus_and_deriv,
};

/// CODATA 2018 speed of light in Hartree atomic units (`1 / alpha`).
pub const C_LIGHT_AU: f64 = 137.035_999_084;

/// Number of Frobenius series terms for near-origin initialization.
const FROBENIUS_ORDER: usize = 12;

/// Valence relativistic approximation mode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ValenceRelativityMode {
    /// Non-relativistic Schrödinger radial equation (`c -> inf`, `M(r; z) == 1`).
    NonRelativistic,
    /// Koelling-Harmon (1977) scalar-relativistic radial equations with explicit
    /// speed of light `speed_of_light_au` (default CODATA 2018 `C_LIGHT_AU`).
    ScalarRelativistic { speed_of_light_au: f64 },
    /// Full 4-spinor Dirac equation with spin-orbit coupling — NOT YET SUPPORTED;
    /// always rejected fail-closed with `KkrError::InvalidInput`.
    FullyRelativistic,
}

impl ValenceRelativityMode {
    /// Convenience constructor for scalar-relativistic mode using CODATA 2018 `C_LIGHT_AU`.
    #[inline]
    pub const fn scalar_relativistic_codata() -> Self {
        Self::ScalarRelativistic {
            speed_of_light_au: C_LIGHT_AU,
        }
    }

    /// Validate relativity mode and nuclear charge `z_atom` (`>= 0`).
    ///
    /// Fails closed on `FullyRelativistic`, non-finite/non-positive `speed_of_light_au`,
    /// negative/non-finite `z_atom`, or supercritical `z_atom / speed_of_light_au >= 1.0`.
    pub fn validate(&self, z_atom: f64) -> Result<(), KkrError> {
        if !z_atom.is_finite() || z_atom < 0.0 {
            return Err(KkrError::InvalidInput(format!(
                "z_atom must be finite and >= 0, got {z_atom}"
            )));
        }
        match *self {
            Self::NonRelativistic => Ok(()),
            Self::ScalarRelativistic { speed_of_light_au } => {
                if !speed_of_light_au.is_finite() || speed_of_light_au <= 0.0 {
                    return Err(KkrError::InvalidInput(format!(
                        "speed_of_light_au must be finite and > 0, got {speed_of_light_au}"
                    )));
                }
                if z_atom / speed_of_light_au >= 1.0 {
                    return Err(KkrError::InvalidInput(format!(
                        "supercritical nuclear charge Z/c = {:.6} >= 1.0 (Z={z_atom}, c={speed_of_light_au})",
                        z_atom / speed_of_light_au
                    )));
                }
                Ok(())
            }
            Self::FullyRelativistic => Err(KkrError::InvalidInput(
                "FullyRelativistic valence scattering (Dirac 4-spinor / SOC) is unsupported; use NonRelativistic or ScalarRelativistic"
                    .into(),
            )),
        }
    }

    /// Free-space relativistic mass `M_0(z) = 1 + z / (2 c^2)` (`1.0` for `NonRelativistic`).
    pub fn free_mass(&self, z: ComplexEnergy) -> Result<Complex64, KkrError> {
        self.validate(0.0)?;
        match *self {
            Self::NonRelativistic => Ok(Complex64::new(1.0, 0.0)),
            Self::ScalarRelativistic { speed_of_light_au } => {
                let inv_2c2 = 0.5 / (speed_of_light_au * speed_of_light_au);
                Ok(Complex64::new(1.0, 0.0) + z.z_ha * inv_2c2)
            }
            Self::FullyRelativistic => unreachable!("rejected by validate"),
        }
    }

    /// Free-space wavevector `kappa_rel(z) = sqrt(2 z M_0(z))` in `Bohr^-1`, selecting
    /// the physical retarded branch with `Im(kappa_rel) > 0` for `Im(z) > 0`.
    pub fn kappa_rel_bohr_inv(&self, z: ComplexEnergy) -> Result<Complex64, KkrError> {
        let m0 = self.free_mass(z)?;
        let k = (z.z_ha * 2.0 * m0).sqrt();
        let k_phys = if k.im < 0.0 { -k } else { k };
        if !k_phys.re.is_finite() || !k_phys.im.is_finite() || k_phys.norm() == 0.0 {
            return Err(KkrError::NonFinite(
                "non-finite or vanishing relativistic wavevector kappa_rel".into(),
            ));
        }
        Ok(k_phys)
    }

    /// Effective free-space complex energy `z_eff = z * M_0(z) = z * (1 + z / (2 c^2))`
    /// satisfying `kappa_rel(z) = sqrt(2 z_eff)` for consistent relativistic `G^0(k; z_eff)`
    /// structure-constant evaluation. Fails closed if `Im(z_eff) <= 0` or non-finite.
    pub fn effective_free_energy(&self, z: ComplexEnergy) -> Result<ComplexEnergy, KkrError> {
        let m0 = self.free_mass(z)?;
        match *self {
            Self::NonRelativistic => Ok(z),
            Self::ScalarRelativistic { .. } => {
                let z_eff = z.z_ha * m0;
                ComplexEnergy::retarded_ha(z_eff.re, z_eff.im)
            }
            Self::FullyRelativistic => unreachable!("rejected by validate"),
        }
    }
}

/// Output of a single angular-momentum scalar-relativistic scattering solve at `r = r_mt`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScalarRelativisticChannel {
    /// Angular momentum quantum number `l`.
    pub l: usize,
    /// Relativistic free-space wavevector `kappa_rel(z) = sqrt(2 z M_0)` in `Bohr^-1`.
    pub kappa_rel_bohr_inv: Complex64,
    /// Relativistic free-space mass `M_0(z) = 1 + z / (2 c^2)`.
    pub free_mass: Complex64,
    /// Exterior-matched logarithmic derivative `L_l = 2 M_0 Q_l(r_mt) / P_l(r_mt)` (`Bohr^-1`).
    pub log_deriv_bohr_inv: Complex64,
    /// Single-site scattering matrix element `t_l(z)` in Hartree atomic units.
    pub t_l: Complex64,
    /// Complex phase shift `delta_l(z) = (1 / (2 i)) ln(1 - 4 i kappa_rel t_l)` (principal branch).
    pub phase_shift: Complex64,
    /// Single-site Jost function `alpha_l(z)` normalized to `1.0` when `V(r) == 0`.
    pub jost_alpha: Complex64,
    /// Origin Frobenius exponent `gamma_l = sqrt(l(l + 1) + 1 - (Z / c)^2)` (or `l + 1` for `Z = 0` / NR).
    pub frobenius_gamma: f64,
}

/// Extended single-site scalar-relativistic radial scattering output including regular and
/// irregular radial wavefunctions `(g_l, f_l)`, exact Koelling-Harmon relativistic radial
/// density integrand, symplectic Wronskian audit, and sphere integrals over `[0, r_mt]`.
#[derive(Clone, Debug, PartialEq)]
pub struct ScalarRelativisticProfile {
    /// Channel scattering amplitudes and invariants at `r = r_mt`.
    pub channel: ScalarRelativisticChannel,
    /// Regular scattering large component `g_l^scatt(r_i; z) = P_l^scatt(r_i) / r_i`.
    pub regular_g: Vec<Complex64>,
    /// Regular scattering small/derivative component `f_l^scatt(r_i; z) = Q_l^scatt(r_i) / r_i`.
    pub regular_f: Vec<Complex64>,
    /// Outgoing irregular large component `g_l^irr(r_i; z) = P_l^irr(r_i) / r_i` (`0.0` at `r = 0`).
    pub irregular_g: Vec<Complex64>,
    /// Outgoing irregular small/derivative component `f_l^irr(r_i; z) = Q_l^irr(r_i) / r_i` (`0.0` at `r = 0`).
    pub irregular_f: Vec<Complex64>,
    /// Exact Koelling-Harmon relativistic radial density integrand for the regular scattering wave:
    /// `g_l^2 + f_l^2 / c^2 + l(l + 1) / (4 c^2 M(r; z)^2 r^2) * g_l^2` (`g_l^2` for `NonRelativistic`).
    pub radial_density_integrand: Vec<Complex64>,
    /// Per-point single-site relativistic radial Green's function density integrand:
    /// `-2 i M_0 kappa_rel * [g_reg g_irr + f_reg f_irr / c^2 + l(l + 1) / (4 c^2 M(r; z)^2 r^2) * g_reg g_irr]`
    /// (`0.0` at an exact origin node `r_0 == 0.0`).
    pub single_site_density_integrand: Vec<Complex64>,
    /// Symplectic Wronskian `P_l^scatt(r_i) Q_l^irr(r_i) - Q_l^scatt(r_i) P_l^irr(r_i)` at each mesh point
    /// (`expected_wronskian` at `r_0 = 0.0`). Constant invariant `== expected_wronskian` across `(0, r_mt]`.
    pub wronskian: Vec<Complex64>,
    /// Analytic free-space symplectic Wronskian `i / (2 M_0 kappa_rel)`.
    pub expected_wronskian: Complex64,
    /// Regular relativistic radial norm integral `int_0^{r_mt} r^2 radial_density_integrand(r) dr`.
    pub regular_integral: Complex64,
    /// Single-site relativistic radial Green's function integral
    /// `-2 i M_0 kappa_rel * int_0^{r_mt} r^2 [g_reg g_irr + f_reg f_irr / c^2 + l(l+1)/(4 c^2 M^2 r^2) g_reg g_irr] dr`.
    pub single_site_integral: Complex64,
}

/// Scalar-relativistic (or non-relativistic) single-site muffin-tin scatterer wrapping
/// an existing [`SphericalMuffinTinPotential`] and nuclear charge `z_atom`.
///
/// Implements [`SingleSiteScatterer`] so it plugs directly into `BrillouinZoneTau` and
/// `cpa::solve_cpa` without modifying any existing KKR or CPA APIs.
#[derive(Clone, Copy, Debug)]
pub struct ScalarRelativisticScatterer<'a> {
    potential: &'a SphericalMuffinTinPotential,
    z_atom: f64,
    mode: ValenceRelativityMode,
}

impl<'a> ScalarRelativisticScatterer<'a> {
    /// Construct a validated scalar-relativistic (or non-relativistic) single-site scatterer.
    ///
    /// Fails closed on `ValenceRelativityMode::FullyRelativistic`, invalid `speed_of_light_au`,
    /// supercritical `z_atom / c >= 1.0`, or `z_atom > 0` on a radial mesh starting at `r_0 == 0.0`.
    pub fn new(
        potential: &'a SphericalMuffinTinPotential,
        z_atom: f64,
        mode: ValenceRelativityMode,
    ) -> Result<Self, KkrError> {
        mode.validate(z_atom)?;
        if z_atom > 0.0 && potential.r_bohr()[0] == 0.0 {
            return Err(KkrError::InvalidInput(format!(
                "nuclear Coulomb potential with z_atom={z_atom} > 0 requires r_bohr[0] > 0"
            )));
        }
        Ok(Self {
            potential,
            z_atom,
            mode,
        })
    }

    #[inline]
    pub fn potential(&self) -> &'a SphericalMuffinTinPotential {
        self.potential
    }

    #[inline]
    pub fn z_atom(&self) -> f64 {
        self.z_atom
    }

    #[inline]
    pub fn mode(&self) -> ValenceRelativityMode {
        self.mode
    }

    /// Solve a single angular-momentum channel `l` at retarded complex energy `z`,
    /// returning `t_l(z)`, complex phase shift `delta_l(z)`, and Jost function `alpha_l(z)`.
    pub fn solve_channel(
        &self,
        l: usize,
        z: ComplexEnergy,
    ) -> Result<ScalarRelativisticChannel, KkrError> {
        let (channel, _) = self.solve_channel_core(l, z, false)?;
        Ok(channel)
    }

    /// Solve a single angular-momentum channel `l` at retarded complex energy `z`,
    /// returning both channel amplitudes and full regular/irregular radial profiles,
    /// relativistic density integrand, Wronskian audit, and sphere integrals.
    pub fn solve_channel_with_profile(
        &self,
        l: usize,
        z: ComplexEnergy,
    ) -> Result<ScalarRelativisticProfile, KkrError> {
        let (_, profile) = self.solve_channel_core(l, z, true)?;
        Ok(profile.expect("profile requested"))
    }

    /// Compute `t_l(z)` for all `l = 0..=lmax`.
    pub fn t_l_channels(&self, z: ComplexEnergy) -> Result<Vec<Complex64>, KkrError> {
        let mut out = Vec::with_capacity(self.potential.lmax() + 1);
        for l in 0..=self.potential.lmax() {
            out.push(self.solve_channel(l, z)?.t_l);
        }
        Ok(out)
    }

    /// Compute the Jost functions `alpha_l(z)` for all `l = 0..=lmax`.
    pub fn jost_alpha_channels(&self, z: ComplexEnergy) -> Result<Vec<Complex64>, KkrError> {
        let mut out = Vec::with_capacity(self.potential.lmax() + 1);
        for l in 0..=self.potential.lmax() {
            out.push(self.solve_channel(l, z)?.jost_alpha);
        }
        Ok(out)
    }

    fn solve_channel_core(
        &self,
        l: usize,
        z: ComplexEnergy,
        want_profile: bool,
    ) -> Result<(ScalarRelativisticChannel, Option<ScalarRelativisticProfile>), KkrError> {
        if l > self.potential.lmax() {
            return Err(KkrError::InvalidInput(format!(
                "requested l={l} exceeds potential lmax={}",
                self.potential.lmax()
            )));
        }
        match self.mode {
            ValenceRelativityMode::NonRelativistic => {
                self.solve_nonrelativistic(l, z, want_profile)
            }
            ValenceRelativityMode::ScalarRelativistic { speed_of_light_au } => {
                self.solve_scalar_relativistic(l, z, speed_of_light_au, want_profile)
            }
            ValenceRelativityMode::FullyRelativistic => {
                self.mode.validate(self.z_atom)?;
                unreachable!("FullyRelativistic rejected by validate")
            }
        }
    }

    fn solve_nonrelativistic(
        &self,
        l: usize,
        z: ComplexEnergy,
        want_profile: bool,
    ) -> Result<(ScalarRelativisticChannel, Option<ScalarRelativisticProfile>), KkrError> {
        let kappa = z.kappa_bohr_inv();
        let m0 = Complex64::new(1.0, 0.0);
        let expected_wronskian = Complex64::new(0.0, 1.0) / (2.0 * m0 * kappa);

        if !want_profile {
            let nr = self.potential.solve_channel(l, z)?;
            let phase_shift = phase_shift_from_t(kappa, nr.t_l)?;
            let channel = ScalarRelativisticChannel {
                l,
                kappa_rel_bohr_inv: kappa,
                free_mass: m0,
                log_deriv_bohr_inv: nr.log_deriv_bohr_inv,
                t_l: nr.t_l,
                phase_shift,
                jost_alpha: nr.jost_alpha,
                frobenius_gamma: (l + 1) as f64,
            };
            return Ok((channel, None));
        }

        let nr = self.potential.solve_channel_with_profile(l, z)?;
        let ch = nr.integrals.channel;
        let phase_shift = phase_shift_from_t(kappa, ch.t_l)?;
        let r_bohr = self.potential.r_bohr();
        let n = r_bohr.len();

        // In the non-relativistic limit M = 1, f_l = (1/2) g'_l.
        let reg_f = numeric_half_radial_deriv(r_bohr, &nr.regular_r);
        let irr_f = numeric_half_radial_deriv(r_bohr, &nr.irregular_h);
        let radial_density_integrand: Vec<Complex64> =
            nr.regular_r.iter().map(|&g| g * g).collect();
        let neg_2i_kappa = Complex64::new(0.0, -2.0) * kappa;
        let mut single_site_density_integrand = vec![Complex64::new(0.0, 0.0); n];
        let mut wronskian = vec![expected_wronskian; n];
        let start_idx = usize::from(r_bohr[0] == 0.0);
        for i in start_idx..n {
            let r = r_bohr[i];
            let r2 = r * r;
            single_site_density_integrand[i] = neg_2i_kappa * nr.r_times_regular_irregular[i] / r;
            wronskian[i] = r2 * (nr.regular_r[i] * irr_f[i] - reg_f[i] * nr.irregular_h[i]);
        }

        let channel = ScalarRelativisticChannel {
            l,
            kappa_rel_bohr_inv: kappa,
            free_mass: m0,
            log_deriv_bohr_inv: ch.log_deriv_bohr_inv,
            t_l: ch.t_l,
            phase_shift,
            jost_alpha: ch.jost_alpha,
            frobenius_gamma: (l + 1) as f64,
        };
        let profile = ScalarRelativisticProfile {
            channel,
            regular_g: nr.regular_r,
            regular_f: reg_f,
            irregular_g: nr.irregular_h,
            irregular_f: irr_f,
            radial_density_integrand,
            single_site_density_integrand,
            wronskian,
            expected_wronskian,
            regular_integral: nr.integrals.regular_integral,
            single_site_integral: nr.integrals.single_site_integral,
        };
        Ok((channel, Some(profile)))
    }

    fn solve_scalar_relativistic(
        &self,
        l: usize,
        z: ComplexEnergy,
        c: f64,
        want_profile: bool,
    ) -> Result<(ScalarRelativisticChannel, Option<ScalarRelativisticProfile>), KkrError> {
        let r_bohr = self.potential.r_bohr();
        let v_ha = self.potential.v_ha();
        let n = r_bohr.len();
        let r_mt = self.potential.r_mt_bohr();

        let inv_c2 = 1.0 / (c * c);
        let inv_2c2 = 0.5 * inv_c2;
        let m0 = Complex64::new(1.0, 0.0) + z.z_ha * inv_2c2;
        let kappa_rel = self.mode.kappa_rel_bohr_inv(z)?;
        let expected_wronskian = Complex64::new(0.0, 1.0) / (2.0 * m0 * kappa_rel);

        let kr = kappa_rel * r_mt;
        let (j_all, dj_all) = spherical_bessel_j_and_deriv(l, kr)?;
        let (h_all, dh_all) = spherical_hankel_plus_and_deriv(l, kr)?;
        let jl = j_all[l];
        let djl_dr = kappa_rel * dj_all[l];
        let hl = h_all[l];
        let dhl_dr = kappa_rel * dh_all[l];

        let p_free_mt = Complex64::new(r_mt, 0.0) * jl;
        let q_free_mt = Complex64::new(r_mt, 0.0) * djl_dr / (2.0 * m0);
        let p_out_mt = Complex64::new(r_mt, 0.0) * hl;
        let q_out_mt = Complex64::new(r_mt, 0.0) * dhl_dr / (2.0 * m0);

        let z_eff = self.z_atom;
        let r_rel = if z_eff > 0.0 { z_eff * inv_2c2 } else { 0.0 };
        let r_switch = 2.0 * r_rel;
        let gamma = if z_eff > 0.0 {
            let arg = ((l * (l + 1) + 1) as f64) - (z_eff / c) * (z_eff / c);
            if arg <= 0.0 {
                return Err(KkrError::InvalidInput(format!(
                    "non-positive Frobenius gamma^2={arg} for l={l}, Z={z_eff}, c={c}"
                )));
            }
            arg.sqrt()
        } else {
            (l + 1) as f64
        };

        // Integrate regular outward solution across all mesh nodes.
        let (start_idx, reg_nodes) = integrate_sr_outward(
            r_bohr, v_ha, z_eff, l, z.z_ha, c, inv_2c2, r_rel, r_switch, gamma,
        )?;

        let mut double_fact = 1.0_f64;
        for k in 0..=l {
            double_fact *= (2 * k + 1) as f64;
        }
        // Normalize so that for V = 0 (Z = 0, y_1(0) = 1), P_norm(r) == r j_l(kappa_rel r)
        // and Jost function alpha_l(z) == 1 identically.
        let pref = kappa_rel.powu(l as u32) / double_fact;
        let (p_mt_raw, q_mt_raw) = reg_nodes[n - 1].to_pq(r_mt, l, gamma);
        let p_mt = pref * p_mt_raw;
        let q_mt = pref * q_mt_raw;

        let num = q_free_mt * p_mt - p_free_mt * q_mt;
        let den = q_out_mt * p_mt - p_out_mt * q_mt;
        if den.norm() == 0.0 {
            return Err(KkrError::SingularMatrix(format!(
                "vanishing scalar-relativistic Hankel matching denominator at l={l}"
            )));
        }

        let neg_i = Complex64::new(0.0, -1.0);
        let t_l = (neg_i / (2.0 * kappa_rel)) * (num / den);
        let jost_alpha = Complex64::new(0.0, -2.0) * m0 * kappa_rel * den;
        let log_deriv_bohr_inv = if p_mt.norm() > 1e-300 {
            (2.0 * m0 * q_mt) / p_mt
        } else {
            Complex64::new(f64::INFINITY, 0.0)
        };
        let phase_shift = phase_shift_from_t(kappa_rel, t_l)?;

        if !t_l.re.is_finite()
            || !t_l.im.is_finite()
            || !jost_alpha.re.is_finite()
            || !jost_alpha.im.is_finite()
        {
            return Err(KkrError::NonFinite(format!(
                "non-finite scalar-relativistic scattering amplitude at l={l}"
            )));
        }

        let channel = ScalarRelativisticChannel {
            l,
            kappa_rel_bohr_inv: kappa_rel,
            free_mass: m0,
            log_deriv_bohr_inv,
            t_l,
            phase_shift,
            jost_alpha,
            frobenius_gamma: gamma,
        };

        if !want_profile {
            return Ok((channel, None));
        }

        // Integrate irregular outgoing solution inward from r_mt down to start_idx.
        let irr_nodes = integrate_sr_inward(
            r_bohr, v_ha, l, z.z_ha, inv_2c2, r_switch, gamma, start_idx, p_out_mt, q_out_mt,
        )?;

        let reg_scale = pref / jost_alpha;
        let ll_over_4c2 = ((l * (l + 1)) as f64) * 0.25 * inv_c2;

        let mut regular_g = vec![Complex64::new(0.0, 0.0); n];
        let mut regular_f = vec![Complex64::new(0.0, 0.0); n];
        let mut irregular_g = vec![Complex64::new(0.0, 0.0); n];
        let mut irregular_f = vec![Complex64::new(0.0, 0.0); n];
        let mut radial_density_integrand = vec![Complex64::new(0.0, 0.0); n];
        let mut single_site_density_integrand = vec![Complex64::new(0.0, 0.0); n];
        let mut wronskian = vec![expected_wronskian; n];
        let mut r2_reg_dens = vec![Complex64::new(0.0, 0.0); n];
        let mut r2_reg_deriv = vec![Complex64::new(0.0, 0.0); n];
        let mut r2_ss_dens = vec![Complex64::new(0.0, 0.0); n];
        let mut r2_ss_deriv = vec![Complex64::new(0.0, 0.0); n];
        let neg_2i_m0_kappa = Complex64::new(0.0, -2.0) * m0 * kappa_rel;
        let ll = (l * (l + 1)) as f64;
        let dv_dr_nodes = if l > 0 {
            Some(compute_dv_dr_rv_lagrange(r_bohr, v_ha))
        } else {
            None
        };

        if start_idx == 1 {
            // Exact origin node r_0 == 0.0 (only permitted when z_eff == 0.0).
            if l == 0 {
                regular_g[0] = reg_scale;
                radial_density_integrand[0] = reg_scale * reg_scale;
            } else if l == 1 {
                let m_origin = Complex64::new(1.0, 0.0) + (z.z_ha - v_ha[0]) * inv_2c2;
                let f0 = reg_scale / (2.0 * m_origin);
                regular_f[0] = f0;
                // At r -> 0 for l=1 bounded V: g_1 ~ reg_scale * r, so (l(l+1)/(4 c^2 M^2 r^2)) g_1^2
                // -> 2 / (4 c^2 M^2) * reg_scale^2, and f_1^2 / c^2 = reg_scale^2 / (4 c^2 M^2).
                radial_density_integrand[0] = f0 * f0 * inv_c2
                    + reg_scale * reg_scale * (ll_over_4c2 / (m_origin * m_origin));
            }
        }

        for i in start_idx..n {
            let r = r_bohr[i];
            let m_r = Complex64::new(1.0, 0.0) + (z.z_ha - v_ha[i]) * inv_2c2;
            let (p_r_raw, q_r_raw) = reg_nodes[i].to_pq(r, l, gamma);
            let p_r = reg_scale * p_r_raw;
            let q_r = reg_scale * q_r_raw;
            let (p_i, q_i) = irr_nodes[i].to_pq(r, l, gamma);

            let g_r = p_r / r;
            let f_r = q_r / r;
            let g_i = p_i / r;
            let f_i = q_i / r;

            let ang_factor = if l == 0 {
                Complex64::new(0.0, 0.0)
            } else {
                Complex64::new(ll_over_4c2 / (r * r), 0.0) / (m_r * m_r)
            };
            let d_ang_dr = if l == 0 {
                Complex64::new(0.0, 0.0)
            } else {
                let dv_dr = dv_dr_nodes.as_ref().expect("allocated for l > 0")[i];
                ang_factor
                    * (Complex64::new(-2.0 / r, 0.0) + Complex64::new(dv_dr * inv_c2, 0.0) / m_r)
            };

            // Exact Koelling-Harmon radial derivatives dP/dr and dQ/dr at mesh node r:
            //   dP/dr = P/r + 2 M(r) Q,
            //   dQ/dr = (l(l+1)/(2 M(r) r^2) + V(r) - z) P - Q/r.
            let inv_r = 1.0 / r;
            let two_m = m_r * 2.0;
            let q_coeff =
                Complex64::new(ll / (r * r), 0.0) / two_m + Complex64::new(v_ha[i], 0.0) - z.z_ha;
            let dp_r = p_r * inv_r + two_m * q_r;
            let dq_r = q_coeff * p_r - q_r * inv_r;
            let dp_i = p_i * inv_r + two_m * q_i;
            let dq_i = q_coeff * p_i - q_i * inv_r;

            let one_plus_ang = Complex64::new(1.0, 0.0) + ang_factor;
            let dens_reg = g_r * g_r * one_plus_ang + f_r * f_r * inv_c2;
            let r2_reg = p_r * p_r * one_plus_ang + q_r * q_r * inv_c2;
            let dr2_reg = (p_r * dp_r * 2.0) * one_plus_ang
                + (p_r * p_r) * d_ang_dr
                + (q_r * dq_r) * (2.0 * inv_c2);
            let r2_ss = p_r * p_i * one_plus_ang + q_r * q_i * inv_c2;
            let dr2_ss = (dp_r * p_i + p_r * dp_i) * one_plus_ang
                + (p_r * p_i) * d_ang_dr
                + (dq_r * q_i + q_r * dq_i) * inv_c2;
            let ss_dens = neg_2i_m0_kappa * r2_ss / (r * r);
            let w_val =
                reg_scale * symplectic_wronskian_reduced(reg_nodes[i], irr_nodes[i], r, l, gamma);

            if !g_r.re.is_finite()
                || !g_r.im.is_finite()
                || !f_r.re.is_finite()
                || !f_r.im.is_finite()
                || !g_i.re.is_finite()
                || !g_i.im.is_finite()
                || !f_i.re.is_finite()
                || !f_i.im.is_finite()
                || !dens_reg.re.is_finite()
                || !dens_reg.im.is_finite()
                || !ss_dens.re.is_finite()
                || !ss_dens.im.is_finite()
                || !w_val.re.is_finite()
                || !w_val.im.is_finite()
            {
                return Err(KkrError::NonFinite(format!(
                    "non-finite scalar-relativistic profile entry at l={l}, i={i}"
                )));
            }

            regular_g[i] = g_r;
            regular_f[i] = f_r;
            irregular_g[i] = g_i;
            irregular_f[i] = f_i;
            radial_density_integrand[i] = dens_reg;
            single_site_density_integrand[i] = ss_dens;
            wronskian[i] = w_val;
            r2_reg_dens[i] = r2_reg;
            r2_reg_deriv[i] = dr2_reg;
            r2_ss_dens[i] = r2_ss;
            r2_ss_deriv[i] = dr2_ss;
        }

        let ss_origin_power = if r_bohr[start_idx] <= r_switch {
            0.0
        } else {
            1.0
        };
        let regular_integral = complex_hermite_integral_with_derivs(
            r_bohr,
            &r2_reg_dens,
            &r2_reg_deriv,
            start_idx,
            2.0 * gamma,
        );
        let ss_raw = complex_hermite_integral_with_derivs(
            r_bohr,
            &r2_ss_dens,
            &r2_ss_deriv,
            start_idx,
            ss_origin_power,
        );
        let single_site_integral = neg_2i_m0_kappa * ss_raw;

        if !regular_integral.re.is_finite()
            || !regular_integral.im.is_finite()
            || !single_site_integral.re.is_finite()
            || !single_site_integral.im.is_finite()
        {
            return Err(KkrError::NonFinite(format!(
                "non-finite scalar-relativistic sphere integral at l={l}"
            )));
        }

        let profile = ScalarRelativisticProfile {
            channel,
            regular_g,
            regular_f,
            irregular_g,
            irregular_f,
            radial_density_integrand,
            single_site_density_integrand,
            wronskian,
            expected_wronskian,
            regular_integral,
            single_site_integral,
        };
        Ok((channel, Some(profile)))
    }
}

impl SingleSiteScatterer for ScalarRelativisticScatterer<'_> {
    fn lmax(&self) -> usize {
        self.potential.lmax()
    }

    fn t_matrix(&self, z: ComplexEnergy) -> Result<SiteTMatrix, KkrError> {
        let t_l = self.t_l_channels(z)?;
        SiteTMatrix::from_spherical_l(&t_l)
    }
}

/// Reduced regular radial state representation (switches seamlessly between inner
/// nuclear `r^gamma` scaling and outer non-relativistic `(r^{l+1}, r^l)` scaling).
#[derive(Clone, Copy, Debug)]
enum RegState {
    /// `U = r^{-gamma} P`, `W = r^{-gamma} Q` (regular and non-stiff for `r <= 2 r_rel`).
    Inner { u: Complex64, w: Complex64 },
    /// `y1 = r^{-(l+1)} P`, `y2 = r^{-l} Q` (regular and non-stiff for `r >= 2 r_rel` or `Z = 0`).
    Outer { y1: Complex64, y2: Complex64 },
}

impl RegState {
    fn to_pq(self, r: f64, l: usize, gamma: f64) -> (Complex64, Complex64) {
        match self {
            Self::Inner { u, w } => {
                let rg = r.powf(gamma);
                (u * rg, w * rg)
            }
            Self::Outer { y1, y2 } => {
                let rl = r.powi(l as i32);
                (y1 * (rl * r), y2 * rl)
            }
        }
    }

    fn is_finite(self) -> bool {
        match self {
            Self::Inner { u, w } => {
                u.re.is_finite() && u.im.is_finite() && w.re.is_finite() && w.im.is_finite()
            }
            Self::Outer { y1, y2 } => {
                y1.re.is_finite() && y1.im.is_finite() && y2.re.is_finite() && y2.im.is_finite()
            }
        }
    }
}

/// Reduced irregular radial state representation (damped strictly inward toward `r -> 0`).
#[derive(Clone, Copy, Debug)]
enum IrrState {
    /// `b1 = r^{gamma} P_irr`, `b2 = r^{gamma} Q_irr` (damped inward for `r <= 2 r_rel`).
    Inner { b1: Complex64, b2: Complex64 },
    /// `a1 = r^l P_irr`, `a2 = r^{l+1} Q_irr` (damped inward for `r >= 2 r_rel` or `Z = 0`).
    Outer { a1: Complex64, a2: Complex64 },
}

impl IrrState {
    fn to_pq(self, r: f64, l: usize, gamma: f64) -> (Complex64, Complex64) {
        match self {
            Self::Inner { b1, b2 } => {
                let inv_rg = r.powf(-gamma);
                (b1 * inv_rg, b2 * inv_rg)
            }
            Self::Outer { a1, a2 } => {
                let rl = r.powi(l as i32);
                (a1 / rl, a2 / (rl * r))
            }
        }
    }

    fn is_finite(self) -> bool {
        match self {
            Self::Inner { b1, b2 } => {
                b1.re.is_finite() && b1.im.is_finite() && b2.re.is_finite() && b2.im.is_finite()
            }
            Self::Outer { a1, a2 } => {
                a1.re.is_finite() && a1.im.is_finite() && a2.re.is_finite() && a2.im.is_finite()
            }
        }
    }
}

/// Compute `P_reg Q_irr - Q_reg P_irr` directly in reduced variables without `r^{+/- gamma}`
/// or `r^{+/- l}` cancellation (falling back to `to_pq` only if a mixed representation occurs).
fn symplectic_wronskian_reduced(
    reg: RegState,
    irr: IrrState,
    r: f64,
    l: usize,
    gamma: f64,
) -> Complex64 {
    match (reg, irr) {
        (RegState::Inner { u, w }, IrrState::Inner { b1, b2 }) => u * b2 - w * b1,
        (RegState::Outer { y1, y2 }, IrrState::Outer { a1, a2 }) => y1 * a2 - y2 * a1,
        _ => {
            let (pr, qr) = reg.to_pq(r, l, gamma);
            let (pi, qi) = irr.to_pq(r, l, gamma);
            pr * qi - qr * pi
        }
    }
}

/// Compute complex phase shift `delta_l = (1 / (2 i)) ln(1 - 4 i kappa_rel t_l)`.
fn phase_shift_from_t(kappa_rel: Complex64, t_l: Complex64) -> Result<Complex64, KkrError> {
    let s_l = Complex64::new(1.0, 0.0) - Complex64::new(0.0, 4.0) * kappa_rel * t_l;
    if s_l.norm() == 0.0 {
        return Err(KkrError::SingularMatrix(
            "vanishing S-matrix element 1 - 4 i kappa_rel t_l".into(),
        ));
    }
    let delta = s_l.ln() / Complex64::new(0.0, 2.0);
    if !delta.re.is_finite() || !delta.im.is_finite() {
        return Err(KkrError::NonFinite(
            "non-finite scalar-relativistic phase shift".into(),
        ));
    }
    Ok(delta)
}

/// Exact Frobenius series for nuclear Coulomb potential `V(r) = -Z / r + a0` at `r <= 0.05 r_rel`:
/// `P(r) = r^gamma sum_{k=0}^N p_k r^k`, `Q(r) = r^gamma sum_{k=0}^N q_k r^k`.
fn frobenius_coulomb_uw(
    l: usize,
    z_eff: f64,
    a0: f64,
    z: Complex64,
    c: f64,
    gamma: f64,
    r: f64,
) -> (Complex64, Complex64) {
    let alpha = z_eff / (c * c);
    let m_c = Complex64::new(1.0, 0.0) + (z - a0) * (0.5 / (c * c));
    let ll = (l * (l + 1)) as f64;

    let mut p = [Complex64::new(0.0, 0.0); FROBENIUS_ORDER + 1];
    let mut q = [Complex64::new(0.0, 0.0); FROBENIUS_ORDER + 1];
    p[0] = Complex64::new(1.0, 0.0);
    q[0] = Complex64::new((gamma - 1.0) / alpha, 0.0);

    let c0 = Complex64::new(ll - alpha * z_eff, 0.0);
    let c1 = Complex64::new(alpha, 0.0) * (Complex64::new(a0, 0.0) - z)
        - m_c * Complex64::new(2.0 * z_eff, 0.0);
    let c2 = m_c * Complex64::new(2.0, 0.0) * (Complex64::new(a0, 0.0) - z);

    for k in 1..=FROBENIUS_ORDER {
        let g = gamma + (k as f64);
        let rhs1 = m_c * 2.0 * q[k - 1];
        let p_km2 = if k >= 2 {
            p[k - 2]
        } else {
            Complex64::new(0.0, 0.0)
        };
        let rhs2 = c1 * p[k - 1] + c2 * p_km2 - m_c * (2.0 * g) * q[k - 1];
        let det = alpha * (k as f64) * (2.0 * gamma + (k as f64));
        p[k] = (alpha * (g + 1.0) * rhs1 + alpha * rhs2) / det;
        q[k] = (c0 * rhs1 + (g - 1.0) * rhs2) / det;
    }

    let mut u = Complex64::new(0.0, 0.0);
    let mut w = Complex64::new(0.0, 0.0);
    let mut rk = 1.0_f64;
    for k in 0..=FROBENIUS_ORDER {
        u += p[k] * rk;
        w += q[k] * rk;
        rk *= r;
    }
    (u, w)
}

/// Exact Frobenius series for bounded potential `V(r) = v0 + v1 * r` (`Z = 0`):
/// `y1(r) = r^{-(l+1)} P(r) = sum a_k r^k`, `y2(r) = r^{-l} Q(r) = sum b_k r^k`.
fn frobenius_bounded_y(
    l: usize,
    v0: f64,
    v1: f64,
    z: Complex64,
    inv_2c2: f64,
    r: f64,
) -> (Complex64, Complex64) {
    let m_c = Complex64::new(1.0, 0.0) + (z - v0) * inv_2c2;
    let m1 = -v1 * inv_2c2;
    let two_m_c = m_c * 2.0;
    let two_m1 = Complex64::new(2.0 * m1, 0.0);
    let ll = (l * (l + 1)) as f64;

    let d2 = two_m_c * (Complex64::new(v0, 0.0) - z);
    let d3 = two_m_c * Complex64::new(v1, 0.0) + two_m1 * (Complex64::new(v0, 0.0) - z);
    let d4 = two_m1 * Complex64::new(v1, 0.0);

    let mut a = [Complex64::new(0.0, 0.0); FROBENIUS_ORDER + 1];
    let mut b = [Complex64::new(0.0, 0.0); FROBENIUS_ORDER + 1];
    a[0] = Complex64::new(1.0, 0.0);
    b[0] = Complex64::new(l as f64, 0.0) / two_m_c;

    for k in 1..=FROBENIUS_ORDER {
        let kf = k as f64;
        let lf = l as f64;
        let rhs1 = two_m1 * b[k - 1];
        let mut rhs2 = -two_m1 * (kf + lf) * b[k - 1];
        if k >= 2 {
            rhs2 += d2 * a[k - 2];
        }
        if k >= 3 {
            rhs2 += d3 * a[k - 3];
        }
        if k >= 4 {
            rhs2 += d4 * a[k - 4];
        }
        let det = two_m_c * (kf * (kf + 2.0 * lf + 1.0));
        a[k] = (two_m_c * (kf + lf + 1.0) * rhs1 + two_m_c * rhs2) / det;
        b[k] = (Complex64::new(ll, 0.0) * rhs1 + (kf + lf) * rhs2) / det;
    }

    let mut y1 = Complex64::new(0.0, 0.0);
    let mut y2 = Complex64::new(0.0, 0.0);
    let mut rk = 1.0_f64;
    for k in 0..=FROBENIUS_ORDER {
        y1 += a[k] * rk;
        y2 += b[k] * rk;
        rk *= r;
    }
    (y1, y2)
}

#[allow(clippy::too_many_arguments)]
fn integrate_sr_outward(
    r_bohr: &[f64],
    v_ha: &[f64],
    z_eff: f64,
    l: usize,
    z: Complex64,
    c: f64,
    inv_2c2: f64,
    r_rel: f64,
    r_switch: f64,
    gamma: f64,
) -> Result<(usize, Vec<RegState>), KkrError> {
    let n = r_bohr.len();
    let mut nodes = vec![
        RegState::Outer {
            y1: Complex64::new(0.0, 0.0),
            y2: Complex64::new(0.0, 0.0),
        };
        n
    ];

    let (start_idx, mut state) = if z_eff > 0.0 {
        let r0 = r_bohr[0];
        let a0 = v_ha[0] + z_eff / r0;
        let v_inner = |r: f64| -z_eff / r + a0;
        if r0 <= r_switch {
            let r_init = r0.min(0.02 * r_rel);
            let (mut u, mut w) = frobenius_coulomb_uw(l, z_eff, a0, z, c, gamma, r_init);
            if r_init < r0 {
                (u, w) = rk4_uw_outward(u, w, r_init, r0, l, z, inv_2c2, gamma, v_inner);
            }
            (0usize, RegState::Inner { u, w })
        } else if r_switch > 1e-12 * r0 {
            let r_init = 0.02 * r_rel;
            let (u0, w0) = frobenius_coulomb_uw(l, z_eff, a0, z, c, gamma, r_init);
            let (u_sw, w_sw) =
                rk4_uw_outward(u0, w0, r_init, r_switch, l, z, inv_2c2, gamma, v_inner);
            let y1_sw = u_sw * r_switch.powf(gamma - ((l + 1) as f64));
            let y2_sw = w_sw * r_switch.powf(gamma - (l as f64));
            let (y1, y2) = rk4_y_outward(y1_sw, y2_sw, r_switch, r0, l, z, inv_2c2, v_inner);
            (0usize, RegState::Outer { y1, y2 })
        } else {
            // Ultra-large c limit (r_rel < 5e-13 * r_0): relativistic mass at r_0 differs from
            // 1 by < 5e-13, so exact non-relativistic Coulomb Frobenius at r_0 is accurate to ~1e-13.
            let (y1, y2) = frobenius_nr_coulomb_y(l, z_eff, a0, z, inv_2c2, r0);
            (0usize, RegState::Outer { y1, y2 })
        }
    } else if r_bohr[0] == 0.0 {
        let r1 = r_bohr[1];
        let v0 = v_ha[0];
        let v1 = (v_ha[1] - v0) / r1;
        let (y1, y2) = frobenius_bounded_y(l, v0, v1, z, inv_2c2, r1);
        (1usize, RegState::Outer { y1, y2 })
    } else {
        let r0 = r_bohr[0];
        let r1 = r_bohr[1];
        let v1 = (v_ha[1] - v_ha[0]) / (r1 - r0);
        let v0 = v_ha[0] - v1 * r0;
        let (y1, y2) = frobenius_bounded_y(l, v0, v1, z, inv_2c2, r0);
        (0usize, RegState::Outer { y1, y2 })
    };

    nodes[start_idx] = state;

    for i in start_idx..(n - 1) {
        let ra = r_bohr[i];
        let rb = r_bohr[i + 1];
        let v_panel = |r: f64| interp_v_rv_lagrange(r_bohr, v_ha, i, r);

        state = match state {
            RegState::Inner { u, w } => {
                if rb <= r_switch {
                    let (u2, w2) = rk4_uw_outward(u, w, ra, rb, l, z, inv_2c2, gamma, v_panel);
                    RegState::Inner { u: u2, w: w2 }
                } else {
                    let (u_sw, w_sw) =
                        rk4_uw_outward(u, w, ra, r_switch, l, z, inv_2c2, gamma, v_panel);
                    let y1_sw = u_sw * r_switch.powf(gamma - ((l + 1) as f64));
                    let y2_sw = w_sw * r_switch.powf(gamma - (l as f64));
                    let (y1, y2) =
                        rk4_y_outward(y1_sw, y2_sw, r_switch, rb, l, z, inv_2c2, v_panel);
                    RegState::Outer { y1, y2 }
                }
            }
            RegState::Outer { y1, y2 } => {
                let (y1_n, y2_n) = rk4_y_outward(y1, y2, ra, rb, l, z, inv_2c2, v_panel);
                RegState::Outer { y1: y1_n, y2: y2_n }
            }
        };
        if !state.is_finite() {
            return Err(KkrError::NonFinite(format!(
                "scalar-relativistic outward RK4 overflowed at l={l}, i={i}"
            )));
        }
        nodes[i + 1] = state;
    }

    Ok((start_idx, nodes))
}

#[allow(clippy::too_many_arguments)]
fn integrate_sr_inward(
    r_bohr: &[f64],
    v_ha: &[f64],
    l: usize,
    z: Complex64,
    inv_2c2: f64,
    r_switch: f64,
    gamma: f64,
    start_idx: usize,
    p_out_mt: Complex64,
    q_out_mt: Complex64,
) -> Result<Vec<IrrState>, KkrError> {
    let n = r_bohr.len();
    let r_mt = r_bohr[n - 1];
    let mut nodes = vec![
        IrrState::Outer {
            a1: Complex64::new(0.0, 0.0),
            a2: Complex64::new(0.0, 0.0),
        };
        n
    ];

    let mut state = if r_mt <= r_switch {
        let rg = r_mt.powf(gamma);
        IrrState::Inner {
            b1: p_out_mt * rg,
            b2: q_out_mt * rg,
        }
    } else {
        let rl = r_mt.powi(l as i32);
        IrrState::Outer {
            a1: p_out_mt * rl,
            a2: q_out_mt * (rl * r_mt),
        }
    };
    nodes[n - 1] = state;

    for i in (start_idx..(n - 1)).rev() {
        let ra = r_bohr[i];
        let rb = r_bohr[i + 1];
        let v_panel = |r: f64| interp_v_rv_lagrange(r_bohr, v_ha, i, r);

        state = match state {
            IrrState::Outer { a1, a2 } => {
                if ra > r_switch || r_switch == 0.0 {
                    let (a1_n, a2_n) = rk4_a_inward(a1, a2, ra, rb, l, z, inv_2c2, v_panel);
                    IrrState::Outer { a1: a1_n, a2: a2_n }
                } else {
                    let (a1_sw, a2_sw) = if rb > r_switch {
                        rk4_a_inward(a1, a2, r_switch, rb, l, z, inv_2c2, v_panel)
                    } else {
                        (a1, a2)
                    };
                    let b1_sw = a1_sw * r_switch.powf(gamma - (l as f64));
                    let b2_sw = a2_sw * r_switch.powf(gamma - ((l + 1) as f64));
                    let (b1, b2) = if r_switch > ra {
                        rk4_b_inward(b1_sw, b2_sw, ra, r_switch, l, z, inv_2c2, gamma, v_panel)
                    } else {
                        (b1_sw, b2_sw)
                    };
                    IrrState::Inner { b1, b2 }
                }
            }
            IrrState::Inner { b1, b2 } => {
                let (b1_n, b2_n) = rk4_b_inward(b1, b2, ra, rb, l, z, inv_2c2, gamma, v_panel);
                IrrState::Inner { b1: b1_n, b2: b2_n }
            }
        };
        if !state.is_finite() {
            return Err(KkrError::NonFinite(format!(
                "scalar-relativistic inward RK4 overflowed at l={l}, i={i}"
            )));
        }
        nodes[i] = state;
    }

    Ok(nodes)
}

/// Non-relativistic Coulomb Frobenius initialization at `r_0` used only in the extreme
/// `r_rel < 5e-13 * r_0` (`c -> inf`) limit where `M(r_0) - 1 < 5e-13`.
fn frobenius_nr_coulomb_y(
    l: usize,
    z_eff: f64,
    a0: f64,
    z: Complex64,
    inv_2c2: f64,
    r0: f64,
) -> (Complex64, Complex64) {
    let shift = Complex64::new(a0, 0.0) - z;
    let c1 = Complex64::new(-z_eff / ((l + 1) as f64), 0.0);
    let c2 = (Complex64::new(-z_eff, 0.0) * c1 + shift) / ((2 * l + 3) as f64);
    let c3 = (Complex64::new(-z_eff, 0.0) * c2 + shift * c1) / (3.0 * ((l + 2) as f64));
    let c4 = (Complex64::new(-z_eff, 0.0) * c3 + shift * c2) / (2.0 * ((2 * l + 5) as f64));
    let r2 = r0 * r0;
    let r3 = r2 * r0;
    let r4 = r2 * r2;
    let y1 = Complex64::new(1.0, 0.0) + c1 * r0 + c2 * r2 + c3 * r3 + c4 * r4;
    let dy1_dx = c1 * r0 + 2.0 * c2 * r2 + 3.0 * c3 * r3 + 4.0 * c4 * r4;
    let m0 = Complex64::new(1.0, 0.0) + (z - (-z_eff / r0 + a0)) * inv_2c2;
    let y2 = (Complex64::new(l as f64, 0.0) * y1 + dy1_dx) / (2.0 * m0);
    (y1, y2)
}

#[allow(clippy::too_many_arguments)]
fn rk4_uw_outward<F: Fn(f64) -> f64>(
    mut u: Complex64,
    mut w: Complex64,
    ra: f64,
    rb: f64,
    l: usize,
    z: Complex64,
    inv_2c2: f64,
    gamma: f64,
    v_fn: F,
) -> (Complex64, Complex64) {
    let xa = ra.ln();
    let xb = rb.ln();
    let dx_total = xb - xa;
    let ll = (l * (l + 1)) as f64;
    let omega = (2.0 * gamma).max(4.0);
    let n_sub = ((omega * dx_total) / 0.006).ceil().max(1.0) as usize;
    let h = dx_total / (n_sub as f64);

    let rhs = |x: f64, uu: Complex64, ww: Complex64| -> (Complex64, Complex64) {
        let r = x.exp();
        let vr = v_fn(r);
        let two_r_m = (Complex64::new(1.0, 0.0) + (z - vr) * inv_2c2) * (2.0 * r);
        let du = Complex64::new(1.0 - gamma, 0.0) * uu + two_r_m * ww;
        let dw = (Complex64::new(ll, 0.0) / two_r_m + (Complex64::new(vr, 0.0) - z) * r) * uu
            - Complex64::new(1.0 + gamma, 0.0) * ww;
        (du, dw)
    };

    for sub in 0..n_sub {
        let x0 = xa + (sub as f64) * h;
        let xm = x0 + 0.5 * h;
        let x1 = if sub + 1 == n_sub { xb } else { x0 + h };
        let (k1u, k1w) = rhs(x0, u, w);
        let (k2u, k2w) = rhs(xm, u + k1u * (0.5 * h), w + k1w * (0.5 * h));
        let (k3u, k3w) = rhs(xm, u + k2u * (0.5 * h), w + k2w * (0.5 * h));
        let (k4u, k4w) = rhs(x1, u + k3u * h, w + k3w * h);
        u += (k1u + k2u * 2.0 + k3u * 2.0 + k4u) * (h / 6.0);
        w += (k1w + k2w * 2.0 + k3w * 2.0 + k4w) * (h / 6.0);
    }
    (u, w)
}

#[allow(clippy::too_many_arguments)]
fn rk4_y_outward<F: Fn(f64) -> f64>(
    mut y1: Complex64,
    mut y2: Complex64,
    ra: f64,
    rb: f64,
    l: usize,
    z: Complex64,
    inv_2c2: f64,
    v_fn: F,
) -> (Complex64, Complex64) {
    let xa = ra.ln();
    let xb = rb.ln();
    let dx_total = xb - xa;
    let lf = l as f64;
    let lp1 = (l + 1) as f64;
    let ll = lf * lp1;
    let v_mag = v_fn(ra).abs().max(v_fn(rb).abs());
    let omega_pot = (2.0 * rb * rb * (v_mag + z.norm())).sqrt();
    let omega = ((2 * l + 1) as f64).max(2.0).max(omega_pot);
    let n_sub = ((omega * dx_total) / 0.004).ceil().max(1.0) as usize;
    let h = dx_total / (n_sub as f64);

    let rhs = |x: f64, u: Complex64, v: Complex64| -> (Complex64, Complex64) {
        let r = x.exp();
        let vr = v_fn(r);
        let two_m = (Complex64::new(1.0, 0.0) + (z - vr) * inv_2c2) * 2.0;
        let du = -u * lf + two_m * v;
        let dv = -v * lp1
            + (Complex64::new(ll, 0.0) / two_m + (Complex64::new(vr, 0.0) - z) * (r * r)) * u;
        (du, dv)
    };

    for sub in 0..n_sub {
        let x0 = xa + (sub as f64) * h;
        let xm = x0 + 0.5 * h;
        let x1 = if sub + 1 == n_sub { xb } else { x0 + h };
        let (k1u, k1v) = rhs(x0, y1, y2);
        let (k2u, k2v) = rhs(xm, y1 + k1u * (0.5 * h), y2 + k1v * (0.5 * h));
        let (k3u, k3v) = rhs(xm, y1 + k2u * (0.5 * h), y2 + k2v * (0.5 * h));
        let (k4u, k4v) = rhs(x1, y1 + k3u * h, y2 + k3v * h);
        y1 += (k1u + k2u * 2.0 + k3u * 2.0 + k4u) * (h / 6.0);
        y2 += (k1v + k2v * 2.0 + k3v * 2.0 + k4v) * (h / 6.0);
    }
    (y1, y2)
}

#[allow(clippy::too_many_arguments)]
fn rk4_a_inward<F: Fn(f64) -> f64>(
    mut a1: Complex64,
    mut a2: Complex64,
    ra: f64,
    rb: f64,
    l: usize,
    z: Complex64,
    inv_2c2: f64,
    v_fn: F,
) -> (Complex64, Complex64) {
    let xa = ra.ln();
    let xb = rb.ln();
    let dt_total = xb - xa;
    let lf = l as f64;
    let lp1 = (l + 1) as f64;
    let ll = lf * lp1;
    let v_mag = v_fn(ra).abs().max(v_fn(rb).abs());
    let omega_pot = (2.0 * rb * rb * (v_mag + z.norm())).sqrt();
    let omega = ((2 * l + 1) as f64).max(2.0).max(omega_pot);
    let n_sub = ((omega * dt_total) / 0.004).ceil().max(1.0) as usize;
    let h = dt_total / (n_sub as f64);

    let rhs = |x: f64, u1: Complex64, u2: Complex64| -> (Complex64, Complex64) {
        let r = x.exp();
        let vr = v_fn(r);
        let two_m = (Complex64::new(1.0, 0.0) + (z - vr) * inv_2c2) * 2.0;
        let da1 = -u1 * lp1 - two_m * u2;
        let da2 = -u2 * lf
            - (Complex64::new(ll, 0.0) / two_m + (Complex64::new(vr, 0.0) - z) * (r * r)) * u1;
        (da1, da2)
    };

    for sub in 0..n_sub {
        let x0 = xb - (sub as f64) * h;
        let xm = x0 - 0.5 * h;
        let x1 = if sub + 1 == n_sub { xa } else { x0 - h };
        let (k1a, k1b) = rhs(x0, a1, a2);
        let (k2a, k2b) = rhs(xm, a1 + k1a * (0.5 * h), a2 + k1b * (0.5 * h));
        let (k3a, k3b) = rhs(xm, a1 + k2a * (0.5 * h), a2 + k2b * (0.5 * h));
        let (k4a, k4b) = rhs(x1, a1 + k3a * h, a2 + k3b * h);
        a1 += (k1a + k2a * 2.0 + k3a * 2.0 + k4a) * (h / 6.0);
        a2 += (k1b + k2b * 2.0 + k3b * 2.0 + k4b) * (h / 6.0);
    }
    (a1, a2)
}

#[allow(clippy::too_many_arguments)]
fn rk4_b_inward<F: Fn(f64) -> f64>(
    mut b1: Complex64,
    mut b2: Complex64,
    ra: f64,
    rb: f64,
    l: usize,
    z: Complex64,
    inv_2c2: f64,
    gamma: f64,
    v_fn: F,
) -> (Complex64, Complex64) {
    let xa = ra.ln();
    let xb = rb.ln();
    let dt_total = xb - xa;
    let ll = (l * (l + 1)) as f64;
    let omega = (2.0 * gamma).max(4.0);
    let n_sub = ((omega * dt_total) / 0.006).ceil().max(1.0) as usize;
    let h = dt_total / (n_sub as f64);

    let rhs = |x: f64, u1: Complex64, u2: Complex64| -> (Complex64, Complex64) {
        let r = x.exp();
        let vr = v_fn(r);
        let two_r_m = (Complex64::new(1.0, 0.0) + (z - vr) * inv_2c2) * (2.0 * r);
        let db1 = -u1 * (gamma + 1.0) - two_r_m * u2;
        let db2 = -u2 * (gamma - 1.0)
            - (Complex64::new(ll, 0.0) / two_r_m + (Complex64::new(vr, 0.0) - z) * r) * u1;
        (db1, db2)
    };

    for sub in 0..n_sub {
        let x0 = xb - (sub as f64) * h;
        let xm = x0 - 0.5 * h;
        let x1 = if sub + 1 == n_sub { xa } else { x0 - h };
        let (k1a, k1b) = rhs(x0, b1, b2);
        let (k2a, k2b) = rhs(xm, b1 + k1a * (0.5 * h), b2 + k1b * (0.5 * h));
        let (k3a, k3b) = rhs(xm, b1 + k2a * (0.5 * h), b2 + k2b * (0.5 * h));
        let (k4a, k4b) = rhs(x1, b1 + k3a * h, b2 + k3b * h);
        b1 += (k1a + k2a * 2.0 + k3a * 2.0 + k4a) * (h / 6.0);
        b2 += (k1b + k2b * 2.0 + k3b * 2.0 + k4b) * (h / 6.0);
    }
    (b1, b2)
}

/// Interpolate `V(r)` on interval `[r_bohr[seg_idx], r_bohr[seg_idx + 1]]` using
/// 4-point Lagrange interpolation of smooth `r * V(r)` (exact for constant potentials
/// and Coulomb `-Z / r + a0 + a1 r + a2 r^2`, matching `scattering.rs::interp_v`).
fn interp_v_rv_lagrange(r_bohr: &[f64], v_ha: &[f64], seg_idx: usize, r: f64) -> f64 {
    let n = r_bohr.len();
    if n < 4 {
        let r0 = r_bohr[seg_idx];
        let r1 = r_bohr[seg_idx + 1];
        let t = (r - r0) / (r1 - r0);
        return v_ha[seg_idx] * (1.0 - t) + v_ha[seg_idx + 1] * t;
    }
    let i0 = seg_idx.saturating_sub(1).min(n - 4);
    let rs = [r_bohr[i0], r_bohr[i0 + 1], r_bohr[i0 + 2], r_bohr[i0 + 3]];
    let fs = [
        rs[0] * v_ha[i0],
        rs[1] * v_ha[i0 + 1],
        rs[2] * v_ha[i0 + 2],
        rs[3] * v_ha[i0 + 3],
    ];
    let mut rv = 0.0_f64;
    for a in 0..4 {
        let mut basis = 1.0_f64;
        for b in 0..4 {
            if a != b {
                basis *= (r - rs[b]) / (rs[a] - rs[b]);
            }
        }
        rv += fs[a] * basis;
    }
    rv / r
}

/// Compute smooth radial derivative `dV/dr` via 4-point Lagrange differentiation of
/// `g(r) = r * V(r)` (exact for Coulomb `-Z/r + a0` and constant potentials).
fn compute_dv_dr_rv_lagrange(r: &[f64], v: &[f64]) -> Vec<f64> {
    let n = r.len();
    let mut out = vec![0.0_f64; n];
    if n < 3 {
        return out;
    }
    let rv: Vec<f64> = r.iter().zip(v.iter()).map(|(&ri, &vi)| ri * vi).collect();
    let stencil_len = n.min(4);
    for i in 0..n {
        if r[i] <= 0.0 {
            continue;
        }
        let win = i.saturating_sub(1).min(n - stencil_len);
        let rk = r[i];
        let mut d_rv = 0.0_f64;
        let mut diag = 0.0_f64;
        for j in win..(win + stencil_len) {
            if j == i {
                continue;
            }
            let mut num = 1.0_f64;
            let mut den = 1.0_f64;
            for m in win..(win + stencil_len) {
                if m == j {
                    continue;
                }
                den *= r[j] - r[m];
                if m != i {
                    num *= rk - r[m];
                }
            }
            let coeff = num / den;
            d_rv += rv[j] * coeff;
            diag -= coeff;
        }
        d_rv += rv[i] * diag;
        out[i] = (d_rv - v[i]) / rk;
    }
    out
}

/// 4th-order cubic Hermite radial integral of a complex function `f(r)` over `[0, r_mt]`
/// using exact nodal derivatives `fp[i] = df/dr(r_i)` and a 2-term analytic power-law
/// origin tail `f(r) ~ A r^p + B r^{p+1}` over `[0, r_{start_idx}]`.
fn complex_hermite_integral_with_derivs(
    r: &[f64],
    f: &[Complex64],
    fp: &[Complex64],
    start_idx: usize,
    origin_power: f64,
) -> Complex64 {
    let r_start = r[start_idx];
    let mut sum = if r_start > 0.0 {
        let p = origin_power;
        let f_s = f[start_idx];
        let rfp_s = fp[start_idx] * r_start;
        (f_s * (2.0 / (p + 2.0)) - rfp_s / ((p + 1.0) * (p + 2.0))) * r_start
    } else {
        Complex64::new(0.0, 0.0)
    };
    let n = r.len();
    for i in start_idx..(n - 1) {
        let dr = r[i + 1] - r[i];
        let dr2_over_12 = (dr * dr) / 12.0;
        sum += (f[i] + f[i + 1]) * (0.5 * dr) + (fp[i] - fp[i + 1]) * dr2_over_12;
    }
    sum
}

/// 3-point Lagrange estimate of `(1/2) dg/dr` used to populate `regular_f`/`irregular_f`
/// when delegating `ValenceRelativityMode::NonRelativistic` to `SphericalMuffinTinPotential`.
fn numeric_half_radial_deriv(r: &[f64], g: &[Complex64]) -> Vec<Complex64> {
    let n = r.len();
    let mut out = vec![Complex64::new(0.0, 0.0); n];
    if n < 3 {
        return out;
    }
    let start = usize::from(r[0] == 0.0);
    if start == 0 {
        let h1 = r[1] - r[0];
        let h2 = r[2] - r[0];
        let h12 = r[2] - r[1];
        out[0] = (g[0] * (-(h1 + h2) / (h1 * h2)) + g[1] * (h2 / (h1 * h12))
            - g[2] * (h1 / (h2 * h12)))
            * 0.5;
    } else if n >= 4 {
        let h1 = r[2] - r[1];
        let h2 = r[3] - r[1];
        let h12 = r[3] - r[2];
        out[1] = (g[1] * (-(h1 + h2) / (h1 * h2)) + g[2] * (h2 / (h1 * h12))
            - g[3] * (h1 / (h2 * h12)))
            * 0.5;
    }
    for i in (start + 1)..(n - 1) {
        let hl = r[i] - r[i - 1];
        let hr = r[i + 1] - r[i];
        let h = hl + hr;
        let dg = ((g[i + 1] - g[i]) / hr) * (hl / h) + ((g[i] - g[i - 1]) / hl) * (hr / h);
        out[i] = dg * 0.5;
    }
    let h1 = r[n - 1] - r[n - 2];
    let h2 = r[n - 1] - r[n - 3];
    let h12 = r[n - 2] - r[n - 3];
    out[n - 1] = (g[n - 1] * ((h1 + h2) / (h1 * h2)) - g[n - 2] * (h2 / (h1 * h12))
        + g[n - 3] * (h1 / (h2 * h12)))
        * 0.5;
    out
}
