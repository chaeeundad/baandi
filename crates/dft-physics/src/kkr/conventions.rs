//! Frozen conventions and shared scattering interface for the Week-1 KKR-CPA
//! feasibility spike (Issue #221).
//!
//! All internal quantities use Hartree atomic units (Bohr, Hartree; `1 Ha = 2 Ry`,
//! kinetic energy `-1/2 nabla^2`, free-electron wavevector `kappa = sqrt(2 z)`
//! with `Im(kappa) > 0` in the upper half-plane `Im(z) > 0`). Conversion to/from
//! Rydberg units (used by external reference JuKKR) happens exclusively at I/O
//! boundaries through the explicit helpers below.

use num_complex::Complex64;
use thiserror::Error;

/// Hartree per Rydberg (`1 Ry = 0.5 Ha`).
pub const HA_PER_RY: f64 = 0.5;
/// Rydberg per Hartree (`1 Ha = 2.0 Ry`).
pub const RY_PER_HA: f64 = 2.0;

/// Convert energy in Rydberg to Hartree.
#[inline]
pub fn ry_to_ha(e_ry: f64) -> f64 {
    e_ry * HA_PER_RY
}

/// Convert energy in Hartree to Rydberg.
#[inline]
pub fn ha_to_ry(e_ha: f64) -> f64 {
    e_ha * RY_PER_HA
}

/// Convert DOS in `states / (Ha * cell)` to `states / (Ry * cell)`.
#[inline]
pub fn dos_per_ha_to_per_ry(dos_per_ha: f64) -> f64 {
    dos_per_ha * HA_PER_RY
}

/// Convert complex energy `z` in Rydberg to Hartree.
#[inline]
pub fn complex_ry_to_ha(z_ry: Complex64) -> Complex64 {
    Complex64::new(z_ry.re * HA_PER_RY, z_ry.im * HA_PER_RY)
}

/// Spin degeneracy convention for DOS normalization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpinNormalization {
    /// Nonmagnetic spin-summed DOS (factor 2.0, states / (Ha * primitive cell)).
    NonmagneticSpinSummed,
    /// Per-spin-channel DOS (factor 1.0, states / (Ha * spin * primitive cell)).
    PerSpin,
}

impl SpinNormalization {
    #[inline]
    pub fn factor(self) -> f64 {
        match self {
            Self::NonmagneticSpinSummed => 2.0,
            Self::PerSpin => 1.0,
        }
    }
}

/// Frozen basis, channel-order, energy-zero, and normalization metadata.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KkrConventions {
    /// Maximum angular momentum `lmax` (`lmmax = (lmax + 1)^2`).
    pub lmax: usize,
    /// Interstitial muffin-tin energy zero in Hartree (energies `z` are measured
    /// relative to `v_mtz_ha`; never shifted post-hoc after comparison).
    pub v_mtz_ha: f64,
    /// DOS spin-degeneracy normalization.
    pub spin: SpinNormalization,
}

impl KkrConventions {
    pub fn new(lmax: usize, v_mtz_ha: f64, spin: SpinNormalization) -> Result<Self, KkrError> {
        if !v_mtz_ha.is_finite() {
            return Err(KkrError::InvalidInput("v_mtz_ha must be finite".into()));
        }
        Ok(Self {
            lmax,
            v_mtz_ha,
            spin,
        })
    }

    #[inline]
    pub fn lmmax(&self) -> usize {
        lmmax_for(self.lmax)
    }
}

/// Total `(l, m)` channel dimension `(lmax + 1)^2`.
#[inline]
pub const fn lmmax_for(lmax: usize) -> usize {
    (lmax + 1) * (lmax + 1)
}

/// Canonical channel index for real spherical harmonic `Y_{lm}`:
/// `l = 0..=lmax`, `m = -l..=l`, `idx = l^2 + (l + m)`.
#[inline]
pub fn lm_index(l: usize, m: isize) -> Result<usize, KkrError> {
    let li = l as isize;
    if m < -li || m > li {
        return Err(KkrError::InvalidInput(format!(
            "invalid magnetic quantum number m={m} for l={l}"
        )));
    }
    Ok(l * l + (li + m) as usize)
}

/// Inverse mapping from flat channel index `lm` to `(l, m)`.
#[inline]
pub fn index_to_lm(lm: usize) -> (usize, isize) {
    let l = (lm as f64).sqrt().floor() as usize;
    let m = (lm - l * l) as isize - l as isize;
    (l, m)
}

/// Complex energy `z = E + i * eta` in Hartree relative to muffin-tin zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ComplexEnergy {
    pub z_ha: Complex64,
}

impl ComplexEnergy {
    /// Construct a complex energy in the upper half-plane (`eta > 0` required
    /// for retarded Green's function causality).
    pub fn retarded_ha(e_ha: f64, eta_ha: f64) -> Result<Self, KkrError> {
        if !e_ha.is_finite() || !eta_ha.is_finite() || eta_ha <= 0.0 {
            return Err(KkrError::InvalidInput(format!(
                "retarded complex energy requires finite E and eta > 0, got ({e_ha}, {eta_ha})"
            )));
        }
        Ok(Self {
            z_ha: Complex64::new(e_ha, eta_ha),
        })
    }

    /// Construct from Rydberg values `(E_Ry, eta_Ry)` converting to Hartree.
    pub fn retarded_ry(e_ry: f64, eta_ry: f64) -> Result<Self, KkrError> {
        Self::retarded_ha(ry_to_ha(e_ry), ry_to_ha(eta_ry))
    }

    /// Free-electron wavevector `kappa = sqrt(2 z)` in `Bohr^-1`, choosing the
    /// physical branch with `Im(kappa) > 0` for `Im(z) > 0`.
    pub fn kappa_bohr_inv(&self) -> Complex64 {
        let k = (self.z_ha * 2.0).sqrt();
        if k.im < 0.0 { -k } else { k }
    }
}

/// Single-site scattering t-matrix in the canonical real-`Y_L` basis (`lmmax x lmmax`,
/// row-major, Hartree atomic units).
#[derive(Clone, Debug, PartialEq)]
pub struct SiteTMatrix {
    pub lmax: usize,
    pub lmmax: usize,
    pub data: Vec<Complex64>,
}

impl SiteTMatrix {
    /// Build a spherical (diagonal in `l`, degenerate in `m`) t-matrix from `t_l` (`len == lmax + 1`).
    pub fn from_spherical_l(t_l: &[Complex64]) -> Result<Self, KkrError> {
        if t_l.is_empty() {
            return Err(KkrError::InvalidInput("t_l must be non-empty".into()));
        }
        if t_l.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
            return Err(KkrError::NonFinite("t_l contains non-finite value".into()));
        }
        let lmax = t_l.len() - 1;
        let lmmax = lmmax_for(lmax);
        let mut data = vec![Complex64::new(0.0, 0.0); lmmax * lmmax];
        for (l, &tl) in t_l.iter().enumerate() {
            for m in -(l as isize)..=(l as isize) {
                let idx = lm_index(l, m)?;
                data[idx * lmmax + idx] = tl;
            }
        }
        Ok(Self { lmax, lmmax, data })
    }

    /// Build a general dense `lmmax x lmmax` t-matrix (row-major), e.g. from
    /// imported single-site `t(E)` data or CPA effective medium iterations.
    pub fn from_dense(lmax: usize, data: Vec<Complex64>) -> Result<Self, KkrError> {
        let lmmax = lmmax_for(lmax);
        if data.len() != lmmax * lmmax {
            return Err(KkrError::DimensionMismatch {
                expected: lmmax * lmmax,
                got: data.len(),
            });
        }
        if data.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
            return Err(KkrError::NonFinite(
                "dense t-matrix contains non-finite value".into(),
            ));
        }
        Ok(Self { lmax, lmmax, data })
    }

    #[inline]
    pub fn get(&self, row: usize, col: usize) -> Complex64 {
        self.data[row * self.lmmax + col]
    }
}

/// Shared single-site scattering provider implemented by native muffin-tin radial
/// solvers and by imported `t(E)` tables alike.
pub trait SingleSiteScatterer {
    fn lmax(&self) -> usize;
    fn t_matrix(&self, z: ComplexEnergy) -> Result<SiteTMatrix, KkrError>;
}

/// Shared Brillouin-zone scattering-path operator integrator:
/// `tau^{00}(z) = (1 / N_k) sum_k [ t_eff(z)^{-1} - G^0(k; z) ]^{-1}`
/// (returned as `lmmax x lmmax` row-major in Hartree atomic units).
pub trait TauIntegrator {
    fn lmax(&self) -> usize;
    fn integrate_tau(
        &self,
        z: ComplexEnergy,
        t_eff: &SiteTMatrix,
    ) -> Result<Vec<Complex64>, KkrError>;

    /// Optional point-group site-matrix projection (e.g. cubic `O_h` for `fcc_oh` IBZ
    /// reduction) applied to `t_eff` inside CPA iterations so `t_eff` stays strictly in
    /// the symmetry-invariant subspace required by IBZ integration.
    ///
    /// Returns `None` by default (Full-BZ and non-cubic integrators remain bit-identical).
    fn project_site_matrix(&self, _data: &[Complex64]) -> Option<Vec<Complex64>> {
        None
    }
}

/// Errors returned by KKR and CPA kernels.
#[derive(Debug, Error)]
pub enum KkrError {
    #[error("KKR invalid input: {0}")]
    InvalidInput(String),
    #[error("KKR non-finite quantity: {0}")]
    NonFinite(String),
    #[error("KKR dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch { expected: usize, got: usize },
    #[error("KKR singular matrix during {0}")]
    SingularMatrix(String),
    #[error(
        "CPA did not converge after {iterations} iterations (residual={residual:.3e}, tol={tolerance:.3e})"
    )]
    CpaNotConverged {
        iterations: usize,
        residual: f64,
        tolerance: f64,
    },
    #[error(
        "CPA dual-start (ATA vs VCA) converged to distinct branches (t_diff_inf={t_diff_inf:.3e}, tau_diff_inf={tau_diff_inf:.3e}, tol={tolerance:.3e})"
    )]
    CpaNonUniqueSolution {
        t_diff_inf: f64,
        tau_diff_inf: f64,
        tolerance: f64,
    },
    #[error("CPA causality violation: {0}")]
    CausalityViolation(String),
}
