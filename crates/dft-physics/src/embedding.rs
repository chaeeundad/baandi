//! Electrostatic QM/MM embedding and DFT-CES / DFT-CES2 3D grid coupling (Track C, ADRs 0064 & 0068).
//!
//! Pure, I/O-free physics in Hartree atomic units (`Bohr`, `Hartree`, `e`).
//! All electrostatic-potential-to-electron-energy conversions go through
//! [`dft_units::ElectrostaticPotentialHaPerE`] and [`dft_units::ElectronPotentialEnergyHa`]
//! so the `-1e` electron charge sign is enforced at compile time.
//!
//! # Scientific Provenance & Clean-Room Status
//! Independent clean-room Rust implementation of the grid-coupled mean-field QM/MM
//! electrostatic and Pauli operators published in:
//! - H.-K. Lim, H. Lee, H. Kim, *J. Chem. Theory Comput.* **2016**, 12(10), 5088–5099
//!   (`doi:10.1021/acs.jctc.6b00469`, DFT-CES; audited repo `SeungJay/DFT-CES`
//!   `main` @ `08f2242106c0eb4af90c40228c1c986b27353b3e`).
//! - T. Jang, S.-J. Shin, H.-K. Lim, W. A. Goddard III, H. Kim, *JACS Au* **2025**,
//!   5(4), 2047–2058 (`doi:10.1021/jacsau.5c00176`, DFT-CES2; audited repo
//!   `dft-ces/dft-ces2` `main` @ `71b163934b0ba4218f7425fb406e86652504e76d`).
//!
//! No Quantum ESPRESSO source/patch code and no upstream DFT-CES/DFT-CES2 source code
//! was copied or translated. Full provenance and sign/unit audit:
//! `docs/research/extensible-dft/dft-ces-provenance-and-lammps-contract.md`.

use crate::{
    ewald::Ion,
    solvation::cavity::{is_even_nyquist, skew_adjoint_g_cart},
};
use dft_basis::{FftGridSpec, PlaneWaveBasis};
use dft_geometry::Cell;
use dft_mpi::Collective;
use dft_numerics::{Fft3d, FftPlan3d};
use dft_units::ElectrostaticPotentialHaPerE;
use nalgebra::{Matrix3, Vector3};
use ndarray::Array3;
use num_complex::Complex64;
use std::f64::consts::{PI, SQRT_2, TAU};
use thiserror::Error;

/// Default Ewald tail target for the QM–MM cross-sum, matching `ewald.rs` scale.
pub const DEFAULT_EWALD_TAIL_TARGET: f64 = 1.0e-14;

/// Errors returned by Track C electrostatic embedding and DFT-CES grid operators.
#[derive(Debug, Error)]
pub enum EmbeddingError {
    #[error("invalid embedding parameter: {0}")]
    InvalidParameter(&'static str),
    #[error("coincident QM ion {qm_index} and point MM site {mm_index} with sigma_bohr == 0")]
    CoincidentSite { qm_index: usize, mm_index: usize },
    #[error("CES grid dimensions {actual:?} do not match FFT grid dimensions {expected:?}")]
    GridDimensionMismatch {
        expected: [usize; 3],
        actual: [usize; 3],
    },
    #[error("CES grid field {field} length {actual} does not match expected {expected}")]
    GridLengthMismatch {
        field: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("CES grid field {field} unit mismatch: expected {expected}, got {actual}")]
    GridUnitMismatch {
        field: &'static str,
        expected: &'static str,
        actual: &'static str,
    },
    #[error("CES grid field {field} axis order mismatch: expected {expected}, got {actual}")]
    GridAxisOrderMismatch {
        field: &'static str,
        expected: &'static str,
        actual: &'static str,
    },
    #[error(
        "CES grid field {field} origin mismatch: expected {expected:?} Bohr, got {actual:?} Bohr (max diff {max_diff_bohr:.3e} Bohr)"
    )]
    GridOriginMismatch {
        field: &'static str,
        expected: [f64; 3],
        actual: [f64; 3],
        max_diff_bohr: f64,
    },
    #[error("CES grid field {field} cell mismatch (max diff {max_diff_bohr:.3e} Bohr)")]
    GridCellMismatch {
        field: &'static str,
        max_diff_bohr: f64,
    },
    #[error("nonfinite value in {0}")]
    NonFinite(&'static str),
    #[error("incompatible embedding configuration: {0}")]
    IncompatibleConfiguration(&'static str),
    #[error("embedding real-space potential has non-negligible imaginary residual ({max_imag:e})")]
    ImaginaryField { max_imag: f64 },
    #[error("numerical result or enumeration bound is not representable")]
    Unrepresentable,
    #[error(transparent)]
    Fft(#[from] dft_numerics::FftError),
    #[error(transparent)]
    Basis(#[from] dft_basis::BasisError),
    #[error(transparent)]
    Mpi(#[from] dft_mpi::MpiError),
}

/// Classical MM charge site with optional isotropic Gaussian smearing width `sigma_bohr`.
///
/// `sigma_bohr == 0.0` represents a point charge inside the fixed density sphere
/// (and a point charge in the periodic QM–MM Ewald cross-sum). `sigma_bohr > 0.0`
/// smears the MM charge as `q_a * (2*pi*sigma_a^2)^(-3/2) * exp(-r^2 / (2*sigma_a^2))`
/// to suppress electron spill-out while preserving exact `sigma_a`-invariance outside
/// the MM core via the `G=0` reconciliation term `alpha_MM^sm`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MmCharge {
    pub charge_e: f64,
    pub fractional_position: [f64; 3],
    pub sigma_bohr: f64,
}

impl MmCharge {
    pub fn validate(&self) -> Result<(), EmbeddingError> {
        if !self.charge_e.is_finite() {
            return Err(EmbeddingError::NonFinite("mm_charge.charge_e"));
        }
        if self.fractional_position.iter().any(|v| !v.is_finite()) {
            return Err(EmbeddingError::NonFinite("mm_charge.fractional_position"));
        }
        if !self.sigma_bohr.is_finite() {
            return Err(EmbeddingError::NonFinite("mm_charge.sigma_bohr"));
        }
        if self.sigma_bohr < 0.0 {
            return Err(EmbeddingError::InvalidParameter(
                "mm_charge.sigma_bohr must be >= 0.0",
            ));
        }
        Ok(())
    }
}

/// DFT-CES / DFT-CES2 3D grid coupling inputs on the exact QM FFT grid (C-order, z-fastest).
///
/// Uses a custom compact [`std::fmt::Debug`] implementation (recording dimensions, lengths, and
/// SHA-256 digest rather than dumping all `f64` samples) so checkpoint headers stay O(1) per rank
/// while still detecting any grid mutation.
#[derive(Clone, PartialEq)]
pub struct CesGridInput {
    pub dims: [usize; 3],
    /// Time-averaged MM electric charge density in `e / Bohr^3` (positive = positive charge).
    pub rho_mm_e_per_bohr3: Vec<f64>,
    /// Optional Pauli / external electron potential energy in Hartree (added directly to `V_eff`,
    /// preserving its `G = 0` mean).
    pub v_pauli_ha: Option<Vec<f64>>,
}

impl std::fmt::Debug for CesGridInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let digest = ces_grid_digest(self);
        f.debug_struct("CesGridInput")
            .field("dims", &self.dims)
            .field("rho_mm_len", &self.rho_mm_e_per_bohr3.len())
            .field("v_pauli_len", &self.v_pauli_ha.as_ref().map(Vec::len))
            .field(
                "digest",
                &format_args!(
                    "{:016x}{:016x}{:016x}{:016x}",
                    digest[0], digest[1], digest[2], digest[3]
                ),
            )
            .finish()
    }
}

impl CesGridInput {
    pub fn validate_shape(&self) -> Result<(), EmbeddingError> {
        if self.dims.contains(&0) {
            return Err(EmbeddingError::InvalidParameter(
                "ces_grid.dims must be nonzero",
            ));
        }
        let expected = self
            .dims
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or(EmbeddingError::Unrepresentable)?;
        if self.rho_mm_e_per_bohr3.len() != expected {
            return Err(EmbeddingError::GridLengthMismatch {
                field: "rho_mm_e_per_bohr3",
                expected,
                actual: self.rho_mm_e_per_bohr3.len(),
            });
        }
        if self.rho_mm_e_per_bohr3.iter().any(|v| !v.is_finite()) {
            return Err(EmbeddingError::NonFinite("ces_grid.rho_mm_e_per_bohr3"));
        }
        if let Some(v_pauli) = &self.v_pauli_ha {
            if v_pauli.len() != expected {
                return Err(EmbeddingError::GridLengthMismatch {
                    field: "v_pauli_ha",
                    expected,
                    actual: v_pauli.len(),
                });
            }
            if v_pauli.iter().any(|v| !v.is_finite()) {
                return Err(EmbeddingError::NonFinite("ces_grid.v_pauli_ha"));
            }
        }
        Ok(())
    }

    pub fn validate(&self, expected_dims: [usize; 3]) -> Result<(), EmbeddingError> {
        self.validate_shape()?;
        if self.dims != expected_dims {
            return Err(EmbeddingError::GridDimensionMismatch {
                expected: expected_dims,
                actual: self.dims,
            });
        }
        Ok(())
    }
}

/// Complete electrostatic QM/MM and/or DFT-CES(2) embedding configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddingConfig {
    pub mm_charges: Vec<MmCharge>,
    pub ces_grid: Option<CesGridInput>,
    /// Optional explicit Ewald splitting parameter `eta` (Bohr^-1). `None` selects
    /// `sqrt(pi) / Omega^(1/3)` automatically.
    pub ewald_eta: Option<f64>,
    /// Absolute truncation target for the QM–MM Ewald cross-sum (default `1e-14`).
    pub ewald_tail_target: f64,
}

impl Default for EmbeddingConfig {
    fn default() -> Self {
        Self {
            mm_charges: Vec::new(),
            ces_grid: None,
            ewald_eta: None,
            ewald_tail_target: DEFAULT_EWALD_TAIL_TARGET,
        }
    }
}

impl EmbeddingConfig {
    pub fn is_empty(&self) -> bool {
        self.mm_charges.is_empty() && self.ces_grid.is_none()
    }

    /// Validate parameters independent of the resolved FFT grid dimensions.
    pub fn validate_parameters(&self) -> Result<(), EmbeddingError> {
        for site in &self.mm_charges {
            site.validate()?;
        }
        if let Some(eta) = self.ewald_eta
            && (!eta.is_finite() || eta <= 0.0)
        {
            return Err(EmbeddingError::InvalidParameter(
                "embedding.ewald_eta must be finite and > 0.0",
            ));
        }
        if !self.ewald_tail_target.is_finite()
            || self.ewald_tail_target <= 0.0
            || self.ewald_tail_target >= 1.0
        {
            return Err(EmbeddingError::InvalidParameter(
                "embedding.ewald_tail_target must be finite and in (0, 1)",
            ));
        }
        if let Some(grid) = &self.ces_grid {
            grid.validate_shape()?;
        }
        Ok(())
    }

    /// Validate all parameters including exact FFT grid dimension match.
    pub fn validate(&self, dims: [usize; 3]) -> Result<(), EmbeddingError> {
        self.validate_parameters()?;
        if let Some(grid) = &self.ces_grid {
            grid.validate(dims)?;
        }
        Ok(())
    }

    /// Deterministic SHA-256 digest of the CES grid inputs (as four big-endian `u64` words),
    /// or `[0; 4]` when `ces_grid` is `None`.
    pub fn grid_digest(&self) -> [u64; 4] {
        self.ces_grid.as_ref().map_or([0; 4], ces_grid_digest)
    }
}

/// Embedding energy breakdown in Hartree (`total_ha = el_mm_ha + ion_mm_ha + pauli_ha`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct EmbeddingEnergyLedger {
    /// Electron–MM electrostatic energy `int n_e(r) V_MM_es(r) d^3r` (Ha).
    pub el_mm_ha: f64,
    /// Static QM-ion–MM electrostatic energy (Ewald cross-sum + CES grid spectral sum, Ha).
    pub ion_mm_ha: f64,
    /// Pauli / external repulsion energy `int n_e(r) V_Pauli(r) d^3r` (Ha).
    pub pauli_ha: f64,
    /// Total embedding contribution `el_mm_ha + ion_mm_ha + pauli_ha` (Ha).
    pub total_ha: f64,
}

/// Output of the exact periodic QM-ion–MM-site Ewald cross-sum.
#[derive(Debug, Clone, PartialEq)]
pub struct EwaldCrossResult {
    pub energy_ha: f64,
    pub real_ha: f64,
    pub reciprocal_ha: f64,
    pub background_ha: f64,
    pub eta: f64,
    pub qm_forces_ha_bohr: Vec<[f64; 3]>,
    pub mm_forces_ha_bohr: Vec<[f64; 3]>,
}

/// Precomputed static Track C embedding fields, energies, and ionic forces for a fixed
/// cell, FFT grid, density basis, QM ion geometry, and [`EmbeddingConfig`].
#[derive(Debug, Clone)]
pub struct PreparedEmbedding {
    pub dims: [usize; 3],
    /// Electron electrostatic potential energy `-phi_MM^sites + alpha_MM^sm - phi_MM^grid`
    /// in Ha, C-order full grid.
    pub v_mm_es_full: Vec<f64>,
    /// Optional Pauli / external electron potential energy in Ha, C-order full grid.
    pub v_pauli_full: Option<Vec<f64>>,
    /// Combined static external electron potential energy `v_mm_es_full + v_pauli_full` (Ha),
    /// added directly to `V_eff(r)` outside `V_Hxc` double counting.
    pub v_ext_full: Vec<f64>,
    /// Optional Fourier coefficients `phi_MM(G)` (Ha/e, C-order full grid, zero at G=0 and
    /// even-axis Nyquist) from `ces_grid`.
    pub phi_mm_grid_g: Option<Vec<Complex64>>,
    /// Smearing `G=0` reconciliation constant `(2*pi/Omega) * sum_a q_a * sigma_a^2` (Ha).
    pub alpha_mm_sm_ha: f64,
    /// Total static QM-ion–MM energy (Ewald cross-sum + CES grid spectral sum, Ha).
    pub ion_mm_ha: f64,
    /// Exact analytic QM ionic forces from MM sites and CES grid (Ha/Bohr).
    pub qm_ion_forces_ha_bohr: Vec<[f64; 3]>,
    /// Exact analytic QM-ion -> MM reaction forces on each MM site (Ha/Bohr).
    pub mm_ion_forces_ha_bohr: Vec<[f64; 3]>,
    /// Retained MM site definitions for computing `F_a^{el-MM}` from converged `n_e(G)`.
    pub mm_charges: Vec<MmCharge>,
    /// Deterministic SHA-256 digest of any CES 3D grid inputs (`[0; 4]` if none).
    pub grid_digest_u64: [u64; 4],
}

fn matrix3(a: [[f64; 3]; 3]) -> Matrix3<f64> {
    Matrix3::from_fn(|i, j| a[i][j])
}

fn covering_radius(a: &Matrix3<f64>) -> f64 {
    (0..3).map(|i| a.column(i).norm()).sum::<f64>() / 2.0
}

fn enumeration_bounds(
    dual: &Matrix3<f64>,
    radius: f64,
    shift: f64,
) -> Result<[i32; 3], EmbeddingError> {
    let mut bounds = [0; 3];
    for (i, b) in bounds.iter_mut().enumerate() {
        let value = (dual.column(i).norm() * radius / TAU + shift).ceil() + 1.0;
        if !value.is_finite() || value >= i32::MAX as f64 {
            return Err(EmbeddingError::Unrepresentable);
        }
        *b = value as i32;
    }
    Ok(bounds)
}

/// Evaluate `erfc(eta * r)/r - erfc(alpha * r)/r` and its radial force factor
/// `-(1/r) d/dr [erfc(eta * r)/r - erfc(alpha * r)/r]` without catastrophic cancellation near `r = 0`.
#[inline]
fn smeared_pair_kernel(r: f64, eta: f64, alpha: f64) -> (f64, f64) {
    let scale = eta.max(alpha);
    if scale * r < 1.0e-3 {
        let r2 = r * r;
        let r4 = r2 * r2;
        let r6 = r4 * r2;
        let inv_sqrt_pi = 1.0 / PI.sqrt();
        let e1 = eta;
        let a1 = alpha;
        let e3 = e1 * e1 * e1;
        let a3 = a1 * a1 * a1;
        let e5 = e3 * e1 * e1;
        let a5 = a3 * a1 * a1;
        let e7 = e5 * e1 * e1;
        let a7 = a5 * a1 * a1;
        let energy = inv_sqrt_pi
            * (2.0 * (a1 - e1) + (2.0 / 3.0) * (e3 - a3) * r2 - 0.2 * (e5 - a5) * r4
                + (1.0 / 21.0) * (e7 - a7) * r6);
        let force_factor = inv_sqrt_pi
            * (-(4.0 / 3.0) * (e3 - a3) + 0.8 * (e5 - a5) * r2 - (2.0 / 7.0) * (e7 - a7) * r4);
        return (energy, force_factor);
    }
    let inv_r = 1.0 / r;
    let inv_r2 = inv_r * inv_r;
    let inv_r3 = inv_r2 * inv_r;
    let two_over_sqrt_pi = 2.0 / PI.sqrt();
    let eta_r = eta * r;
    let alpha_r = alpha * r;
    let erfc_eta = libm::erfc(eta_r);
    let erfc_alpha = libm::erfc(alpha_r);
    let energy = (erfc_eta - erfc_alpha) * inv_r;
    let f_eta = erfc_eta * inv_r3 + two_over_sqrt_pi * eta * (-eta_r * eta_r).exp() * inv_r2;
    let f_alpha =
        erfc_alpha * inv_r3 + two_over_sqrt_pi * alpha * (-alpha_r * alpha_r).exp() * inv_r2;
    (energy, f_eta - f_alpha)
}

/// Exact periodic Ewald cross-sum between QM ions and MM sites (Gaussian or point charges).
///
/// Strictly excludes QM–QM and MM–MM interactions. The energy and forces are strictly
/// `eta`-independent (up to `tail_target`) for both neutral and charged systems and for
/// both `sigma_bohr == 0` and `sigma_bohr > 0`. Real-space and reciprocal-space forces
/// satisfy exact pairwise Newton's third law (`sum_I F_I + sum_a F_a = 0`).
pub fn ewald_qm_mm(
    cell: &Cell,
    qm_ions: &[Ion],
    mm_charges: &[MmCharge],
    ewald_eta: Option<f64>,
    tail_target: f64,
) -> Result<EwaldCrossResult, EmbeddingError> {
    for ion in qm_ions {
        if !ion.charge.is_finite() || ion.fractional_position.iter().any(|v| !v.is_finite()) {
            return Err(EmbeddingError::NonFinite("qm_ion"));
        }
    }
    for site in mm_charges {
        site.validate()?;
    }
    if !tail_target.is_finite() || tail_target <= 0.0 || tail_target >= 1.0 {
        return Err(EmbeddingError::InvalidParameter(
            "ewald_tail_target must be finite and in (0, 1)",
        ));
    }

    let omega = cell.volume_bohr3();
    if !omega.is_finite() || omega <= 0.0 {
        return Err(EmbeddingError::InvalidParameter(
            "cell volume must be finite and positive",
        ));
    }
    let length = omega.cbrt();
    let eta = ewald_eta.unwrap_or(PI.sqrt() / length);
    if !eta.is_finite() || eta <= 0.0 {
        return Err(EmbeddingError::InvalidParameter(
            "ewald_eta must be finite and > 0.0",
        ));
    }

    if qm_ions.is_empty() || mm_charges.is_empty() {
        return Ok(EwaldCrossResult {
            energy_ha: 0.0,
            real_ha: 0.0,
            reciprocal_ha: 0.0,
            background_ha: 0.0,
            eta,
            qm_forces_ha_bohr: vec![[0.0; 3]; qm_ions.len()],
            mm_forces_ha_bohr: vec![[0.0; 3]; mm_charges.len()],
        });
    }

    let a = matrix3(cell.lattice_columns_bohr());
    let b = matrix3(cell.reciprocal_columns_inverse_bohr());
    let rho_r = covering_radius(&a);
    let rho_g = covering_radius(&b);
    let omega_g = TAU.powi(3) / omega;

    // Effective real-space decay rate must cover BOTH erfc(eta * r) and erfc(r / (sqrt(2) * sigma_a)).
    let max_sigma = mm_charges
        .iter()
        .map(|s| s.sigma_bohr)
        .fold(0.0_f64, f64::max);
    let eta_real = if max_sigma > 0.0 {
        eta.min(1.0 / (SQRT_2 * max_sigma))
    } else {
        eta
    };

    let q_abs_qm: f64 = qm_ions.iter().map(|i| i.charge.abs()).sum();
    let q_abs_mm: f64 = mm_charges.iter().map(|s| s.charge_e.abs()).sum();
    let charge_scale = (q_abs_qm * q_abs_mm).max(1.0);
    let budget = tail_target / (length * charge_scale);
    if !budget.is_finite() || budget <= 0.0 {
        return Err(EmbeddingError::Unrepresentable);
    }

    let mut t_r = (-tail_target.ln()).sqrt().max(2.0);
    let r_cut = loop {
        let u = t_r / eta_real;
        let real_bound = 2.0 * PI.sqrt() / (omega * eta_real.powi(3) * u)
            * (1.0 + rho_r / u).powi(2)
            * (-t_r * t_r).exp();
        if !u.is_finite() || !real_bound.is_finite() || t_r > 64.0 {
            return Err(EmbeddingError::Unrepresentable);
        }
        if real_bound <= 0.5 * budget {
            break u + 2.0 * rho_r;
        }
        t_r += 0.5;
    };

    let mut t_g = (-tail_target.ln()).sqrt().max(2.0);
    let g_cut = loop {
        let v = 2.0 * eta * t_g;
        let rec_bound = (4.0 * PI / omega)
            * (8.0 * PI * eta * eta / (omega_g * v))
            * (1.0 + rho_g / v).powi(2)
            * (-t_g * t_g).exp();
        if !v.is_finite() || !rec_bound.is_finite() || t_g > 64.0 {
            return Err(EmbeddingError::Unrepresentable);
        }
        if rec_bound <= 0.5 * budget {
            break v + 2.0 * rho_g;
        }
        t_g += 0.5;
    };

    let rb = enumeration_bounds(&b, r_cut, 1.0)?;
    let gb = enumeration_bounds(&a, g_cut, 0.0)?;

    let qm_frac: Vec<Vector3<f64>> = qm_ions
        .iter()
        .map(|i| Vector3::from(i.fractional_position.map(|x| x.rem_euclid(1.0))))
        .collect();
    let mm_frac: Vec<Vector3<f64>> = mm_charges
        .iter()
        .map(|s| Vector3::from(s.fractional_position.map(|x| x.rem_euclid(1.0))))
        .collect();

    let mut qm_forces = vec![[0.0; 3]; qm_ions.len()];
    let mut mm_forces = vec![[0.0; 3]; mm_charges.len()];

    // Real-space cross sum.
    let r_cut2 = r_cut * r_cut;
    let two_over_sqrt_pi = 2.0 / PI.sqrt();
    let mut real_ha = 0.0;

    // Conservative per-axis half-widths for pruning lattice shifts around delta.
    let slack = r_cut * (1.0 + 1.0e-9);
    let half: [f64; 3] = std::array::from_fn(|k| b.column(k).norm() * slack / TAU);
    let axis_range = |center: f64, h: f64, bound: i32| -> std::ops::RangeInclusive<i32> {
        let lo = (-center - h).floor() - 1.0;
        let hi = (-center + h).ceil() + 1.0;
        if !(lo.is_finite() && hi.is_finite()) {
            return -bound..=bound;
        }
        (lo.max(-f64::from(bound)) as i32)..=(hi.min(f64::from(bound)) as i32)
    };

    for (i, ion) in qm_ions.iter().enumerate() {
        for (idx_a, site) in mm_charges.iter().enumerate() {
            let zq = ion.charge * site.charge_e;
            let delta = qm_frac[i] - mm_frac[idx_a];
            let alpha = if site.sigma_bohr > 0.0 {
                Some(1.0 / (SQRT_2 * site.sigma_bohr))
            } else {
                None
            };

            for m0 in axis_range(delta[0], half[0], rb[0]) {
                for m1 in axis_range(delta[1], half[1], rb[1]) {
                    for m2 in axis_range(delta[2], half[2], rb[2]) {
                        let shift = Vector3::new(f64::from(m0), f64::from(m1), f64::from(m2));
                        let r_vec = a * (delta + shift);
                        let r2 = r_vec.norm_squared();
                        if r2 > r_cut2 {
                            continue;
                        }
                        if alpha.is_none() && r2 <= 1.0e-24 {
                            return Err(EmbeddingError::CoincidentSite {
                                qm_index: i,
                                mm_index: idx_a,
                            });
                        }
                        if r2 == 0.0
                            && let Some(alpha_a) = alpha
                        {
                            // Exact removable limit r -> 0 of
                            // (erfc(eta * r) - erfc(alpha_a * r)) / r.
                            real_ha += zq * two_over_sqrt_pi * (alpha_a - eta);
                            continue;
                        }
                        let r = r2.sqrt();
                        let (e_kernel, f_kernel) = match alpha {
                            Some(alpha_a) => smeared_pair_kernel(r, eta, alpha_a),
                            None => {
                                let inv_r = 1.0 / r;
                                let inv_r2 = inv_r * inv_r;
                                let inv_r3 = inv_r2 * inv_r;
                                let eta_r = eta * r;
                                let erfc_eta = libm::erfc(eta_r);
                                (
                                    erfc_eta * inv_r,
                                    erfc_eta * inv_r3
                                        + two_over_sqrt_pi * eta * (-eta_r * eta_r).exp() * inv_r2,
                                )
                            }
                        };
                        real_ha += zq * e_kernel;
                        let factor = zq * f_kernel;
                        for axis in 0..3 {
                            let f_comp = factor * r_vec[axis];
                            qm_forces[i][axis] += f_comp;
                            mm_forces[idx_a][axis] -= f_comp;
                        }
                    }
                }
            }
        }
    }

    // Reciprocal-space cross sum over G != 0 inside g_cut sphere.
    let g_cut2 = g_cut * g_cut;
    let inv_4eta2 = 1.0 / (4.0 * eta * eta);
    let four_pi_over_omega = 4.0 * PI / omega;
    let mut reciprocal_ha = 0.0;

    let mut qm_phases = vec![Complex64::default(); qm_ions.len()];
    let mut mm_phases = vec![Complex64::default(); mm_charges.len()];

    for m0 in -gb[0]..=gb[0] {
        for m1 in -gb[1]..=gb[1] {
            for m2 in -gb[2]..=gb[2] {
                if m0 == 0 && m1 == 0 && m2 == 0 {
                    continue;
                }
                let mv = Vector3::new(f64::from(m0), f64::from(m1), f64::from(m2));
                let g = b * mv;
                let g2 = g.norm_squared();
                if g2 > g_cut2 {
                    continue;
                }
                let w = four_pi_over_omega * (-g2 * inv_4eta2).exp() / g2;

                let mut s_qm = Complex64::default();
                for (i, (ion, s)) in qm_ions.iter().zip(&qm_frac).enumerate() {
                    let phase = Complex64::from_polar(ion.charge, -TAU * mv.dot(s));
                    qm_phases[i] = phase;
                    s_qm += phase;
                }
                let mut s_mm = Complex64::default();
                for (idx_a, (site, s)) in mm_charges.iter().zip(&mm_frac).enumerate() {
                    let phase = Complex64::from_polar(site.charge_e, -TAU * mv.dot(s));
                    mm_phases[idx_a] = phase;
                    s_mm += phase;
                }

                reciprocal_ha += w * (s_qm.conj() * s_mm).re;

                let s_mm_conj = s_mm.conj();
                for (i, &phase) in qm_phases.iter().enumerate() {
                    let im = (s_mm_conj * phase).im;
                    for axis in 0..3 {
                        qm_forces[i][axis] -= w * g[axis] * im;
                    }
                }
                let s_qm_conj = s_qm.conj();
                for (idx_a, &phase) in mm_phases.iter().enumerate() {
                    let im = (s_qm_conj * phase).im;
                    for axis in 0..3 {
                        mm_forces[idx_a][axis] -= w * g[axis] * im;
                    }
                }
            }
        }
    }

    // Neutralizing background cross-term (strictly excludes QM-QM and MM-MM).
    let q_ion_tot: f64 = qm_ions.iter().map(|i| i.charge).sum();
    let q_mm_tot: f64 = mm_charges.iter().map(|s| s.charge_e).sum();
    let background_ha = -PI * q_ion_tot * q_mm_tot / (omega * eta * eta);

    let energy_ha = real_ha + reciprocal_ha + background_ha;
    if !energy_ha.is_finite()
        || qm_forces.iter().flatten().any(|v| !v.is_finite())
        || mm_forces.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(EmbeddingError::Unrepresentable);
    }

    Ok(EwaldCrossResult {
        energy_ha,
        real_ha,
        reciprocal_ha,
        background_ha,
        eta,
        qm_forces_ha_bohr: qm_forces,
        mm_forces_ha_bohr: mm_forces,
    })
}

/// Precompute all static Track C embedding fields, static QM-ion–MM energy, and static
/// QM-ion / MM-site ionic forces for one geometry and [`EmbeddingConfig`].
pub fn prepare(
    cell: &Cell,
    dims: [usize; 3],
    density_basis: &PlaneWaveBasis,
    qm_ions: &[Ion],
    config: &EmbeddingConfig,
) -> Result<PreparedEmbedding, EmbeddingError> {
    if dims.contains(&0) {
        return Err(EmbeddingError::InvalidParameter("dims must be nonzero"));
    }
    config.validate(dims)?;
    for ion in qm_ions {
        if !ion.charge.is_finite() || ion.fractional_position.iter().any(|v| !v.is_finite()) {
            return Err(EmbeddingError::NonFinite("qm_ion"));
        }
    }

    let omega = cell.volume_bohr3();
    if !omega.is_finite() || omega <= 0.0 {
        return Err(EmbeddingError::InvalidParameter(
            "cell volume must be finite and positive",
        ));
    }
    let n_tot = dims
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or(EmbeddingError::Unrepresentable)?;

    let mut v_mm_es_full = vec![0.0; n_tot];
    let mut alpha_mm_sm_ha = 0.0;
    let mut ion_mm_ha = 0.0;
    let mut qm_ion_forces_ha_bohr = vec![[0.0; 3]; qm_ions.len()];
    let mut mm_ion_forces_ha_bohr = vec![[0.0; 3]; config.mm_charges.len()];
    let mut phi_mm_grid_g = None;

    let mut fft = if !config.mm_charges.is_empty() || config.ces_grid.is_some() {
        Some(FftPlan3d::new(dims)?)
    } else {
        None
    };

    // 1. Point / Gaussian-smeared MM charge sites.
    if !config.mm_charges.is_empty() {
        let ewald = ewald_qm_mm(
            cell,
            qm_ions,
            &config.mm_charges,
            config.ewald_eta,
            config.ewald_tail_target,
        )?;
        ion_mm_ha += ewald.energy_ha;
        for (dst, src) in qm_ion_forces_ha_bohr
            .iter_mut()
            .zip(&ewald.qm_forces_ha_bohr)
        {
            for axis in 0..3 {
                dst[axis] += src[axis];
            }
        }
        mm_ion_forces_ha_bohr = ewald.mm_forces_ha_bohr;

        alpha_mm_sm_ha = (2.0 * PI / omega)
            * config
                .mm_charges
                .iter()
                .map(|c| c.charge_e * c.sigma_bohr * c.sigma_bohr)
                .sum::<f64>();
        if !alpha_mm_sm_ha.is_finite() {
            return Err(EmbeddingError::NonFinite("alpha_mm_sm_ha"));
        }

        let mm_frac: Vec<[f64; 3]> = config
            .mm_charges
            .iter()
            .map(|c| c.fractional_position.map(|x| x.rem_euclid(1.0)))
            .collect();

        let mut phi_tilde_g = Array3::<Complex64>::zeros(dims);
        let four_pi_over_omega = 4.0 * PI / omega;
        for g in density_basis.vectors() {
            if g.miller == [0, 0, 0] {
                continue;
            }
            let ijk = FftGridSpec::map_miller(g.miller, dims)?;
            let flat_idx = (ijk[0] * dims[1] + ijk[1]) * dims[2] + ijk[2];
            if is_even_nyquist(dims, flat_idx) {
                continue;
            }
            let g2 = g.norm_squared;
            let mut sum = Complex64::default();
            for (site, f) in config.mm_charges.iter().zip(&mm_frac) {
                let g_dot_r = TAU
                    * (f64::from(g.miller[0]) * f[0]
                        + f64::from(g.miller[1]) * f[1]
                        + f64::from(g.miller[2]) * f[2]);
                let amp = site.charge_e * (-0.5 * site.sigma_bohr * site.sigma_bohr * g2).exp();
                sum += Complex64::from_polar(amp, -g_dot_r);
            }
            phi_tilde_g[ijk] = sum * (four_pi_over_omega / g2);
        }

        let mut phi_tilde_r = Array3::<Complex64>::zeros(dims);
        fft.as_mut()
            .expect("fft plan allocated")
            .to_real(&phi_tilde_g, &mut phi_tilde_r)?;

        let mut max_re = 0.0_f64;
        let mut max_im = 0.0_f64;
        for z in &phi_tilde_r {
            if !z.re.is_finite() || !z.im.is_finite() {
                return Err(EmbeddingError::NonFinite("phi_tilde_mm_r"));
            }
            max_re = max_re.max(z.re.abs());
            max_im = max_im.max(z.im.abs());
        }
        if max_im > 1.0e-12 * max_re.max(1.0) {
            return Err(EmbeddingError::ImaginaryField { max_imag: max_im });
        }

        for (v_dst, z) in v_mm_es_full.iter_mut().zip(&phi_tilde_r) {
            let phi_reconciled = ElectrostaticPotentialHaPerE(z.re - alpha_mm_sm_ha);
            *v_dst += phi_reconciled.to_electron_energy().0;
        }
    }

    // 2. DFT-CES / DFT-CES2 3D grid coupling (`rho_mm` + optional `v_pauli`).
    let mut v_pauli_full = None;
    if let Some(grid) = &config.ces_grid {
        let rho_c = Array3::from_shape_vec(
            dims,
            grid.rho_mm_e_per_bohr3
                .iter()
                .map(|&r| Complex64::new(r, 0.0))
                .collect(),
        )
        .map_err(|_| EmbeddingError::GridLengthMismatch {
            field: "rho_mm_e_per_bohr3",
            expected: n_tot,
            actual: grid.rho_mm_e_per_bohr3.len(),
        })?;
        let mut rho_g = Array3::<Complex64>::zeros(dims);
        let plan = fft.as_mut().expect("fft plan allocated");
        plan.to_reciprocal(&rho_c, &mut rho_g)?;

        let b = cell.reciprocal_columns_inverse_bohr();
        let mut phi_g = Array3::<Complex64>::zeros(dims);
        let rho_g_slice = rho_g.as_slice().expect("standard C layout");
        let phi_g_slice = phi_g.as_slice_mut().expect("standard C layout");

        for flat_idx in 1..n_tot {
            if is_even_nyquist(dims, flat_idx) {
                continue;
            }
            let g = skew_adjoint_g_cart(dims, flat_idx, b);
            let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
            if g2 > 0.0 {
                phi_g_slice[flat_idx] = rho_g_slice[flat_idx] * (4.0 * PI / g2);
            }
        }

        let mut phi_r = Array3::<Complex64>::zeros(dims);
        plan.to_real(&phi_g, &mut phi_r)?;

        let mut max_re = 0.0_f64;
        let mut max_im = 0.0_f64;
        for z in &phi_r {
            if !z.re.is_finite() || !z.im.is_finite() {
                return Err(EmbeddingError::NonFinite("phi_mm_grid_r"));
            }
            max_re = max_re.max(z.re.abs());
            max_im = max_im.max(z.im.abs());
        }
        if max_im > 1.0e-12 * max_re.max(1.0) {
            return Err(EmbeddingError::ImaginaryField { max_imag: max_im });
        }

        for (v_dst, z) in v_mm_es_full.iter_mut().zip(&phi_r) {
            *v_dst += ElectrostaticPotentialHaPerE(z.re).to_electron_energy().0;
        }

        // Exact spectral Fourier interpolation of QM-ion energy and force from phi_g.
        let phi_g_vec = phi_g.into_raw_vec_and_offset().0;
        let (e_grid, f_grid) = ces_grid_ionic_energy_and_forces(cell, dims, &phi_g_vec, qm_ions)?;
        ion_mm_ha += e_grid;
        for (dst, src) in qm_ion_forces_ha_bohr.iter_mut().zip(&f_grid) {
            for axis in 0..3 {
                dst[axis] += src[axis];
            }
        }

        phi_mm_grid_g = Some(phi_g_vec);
        v_pauli_full = grid.v_pauli_ha.clone();
    }

    let v_ext_full = if let Some(v_pauli) = &v_pauli_full {
        v_mm_es_full
            .iter()
            .zip(v_pauli)
            .map(|(es, p)| es + p)
            .collect()
    } else {
        v_mm_es_full.clone()
    };

    if !ion_mm_ha.is_finite()
        || v_ext_full.iter().any(|v| !v.is_finite())
        || qm_ion_forces_ha_bohr
            .iter()
            .flatten()
            .any(|v| !v.is_finite())
        || mm_ion_forces_ha_bohr
            .iter()
            .flatten()
            .any(|v| !v.is_finite())
    {
        return Err(EmbeddingError::NonFinite("prepared_embedding"));
    }

    Ok(PreparedEmbedding {
        dims,
        v_mm_es_full,
        v_pauli_full,
        v_ext_full,
        phi_mm_grid_g,
        alpha_mm_sm_ha,
        ion_mm_ha,
        qm_ion_forces_ha_bohr,
        mm_ion_forces_ha_bohr,
        mm_charges: config.mm_charges.clone(),
        grid_digest_u64: config.grid_digest(),
    })
}

/// Exact spectral Fourier interpolation of QM-ion interaction energy and analytic forces
/// against a zero-mean reciprocal potential `phi_g` (C-order full grid, Ha/e).
fn ces_grid_ionic_energy_and_forces(
    cell: &Cell,
    dims: [usize; 3],
    phi_g: &[Complex64],
    qm_ions: &[Ion],
) -> Result<(f64, Vec<[f64; 3]>), EmbeddingError> {
    let n_tot = dims[0] * dims[1] * dims[2];
    if phi_g.len() != n_tot {
        return Err(EmbeddingError::GridLengthMismatch {
            field: "phi_mm_grid_g",
            expected: n_tot,
            actual: phi_g.len(),
        });
    }
    if qm_ions.is_empty() {
        return Ok((0.0, Vec::new()));
    }

    let b = cell.reciprocal_columns_inverse_bohr();
    // Precompute signed Miller indices for each axis (zeroing even-axis Nyquist).
    let miller_axis = |len: usize| -> Vec<Option<f64>> {
        (0..len)
            .map(|idx| {
                if len.is_multiple_of(2) && idx == len / 2 {
                    None
                } else if idx <= (len - 1) / 2 {
                    Some(idx as f64)
                } else {
                    Some(idx as f64 - len as f64)
                }
            })
            .collect()
    };
    let mx = miller_axis(dims[0]);
    let my = miller_axis(dims[1]);
    let mz = miller_axis(dims[2]);

    let mut total_energy = 0.0;
    let mut forces = vec![[0.0; 3]; qm_ions.len()];

    for (ion_idx, ion) in qm_ions.iter().enumerate() {
        let f = ion.fractional_position.map(|x| x.rem_euclid(1.0));
        let px: Vec<Complex64> = mx
            .iter()
            .map(|m| {
                m.map_or(Complex64::default(), |m| {
                    Complex64::from_polar(1.0, -TAU * m * f[0])
                })
            })
            .collect();
        let py: Vec<Complex64> = my
            .iter()
            .map(|m| {
                m.map_or(Complex64::default(), |m| {
                    Complex64::from_polar(1.0, -TAU * m * f[1])
                })
            })
            .collect();
        let pz: Vec<Complex64> = mz
            .iter()
            .map(|m| {
                m.map_or(Complex64::default(), |m| {
                    Complex64::from_polar(1.0, -TAU * m * f[2])
                })
            })
            .collect();

        let mut e_ion = 0.0;
        let mut f_ion = [0.0; 3];
        for i in 0..dims[0] {
            let Some(mi) = mx[i] else {
                continue;
            };
            let pi = px[i];
            for j in 0..dims[1] {
                let Some(mj) = my[j] else {
                    continue;
                };
                let pij = pi * py[j];
                let base = (i * dims[1] + j) * dims[2];
                for k in 0..dims[2] {
                    if i == 0 && j == 0 && k == 0 {
                        continue;
                    }
                    let Some(mk) = mz[k] else {
                        continue;
                    };
                    let phi = phi_g[base + k];
                    if phi.re == 0.0 && phi.im == 0.0 {
                        continue;
                    }
                    let prod = phi.conj() * (pij * pz[k]);
                    e_ion += prod.re;
                    let im = prod.im;
                    let gx = b[0][0] * mi + b[0][1] * mj + b[0][2] * mk;
                    let gy = b[1][0] * mi + b[1][1] * mj + b[1][2] * mk;
                    let gz = b[2][0] * mi + b[2][1] * mj + b[2][2] * mk;
                    f_ion[0] -= gx * im;
                    f_ion[1] -= gy * im;
                    f_ion[2] -= gz * im;
                }
            }
        }
        total_energy += ion.charge * e_ion;
        for axis in 0..3 {
            forces[ion_idx][axis] = ion.charge * f_ion[axis];
        }
    }

    Ok((total_energy, forces))
}

/// Exact electronic reaction forces `F_a^{el-MM}` on each MM charge site (Ha/Bohr)
/// from the converged electron density coefficients `n_g` in `density_basis` order
/// (BAANDI `to_reciprocal` `1/N` normalization).
pub fn mm_electronic_forces(
    cell: &Cell,
    dims: [usize; 3],
    density_basis: &PlaneWaveBasis,
    n_g: &[Complex64],
    mm_charges: &[MmCharge],
) -> Result<Vec<[f64; 3]>, EmbeddingError> {
    let _ = cell;
    if dims.contains(&0) {
        return Err(EmbeddingError::InvalidParameter("dims must be nonzero"));
    }
    if n_g.len() != density_basis.vectors().len() {
        return Err(EmbeddingError::GridLengthMismatch {
            field: "n_g",
            expected: density_basis.vectors().len(),
            actual: n_g.len(),
        });
    }
    if n_g.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
        return Err(EmbeddingError::NonFinite("n_g"));
    }
    for site in mm_charges {
        site.validate()?;
    }
    if mm_charges.is_empty() {
        return Ok(Vec::new());
    }

    let mm_frac: Vec<[f64; 3]> = mm_charges
        .iter()
        .map(|c| c.fractional_position.map(|x| x.rem_euclid(1.0)))
        .collect();

    let mut forces = vec![[0.0; 3]; mm_charges.len()];
    for (g, &ng) in density_basis.vectors().iter().zip(n_g) {
        if g.miller == [0, 0, 0] {
            continue;
        }
        let ijk = FftGridSpec::map_miller(g.miller, dims)?;
        let flat_idx = (ijk[0] * dims[1] + ijk[1]) * dims[2] + ijk[2];
        if is_even_nyquist(dims, flat_idx) {
            continue;
        }
        let g2 = g.norm_squared;
        let ng_conj = ng.conj();
        for (idx_a, (site, f)) in mm_charges.iter().zip(&mm_frac).enumerate() {
            let g_dot_r = TAU
                * (f64::from(g.miller[0]) * f[0]
                    + f64::from(g.miller[1]) * f[1]
                    + f64::from(g.miller[2]) * f[2]);
            let prefactor = (4.0 * PI * site.charge_e / g2)
                * (-0.5 * site.sigma_bohr * site.sigma_bohr * g2).exp();
            let im = (ng_conj * Complex64::from_polar(1.0, -g_dot_r)).im;
            let coeff = prefactor * im;
            for (dst, &gc) in forces[idx_a].iter_mut().zip(&g.cartesian) {
                *dst += coeff * gc;
            }
        }
    }

    if forces.iter().flatten().any(|v| !v.is_finite()) {
        return Err(EmbeddingError::NonFinite("mm_electronic_forces"));
    }
    Ok(forces)
}

/// Distributed variant of [`mm_electronic_forces`] over owned reciprocal stick indices
/// (`StartFields::reciprocal_indices()` layout), reduced via `comm.tree_sum_f64`.
///
/// Only modes with `0 < g2 <= g2_cut` and not on an even-axis Nyquist plane are summed,
/// matching [`mm_electronic_forces`] for `g2_cut = 2.0 * density_basis.cutoff().0 * (1.0 + dft_basis::CUTOFF_TOLERANCE)`.
pub fn mm_electronic_forces_distributed<K: Collective>(
    comm: &K,
    cell: &Cell,
    dims: [usize; 3],
    owned_g_indices: &[usize],
    owned_n_g: &[Complex64],
    g2_cut: f64,
    mm_charges: &[MmCharge],
) -> Result<Vec<[f64; 3]>, EmbeddingError> {
    if dims.contains(&0) {
        return Err(EmbeddingError::InvalidParameter("dims must be nonzero"));
    }
    if owned_g_indices.len() != owned_n_g.len() {
        return Err(EmbeddingError::GridLengthMismatch {
            field: "owned_n_g",
            expected: owned_g_indices.len(),
            actual: owned_n_g.len(),
        });
    }
    if !g2_cut.is_finite() || g2_cut < 0.0 {
        return Err(EmbeddingError::InvalidParameter(
            "g2_cut must be finite and >= 0.0",
        ));
    }
    if owned_n_g
        .iter()
        .any(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err(EmbeddingError::NonFinite("owned_n_g"));
    }
    for site in mm_charges {
        site.validate()?;
    }
    if mm_charges.is_empty() {
        return Ok(Vec::new());
    }

    let n_tot = dims
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or(EmbeddingError::Unrepresentable)?;
    if owned_g_indices.iter().any(|&idx| idx >= n_tot) {
        return Err(EmbeddingError::InvalidParameter(
            "owned_g_indices contains out-of-range grid index",
        ));
    }

    let b = cell.reciprocal_columns_inverse_bohr();
    let mm_frac: Vec<[f64; 3]> = mm_charges
        .iter()
        .map(|c| c.fractional_position.map(|x| x.rem_euclid(1.0)))
        .collect();

    let mut local = vec![0.0; 3 * mm_charges.len()];
    for (&g_idx, &ng) in owned_g_indices.iter().zip(owned_n_g) {
        if g_idx == 0 || is_even_nyquist(dims, g_idx) {
            continue;
        }
        let ijk = [
            g_idx / (dims[1] * dims[2]),
            (g_idx / dims[2]) % dims[1],
            g_idx % dims[2],
        ];
        let miller: [f64; 3] = std::array::from_fn(|a| {
            if ijk[a] <= (dims[a] - 1) / 2 {
                ijk[a] as f64
            } else {
                ijk[a] as f64 - dims[a] as f64
            }
        });
        let g: [f64; 3] = std::array::from_fn(|axis| (0..3).map(|a| b[axis][a] * miller[a]).sum());
        let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
        if g2 <= 0.0 || g2 > g2_cut {
            continue;
        }
        let ng_conj = ng.conj();
        for (idx_a, (site, f)) in mm_charges.iter().zip(&mm_frac).enumerate() {
            let g_dot_r = TAU * (miller[0] * f[0] + miller[1] * f[1] + miller[2] * f[2]);
            let prefactor = (4.0 * PI * site.charge_e / g2)
                * (-0.5 * site.sigma_bohr * site.sigma_bohr * g2).exp();
            let im = (ng_conj * Complex64::from_polar(1.0, -g_dot_r)).im;
            let coeff = prefactor * im;
            let base = 3 * idx_a;
            local[base] += coeff * g[0];
            local[base + 1] += coeff * g[1];
            local[base + 2] += coeff * g[2];
        }
    }

    let mut global = vec![0.0; local.len()];
    comm.tree_sum_f64(&local, &mut global)?;
    if global.iter().any(|v| !v.is_finite()) {
        return Err(EmbeddingError::NonFinite(
            "mm_electronic_forces_distributed",
        ));
    }
    Ok(global.as_chunks::<3>().0.to_vec())
}

/// Pure-Rust FIPS 180-4 SHA-256 digest of a [`CesGridInput`], returned as 4 big-endian `u64` words.
pub fn ces_grid_digest(grid: &CesGridInput) -> [u64; 4] {
    let mut hasher = Sha256::new();
    for d in grid.dims {
        hasher.update(&(d as u64).to_le_bytes());
    }
    hasher.update(&(grid.rho_mm_e_per_bohr3.len() as u64).to_le_bytes());
    for &v in &grid.rho_mm_e_per_bohr3 {
        hasher.update(&v.to_bits().to_le_bytes());
    }
    match &grid.v_pauli_ha {
        None => hasher.update(&[0u8]),
        Some(vp) => {
            hasher.update(&[1u8]);
            hasher.update(&(vp.len() as u64).to_le_bytes());
            for &v in vp {
                hasher.update(&v.to_bits().to_le_bytes());
            }
        }
    }
    let bytes = hasher.finalize();
    std::array::from_fn(|i| {
        u64::from_be_bytes(bytes[i * 8..(i + 1) * 8].try_into().expect("8 bytes"))
    })
}

/// Minimal, dependency-free FIPS 180-4 SHA-256 hasher for deterministic grid identity digests.
struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for (&ki, &wi) in Self::K.iter().zip(&w) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(ki)
                .wrapping_add(wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) << 3);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: [u8; 64] = data[..64].try_into().expect("64 bytes");
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bits = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bits.to_be_bytes());
        let block = self.buf;
        self.compress(&block);
        let mut out = [0u8; 32];
        for (i, &word) in self.state.iter().enumerate() {
            out[4 * i..4 * (i + 1)].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ewald::{self, EwaldOptions};
    use dft_mpi::simulate;
    use dft_units::Hartree;

    fn skewed_cell() -> Cell {
        Cell::from_user_rows_bohr([[10.2, 0.6, 0.0], [-0.4, 9.8, 0.5], [0.3, -0.5, 11.1]]).unwrap()
    }

    fn sample_qm_ions() -> Vec<Ion> {
        vec![
            Ion {
                charge: 4.0,
                fractional_position: [0.15, 0.22, 0.31],
            },
            Ion {
                charge: 1.0,
                fractional_position: [0.37, 0.44, 0.28],
            },
        ]
    }

    fn sample_mm_charges(sigma: f64, net_charged: bool) -> Vec<MmCharge> {
        vec![
            MmCharge {
                charge_e: -0.834,
                fractional_position: [0.68, 0.73, 0.62],
                sigma_bohr: sigma,
            },
            MmCharge {
                charge_e: 0.417,
                fractional_position: [0.76, 0.81, 0.65],
                sigma_bohr: sigma,
            },
            MmCharge {
                charge_e: if net_charged { 0.917 } else { 0.417 },
                fractional_position: [0.61, 0.79, 0.72],
                sigma_bohr: sigma,
            },
        ]
    }

    #[test]
    fn sha256_matches_nist_vectors() {
        let mut h_empty = Sha256::new();
        h_empty.update(b"");
        let empty = h_empty.finalize();
        assert_eq!(
            empty,
            [
                0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f,
                0xb9, 0x24, 0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95, 0x99, 0x1b,
                0x78, 0x52, 0xb8, 0x55,
            ]
        );
        let mut h_abc = Sha256::new();
        h_abc.update(b"abc");
        let abc = h_abc.finalize();
        assert_eq!(
            abc,
            [
                0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
                0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
                0xf2, 0x00, 0x15, 0xad,
            ]
        );
    }

    #[test]
    fn ewald_qm_mm_matches_union_difference_at_sigma_zero() {
        let cell = skewed_cell();
        let qm = sample_qm_ions();
        for net_charged in [false, true] {
            let mm = sample_mm_charges(0.0, net_charged);
            let cross = ewald_qm_mm(&cell, &qm, &mm, None, 1.0e-14).unwrap();

            let mm_as_ions: Vec<Ion> = mm
                .iter()
                .map(|s| Ion {
                    charge: s.charge_e,
                    fractional_position: s.fractional_position,
                })
                .collect();
            let mut union = qm.clone();
            union.extend_from_slice(&mm_as_ions);

            let opts = EwaldOptions {
                eta: Some(cross.eta),
                tolerance: 1.0e-14,
            };
            let e_union = ewald::energy(&cell, &union, opts).unwrap().energy.0;
            let e_qm = ewald::energy(&cell, &qm, opts).unwrap().energy.0;
            let e_mm = ewald::energy(&cell, &mm_as_ions, opts).unwrap().energy.0;
            let expected_energy = e_union - e_qm - e_mm;
            assert!(
                (cross.energy_ha - expected_energy).abs() < 1.0e-13,
                "energy mismatch (charged={net_charged}): cross={} expected={} diff={:e}",
                cross.energy_ha,
                expected_energy,
                (cross.energy_ha - expected_energy).abs()
            );

            let f_union = ewald::forces(&cell, &union, opts).unwrap();
            let f_qm = ewald::forces(&cell, &qm, opts).unwrap();
            let f_mm = ewald::forces(&cell, &mm_as_ions, opts).unwrap();
            for i in 0..qm.len() {
                for axis in 0..3 {
                    let expected = f_union[i][axis] - f_qm[i][axis];
                    assert!(
                        (cross.qm_forces_ha_bohr[i][axis] - expected).abs() < 1.0e-13,
                        "QM force mismatch i={i} axis={axis}: got={} expected={}",
                        cross.qm_forces_ha_bohr[i][axis],
                        expected
                    );
                }
            }
            for a in 0..mm.len() {
                for axis in 0..3 {
                    let expected = f_union[qm.len() + a][axis] - f_mm[a][axis];
                    assert!(
                        (cross.mm_forces_ha_bohr[a][axis] - expected).abs() < 1.0e-13,
                        "MM force mismatch a={a} axis={axis}: got={} expected={}",
                        cross.mm_forces_ha_bohr[a][axis],
                        expected
                    );
                }
            }
        }
    }

    #[test]
    fn ewald_qm_mm_is_eta_independent_for_point_and_gaussian_charges() {
        let cell = skewed_cell();
        let qm = sample_qm_ions();
        let etas = [0.16, 0.25, 0.41];
        for sigma in [0.0, 0.6] {
            for net_charged in [false, true] {
                let mm = sample_mm_charges(sigma, net_charged);
                let results: Vec<_> = etas
                    .iter()
                    .map(|&eta| ewald_qm_mm(&cell, &qm, &mm, Some(eta), 1.0e-14).unwrap())
                    .collect();
                let r0 = &results[0];
                for r in &results[1..] {
                    assert!(
                        (r.energy_ha - r0.energy_ha).abs() < 1.0e-12,
                        "eta-dependence in energy (sigma={sigma}, charged={net_charged}): {:e}",
                        (r.energy_ha - r0.energy_ha).abs()
                    );
                    for (fa, fb) in r.qm_forces_ha_bohr.iter().zip(&r0.qm_forces_ha_bohr) {
                        for axis in 0..3 {
                            assert!((fa[axis] - fb[axis]).abs() < 1.0e-12);
                        }
                    }
                    for (fa, fb) in r.mm_forces_ha_bohr.iter().zip(&r0.mm_forces_ha_bohr) {
                        for axis in 0..3 {
                            assert!((fa[axis] - fb[axis]).abs() < 1.0e-12);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn ewald_qm_mm_analytic_forces_match_central_fd_and_newtons_third_law() {
        let cell = skewed_cell();
        let qm = sample_qm_ions();
        let h = 1.0e-6;
        for sigma in [0.0, 0.6] {
            let mm = sample_mm_charges(sigma, true);
            let res = ewald_qm_mm(&cell, &qm, &mm, None, 1.0e-14).unwrap();

            // Exact Newton's 3rd law: sum F_QM + sum F_MM == 0.
            let mut net = [0.0; 3];
            for f in res.qm_forces_ha_bohr.iter().chain(&res.mm_forces_ha_bohr) {
                for axis in 0..3 {
                    net[axis] += f[axis];
                }
            }
            for (axis, &comp) in net.iter().enumerate() {
                assert!(
                    comp.abs() < 1.0e-14,
                    "Newton 3rd law violated on axis {axis}: {:e}",
                    comp
                );
            }

            // Central FD on every QM ion.
            for i in 0..qm.len() {
                let r0 = cell.fractional_to_cartesian_bohr(qm[i].fractional_position);
                for axis in 0..3 {
                    let mut plus = qm.clone();
                    let mut minus = qm.clone();
                    let mut rp = r0;
                    let mut rm = r0;
                    rp[axis] += h;
                    rm[axis] -= h;
                    plus[i].fractional_position = cell.cartesian_bohr_to_fractional(rp);
                    minus[i].fractional_position = cell.cartesian_bohr_to_fractional(rm);
                    let ep = ewald_qm_mm(&cell, &plus, &mm, None, 1.0e-14)
                        .unwrap()
                        .energy_ha;
                    let em = ewald_qm_mm(&cell, &minus, &mm, None, 1.0e-14)
                        .unwrap()
                        .energy_ha;
                    let fd = -(ep - em) / (2.0 * h);
                    assert!(
                        (res.qm_forces_ha_bohr[i][axis] - fd).abs() < 1.0e-10,
                        "QM FD mismatch (sigma={sigma}, i={i}, axis={axis}): analytic={} fd={} diff={:e}",
                        res.qm_forces_ha_bohr[i][axis],
                        fd,
                        (res.qm_forces_ha_bohr[i][axis] - fd).abs()
                    );
                }
            }

            // Central FD on every MM site.
            for a in 0..mm.len() {
                let r0 = cell.fractional_to_cartesian_bohr(mm[a].fractional_position);
                for axis in 0..3 {
                    let mut plus = mm.clone();
                    let mut minus = mm.clone();
                    let mut rp = r0;
                    let mut rm = r0;
                    rp[axis] += h;
                    rm[axis] -= h;
                    plus[a].fractional_position = cell.cartesian_bohr_to_fractional(rp);
                    minus[a].fractional_position = cell.cartesian_bohr_to_fractional(rm);
                    let ep = ewald_qm_mm(&cell, &qm, &plus, None, 1.0e-14)
                        .unwrap()
                        .energy_ha;
                    let em = ewald_qm_mm(&cell, &qm, &minus, None, 1.0e-14)
                        .unwrap()
                        .energy_ha;
                    let fd = -(ep - em) / (2.0 * h);
                    assert!(
                        (res.mm_forces_ha_bohr[a][axis] - fd).abs() < 1.0e-10,
                        "MM FD mismatch (sigma={sigma}, a={a}, axis={axis}): analytic={} fd={} diff={:e}",
                        res.mm_forces_ha_bohr[a][axis],
                        fd,
                        (res.mm_forces_ha_bohr[a][axis] - fd).abs()
                    );
                }
            }
        }
    }

    #[test]
    fn coincident_site_rejected_at_sigma_zero_and_finite_at_sigma_positive() {
        let cell = skewed_cell();
        let qm = vec![Ion {
            charge: 2.0,
            fractional_position: [0.25, 0.35, 0.45],
        }];
        let mm_point = vec![MmCharge {
            charge_e: -0.5,
            fractional_position: [1.25, -0.65, 0.45], // periodic image of QM ion
            sigma_bohr: 0.0,
        }];
        let err = ewald_qm_mm(&cell, &qm, &mm_point, None, 1.0e-14).unwrap_err();
        assert!(matches!(
            err,
            EmbeddingError::CoincidentSite {
                qm_index: 0,
                mm_index: 0
            }
        ));

        let mm_smeared = vec![MmCharge {
            charge_e: -0.5,
            fractional_position: [1.25, -0.65, 0.45],
            sigma_bohr: 0.7,
        }];
        let at_zero = ewald_qm_mm(&cell, &qm, &mm_smeared, Some(0.25), 1.0e-14).unwrap();
        let at_zero_eta2 = ewald_qm_mm(&cell, &qm, &mm_smeared, Some(0.40), 1.0e-14).unwrap();
        assert!((at_zero.energy_ha - at_zero_eta2.energy_ha).abs() < 1.0e-12);
        for axis in 0..3 {
            assert!(at_zero.qm_forces_ha_bohr[0][axis].abs() < 1.0e-13);
            assert!(at_zero.mm_forces_ha_bohr[0][axis].abs() < 1.0e-13);
        }

        // Smooth continuity as r -> 0 (exercises Taylor expansion branch).
        let mut shifted = mm_smeared.clone();
        let r0 = cell.fractional_to_cartesian_bohr([0.25, 0.35, 0.45]);
        shifted[0].fractional_position =
            cell.cartesian_bohr_to_fractional([r0[0] + 1.0e-5, r0[1], r0[2]]);
        let near_zero = ewald_qm_mm(&cell, &qm, &shifted, Some(0.25), 1.0e-14).unwrap();
        assert!((near_zero.energy_ha - at_zero.energy_ha).abs() < 1.0e-9);
    }

    #[test]
    fn sigma_invariance_outside_mm_cores_and_ces_grid_spectral_forces() {
        let cell =
            Cell::from_user_rows_bohr([[14.0, 0.0, 0.0], [0.0, 14.0, 0.0], [0.0, 0.0, 14.0]])
                .unwrap();
        let density_basis = PlaneWaveBasis::new(&cell, Hartree(36.0)).unwrap();
        let grid = FftGridSpec::new(&density_basis, &density_basis, None).unwrap();
        let dims = grid.dims();
        let qm = vec![Ion {
            charge: 2.0,
            fractional_position: [0.1, 0.1, 0.1],
        }];

        // Compare sigma = 0.85 vs sigma = 1.10 (both well-resolved by G_max^2 = 72 Bohr^-2,
        // exp(-0.5*0.85^2*72) < 1e-11, and well-localized compared to distance 12.12 Bohr)
        // for a net-charged MM site at [0.5, 0.5, 0.5].
        let cfg1 = EmbeddingConfig {
            mm_charges: vec![MmCharge {
                charge_e: 1.0,
                fractional_position: [0.5, 0.5, 0.5],
                sigma_bohr: 0.85,
            }],
            ..EmbeddingConfig::default()
        };
        let cfg2 = EmbeddingConfig {
            mm_charges: vec![MmCharge {
                charge_e: 1.0,
                fractional_position: [0.5, 0.5, 0.5],
                sigma_bohr: 1.10,
            }],
            ..EmbeddingConfig::default()
        };
        let p1 = prepare(&cell, dims, &density_basis, &qm, &cfg1).unwrap();
        let p2 = prepare(&cell, dims, &density_basis, &qm, &cfg2).unwrap();
        // Outside the Gaussian core (voxel (0,0,0), distance 7*sqrt(3) = 12.12 Bohr > 17*sigma),
        // the reconciled V_MM(r) = -phi_tilde(r) + alpha_MM^sm is sigma-independent even for Q_mm != 0!
        assert!(
            (p1.v_mm_es_full[0] - p2.v_mm_es_full[0]).abs() < 1.0e-10,
            "V_MM(0) not sigma-invariant outside core: p1={} p2={} diff={:e}",
            p1.v_mm_es_full[0],
            p2.v_mm_es_full[0],
            (p1.v_mm_es_full[0] - p2.v_mm_es_full[0]).abs()
        );
        // And ion_mm_ha for QM ion at [0.1, 0.1, 0.1] (distance ~ 9.7 Bohr) is also sigma-invariant!
        assert!(
            (p1.ion_mm_ha - p2.ion_mm_ha).abs() < 1.0e-10,
            "E_ion_MM not sigma-invariant outside core: diff={:e}",
            (p1.ion_mm_ha - p2.ion_mm_ha).abs()
        );

        // DFT-CES 3D grid spectral QM-ion force vs central FD on a skewed cell!
        let scell = skewed_cell();
        let sdims = [8, 9, 10];
        let sbasis = PlaneWaveBasis::new(&scell, Hartree(2.0)).unwrap();
        let n_tot = sdims[0] * sdims[1] * sdims[2];
        let mut rho_mm = vec![0.0; n_tot];
        for i in 0..sdims[0] {
            for j in 0..sdims[1] {
                for k in 0..sdims[2] {
                    let fx = i as f64 / sdims[0] as f64;
                    let fy = j as f64 / sdims[1] as f64;
                    let fz = k as f64 / sdims[2] as f64;
                    rho_mm[(i * sdims[1] + j) * sdims[2] + k] = 0.03 * (TAU * fx).sin()
                        + 0.02 * (TAU * (fy + 2.0 * fz)).cos()
                        - 0.015 * (TAU * (fx - fy)).sin();
                }
            }
        }
        let ces_cfg = EmbeddingConfig {
            ces_grid: Some(CesGridInput {
                dims: sdims,
                rho_mm_e_per_bohr3: rho_mm,
                v_pauli_ha: Some(vec![0.05; n_tot]),
            }),
            ..EmbeddingConfig::default()
        };
        let qm_skew = sample_qm_ions();
        let prep = prepare(&scell, sdims, &sbasis, &qm_skew, &ces_cfg).unwrap();
        // 4th-order central FD at h = 2e-4 Bohr eliminates O(h^2) truncation while
        // keeping f64 roundoff below 1e-11 Ha/Bohr.
        let h = 2.0e-4;
        for i in 0..qm_skew.len() {
            let r0 = scell.fractional_to_cartesian_bohr(qm_skew[i].fractional_position);
            for axis in 0..3 {
                let eval = |delta: f64| -> f64 {
                    let mut shifted = qm_skew.clone();
                    let mut r = r0;
                    r[axis] += delta;
                    shifted[i].fractional_position = scell.cartesian_bohr_to_fractional(r);
                    prepare(&scell, sdims, &sbasis, &shifted, &ces_cfg)
                        .unwrap()
                        .ion_mm_ha
                };
                let fd = -(-eval(2.0 * h) + 8.0 * eval(h) - 8.0 * eval(-h) + eval(-2.0 * h))
                    / (12.0 * h);
                assert!(
                    (prep.qm_ion_forces_ha_bohr[i][axis] - fd).abs() < 1.0e-11,
                    "CES grid spectral force mismatch i={i} axis={axis}: analytic={} fd={} diff={:e}",
                    prep.qm_ion_forces_ha_bohr[i][axis],
                    fd,
                    (prep.qm_ion_forces_ha_bohr[i][axis] - fd).abs()
                );
            }
        }
    }

    #[test]
    fn zero_embedding_gives_identically_zero_fields_energies_and_forces() {
        let cell = skewed_cell();
        let basis = PlaneWaveBasis::new(&cell, Hartree(3.0)).unwrap();
        let dims = FftGridSpec::new(&basis, &basis, None).unwrap().dims();
        let n_tot = dims[0] * dims[1] * dims[2];
        let qm = sample_qm_ions();
        let cfg = EmbeddingConfig {
            mm_charges: vec![MmCharge {
                charge_e: 0.0,
                fractional_position: [0.6, 0.7, 0.8],
                sigma_bohr: 0.5,
            }],
            ces_grid: Some(CesGridInput {
                dims,
                rho_mm_e_per_bohr3: vec![0.0; n_tot],
                v_pauli_ha: None,
            }),
            ..EmbeddingConfig::default()
        };
        let prep = prepare(&cell, dims, &basis, &qm, &cfg).unwrap();
        assert_eq!(prep.alpha_mm_sm_ha, 0.0);
        assert_eq!(prep.ion_mm_ha, 0.0);
        assert!(prep.v_mm_es_full.iter().all(|&v| v == 0.0));
        assert!(prep.v_ext_full.iter().all(|&v| v == 0.0));
        assert!(
            prep.qm_ion_forces_ha_bohr
                .iter()
                .flatten()
                .all(|&v| v == 0.0)
        );
        assert!(
            prep.mm_ion_forces_ha_bohr
                .iter()
                .flatten()
                .all(|&v| v == 0.0)
        );
    }

    #[test]
    fn mm_electronic_forces_match_fd_and_distributed_mpi() {
        let cell = skewed_cell();
        let basis = PlaneWaveBasis::new(&cell, Hartree(4.0)).unwrap();
        let grid = FftGridSpec::new(&basis, &basis, None).unwrap();
        let dims = grid.dims();
        let n_tot = dims[0] * dims[1] * dims[2];
        let dv = cell.volume_bohr3() / n_tot as f64;

        // Smooth positive mock electron density.
        let mut n_real = Array3::<Complex64>::zeros(dims);
        for i in 0..dims[0] {
            for j in 0..dims[1] {
                for k in 0..dims[2] {
                    let fx = i as f64 / dims[0] as f64;
                    let fy = j as f64 / dims[1] as f64;
                    let fz = k as f64 / dims[2] as f64;
                    let val = 0.1
                        + 0.03 * (TAU * fx).cos()
                        + 0.02 * (TAU * (fy - fz)).sin()
                        + 0.01 * (TAU * (fx + fy + fz)).cos();
                    n_real[[i, j, k]] = Complex64::new(val, 0.0);
                }
            }
        }
        let mut fft = FftPlan3d::new(dims).unwrap();
        let mut n_g_full = Array3::<Complex64>::zeros(dims);
        fft.to_reciprocal(&n_real, &mut n_g_full).unwrap();
        let n_g_basis = grid.gather(&n_g_full).unwrap();

        let mm = sample_mm_charges(0.55, true);
        let analytic = mm_electronic_forces(&cell, dims, &basis, &n_g_basis, &mm).unwrap();

        // 4th-order central FD of E_el_MM = dv * sum_r n(r) V_MM(r).
        let h = 2.0e-4;
        let energy_for = |sites: &[MmCharge]| -> f64 {
            let cfg = EmbeddingConfig {
                mm_charges: sites.to_vec(),
                ..EmbeddingConfig::default()
            };
            let prep = prepare(&cell, dims, &basis, &[], &cfg).unwrap();
            dv * n_real
                .iter()
                .zip(&prep.v_mm_es_full)
                .map(|(n, &v)| n.re * v)
                .sum::<f64>()
        };
        for a in 0..mm.len() {
            let r0 = cell.fractional_to_cartesian_bohr(mm[a].fractional_position);
            for axis in 0..3 {
                let eval = |delta: f64| -> f64 {
                    let mut shifted = mm.clone();
                    let mut r = r0;
                    r[axis] += delta;
                    shifted[a].fractional_position = cell.cartesian_bohr_to_fractional(r);
                    energy_for(&shifted)
                };
                let fd = -(-eval(2.0 * h) + 8.0 * eval(h) - 8.0 * eval(-h) + eval(-2.0 * h))
                    / (12.0 * h);
                assert!(
                    (analytic[a][axis] - fd).abs() < 1.0e-10,
                    "MM el force FD mismatch a={a} axis={axis}: analytic={} fd={} diff={:e}",
                    analytic[a][axis],
                    fd,
                    (analytic[a][axis] - fd).abs()
                );
            }
        }

        // Verify 4-rank simulated MPI distribution matches serial mm_electronic_forces.
        let g2_cut = 2.0 * basis.cutoff().0 * (1.0 + dft_basis::CUTOFF_TOLERANCE);
        let full_slice = n_g_full.as_slice().unwrap();
        let distributed = simulate(4, |comm| {
            let rank = comm.rank();
            let size = comm.size();
            let owned_idx: Vec<usize> = (0..n_tot).filter(|&idx| idx % size == rank).collect();
            let owned_ng: Vec<Complex64> = owned_idx.iter().map(|&idx| full_slice[idx]).collect();
            mm_electronic_forces_distributed(comm, &cell, dims, &owned_idx, &owned_ng, g2_cut, &mm)
                .unwrap()
        });
        for rank_forces in distributed {
            for (fa, fb) in analytic.iter().zip(&rank_forces) {
                for axis in 0..3 {
                    assert!((fa[axis] - fb[axis]).abs() < 1.0e-13);
                }
            }
        }
    }
}
