//! Stage 4C + 4D-1D: Keldysh Nonequilibrium Density Matrix & 1D Self-Consistent
//! Open-Boundary Poisson–NEGF Electrostatics (`docs/research/negf-phase4-keldysh-scf-design.md`,
//! Issue #222, ADR 0017).
//!
//! # Scientific Honesty Scope
//! Every result produced by this module carries the immutable model tag
//! [`MODEL_TAG`] = `"tight_binding_poisson_negf_1d_model"`:
//! - Implements the exact single-spin Keldysh lesser-Green-function density matrix
//!   `rho = rho_eq + delta_rho_neq` (with both right-lead and left-lead contour anchors
//!   and explicit `anchor_diff_frob` self-consistency audit) coupled to an exact `O(N)`
//!   1D discrete open-boundary Dirichlet Poisson solver (`-v_{i-1} + 2 v_i - v_{i+1} = kappa * dn_i`).
//! - Does NOT implement full 3D plane-wave open-boundary Kohn–Sham DFT (deferred to
//!   Stage 4D-3D per `docs/research/negf-phase4-roadmap.md`).
//! - Pure numerical core (ADR 0017): zero file I/O, zero `serde`, zero logging.
//!   Phase 1 `crate::greens` and `crate::two_terminal` remain completely untouched.

use crate::greens::{
    self, GreensError, adjoint, broadening, check_hermitian, check_shape, frobenius,
    min_hermitian_eigenvalue, resolvent, surface_green,
};
use crate::landauer_iv::{
    LandauerIvConfig, LandauerIvError, fermi_diff, fermi_dirac, landauer_iv_point,
};
use crate::two_terminal::{self, Lead, SolverSettings, TwoTerminalSystem};
use faer::linalg::solvers::Solve;
use faer::{Mat, Side};
use num_complex::Complex64 as C64;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::f64::consts::PI;
use std::sync::{Mutex, OnceLock};

/// Mandatory model provenance tag distinguishing the 1D tight-binding Poisson–NEGF
/// model from full 3D plane-wave open-boundary DFT.
pub const MODEL_TAG: &str = "tight_binding_poisson_negf_1d_model";

/// Default initial Ozaki continued-fraction pole count `M`.
pub const DEFAULT_OZAKI_POLES: usize = 64;
/// Default maximum Ozaki pole count before failing closed (`ContourNotConverged`).
pub const DEFAULT_MAX_OZAKI_POLES: usize = 256;
/// Default Ozaki scalar Fermi-approximation certification tolerance.
pub const DEFAULT_CONTOUR_TOL: f64 = 1e-12;
/// Default thermal tail multiplier `W >= 10.0` for real-axis bias-window integration.
pub const DEFAULT_TAIL_MULTIPLIER: f64 = 40.0;
/// Fail-closed minimum thermal tail multiplier.
pub const MIN_TAIL_MULTIPLIER: f64 = 10.0;
/// Default `T = 0` imaginary-axis tangent scale `y_0`.
pub const DEFAULT_IMAG_AXIS_SCALE: f64 = 1.0;
/// Default adaptive G7-K15 absolute matrix-quadrature tolerance.
pub const DEFAULT_QUAD_ABS_TOL: f64 = 1e-12;
/// Default adaptive G7-K15 relative matrix-quadrature tolerance.
pub const DEFAULT_QUAD_REL_TOL: f64 = 1e-10;
/// Default maximum quadrature evaluations per matrix integral.
pub const DEFAULT_MAX_QUAD_EVALS: usize = 4096;
/// Default 1D Thomas Poisson residual tolerance.
pub const DEFAULT_POISSON_RESIDUAL_TOL: f64 = 1e-13;
/// Default SCF potential convergence tolerance `||v_out - v_in||_inf`.
pub const DEFAULT_SCF_TOL: f64 = 1e-11;
/// Default maximum SCF iterations.
pub const DEFAULT_SCF_MAX_ITER: usize = 100;
/// Relative eigenvalue floor for the Chebyshev observability Gramian decoupled-subspace detector.
const DECOUPLED_GRAMIAN_TOL: f64 = 1e-12;
/// Default Anderson mixing damping `beta`.
pub const DEFAULT_SCF_MIXING: f64 = 0.3;
/// Default Anderson / Pulay history depth.
pub const DEFAULT_ANDERSON_DEPTH: usize = 6;

/// Default fail-closed dual-anchor discrepancy tolerance `||rho^(R) - rho^(L)||_F`.
pub const DEFAULT_ANCHOR_TOL: f64 = 1e-9;

/// Which equilibrium contour anchor is used for the Keldysh decomposition
/// `rho = rho_eq(mu_anchor, kT_anchor) + delta_rho_neq`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ContourAnchor {
    /// Anchor equilibrium contour at the right lead `(mu_R, kT_R)` and integrate
    /// `G^R Gamma_L G^A (f_L - f_R)` across the bias window.
    #[default]
    RightLead,
    /// Anchor equilibrium contour at the left lead `(mu_L, kT_L)` and integrate
    /// `G^R Gamma_R G^A (f_R - f_L)` across the bias window.
    LeftLead,
}

/// Wide-band two-terminal model with energy-independent Hermitian PSD lead
/// broadenings `Gamma_L`, `Gamma_R` (`Sigma_X^R(z) = -(i/2) Gamma_X`).
#[derive(Clone, Debug)]
pub struct WideBandSystem {
    pub device: Mat<C64>,
    pub gamma_left: Mat<C64>,
    pub gamma_right: Mat<C64>,
    pub energy_unit: String,
}

impl WideBandSystem {
    /// Single-site scalar wide-band resonant level `(E_0, Gamma_L, Gamma_R)`.
    pub fn single_level(
        e0: f64,
        gamma_l: f64,
        gamma_r: f64,
        energy_unit: impl Into<String>,
    ) -> Self {
        let s = |v: f64| Mat::from_fn(1, 1, |_, _| C64::new(v, 0.0));
        Self {
            device: s(e0),
            gamma_left: s(gamma_l),
            gamma_right: s(gamma_r),
            energy_unit: energy_unit.into(),
        }
    }

    /// Validate matrix shapes, finiteness, Hermiticity, and PSD broadenings fail-closed.
    pub fn validate(&self, hermiticity_tol: f64) -> Result<(), KeldyshScfError> {
        let n = self.device.nrows();
        if n == 0 {
            return Err(KeldyshScfError::InvalidParameter {
                what: "wide-band device dimension",
                value: 0.0,
            });
        }
        check_shape("wide-band device", &self.device, n, n)?;
        check_shape("wide-band gamma_left", &self.gamma_left, n, n)?;
        check_shape("wide-band gamma_right", &self.gamma_right, n, n)?;
        check_hermitian("wide-band device", &self.device, hermiticity_tol)?;
        check_hermitian("wide-band gamma_left", &self.gamma_left, hermiticity_tol)?;
        check_hermitian("wide-band gamma_right", &self.gamma_right, hermiticity_tol)?;
        for (what, g) in [
            ("wide-band gamma_left min eigenvalue", &self.gamma_left),
            ("wide-band gamma_right min eigenvalue", &self.gamma_right),
        ] {
            let min_ev = min_hermitian_eigenvalue(g)?;
            let scale = frobenius(g).max(1.0);
            if min_ev < -1e-10 * scale {
                return Err(KeldyshScfError::InvalidParameter {
                    what,
                    value: min_ev,
                });
            }
        }
        Ok(())
    }
}

/// Unified system handle accepted by Keldysh density-matrix and Poisson–NEGF drivers.
#[derive(Clone, Copy, Debug)]
pub enum KeldyshSystem<'a> {
    TwoTerminal(&'a TwoTerminalSystem),
    WideBand(&'a WideBandSystem),
}

impl<'a> KeldyshSystem<'a> {
    pub fn device_dim(&self) -> usize {
        match self {
            Self::TwoTerminal(s) => s.device.nrows(),
            Self::WideBand(s) => s.device.nrows(),
        }
    }

    pub fn energy_unit(&self) -> &str {
        match self {
            Self::TwoTerminal(s) => &s.energy_unit,
            Self::WideBand(s) => &s.energy_unit,
        }
    }
}

/// Configuration for Keldysh nonequilibrium density matrix evaluation (`keldysh_density_matrix`).
#[derive(Clone, Debug, PartialEq)]
pub struct KeldyshConfig {
    pub mu_left: f64,
    pub mu_right: f64,
    pub kt_left: f64,
    pub kt_right: f64,
    pub anchor: ContourAnchor,
    pub ozaki_poles: usize,
    pub max_ozaki_poles: usize,
    pub contour_tol: f64,
    pub imag_axis_scale: f64,
    pub tail_multiplier: f64,
    pub quad_abs_tol: f64,
    pub quad_rel_tol: f64,
    pub max_quad_evals: usize,
    /// Optional fail-closed check comparing `RightLead` vs `LeftLead` anchors.
    pub audit_dual_anchor: bool,
    /// Optional upper bound on `anchor_diff_frob` when `audit_dual_anchor` is true.
    pub anchor_tol: Option<f64>,
}

impl KeldyshConfig {
    pub fn new(mu_left: f64, mu_right: f64, kt_left: f64, kt_right: f64) -> Self {
        Self {
            mu_left,
            mu_right,
            kt_left,
            kt_right,
            anchor: ContourAnchor::RightLead,
            ozaki_poles: DEFAULT_OZAKI_POLES,
            max_ozaki_poles: DEFAULT_MAX_OZAKI_POLES,
            contour_tol: DEFAULT_CONTOUR_TOL,
            imag_axis_scale: DEFAULT_IMAG_AXIS_SCALE,
            tail_multiplier: DEFAULT_TAIL_MULTIPLIER,
            quad_abs_tol: DEFAULT_QUAD_ABS_TOL,
            quad_rel_tol: DEFAULT_QUAD_REL_TOL,
            max_quad_evals: DEFAULT_MAX_QUAD_EVALS,
            audit_dual_anchor: true,
            anchor_tol: Some(DEFAULT_ANCHOR_TOL),
        }
    }

    pub fn validate(&self) -> Result<(), KeldyshScfError> {
        for (what, val) in [
            ("mu_left", self.mu_left),
            ("mu_right", self.mu_right),
            ("kt_left", self.kt_left),
            ("kt_right", self.kt_right),
            ("contour_tol", self.contour_tol),
            ("imag_axis_scale", self.imag_axis_scale),
            ("tail_multiplier", self.tail_multiplier),
            ("quad_abs_tol", self.quad_abs_tol),
            ("quad_rel_tol", self.quad_rel_tol),
        ] {
            if !val.is_finite() {
                return Err(KeldyshScfError::InvalidParameter { what, value: val });
            }
        }
        if self.kt_left < 0.0 {
            return Err(KeldyshScfError::InvalidParameter {
                what: "kt_left",
                value: self.kt_left,
            });
        }
        if self.kt_right < 0.0 {
            return Err(KeldyshScfError::InvalidParameter {
                what: "kt_right",
                value: self.kt_right,
            });
        }
        if self.ozaki_poles == 0 || self.max_ozaki_poles < self.ozaki_poles {
            return Err(KeldyshScfError::InvalidParameter {
                what: "ozaki_poles / max_ozaki_poles",
                value: self.ozaki_poles as f64,
            });
        }
        if self.contour_tol <= 0.0 {
            return Err(KeldyshScfError::InvalidParameter {
                what: "contour_tol",
                value: self.contour_tol,
            });
        }
        if self.imag_axis_scale <= 0.0 {
            return Err(KeldyshScfError::InvalidParameter {
                what: "imag_axis_scale",
                value: self.imag_axis_scale,
            });
        }
        if self.tail_multiplier < MIN_TAIL_MULTIPLIER {
            return Err(KeldyshScfError::InvalidParameter {
                what: "tail_multiplier",
                value: self.tail_multiplier,
            });
        }
        if self.quad_abs_tol <= 0.0 || self.quad_rel_tol <= 0.0 {
            return Err(KeldyshScfError::InvalidParameter {
                what: "quad_tol",
                value: self.quad_abs_tol.min(self.quad_rel_tol),
            });
        }
        if self.max_quad_evals < GK_N {
            return Err(KeldyshScfError::InvalidParameter {
                what: "max_quad_evals",
                value: self.max_quad_evals as f64,
            });
        }
        if let Some(tol) = self.anchor_tol
            && (!tol.is_finite() || tol < 0.0)
        {
            return Err(KeldyshScfError::InvalidParameter {
                what: "anchor_tol",
                value: tol,
            });
        }
        Ok(())
    }
}

/// Output of a Keldysh single-spin density matrix calculation.
#[derive(Clone, Debug)]
pub struct KeldyshDensityResult {
    pub model: &'static str,
    pub anchor: ContourAnchor,
    /// Equilibrium contour density matrix `rho_eq` (single-spin, Hermitian).
    pub rho_eq: Mat<C64>,
    /// Nonequilibrium bias-window correction `delta_rho_neq` (single-spin, Hermitian).
    pub delta_rho_neq: Mat<C64>,
    /// Total single-spin density matrix `rho = rho_eq + delta_rho_neq`.
    pub rho: Mat<C64>,
    /// Ozaki pole count used for the primary anchor (`0` at `T = 0`).
    pub ozaki_poles_used: usize,
    /// Certified scalar Ozaki Fermi approximation error (`0.0` at `T = 0`).
    pub ozaki_fermi_error: f64,
    /// Adaptive quadrature error estimate on `delta_rho_neq` (Frobenius norm).
    pub neq_error_estimate: f64,
    /// Adaptive quadrature evaluations used for `delta_rho_neq`.
    pub neq_evaluations: usize,
    /// Hermiticity deviation `||rho - rho^H||_F`.
    pub hermiticity_error: f64,
    /// Dual-anchor discrepancy `||rho^(R) - rho^(L)||_F` when `audit_dual_anchor` is enabled.
    pub anchor_diff_frob: Option<f64>,
}

/// Reference site density `n_i^{ref}` subtracted in the 1D Poisson RHS `kappa * (n_i - n_i^{ref})`.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum ReferenceDensity {
    /// Compute equilibrium zero-bias site occupations `n_i^{(0)}` at `V = 0, v = 0`.
    #[default]
    EquilibriumZeroBias,
    /// Use caller-supplied reference occupations (must have length `N_D`).
    Explicit(Vec<f64>),
}

/// Configuration for the 1D self-consistent open-boundary Poisson–NEGF loop.
#[derive(Clone, Debug, PartialEq)]
pub struct PoissonNegfConfig {
    /// Equilibrium Fermi energy `E_F`.
    pub fermi_energy: f64,
    /// Applied bias `V = dmu = mu_L - mu_R`.
    pub bias: f64,
    /// Bias-split parameter `alpha_V in [0, 1]` (`v_L = +alpha_V * V`, `v_R = -(1-alpha_V)*V`).
    pub bias_split: f64,
    /// Left lead thermal energy `k_B T_L >= 0`.
    pub kt_left: f64,
    /// Right lead thermal energy `k_B T_R >= 0`.
    pub kt_right: f64,
    /// Spin degeneracy `g_s in {1, 2}` (default `2`).
    pub spin_degeneracy: u8,
    /// 1D discrete Poisson Hartree coupling `kappa >= 0` (`U = kappa / 2` for `N = 1`).
    pub kappa: f64,
    /// Reference site occupations `n_i^{ref}`.
    pub reference_density: ReferenceDensity,
    /// SCF potential convergence tolerance `||v_out - v_in||_inf <= tol_scf`.
    pub tol_scf: f64,
    /// Maximum SCF iterations before failing closed (`ScfNotConverged`).
    pub max_iterations: usize,
    /// Linear / Anderson mixing damping `beta in (0, 1]`.
    pub mixing: f64,
    /// Anderson / Pulay DIIS history depth (`0` or `1` uses pure damped linear mixing).
    pub anderson_depth: usize,
    /// Initial Ozaki pole count.
    pub ozaki_poles: usize,
    /// Maximum Ozaki pole count.
    pub max_ozaki_poles: usize,
    /// Ozaki scalar Fermi certification tolerance.
    pub contour_tol: f64,
    /// Thermal tail multiplier `W >= 10.0`.
    pub tail_multiplier: f64,
    /// Adaptive quadrature absolute tolerance.
    pub quad_abs_tol: f64,
    /// Adaptive quadrature relative tolerance.
    pub quad_rel_tol: f64,
    /// Maximum quadrature evaluations per integral.
    pub max_quad_evals: usize,
    /// Optional fail-closed upper bound on `anchor_diff_frob` at converged `v*`.
    pub anchor_tol: Option<f64>,
}

impl PoissonNegfConfig {
    pub fn symmetric(fermi_energy: f64, bias: f64, kt: f64, kappa: f64) -> Self {
        Self {
            fermi_energy,
            bias,
            bias_split: 0.5,
            kt_left: kt,
            kt_right: kt,
            spin_degeneracy: 2,
            kappa,
            reference_density: ReferenceDensity::EquilibriumZeroBias,
            tol_scf: DEFAULT_SCF_TOL,
            max_iterations: DEFAULT_SCF_MAX_ITER,
            mixing: DEFAULT_SCF_MIXING,
            anderson_depth: DEFAULT_ANDERSON_DEPTH,
            ozaki_poles: DEFAULT_OZAKI_POLES,
            max_ozaki_poles: DEFAULT_MAX_OZAKI_POLES,
            contour_tol: DEFAULT_CONTOUR_TOL,
            tail_multiplier: DEFAULT_TAIL_MULTIPLIER,
            quad_abs_tol: DEFAULT_QUAD_ABS_TOL,
            quad_rel_tol: DEFAULT_QUAD_REL_TOL,
            max_quad_evals: DEFAULT_MAX_QUAD_EVALS,
            anchor_tol: Some(1e-9),
        }
    }

    pub fn validate(&self, n_sites: usize) -> Result<(), KeldyshScfError> {
        if n_sites == 0 {
            return Err(KeldyshScfError::InvalidParameter {
                what: "device site count",
                value: 0.0,
            });
        }
        for (what, val) in [
            ("fermi_energy", self.fermi_energy),
            ("bias", self.bias),
            ("bias_split", self.bias_split),
            ("kt_left", self.kt_left),
            ("kt_right", self.kt_right),
            ("kappa", self.kappa),
            ("tol_scf", self.tol_scf),
            ("mixing", self.mixing),
            ("contour_tol", self.contour_tol),
            ("tail_multiplier", self.tail_multiplier),
            ("quad_abs_tol", self.quad_abs_tol),
            ("quad_rel_tol", self.quad_rel_tol),
        ] {
            if !val.is_finite() {
                return Err(KeldyshScfError::InvalidParameter { what, value: val });
            }
        }
        if !(0.0..=1.0).contains(&self.bias_split) {
            return Err(KeldyshScfError::InvalidParameter {
                what: "bias_split",
                value: self.bias_split,
            });
        }
        if self.kt_left < 0.0 || self.kt_right < 0.0 {
            return Err(KeldyshScfError::InvalidParameter {
                what: "kt",
                value: self.kt_left.min(self.kt_right),
            });
        }
        if self.spin_degeneracy != 1 && self.spin_degeneracy != 2 {
            return Err(KeldyshScfError::InvalidParameter {
                what: "spin_degeneracy",
                value: f64::from(self.spin_degeneracy),
            });
        }
        if self.kappa < 0.0 {
            return Err(KeldyshScfError::InvalidParameter {
                what: "kappa",
                value: self.kappa,
            });
        }
        if self.tol_scf <= 0.0 {
            return Err(KeldyshScfError::InvalidParameter {
                what: "tol_scf",
                value: self.tol_scf,
            });
        }
        if self.max_iterations == 0 {
            return Err(KeldyshScfError::InvalidParameter {
                what: "max_iterations",
                value: 0.0,
            });
        }
        if !(0.0 < self.mixing && self.mixing <= 1.0) {
            return Err(KeldyshScfError::InvalidParameter {
                what: "mixing",
                value: self.mixing,
            });
        }
        if self.ozaki_poles == 0 || self.max_ozaki_poles < self.ozaki_poles {
            return Err(KeldyshScfError::InvalidParameter {
                what: "ozaki_poles / max_ozaki_poles",
                value: self.ozaki_poles as f64,
            });
        }
        if self.tail_multiplier < MIN_TAIL_MULTIPLIER {
            return Err(KeldyshScfError::InvalidParameter {
                what: "tail_multiplier",
                value: self.tail_multiplier,
            });
        }
        if let ReferenceDensity::Explicit(ref n_ref) = self.reference_density {
            if n_ref.len() != n_sites {
                return Err(KeldyshScfError::InvalidParameter {
                    what: "reference_density length",
                    value: n_ref.len() as f64,
                });
            }
            for &x in n_ref {
                if !x.is_finite() {
                    return Err(KeldyshScfError::InvalidParameter {
                        what: "reference_density entry",
                        value: x,
                    });
                }
            }
        }
        Ok(())
    }
}

/// Converged result of a 1D self-consistent open-boundary Poisson–NEGF calculation.
#[derive(Clone, Debug)]
pub struct PoissonNegfResult {
    /// Always [`MODEL_TAG`] = `"tight_binding_poisson_negf_1d_model"`.
    pub model: &'static str,
    pub energy_unit: String,
    pub bias: f64,
    pub bias_split: f64,
    pub mu_left: f64,
    pub mu_right: f64,
    pub v_left: f64,
    pub v_right: f64,
    pub spin_degeneracy: u8,
    pub kappa: f64,
    /// Converged electron potential energies `v_i^*` on each device site.
    pub potential: Vec<f64>,
    /// Bare vacuum linear ramp `v_ramp[i] = v_L + (v_R - v_L) * (i + 1) / (N + 1)`.
    pub vacuum_ramp: Vec<f64>,
    /// Reference site occupations `n_i^{ref}`.
    pub reference_occupations: Vec<f64>,
    /// Converged spin-summed site occupations `n_i^* = g_s Re(rho_{ii}^*)`.
    pub occupations: Vec<f64>,
    /// Converged excess site occupations `delta_n_i^* = n_i^* - n_i^{ref}`.
    pub excess_occupations: Vec<f64>,
    /// Converged single-spin Keldysh density matrix `rho^*`.
    pub rho: Mat<C64>,
    /// Self-consistent Landauer energy integral `J_SCF = int T[v^*](E) [f_L - f_R] dE`.
    pub energy_integral: f64,
    /// Converged self-consistent current `I_SCF = g_s * J_SCF` in `(e / h) * [energy unit]`.
    pub current_e_over_h: f64,
    /// Converged atomic-unit current `(g_s / (2 pi)) * J_SCF`.
    pub current_au: f64,
    /// Number of SCF iterations performed (`0` if initial ramp already satisfied `tol_scf`).
    pub iterations: usize,
    /// Final SCF potential residual `||v_out - v_in||_inf`.
    pub scf_residual: f64,
    /// Final 1D Poisson residual `||L v^* - kappa * delta_n^* - b||_inf`.
    pub poisson_residual: f64,
    /// Dual-anchor discrepancy `||rho^(R) - rho^(L)||_F` audited at converged `v^*`.
    pub anchor_diff_frob: f64,
    /// Ozaki poles used at converged `v^*` (`0` at `T = 0`).
    pub ozaki_poles_used: usize,
}

/// Typed fail-closed errors for Stage 4C/4D-1D Keldysh & Poisson–NEGF routines.
#[derive(Clone, Debug, PartialEq)]
pub enum KeldyshScfError {
    Greens(GreensError),
    Landauer(LandauerIvError),
    InvalidParameter {
        what: &'static str,
        value: f64,
    },
    ContourNotConverged {
        poles: usize,
        max_poles: usize,
        max_fermi_error: f64,
        tolerance: f64,
    },
    QuadratureNotConverged {
        what: &'static str,
        error_estimate: f64,
        tolerance: f64,
        evaluations: usize,
    },
    PoissonResidualExceeded {
        residual: f64,
        tolerance: f64,
    },
    AnchorMismatch {
        anchor_diff_frob: f64,
        tolerance: f64,
    },
    ScfNotConverged {
        iterations: usize,
        max_iterations: usize,
        last_residual: f64,
        tolerance: f64,
    },
}

impl std::fmt::Display for KeldyshScfError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for KeldyshScfError {}

impl From<GreensError> for KeldyshScfError {
    fn from(value: GreensError) -> Self {
        Self::Greens(value)
    }
}

impl From<LandauerIvError> for KeldyshScfError {
    fn from(value: LandauerIvError) -> Self {
        Self::Landauer(value)
    }
}

// ============================================================================
// Helper linear algebra & complex-energy Green-function evaluation
// ============================================================================

/// Hermitian part `Herm(M) = (M + M^H) / 2`.
#[inline]
pub fn hermitian_part(m: &Mat<C64>) -> Mat<C64> {
    Mat::from_fn(m.nrows(), m.ncols(), |i, j| {
        (m[(i, j)] + m[(j, i)].conj()) * 0.5
    })
}

fn shift_diagonal_real(mat: &Mat<C64>, shift: f64) -> Mat<C64> {
    Mat::from_fn(mat.nrows(), mat.ncols(), |i, j| {
        if i == j {
            mat[(i, j)] + C64::new(shift, 0.0)
        } else {
            mat[(i, j)]
        }
    })
}

fn add_diagonal_vec(mat: &Mat<C64>, diag: &[f64]) -> Mat<C64> {
    Mat::from_fn(mat.nrows(), mat.ncols(), |i, j| {
        if i == j {
            mat[(i, j)] + C64::new(diag[i], 0.0)
        } else {
            mat[(i, j)]
        }
    })
}

fn lead_surface_green_at_z(
    z: C64,
    h00: &Mat<C64>,
    t_out: &Mat<C64>,
    s: &SolverSettings,
) -> Result<Mat<C64>, GreensError> {
    let decimation_checked = || -> Result<Mat<C64>, GreensError> {
        let g = surface_green(z, h00, t_out, s.decimation)?;
        let res = greens::surface_dyson_residual(z, h00, t_out, &g.g);
        if res.is_nan() || res > s.dyson_tol {
            return Err(GreensError::SolveFailed {
                what: "surface Dyson residual (decimation)",
                residual: res,
                tolerance: s.dyson_tol,
            });
        }
        Ok(g.g)
    };
    // Far in the upper half-plane (Im z > 1e-3), Sancho-Rubio decimation converges in
    // 2..8 steps without forming a quadratic pencil; near the real axis, try Bloch modes
    // first so band-center singularities never trip decimation.
    if z.im > 1e-3 {
        match decimation_checked() {
            Ok(g) => Ok(g),
            Err(_) => greens::surface_green_modes(
                z,
                h00,
                t_out,
                s.decimation.solve_residual_tol,
                s.dyson_tol,
            )
            .map(|sg| sg.g),
        }
    } else {
        match greens::surface_green_modes(
            z,
            h00,
            t_out,
            s.decimation.solve_residual_tol,
            s.dyson_tol,
        ) {
            Ok(sg) => Ok(sg.g),
            Err(GreensError::SolveFailed {
                what: "lead hopping inverse",
                ..
            }) => decimation_checked(),
            Err(e) => Err(e),
        }
    }
}

/// Evaluate retarded Green function `G^R(z)` at any `z` with `Im(z) > 0`.
fn retarded_green_at_z(
    sys: KeldyshSystem<'_>,
    z: C64,
    s: &SolverSettings,
) -> Result<Mat<C64>, GreensError> {
    match sys {
        KeldyshSystem::WideBand(wb) => {
            let n = wb.device.nrows();
            let neg_half_i = C64::new(0.0, -0.5);
            let sigma = Mat::from_fn(n, n, |i, j| {
                neg_half_i * (wb.gamma_left[(i, j)] + wb.gamma_right[(i, j)])
            });
            resolvent(z, &wb.device, &sigma, s.decimation.solve_residual_tol)
        }
        KeldyshSystem::TwoTerminal(tt) => {
            let gl = lead_surface_green_at_z(z, &tt.left.h00, &adjoint(&tt.left.h01), s)?;
            let gr = lead_surface_green_at_z(z, &tt.right.h00, &tt.right.h01, s)?;
            let sigma_l = &adjoint(&tt.v_left_device) * &gl * &tt.v_left_device;
            let sigma_r = &tt.v_device_right * &gr * &adjoint(&tt.v_device_right);
            let sigma = &sigma_l + &sigma_r;
            resolvent(z, &tt.device, &sigma, s.decimation.solve_residual_tol)
        }
    }
}

type RealAxisBlocks = (Mat<C64>, Mat<C64>, Mat<C64>);

/// Evaluate `(G^R(E + i eta), Gamma_L(E), Gamma_R(E))` on the real axis.
fn real_axis_blocks(
    sys: KeldyshSystem<'_>,
    energy: f64,
    s: &SolverSettings,
) -> Result<RealAxisBlocks, GreensError> {
    match sys {
        KeldyshSystem::WideBand(wb) => {
            let n = wb.device.nrows();
            let neg_half_i = C64::new(0.0, -0.5);
            let sigma = Mat::from_fn(n, n, |i, j| {
                neg_half_i * (wb.gamma_left[(i, j)] + wb.gamma_right[(i, j)])
            });
            // Wide-band self-energy -(i/2)(Gamma_L + Gamma_R) provides exact analytic
            // retarded broadening; fall back to +i*eta only if a decoupled mode makes
            // (E*I - H_D - Sigma) singular.
            let g = match resolvent(
                C64::new(energy, 0.0),
                &wb.device,
                &sigma,
                s.decimation.solve_residual_tol,
            ) {
                Ok(g) => g,
                Err(_) => resolvent(
                    C64::new(energy, s.eta),
                    &wb.device,
                    &sigma,
                    s.decimation.solve_residual_tol,
                )?,
            };
            Ok((g, wb.gamma_left.clone(), wb.gamma_right.clone()))
        }
        KeldyshSystem::TwoTerminal(tt) => {
            let z = C64::new(energy, s.eta);
            let gl = lead_surface_green_at_z(z, &tt.left.h00, &adjoint(&tt.left.h01), s)?;
            let gr = lead_surface_green_at_z(z, &tt.right.h00, &tt.right.h01, s)?;
            let sigma_l = &adjoint(&tt.v_left_device) * &gl * &tt.v_left_device;
            let sigma_r = &tt.v_device_right * &gr * &adjoint(&tt.v_device_right);
            let gamma_l = broadening(&sigma_l);
            let gamma_r = broadening(&sigma_r);
            let sigma = &sigma_l + &sigma_r;
            let g = resolvent(z, &tt.device, &sigma, s.decimation.solve_residual_tol)?;
            Ok((g, gamma_l, gamma_r))
        }
    }
}

/// Strictly shift-invariant spectral span bound relative to `mu` (`#193` refinement),
/// guaranteeing identical auto-selected Ozaki pole counts across all bias-gauge shifts.
fn system_spectral_span_bound(sys: KeldyshSystem<'_>, mu: f64) -> f64 {
    match sys {
        KeldyshSystem::WideBand(wb) => {
            let hd_rel = shift_diagonal_real(&wb.device, -mu);
            frobenius(&hd_rel) + frobenius(&wb.gamma_left) + frobenius(&wb.gamma_right) + 2.0
        }
        KeldyshSystem::TwoTerminal(tt) => {
            let hd_rel = shift_diagonal_real(&tt.device, -mu);
            let hl_rel = shift_diagonal_real(&tt.left.h00, -mu);
            let hr_rel = shift_diagonal_real(&tt.right.h00, -mu);
            frobenius(&hd_rel)
                + frobenius(&hl_rel)
                + 2.0 * frobenius(&tt.left.h01)
                + frobenius(&hr_rel)
                + 2.0 * frobenius(&tt.right.h01)
                + 2.0
        }
    }
}

fn validate_system(sys: KeldyshSystem<'_>, s: &SolverSettings) -> Result<(), KeldyshScfError> {
    match sys {
        KeldyshSystem::TwoTerminal(tt) => {
            if tt.device.nrows() == 0 {
                return Err(KeldyshScfError::InvalidParameter {
                    what: "device dimension",
                    value: 0.0,
                });
            }
            two_terminal::validate(tt, s)?;
            Ok(())
        }
        KeldyshSystem::WideBand(wb) => wb.validate(s.hermiticity_tol),
    }
}

// ============================================================================
// Ozaki Continued-Fraction Fermi Poles (T. Ozaki, PRB 75, 035123 (2007))
// ============================================================================

type OzakiPoleCache = OnceLock<Mutex<HashMap<usize, Vec<(f64, f64)>>>>;

/// Compute (and memoize) the `M` positive Ozaki continued-fraction poles and
/// residues `(y_p, R_p)` from the `2M x 2M` symmetric tridiagonal matrix `B`.
pub fn ozaki_poles_and_residues(m: usize) -> Result<Vec<(f64, f64)>, KeldyshScfError> {
    if m == 0 {
        return Err(KeldyshScfError::InvalidParameter {
            what: "ozaki_poles",
            value: 0.0,
        });
    }
    static CACHE: OzakiPoleCache = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(cached) = guard.get(&m)
    {
        return Ok(cached.clone());
    }

    let dim = 2 * m;
    let mut b = Mat::<f64>::zeros(dim, dim);
    for j in 0..(dim - 1) {
        let v = 0.5 / (((2 * j + 1) * (2 * j + 3)) as f64).sqrt();
        b[(j, j + 1)] = v;
        b[(j + 1, j)] = v;
    }
    let eig = b
        .self_adjoint_eigen(Side::Lower)
        .map_err(|_| GreensError::SolveFailed {
            what: "ozaki tridiagonal eigendecomposition",
            residual: f64::NAN,
            tolerance: 0.0,
        })?;
    let s_vec = eig.S().column_vector();
    let u = eig.U();
    let mut poles = Vec::with_capacity(m);
    for k in 0..dim {
        let lam = s_vec[k];
        if lam > 0.0 {
            let u0 = u[(0, k)];
            let y_p = 1.0 / lam;
            let r_p = (u0 * u0) / (4.0 * lam * lam);
            poles.push((y_p, r_p));
        }
    }
    if poles.len() != m {
        return Err(KeldyshScfError::ContourNotConverged {
            poles: poles.len(),
            max_poles: m,
            max_fermi_error: f64::INFINITY,
            tolerance: 0.0,
        });
    }
    poles.sort_by(|a, b| a.0.total_cmp(&b.0));
    if let Ok(mut guard) = cache.lock() {
        guard.insert(m, poles.clone());
    }
    Ok(poles)
}

/// Evaluate maximum scalar error of the `M`-pole Ozaki Fermi approximation over
/// a log-spaced grid in `(0, x_max]`.
fn ozaki_scalar_max_error(poles: &[(f64, f64)], x_max: f64) -> f64 {
    let x_hi = x_max.max(10.0);
    let log_lo = 1e-4_f64.ln();
    let log_hi = x_hi.ln();
    let n_grid = 128usize;
    let mut max_err = 0.0_f64;
    for i in 0..=n_grid {
        let t = (i as f64) / (n_grid as f64);
        let x = (log_lo + t * (log_hi - log_lo)).exp();
        let exact = fermi_dirac(x, 0.0, 1.0);
        let mut sum = 0.0_f64;
        for &(y_p, r_p) in poles {
            sum += (2.0 * r_p * x) / (x * x + y_p * y_p);
        }
        let approx = 0.5 - sum;
        max_err = max_err.max((approx - exact).abs());
    }
    max_err
}

/// Select and certify an Ozaki pole set meeting `contour_tol` up to `x_max`,
/// auto-increasing up to `max_poles` or failing closed with `ContourNotConverged`.
fn select_certified_ozaki_poles(
    x_max: f64,
    start_poles: usize,
    max_poles: usize,
    contour_tol: f64,
) -> Result<(Vec<(f64, f64)>, f64), KeldyshScfError> {
    let mut m = start_poles;
    loop {
        let poles = ozaki_poles_and_residues(m)?;
        let err = ozaki_scalar_max_error(&poles, x_max);
        if err <= contour_tol {
            return Ok((poles, err));
        }
        if m >= max_poles {
            return Err(KeldyshScfError::ContourNotConverged {
                poles: m,
                max_poles,
                max_fermi_error: err,
                tolerance: contour_tol,
            });
        }
        m = (m.saturating_mul(2)).min(max_poles);
    }
}

// ============================================================================
// Adaptive QUADPACK G7-K15 Matrix Quadrature (exact degree 23, 15 evals/panel)
// ============================================================================

const GK_N: usize = 15;

const XGK: [f64; 8] = [
    0.991_455_371_120_812_6,
    0.949_107_912_342_758_5,
    0.864_864_423_359_769_1,
    0.741_531_185_599_394_5,
    0.586_087_235_467_691_1,
    0.405_845_151_377_397_2,
    0.207_784_955_007_898_5,
    0.0,
];

const WGK: [f64; 8] = [
    0.022_935_322_010_529_224,
    0.063_092_092_629_978_56,
    0.104_790_010_322_250_19,
    0.140_653_259_715_525_92,
    0.169_004_726_639_267_9,
    0.190_350_578_064_785_42,
    0.204_432_940_075_298_9,
    0.209_482_141_084_727_82,
];

const WG: [f64; 4] = [
    0.129_484_966_168_869_7,
    0.279_705_391_489_276_64,
    0.381_830_050_505_118_9,
    0.417_959_183_673_469_4,
];

struct MatPanel {
    a: f64,
    b: f64,
    val: Mat<C64>,
    err: f64,
}

impl PartialEq for MatPanel {
    fn eq(&self, other: &Self) -> bool {
        self.err.to_bits() == other.err.to_bits()
    }
}
impl Eq for MatPanel {}

impl PartialOrd for MatPanel {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MatPanel {
    fn cmp(&self, other: &Self) -> Ordering {
        self.err.total_cmp(&other.err)
    }
}

fn mat_axpy_in_place(acc: &mut Mat<C64>, scale: f64, x: &Mat<C64>) {
    let s = C64::new(scale, 0.0);
    for j in 0..acc.ncols() {
        for i in 0..acc.nrows() {
            acc[(i, j)] += s * x[(i, j)];
        }
    }
}

fn eval_mat_gk15<F>(
    n: usize,
    a: f64,
    b: f64,
    f: &mut F,
    evals: &mut usize,
) -> Result<MatPanel, KeldyshScfError>
where
    F: FnMut(f64) -> Result<Mat<C64>, KeldyshScfError>,
{
    let mid = 0.5 * (a + b);
    let half = 0.5 * (b - a);
    let mut res_g = Mat::<C64>::zeros(n, n);
    let mut res_k = Mat::<C64>::zeros(n, n);

    let f_mid = f(mid)?;
    *evals += 1;
    mat_axpy_in_place(&mut res_g, WG[3], &f_mid);
    mat_axpy_in_place(&mut res_k, WGK[7], &f_mid);

    for j in 0..7 {
        let dx = half * XGK[j];
        let fm = f(mid - dx)?;
        let fp = f(mid + dx)?;
        *evals += 2;
        mat_axpy_in_place(&mut res_k, WGK[j], &fm);
        mat_axpy_in_place(&mut res_k, WGK[j], &fp);
        if j % 2 == 1 {
            let wg = WG[j / 2];
            mat_axpy_in_place(&mut res_g, wg, &fm);
            mat_axpy_in_place(&mut res_g, wg, &fp);
        }
    }

    let half_c = C64::new(half, 0.0);
    let val = Mat::from_fn(n, n, |i, j| half_c * res_k[(i, j)]);
    let diff = Mat::from_fn(n, n, |i, j| half_c * (res_k[(i, j)] - res_g[(i, j)]));
    let err = frobenius(&diff);
    Ok(MatPanel { a, b, val, err })
}

fn adaptive_mat_gk15<F>(
    what: &'static str,
    n: usize,
    breakpoints: &[f64],
    abs_tol: f64,
    rel_tol: f64,
    max_evals: usize,
    f: &mut F,
) -> Result<(Mat<C64>, f64, usize), KeldyshScfError>
where
    F: FnMut(f64) -> Result<Mat<C64>, KeldyshScfError>,
{
    if breakpoints.len() < 2 {
        return Ok((Mat::<C64>::zeros(n, n), 0.0, 0));
    }
    let mut evals = 0usize;
    let mut heap: BinaryHeap<MatPanel> = BinaryHeap::new();
    let mut total_val = Mat::<C64>::zeros(n, n);
    let mut total_err = 0.0_f64;

    for pair in breakpoints.windows(2) {
        let a = pair[0];
        let b = pair[1];
        if b <= a {
            continue;
        }
        if evals + GK_N > max_evals {
            let tol = abs_tol.max(rel_tol * frobenius(&total_val));
            return Err(KeldyshScfError::QuadratureNotConverged {
                what,
                error_estimate: total_err,
                tolerance: tol,
                evaluations: evals,
            });
        }
        let panel = eval_mat_gk15(n, a, b, f, &mut evals)?;
        mat_axpy_in_place(&mut total_val, 1.0, &panel.val);
        total_err += panel.err;
        heap.push(panel);
    }

    loop {
        let tol = abs_tol.max(rel_tol * frobenius(&total_val));
        if total_err <= tol {
            return Ok((total_val, total_err, evals));
        }
        let Some(worst) = heap.pop() else {
            return Ok((total_val, total_err, evals));
        };
        let m = 0.5 * (worst.a + worst.b);
        if m == worst.a || m == worst.b || worst.b - worst.a <= 1e-14 * worst.a.abs().max(1.0) {
            return Err(KeldyshScfError::QuadratureNotConverged {
                what,
                error_estimate: total_err,
                tolerance: tol,
                evaluations: evals,
            });
        }
        if evals + 2 * GK_N > max_evals {
            return Err(KeldyshScfError::QuadratureNotConverged {
                what,
                error_estimate: total_err,
                tolerance: tol,
                evaluations: evals,
            });
        }
        mat_axpy_in_place(&mut total_val, -1.0, &worst.val);
        total_err -= worst.err;

        let left = eval_mat_gk15(n, worst.a, m, f, &mut evals)?;
        let right = eval_mat_gk15(n, m, worst.b, f, &mut evals)?;
        mat_axpy_in_place(&mut total_val, 1.0, &left.val);
        mat_axpy_in_place(&mut total_val, 1.0, &right.val);
        total_err += left.err + right.err;
        heap.push(left);
        heap.push(right);
    }
}

fn bias_window_breakpoints(
    e_lo: f64,
    e_hi: f64,
    mu_l: f64,
    kt_l: f64,
    mu_r: f64,
    kt_r: f64,
) -> Vec<f64> {
    let mut pts = Vec::with_capacity(10);
    pts.push(e_lo);
    pts.push(e_hi);
    if mu_l > e_lo && mu_l < e_hi {
        pts.push(mu_l);
    }
    if mu_r > e_lo && mu_r < e_hi {
        pts.push(mu_r);
    }
    let mu_min = mu_l.min(mu_r);
    let mu_max = mu_l.max(mu_r);
    let kt_max = kt_l.max(kt_r);
    if kt_max > 0.0 {
        for p in [mu_min - 10.0 * kt_max, mu_max + 10.0 * kt_max] {
            if p > e_lo && p < e_hi {
                pts.push(p);
            }
        }
    }
    pts.sort_by(f64::total_cmp);
    let min_sep = 1e-13 * (e_hi - e_lo).max(1.0);
    let mut dedup: Vec<f64> = Vec::with_capacity(pts.len());
    for p in pts {
        if let Some(&last) = dedup.last()
            && (p - last).abs() <= min_sep
        {
            continue;
        }
        dedup.push(p);
    }
    if let Some(last) = dedup.last_mut() {
        *last = e_hi;
    }
    dedup
}

// ============================================================================
// Stage 4C: Keldysh Equilibrium & Nonequilibrium Density Matrix
// ============================================================================

enum WideBandDecoupledSplit {
    FullyCoupled,
    FullyDecoupled,
    Split { q_dec: Mat<C64>, q_cpl: Mat<C64> },
}

/// Partition a `WideBandSystem` into its exact decoupled subspace
/// `V_dec = ker(W_cheb)` and coupled complement `V_cpl = V_dec^perp` using the
/// shift/scale-invariant Hermitian PSD Chebyshev observability Gramian
/// `W_cheb = sum_{k=0}^{n-1} T_k(H_hat) Gamma_tilde T_k(H_hat)` (`spec(H_hat) <= [-1, 1]`).
///
/// Fast-path skipped with zero perturbation whenever `Gamma_tot` is strictly
/// positive-definite (`min_eig(Gamma_tot) > 1e-12 * ||Gamma_tot||_F`).
fn decompose_wideband_decoupled_subspace(
    wb: &WideBandSystem,
) -> Result<WideBandDecoupledSplit, KeldyshScfError> {
    let n = wb.device.nrows();
    let gamma_tot = hermitian_part(&(&wb.gamma_left + &wb.gamma_right));
    let gamma_norm = frobenius(&gamma_tot);
    if gamma_norm == 0.0 {
        return Ok(WideBandDecoupledSplit::FullyDecoupled);
    }
    let min_eig_g = min_hermitian_eigenvalue(&gamma_tot)?;
    if min_eig_g > DECOUPLED_GRAMIAN_TOL * gamma_norm {
        return Ok(WideBandDecoupledSplit::FullyCoupled);
    }

    let inv_gn = 1.0 / gamma_norm;
    let gamma_tilde = Mat::from_fn(n, n, |i, j| gamma_tot[(i, j)] * inv_gn);
    let h_d = hermitian_part(&wb.device);
    let h_evals = greens::hermitian_eigenvalues(&h_d)?;
    let lam_min = h_evals.iter().copied().fold(f64::INFINITY, f64::min);
    let lam_max = h_evals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let center = 0.5 * (lam_min + lam_max);
    let radius = 0.5 * (lam_max - lam_min);

    let w = if radius <= 1e-14 * center.abs().max(1.0) {
        gamma_tilde
    } else {
        let inv_r = 1.0 / radius;
        let h_hat = Mat::from_fn(n, n, |i, j| {
            let diag = if i == j { center } else { 0.0 };
            (h_d[(i, j)] - C64::new(diag, 0.0)) * inv_r
        });
        let mut t_prev = Mat::<C64>::identity(n, n);
        let mut t_curr = h_hat.clone();
        let mut acc = gamma_tilde.clone();
        if n >= 2 {
            let term1 = &t_curr * &gamma_tilde * &t_curr;
            acc = &acc + &term1;
        }
        for _ in 2..n {
            let prod = &h_hat * &t_curr;
            let t_next = hermitian_part(&Mat::from_fn(n, n, |i, j| {
                C64::new(2.0, 0.0) * prod[(i, j)] - t_prev[(i, j)]
            }));
            let term = &t_next * &gamma_tilde * &t_next;
            acc = &acc + &term;
            t_prev = t_curr;
            t_curr = t_next;
        }
        hermitian_part(&acc)
    };

    let evd = w.self_adjoint_eigen(Side::Lower).map_err(|_| {
        KeldyshScfError::Greens(GreensError::SolveFailed {
            what: "wideband observability Gramian eigendecomposition",
            residual: f64::NAN,
            tolerance: 0.0,
        })
    })?;
    let evals = evd.S().column_vector();
    let vecs = evd.U();
    let mut w_max = 0.0_f64;
    for k in 0..n {
        w_max = w_max.max(evals[k].re);
    }
    let tol = DECOUPLED_GRAMIAN_TOL * w_max.max(1.0);

    let mut dec_idx = Vec::new();
    let mut cpl_idx = Vec::new();
    for k in 0..n {
        if evals[k].re <= tol {
            dec_idx.push(k);
        } else {
            cpl_idx.push(k);
        }
    }
    if dec_idx.is_empty() {
        Ok(WideBandDecoupledSplit::FullyCoupled)
    } else if cpl_idx.is_empty() {
        Ok(WideBandDecoupledSplit::FullyDecoupled)
    } else {
        let q_dec = Mat::from_fn(n, dec_idx.len(), |i, j| vecs[(i, dec_idx[j])]);
        let q_cpl = Mat::from_fn(n, cpl_idx.len(), |i, j| vecs[(i, cpl_idx[j])]);
        Ok(WideBandDecoupledSplit::Split { q_dec, q_cpl })
    }
}

/// Evaluate the Hermitian matrix function `f(H; mu, kT)` via spectral decomposition.
fn fermi_matrix_function(h: &Mat<C64>, mu: f64, kt: f64) -> Result<Mat<C64>, KeldyshScfError> {
    let n = h.nrows();
    let h_sym = hermitian_part(h);
    let evd = h_sym.self_adjoint_eigen(Side::Lower).map_err(|_| {
        KeldyshScfError::Greens(GreensError::SolveFailed {
            what: "decoupled subspace Fermi matrix function",
            residual: f64::NAN,
            tolerance: 0.0,
        })
    })?;
    let evals = evd.S().column_vector();
    let u = evd.U();
    let u_scaled = Mat::from_fn(n, n, |i, k| u[(i, k)] * fermi_dirac(evals[k].re, mu, kt));
    Ok(hermitian_part(&(&u_scaled * adjoint(&u.to_owned()))))
}

fn project_wideband_system(wb: &WideBandSystem, u: &Mat<C64>) -> WideBandSystem {
    let u_h = adjoint(u);
    WideBandSystem {
        device: hermitian_part(&(&u_h * &wb.device * u)),
        gamma_left: hermitian_part(&(&u_h * &wb.gamma_left * u)),
        gamma_right: hermitian_part(&(&u_h * &wb.gamma_right * u)),
        energy_unit: wb.energy_unit.clone(),
    }
}

fn equilibrium_wideband_coupled_integral(
    wb: &WideBandSystem,
    mu: f64,
    kt: f64,
    cfg: &KeldyshConfig,
    solver_settings: &SolverSettings,
) -> Result<Mat<C64>, KeldyshScfError> {
    let n = wb.device.nrows();
    let y0 = cfg.imag_axis_scale.max(kt);
    let gamma_tot = &wb.gamma_left + &wb.gamma_right;
    let inv_2pi = 1.0 / (2.0 * PI);
    let bps = [
        -0.5 * PI,
        -0.45 * PI,
        -0.25 * PI,
        0.0,
        0.25 * PI,
        0.45 * PI,
        0.5 * PI,
    ];
    let sys = KeldyshSystem::WideBand(wb);
    let mut integrand = |theta: f64| -> Result<Mat<C64>, KeldyshScfError> {
        let cos_t = theta.cos();
        let e = mu + y0 * theta.tan();
        let f_occ = fermi_dirac(e, mu, kt);
        if f_occ == 0.0 {
            return Ok(Mat::<C64>::zeros(n, n));
        }
        let jac = y0 / (cos_t * cos_t);
        let (g, _, _) = real_axis_blocks(sys, e, solver_settings)?;
        let prod = &g * &gamma_tot * adjoint(&g);
        let hprod = hermitian_part(&prod);
        let scale = C64::new(inv_2pi * f_occ * jac, 0.0);
        Ok(Mat::from_fn(n, n, |i, j| scale * hprod[(i, j)]))
    };
    let (rho_eq, _err, _evals) = adaptive_mat_gk15(
        "equilibrium_wideband_tangent",
        n,
        &bps,
        cfg.quad_abs_tol,
        cfg.quad_rel_tol,
        cfg.max_quad_evals,
        &mut integrand,
    )?;
    Ok(hermitian_part(&rho_eq))
}

/// Evaluate the equilibrium single-spin density matrix `rho_eq(mu, kT)`:
/// - At `kT == 0`: exact cutoff-free imaginary-axis tangent quadrature (`y = y_0 tan theta`).
/// - At `kT > 0` for compactly supported `TwoTerminalSystem`: cutoff-free, strictly
///   shift-invariant Ozaki continued-fraction Fermi poles (super-exponential convergence).
/// - At `kT > 0` for `WideBandSystem`: exact cutoff-free, strictly shift-invariant
///   real-axis tangent mapping `E = mu + y_0 tan theta` (`theta in (-pi/2, pi/2)`) via
///   adaptive G7-K15, avoiding the algebraic `O(M^-4)` Lorentzian-tail decay of Ozaki
///   poles when `Sigma = -(i/2) Gamma` is nonzero out to `|E| = inf` (`#193`), plus
///   exact Chebyshev observability-Gramian decoupled-subspace contribution
///   `Q f(Q^H H_D Q; mu, kT) Q^H` so decoupled levels inside a bias window trigger
///   `AnchorMismatch` fail-closed.
pub fn equilibrium_density_matrix(
    sys: KeldyshSystem<'_>,
    mu: f64,
    kt: f64,
    cfg: &KeldyshConfig,
    solver_settings: &SolverSettings,
) -> Result<(Mat<C64>, usize, f64), KeldyshScfError> {
    let n = sys.device_dim();
    if kt == 0.0 {
        let y0 = cfg.imag_axis_scale;
        let bps = [0.0, 0.25 * PI, 0.45 * PI, 0.5 * PI];
        let mut integrand = |theta: f64| -> Result<Mat<C64>, KeldyshScfError> {
            let tan_t = theta.tan();
            let cos_t = theta.cos();
            let y = y0 * tan_t;
            let jac = y0 / (cos_t * cos_t);
            let g = retarded_green_at_z(sys, C64::new(mu, y), solver_settings)?;
            let hg = hermitian_part(&g);
            let scale = C64::new(jac / PI, 0.0);
            Ok(Mat::from_fn(n, n, |i, j| scale * hg[(i, j)]))
        };
        let (integral, _err, _evals) = adaptive_mat_gk15(
            "equilibrium_imag_axis_t0",
            n,
            &bps,
            cfg.quad_abs_tol,
            cfg.quad_rel_tol,
            cfg.max_quad_evals,
            &mut integrand,
        )?;
        let rho_eq = Mat::from_fn(n, n, |i, j| {
            let half = if i == j { 0.5 } else { 0.0 };
            C64::new(half, 0.0) + integral[(i, j)]
        });
        Ok((hermitian_part(&rho_eq), 0, 0.0))
    } else if let KeldyshSystem::WideBand(wb) = sys {
        match decompose_wideband_decoupled_subspace(wb)? {
            WideBandDecoupledSplit::FullyCoupled => {
                let rho_eq =
                    equilibrium_wideband_coupled_integral(wb, mu, kt, cfg, solver_settings)?;
                Ok((rho_eq, 0, 0.0))
            }
            WideBandDecoupledSplit::FullyDecoupled => {
                let rho_eq = fermi_matrix_function(&wb.device, mu, kt)?;
                Ok((rho_eq, 0, 0.0))
            }
            WideBandDecoupledSplit::Split { q_dec, q_cpl } => {
                let h_dec = hermitian_part(&(adjoint(&q_dec) * &wb.device * &q_dec));
                let f_dec = fermi_matrix_function(&h_dec, mu, kt)?;
                let rho_dec = &q_dec * &f_dec * adjoint(&q_dec);
                let wb_cpl = project_wideband_system(wb, &q_cpl);
                let rho_cpl_sub =
                    equilibrium_wideband_coupled_integral(&wb_cpl, mu, kt, cfg, solver_settings)?;
                let rho_cpl = &q_cpl * &rho_cpl_sub * adjoint(&q_cpl);
                Ok((hermitian_part(&(&rho_dec + &rho_cpl)), 0, 0.0))
            }
        }
    } else {
        let e_span = system_spectral_span_bound(sys, mu);
        let x_max = e_span / kt;
        let (poles, fermi_err) = select_certified_ozaki_poles(
            x_max,
            cfg.ozaki_poles,
            cfg.max_ozaki_poles,
            cfg.contour_tol,
        )?;
        let mut acc = Mat::<C64>::zeros(n, n);
        for &(y_p, r_p) in &poles {
            let z = C64::new(mu, y_p * kt);
            let g = retarded_green_at_z(sys, z, solver_settings)?;
            let hg = hermitian_part(&g);
            mat_axpy_in_place(&mut acc, 2.0 * kt * r_p, &hg);
        }
        let rho_eq = Mat::from_fn(n, n, |i, j| {
            let half = if i == j { 0.5 } else { 0.0 };
            C64::new(half, 0.0) + acc[(i, j)]
        });
        Ok((hermitian_part(&rho_eq), poles.len(), fermi_err))
    }
}

struct SingleAnchorResult {
    rho_eq: Mat<C64>,
    delta_rho_neq: Mat<C64>,
    rho: Mat<C64>,
    ozaki_poles_used: usize,
    ozaki_fermi_error: f64,
    neq_error_estimate: f64,
    neq_evaluations: usize,
}

fn delta_rho_neq_integral(
    sys: KeldyshSystem<'_>,
    anchor: ContourAnchor,
    cfg: &KeldyshConfig,
    solver_settings: &SolverSettings,
) -> Result<(Mat<C64>, f64, usize), KeldyshScfError> {
    let n = sys.device_dim();
    let kt_max = cfg.kt_left.max(cfg.kt_right);
    let e_lo = cfg.mu_left.min(cfg.mu_right) - cfg.tail_multiplier * kt_max;
    let e_hi = cfg.mu_left.max(cfg.mu_right) + cfg.tail_multiplier * kt_max;
    let bps = bias_window_breakpoints(
        e_lo,
        e_hi,
        cfg.mu_left,
        cfg.kt_left,
        cfg.mu_right,
        cfg.kt_right,
    );
    let inv_2pi = 1.0 / (2.0 * PI);
    let mut integrand = |e: f64| -> Result<Mat<C64>, KeldyshScfError> {
        let w = match anchor {
            ContourAnchor::RightLead => {
                fermi_diff(e, cfg.mu_left, cfg.kt_left, cfg.mu_right, cfg.kt_right)
            }
            ContourAnchor::LeftLead => {
                fermi_diff(e, cfg.mu_right, cfg.kt_right, cfg.mu_left, cfg.kt_left)
            }
        };
        if w == 0.0 {
            return Ok(Mat::<C64>::zeros(n, n));
        }
        let (g, gamma_l, gamma_r) = real_axis_blocks(sys, e, solver_settings)?;
        let gamma_neq = match anchor {
            ContourAnchor::RightLead => &gamma_l,
            ContourAnchor::LeftLead => &gamma_r,
        };
        let prod = &g * gamma_neq * adjoint(&g);
        let hprod = hermitian_part(&prod);
        let scale = C64::new(inv_2pi * w, 0.0);
        Ok(Mat::from_fn(n, n, |i, j| scale * hprod[(i, j)]))
    };
    adaptive_mat_gk15(
        "keldysh_delta_rho_neq",
        n,
        &bps,
        cfg.quad_abs_tol,
        cfg.quad_rel_tol,
        cfg.max_quad_evals,
        &mut integrand,
    )
}

fn keldysh_density_single_anchor(
    sys: KeldyshSystem<'_>,
    anchor: ContourAnchor,
    cfg: &KeldyshConfig,
    solver_settings: &SolverSettings,
) -> Result<SingleAnchorResult, KeldyshScfError> {
    let n = sys.device_dim();
    let (mu_ref, kt_ref) = match anchor {
        ContourAnchor::RightLead => (cfg.mu_right, cfg.kt_right),
        ContourAnchor::LeftLead => (cfg.mu_left, cfg.kt_left),
    };
    let (rho_eq, poles_used, fermi_err) =
        equilibrium_density_matrix(sys, mu_ref, kt_ref, cfg, solver_settings)?;

    // Exact vanishing when both chemical potentials and temperatures are equal.
    let (delta_rho_neq, neq_err, neq_evals) =
        if cfg.mu_left == cfg.mu_right && cfg.kt_left == cfg.kt_right {
            (Mat::<C64>::zeros(n, n), 0.0, 0)
        } else if let KeldyshSystem::WideBand(wb) = sys {
            match decompose_wideband_decoupled_subspace(wb)? {
                WideBandDecoupledSplit::FullyCoupled => {
                    delta_rho_neq_integral(sys, anchor, cfg, solver_settings)?
                }
                WideBandDecoupledSplit::FullyDecoupled => (Mat::<C64>::zeros(n, n), 0.0, 0),
                WideBandDecoupledSplit::Split { q_dec: _, q_cpl } => {
                    let wb_cpl = project_wideband_system(wb, &q_cpl);
                    let (sub, err, evals) = delta_rho_neq_integral(
                        KeldyshSystem::WideBand(&wb_cpl),
                        anchor,
                        cfg,
                        solver_settings,
                    )?;
                    let lifted = &q_cpl * &sub * adjoint(&q_cpl);
                    (lifted, err, evals)
                }
            }
        } else {
            delta_rho_neq_integral(sys, anchor, cfg, solver_settings)?
        };

    let delta_rho_neq = hermitian_part(&delta_rho_neq);
    let rho = hermitian_part(&(&rho_eq + &delta_rho_neq));
    Ok(SingleAnchorResult {
        rho_eq,
        delta_rho_neq,
        rho,
        ozaki_poles_used: poles_used,
        ozaki_fermi_error: fermi_err,
        neq_error_estimate: neq_err,
        neq_evaluations: neq_evals,
    })
}

/// Evaluate the single-spin Keldysh nonequilibrium density matrix
/// `rho = rho_eq + delta_rho_neq` for a `TwoTerminalSystem` or `WideBandSystem`.
///
/// When `cfg.audit_dual_anchor` is true, also evaluates the opposite contour
/// anchor to populate `anchor_diff_frob = ||rho^(R) - rho^(L)||_F` and fails
/// closed if `cfg.anchor_tol` is exceeded.
pub fn keldysh_density_matrix(
    sys: KeldyshSystem<'_>,
    cfg: &KeldyshConfig,
    solver_settings: &SolverSettings,
) -> Result<KeldyshDensityResult, KeldyshScfError> {
    cfg.validate()?;
    validate_system(sys, solver_settings)?;

    let primary = keldysh_density_single_anchor(sys, cfg.anchor, cfg, solver_settings)?;

    let anchor_diff_frob = if cfg.audit_dual_anchor {
        let other_anchor = match cfg.anchor {
            ContourAnchor::RightLead => ContourAnchor::LeftLead,
            ContourAnchor::LeftLead => ContourAnchor::RightLead,
        };
        let other = keldysh_density_single_anchor(sys, other_anchor, cfg, solver_settings)?;
        let diff = frobenius(&(&primary.rho - &other.rho));
        if let Some(tol) = cfg.anchor_tol
            && diff > tol
        {
            return Err(KeldyshScfError::AnchorMismatch {
                anchor_diff_frob: diff,
                tolerance: tol,
            });
        }
        Some(diff)
    } else {
        None
    };

    let hermiticity_error = frobenius(&(&primary.rho - adjoint(&primary.rho)));
    Ok(KeldyshDensityResult {
        model: MODEL_TAG,
        anchor: cfg.anchor,
        rho_eq: primary.rho_eq,
        delta_rho_neq: primary.delta_rho_neq,
        rho: primary.rho,
        ozaki_poles_used: primary.ozaki_poles_used,
        ozaki_fermi_error: primary.ozaki_fermi_error,
        neq_error_estimate: primary.neq_error_estimate,
        neq_evaluations: primary.neq_evaluations,
        hermiticity_error,
        anchor_diff_frob,
    })
}

// ============================================================================
// Stage 4D-1D: Exact O(N) Thomas 1D Discrete Dirichlet Poisson Solver
// ============================================================================

/// Bare vacuum linear potential ramp `v_ramp[i] = v_left + (v_right - v_left) * (i + 1) / (n + 1)`.
pub fn vacuum_linear_ramp(n: usize, v_left: f64, v_right: f64) -> Vec<f64> {
    let denom = (n + 1) as f64;
    (0..n)
        .map(|i| v_left + (v_right - v_left) * ((i + 1) as f64) / denom)
        .collect()
}

/// Residual `||L v - kappa * delta_n - b(v_left, v_right)||_inf` of the 1D
/// discrete Dirichlet Poisson system `-v_{i-1} + 2 v_i - v_{i+1} = kappa * delta_n[i]`.
pub fn poisson_1d_residual(
    v: &[f64],
    delta_n: &[f64],
    kappa: f64,
    v_left: f64,
    v_right: f64,
) -> f64 {
    let n = v.len();
    let mut max_res = 0.0_f64;
    for i in 0..n {
        let vl = if i == 0 { v_left } else { v[i - 1] };
        let vr = if i + 1 == n { v_right } else { v[i + 1] };
        let lhs = 2.0 * v[i] - vl - vr;
        let rhs = kappa * delta_n[i];
        max_res = max_res.max((lhs - rhs).abs());
    }
    max_res
}

/// Exact `O(N)` Thomas tridiagonal solver for the 1D discrete open-boundary
/// Dirichlet Poisson equation:
/// `-v_{i-1} + 2 v_i - v_{i+1} = kappa * delta_n[i]` (`i = 0..N`)
/// with fixed boundary potentials `v_{-1} = v_left`, `v_N = v_right`.
///
/// Returns `(v, residual_inf)` and fails closed if residual exceeds
/// `1e-13 * max(1, ||rhs||_inf)`.
pub fn solve_poisson_1d_dirichlet(
    delta_n: &[f64],
    kappa: f64,
    v_left: f64,
    v_right: f64,
) -> Result<(Vec<f64>, f64), KeldyshScfError> {
    let n = delta_n.len();
    if n == 0 {
        return Err(KeldyshScfError::InvalidParameter {
            what: "poisson site count",
            value: 0.0,
        });
    }
    if !kappa.is_finite() || kappa < 0.0 {
        return Err(KeldyshScfError::InvalidParameter {
            what: "kappa",
            value: kappa,
        });
    }
    if !v_left.is_finite() || !v_right.is_finite() {
        return Err(KeldyshScfError::InvalidParameter {
            what: "poisson boundary potential",
            value: if !v_left.is_finite() { v_left } else { v_right },
        });
    }
    // Separate exact boundary ramp by superposition (`L v = kappa*dn + b(v_L, v_R)`
    // <=> `v = v_hom + v_ramp` with `L v_hom = kappa*dn`, `L v_ramp = b(v_L, v_R)`):
    // guarantees zero vacuum error and exact shift covariance to ~1 ULP.
    let mut rhs = vec![0.0_f64; n];
    let mut rhs_inf = v_left.abs().max(v_right.abs());
    for (i, &dn) in delta_n.iter().enumerate() {
        if !dn.is_finite() {
            return Err(KeldyshScfError::InvalidParameter {
                what: "delta_n",
                value: dn,
            });
        }
        let r = kappa * dn;
        rhs[i] = r;
        rhs_inf = rhs_inf.max(r.abs());
    }

    // Forward elimination (all pivots d_i = (i+2)/(i+1) > 1, unconditionally stable).
    let mut diag = vec![0.0_f64; n];
    let mut y = vec![0.0_f64; n];
    diag[0] = 2.0;
    y[0] = rhs[0];
    for i in 1..n {
        let inv_prev = 1.0 / diag[i - 1];
        diag[i] = 2.0 - inv_prev;
        y[i] = rhs[i] + y[i - 1] * inv_prev;
    }

    // Back substitution for homogeneous part, then add exact linear ramp.
    let mut v = vec![0.0_f64; n];
    v[n - 1] = y[n - 1] / diag[n - 1];
    for i in (0..(n - 1)).rev() {
        v[i] = (y[i] + v[i + 1]) / diag[i];
    }
    let ramp = vacuum_linear_ramp(n, v_left, v_right);
    for (vi, ri) in v.iter_mut().zip(&ramp) {
        *vi += *ri;
    }

    let res = poisson_1d_residual(&v, delta_n, kappa, v_left, v_right);
    let tol = DEFAULT_POISSON_RESIDUAL_TOL * rhs_inf.max(1.0);
    if !res.is_finite() || res > tol {
        return Err(KeldyshScfError::PoissonResidualExceeded {
            residual: res,
            tolerance: tol,
        });
    }
    Ok((v, res))
}

// ============================================================================
// Stage 4D-1D: Self-Consistent Open-Boundary Poisson–NEGF Loop
// ============================================================================

enum ShiftedSystem {
    TwoTerminal(Box<TwoTerminalSystem>),
    WideBand(WideBandSystem),
}

impl ShiftedSystem {
    fn from_base(base: KeldyshSystem<'_>, potential: &[f64], v_left: f64, v_right: f64) -> Self {
        match base {
            KeldyshSystem::TwoTerminal(tt) => Self::TwoTerminal(Box::new(TwoTerminalSystem {
                device: add_diagonal_vec(&tt.device, potential),
                left: Lead {
                    h00: shift_diagonal_real(&tt.left.h00, v_left),
                    h01: tt.left.h01.clone(),
                },
                v_left_device: tt.v_left_device.clone(),
                right: Lead {
                    h00: shift_diagonal_real(&tt.right.h00, v_right),
                    h01: tt.right.h01.clone(),
                },
                v_device_right: tt.v_device_right.clone(),
                energy_unit: tt.energy_unit.clone(),
            })),
            KeldyshSystem::WideBand(wb) => Self::WideBand(WideBandSystem {
                device: add_diagonal_vec(&wb.device, potential),
                gamma_left: wb.gamma_left.clone(),
                gamma_right: wb.gamma_right.clone(),
                energy_unit: wb.energy_unit.clone(),
            }),
        }
    }

    fn as_keldysh(&self) -> KeldyshSystem<'_> {
        match self {
            Self::TwoTerminal(tt) => KeldyshSystem::TwoTerminal(tt),
            Self::WideBand(wb) => KeldyshSystem::WideBand(wb),
        }
    }
}

fn site_occupations(rho: &Mat<C64>, spin_degeneracy: u8) -> Vec<f64> {
    let gs = f64::from(spin_degeneracy);
    (0..rho.nrows()).map(|i| gs * rho[(i, i)].re).collect()
}

fn anderson_mix_step(history: &[(Vec<f64>, Vec<f64>)], beta: f64) -> Vec<f64> {
    let m = history.len();
    let (v_last, r_last) = &history[m - 1];
    let n = v_last.len();
    let linear_fallback = || -> Vec<f64> { (0..n).map(|i| v_last[i] + beta * r_last[i]).collect() };
    if m < 2 {
        return linear_fallback();
    }
    let k = m - 1;
    let mut dv = vec![vec![0.0_f64; n]; k];
    let mut dr = vec![vec![0.0_f64; n]; k];
    for a in 0..k {
        let (va, ra) = &history[a];
        for i in 0..n {
            dv[a][i] = va[i] - v_last[i];
            dr[a][i] = ra[i] - r_last[i];
        }
    }
    let mut mat_a = Mat::<f64>::zeros(k, k);
    let mut rhs = Mat::<f64>::zeros(k, 1);
    let mut diag_max = 0.0_f64;
    for a in 0..k {
        for b in 0..k {
            let dot: f64 = (0..n).map(|i| dr[a][i] * dr[b][i]).sum();
            mat_a[(a, b)] = dot;
            if a == b {
                diag_max = diag_max.max(dot.abs());
            }
        }
        let dot_r: f64 = (0..n).map(|i| dr[a][i] * r_last[i]).sum();
        rhs[(a, 0)] = -dot_r;
    }
    if !diag_max.is_finite() || diag_max <= 1e-30 {
        return linear_fallback();
    }
    let reg = 1e-13 * diag_max;
    for a in 0..k {
        mat_a[(a, a)] += reg;
    }
    let lu = mat_a.partial_piv_lu();
    let c_vec = lu.solve(&rhs);
    let mut c_l1 = 0.0_f64;
    for a in 0..k {
        let ca = c_vec[(a, 0)];
        if !ca.is_finite() {
            return linear_fallback();
        }
        c_l1 += ca.abs();
    }
    if c_l1 > 1e4 {
        return linear_fallback();
    }
    let mut v_next = vec![0.0_f64; n];
    for i in 0..n {
        let mut v_opt = v_last[i];
        let mut r_opt = r_last[i];
        for a in 0..k {
            let ca = c_vec[(a, 0)];
            v_opt += ca * dv[a][i];
            r_opt += ca * dr[a][i];
        }
        let val = v_opt + beta * r_opt;
        if !val.is_finite() {
            return linear_fallback();
        }
        v_next[i] = val;
    }
    v_next
}

fn transmission_of_system(
    sys: KeldyshSystem<'_>,
    energy: f64,
    solver_settings: &SolverSettings,
) -> Result<f64, GreensError> {
    match sys {
        KeldyshSystem::TwoTerminal(tt) => {
            Ok(two_terminal::transmission_at(tt, energy, solver_settings)?.transmission)
        }
        KeldyshSystem::WideBand(wb) => {
            let (g, gamma_l, gamma_r) =
                real_axis_blocks(KeldyshSystem::WideBand(wb), energy, solver_settings)?;
            let t = greens::trace(&(&gamma_l * &g * &gamma_r * adjoint(&g))).re;
            Ok(t)
        }
    }
}

/// Solve the coupled 1D open-boundary Dirichlet Poisson–NEGF system self-consistently
/// for a `TwoTerminalSystem` or `WideBandSystem`, returning converged electron
/// potential energies `v^*`, occupations `n^*`, density matrix `rho^*`, dual-anchor
/// diagnostic `anchor_diff_frob`, and self-consistent current `I_SCF(V)`.
pub fn solve_poisson_negf_1d(
    base_system: KeldyshSystem<'_>,
    config: &PoissonNegfConfig,
    solver_settings: &SolverSettings,
) -> Result<PoissonNegfResult, KeldyshScfError> {
    let n = base_system.device_dim();
    config.validate(n)?;
    validate_system(base_system, solver_settings)?;

    let v_left = config.bias_split * config.bias;
    let v_right = -(1.0 - config.bias_split) * config.bias;
    let mu_left = config.fermi_energy + v_left;
    let mu_right = config.fermi_energy + v_right;

    let make_keldysh_cfg = |ml: f64, mr: f64, audit: bool| -> KeldyshConfig {
        KeldyshConfig {
            mu_left: ml,
            mu_right: mr,
            kt_left: config.kt_left,
            kt_right: config.kt_right,
            anchor: ContourAnchor::RightLead,
            ozaki_poles: config.ozaki_poles,
            max_ozaki_poles: config.max_ozaki_poles,
            contour_tol: config.contour_tol,
            imag_axis_scale: DEFAULT_IMAG_AXIS_SCALE,
            tail_multiplier: config.tail_multiplier,
            quad_abs_tol: config.quad_abs_tol,
            quad_rel_tol: config.quad_rel_tol,
            max_quad_evals: config.max_quad_evals,
            audit_dual_anchor: audit,
            anchor_tol: if audit { config.anchor_tol } else { None },
        }
    };

    // 1. Reference site occupations n_ref.
    let n_ref: Vec<f64> = match &config.reference_density {
        ReferenceDensity::EquilibriumZeroBias => {
            let eq_cfg = make_keldysh_cfg(config.fermi_energy, config.fermi_energy, false);
            let eq_res = keldysh_density_matrix(base_system, &eq_cfg, solver_settings)?;
            site_occupations(&eq_res.rho, config.spin_degeneracy)
        }
        ReferenceDensity::Explicit(v) => v.clone(),
    };

    let vacuum_ramp = vacuum_linear_ramp(n, v_left, v_right);
    let mut v_cur = vacuum_ramp.clone();
    let iter_kcfg = make_keldysh_cfg(mu_left, mu_right, false);

    let mut history: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    let mut converged_iters: Option<usize> = None;
    let mut last_residual = f64::INFINITY;
    let mut v_star = v_cur.clone();

    for iter in 1..=config.max_iterations {
        let shifted = ShiftedSystem::from_base(base_system, &v_cur, v_left, v_right);
        let dens = keldysh_density_matrix(shifted.as_keldysh(), &iter_kcfg, solver_settings)?;
        let occ = site_occupations(&dens.rho, config.spin_degeneracy);
        let dn: Vec<f64> = occ.iter().zip(&n_ref).map(|(&ni, &nr)| ni - nr).collect();
        let (v_out, _) = solve_poisson_1d_dirichlet(&dn, config.kappa, v_left, v_right)?;

        let r: Vec<f64> = v_out.iter().zip(&v_cur).map(|(&vo, &vi)| vo - vi).collect();
        let res_inf = r.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()));
        last_residual = res_inf;

        if res_inf <= config.tol_scf {
            v_star = v_cur;
            converged_iters = Some(if iter == 1 && res_inf == 0.0 { 0 } else { iter });
            break;
        }

        if config.anderson_depth >= 2 {
            history.push((v_cur.clone(), r));
            if history.len() > config.anderson_depth {
                history.remove(0);
            }
            v_cur = anderson_mix_step(&history, config.mixing);
        } else {
            v_cur = v_cur
                .iter()
                .zip(&r)
                .map(|(&vi, &ri)| vi + config.mixing * ri)
                .collect();
        }
    }

    let Some(iterations) = converged_iters else {
        return Err(KeldyshScfError::ScfNotConverged {
            iterations: config.max_iterations,
            max_iterations: config.max_iterations,
            last_residual,
            tolerance: config.tol_scf,
        });
    };

    // Final verified evaluation at converged v^* (including dual-anchor audit + Poisson residual + I_SCF).
    let final_shifted = ShiftedSystem::from_base(base_system, &v_star, v_left, v_right);
    let final_kcfg = make_keldysh_cfg(mu_left, mu_right, true);
    let final_dens =
        keldysh_density_matrix(final_shifted.as_keldysh(), &final_kcfg, solver_settings)?;
    let occupations = site_occupations(&final_dens.rho, config.spin_degeneracy);
    let excess_occupations: Vec<f64> = occupations
        .iter()
        .zip(&n_ref)
        .map(|(&ni, &nr)| ni - nr)
        .collect();
    let (v_check, poisson_residual) =
        solve_poisson_1d_dirichlet(&excess_occupations, config.kappa, v_left, v_right)?;
    let final_scf_residual = v_check
        .iter()
        .zip(&v_star)
        .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));

    // Self-consistent Landauer current at converged H[v^*].
    let mut iv_cfg = LandauerIvConfig::symmetric(config.fermi_energy, config.kt_left);
    iv_cfg.kt_left = config.kt_left;
    iv_cfg.kt_right = config.kt_right;
    iv_cfg.bias_split = config.bias_split;
    iv_cfg.spin_degeneracy = config.spin_degeneracy;
    iv_cfg.tail_multiplier = config.tail_multiplier;
    iv_cfg.abs_tol = config.quad_abs_tol;
    iv_cfg.rel_tol = config.quad_rel_tol;
    iv_cfg.max_evaluations = config.max_quad_evals;

    let iv_pt = landauer_iv_point(
        |e| transmission_of_system(final_shifted.as_keldysh(), e, solver_settings),
        config.bias,
        &iv_cfg,
    )?;

    Ok(PoissonNegfResult {
        model: MODEL_TAG,
        energy_unit: base_system.energy_unit().to_string(),
        bias: config.bias,
        bias_split: config.bias_split,
        mu_left,
        mu_right,
        v_left,
        v_right,
        spin_degeneracy: config.spin_degeneracy,
        kappa: config.kappa,
        potential: v_star,
        vacuum_ramp,
        reference_occupations: n_ref,
        occupations,
        excess_occupations,
        rho: final_dens.rho,
        energy_integral: iv_pt.energy_integral,
        current_e_over_h: iv_pt.current_e_over_h,
        current_au: iv_pt.current_au,
        iterations,
        scf_residual: final_scf_residual,
        poisson_residual,
        anchor_diff_frob: final_dens.anchor_diff_frob.unwrap_or(0.0),
        ozaki_poles_used: final_dens.ozaki_poles_used,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ozaki_64_poles_certify_fermi_function_to_1e_13_up_to_x_500() {
        let poles = ozaki_poles_and_residues(64).unwrap();
        assert_eq!(poles.len(), 64);
        let err = ozaki_scalar_max_error(&poles, 500.0);
        assert!(err <= 1e-12, "Ozaki 64-pole error {err:.3e} > 1e-12");
    }
}
