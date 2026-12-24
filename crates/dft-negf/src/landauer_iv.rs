//! Phase 3: Fixed-Hamiltonian (non-self-consistent) finite-bias Landauer–Büttiker
//! current `I(V, T_L, T_R)` and differential conductance `dI/dV` (issue #222,
//! `docs/research/negf-phase3-design.md`, ADR 0017 & ADR 0072).
//!
//! # Scientific Honesty Boundary
//! Every calculation in this module is explicitly tagged
//! [`MODEL_TAG`] = `"fixed_h_landauer_non_self_consistent"`: the transmission
//! function `T(E)` is held fixed at its equilibrium Hamiltonian (no bias-induced
//! Hartree potential drop, no nonequilibrium charge redistribution, and no
//! self-consistent Poisson–NEGF electrostatics).
//!
//! # Conventions
//! - Chemical potentials:
//!   `mu_L = E_F + alpha_V * dmu`, `mu_R = E_F - (1 - alpha_V) * dmu`,
//!   with `dmu = e V = mu_L - mu_R` and `alpha_V in [0, 1]` (default `0.5`).
//! - Positive-conductance Landauer sign convention:
//!   `J(dmu, kT_L, kT_R) = int_{-inf}^{+inf} T(E) [f_L(E) - f_R(E)] dE`,
//!   so `dmu > 0` drives positive current (`G = dI/dV >= 0`, `V * I(V) >= 0` when
//!   `T_L = T_R` and `T(E) >= 0`).
//! - Pure numerical core (ADR 0017): zero file I/O, zero `serde`, zero logging,
//!   and completely unit-agnostic internally (`J` carries the caller's energy
//!   unit; `dj_ddmu` and `conductance_e2_over_h = g_s * dj_ddmu` are dimensionless).

use crate::device_junction::{
    AlignedDeviceAtK, DeviceAlignmentReport, DeviceJunctionError, DeviceJunctionSpec, EnergyFrame,
    assemble_verified_junction,
};
use crate::greens::GreensError;
use crate::principal_layer::{
    PackingPolicy, PrincipalLayerError, RealSpaceHamiltonian, TransportAxis, TransverseMesh,
    build_principal_layer,
};
use crate::two_terminal::{self, SolverSettings, TwoTerminalSystem};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::f64::consts::PI;

/// Mandatory provenance tag distinguishing fixed-H Landauer I–V from future
/// self-consistent Poisson–NEGF electrostatics.
pub const MODEL_TAG: &str = "fixed_h_landauer_non_self_consistent";

/// Default thermal tail truncation multiplier `W` (`exp(-40) ~ 4.25e-18 < eps_mach`).
pub const DEFAULT_TAIL_MULTIPLIER: f64 = 40.0;
/// Fail-closed minimum thermal tail multiplier `W >= 10.0`.
pub const MIN_TAIL_MULTIPLIER: f64 = 10.0;
/// Default absolute quadrature tolerance on the energy integral `J` (and `dJ/ddmu`).
pub const DEFAULT_ABS_TOL: f64 = 1e-12;
/// Default relative quadrature tolerance on the energy integral `J` (and `dJ/ddmu`).
pub const DEFAULT_REL_TOL: f64 = 1e-10;
/// Default maximum transmission evaluations per adaptive integral.
pub const DEFAULT_MAX_EVALUATIONS: usize = 8192;
/// Fail-closed negative-transmission rejection floor (`T(E) < -1e-9` rejected).
pub const TRANSMISSION_NEG_TOL: f64 = 1e-9;

/// Configuration for fixed-H Landauer–Büttiker finite-bias current and conductance.
#[derive(Clone, Debug, PartialEq)]
pub struct LandauerIvConfig {
    /// Equilibrium Fermi energy `E_F` (in the caller's energy unit).
    pub fermi_energy: f64,
    /// Left-lead thermal energy `k_B T_L >= 0` (in the same energy unit).
    pub kt_left: f64,
    /// Right-lead thermal energy `k_B T_R >= 0` (in the same energy unit).
    pub kt_right: f64,
    /// Bias-split parameter `alpha_V in [0, 1]` (`mu_L = E_F + alpha_V * dmu`,
    /// `mu_R = E_F - (1 - alpha_V) * dmu`; default `0.5`).
    pub bias_split: f64,
    /// Spin-degeneracy factor `g_s in {1, 2}` (default `2` for spin-unpolarized).
    pub spin_degeneracy: u8,
    /// Thermal tail multiplier `W >= 10.0` (default `40.0`).
    pub tail_multiplier: f64,
    /// Absolute adaptive quadrature tolerance (default `1e-12`).
    pub abs_tol: f64,
    /// Relative adaptive quadrature tolerance (default `1e-10`).
    pub rel_tol: f64,
    /// Maximum transmission evaluations per integral before failing closed.
    pub max_evaluations: usize,
    /// Optional caller-supplied energy breakpoints (e.g. step discontinuities,
    /// band edges, or narrow resonance centers).
    pub breakpoints: Vec<f64>,
}

impl LandauerIvConfig {
    /// Symmetric-temperature (`k_B T_L = k_B T_R = kt`), symmetric-bias (`alpha_V = 0.5`),
    /// spin-degenerate (`g_s = 2`) configuration with frozen defaults.
    pub fn symmetric(fermi_energy: f64, kt: f64) -> Self {
        Self {
            fermi_energy,
            kt_left: kt,
            kt_right: kt,
            bias_split: 0.5,
            spin_degeneracy: 2,
            tail_multiplier: DEFAULT_TAIL_MULTIPLIER,
            abs_tol: DEFAULT_ABS_TOL,
            rel_tol: DEFAULT_REL_TOL,
            max_evaluations: DEFAULT_MAX_EVALUATIONS,
            breakpoints: Vec::new(),
        }
    }

    /// Validate all configuration parameters fail-closed.
    pub fn validate(&self) -> Result<(), LandauerIvError> {
        if !self.fermi_energy.is_finite() {
            return Err(LandauerIvError::InvalidParameter {
                what: "fermi_energy",
                value: self.fermi_energy,
            });
        }
        if !self.kt_left.is_finite() || self.kt_left < 0.0 {
            return Err(LandauerIvError::InvalidParameter {
                what: "kt_left",
                value: self.kt_left,
            });
        }
        if !self.kt_right.is_finite() || self.kt_right < 0.0 {
            return Err(LandauerIvError::InvalidParameter {
                what: "kt_right",
                value: self.kt_right,
            });
        }
        if !self.bias_split.is_finite() || !(0.0..=1.0).contains(&self.bias_split) {
            return Err(LandauerIvError::InvalidBiasSplit {
                bias_split: self.bias_split,
            });
        }
        if self.spin_degeneracy != 1 && self.spin_degeneracy != 2 {
            return Err(LandauerIvError::InvalidSpinDegeneracy {
                spin_degeneracy: self.spin_degeneracy,
            });
        }
        if !self.tail_multiplier.is_finite() || self.tail_multiplier < MIN_TAIL_MULTIPLIER {
            return Err(LandauerIvError::InvalidParameter {
                what: "tail_multiplier",
                value: self.tail_multiplier,
            });
        }
        if !self.abs_tol.is_finite() || self.abs_tol <= 0.0 {
            return Err(LandauerIvError::InvalidParameter {
                what: "abs_tol",
                value: self.abs_tol,
            });
        }
        if !self.rel_tol.is_finite() || self.rel_tol <= 0.0 {
            return Err(LandauerIvError::InvalidParameter {
                what: "rel_tol",
                value: self.rel_tol,
            });
        }
        if self.max_evaluations < GK_N {
            return Err(LandauerIvError::InvalidParameter {
                what: "max_evaluations",
                value: self.max_evaluations as f64,
            });
        }
        for &bp in &self.breakpoints {
            if !bp.is_finite() {
                return Err(LandauerIvError::InvalidParameter {
                    what: "breakpoint",
                    value: bp,
                });
            }
        }
        Ok(())
    }
}

/// Typed fail-closed errors for Stage P3 Landauer–Büttiker current/conductance.
#[derive(Clone, Debug, PartialEq)]
pub enum LandauerIvError {
    InvalidParameter {
        what: &'static str,
        value: f64,
    },
    InvalidSpinDegeneracy {
        spin_degeneracy: u8,
    },
    InvalidBiasSplit {
        bias_split: f64,
    },
    EmptyBiasGrid,
    NonFiniteTransmission {
        energy: f64,
        transmission: f64,
    },
    NegativeTransmission {
        energy: f64,
        transmission: f64,
    },
    QuadratureNotConverged {
        what: &'static str,
        estimate: f64,
        error_estimate: f64,
        tolerance: f64,
        evaluations: usize,
    },
    CallbackFailed(String),
    DeviceJunction(DeviceJunctionError),
    PrincipalLayer(PrincipalLayerError),
    Greens(GreensError),
}

impl std::fmt::Display for LandauerIvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for LandauerIvError {}

impl From<DeviceJunctionError> for LandauerIvError {
    fn from(value: DeviceJunctionError) -> Self {
        Self::DeviceJunction(value)
    }
}

impl From<PrincipalLayerError> for LandauerIvError {
    fn from(value: PrincipalLayerError) -> Self {
        Self::PrincipalLayer(value)
    }
}

impl From<GreensError> for LandauerIvError {
    fn from(value: GreensError) -> Self {
        Self::Greens(value)
    }
}

/// Fixed-H Landauer–Büttiker current and differential conductance at one bias `dmu`.
#[derive(Clone, Debug, PartialEq)]
pub struct LandauerIvPoint {
    /// Always [`MODEL_TAG`] = `"fixed_h_landauer_non_self_consistent"`.
    pub model: &'static str,
    /// Applied energy bias `dmu = e V = mu_L - mu_R` in caller's energy unit.
    pub bias: f64,
    /// Left lead chemical potential `mu_L = E_F + alpha_V * dmu`.
    pub mu_left: f64,
    /// Right lead chemical potential `mu_R = E_F - (1 - alpha_V) * dmu`.
    pub mu_right: f64,
    /// Spin-degeneracy factor `g_s in {1, 2}`.
    pub spin_degeneracy: u8,
    /// Raw energy integral `J = int T(E) [f_L(E) - f_R(E)] dE` (caller's energy unit).
    pub energy_integral: f64,
    /// Current `g_s * J` in units of `(e / h) * [energy unit]`.
    pub current_e_over_h: f64,
    /// Atomic-unit current `(g_s / (2 pi)) * J` (in `e E_h / hbar` when energy unit is `Ha`).
    pub current_au: f64,
    /// Dimensionless fixed-H derivative `dJ / d(dmu)`.
    pub dj_ddmu: f64,
    /// Differential conductance `g_s * dJ / d(dmu)` in units of `e^2 / h`.
    pub conductance_e2_over_h: f64,
    /// Atomic-unit differential conductance `(g_s / (2 pi)) * dJ / d(dmu)` (`e^2 / hbar = 1`).
    pub conductance_au: f64,
    /// Adaptive quadrature error estimate on `J`.
    pub current_error_estimate: f64,
    /// Adaptive quadrature error estimate on `dJ / d(dmu)`.
    pub conductance_error_estimate: f64,
    /// Number of quadrature integrand evaluations used for `J`.
    pub current_evaluations: usize,
    /// Number of quadrature integrand evaluations used for `dJ / d(dmu)`.
    pub conductance_evaluations: usize,
    /// Integration window `[E_lo, E_hi]` in caller's energy unit.
    pub window: [f64; 2],
}

/// Linear-response zero-bias conductance `G(T) = (dI/dV)|_{V=0}`.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearConductancePoint {
    /// Always [`MODEL_TAG`] = `"fixed_h_landauer_non_self_consistent"`.
    pub model: &'static str,
    pub fermi_energy: f64,
    pub kt: f64,
    pub spin_degeneracy: u8,
    pub dj_ddmu: f64,
    pub conductance_e2_over_h: f64,
    pub conductance_au: f64,
    pub error_estimate: f64,
    pub evaluations: usize,
    pub window: [f64; 2],
}

/// End-to-end fixed-H I–V curve for a verified P2b supercell device junction.
#[derive(Clone, Debug)]
pub struct DeviceLandauerIvResult {
    pub model: &'static str,
    pub axis: TransportAxis,
    pub energy_unit: String,
    pub energy_frame: EnergyFrame,
    pub k_mesh: TransverseMesh,
    pub alignment_report: DeviceAlignmentReport,
    pub linear_conductance: Option<LinearConductancePoint>,
    pub points: Vec<LandauerIvPoint>,
}

/// End-to-end fixed-H I–V curve for a P2a bulk lead.
#[derive(Clone, Debug)]
pub struct BulkLandauerIvResult {
    pub model: &'static str,
    pub axis: TransportAxis,
    pub energy_unit: String,
    pub num_wann: usize,
    pub n_pl: usize,
    pub k_mesh: TransverseMesh,
    pub exact_packing: bool,
    pub max_dropped_frobenius: f64,
    pub max_dropped_spectral_sum: f64,
    pub linear_conductance: Option<LinearConductancePoint>,
    pub points: Vec<LandauerIvPoint>,
}

// ============================================================================
// Overflow-safe, cancellation-free Fermi-Dirac kernels (§2.3)
// ============================================================================

/// Overflow-safe Fermi–Dirac occupation `f(E; mu, kT)` for `kT >= 0`.
#[inline]
pub fn fermi_dirac(energy: f64, mu: f64, kt: f64) -> f64 {
    if kt == 0.0 {
        if energy < mu {
            1.0
        } else if energy > mu {
            0.0
        } else {
            0.5
        }
    } else {
        let x = (energy - mu) / kt;
        if x >= 0.0 {
            let e = (-x).exp();
            e / (1.0 + e)
        } else {
            1.0 / (1.0 + x.exp())
        }
    }
}

/// Overflow-safe, cancellation-free Fermi–Dirac difference
/// `f(E; mu_L, kT_L) - f(E; mu_R, kT_R)` using the 3-branch `-expm1(-d)` identity
/// (`negf-phase3-design.md` §2.3). Every exponential argument is `<= 0`.
#[inline]
pub fn fermi_diff(energy: f64, mu_l: f64, kt_l: f64, mu_r: f64, kt_r: f64) -> f64 {
    if kt_l == 0.0 || kt_r == 0.0 {
        return fermi_dirac(energy, mu_l, kt_l) - fermi_dirac(energy, mu_r, kt_r);
    }
    let xl = (energy - mu_l) / kt_l;
    let xr = (energy - mu_r) / kt_r;
    if !xl.is_finite() || !xr.is_finite() {
        return fermi_dirac(energy, mu_l, kt_l) - fermi_dirac(energy, mu_r, kt_r);
    }
    let (xmin, xmax, sign) = if xl <= xr {
        (xl, xr, 1.0)
    } else {
        (xr, xl, -1.0)
    };
    let d = xmax - xmin;
    if d == 0.0 {
        return 0.0;
    }
    let num_factor = -(-d).exp_m1(); // 1 - exp(-d) > 0 without cancellation
    let val = if xmax <= 0.0 {
        let ex_min = xmin.exp();
        let ex_max = xmax.exp();
        (ex_max * num_factor) / ((1.0 + ex_min) * (1.0 + ex_max))
    } else if xmin >= 0.0 {
        let e_neg_min = (-xmin).exp();
        let e_neg_max = (-xmax).exp();
        (e_neg_min * num_factor) / ((1.0 + e_neg_min) * (1.0 + e_neg_max))
    } else {
        let ex_min = xmin.exp();
        let e_neg_max = (-xmax).exp();
        num_factor / ((1.0 + ex_min) * (1.0 + e_neg_max))
    };
    sign * val
}

/// Overflow-safe negative energy derivative `-df/dE(E; mu, kT) >= 0` for `kT > 0`.
/// Returns `0.0` when `kT <= 0.0` (the `T = 0` delta function is handled analytically).
#[inline]
pub fn neg_fermi_deriv(energy: f64, mu: f64, kt: f64) -> f64 {
    if kt <= 0.0 {
        return 0.0;
    }
    let ax = ((energy - mu) / kt).abs();
    let e = (-ax).exp();
    let denom = 1.0 + e;
    e / (kt * denom * denom)
}

// ============================================================================
// Exact QUADPACK G7-K15 Gauss–Kronrod quadrature (15 evals/panel, degree 23)
// ============================================================================

const GK_N: usize = 15;

/// Non-negative abscissae of 15-point Gauss–Kronrod rule on `[-1, 1]`.
/// Odd indices (`1, 3, 5, 7`) are the embedded 7-point Gauss–Legendre nodes.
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

/// Weights for the 15-point Kronrod rule corresponding to `XGK`.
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

/// Weights for the embedded 7-point Gauss–Legendre rule at `XGK[1, 3, 5, 7]`.
const WG: [f64; 4] = [
    0.129_484_966_168_869_7,
    0.279_705_391_489_276_64,
    0.381_830_050_505_118_9,
    0.417_959_183_673_469_4,
];

#[derive(Clone, Copy, Debug)]
struct Panel {
    a: f64,
    b: f64,
    val: f64,
    err: f64,
}

impl PartialEq for Panel {
    fn eq(&self, other: &Self) -> bool {
        self.err.to_bits() == other.err.to_bits()
    }
}
impl Eq for Panel {}

impl PartialOrd for Panel {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Panel {
    fn cmp(&self, other: &Self) -> Ordering {
        self.err.total_cmp(&other.err)
    }
}

fn eval_gk15<F>(a: f64, b: f64, f: &mut F, evals: &mut usize) -> Result<Panel, LandauerIvError>
where
    F: FnMut(f64) -> Result<f64, LandauerIvError>,
{
    let mid = 0.5 * (a + b);
    let half = 0.5 * (b - a);
    let f_mid = f(mid)?;
    *evals += 1;
    let mut res_g = WG[3] * f_mid;
    let mut res_k = WGK[7] * f_mid;
    for j in 0..7 {
        let dx = half * XGK[j];
        let f_sum = f(mid - dx)? + f(mid + dx)?;
        *evals += 2;
        res_k += WGK[j] * f_sum;
        if j % 2 == 1 {
            res_g += WG[j / 2] * f_sum;
        }
    }
    let val = half * res_k;
    let err = (half * (res_k - res_g)).abs();
    Ok(Panel { a, b, val, err })
}

fn build_sorted_breakpoints(
    e_lo: f64,
    e_hi: f64,
    mu_l: f64,
    kt_l: f64,
    mu_r: f64,
    kt_r: f64,
    user_breakpoints: &[f64],
) -> Vec<f64> {
    let mut pts = Vec::with_capacity(12 + user_breakpoints.len());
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
        // When bias exceeds ~12 kT, add compact interior thermal brackets near mu_min/mu_max
        // so kT-wide -df/dE spikes are resolved on iteration 0.
        if mu_max - mu_min > 12.0 * kt_max {
            for (mu, kt) in [(mu_l, kt_l), (mu_r, kt_r)] {
                if kt > 0.0 {
                    let p_in = if mu == mu_min {
                        mu + 6.0 * kt
                    } else {
                        mu - 6.0 * kt
                    };
                    if p_in > mu_min && p_in < mu_max {
                        pts.push(p_in);
                    }
                }
            }
        }
    }
    for &bp in user_breakpoints {
        if bp > e_lo && bp < e_hi {
            pts.push(bp);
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

/// Composite adaptive 15-point Gauss–Kronrod (embedded 7-point Gauss–Legendre)
/// integration with fail-closed budget guard.
fn adaptive_gl16<F>(
    what: &'static str,
    breakpoints: &[f64],
    abs_tol: f64,
    rel_tol: f64,
    max_evaluations: usize,
    f: &mut F,
) -> Result<(f64, f64, usize), LandauerIvError>
where
    F: FnMut(f64) -> Result<f64, LandauerIvError>,
{
    if breakpoints.len() < 2 {
        return Ok((0.0, 0.0, 0));
    }
    let mut evals = 0usize;
    let mut heap: BinaryHeap<Panel> = BinaryHeap::new();
    let mut total_val = 0.0_f64;
    let mut total_err = 0.0_f64;

    for pair in breakpoints.windows(2) {
        let a = pair[0];
        let b = pair[1];
        if b <= a {
            continue;
        }
        if evals + GK_N > max_evaluations {
            let tol = abs_tol.max(rel_tol * total_val.abs());
            return Err(LandauerIvError::QuadratureNotConverged {
                what,
                estimate: total_val,
                error_estimate: total_err,
                tolerance: tol,
                evaluations: evals,
            });
        }
        let panel = eval_gk15(a, b, f, &mut evals)?;
        total_val += panel.val;
        total_err += panel.err;
        heap.push(panel);
    }

    loop {
        let tol = abs_tol.max(rel_tol * total_val.abs());
        if total_err <= tol {
            return Ok((total_val, total_err, evals));
        }
        let Some(worst) = heap.pop() else {
            return Ok((total_val, total_err, evals));
        };
        let m = 0.5 * (worst.a + worst.b);
        if m == worst.a || m == worst.b || worst.b - worst.a <= 1e-14 * worst.a.abs().max(1.0) {
            return Err(LandauerIvError::QuadratureNotConverged {
                what,
                estimate: total_val,
                error_estimate: total_err,
                tolerance: tol,
                evaluations: evals,
            });
        }
        if evals + 2 * GK_N > max_evaluations {
            return Err(LandauerIvError::QuadratureNotConverged {
                what,
                estimate: total_val,
                error_estimate: total_err,
                tolerance: tol,
                evaluations: evals,
            });
        }
        total_val -= worst.val;
        total_err -= worst.err;

        let left = eval_gk15(worst.a, m, f, &mut evals)?;
        let right = eval_gk15(m, worst.b, f, &mut evals)?;
        total_val += left.val + right.val;
        total_err += left.err + right.err;
        heap.push(left);
        heap.push(right);
    }
}

/// Validated, memoized wrapper around a fixed-H transmission closure `T(E)`.
struct CachedTransmission<F> {
    func: F,
    cache: HashMap<u64, f64>,
}

impl<F, E> CachedTransmission<F>
where
    F: FnMut(f64) -> Result<f64, E>,
    E: std::fmt::Display,
{
    fn new(func: F) -> Self {
        Self {
            func,
            cache: HashMap::new(),
        }
    }

    fn eval(&mut self, energy: f64) -> Result<f64, LandauerIvError> {
        let key = energy.to_bits();
        if let Some(&cached) = self.cache.get(&key) {
            return Ok(cached);
        }
        let t = (self.func)(energy).map_err(|e| LandauerIvError::CallbackFailed(e.to_string()))?;
        if !t.is_finite() {
            return Err(LandauerIvError::NonFiniteTransmission {
                energy,
                transmission: t,
            });
        }
        if t < -TRANSMISSION_NEG_TOL {
            return Err(LandauerIvError::NegativeTransmission {
                energy,
                transmission: t,
            });
        }
        self.cache.insert(key, t);
        Ok(t)
    }
}

// ============================================================================
// Core P3 Drivers: single bias point, I-V curve, linear-response conductance
// ============================================================================

/// Compute fixed-H Landauer–Büttiker current and differential conductance at a
/// single applied bias `bias` (`dmu = e V`) for an arbitrary transmission closure
/// `T(E)`.
pub fn landauer_iv_point<F, E>(
    transmission_fn: F,
    bias: f64,
    config: &LandauerIvConfig,
) -> Result<LandauerIvPoint, LandauerIvError>
where
    F: FnMut(f64) -> Result<f64, E>,
    E: std::fmt::Display,
{
    let mut cached = CachedTransmission::new(transmission_fn);
    landauer_iv_point_cached(&mut cached, bias, config)
}

fn landauer_iv_point_cached<F, E>(
    cached: &mut CachedTransmission<F>,
    bias: f64,
    config: &LandauerIvConfig,
) -> Result<LandauerIvPoint, LandauerIvError>
where
    F: FnMut(f64) -> Result<f64, E>,
    E: std::fmt::Display,
{
    config.validate()?;
    if !bias.is_finite() {
        return Err(LandauerIvError::InvalidParameter {
            what: "bias",
            value: bias,
        });
    }

    let mu_l = config.fermi_energy + config.bias_split * bias;
    let mu_r = config.fermi_energy - (1.0 - config.bias_split) * bias;
    let kt_l = config.kt_left;
    let kt_r = config.kt_right;
    let kt_max = kt_l.max(kt_r);
    let e_lo = mu_l.min(mu_r) - config.tail_multiplier * kt_max;
    let e_hi = mu_l.max(mu_r) + config.tail_multiplier * kt_max;
    let gs = f64::from(config.spin_degeneracy);

    // 1. Current integral J = int T(E) [f_L(E) - f_R(E)] dE
    let (energy_integral, current_error_estimate, current_evaluations) = if mu_l == mu_r
        && kt_l == kt_r
    {
        // Exact algebraic vanishing at zero bias & equal temperature.
        (0.0, 0.0, 0)
    } else if kt_l == 0.0 && kt_r == 0.0 {
        let sign = if mu_l > mu_r { 1.0 } else { -1.0 };
        let bps = build_sorted_breakpoints(
            mu_l.min(mu_r),
            mu_l.max(mu_r),
            mu_l,
            0.0,
            mu_r,
            0.0,
            &config.breakpoints,
        );
        let mut integrand = |e: f64| -> Result<f64, LandauerIvError> {
            let t = cached.eval(e)?;
            Ok(sign * t)
        };
        adaptive_gl16(
            "landauer_current_t0",
            &bps,
            config.abs_tol,
            config.rel_tol,
            config.max_evaluations,
            &mut integrand,
        )?
    } else {
        let bps = build_sorted_breakpoints(e_lo, e_hi, mu_l, kt_l, mu_r, kt_r, &config.breakpoints);
        let mut integrand = |e: f64| -> Result<f64, LandauerIvError> {
            let w = fermi_diff(e, mu_l, kt_l, mu_r, kt_r);
            if w == 0.0 {
                return Ok(0.0);
            }
            let t = cached.eval(e)?;
            Ok(t * w)
        };
        adaptive_gl16(
            "landauer_current",
            &bps,
            config.abs_tol,
            config.rel_tol,
            config.max_evaluations,
            &mut integrand,
        )?
    };

    // 2. Fixed-H analytic differential conductance dJ / d(dmu)
    let alpha = config.bias_split;
    let one_minus_alpha = 1.0 - alpha;
    let (dj_ddmu, conductance_error_estimate, conductance_evaluations) = if kt_l == 0.0
        && kt_r == 0.0
    {
        if mu_l == mu_r {
            let t = cached.eval(mu_l)?;
            (t, 0.0, 1)
        } else {
            let mut g = 0.0;
            let mut ev = 0;
            if alpha > 0.0 {
                g += alpha * cached.eval(mu_l)?;
                ev += 1;
            }
            if one_minus_alpha > 0.0 {
                g += one_minus_alpha * cached.eval(mu_r)?;
                ev += 1;
            }
            (g, 0.0, ev)
        }
    } else if kt_l == 0.0 && kt_r > 0.0 {
        let mut g_base = 0.0;
        let mut ev_base = 0;
        if alpha > 0.0 {
            g_base = alpha * cached.eval(mu_l)?;
            ev_base = 1;
        }
        if one_minus_alpha == 0.0 {
            (g_base, 0.0, ev_base)
        } else {
            let r_lo = mu_r - config.tail_multiplier * kt_r;
            let r_hi = mu_r + config.tail_multiplier * kt_r;
            let bps =
                build_sorted_breakpoints(r_lo, r_hi, mu_r, kt_r, mu_r, kt_r, &config.breakpoints);
            let mut integrand = |e: f64| -> Result<f64, LandauerIvError> {
                let w = one_minus_alpha * neg_fermi_deriv(e, mu_r, kt_r);
                if w == 0.0 {
                    return Ok(0.0);
                }
                Ok(cached.eval(e)? * w)
            };
            let (val, err, ev) = adaptive_gl16(
                "landauer_conductance_mixed_r",
                &bps,
                config.abs_tol,
                config.rel_tol,
                config.max_evaluations,
                &mut integrand,
            )?;
            (g_base + val, err, ev_base + ev)
        }
    } else if kt_l > 0.0 && kt_r == 0.0 {
        let mut g_base = 0.0;
        let mut ev_base = 0;
        if one_minus_alpha > 0.0 {
            g_base = one_minus_alpha * cached.eval(mu_r)?;
            ev_base = 1;
        }
        if alpha == 0.0 {
            (g_base, 0.0, ev_base)
        } else {
            let l_lo = mu_l - config.tail_multiplier * kt_l;
            let l_hi = mu_l + config.tail_multiplier * kt_l;
            let bps =
                build_sorted_breakpoints(l_lo, l_hi, mu_l, kt_l, mu_l, kt_l, &config.breakpoints);
            let mut integrand = |e: f64| -> Result<f64, LandauerIvError> {
                let w = alpha * neg_fermi_deriv(e, mu_l, kt_l);
                if w == 0.0 {
                    return Ok(0.0);
                }
                Ok(cached.eval(e)? * w)
            };
            let (val, err, ev) = adaptive_gl16(
                "landauer_conductance_mixed_l",
                &bps,
                config.abs_tol,
                config.rel_tol,
                config.max_evaluations,
                &mut integrand,
            )?;
            (g_base + val, err, ev_base + ev)
        }
    } else {
        let bps = build_sorted_breakpoints(e_lo, e_hi, mu_l, kt_l, mu_r, kt_r, &config.breakpoints);
        let mut integrand = |e: f64| -> Result<f64, LandauerIvError> {
            let w = alpha * neg_fermi_deriv(e, mu_l, kt_l)
                + one_minus_alpha * neg_fermi_deriv(e, mu_r, kt_r);
            if w == 0.0 {
                return Ok(0.0);
            }
            Ok(cached.eval(e)? * w)
        };
        adaptive_gl16(
            "landauer_conductance",
            &bps,
            config.abs_tol,
            config.rel_tol,
            config.max_evaluations,
            &mut integrand,
        )?
    };

    let current_e_over_h = gs * energy_integral;
    let conductance_e2_over_h = gs * dj_ddmu;
    Ok(LandauerIvPoint {
        model: MODEL_TAG,
        bias,
        mu_left: mu_l,
        mu_right: mu_r,
        spin_degeneracy: config.spin_degeneracy,
        energy_integral,
        current_e_over_h,
        current_au: current_e_over_h / (2.0 * PI),
        dj_ddmu,
        conductance_e2_over_h,
        conductance_au: conductance_e2_over_h / (2.0 * PI),
        current_error_estimate,
        conductance_error_estimate,
        current_evaluations,
        conductance_evaluations,
        window: [e_lo, e_hi],
    })
}

/// Evaluate a fixed-H Landauer–Büttiker `I(V)` and `dI/dV` curve across a slice of
/// biases, reusing cached `T(E)` evaluations across bias points.
pub fn landauer_iv_curve<F, E>(
    transmission_fn: F,
    biases: &[f64],
    config: &LandauerIvConfig,
) -> Result<Vec<LandauerIvPoint>, LandauerIvError>
where
    F: FnMut(f64) -> Result<f64, E>,
    E: std::fmt::Display,
{
    config.validate()?;
    if biases.is_empty() {
        return Err(LandauerIvError::EmptyBiasGrid);
    }
    let mut cached = CachedTransmission::new(transmission_fn);
    let mut out = Vec::with_capacity(biases.len());
    for &b in biases {
        out.push(landauer_iv_point_cached(&mut cached, b, config)?);
    }
    Ok(out)
}

/// Evaluate equilibrium linear-response conductance `G(T) = (dI/dV)|_{V=0}` for
/// equal lead temperatures `k_B T_L == k_B T_R == k_B T`.
///
/// Fails closed if `config.kt_left != config.kt_right`. Strictly independent of
/// `config.bias_split`.
pub fn linear_response_conductance<F, E>(
    transmission_fn: F,
    config: &LandauerIvConfig,
) -> Result<LinearConductancePoint, LandauerIvError>
where
    F: FnMut(f64) -> Result<f64, E>,
    E: std::fmt::Display,
{
    let mut cached = CachedTransmission::new(transmission_fn);
    linear_response_conductance_cached(&mut cached, config)
}

fn linear_response_conductance_cached<F, E>(
    cached: &mut CachedTransmission<F>,
    config: &LandauerIvConfig,
) -> Result<LinearConductancePoint, LandauerIvError>
where
    F: FnMut(f64) -> Result<f64, E>,
    E: std::fmt::Display,
{
    config.validate()?;
    if (config.kt_left - config.kt_right).abs() > 0.0 {
        return Err(LandauerIvError::InvalidParameter {
            what: "kt_left != kt_right in linear_response_conductance",
            value: (config.kt_left - config.kt_right).abs(),
        });
    }
    let kt = config.kt_left;
    let ef = config.fermi_energy;
    let e_lo = ef - config.tail_multiplier * kt;
    let e_hi = ef + config.tail_multiplier * kt;
    let (dj_ddmu, error_estimate, evaluations) = if kt == 0.0 {
        (cached.eval(ef)?, 0.0, 1)
    } else {
        let bps = build_sorted_breakpoints(e_lo, e_hi, ef, kt, ef, kt, &config.breakpoints);
        let mut integrand = |e: f64| -> Result<f64, LandauerIvError> {
            let w = neg_fermi_deriv(e, ef, kt);
            if w == 0.0 {
                return Ok(0.0);
            }
            Ok(cached.eval(e)? * w)
        };
        adaptive_gl16(
            "linear_response_conductance",
            &bps,
            config.abs_tol,
            config.rel_tol,
            config.max_evaluations,
            &mut integrand,
        )?
    };
    let gs = f64::from(config.spin_degeneracy);
    let conductance_e2_over_h = gs * dj_ddmu;
    Ok(LinearConductancePoint {
        model: MODEL_TAG,
        fermi_energy: ef,
        kt,
        spin_degeneracy: config.spin_degeneracy,
        dj_ddmu,
        conductance_e2_over_h,
        conductance_au: conductance_e2_over_h / (2.0 * PI),
        error_estimate,
        evaluations,
        window: [e_lo, e_hi],
    })
}

// ============================================================================
// End-to-end wrappers for P2b verified device junctions and P2a bulk leads
// ============================================================================

fn eval_aligned_device_transmission(
    aligned: &[AlignedDeviceAtK],
    k_mesh: &TransverseMesh,
    energy_frame: EnergyFrame,
    delta_e_left: f64,
    energy: f64,
    solver_settings: &SolverSettings,
) -> Result<f64, GreensError> {
    let e_eval = match energy_frame {
        EnergyFrame::DeviceSupercell => energy,
        EnergyFrame::LeftLead => energy + delta_e_left,
    };
    let mut t_sum = 0.0_f64;
    for ((_, w), dev_k) in k_mesh.points.iter().zip(aligned) {
        let pt = two_terminal::transmission_at_without_open_channels(
            &dev_k.system,
            e_eval,
            solver_settings,
        )?;
        t_sum += w * pt.transmission;
    }
    Ok(t_sum)
}

/// Evaluate a fixed-H Landauer–Büttiker `I(V)` and `dI/dV` curve on a verified
/// Stage P2b two-terminal device junction.
///
/// Assembles and verifies the supercell-to-lead alignment ONCE across `k_mesh`,
/// then integrates `T(E)` across all requested biases with memoized energy reuse.
pub fn device_landauer_iv(
    spec: &DeviceJunctionSpec<'_>,
    k_mesh: &TransverseMesh,
    biases: &[f64],
    config: &LandauerIvConfig,
    solver_settings: &SolverSettings,
) -> Result<DeviceLandauerIvResult, LandauerIvError> {
    config.validate()?;
    if biases.is_empty() {
        return Err(LandauerIvError::EmptyBiasGrid);
    }
    let (alignment_report, aligned) = assemble_verified_junction(spec, k_mesh)?;
    let frame = spec.energy_frame;
    let de_l = alignment_report.delta_e_left;

    let mut cached = CachedTransmission::new(|energy: f64| {
        eval_aligned_device_transmission(&aligned, k_mesh, frame, de_l, energy, solver_settings)
    });

    let linear_conductance = if config.kt_left == config.kt_right {
        Some(linear_response_conductance_cached(&mut cached, config)?)
    } else {
        None
    };

    let mut points = Vec::with_capacity(biases.len());
    for &b in biases {
        points.push(landauer_iv_point_cached(&mut cached, b, config)?);
    }

    Ok(DeviceLandauerIvResult {
        model: MODEL_TAG,
        axis: spec.axis,
        energy_unit: spec.device_supercell.energy_unit.clone(),
        energy_frame: frame,
        k_mesh: k_mesh.clone(),
        alignment_report,
        linear_conductance,
        points,
    })
}

/// Evaluate a fixed-H Landauer–Büttiker `I(V)` and `dI/dV` curve on a Stage P2a
/// bulk lead `RealSpaceHamiltonian`.
pub fn bulk_landauer_iv(
    hr: &RealSpaceHamiltonian,
    axis: TransportAxis,
    k_mesh: &TransverseMesh,
    packing: PackingPolicy,
    biases: &[f64],
    config: &LandauerIvConfig,
    solver_settings: &SolverSettings,
) -> Result<BulkLandauerIvResult, LandauerIvError> {
    config.validate()?;
    if biases.is_empty() {
        return Err(LandauerIvError::EmptyBiasGrid);
    }
    k_mesh.validate()?;
    hr.validate(solver_settings.hermiticity_tol)?;

    let mut systems: Vec<TwoTerminalSystem> = Vec::with_capacity(k_mesh.len());
    let mut n_pl = 0usize;
    let mut exact_packing = true;
    let mut max_dropped_frobenius = 0.0_f64;
    let mut max_dropped_spectral_sum = 0.0_f64;
    for (idx, &(k_perp, _)) in k_mesh.points.iter().enumerate() {
        let pl = build_principal_layer(hr, axis, k_perp, packing, solver_settings.hermiticity_tol)?;
        if idx == 0 {
            n_pl = pl.n_pl;
        }
        if pl.truncation.dropped_shells > 0 {
            exact_packing = false;
        }
        max_dropped_frobenius = max_dropped_frobenius.max(pl.truncation.dropped_frobenius);
        max_dropped_spectral_sum = max_dropped_spectral_sum.max(pl.truncation.dropped_spectral_sum);
        systems.push(pl.pristine_bulk_system());
    }

    let mut cached = CachedTransmission::new(|energy: f64| -> Result<f64, GreensError> {
        let mut t_sum = 0.0_f64;
        for ((_, w), sys) in k_mesh.points.iter().zip(&systems) {
            let pt =
                two_terminal::transmission_at_without_open_channels(sys, energy, solver_settings)?;
            t_sum += w * pt.transmission;
        }
        Ok(t_sum)
    });

    let linear_conductance = if config.kt_left == config.kt_right {
        Some(linear_response_conductance_cached(&mut cached, config)?)
    } else {
        None
    };

    let mut points = Vec::with_capacity(biases.len());
    for &b in biases {
        points.push(landauer_iv_point_cached(&mut cached, b, config)?);
    }

    Ok(BulkLandauerIvResult {
        model: MODEL_TAG,
        axis,
        energy_unit: hr.energy_unit.clone(),
        num_wann: hr.num_wann,
        n_pl,
        k_mesh: k_mesh.clone(),
        exact_packing,
        max_dropped_frobenius,
        max_dropped_spectral_sum,
        linear_conductance,
        points,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gk15_nodes_and_weights_integrate_polynomials_to_degree_23() {
        for k in 0..=11_i32 {
            let deg = 2 * k;
            let exact = 2.0 / ((deg + 1) as f64);
            let mut evals = 0;
            let p = eval_gk15(-1.0, 1.0, &mut |x| Ok(x.powi(deg)), &mut evals).unwrap();
            assert_eq!(evals, GK_N);
            assert!(
                (p.val - exact).abs() <= 1e-14,
                "GK15 polynomial x^{deg} error = {:.3e}",
                (p.val - exact).abs()
            );
            if k <= 6 {
                assert!(
                    p.err <= 1e-14,
                    "G7 embedded rule error on x^{deg} = {:.3e}",
                    p.err
                );
            }
        }
    }

    #[test]
    fn landauer_iv_without_open_channels_matches_full_transmission_at_both_call_sites() {
        use crate::device_junction::{
            AlignmentMode, DeviceMapping, InterfaceTolerances, LeadGauge, WrapAroundPolicy,
            build_pristine_supercell,
        };
        use crate::principal_layer::{DEFAULT_HERMITICITY_TOL, HoppingBlock};
        use num_complex::Complex64 as C64;

        let blk =
            |r: i32, v: f64| HoppingBlock::from_col_major([0, 0, r], 1, 1, &[(v, 0.0)]).unwrap();
        let lead =
            RealSpaceHamiltonian::new(1, vec![blk(-1, -1.0), blk(0, 0.0), blk(1, -1.0)], "Ha");
        let mesh = TransverseMesh::gamma_only();
        let settings = SolverSettings::default();

        // 1. Direct transmission_at vs transmission_at_without_open_channels parity.
        let pl = build_principal_layer(
            &lead,
            TransportAxis::A2,
            [0.0, 0.0],
            PackingPolicy::default(),
            settings.hermiticity_tol,
        )
        .unwrap();
        let bulk_sys = pl.pristine_bulk_system();
        for &e in &[-1.2_f64, -0.5, 0.25, 0.9, 2.5] {
            let pt_full = two_terminal::transmission_at(&bulk_sys, e, &settings).unwrap();
            let pt_no_qz =
                two_terminal::transmission_at_without_open_channels(&bulk_sys, e, &settings)
                    .unwrap();
            assert!(pt_full.open_channels_left.is_some());
            assert!(pt_full.open_channels_right.is_some());
            assert!(pt_no_qz.open_channels_left.is_none());
            assert!(pt_no_qz.open_channels_right.is_none());
            assert_eq!(
                pt_no_qz.transmission, pt_full.transmission,
                "T(E) mismatch at E={e}: no_qz={} full={}",
                pt_no_qz.transmission, pt_full.transmission
            );
        }

        // 2. Call site 1: eval_aligned_device_transmission matches two_terminal::transmission_at.
        let mut sc = build_pristine_supercell(
            &lead,
            TransportAxis::A2,
            5,
            WrapAroundPolicy::ZeroAllInterSupercell,
            0.15,
            DEFAULT_HERMITICITY_TOL,
        )
        .unwrap();
        sc.blocks
            .iter_mut()
            .find(|b| b.r == [0, 0, 0])
            .unwrap()
            .matrix[(2, 2)] += C64::new(1.5, 0.0);
        let spec = DeviceJunctionSpec {
            left_lead: &lead,
            right_lead: &lead,
            device_supercell: &sc,
            axis: TransportAxis::A2,
            mapping: DeviceMapping::contiguous(1, 1, 5).unwrap(),
            wrap_policy: WrapAroundPolicy::ZeroAllInterSupercell,
            left_packing: PackingPolicy::default(),
            right_packing: PackingPolicy::default(),
            left_gauge: LeadGauge::Identity,
            right_gauge: LeadGauge::Identity,
            alignment: AlignmentMode::AutoScalar {
                require_symmetric_shift: Some(1e-12),
            },
            tolerances: InterfaceTolerances::exact(),
            energy_frame: EnergyFrame::LeftLead,
        };
        let (report, aligned) = assemble_verified_junction(&spec, &mesh).unwrap();
        for &e in &[-1.1_f64, -0.3, 0.4, 1.3] {
            let t_helper = eval_aligned_device_transmission(
                &aligned,
                &mesh,
                spec.energy_frame,
                report.delta_e_left,
                e,
                &settings,
            )
            .unwrap();
            let t_full = two_terminal::transmission_at(
                &aligned[0].system,
                e + report.delta_e_left,
                &settings,
            )
            .unwrap()
            .transmission;
            assert_eq!(
                t_helper, t_full,
                "device helper T(E) mismatch at E={e}: helper={t_helper} full={t_full}"
            );
        }

        // 3. Call site 2: bulk_landauer_iv matches landauer_iv_point using full transmission_at.
        let cfg = LandauerIvConfig::symmetric(0.1, 0.05);
        let bulk_res = bulk_landauer_iv(
            &lead,
            TransportAxis::A2,
            &mesh,
            PackingPolicy::default(),
            &[0.4],
            &cfg,
            &settings,
        )
        .unwrap();
        let ref_pt = landauer_iv_point(
            |e| -> Result<f64, GreensError> {
                let pt = two_terminal::transmission_at(&bulk_sys, e, &settings)?;
                Ok(pt.transmission)
            },
            0.4,
            &cfg,
        )
        .unwrap();
        assert!(
            (bulk_res.points[0].energy_integral - ref_pt.energy_integral).abs() <= 1e-15,
            "bulk_landauer_iv energy_integral mismatch: {} vs {}",
            bulk_res.points[0].energy_integral,
            ref_pt.energy_integral
        );
        assert!(
            (bulk_res.points[0].current_au - ref_pt.current_au).abs() <= 1e-15,
            "bulk_landauer_iv current_au mismatch: {} vs {}",
            bulk_res.points[0].current_au,
            ref_pt.current_au
        );
        assert!(
            (bulk_res.points[0].conductance_au - ref_pt.conductance_au).abs() <= 1e-15,
            "bulk_landauer_iv conductance_au mismatch: {} vs {}",
            bulk_res.points[0].conductance_au,
            ref_pt.conductance_au
        );
    }
}
