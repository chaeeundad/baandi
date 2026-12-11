//! Stage 4B-1: Collinear spin-resolved (`up`, `down`) two-terminal transport,
//! spin polarization, and magnetic tunnel junction (MTJ) TMR (issue #222,
//! `docs/research/negf-phase4ab-design.md`, ADR 0017 & ADR 0072).
//!
//! # Scientific Honesty Boundary
//! Every calculation in this module carries [`COLLINEAR_SPIN_MODEL_TAG`] =
//! `"collinear_spin_no_soc_no_spin_flip"`:
//! - Two independent collinear spin channels (`up`, `down`) evaluated with
//!   strict single-spin degeneracy `g_s = 1` per channel (never double-counting
//!   spin!).
//! - Fixed-Hamiltonian per-channel Landauer–Büttiker finite-bias I–V
//!   (`fixed_h_landauer_non_self_consistent`).
//! - **NOT** non-collinear / spin-orbit-coupled 2-spinor transport or
//!   spin-flip scattering (explicitly deferred to Stage 4B-2 per
//!   `docs/research/negf-phase4-roadmap.md`).
//! - **NOT** self-consistent magnetic SCF or spin-transfer torque.
//! - Pure numerical core (ADR 0017): zero file I/O, zero `serde`, zero logging.

use crate::device_junction::{
    DeviceJunctionError, DeviceJunctionSpec, DeviceTransmissionResult, device_transmission,
};
use crate::greens::GreensError;
use crate::landauer_iv::{
    LandauerIvConfig, LandauerIvError, LandauerIvPoint, LinearConductancePoint, bulk_landauer_iv,
    device_landauer_iv, landauer_iv_curve, linear_response_conductance,
};
use crate::nonortho::{self, NonOrthoError, NonOrthoSolverSettings, NonOrthoSystem};
use crate::principal_layer::{
    BulkTransmissionResult, PackingPolicy, PrincipalLayerError, RealSpaceHamiltonian,
    TransportAxis, TransverseMesh, bulk_transmission,
};
use crate::two_terminal::{self, SolverSettings, TwoTerminalSystem};
use std::f64::consts::PI;

/// Mandatory model provenance tag for Stage 4B-1 collinear spin transport.
pub const COLLINEAR_SPIN_MODEL_TAG: &str = "collinear_spin_no_soc_no_spin_flip";

/// Default denominator floor `tau_pol` below which polarization returns `None`.
pub const DEFAULT_POLARIZATION_TOL: f64 = 1e-15;

/// Default denominator floor `tau_tmr` for fail-closed TMR division.
pub const DEFAULT_TMR_TOL: f64 = 1e-15;

/// Generic paired container for collinear spin-up and spin-down inputs or outputs.
#[derive(Clone, Debug, PartialEq)]
pub struct SpinResolved<T> {
    pub up: T,
    pub down: T,
}

impl<T> SpinResolved<T> {
    /// Construct a paired `(up, down)` spin-resolved value.
    pub fn new(up: T, down: T) -> Self {
        Self { up, down }
    }

    /// Borrow both spin channels as `SpinResolved<&T>`.
    pub fn as_ref(&self) -> SpinResolved<&T> {
        SpinResolved {
            up: &self.up,
            down: &self.down,
        }
    }

    /// Map a pure function over both spin channels.
    pub fn map<U, F: FnMut(T) -> U>(self, mut f: F) -> SpinResolved<U> {
        SpinResolved {
            up: f(self.up),
            down: f(self.down),
        }
    }

    /// Map a fallible function over both spin channels.
    pub fn try_map<U, E, F: FnMut(T) -> Result<U, E>>(
        self,
        mut f: F,
    ) -> Result<SpinResolved<U>, E> {
        Ok(SpinResolved {
            up: f(self.up)?,
            down: f(self.down)?,
        })
    }

    /// Swap spin-up and spin-down channels (useful when building an antiparallel
    /// lead from a parallel lead).
    pub fn swap(self) -> Self {
        Self {
            up: self.down,
            down: self.up,
        }
    }
}

impl<T: Clone> SpinResolved<T> {
    /// Construct a non-magnetic paired system with identical `up` and `down` blocks.
    pub fn non_magnetic(value: T) -> Self {
        Self {
            up: value.clone(),
            down: value,
        }
    }
}

/// Typed fail-closed errors for Stage 4B-1 collinear spin transport and TMR.
#[derive(Clone, Debug, PartialEq)]
pub enum CollinearSpinError {
    /// Spin-resolved Landauer I–V APIs require `config.spin_degeneracy == 1`
    /// per channel to prevent silent spin double-counting.
    InvalidSpinDegeneracy {
        found: u8,
    },
    /// Negative or non-finite tolerance.
    InvalidTolerance {
        what: &'static str,
        value: f64,
    },
    /// Non-finite observable encountered while computing polarization or TMR.
    NonFinite {
        what: &'static str,
        value: f64,
    },
    /// Zero or near-zero denominator in `compute_tmr`.
    ZeroDenominator {
        what: &'static str,
        denominator: f64,
        tolerance: f64,
    },
    /// Parallel and antiparallel curves have different bias grid lengths.
    BiasGridMismatch {
        parallel_len: usize,
        antiparallel_len: usize,
    },
    /// Parallel and antiparallel bias values disagree at `index`.
    BiasPointMismatch {
        index: usize,
        parallel_bias: f64,
        antiparallel_bias: f64,
    },
    /// Empty energy grid.
    EmptyEnergyGrid,
    Greens(GreensError),
    PrincipalLayer(PrincipalLayerError),
    DeviceJunction(DeviceJunctionError),
    LandauerIv(LandauerIvError),
    NonOrtho(NonOrthoError),
}

impl std::fmt::Display for CollinearSpinError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for CollinearSpinError {}

impl From<GreensError> for CollinearSpinError {
    fn from(value: GreensError) -> Self {
        Self::Greens(value)
    }
}

impl From<PrincipalLayerError> for CollinearSpinError {
    fn from(value: PrincipalLayerError) -> Self {
        Self::PrincipalLayer(value)
    }
}

impl From<DeviceJunctionError> for CollinearSpinError {
    fn from(value: DeviceJunctionError) -> Self {
        Self::DeviceJunction(value)
    }
}

impl From<LandauerIvError> for CollinearSpinError {
    fn from(value: LandauerIvError) -> Self {
        Self::LandauerIv(value)
    }
}

impl From<NonOrthoError> for CollinearSpinError {
    fn from(value: NonOrthoError) -> Self {
        Self::NonOrtho(value)
    }
}

/// Construct a symmetric-temperature, symmetric-bias [`LandauerIvConfig`] with
/// strict single-spin degeneracy `spin_degeneracy = 1` for collinear spin APIs.
pub fn single_spin_iv_config(fermi_energy: f64, kt: f64) -> LandauerIvConfig {
    let mut cfg = LandauerIvConfig::symmetric(fermi_energy, kt);
    cfg.spin_degeneracy = 1;
    cfg
}

/// Fail-closed check ensuring a caller-supplied [`LandauerIvConfig`] specifies
/// `spin_degeneracy == 1` (never silently overwriting or double-counting spin).
pub fn validate_single_spin_config(config: &LandauerIvConfig) -> Result<(), CollinearSpinError> {
    if config.spin_degeneracy != 1 {
        return Err(CollinearSpinError::InvalidSpinDegeneracy {
            found: config.spin_degeneracy,
        });
    }
    config.validate()?;
    Ok(())
}

fn validate_nonneg_tol(what: &'static str, tol: f64) -> Result<(), CollinearSpinError> {
    if !tol.is_finite() || tol < 0.0 {
        return Err(CollinearSpinError::InvalidTolerance { what, value: tol });
    }
    Ok(())
}

/// Compute spin polarization `P = (up - down) / (up + down)`, returning `None`
/// when `|up + down| <= tol`.
pub fn spin_polarization(up: f64, down: f64, tol: f64) -> Result<Option<f64>, CollinearSpinError> {
    validate_nonneg_tol("polarization_tol", tol)?;
    if !up.is_finite() {
        return Err(CollinearSpinError::NonFinite {
            what: "up",
            value: up,
        });
    }
    if !down.is_finite() {
        return Err(CollinearSpinError::NonFinite {
            what: "down",
            value: down,
        });
    }
    let sum = up + down;
    if sum.abs() <= tol {
        Ok(None)
    } else {
        Ok(Some((up - down) / sum))
    }
}

/// Optimistic and pessimistic Jullière / MTJ tunnel magnetoresistance ratios.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TmrValues {
    pub parallel: f64,
    pub antiparallel: f64,
    /// `(I_P - I_AP) / I_AP` (or `(G_P - G_AP) / G_AP`).
    pub optimistic: f64,
    /// `(I_P - I_AP) / (I_P + I_AP)` (or `(G_P - G_AP) / (G_P + G_AP)`).
    pub pessimistic: f64,
}

/// Compute optimistic `(P - AP) / AP` and pessimistic `(P - AP) / (P + AP)` TMR.
///
/// Fails closed with [`CollinearSpinError::ZeroDenominator`] if `|AP| <= tol`
/// or `|P + AP| <= tol`.
pub fn compute_tmr(
    parallel: f64,
    antiparallel: f64,
    tol: f64,
) -> Result<TmrValues, CollinearSpinError> {
    validate_nonneg_tol("tmr_tol", tol)?;
    if !parallel.is_finite() {
        return Err(CollinearSpinError::NonFinite {
            what: "parallel",
            value: parallel,
        });
    }
    if !antiparallel.is_finite() {
        return Err(CollinearSpinError::NonFinite {
            what: "antiparallel",
            value: antiparallel,
        });
    }
    if antiparallel.abs() <= tol {
        return Err(CollinearSpinError::ZeroDenominator {
            what: "TMR_opt denominator (antiparallel)",
            denominator: antiparallel,
            tolerance: tol,
        });
    }
    let sum = parallel + antiparallel;
    if sum.abs() <= tol {
        return Err(CollinearSpinError::ZeroDenominator {
            what: "TMR_pess denominator (parallel + antiparallel)",
            denominator: sum,
            tolerance: tol,
        });
    }
    let diff = parallel - antiparallel;
    Ok(TmrValues {
        parallel,
        antiparallel,
        optimistic: diff / antiparallel,
        pessimistic: diff / sum,
    })
}

fn try_compute_tmr_opt(
    parallel: f64,
    antiparallel: f64,
    tol: f64,
) -> Result<Option<TmrValues>, CollinearSpinError> {
    match compute_tmr(parallel, antiparallel, tol) {
        Ok(v) => Ok(Some(v)),
        Err(CollinearSpinError::ZeroDenominator { .. }) => Ok(None),
        Err(e) => Err(e),
    }
}

// ============================================================================
// Spin-resolved zero-bias transmission (Phase 1, Stage 4A, P2a, P2b)
// ============================================================================

/// Collinear spin-resolved transmission at one energy `E`.
#[derive(Clone, Debug, PartialEq)]
pub struct SpinTransmissionPoint {
    /// Always [`COLLINEAR_SPIN_MODEL_TAG`].
    pub model: &'static str,
    pub energy: f64,
    pub t_up: f64,
    pub t_down: f64,
    pub t_total: f64,
    /// `(T_up - T_down) / (T_up + T_down)`, or `None` when `T_up + T_down <= pol_tol`.
    pub polarization: Option<f64>,
}

/// Complete spin-resolved P2a bulk transmission result.
#[derive(Clone, Debug)]
pub struct SpinBulkTransmissionResult {
    pub model: &'static str,
    pub channels: SpinResolved<BulkTransmissionResult>,
    pub points: Vec<SpinTransmissionPoint>,
}

/// Complete spin-resolved P2b device transmission result.
#[derive(Clone, Debug)]
pub struct SpinDeviceTransmissionResult {
    pub model: &'static str,
    pub channels: SpinResolved<DeviceTransmissionResult>,
    pub points: Vec<SpinTransmissionPoint>,
}

fn combine_transmission_points(
    energies: &[f64],
    t_up: &[f64],
    t_down: &[f64],
    pol_tol: f64,
) -> Result<Vec<SpinTransmissionPoint>, CollinearSpinError> {
    validate_nonneg_tol("polarization_tol", pol_tol)?;
    let mut out = Vec::with_capacity(energies.len());
    for ((&energy, &tu), &td) in energies.iter().zip(t_up).zip(t_down) {
        let polarization = spin_polarization(tu, td, pol_tol)?;
        out.push(SpinTransmissionPoint {
            model: COLLINEAR_SPIN_MODEL_TAG,
            energy,
            t_up: tu,
            t_down: td,
            t_total: tu + td,
            polarization,
        });
    }
    Ok(out)
}

/// Evaluate collinear spin-resolved transmission for a Phase 1 [`TwoTerminalSystem`] pair.
pub fn spin_two_terminal_transmission(
    sys: &SpinResolved<TwoTerminalSystem>,
    energies: &[f64],
    settings: &SolverSettings,
    pol_tol: f64,
) -> Result<Vec<SpinTransmissionPoint>, CollinearSpinError> {
    if energies.is_empty() {
        return Err(CollinearSpinError::EmptyEnergyGrid);
    }
    let up_pts = two_terminal::transmission(&sys.up, energies, settings)?;
    let dn_pts = two_terminal::transmission(&sys.down, energies, settings)?;
    let tu: Vec<f64> = up_pts.iter().map(|p| p.transmission).collect();
    let td: Vec<f64> = dn_pts.iter().map(|p| p.transmission).collect();
    combine_transmission_points(energies, &tu, &td, pol_tol)
}

/// Evaluate collinear spin-resolved transmission for a Stage 4A [`NonOrthoSystem`] pair.
pub fn spin_nonortho_transmission(
    sys: &SpinResolved<NonOrthoSystem>,
    energies: &[f64],
    settings: &NonOrthoSolverSettings,
    pol_tol: f64,
) -> Result<Vec<SpinTransmissionPoint>, CollinearSpinError> {
    if energies.is_empty() {
        return Err(CollinearSpinError::EmptyEnergyGrid);
    }
    let up_pts = nonortho::transmission_spectrum(&sys.up, energies, settings)?;
    let dn_pts = nonortho::transmission_spectrum(&sys.down, energies, settings)?;
    let tu: Vec<f64> = up_pts.iter().map(|p| p.transmission).collect();
    let td: Vec<f64> = dn_pts.iter().map(|p| p.transmission).collect();
    combine_transmission_points(energies, &tu, &td, pol_tol)
}

/// Evaluate collinear spin-resolved P2a `k_perp`-averaged bulk transmission.
pub fn spin_bulk_transmission(
    ham: &SpinResolved<RealSpaceHamiltonian>,
    axis: TransportAxis,
    k_mesh: &TransverseMesh,
    energies: &[f64],
    packing: PackingPolicy,
    settings: &SolverSettings,
    pol_tol: f64,
) -> Result<SpinBulkTransmissionResult, CollinearSpinError> {
    let up = bulk_transmission(&ham.up, axis, k_mesh, energies, packing, settings)?;
    let down = bulk_transmission(&ham.down, axis, k_mesh, energies, packing, settings)?;
    let tu: Vec<f64> = up.points.iter().map(|p| p.transmission).collect();
    let td: Vec<f64> = down.points.iter().map(|p| p.transmission).collect();
    let points = combine_transmission_points(energies, &tu, &td, pol_tol)?;
    Ok(SpinBulkTransmissionResult {
        model: COLLINEAR_SPIN_MODEL_TAG,
        channels: SpinResolved::new(up, down),
        points,
    })
}

/// Evaluate collinear spin-resolved P2b verified supercell device transmission.
pub fn spin_device_transmission(
    spec_up: &DeviceJunctionSpec<'_>,
    spec_down: &DeviceJunctionSpec<'_>,
    k_mesh: &TransverseMesh,
    energies: &[f64],
    settings: &SolverSettings,
    pol_tol: f64,
) -> Result<SpinDeviceTransmissionResult, CollinearSpinError> {
    let up = device_transmission(spec_up, k_mesh, energies, settings)?;
    let down = device_transmission(spec_down, k_mesh, energies, settings)?;
    let tu: Vec<f64> = up.points.iter().map(|p| p.transmission).collect();
    let td: Vec<f64> = down.points.iter().map(|p| p.transmission).collect();
    let points = combine_transmission_points(energies, &tu, &td, pol_tol)?;
    Ok(SpinDeviceTransmissionResult {
        model: COLLINEAR_SPIN_MODEL_TAG,
        channels: SpinResolved::new(up, down),
        points,
    })
}

// ============================================================================
// Spin-resolved fixed-H finite-bias Landauer I–V & conductance (P3 + 4A)
// ============================================================================

/// Collinear spin-resolved Landauer–Büttiker current and differential conductance at one bias.
#[derive(Clone, Debug, PartialEq)]
pub struct SpinLandauerIvPoint {
    /// Always [`COLLINEAR_SPIN_MODEL_TAG`].
    pub model: &'static str,
    pub bias: f64,
    pub mu_left: f64,
    pub mu_right: f64,
    pub up: LandauerIvPoint,
    pub down: LandauerIvPoint,
    /// `I_tot = I_up + I_down` in `(e / h) * [energy unit]` (`g_s = 1` per spin).
    pub current_total_e_over_h: f64,
    /// `I_tot / (2 pi)` in atomic units.
    pub current_total_au: f64,
    /// `G_tot = G_up + G_down` in `e^2 / h`.
    pub conductance_total_e2_over_h: f64,
    /// `G_tot / (2 pi)` in atomic units.
    pub conductance_total_au: f64,
    /// `(I_up - I_down) / (I_up + I_down)`, or `None` when `|I_tot| <= pol_tol`.
    pub current_polarization: Option<f64>,
    /// `(G_up - G_down) / (G_up + G_down)`, or `None` when `|G_tot| <= pol_tol`.
    pub conductance_polarization: Option<f64>,
}

/// Collinear spin-resolved zero-bias linear-response conductance `G(T) = (dI/dV)|_{V=0}`.
#[derive(Clone, Debug, PartialEq)]
pub struct SpinLinearConductancePoint {
    /// Always [`COLLINEAR_SPIN_MODEL_TAG`].
    pub model: &'static str,
    pub fermi_energy: f64,
    pub kt: f64,
    pub up: LinearConductancePoint,
    pub down: LinearConductancePoint,
    pub conductance_total_e2_over_h: f64,
    pub conductance_total_au: f64,
    pub polarization: Option<f64>,
}

/// Complete collinear spin-resolved fixed-H finite-bias Landauer I–V curve.
#[derive(Clone, Debug)]
pub struct SpinLandauerIvResult {
    pub model: &'static str,
    pub linear_conductance: Option<SpinLinearConductancePoint>,
    pub points: Vec<SpinLandauerIvPoint>,
}

fn combine_linear_conductance(
    up: Option<LinearConductancePoint>,
    down: Option<LinearConductancePoint>,
    pol_tol: f64,
) -> Result<Option<SpinLinearConductancePoint>, CollinearSpinError> {
    match (up, down) {
        (Some(u), Some(d)) => {
            let g_tot = u.conductance_e2_over_h + d.conductance_e2_over_h;
            let polarization =
                spin_polarization(u.conductance_e2_over_h, d.conductance_e2_over_h, pol_tol)?;
            Ok(Some(SpinLinearConductancePoint {
                model: COLLINEAR_SPIN_MODEL_TAG,
                fermi_energy: u.fermi_energy,
                kt: u.kt,
                up: u,
                down: d,
                conductance_total_e2_over_h: g_tot,
                conductance_total_au: g_tot / (2.0 * PI),
                polarization,
            }))
        }
        _ => Ok(None),
    }
}

fn combine_iv_points(
    up_pts: Vec<LandauerIvPoint>,
    down_pts: Vec<LandauerIvPoint>,
    pol_tol: f64,
) -> Result<Vec<SpinLandauerIvPoint>, CollinearSpinError> {
    validate_nonneg_tol("polarization_tol", pol_tol)?;
    let mut out = Vec::with_capacity(up_pts.len());
    for (u, d) in up_pts.into_iter().zip(down_pts) {
        let i_tot = u.current_e_over_h + d.current_e_over_h;
        let g_tot = u.conductance_e2_over_h + d.conductance_e2_over_h;
        let current_polarization =
            spin_polarization(u.current_e_over_h, d.current_e_over_h, pol_tol)?;
        let conductance_polarization =
            spin_polarization(u.conductance_e2_over_h, d.conductance_e2_over_h, pol_tol)?;
        out.push(SpinLandauerIvPoint {
            model: COLLINEAR_SPIN_MODEL_TAG,
            bias: u.bias,
            mu_left: u.mu_left,
            mu_right: u.mu_right,
            up: u,
            down: d,
            current_total_e_over_h: i_tot,
            current_total_au: i_tot / (2.0 * PI),
            conductance_total_e2_over_h: g_tot,
            conductance_total_au: g_tot / (2.0 * PI),
            current_polarization,
            conductance_polarization,
        });
    }
    Ok(out)
}

/// Evaluate collinear spin-resolved fixed-H Landauer I–V from arbitrary spin-up
/// and spin-down transmission callbacks, enforcing `config.spin_degeneracy == 1`.
pub fn spin_landauer_iv_from_fn<Fu, Fd, Eu, Ed>(
    mut t_up: Fu,
    mut t_down: Fd,
    biases: &[f64],
    config: &LandauerIvConfig,
    pol_tol: f64,
) -> Result<SpinLandauerIvResult, CollinearSpinError>
where
    Fu: FnMut(f64) -> Result<f64, Eu>,
    Fd: FnMut(f64) -> Result<f64, Ed>,
    Eu: std::fmt::Display,
    Ed: std::fmt::Display,
{
    validate_single_spin_config(config)?;
    validate_nonneg_tol("polarization_tol", pol_tol)?;
    let up_pts = landauer_iv_curve(&mut t_up, biases, config)?;
    let down_pts = landauer_iv_curve(&mut t_down, biases, config)?;
    let lin_up = if config.kt_left == config.kt_right {
        Some(linear_response_conductance(&mut t_up, config)?)
    } else {
        None
    };
    let lin_dn = if config.kt_left == config.kt_right {
        Some(linear_response_conductance(&mut t_down, config)?)
    } else {
        None
    };
    Ok(SpinLandauerIvResult {
        model: COLLINEAR_SPIN_MODEL_TAG,
        linear_conductance: combine_linear_conductance(lin_up, lin_dn, pol_tol)?,
        points: combine_iv_points(up_pts, down_pts, pol_tol)?,
    })
}

/// Collinear spin-resolved fixed-H Landauer I–V for a Phase 1 [`TwoTerminalSystem`] pair.
pub fn spin_two_terminal_iv(
    sys: &SpinResolved<TwoTerminalSystem>,
    biases: &[f64],
    config: &LandauerIvConfig,
    settings: &SolverSettings,
    pol_tol: f64,
) -> Result<SpinLandauerIvResult, CollinearSpinError> {
    validate_single_spin_config(config)?;
    two_terminal::validate(&sys.up, settings)?;
    two_terminal::validate(&sys.down, settings)?;
    spin_landauer_iv_from_fn(
        |e| two_terminal::transmission_at(&sys.up, e, settings).map(|p| p.transmission),
        |e| two_terminal::transmission_at(&sys.down, e, settings).map(|p| p.transmission),
        biases,
        config,
        pol_tol,
    )
}

/// Collinear spin-resolved fixed-H Landauer I–V for a Stage 4A [`NonOrthoSystem`] pair.
pub fn spin_nonortho_iv(
    sys: &SpinResolved<NonOrthoSystem>,
    biases: &[f64],
    config: &LandauerIvConfig,
    settings: &NonOrthoSolverSettings,
    pol_tol: f64,
) -> Result<SpinLandauerIvResult, CollinearSpinError> {
    validate_single_spin_config(config)?;
    sys.up.validate(settings)?;
    sys.down.validate(settings)?;
    spin_landauer_iv_from_fn(
        |e| nonortho::transmission_at(&sys.up, e, settings).map(|p| p.transmission),
        |e| nonortho::transmission_at(&sys.down, e, settings).map(|p| p.transmission),
        biases,
        config,
        pol_tol,
    )
}

/// Collinear spin-resolved fixed-H Landauer I–V for a P2a bulk [`RealSpaceHamiltonian`] pair.
#[allow(clippy::too_many_arguments)]
pub fn spin_bulk_iv(
    ham: &SpinResolved<RealSpaceHamiltonian>,
    axis: TransportAxis,
    k_mesh: &TransverseMesh,
    packing: PackingPolicy,
    biases: &[f64],
    config: &LandauerIvConfig,
    settings: &SolverSettings,
    pol_tol: f64,
) -> Result<SpinLandauerIvResult, CollinearSpinError> {
    validate_single_spin_config(config)?;
    validate_nonneg_tol("polarization_tol", pol_tol)?;
    let up = bulk_landauer_iv(&ham.up, axis, k_mesh, packing, biases, config, settings)?;
    let down = bulk_landauer_iv(&ham.down, axis, k_mesh, packing, biases, config, settings)?;
    Ok(SpinLandauerIvResult {
        model: COLLINEAR_SPIN_MODEL_TAG,
        linear_conductance: combine_linear_conductance(
            up.linear_conductance,
            down.linear_conductance,
            pol_tol,
        )?,
        points: combine_iv_points(up.points, down.points, pol_tol)?,
    })
}

/// Collinear spin-resolved fixed-H Landauer I–V for a P2b verified supercell device pair.
pub fn spin_device_iv(
    spec_up: &DeviceJunctionSpec<'_>,
    spec_down: &DeviceJunctionSpec<'_>,
    k_mesh: &TransverseMesh,
    biases: &[f64],
    config: &LandauerIvConfig,
    settings: &SolverSettings,
    pol_tol: f64,
) -> Result<SpinLandauerIvResult, CollinearSpinError> {
    validate_single_spin_config(config)?;
    validate_nonneg_tol("polarization_tol", pol_tol)?;
    let up = device_landauer_iv(spec_up, k_mesh, biases, config, settings)?;
    let down = device_landauer_iv(spec_down, k_mesh, biases, config, settings)?;
    Ok(SpinLandauerIvResult {
        model: COLLINEAR_SPIN_MODEL_TAG,
        linear_conductance: combine_linear_conductance(
            up.linear_conductance,
            down.linear_conductance,
            pol_tol,
        )?,
        points: combine_iv_points(up.points, down.points, pol_tol)?,
    })
}

// ============================================================================
// Magnetic Tunnel Junction (MTJ) Parallel vs Antiparallel TMR
// ============================================================================

/// Bias-resolved MTJ TMR point pairing Parallel (`P`) and Antiparallel (`AP`) curves.
#[derive(Clone, Debug, PartialEq)]
pub struct MtjTmrPoint {
    pub bias: f64,
    pub i_parallel: f64,
    pub i_antiparallel: f64,
    pub g_parallel: f64,
    pub g_antiparallel: f64,
    /// Current TMR at this bias (`None` when `|I_AP| <= tmr_tol` or `|I_P + I_AP| <= tmr_tol`,
    /// e.g. at `V = 0`).
    pub current_tmr: Option<TmrValues>,
    /// Differential-conductance TMR at this bias.
    pub conductance_tmr: Option<TmrValues>,
}

/// Complete Parallel vs Antiparallel MTJ TMR comparison.
#[derive(Clone, Debug)]
pub struct MtjTmrResult {
    /// Always [`COLLINEAR_SPIN_MODEL_TAG`].
    pub model: &'static str,
    pub parallel: SpinLandauerIvResult,
    pub antiparallel: SpinLandauerIvResult,
    /// Zero-bias linear-response conductance TMR from `(G_P(T), G_AP(T))`.
    pub linear_conductance_tmr: Option<TmrValues>,
    pub points: Vec<MtjTmrPoint>,
}

/// Pair already-evaluated Parallel (`P`) and Antiparallel (`AP`) spin-resolved
/// Landauer I–V curves into an [`MtjTmrResult`].
pub fn mtj_tmr_from_iv(
    parallel: SpinLandauerIvResult,
    antiparallel: SpinLandauerIvResult,
    tmr_tol: f64,
) -> Result<MtjTmrResult, CollinearSpinError> {
    validate_nonneg_tol("tmr_tol", tmr_tol)?;
    if parallel.points.len() != antiparallel.points.len() {
        return Err(CollinearSpinError::BiasGridMismatch {
            parallel_len: parallel.points.len(),
            antiparallel_len: antiparallel.points.len(),
        });
    }
    let linear_conductance_tmr = match (
        &parallel.linear_conductance,
        &antiparallel.linear_conductance,
    ) {
        (Some(gp), Some(gap)) => try_compute_tmr_opt(
            gp.conductance_total_e2_over_h,
            gap.conductance_total_e2_over_h,
            tmr_tol,
        )?,
        _ => None,
    };
    let mut points = Vec::with_capacity(parallel.points.len());
    for (idx, (p, ap)) in parallel
        .points
        .iter()
        .zip(antiparallel.points.iter())
        .enumerate()
    {
        if (p.bias - ap.bias).abs() > 1e-15 * p.bias.abs().max(ap.bias.abs()).max(1.0) {
            return Err(CollinearSpinError::BiasPointMismatch {
                index: idx,
                parallel_bias: p.bias,
                antiparallel_bias: ap.bias,
            });
        }
        let current_tmr =
            try_compute_tmr_opt(p.current_total_e_over_h, ap.current_total_e_over_h, tmr_tol)?;
        let conductance_tmr = try_compute_tmr_opt(
            p.conductance_total_e2_over_h,
            ap.conductance_total_e2_over_h,
            tmr_tol,
        )?;
        points.push(MtjTmrPoint {
            bias: p.bias,
            i_parallel: p.current_total_e_over_h,
            i_antiparallel: ap.current_total_e_over_h,
            g_parallel: p.conductance_total_e2_over_h,
            g_antiparallel: ap.conductance_total_e2_over_h,
            current_tmr,
            conductance_tmr,
        });
    }
    Ok(MtjTmrResult {
        model: COLLINEAR_SPIN_MODEL_TAG,
        parallel,
        antiparallel,
        linear_conductance_tmr,
        points,
    })
}

/// Evaluate Parallel vs Antiparallel MTJ finite-bias I–V and TMR for a pair of
/// Phase 1 [`TwoTerminalSystem`] configurations.
pub fn mtj_landauer_tmr(
    parallel: &SpinResolved<TwoTerminalSystem>,
    antiparallel: &SpinResolved<TwoTerminalSystem>,
    biases: &[f64],
    config: &LandauerIvConfig,
    settings: &SolverSettings,
    pol_tol: f64,
    tmr_tol: f64,
) -> Result<MtjTmrResult, CollinearSpinError> {
    let p_res = spin_two_terminal_iv(parallel, biases, config, settings, pol_tol)?;
    let ap_res = spin_two_terminal_iv(antiparallel, biases, config, settings, pol_tol)?;
    mtj_tmr_from_iv(p_res, ap_res, tmr_tol)
}

/// Evaluate Parallel vs Antiparallel MTJ finite-bias I–V and TMR for a pair of
/// Stage 4A [`NonOrthoSystem`] configurations (non-orthogonal ferromagnetic MTJ).
pub fn mtj_nonortho_tmr(
    parallel: &SpinResolved<NonOrthoSystem>,
    antiparallel: &SpinResolved<NonOrthoSystem>,
    biases: &[f64],
    config: &LandauerIvConfig,
    settings: &NonOrthoSolverSettings,
    pol_tol: f64,
    tmr_tol: f64,
) -> Result<MtjTmrResult, CollinearSpinError> {
    let p_res = spin_nonortho_iv(parallel, biases, config, settings, pol_tol)?;
    let ap_res = spin_nonortho_iv(antiparallel, biases, config, settings, pol_tol)?;
    mtj_tmr_from_iv(p_res, ap_res, tmr_tol)
}
