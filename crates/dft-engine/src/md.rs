//! Native fixed-cell Born-Oppenheimer molecular dynamics (microcanonical NVE and
//! canonical NVT via Bussi-Donadio-Parrinello CSVR thermostat).
//!
//! All internal numerical integration is strictly in Hartree atomic units
//! (`Bohr`, `Hartree`, `m_e = 1`, `hbar = 1`, `t_au = hbar / E_h`).
//! This module is pure numerical Rust with no file I/O, logging, or `unsafe`.
//!
//! Integrators:
//! - **NVE:** symplectic, time-reversible Velocity Verlet (`BAB`):
//!   1. `v(t + dt/2) = v(t) + (dt / 2) * F(t) / m`
//!   2. `r_unwrapped(t + dt) = r_unwrapped(t) + dt * v(t + dt/2)`
//!      with wrapped fractional coordinates in `[0, 1)` passed to [`ForceEvaluator`]
//!   3. `F(t + dt) = evaluator.evaluate(cell, next_atoms, seed)`
//!      (transactional: on `Err`, `MdState` and `IonicSeed` remain bit-identical to step `t`)
//!   4. `v(t + dt) = v(t + dt/2) + (dt / 2) * F(t + dt) / m`
//! - **NVT CSVR:** symmetric `OBABO` operator splitting combining Bussi-Donadio-Parrinello
//!   (2007, J. Chem. Phys. 126, 014101) stochastic velocity rescaling half-steps (`dt / 2`)
//!   around Velocity Verlet (`dt`), tracking cumulative thermostat heat `Q_thermostat` and
//!   the Bussi effective conserved quantity `H_tilde = E_tot - Q_thermostat`.

use crate::{
    ionic::{ForceEvaluator, resolve_atomic_masses_amu},
    model::{ScfError, SpeciesPotential},
    refscf::delivered::IonicSeed,
};
use dft_geometry::{Atom, Cell};
use dft_units::dynamics::{
    KB_HA_PER_K, amu_to_me, ang_per_fs_to_bohr_per_au, au_to_fs, fs_to_au, kelvin_to_ha,
};
use std::collections::BTreeMap;
use std::f64::consts::TAU;
use std::fmt::Write as _;

/// Schema version for [`MdRestart`] snapshots.
pub const MD_RESTART_VERSION: u32 = 1;

/// Supported thermodynamic ensembles for native fixed-cell BOMD.
///
/// Supports microcanonical (`Nve`) and fixed-cell canonical Bussi-Donadio-Parrinello
/// CSVR (`NvtCsvr`) dynamics; variable-cell NPT / barostats and unknown variants fail closed.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum MdEnsemble {
    #[default]
    Nve,
    /// Fixed-cell canonical (`NVT`) Bussi-Donadio-Parrinello CSVR thermostat
    /// with symmetric OBABO operator splitting.
    NvtCsvr {
        temperature_k: f64,
        tau_fs: f64,
        seed: u64,
    },
}

impl MdEnsemble {
    /// Parse a parameter-free ensemble name strictly, failing closed on parameterized
    /// or unsupported variants (`nvt_csvr` requires explicit bath parameters; `npt` is unsupported).
    pub fn parse(label: &str) -> Result<Self, ScfError> {
        match label.trim().to_ascii_lowercase().as_str() {
            "nve" => Ok(Self::Nve),
            "nvt_csvr" => Err(ScfError::InvalidInput(
                "md: ensemble \"nvt_csvr\" requires thermostat_temperature_k and thermostat_tau_fs",
            )),
            _ => Err(ScfError::InvalidInput(
                "md: unsupported ensemble (supported: \"nve\", \"nvt_csvr\"; NPT/barostats are not supported)",
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nve => "nve",
            Self::NvtCsvr { .. } => "nvt_csvr",
        }
    }
}

/// Initial nuclear velocity specification.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum InitialVelocities {
    /// Start from rest (`v_i = [0, 0, 0]`).
    #[default]
    Zero,
    /// Explicit Cartesian velocities in `Bohr / a.u.`, one per atom.
    ExplicitBohrPerAu(Vec<[f64; 3]>),
    /// Explicit Cartesian velocities in `Angstrom / fs`, one per atom.
    ExplicitAngPerFs(Vec<[f64; 3]>),
    /// Deterministic seeded Maxwell-Boltzmann velocities (SplitMix64 + Box-Muller),
    /// rescaled exactly to `temperature_k` over `dof = 3N - 3` (if `remove_com_momentum && N > 1`)
    /// or `3N` otherwise.
    MaxwellBoltzmann {
        temperature_k: f64,
        seed: u64,
        remove_com_momentum: bool,
    },
}

/// Configuration for a fixed-cell Born-Oppenheimer MD simulation.
#[derive(Clone, Debug, PartialEq)]
pub struct MdSettings {
    /// Nuclear time step in femtoseconds (strictly positive and finite).
    pub dt_fs: f64,
    /// Number of Velocity Verlet propagation steps (total frames = `steps + 1`).
    pub steps: usize,
    /// Thermodynamic ensemble (`Nve` in Phase 1A).
    pub ensemble: MdEnsemble,
    /// Initial velocity preparation mode.
    pub initial_velocities: InitialVelocities,
    /// Remove net center-of-mass linear momentum at initialization (for `N > 1`)
    /// and use `dof = 3N - 3` when computing instantaneous kinetic temperature.
    pub remove_com_momentum: bool,
    /// Reuse the previous step's in-memory [`IonicSeed`] to warm-start the next SCF evaluation.
    ///
    /// **Phase 1A nuclear-only restart contract:** `MdRestart` / `restart.json` persists
    /// nuclear state only (`IonicSeed` is not persisted across process restarts). With the
    /// default `warm_start = true`, resuming via [`MdDriver::from_restart`] runs a fresh
    /// (cold) SCF on the first resumed step and then reuses the newly produced electronic seed
    /// on subsequent steps. Bit-exact split-resume continuity is reserved strictly for
    /// qualified `warm_start = false` fixtures (or in-memory
    /// [`MdDriver::from_restart_with_seed`]).
    pub warm_start: bool,
    /// Explicit atomic mass overrides in unified atomic mass units (`u` / amu), keyed by species label.
    pub mass_overrides_amu: BTreeMap<String, f64>,
}

impl Default for MdSettings {
    fn default() -> Self {
        Self {
            dt_fs: 1.0,
            steps: 100,
            ensemble: MdEnsemble::Nve,
            initial_velocities: InitialVelocities::Zero,
            remove_com_momentum: true,
            warm_start: true,
            mass_overrides_amu: BTreeMap::new(),
        }
    }
}

impl MdSettings {
    /// Validate all settings before performing any electronic-structure evaluation.
    pub fn validate(&self, n_atoms: usize) -> Result<(), ScfError> {
        if n_atoms == 0 {
            return Err(ScfError::InvalidInput("md: atom list must not be empty"));
        }
        if !self.dt_fs.is_finite() || self.dt_fs <= 0.0 {
            return Err(ScfError::InvalidInput(
                "md: dt_fs must be finite and strictly positive",
            ));
        }
        let dt_au = fs_to_au(self.dt_fs);
        if !dt_au.is_finite() || dt_au <= 0.0 {
            return Err(ScfError::InvalidInput(
                "md: converted dt_au must be finite and strictly positive",
            ));
        }
        match self.ensemble {
            MdEnsemble::Nve => {}
            MdEnsemble::NvtCsvr {
                temperature_k,
                tau_fs,
                ..
            } => {
                if !temperature_k.is_finite() || temperature_k <= 0.0 {
                    return Err(ScfError::InvalidInput(
                        "md: thermostat temperature_k must be finite and strictly positive",
                    ));
                }
                if !tau_fs.is_finite() || tau_fs <= 0.0 {
                    return Err(ScfError::InvalidInput(
                        "md: thermostat tau_fs must be finite and strictly positive",
                    ));
                }
                let tau_au = fs_to_au(tau_fs);
                if !tau_au.is_finite() || tau_au <= 0.0 {
                    return Err(ScfError::InvalidInput(
                        "md: converted thermostat tau_au must be finite and strictly positive",
                    ));
                }
                let dt_half_au = 0.5 * dt_au;
                let ratio = -dt_half_au / tau_au;
                let c = ratio.exp();
                let one_minus_c = -ratio.exp_m1();
                if !c.is_finite()
                    || !(0.0..1.0).contains(&c)
                    || !one_minus_c.is_finite()
                    || one_minus_c <= 0.0
                {
                    return Err(ScfError::InvalidInput(
                        "md: thermostat tau_fs is too large relative to dt_fs (half-step decay factor exp(-dt/(2*tau)) rounds to 1.0 in f64); use a smaller thermostat_tau_fs or ensemble = \"nve\"",
                    ));
                }
            }
        }
        match &self.initial_velocities {
            InitialVelocities::Zero => {}
            InitialVelocities::ExplicitBohrPerAu(v) | InitialVelocities::ExplicitAngPerFs(v) => {
                if v.len() != n_atoms {
                    return Err(ScfError::InvalidInput(
                        "md: explicit velocity count must match atom count",
                    ));
                }
                if v.iter().flatten().any(|x| !x.is_finite()) {
                    return Err(ScfError::NonFinite);
                }
            }
            InitialVelocities::MaxwellBoltzmann { temperature_k, .. } => {
                if !temperature_k.is_finite() || *temperature_k < 0.0 {
                    return Err(ScfError::InvalidInput(
                        "md: Maxwell-Boltzmann temperature_k must be finite and >= 0",
                    ));
                }
            }
        }
        for (species, &mass) in &self.mass_overrides_amu {
            if species.trim().is_empty() {
                return Err(ScfError::InvalidInput(
                    "md: mass_overrides_amu species label must be non-empty",
                ));
            }
            if !mass.is_finite() || mass <= 0.0 {
                return Err(ScfError::InvalidInput(
                    "md: mass_overrides_amu values must be finite and strictly positive",
                ));
            }
        }
        Ok(())
    }

    /// Whether COM momentum removal is active for initialization and temperature DOF counting.
    pub fn effective_remove_com_momentum(&self) -> bool {
        match self.initial_velocities {
            InitialVelocities::MaxwellBoltzmann {
                remove_com_momentum,
                ..
            } => self.remove_com_momentum || remove_com_momentum,
            _ => self.remove_com_momentum,
        }
    }
}

/// Complete instantaneous state of the MD integrator at a single step.
#[derive(Clone, Debug, PartialEq)]
pub struct MdState {
    pub step: usize,
    pub time_au: f64,
    pub unwrapped_positions_bohr: Vec<[f64; 3]>,
    pub fractional_positions: Vec<[f64; 3]>,
    pub velocities_bohr_per_au: Vec<[f64; 3]>,
    pub forces_ha_bohr: Vec<[f64; 3]>,
    pub masses_amu: Vec<f64>,
    pub potential_energy_ha: f64,
    pub kinetic_energy_ha: f64,
    pub total_energy_ha: f64,
    pub thermostat_heat_ha: f64,
    pub conserved_quantity_ha: f64,
    pub thermostat_rng_state: Option<u64>,
    pub temperature_k: f64,
    pub com_momentum_au: [f64; 3],
    pub scf_iterations: usize,
    pub verified: bool,
    pub verification_coulomb_error_ha: Option<f64>,
}

/// Per-step trajectory record emitted by [`MdDriver`].
#[derive(Clone, Debug, PartialEq)]
pub struct MdFrame {
    pub step: usize,
    pub time_au: f64,
    pub time_fs: f64,
    pub unwrapped_positions_bohr: Vec<[f64; 3]>,
    pub fractional_positions: Vec<[f64; 3]>,
    pub velocities_bohr_per_au: Vec<[f64; 3]>,
    pub forces_ha_bohr: Vec<[f64; 3]>,
    pub potential_energy_ha: f64,
    pub kinetic_energy_ha: f64,
    pub total_energy_ha: f64,
    pub energy_drift_ha: f64,
    pub thermostat_heat_ha: f64,
    pub conserved_quantity_ha: f64,
    pub temperature_k: f64,
    pub com_momentum_au: [f64; 3],
    pub scf_iterations: usize,
    pub verified: bool,
    pub verification_coulomb_error_ha: Option<f64>,
}

/// Identity-checked nuclear-only restart snapshot of a fixed-cell NVE trajectory.
///
/// **Phase 1A nuclear-only restart contract:** `MdRestart` / `restart.json` persists nuclear
/// state only (`IonicSeed` is not persisted across process restarts). With the default
/// `warm_start = true`, resuming via [`MdDriver::from_restart`] starts the first resumed step
/// with a fresh (cold) SCF and then reuses the electronic seed on subsequent steps. Bit-exact
/// split-resume continuity is reserved strictly for qualified `warm_start = false` fixtures
/// (or in-memory [`MdDriver::from_restart_with_seed`]).
#[derive(Clone, Debug, PartialEq)]
pub struct MdRestart {
    pub version: u32,
    pub identity_sha256: String,
    pub dt_au: f64,
    pub state: MdState,
    pub initial_total_energy_ha: f64,
    pub frames_completed: usize,
}

/// Summary statistics over a recorded MD trajectory.
#[derive(Clone, Debug, PartialEq)]
pub struct MdSummary {
    pub frames_recorded: usize,
    pub steps_completed: usize,
    pub initial_total_energy_ha: f64,
    pub final_total_energy_ha: f64,
    pub max_abs_energy_drift_ha: f64,
    pub rms_energy_drift_ha: f64,
    pub mean_temperature_k: f64,
    pub max_com_momentum_norm_au: f64,
    pub thermostat_heat_ha: f64,
    pub initial_conserved_quantity_ha: f64,
    pub final_conserved_quantity_ha: f64,
    pub max_abs_conserved_drift_ha: f64,
    pub rms_conserved_drift_ha: f64,
}

impl MdSummary {
    /// Compute trajectory conservation and thermal summary metrics from recorded frames.
    pub fn from_frames(frames: &[MdFrame]) -> Result<Self, ScfError> {
        let Some(first) = frames.first() else {
            return Err(ScfError::InvalidInput(
                "md: cannot summarize empty trajectory",
            ));
        };
        let last = frames.last().expect("non-empty frames");
        let e0 = first.total_energy_ha;
        let h0 = first.conserved_quantity_ha;
        let mut max_abs_drift = 0.0_f64;
        let mut sum_sq_drift = 0.0_f64;
        let mut max_abs_conserved_drift = 0.0_f64;
        let mut sum_sq_conserved_drift = 0.0_f64;
        let mut sum_temp = 0.0_f64;
        let mut max_pcom = 0.0_f64;
        for frame in frames {
            let drift = frame.total_energy_ha - e0;
            max_abs_drift = max_abs_drift.max(drift.abs());
            sum_sq_drift += drift * drift;
            let c_drift = frame.conserved_quantity_ha - h0;
            max_abs_conserved_drift = max_abs_conserved_drift.max(c_drift.abs());
            sum_sq_conserved_drift += c_drift * c_drift;
            sum_temp += frame.temperature_k;
            let p_norm = (frame.com_momentum_au[0].powi(2)
                + frame.com_momentum_au[1].powi(2)
                + frame.com_momentum_au[2].powi(2))
            .sqrt();
            max_pcom = max_pcom.max(p_norm);
        }
        let n = frames.len() as f64;
        Ok(Self {
            frames_recorded: frames.len(),
            steps_completed: last.step,
            initial_total_energy_ha: e0,
            final_total_energy_ha: last.total_energy_ha,
            max_abs_energy_drift_ha: max_abs_drift,
            rms_energy_drift_ha: (sum_sq_drift / n).sqrt(),
            mean_temperature_k: sum_temp / n,
            max_com_momentum_norm_au: max_pcom,
            thermostat_heat_ha: last.thermostat_heat_ha,
            initial_conserved_quantity_ha: h0,
            final_conserved_quantity_ha: last.conserved_quantity_ha,
            max_abs_conserved_drift_ha: max_abs_conserved_drift,
            rms_conserved_drift_ha: (sum_sq_conserved_drift / n).sqrt(),
        })
    }
}

/// Incremental `O(1)` running summary accumulator for bounded-memory streamed MD.
///
/// Updates trajectory conservation and thermal summary metrics frame-by-frame
/// without retaining historical [`MdFrame`] records in memory.
#[derive(Clone, Debug, PartialEq)]
pub struct MdSummaryAccumulator {
    pub count: usize,
    pub initial_total_energy_ha: f64,
    pub final_total_energy_ha: f64,
    pub max_abs_energy_drift_ha: f64,
    pub sum_sq_energy_drift_ha: f64,
    pub sum_temperature_k: f64,
    pub max_com_momentum_norm_au: f64,
    pub thermostat_heat_ha: f64,
    pub initial_conserved_quantity_ha: f64,
    pub final_conserved_quantity_ha: f64,
    pub max_abs_conserved_drift_ha: f64,
    pub sum_sq_conserved_drift_ha: f64,
}

impl MdSummaryAccumulator {
    /// Initialize a running summary accumulator from the initial trajectory frame (step 0).
    pub fn new_from_frame(frame: &MdFrame) -> Self {
        let p_norm = (frame.com_momentum_au[0].powi(2)
            + frame.com_momentum_au[1].powi(2)
            + frame.com_momentum_au[2].powi(2))
        .sqrt();
        Self {
            count: 1,
            initial_total_energy_ha: frame.total_energy_ha,
            final_total_energy_ha: frame.total_energy_ha,
            max_abs_energy_drift_ha: 0.0,
            sum_sq_energy_drift_ha: 0.0,
            sum_temperature_k: frame.temperature_k,
            max_com_momentum_norm_au: p_norm,
            thermostat_heat_ha: frame.thermostat_heat_ha,
            initial_conserved_quantity_ha: frame.conserved_quantity_ha,
            final_conserved_quantity_ha: frame.conserved_quantity_ha,
            max_abs_conserved_drift_ha: 0.0,
            sum_sq_conserved_drift_ha: 0.0,
        }
    }

    /// Fold one accepted subsequent trajectory frame into the running statistics.
    pub fn record(&mut self, frame: &MdFrame) {
        let drift = frame.total_energy_ha - self.initial_total_energy_ha;
        let c_drift = frame.conserved_quantity_ha - self.initial_conserved_quantity_ha;
        self.count = self.count.saturating_add(1);
        self.final_total_energy_ha = frame.total_energy_ha;
        self.max_abs_energy_drift_ha = self.max_abs_energy_drift_ha.max(drift.abs());
        self.sum_sq_energy_drift_ha += drift * drift;
        self.sum_temperature_k += frame.temperature_k;
        let p_norm = (frame.com_momentum_au[0].powi(2)
            + frame.com_momentum_au[1].powi(2)
            + frame.com_momentum_au[2].powi(2))
        .sqrt();
        self.max_com_momentum_norm_au = self.max_com_momentum_norm_au.max(p_norm);
        self.thermostat_heat_ha = frame.thermostat_heat_ha;
        self.final_conserved_quantity_ha = frame.conserved_quantity_ha;
        self.max_abs_conserved_drift_ha = self.max_abs_conserved_drift_ha.max(c_drift.abs());
        self.sum_sq_conserved_drift_ha += c_drift * c_drift;
    }

    /// Validate all numerical and structural invariants of the accumulator (fail closed).
    pub fn validate(&self) -> Result<(), ScfError> {
        if self.count == 0 {
            return Err(ScfError::InvalidInput(
                "md: cannot summarize empty trajectory",
            ));
        }
        if !self.initial_total_energy_ha.is_finite()
            || !self.final_total_energy_ha.is_finite()
            || !self.max_abs_energy_drift_ha.is_finite()
            || !self.sum_sq_energy_drift_ha.is_finite()
            || !self.sum_temperature_k.is_finite()
            || !self.max_com_momentum_norm_au.is_finite()
            || !self.thermostat_heat_ha.is_finite()
            || !self.initial_conserved_quantity_ha.is_finite()
            || !self.final_conserved_quantity_ha.is_finite()
            || !self.max_abs_conserved_drift_ha.is_finite()
            || !self.sum_sq_conserved_drift_ha.is_finite()
        {
            return Err(ScfError::NonFinite);
        }
        if self.max_abs_energy_drift_ha < 0.0
            || self.sum_sq_energy_drift_ha < 0.0
            || self.sum_temperature_k < 0.0
            || self.max_com_momentum_norm_au < 0.0
            || self.max_abs_conserved_drift_ha < 0.0
            || self.sum_sq_conserved_drift_ha < 0.0
        {
            return Err(ScfError::InvalidInput(
                "md: summary accumulator contains negative non-negative metric",
            ));
        }
        let last_drift = (self.final_total_energy_ha - self.initial_total_energy_ha).abs();
        if last_drift > self.max_abs_energy_drift_ha {
            return Err(ScfError::InvalidInput(
                "md: summary accumulator max_abs_energy_drift_ha is smaller than final drift",
            ));
        }
        let last_conserved_drift =
            (self.final_conserved_quantity_ha - self.initial_conserved_quantity_ha).abs();
        if last_conserved_drift > self.max_abs_conserved_drift_ha {
            return Err(ScfError::InvalidInput(
                "md: summary accumulator max_abs_conserved_drift_ha is smaller than final conserved drift",
            ));
        }
        Ok(())
    }

    /// Finalize the current running statistics into an [`MdSummary`].
    pub fn summary(&self) -> Result<MdSummary, ScfError> {
        self.validate()?;
        let n = self.count as f64;
        Ok(MdSummary {
            frames_recorded: self.count,
            steps_completed: self.count - 1,
            initial_total_energy_ha: self.initial_total_energy_ha,
            final_total_energy_ha: self.final_total_energy_ha,
            max_abs_energy_drift_ha: self.max_abs_energy_drift_ha,
            rms_energy_drift_ha: (self.sum_sq_energy_drift_ha / n).sqrt(),
            mean_temperature_k: self.sum_temperature_k / n,
            max_com_momentum_norm_au: self.max_com_momentum_norm_au,
            thermostat_heat_ha: self.thermostat_heat_ha,
            initial_conserved_quantity_ha: self.initial_conserved_quantity_ha,
            final_conserved_quantity_ha: self.final_conserved_quantity_ha,
            max_abs_conserved_drift_ha: self.max_abs_conserved_drift_ha,
            rms_conserved_drift_ha: (self.sum_sq_conserved_drift_ha / n).sqrt(),
        })
    }
}

/// Complete result of a batch [`run_nve`] invocation.
#[derive(Clone, Debug, PartialEq)]
pub struct MdTrajectory {
    pub frames: Vec<MdFrame>,
    pub summary: MdSummary,
    pub final_restart: MdRestart,
}

/// Thermal degrees of freedom: `3N - 3` when center-of-mass linear momentum is
/// removed and `N > 1`, otherwise `3N`.
#[inline]
pub fn degrees_of_freedom(n_atoms: usize, remove_com_momentum: bool) -> usize {
    if remove_com_momentum && n_atoms > 1 {
        3 * n_atoms - 3
    } else {
        3 * n_atoms
    }
}

/// Wrap a fractional coordinate strictly into `[0.0, 1.0)`.
#[inline]
pub fn wrap_fractional_scalar(x: f64) -> f64 {
    let w = x.rem_euclid(1.0);
    // Guard against IEEE-754 rounding where (-eps).rem_euclid(1.0) == 1.0.
    if w >= 1.0 { 0.0 } else { w }
}

/// Wrap a 3D fractional coordinate vector strictly into `[0.0, 1.0)^3`.
#[inline]
pub fn wrap_fractional(frac: [f64; 3]) -> [f64; 3] {
    [
        wrap_fractional_scalar(frac[0]),
        wrap_fractional_scalar(frac[1]),
        wrap_fractional_scalar(frac[2]),
    ]
}

/// Compute total nuclear kinetic energy in Hartree: `K = sum_i 0.5 * m_i * |v_i|^2`.
pub fn kinetic_energy_ha(masses_amu: &[f64], velocities_bohr_per_au: &[[f64; 3]]) -> f64 {
    masses_amu
        .iter()
        .zip(velocities_bohr_per_au.iter())
        .map(|(&m_amu, v)| {
            let m_me = amu_to_me(m_amu);
            0.5 * m_me * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        })
        .sum()
}

/// Compute total center-of-mass momentum in Hartree atomic units (`m_e * Bohr / t_au`).
pub fn com_momentum_au(masses_amu: &[f64], velocities_bohr_per_au: &[[f64; 3]]) -> [f64; 3] {
    let mut p = [0.0_f64; 3];
    for (&m_amu, v) in masses_amu.iter().zip(velocities_bohr_per_au.iter()) {
        let m_me = amu_to_me(m_amu);
        p[0] += m_me * v[0];
        p[1] += m_me * v[1];
        p[2] += m_me * v[2];
    }
    p
}

/// Instantaneous equipartition temperature in Kelvin: `T = 2 K / (dof * k_B)`.
#[inline]
pub fn instantaneous_temperature_k(
    kinetic_ha: f64,
    n_atoms: usize,
    remove_com_momentum: bool,
) -> f64 {
    let dof = degrees_of_freedom(n_atoms, remove_com_momentum);
    if dof == 0 {
        0.0
    } else {
        (2.0 * kinetic_ha) / ((dof as f64) * KB_HA_PER_K)
    }
}

/// Subtract center-of-mass velocity in place so `sum_i m_i v_i = 0` (for `N > 1`).
pub fn remove_com_velocity(masses_amu: &[f64], velocities_bohr_per_au: &mut [[f64; 3]]) {
    if masses_amu.len() <= 1 || masses_amu.len() != velocities_bohr_per_au.len() {
        return;
    }
    let total_mass_me: f64 = masses_amu.iter().map(|&m| amu_to_me(m)).sum();
    if total_mass_me <= 0.0 || !total_mass_me.is_finite() {
        return;
    }
    let p_com = com_momentum_au(masses_amu, velocities_bohr_per_au);
    let v_com = [
        p_com[0] / total_mass_me,
        p_com[1] / total_mass_me,
        p_com[2] / total_mass_me,
    ];
    for v in velocities_bohr_per_au.iter_mut() {
        v[0] -= v_com[0];
        v[1] -= v_com[1];
        v[2] -= v_com[2];
    }
}

/// Domain-separation tags for deriving independent `SplitMix64` initial states
/// from user seeds so Maxwell-Boltzmann velocity initialization and CSVR
/// thermostat trajectories never share a PRNG stream even when `seed` and
/// `thermostat_seed` are both omitted (default `0`) or explicitly equal.
const RNG_DOMAIN_MB_INIT: u64 = 0x4d42_5f49_4e49_5431; // "MB_INIT1"
const RNG_DOMAIN_CSVR_THERMOSTAT: u64 = 0x4353_5652_5f54_4852; // "CSVR_THR"

#[inline]
fn derive_domain_seed(domain: u64, user_seed: u64) -> u64 {
    let mut mixer = SplitMix64::new(user_seed ^ domain);
    mixer.next_u64()
}

/// Deterministic stateless SplitMix64 PRNG with Box-Muller Gaussian and exact chi-squared
/// sampling (zero external dependencies, zero unpersisted Box-Muller spare state).
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn state(&self) -> u64 {
        self.state
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform sample strictly in `(0, 1)` with 53-bit mantissa spacing so `ln(u)` is always finite.
    fn next_uniform_open(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Independent standard normal pair `N(0, 1)` via Box-Muller transform.
    fn next_normal_pair(&mut self) -> (f64, f64) {
        let u1 = self.next_uniform_open();
        let u2 = self.next_uniform_open();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = TAU * u2;
        (r * theta.cos(), r * theta.sin())
    }

    /// Single standard normal `N(0, 1)` with zero unpersisted spare state.
    fn next_normal(&mut self) -> f64 {
        self.next_normal_pair().0
    }

    /// Exact chi-squared sample `chi^2(k) ~ 2 * Gamma(k / 2, 1)` via:
    /// - `k = 0`: `0.0`
    /// - `k = 1`: `Z^2`
    /// - `k = 2`: `-2 ln(U)` (exact exponential distribution)
    /// - `k >= 3`: Marsaglia-Tsang Gamma(`k / 2`, 1) multiplied by `2` (`shape = k / 2 >= 1.5 > 1`).
    fn sample_chi_squared(&mut self, dof: usize) -> f64 {
        match dof {
            0 => 0.0,
            1 => {
                let z = self.next_normal();
                z * z
            }
            2 => {
                let u = self.next_uniform_open();
                -2.0 * u.ln()
            }
            k => {
                let shape = 0.5 * (k as f64);
                let d = shape - (1.0 / 3.0);
                let c = 1.0 / (9.0 * d).sqrt();
                loop {
                    let x = self.next_normal();
                    let v0 = 1.0 + c * x;
                    if v0 <= 0.0 {
                        continue;
                    }
                    let v = v0 * v0 * v0;
                    let u = self.next_uniform_open();
                    let x2 = x * x;
                    if u < 1.0 - 0.0331 * x2 * x2 {
                        return 2.0 * d * v;
                    }
                    if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                        return 2.0 * d * v;
                    }
                }
            }
        }
    }
}

/// Pure Bussi-Donadio-Parrinello (2007, Appendix A) CSVR one-step kinetic-energy
/// rescaling kernel for `k_current > 0`.
///
/// Given current kinetic energy `k_current`, active degrees of freedom `dof >= 1`,
/// decay factor `c in [0, 1)`, `one_minus_c = 1 - c`, thermal energy `k_b_t > 0`, and
/// stateless PRNG `rng`, returns `(alpha, k_new)` where `alpha` follows the exact
/// sum-of-squares form and Bussi sign rule (`alpha = sqrt(a^2 + s * sum_sq).copysign(a)`).
fn csvr_rescale_kernel(
    k_current: f64,
    dof: usize,
    c: f64,
    one_minus_c: f64,
    k_b_t: f64,
    rng: &mut SplitMix64,
) -> Result<(f64, f64), ScfError> {
    if dof == 0 || !k_current.is_finite() || k_current <= 0.0 {
        return Err(ScfError::InvalidInput(
            "md csvr: k_current must be finite and > 0 and dof >= 1",
        ));
    }
    if !c.is_finite() || !(0.0..1.0).contains(&c) || !one_minus_c.is_finite() || one_minus_c <= 0.0
    {
        return Err(ScfError::InvalidInput(
            "md csvr: decay factor c must be in [0, 1)",
        ));
    }
    if !k_b_t.is_finite() || k_b_t <= 0.0 {
        return Err(ScfError::InvalidInput(
            "md csvr: k_b_t must be finite and strictly positive",
        ));
    }
    let r1 = rng.next_normal();
    let sum_sq = rng.sample_chi_squared(dof - 1);
    let s = one_minus_c * 0.5 * k_b_t / k_current;
    if !s.is_finite() || s < 0.0 {
        return Err(ScfError::NonFinite);
    }
    let a = c.sqrt() + s.sqrt() * r1;
    let alpha_sq = a * a + s * sum_sq;
    let alpha = alpha_sq.sqrt().copysign(a);
    let k_new = alpha_sq * k_current;
    if !alpha.is_finite() || !k_new.is_finite() {
        return Err(ScfError::NonFinite);
    }
    Ok((alpha, k_new))
}

/// Deterministic force-free single-step Bussi-Donadio-Parrinello CSVR kinetic-energy
/// transition using the exact production PRNG and `chi^2(dof - 1)` rescaling kernel.
///
/// Advances `*rng_state` in place and returns `(alpha, k_new)`.
pub fn csvr_sample_one_step_kinetic_energy(
    k_current: f64,
    dof: usize,
    c: f64,
    k_b_t: f64,
    rng_state: &mut u64,
) -> Result<(f64, f64), ScfError> {
    let mut rng = SplitMix64::new(*rng_state);
    let res = csvr_rescale_kernel(k_current, dof, c, 1.0 - c, k_b_t, &mut rng)?;
    *rng_state = rng.state();
    Ok(res)
}

/// Apply one Bussi-Donadio-Parrinello (2007, J. Chem. Phys. 126, 014101) CSVR
/// stochastic velocity rescaling half-step (`dt_half_au`), returning the exact
/// kinetic-energy transfer `dQ = K_after - K_before` in Hartree.
fn apply_csvr_half_step(
    masses_amu: &[f64],
    velocities: &mut [[f64; 3]],
    dt_half_au: f64,
    tau_au: f64,
    temperature_k: f64,
    effective_remove_com: bool,
    rng: &mut SplitMix64,
) -> Result<f64, ScfError> {
    let n = masses_amu.len();
    let dof = degrees_of_freedom(n, effective_remove_com);
    if dof == 0 {
        return Ok(0.0);
    }
    let ratio = -dt_half_au / tau_au;
    let c = ratio.exp();
    let one_minus_c = -ratio.exp_m1();
    let k_b_t = kelvin_to_ha(temperature_k);

    let k_before_total = kinetic_energy_ha(masses_amu, velocities);
    if !k_before_total.is_finite() || k_before_total < 0.0 {
        return Err(ScfError::NonFinite);
    }

    // When COM momentum removal is active (N > 1), project velocities strictly into the
    // (3N - 3)-dimensional internal subspace before rescaling so floating-point rounding
    // and periodic FFT grid (egg-box) force residuals never accumulate COM drift or bias
    // internal kinetic energy. Any tiny removed K_com is accounted in `k_after - k_before_total`.
    if effective_remove_com && n > 1 {
        remove_com_velocity(masses_amu, velocities);
    }

    let k_before = kinetic_energy_ha(masses_amu, velocities);
    if !k_before.is_finite() || k_before < 0.0 {
        return Err(ScfError::NonFinite);
    }

    let can_rescale = k_before > 0.0 && (one_minus_c * 0.5 * k_b_t / k_before).is_finite();

    if can_rescale {
        let (alpha, _) = csvr_rescale_kernel(k_before, dof, c, one_minus_c, k_b_t, rng)?;
        for v in velocities.iter_mut() {
            v[0] *= alpha;
            v[1] *= alpha;
            v[2] *= alpha;
        }
    } else {
        // Exact zero-kinetic-energy edge case (e.g., initial_velocities = "zero"):
        // sample a random isotropic direction in the active N_f-dimensional mass-weighted
        // velocity subspace (COM-projected when effective_remove_com && N > 1) with exact
        // target kinetic energy K_new = (1 - c) * 0.5 * k_B T * (r1^2 + sum_sq).
        let r1 = rng.next_normal();
        let sum_sq = rng.sample_chi_squared(dof - 1);
        let k_new = one_minus_c * 0.5 * k_b_t * (r1 * r1 + sum_sq);
        if !k_new.is_finite() || k_new < 0.0 {
            return Err(ScfError::NonFinite);
        }
        if k_new == 0.0 {
            for v in velocities.iter_mut() {
                *v = [0.0, 0.0, 0.0];
            }
        } else {
            loop {
                let mut flat = Vec::with_capacity(3 * n);
                for _ in 0..(3 * n).div_ceil(2) {
                    let (z0, z1) = rng.next_normal_pair();
                    flat.push(z0);
                    if flat.len() < 3 * n {
                        flat.push(z1);
                    }
                }
                for (i, (&m_amu, v)) in masses_amu.iter().zip(velocities.iter_mut()).enumerate() {
                    let inv_sqrt_m = 1.0 / amu_to_me(m_amu).sqrt();
                    v[0] = flat[3 * i] * inv_sqrt_m;
                    v[1] = flat[3 * i + 1] * inv_sqrt_m;
                    v[2] = flat[3 * i + 2] * inv_sqrt_m;
                }
                if effective_remove_com && n > 1 {
                    remove_com_velocity(masses_amu, velocities);
                }
                let k_dir = kinetic_energy_ha(masses_amu, velocities);
                if k_dir.is_finite() && k_dir > 0.0 {
                    let scale = (k_new / k_dir).sqrt();
                    if !scale.is_finite() {
                        return Err(ScfError::NonFinite);
                    }
                    for v in velocities.iter_mut() {
                        v[0] *= scale;
                        v[1] *= scale;
                        v[2] *= scale;
                    }
                    break;
                }
            }
        }
    }

    let k_after = kinetic_energy_ha(masses_amu, velocities);
    if !k_after.is_finite() {
        return Err(ScfError::NonFinite);
    }
    Ok(k_after - k_before_total)
}

/// Sample deterministic Maxwell-Boltzmann nuclear velocities in `Bohr / a.u.`,
/// optionally removing center-of-mass linear momentum (when `N > 1`), and rescaling
/// strictly so the instantaneous kinetic temperature matches `temperature_k` over
/// `dof = degrees_of_freedom(N, remove_com_momentum)`.
pub fn sample_maxwell_boltzmann_velocities(
    masses_amu: &[f64],
    temperature_k: f64,
    seed: u64,
    remove_com_momentum: bool,
) -> Result<Vec<[f64; 3]>, ScfError> {
    if masses_amu.is_empty() {
        return Err(ScfError::InvalidInput("md: atom list must not be empty"));
    }
    if masses_amu.iter().any(|&m| !m.is_finite() || m <= 0.0) {
        return Err(ScfError::InvalidInput(
            "md: atomic masses must be finite and strictly positive",
        ));
    }
    if !temperature_k.is_finite() || temperature_k < 0.0 {
        return Err(ScfError::InvalidInput(
            "md: Maxwell-Boltzmann temperature_k must be finite and >= 0",
        ));
    }
    let n = masses_amu.len();
    if temperature_k == 0.0 {
        return Ok(vec![[0.0; 3]; n]);
    }
    let kbt_ha = kelvin_to_ha(temperature_k);
    let mut rng = SplitMix64::new(derive_domain_seed(RNG_DOMAIN_MB_INIT, seed));
    let mut velocities = vec![[0.0_f64; 3]; n];
    let mut flat = Vec::with_capacity(3 * n);
    for _ in 0..(3 * n).div_ceil(2) {
        let (z0, z1) = rng.next_normal_pair();
        flat.push(z0);
        if flat.len() < 3 * n {
            flat.push(z1);
        }
    }
    for (i, (&m_amu, v)) in masses_amu.iter().zip(velocities.iter_mut()).enumerate() {
        let sigma = (kbt_ha / amu_to_me(m_amu)).sqrt();
        v[0] = sigma * flat[3 * i];
        v[1] = sigma * flat[3 * i + 1];
        v[2] = sigma * flat[3 * i + 2];
    }
    if remove_com_momentum && n > 1 {
        remove_com_velocity(masses_amu, &mut velocities);
    }
    let k_raw = kinetic_energy_ha(masses_amu, &velocities);
    if !k_raw.is_finite() || k_raw <= 0.0 {
        return Err(ScfError::Numerical(
            "md: degenerate zero kinetic energy sample during Maxwell-Boltzmann initialization"
                .to_string(),
        ));
    }
    let dof = degrees_of_freedom(n, remove_com_momentum) as f64;
    let k_target = 0.5 * dof * kbt_ha;
    let scale = (k_target / k_raw).sqrt();
    for v in &mut velocities {
        v[0] *= scale;
        v[1] *= scale;
        v[2] *= scale;
    }
    Ok(velocities)
}

fn prepare_initial_velocities(
    masses_amu: &[f64],
    spec: &InitialVelocities,
    effective_remove_com: bool,
) -> Result<Vec<[f64; 3]>, ScfError> {
    let n = masses_amu.len();
    match spec {
        InitialVelocities::Zero => Ok(vec![[0.0; 3]; n]),
        InitialVelocities::ExplicitBohrPerAu(v) => {
            if v.len() != n {
                return Err(ScfError::InvalidInput(
                    "md: explicit velocity count must match atom count",
                ));
            }
            if v.iter().flatten().any(|x| !x.is_finite()) {
                return Err(ScfError::NonFinite);
            }
            let mut out = v.clone();
            if effective_remove_com && n > 1 {
                remove_com_velocity(masses_amu, &mut out);
            }
            Ok(out)
        }
        InitialVelocities::ExplicitAngPerFs(v) => {
            if v.len() != n {
                return Err(ScfError::InvalidInput(
                    "md: explicit velocity count must match atom count",
                ));
            }
            if v.iter().flatten().any(|x| !x.is_finite()) {
                return Err(ScfError::NonFinite);
            }
            let mut out: Vec<[f64; 3]> = v
                .iter()
                .map(|vel| {
                    [
                        ang_per_fs_to_bohr_per_au(vel[0]),
                        ang_per_fs_to_bohr_per_au(vel[1]),
                        ang_per_fs_to_bohr_per_au(vel[2]),
                    ]
                })
                .collect();
            if effective_remove_com && n > 1 {
                remove_com_velocity(masses_amu, &mut out);
            }
            Ok(out)
        }
        InitialVelocities::MaxwellBoltzmann {
            temperature_k,
            seed,
            ..
        } => sample_maxwell_boltzmann_velocities(
            masses_amu,
            *temperature_k,
            *seed,
            effective_remove_com,
        ),
    }
}

fn validate_state_invariants(state: &MdState, expected_atoms: usize) -> Result<(), ScfError> {
    if expected_atoms == 0 {
        return Err(ScfError::InvalidInput("md: atom list must not be empty"));
    }
    if state.unwrapped_positions_bohr.len() != expected_atoms
        || state.fractional_positions.len() != expected_atoms
        || state.velocities_bohr_per_au.len() != expected_atoms
        || state.forces_ha_bohr.len() != expected_atoms
        || state.masses_amu.len() != expected_atoms
    {
        return Err(ScfError::InvalidInput(
            "md: restart state vector length does not match atom count",
        ));
    }
    if !state.time_au.is_finite()
        || state.time_au < 0.0
        || !state.potential_energy_ha.is_finite()
        || !state.kinetic_energy_ha.is_finite()
        || state.kinetic_energy_ha < 0.0
        || !state.total_energy_ha.is_finite()
        || !state.thermostat_heat_ha.is_finite()
        || !state.conserved_quantity_ha.is_finite()
        || !state.temperature_k.is_finite()
        || state.temperature_k < 0.0
        || state.com_momentum_au.iter().any(|x| !x.is_finite())
        || state
            .verification_coulomb_error_ha
            .is_some_and(|e| !e.is_finite())
        || state
            .unwrapped_positions_bohr
            .iter()
            .flatten()
            .any(|x| !x.is_finite())
        || state
            .fractional_positions
            .iter()
            .flatten()
            .any(|x| !x.is_finite())
        || state
            .velocities_bohr_per_au
            .iter()
            .flatten()
            .any(|x| !x.is_finite())
        || state
            .forces_ha_bohr
            .iter()
            .flatten()
            .any(|x| !x.is_finite())
    {
        return Err(ScfError::NonFinite);
    }
    if state.masses_amu.iter().any(|&m| !m.is_finite() || m <= 0.0) {
        return Err(ScfError::InvalidInput(
            "md: restart state atomic masses must be finite and strictly positive",
        ));
    }
    Ok(())
}

/// Stateful fixed-cell NVE Born-Oppenheimer molecular dynamics driver.
pub struct MdDriver {
    cell: Cell,
    species: Vec<String>,
    settings: MdSettings,
    dt_au: f64,
    identity_sha256: String,
    state: MdState,
    initial_total_energy_ha: f64,
    frames_completed: usize,
    seed: Option<IonicSeed>,
}

impl MdDriver {
    /// Initialize an NVE trajectory at step 0 by resolving masses, preparing initial
    /// velocities, and evaluating the initial Born-Oppenheimer energy and forces.
    pub fn new<E: ForceEvaluator>(
        cell: Cell,
        atoms: &[Atom],
        potentials: &[SpeciesPotential<'_>],
        settings: MdSettings,
        evaluator: &mut E,
        identity_sha256: String,
    ) -> Result<Self, ScfError> {
        settings.validate(atoms.len())?;
        if atoms
            .iter()
            .any(|a| a.fractional_position.iter().any(|x| !x.is_finite()))
        {
            return Err(ScfError::NonFinite);
        }
        let masses_amu =
            resolve_atomic_masses_amu(atoms, potentials, &settings.mass_overrides_amu)?;
        let effective_remove_com = settings.effective_remove_com_momentum();
        let velocities_bohr_per_au = prepare_initial_velocities(
            &masses_amu,
            &settings.initial_velocities,
            effective_remove_com,
        )?;

        let unwrapped_positions_bohr: Vec<[f64; 3]> = atoms
            .iter()
            .map(|a| cell.fractional_to_cartesian_bohr(a.fractional_position))
            .collect();
        let fractional_positions: Vec<[f64; 3]> = atoms
            .iter()
            .map(|a| wrap_fractional(a.fractional_position))
            .collect();
        let species: Vec<String> = atoms.iter().map(|a| a.species.clone()).collect();
        let eval_atoms: Vec<Atom> = species
            .iter()
            .zip(fractional_positions.iter())
            .map(|(sp, &frac)| Atom::new(sp.as_str(), frac))
            .collect();

        let eval = evaluator.evaluate(&cell, &eval_atoms, None)?;
        if eval.forces_ha_bohr.len() != atoms.len() {
            return Err(ScfError::InvalidInput(
                "md: evaluator returned mismatched force count",
            ));
        }
        if !eval.potential_energy_ha.is_finite()
            || eval.forces_ha_bohr.iter().flatten().any(|x| !x.is_finite())
        {
            return Err(ScfError::NonFinite);
        }

        let kinetic_ha = kinetic_energy_ha(&masses_amu, &velocities_bohr_per_au);
        let total_ha = eval.potential_energy_ha + kinetic_ha;
        let temperature_k =
            instantaneous_temperature_k(kinetic_ha, atoms.len(), effective_remove_com);
        let com_momentum = com_momentum_au(&masses_amu, &velocities_bohr_per_au);
        let thermostat_rng_state = match settings.ensemble {
            MdEnsemble::Nve => None,
            MdEnsemble::NvtCsvr { seed, .. } => {
                Some(derive_domain_seed(RNG_DOMAIN_CSVR_THERMOSTAT, seed))
            }
        };

        let state = MdState {
            step: 0,
            time_au: 0.0,
            unwrapped_positions_bohr,
            fractional_positions,
            velocities_bohr_per_au,
            forces_ha_bohr: eval.forces_ha_bohr,
            masses_amu,
            potential_energy_ha: eval.potential_energy_ha,
            kinetic_energy_ha: kinetic_ha,
            total_energy_ha: total_ha,
            thermostat_heat_ha: 0.0,
            conserved_quantity_ha: total_ha,
            thermostat_rng_state,
            temperature_k,
            com_momentum_au: com_momentum,
            scf_iterations: eval.scf_iterations,
            verified: eval.verified,
            verification_coulomb_error_ha: eval.verification_coulomb_error_ha,
        };
        validate_state_invariants(&state, atoms.len())?;

        let dt_au = fs_to_au(settings.dt_fs);
        let seed = if settings.warm_start { eval.seed } else { None };
        Ok(Self {
            cell,
            species,
            settings,
            dt_au,
            identity_sha256,
            initial_total_energy_ha: state.total_energy_ha,
            state,
            frames_completed: 1,
            seed,
        })
    }

    /// Resume an NVE trajectory from a verified nuclear-only [`MdRestart`] snapshot.
    ///
    /// **Phase 1A nuclear-only restart contract:** `IonicSeed` is not persisted across process
    /// restarts, so this constructor initializes `seed = None`. With default `warm_start = true`,
    /// the first resumed step runs a fresh (cold) SCF and then reuses the electronic seed on
    /// subsequent steps; bit-exact split-resume continuity is reserved strictly for qualified
    /// `warm_start = false` fixtures (or in-memory [`MdDriver::from_restart_with_seed`]).
    ///
    /// Fails closed on version, identity, `dt_au`, atom count, mass, frame count,
    /// or finiteness mismatches.
    pub fn from_restart(
        cell: Cell,
        atoms: &[Atom],
        settings: MdSettings,
        expected_identity_sha256: &str,
        restart: MdRestart,
    ) -> Result<Self, ScfError> {
        Self::from_restart_with_seed(
            cell,
            atoms,
            settings,
            expected_identity_sha256,
            restart,
            None,
        )
    }

    /// Same as [`MdDriver::from_restart`], optionally supplying an in-memory [`IonicSeed`]
    /// to preserve warm-start continuity in memory when `settings.warm_start` is true.
    pub fn from_restart_with_seed(
        cell: Cell,
        atoms: &[Atom],
        settings: MdSettings,
        expected_identity_sha256: &str,
        restart: MdRestart,
        seed: Option<IonicSeed>,
    ) -> Result<Self, ScfError> {
        settings.validate(atoms.len())?;
        if restart.version != MD_RESTART_VERSION {
            return Err(ScfError::InvalidInput(
                "md restart: unsupported restart schema version",
            ));
        }
        if restart.identity_sha256 != expected_identity_sha256 {
            return Err(ScfError::InvalidInput(
                "md restart: identity SHA-256 mismatch",
            ));
        }
        let expected_dt_au = fs_to_au(settings.dt_fs);
        if !restart.dt_au.is_finite()
            || restart.dt_au <= 0.0
            || (restart.dt_au - expected_dt_au).abs() > 1.0e-15 * expected_dt_au.max(1.0)
        {
            return Err(ScfError::InvalidInput(
                "md restart: dt_au does not match configured dt_fs",
            ));
        }
        if !restart.initial_total_energy_ha.is_finite() {
            return Err(ScfError::NonFinite);
        }
        if restart.frames_completed == 0
            || restart.frames_completed != restart.state.step.saturating_add(1)
        {
            return Err(ScfError::InvalidInput(
                "md restart: frames_completed is inconsistent with state.step",
            ));
        }
        validate_state_invariants(&restart.state, atoms.len())?;
        match settings.ensemble {
            MdEnsemble::Nve => {
                if restart.state.thermostat_rng_state.is_some()
                    || restart.state.thermostat_heat_ha != 0.0
                {
                    return Err(ScfError::InvalidInput(
                        "md restart: NVE settings cannot resume a thermostatted checkpoint",
                    ));
                }
            }
            MdEnsemble::NvtCsvr { .. } => {
                if restart.state.thermostat_rng_state.is_none() {
                    return Err(ScfError::InvalidInput(
                        "md restart: NVT CSVR settings require persisted thermostat_rng_state",
                    ));
                }
            }
        }
        let expected_conserved = restart.state.total_energy_ha - restart.state.thermostat_heat_ha;
        let scale =
            restart.state.total_energy_ha.abs() + restart.state.thermostat_heat_ha.abs() + 1.0;
        if (restart.state.conserved_quantity_ha - expected_conserved).abs() > 1.0e-12 * scale {
            return Err(ScfError::InvalidInput(
                "md restart: conserved_quantity_ha is inconsistent with total_energy_ha - thermostat_heat_ha",
            ));
        }

        let species: Vec<String> = atoms.iter().map(|a| a.species.clone()).collect();
        let kept_seed = if settings.warm_start { seed } else { None };
        Ok(Self {
            cell,
            species,
            settings,
            dt_au: restart.dt_au,
            identity_sha256: restart.identity_sha256,
            state: restart.state,
            initial_total_energy_ha: restart.initial_total_energy_ha,
            frames_completed: restart.frames_completed,
            seed: kept_seed,
        })
    }

    pub fn cell(&self) -> &Cell {
        &self.cell
    }

    pub fn species(&self) -> &[String] {
        &self.species
    }

    pub fn settings(&self) -> &MdSettings {
        &self.settings
    }

    pub fn dt_au(&self) -> f64 {
        self.dt_au
    }

    pub fn identity_sha256(&self) -> &str {
        &self.identity_sha256
    }

    pub fn state(&self) -> &MdState {
        &self.state
    }

    pub fn initial_total_energy_ha(&self) -> f64 {
        self.initial_total_energy_ha
    }

    pub fn frames_completed(&self) -> usize {
        self.frames_completed
    }

    pub fn has_seed(&self) -> bool {
        self.seed.is_some()
    }

    /// Build a trajectory [`MdFrame`] corresponding to the current [`MdState`].
    pub fn current_frame(&self) -> MdFrame {
        MdFrame {
            step: self.state.step,
            time_au: self.state.time_au,
            time_fs: au_to_fs(self.state.time_au),
            unwrapped_positions_bohr: self.state.unwrapped_positions_bohr.clone(),
            fractional_positions: self.state.fractional_positions.clone(),
            velocities_bohr_per_au: self.state.velocities_bohr_per_au.clone(),
            forces_ha_bohr: self.state.forces_ha_bohr.clone(),
            potential_energy_ha: self.state.potential_energy_ha,
            kinetic_energy_ha: self.state.kinetic_energy_ha,
            total_energy_ha: self.state.total_energy_ha,
            energy_drift_ha: self.state.total_energy_ha - self.initial_total_energy_ha,
            thermostat_heat_ha: self.state.thermostat_heat_ha,
            conserved_quantity_ha: self.state.conserved_quantity_ha,
            temperature_k: self.state.temperature_k,
            com_momentum_au: self.state.com_momentum_au,
            scf_iterations: self.state.scf_iterations,
            verified: self.state.verified,
            verification_coulomb_error_ha: self.state.verification_coulomb_error_ha,
        }
    }

    /// Capture an identity-checked [`MdRestart`] snapshot of the current accepted state.
    pub fn restart_snapshot(&self) -> MdRestart {
        MdRestart {
            version: MD_RESTART_VERSION,
            identity_sha256: self.identity_sha256.clone(),
            dt_au: self.dt_au,
            state: self.state.clone(),
            initial_total_energy_ha: self.initial_total_energy_ha,
            frames_completed: self.frames_completed,
        }
    }

    /// Negate all nuclear velocities (`v -> -v`) while updating derived COM momentum.
    ///
    /// Preserves kinetic energy, total energy, and temperature; useful for exact
    /// Velocity Verlet time-reversibility verification.
    pub fn flip_velocities(&mut self) {
        for v in &mut self.state.velocities_bohr_per_au {
            v[0] = -v[0];
            v[1] = -v[1];
            v[2] = -v[2];
        }
        self.state.com_momentum_au =
            com_momentum_au(&self.state.masses_amu, &self.state.velocities_bohr_per_au);
    }

    /// Advance the trajectory by one propagation step according to `self.settings.ensemble`:
    /// - `MdEnsemble::Nve`: symplectic Velocity Verlet (`BAB`).
    /// - `MdEnsemble::NvtCsvr`: symmetric `OBABO` operator splitting (half-step CSVR `dt/2`,
    ///   Velocity Verlet `dt`, half-step CSVR `dt/2`).
    ///
    /// **Transactional guarantee:** If `evaluator.evaluate(...)` returns `Err(e)` or
    /// produces invalid/non-finite output, neither `self.state` (including
    /// `thermostat_rng_state` and `thermostat_heat_ha`) nor `self.seed` is mutated;
    /// both remain bit-identical to the pre-step state.
    pub fn step<E: ForceEvaluator>(&mut self, evaluator: &mut E) -> Result<MdFrame, ScfError> {
        let n = self.species.len();
        let dt = self.dt_au;
        let half_dt = 0.5 * dt;
        let effective_remove_com = self.settings.effective_remove_com_momentum();

        // 0. Optional pre-Verlet half-step CSVR thermostat (O1, staged locally).
        let (staged_v_pre, dq1, mut staged_rng) = match self.settings.ensemble {
            MdEnsemble::Nve => (None, 0.0_f64, None),
            MdEnsemble::NvtCsvr {
                temperature_k,
                tau_fs,
                ..
            } => {
                let rng_seed = self
                    .state
                    .thermostat_rng_state
                    .ok_or(ScfError::InvalidInput(
                        "md: missing thermostat_rng_state for NVT CSVR ensemble",
                    ))?;
                let mut rng = SplitMix64::new(rng_seed);
                let mut v_pre = self.state.velocities_bohr_per_au.clone();
                let tau_au = fs_to_au(tau_fs);
                let dq = apply_csvr_half_step(
                    &self.state.masses_amu,
                    &mut v_pre,
                    half_dt,
                    tau_au,
                    temperature_k,
                    effective_remove_com,
                    &mut rng,
                )?;
                (Some(v_pre), dq, Some(rng))
            }
        };
        let v_start: &[[f64; 3]] = staged_v_pre
            .as_deref()
            .unwrap_or(&self.state.velocities_bohr_per_au);

        // 1. Half-step velocity update (B1) and full-step unwrapped position update (A), staged locally.
        let mut v_half = Vec::with_capacity(n);
        let mut next_unwrapped = Vec::with_capacity(n);
        let mut next_fractional = Vec::with_capacity(n);
        let mut next_atoms = Vec::with_capacity(n);

        for (i, &v0) in v_start.iter().enumerate() {
            let inv_m = 1.0 / amu_to_me(self.state.masses_amu[i]);
            let f0 = self.state.forces_ha_bohr[i];
            let r0 = self.state.unwrapped_positions_bohr[i];

            let vh = [
                v0[0] + half_dt * f0[0] * inv_m,
                v0[1] + half_dt * f0[1] * inv_m,
                v0[2] + half_dt * f0[2] * inv_m,
            ];
            let r1 = [r0[0] + dt * vh[0], r0[1] + dt * vh[1], r0[2] + dt * vh[2]];
            if vh.iter().chain(r1.iter()).any(|x| !x.is_finite()) {
                return Err(ScfError::NonFinite);
            }
            let frac1 = wrap_fractional(self.cell.cartesian_bohr_to_fractional(r1));
            if frac1.iter().any(|x| !x.is_finite()) {
                return Err(ScfError::NonFinite);
            }
            v_half.push(vh);
            next_unwrapped.push(r1);
            next_fractional.push(frac1);
            next_atoms.push(Atom::new(self.species[i].as_str(), frac1));
        }

        // 2. Evaluate forces at r(t + dt). On error, self.state (incl. RNG & heat) and self.seed are untouched.
        let seed_ref = if self.settings.warm_start {
            self.seed.as_ref()
        } else {
            None
        };
        let eval = evaluator.evaluate(&self.cell, &next_atoms, seed_ref)?;
        if eval.forces_ha_bohr.len() != n {
            return Err(ScfError::InvalidInput(
                "md: evaluator returned mismatched force count",
            ));
        }
        if !eval.potential_energy_ha.is_finite()
            || eval.forces_ha_bohr.iter().flatten().any(|x| !x.is_finite())
        {
            return Err(ScfError::NonFinite);
        }

        // 3. Second half-step velocity update (B2, still staged locally).
        let mut next_velocities = Vec::with_capacity(n);
        for ((&m_amu, &vh), &f1) in self
            .state
            .masses_amu
            .iter()
            .zip(v_half.iter())
            .zip(eval.forces_ha_bohr.iter())
        {
            let inv_m = 1.0 / amu_to_me(m_amu);
            let v1 = [
                vh[0] + half_dt * f1[0] * inv_m,
                vh[1] + half_dt * f1[1] * inv_m,
                vh[2] + half_dt * f1[2] * inv_m,
            ];
            if v1.iter().any(|x| !x.is_finite()) {
                return Err(ScfError::NonFinite);
            }
            next_velocities.push(v1);
        }

        // 4. Optional post-Verlet half-step CSVR thermostat (O2, staged locally).
        let (next_heat, next_rng_state) = match self.settings.ensemble {
            MdEnsemble::Nve => (0.0_f64, None),
            MdEnsemble::NvtCsvr {
                temperature_k,
                tau_fs,
                ..
            } => {
                let rng = staged_rng
                    .as_mut()
                    .expect("staged_rng initialized for NvtCsvr");
                let tau_au = fs_to_au(tau_fs);
                let dq2 = apply_csvr_half_step(
                    &self.state.masses_amu,
                    &mut next_velocities,
                    half_dt,
                    tau_au,
                    temperature_k,
                    effective_remove_com,
                    rng,
                )?;
                let heat = self.state.thermostat_heat_ha + dq1 + dq2;
                if !heat.is_finite() {
                    return Err(ScfError::NonFinite);
                }
                (heat, Some(rng.state()))
            }
        };

        // 5. Compute exact conserved & thermal observables.
        let next_step = self
            .state
            .step
            .checked_add(1)
            .ok_or(ScfError::InvalidInput("md: step counter overflow"))?;
        let next_time_au = (next_step as f64) * dt;
        let kinetic_ha = kinetic_energy_ha(&self.state.masses_amu, &next_velocities);
        let total_ha = eval.potential_energy_ha + kinetic_ha;
        let conserved_ha = total_ha - next_heat;
        let temperature_k = instantaneous_temperature_k(kinetic_ha, n, effective_remove_com);
        let com_momentum = com_momentum_au(&self.state.masses_amu, &next_velocities);

        let next_state = MdState {
            step: next_step,
            time_au: next_time_au,
            unwrapped_positions_bohr: next_unwrapped,
            fractional_positions: next_fractional,
            velocities_bohr_per_au: next_velocities,
            forces_ha_bohr: eval.forces_ha_bohr,
            masses_amu: self.state.masses_amu.clone(),
            potential_energy_ha: eval.potential_energy_ha,
            kinetic_energy_ha: kinetic_ha,
            total_energy_ha: total_ha,
            thermostat_heat_ha: next_heat,
            conserved_quantity_ha: conserved_ha,
            thermostat_rng_state: next_rng_state,
            temperature_k,
            com_momentum_au: com_momentum,
            scf_iterations: eval.scf_iterations,
            verified: eval.verified,
            verification_coulomb_error_ha: eval.verification_coulomb_error_ha,
        };
        validate_state_invariants(&next_state, n)?;

        // 6. Transactional commit.
        self.state = next_state;
        self.seed = if self.settings.warm_start {
            eval.seed
        } else {
            None
        };
        self.frames_completed += 1;
        Ok(self.current_frame())
    }

    /// Advance a microcanonical NVE trajectory by one symplectic Velocity Verlet step.
    ///
    /// Fails closed if `self.settings.ensemble` is not [`MdEnsemble::Nve`]; callers
    /// using thermostatted ensembles should call [`MdDriver::step`].
    pub fn step_nve<E: ForceEvaluator>(&mut self, evaluator: &mut E) -> Result<MdFrame, ScfError> {
        if self.settings.ensemble != MdEnsemble::Nve {
            return Err(ScfError::InvalidInput(
                "md: step_nve requires MdEnsemble::Nve; use MdDriver::step for thermostatted ensembles",
            ));
        }
        self.step(evaluator)
    }

    /// Run `steps` additional propagation steps, returning the newly produced frames.
    pub fn run_steps<E: ForceEvaluator>(
        &mut self,
        evaluator: &mut E,
        steps: usize,
    ) -> Result<Vec<MdFrame>, ScfError> {
        let mut frames = Vec::with_capacity(steps);
        for _ in 0..steps {
            frames.push(self.step(evaluator)?);
        }
        Ok(frames)
    }
}

/// Run a complete fixed-cell Born-Oppenheimer MD trajectory (`Nve` or `NvtCsvr`)
/// from step 0 through `settings.steps`.
pub fn run_trajectory<E: ForceEvaluator>(
    cell: Cell,
    atoms: &[Atom],
    potentials: &[SpeciesPotential<'_>],
    settings: MdSettings,
    evaluator: &mut E,
    identity_sha256: String,
) -> Result<MdTrajectory, ScfError> {
    let total_steps = settings.steps;
    let mut driver = MdDriver::new(
        cell,
        atoms,
        potentials,
        settings,
        evaluator,
        identity_sha256,
    )?;
    let mut frames = Vec::with_capacity(total_steps + 1);
    frames.push(driver.current_frame());
    for _ in 0..total_steps {
        frames.push(driver.step(evaluator)?);
    }
    let summary = MdSummary::from_frames(&frames)?;
    let final_restart = driver.restart_snapshot();
    Ok(MdTrajectory {
        frames,
        summary,
        final_restart,
    })
}

/// Run a complete fixed-cell NVE Born-Oppenheimer MD trajectory from step 0 through `settings.steps`.
///
/// Fails closed if `settings.ensemble` is not [`MdEnsemble::Nve`]; use [`run_trajectory`]
/// for thermostatted ensembles.
pub fn run_nve<E: ForceEvaluator>(
    cell: Cell,
    atoms: &[Atom],
    potentials: &[SpeciesPotential<'_>],
    settings: MdSettings,
    evaluator: &mut E,
    identity_sha256: String,
) -> Result<MdTrajectory, ScfError> {
    if settings.ensemble != MdEnsemble::Nve {
        return Err(ScfError::InvalidInput(
            "md: run_nve requires MdEnsemble::Nve; use run_trajectory for thermostatted ensembles",
        ));
    }
    run_trajectory(
        cell,
        atoms,
        potentials,
        settings,
        evaluator,
        identity_sha256,
    )
}

// ---------------------------------------------------------------------------
// Zero-dependency bit-exact canonical JSON codec for MdRestart (pure engine)
// ---------------------------------------------------------------------------

impl MdRestart {
    /// Serialize this restart snapshot to standard canonical JSON preserving exact
    /// binary64 round-trip precision (via Rust's shortest round-trip float formatting).
    pub fn to_json(&self) -> Result<String, ScfError> {
        if !self.dt_au.is_finite() || !self.initial_total_energy_ha.is_finite() {
            return Err(ScfError::NonFinite);
        }
        validate_state_invariants(&self.state, self.state.masses_amu.len())?;
        let mut out = String::with_capacity(1024);
        out.push('{');
        write!(out, "\"version\":{},", self.version).unwrap();
        out.push_str("\"identity_sha256\":");
        push_json_string(&mut out, &self.identity_sha256);
        out.push_str(",\"dt_au\":");
        push_json_f64(&mut out, self.dt_au)?;
        out.push_str(",\"initial_total_energy_ha\":");
        push_json_f64(&mut out, self.initial_total_energy_ha)?;
        write!(out, ",\"frames_completed\":{},", self.frames_completed).unwrap();
        out.push_str("\"state\":{");
        write!(out, "\"step\":{},", self.state.step).unwrap();
        out.push_str("\"time_au\":");
        push_json_f64(&mut out, self.state.time_au)?;
        out.push_str(",\"unwrapped_positions_bohr\":");
        push_json_vec3_list(&mut out, &self.state.unwrapped_positions_bohr)?;
        out.push_str(",\"fractional_positions\":");
        push_json_vec3_list(&mut out, &self.state.fractional_positions)?;
        out.push_str(",\"velocities_bohr_per_au\":");
        push_json_vec3_list(&mut out, &self.state.velocities_bohr_per_au)?;
        out.push_str(",\"forces_ha_bohr\":");
        push_json_vec3_list(&mut out, &self.state.forces_ha_bohr)?;
        out.push_str(",\"masses_amu\":");
        push_json_f64_list(&mut out, &self.state.masses_amu)?;
        out.push_str(",\"potential_energy_ha\":");
        push_json_f64(&mut out, self.state.potential_energy_ha)?;
        out.push_str(",\"kinetic_energy_ha\":");
        push_json_f64(&mut out, self.state.kinetic_energy_ha)?;
        out.push_str(",\"total_energy_ha\":");
        push_json_f64(&mut out, self.state.total_energy_ha)?;
        out.push_str(",\"thermostat_heat_ha\":");
        push_json_f64(&mut out, self.state.thermostat_heat_ha)?;
        out.push_str(",\"conserved_quantity_ha\":");
        push_json_f64(&mut out, self.state.conserved_quantity_ha)?;
        out.push_str(",\"thermostat_rng_state\":");
        match self.state.thermostat_rng_state {
            Some(s) => write!(out, "{s}").unwrap(),
            None => out.push_str("null"),
        }
        out.push_str(",\"temperature_k\":");
        push_json_f64(&mut out, self.state.temperature_k)?;
        out.push_str(",\"com_momentum_au\":");
        push_json_vec3(&mut out, self.state.com_momentum_au)?;
        write!(
            out,
            ",\"scf_iterations\":{},\"verified\":{},\"verification_coulomb_error_ha\":",
            self.state.scf_iterations, self.state.verified
        )
        .unwrap();
        match self.state.verification_coulomb_error_ha {
            Some(v) => push_json_f64(&mut out, v)?,
            None => out.push_str("null"),
        }
        out.push_str("}}");
        Ok(out)
    }

    /// Deserialize an [`MdRestart`] snapshot from JSON produced by [`MdRestart::to_json`],
    /// failing closed on unknown keys, missing fields, trailing tokens, or non-finite values.
    pub fn from_json(text: &str) -> Result<Self, ScfError> {
        let mut p = JsonCursor::new(text);
        p.expect_byte(b'{')?;
        let mut version = None;
        let mut identity_sha256 = None;
        let mut dt_au = None;
        let mut initial_total_energy_ha = None;
        let mut frames_completed = None;
        let mut state = None;

        p.skip_ws();
        if p.peek() != Some(b'}') {
            loop {
                let key = p.parse_string()?;
                p.expect_byte(b':')?;
                match key.as_str() {
                    "version" => version = Some(p.parse_u32()?),
                    "identity_sha256" => identity_sha256 = Some(p.parse_string()?),
                    "dt_au" => dt_au = Some(p.parse_f64()?),
                    "initial_total_energy_ha" => initial_total_energy_ha = Some(p.parse_f64()?),
                    "frames_completed" => frames_completed = Some(p.parse_usize()?),
                    "state" => state = Some(parse_state(&mut p)?),
                    _ => {
                        return Err(ScfError::InvalidInput(
                            "md restart json: unknown top-level key",
                        ));
                    }
                }
                p.skip_ws();
                match p.peek() {
                    Some(b',') => {
                        p.bump();
                    }
                    Some(b'}') => break,
                    _ => {
                        return Err(ScfError::InvalidInput(
                            "md restart json: expected ',' or '}'",
                        ));
                    }
                }
            }
        }
        p.expect_byte(b'}')?;
        p.skip_ws();
        if !p.is_eof() {
            return Err(ScfError::InvalidInput(
                "md restart json: unexpected trailing data",
            ));
        }
        let restart = Self {
            version: version.ok_or(ScfError::InvalidInput("md restart json: missing version"))?,
            identity_sha256: identity_sha256.ok_or(ScfError::InvalidInput(
                "md restart json: missing identity_sha256",
            ))?,
            dt_au: dt_au.ok_or(ScfError::InvalidInput("md restart json: missing dt_au"))?,
            state: state.ok_or(ScfError::InvalidInput("md restart json: missing state"))?,
            initial_total_energy_ha: initial_total_energy_ha.ok_or(ScfError::InvalidInput(
                "md restart json: missing initial_total_energy_ha",
            ))?,
            frames_completed: frames_completed.ok_or(ScfError::InvalidInput(
                "md restart json: missing frames_completed",
            ))?,
        };
        validate_state_invariants(&restart.state, restart.state.masses_amu.len())?;
        Ok(restart)
    }
}

fn push_json_f64(out: &mut String, x: f64) -> Result<(), ScfError> {
    if !x.is_finite() {
        return Err(ScfError::NonFinite);
    }
    write!(out, "{x:?}").unwrap();
    Ok(())
}

fn push_json_vec3(out: &mut String, v: [f64; 3]) -> Result<(), ScfError> {
    out.push('[');
    push_json_f64(out, v[0])?;
    out.push(',');
    push_json_f64(out, v[1])?;
    out.push(',');
    push_json_f64(out, v[2])?;
    out.push(']');
    Ok(())
}

fn push_json_vec3_list(out: &mut String, list: &[[f64; 3]]) -> Result<(), ScfError> {
    out.push('[');
    for (idx, &v) in list.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        push_json_vec3(out, v)?;
    }
    out.push(']');
    Ok(())
}

fn push_json_f64_list(out: &mut String, list: &[f64]) -> Result<(), ScfError> {
    out.push('[');
    for (idx, &x) in list.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        push_json_f64(out, x)?;
    }
    out.push(']');
    Ok(())
}

fn push_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                write!(out, "\\u{:04x}", c as u32).unwrap();
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct JsonCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            bytes: text.as_bytes(),
            pos: 0,
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.bytes.get(self.pos).copied()?;
        self.pos += 1;
        Some(b)
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), ScfError> {
        self.skip_ws();
        match self.bump() {
            Some(b) if b == expected => Ok(()),
            _ => Err(ScfError::InvalidInput("md restart json: syntax error")),
        }
    }

    fn parse_string(&mut self) -> Result<String, ScfError> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while let Some(b) = self.bump() {
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self.bump().ok_or(ScfError::InvalidInput(
                        "md restart json: unterminated escape",
                    ))?;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex = self.take_str(4)?;
                            let code = u32::from_str_radix(hex, 16).map_err(|_| {
                                ScfError::InvalidInput("md restart json: invalid unicode escape")
                            })?;
                            let ch = char::from_u32(code).ok_or(ScfError::InvalidInput(
                                "md restart json: invalid unicode scalar",
                            ))?;
                            out.push(ch);
                        }
                        _ => {
                            return Err(ScfError::InvalidInput(
                                "md restart json: unsupported string escape",
                            ));
                        }
                    }
                }
                c if c < 0x20 => {
                    return Err(ScfError::InvalidInput(
                        "md restart json: unescaped control character",
                    ));
                }
                c => {
                    // Preserve UTF-8 cleanly by rewinding 1 byte and reading a char.
                    let start = self.pos - 1;
                    let rest = std::str::from_utf8(&self.bytes[start..]).map_err(|_| {
                        ScfError::InvalidInput("md restart json: invalid UTF-8 string")
                    })?;
                    let ch = rest.chars().next().expect("non-empty rest");
                    debug_assert!(ch as u32 >= 0x20 || c >= 0x20);
                    out.push(ch);
                    self.pos = start + ch.len_utf8();
                }
            }
        }
        Err(ScfError::InvalidInput(
            "md restart json: unterminated string",
        ))
    }

    fn take_str(&mut self, len: usize) -> Result<&'a str, ScfError> {
        let end = self
            .pos
            .checked_add(len)
            .filter(|&e| e <= self.bytes.len())
            .ok_or(ScfError::InvalidInput("md restart json: unexpected EOF"))?;
        let s = std::str::from_utf8(&self.bytes[self.pos..end])
            .map_err(|_| ScfError::InvalidInput("md restart json: invalid UTF-8"))?;
        self.pos = end;
        Ok(s)
    }

    fn take_token(&mut self) -> Result<&'a str, ScfError> {
        self.skip_ws();
        let start = self.pos;
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r' | b',' | b'}' | b']') {
                break;
            }
            self.pos += 1;
        }
        if self.pos == start {
            return Err(ScfError::InvalidInput("md restart json: expected value"));
        }
        std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| ScfError::InvalidInput("md restart json: invalid UTF-8 token"))
    }

    fn parse_f64(&mut self) -> Result<f64, ScfError> {
        let tok = self.take_token()?;
        let val: f64 = tok
            .parse()
            .map_err(|_| ScfError::InvalidInput("md restart json: invalid f64"))?;
        if !val.is_finite() {
            return Err(ScfError::NonFinite);
        }
        Ok(val)
    }

    fn parse_opt_f64(&mut self) -> Result<Option<f64>, ScfError> {
        let tok = self.take_token()?;
        if tok == "null" {
            return Ok(None);
        }
        let val: f64 = tok
            .parse()
            .map_err(|_| ScfError::InvalidInput("md restart json: invalid optional f64"))?;
        if !val.is_finite() {
            return Err(ScfError::NonFinite);
        }
        Ok(Some(val))
    }

    fn parse_opt_u64(&mut self) -> Result<Option<u64>, ScfError> {
        let tok = self.take_token()?;
        if tok == "null" {
            return Ok(None);
        }
        tok.parse()
            .map(Some)
            .map_err(|_| ScfError::InvalidInput("md restart json: invalid optional u64"))
    }

    fn parse_u32(&mut self) -> Result<u32, ScfError> {
        let tok = self.take_token()?;
        tok.parse()
            .map_err(|_| ScfError::InvalidInput("md restart json: invalid u32"))
    }

    fn parse_usize(&mut self) -> Result<usize, ScfError> {
        let tok = self.take_token()?;
        tok.parse()
            .map_err(|_| ScfError::InvalidInput("md restart json: invalid usize"))
    }

    fn parse_bool(&mut self) -> Result<bool, ScfError> {
        match self.take_token()? {
            "true" => Ok(true),
            "false" => Ok(false),
            _ => Err(ScfError::InvalidInput("md restart json: invalid bool")),
        }
    }

    fn parse_vec3(&mut self) -> Result<[f64; 3], ScfError> {
        self.expect_byte(b'[')?;
        let x = self.parse_f64()?;
        self.expect_byte(b',')?;
        let y = self.parse_f64()?;
        self.expect_byte(b',')?;
        let z = self.parse_f64()?;
        self.expect_byte(b']')?;
        Ok([x, y, z])
    }

    fn parse_vec3_list(&mut self) -> Result<Vec<[f64; 3]>, ScfError> {
        self.expect_byte(b'[')?;
        let mut out = Vec::new();
        if self.peek() != Some(b']') {
            loop {
                out.push(self.parse_vec3()?);
                match self.peek() {
                    Some(b',') => {
                        self.bump();
                    }
                    Some(b']') => break,
                    _ => {
                        return Err(ScfError::InvalidInput(
                            "md restart json: expected ',' or ']' in vec3 array",
                        ));
                    }
                }
            }
        }
        self.expect_byte(b']')?;
        Ok(out)
    }

    fn parse_f64_list(&mut self) -> Result<Vec<f64>, ScfError> {
        self.expect_byte(b'[')?;
        let mut out = Vec::new();
        if self.peek() != Some(b']') {
            loop {
                out.push(self.parse_f64()?);
                match self.peek() {
                    Some(b',') => {
                        self.bump();
                    }
                    Some(b']') => break,
                    _ => {
                        return Err(ScfError::InvalidInput(
                            "md restart json: expected ',' or ']' in f64 array",
                        ));
                    }
                }
            }
        }
        self.expect_byte(b']')?;
        Ok(out)
    }
}

fn parse_state(p: &mut JsonCursor<'_>) -> Result<MdState, ScfError> {
    p.expect_byte(b'{')?;
    let mut step = None;
    let mut time_au = None;
    let mut unwrapped_positions_bohr = None;
    let mut fractional_positions = None;
    let mut velocities_bohr_per_au = None;
    let mut forces_ha_bohr = None;
    let mut masses_amu = None;
    let mut potential_energy_ha = None;
    let mut kinetic_energy_ha = None;
    let mut total_energy_ha = None;
    let mut thermostat_heat_ha = None;
    let mut conserved_quantity_ha = None;
    let mut thermostat_rng_state = None;
    let mut seen_rng_state = false;
    let mut temperature_k = None;
    let mut com_momentum_au = None;
    let mut scf_iterations = None;
    let mut verified = None;
    let mut verification_coulomb_error_ha = None;
    let mut seen_verif_err = false;

    if p.peek() != Some(b'}') {
        loop {
            let key = p.parse_string()?;
            p.expect_byte(b':')?;
            match key.as_str() {
                "step" => step = Some(p.parse_usize()?),
                "time_au" => time_au = Some(p.parse_f64()?),
                "unwrapped_positions_bohr" => unwrapped_positions_bohr = Some(p.parse_vec3_list()?),
                "fractional_positions" => fractional_positions = Some(p.parse_vec3_list()?),
                "velocities_bohr_per_au" => velocities_bohr_per_au = Some(p.parse_vec3_list()?),
                "forces_ha_bohr" => forces_ha_bohr = Some(p.parse_vec3_list()?),
                "masses_amu" => masses_amu = Some(p.parse_f64_list()?),
                "potential_energy_ha" => potential_energy_ha = Some(p.parse_f64()?),
                "kinetic_energy_ha" => kinetic_energy_ha = Some(p.parse_f64()?),
                "total_energy_ha" => total_energy_ha = Some(p.parse_f64()?),
                "thermostat_heat_ha" => thermostat_heat_ha = Some(p.parse_f64()?),
                "conserved_quantity_ha" => conserved_quantity_ha = Some(p.parse_f64()?),
                "thermostat_rng_state" => {
                    seen_rng_state = true;
                    thermostat_rng_state = p.parse_opt_u64()?;
                }
                "temperature_k" => temperature_k = Some(p.parse_f64()?),
                "com_momentum_au" => com_momentum_au = Some(p.parse_vec3()?),
                "scf_iterations" => scf_iterations = Some(p.parse_usize()?),
                "verified" => verified = Some(p.parse_bool()?),
                "verification_coulomb_error_ha" => {
                    seen_verif_err = true;
                    verification_coulomb_error_ha = p.parse_opt_f64()?;
                }
                _ => {
                    return Err(ScfError::InvalidInput("md restart json: unknown state key"));
                }
            }
            match p.peek() {
                Some(b',') => {
                    p.bump();
                }
                Some(b'}') => break,
                _ => {
                    return Err(ScfError::InvalidInput(
                        "md restart json: expected ',' or '}' in state",
                    ));
                }
            }
        }
    }
    p.expect_byte(b'}')?;
    if !seen_verif_err {
        return Err(ScfError::InvalidInput(
            "md restart json: missing verification_coulomb_error_ha",
        ));
    }
    if !seen_rng_state {
        return Err(ScfError::InvalidInput(
            "md restart json: missing thermostat_rng_state",
        ));
    }
    Ok(MdState {
        step: step.ok_or(ScfError::InvalidInput("md restart json: missing step"))?,
        time_au: time_au.ok_or(ScfError::InvalidInput("md restart json: missing time_au"))?,
        unwrapped_positions_bohr: unwrapped_positions_bohr.ok_or(ScfError::InvalidInput(
            "md restart json: missing unwrapped_positions_bohr",
        ))?,
        fractional_positions: fractional_positions.ok_or(ScfError::InvalidInput(
            "md restart json: missing fractional_positions",
        ))?,
        velocities_bohr_per_au: velocities_bohr_per_au.ok_or(ScfError::InvalidInput(
            "md restart json: missing velocities_bohr_per_au",
        ))?,
        forces_ha_bohr: forces_ha_bohr.ok_or(ScfError::InvalidInput(
            "md restart json: missing forces_ha_bohr",
        ))?,
        masses_amu: masses_amu.ok_or(ScfError::InvalidInput(
            "md restart json: missing masses_amu",
        ))?,
        potential_energy_ha: potential_energy_ha.ok_or(ScfError::InvalidInput(
            "md restart json: missing potential_energy_ha",
        ))?,
        kinetic_energy_ha: kinetic_energy_ha.ok_or(ScfError::InvalidInput(
            "md restart json: missing kinetic_energy_ha",
        ))?,
        total_energy_ha: total_energy_ha.ok_or(ScfError::InvalidInput(
            "md restart json: missing total_energy_ha",
        ))?,
        thermostat_heat_ha: thermostat_heat_ha.ok_or(ScfError::InvalidInput(
            "md restart json: missing thermostat_heat_ha",
        ))?,
        conserved_quantity_ha: conserved_quantity_ha.ok_or(ScfError::InvalidInput(
            "md restart json: missing conserved_quantity_ha",
        ))?,
        thermostat_rng_state,
        temperature_k: temperature_k.ok_or(ScfError::InvalidInput(
            "md restart json: missing temperature_k",
        ))?,
        com_momentum_au: com_momentum_au.ok_or(ScfError::InvalidInput(
            "md restart json: missing com_momentum_au",
        ))?,
        scf_iterations: scf_iterations.ok_or(ScfError::InvalidInput(
            "md restart json: missing scf_iterations",
        ))?,
        verified: verified.ok_or(ScfError::InvalidInput("md restart json: missing verified"))?,
        verification_coulomb_error_ha,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maxwell_boltzmann_is_deterministic_exact_temperature_and_zero_com() {
        let masses = [28.085, 28.085, 15.999, 1.008];
        let v1 = sample_maxwell_boltzmann_velocities(&masses, 300.0, 42, true).unwrap();
        let v2 = sample_maxwell_boltzmann_velocities(&masses, 300.0, 42, true).unwrap();
        assert_eq!(v1, v2);

        let k = kinetic_energy_ha(&masses, &v1);
        let temp = instantaneous_temperature_k(k, masses.len(), true);
        assert!((temp - 300.0).abs() < 1.0e-11, "temp={temp}");

        let p_com = com_momentum_au(&masses, &v1);
        for c in p_com {
            assert!(c.abs() < 1.0e-12, "p_com={p_com:?}");
        }

        // Single atom keeps dof = 3 even when remove_com_momentum = true.
        let v_single = sample_maxwell_boltzmann_velocities(&[12.011], 250.0, 7, true).unwrap();
        let t_single =
            instantaneous_temperature_k(kinetic_energy_ha(&[12.011], &v_single), 1, true);
        assert!((t_single - 250.0).abs() < 1.0e-11, "t_single={t_single}");

        // Reject negative / non-finite temperature.
        assert!(sample_maxwell_boltzmann_velocities(&masses, -1.0, 1, true).is_err());
        assert!(sample_maxwell_boltzmann_velocities(&masses, f64::NAN, 1, true).is_err());
        assert!(sample_maxwell_boltzmann_velocities(&masses, f64::INFINITY, 1, true).is_err());

        // Zero temperature returns exact zero velocities.
        let v_zero = sample_maxwell_boltzmann_velocities(&masses, 0.0, 1, true).unwrap();
        assert_eq!(v_zero, vec![[0.0; 3]; masses.len()]);
    }

    #[test]
    fn wrap_fractional_handles_tiny_negative_values() {
        assert_eq!(wrap_fractional_scalar(0.0), 0.0);
        assert_eq!(wrap_fractional_scalar(1.0), 0.0);
        assert_eq!(wrap_fractional_scalar(-1.0e-17), 0.0);
        let w = wrap_fractional_scalar(-0.25);
        assert!((w - 0.75).abs() < 1.0e-15);
    }

    #[test]
    fn ensemble_parse_fails_closed() {
        assert_eq!(MdEnsemble::parse("nve").unwrap(), MdEnsemble::Nve);
        assert_eq!(MdEnsemble::parse("NVE").unwrap(), MdEnsemble::Nve);
        assert!(MdEnsemble::parse("nvt").is_err());
        assert!(MdEnsemble::parse("nvt_csvr").is_err());
        assert!(MdEnsemble::parse("npt").is_err());
        assert!(MdEnsemble::parse("").is_err());
        assert_eq!(MdEnsemble::Nve.as_str(), "nve");
        assert_eq!(
            MdEnsemble::NvtCsvr {
                temperature_k: 300.0,
                tau_fs: 10.0,
                seed: 7,
            }
            .as_str(),
            "nvt_csvr"
        );
    }

    #[test]
    fn chi_squared_sampler_matches_exact_moments_and_is_stateless() {
        assert_eq!(SplitMix64::new(1).sample_chi_squared(0), 0.0);
        for dof in [1usize, 2, 3, 4, 8, 9, 11, 20] {
            let mut rng = SplitMix64::new(1000 + dof as u64);
            let n = 100_000usize;
            let mut sum = 0.0;
            let mut sum2 = 0.0;
            let mut sum3 = 0.0;
            for _ in 0..n {
                let x = rng.sample_chi_squared(dof);
                assert!(x.is_finite() && x >= 0.0);
                sum += x;
                sum2 += x * x;
                sum3 += x * x * x;
            }
            let mean = sum / n as f64;
            let var = sum2 / n as f64 - mean * mean;
            let m3 = sum3 / n as f64 - 3.0 * mean * var - mean * mean * mean;
            let exact_mean = dof as f64;
            let exact_var = 2.0 * (dof as f64);
            let exact_m3 = 8.0 * (dof as f64);
            let se_mean = (exact_var / n as f64).sqrt();
            // Var(S^2) = (mu_4 - mu_2^2) / n where mu_4 = 12*k*(k + 4) -> mu_4 - 4*k^2 = 8*k*(k + 6)
            let se_var = ((8.0 * exact_mean * (exact_mean + 6.0)) / n as f64).sqrt();
            assert!(
                (mean - exact_mean).abs() < 4.0 * se_mean,
                "dof={dof}: mean={mean} vs {exact_mean} (se={se_mean})"
            );
            assert!(
                (var - exact_var).abs() < 4.0 * se_var,
                "dof={dof}: var={var} vs {exact_var} (se={se_var})"
            );
            assert!(
                (m3 - exact_m3).abs() < 0.15 * exact_m3.max(1.0),
                "dof={dof}: m3={m3} vs {exact_m3}"
            );

            // Stateless checkpoint check: restoring from saved u64 state reproduces exact sequence.
            let saved_state = rng.state();
            let next_a = rng.sample_chi_squared(dof);
            let mut restored = SplitMix64::new(saved_state);
            let next_b = restored.sample_chi_squared(dof);
            assert_eq!(next_a.to_bits(), next_b.to_bits());
            assert_eq!(rng.state(), restored.state());
        }
    }

    #[test]
    fn summary_accumulator_matches_from_frames_and_validates() {
        let make_frame = |step: usize, e_tot: f64, heat: f64, temp: f64, pcom: [f64; 3]| MdFrame {
            step,
            time_au: step as f64 * 10.0,
            time_fs: au_to_fs(step as f64 * 10.0),
            unwrapped_positions_bohr: vec![[0.0, 0.0, 0.0]],
            fractional_positions: vec![[0.0, 0.0, 0.0]],
            velocities_bohr_per_au: vec![[0.0, 0.0, 0.0]],
            forces_ha_bohr: vec![[0.0, 0.0, 0.0]],
            potential_energy_ha: e_tot - 0.1,
            kinetic_energy_ha: 0.1,
            total_energy_ha: e_tot,
            energy_drift_ha: 0.0,
            thermostat_heat_ha: heat,
            conserved_quantity_ha: e_tot - heat,
            temperature_k: temp,
            com_momentum_au: pcom,
            scf_iterations: 4,
            verified: true,
            verification_coulomb_error_ha: Some(1.0e-13),
        };

        let frames = vec![
            make_frame(0, -10.500000, 0.0, 295.0, [1.0e-14, -2.0e-14, 0.5e-14]),
            make_frame(
                1,
                -10.499850,
                0.000140,
                310.25,
                [-3.0e-14, 1.0e-14, 2.0e-14],
            ),
            make_frame(2, -10.500320, -0.000310, 289.75, [0.0, -4.0e-14, 3.0e-14]),
            make_frame(
                3,
                -10.499910,
                0.000095,
                305.50,
                [2.0e-14, 2.0e-14, -1.0e-14],
            ),
            make_frame(
                4,
                -10.500115,
                -0.000120,
                298.125,
                [-1.5e-14, 0.5e-14, 1.5e-14],
            ),
        ];

        // Single-frame agreement.
        let acc0 = MdSummaryAccumulator::new_from_frame(&frames[0]);
        let sum0_acc = acc0.summary().unwrap();
        let sum0_ref = MdSummary::from_frames(&frames[..1]).unwrap();
        assert_eq!(sum0_acc, sum0_ref);

        // Multi-frame agreement (< 1e-14 relative error; exact match here).
        let mut acc = MdSummaryAccumulator::new_from_frame(&frames[0]);
        for frame in &frames[1..] {
            acc.record(frame);
        }
        let sum_acc = acc.summary().unwrap();
        let sum_ref = MdSummary::from_frames(&frames).unwrap();
        assert_eq!(sum_acc.frames_recorded, sum_ref.frames_recorded);
        assert_eq!(sum_acc.steps_completed, sum_ref.steps_completed);
        let rel = |a: f64, b: f64| (a - b).abs() / b.abs().max(1.0e-30);
        assert!(
            rel(
                sum_acc.initial_total_energy_ha,
                sum_ref.initial_total_energy_ha
            ) < 1.0e-14
        );
        assert!(rel(sum_acc.final_total_energy_ha, sum_ref.final_total_energy_ha) < 1.0e-14);
        assert!(
            rel(
                sum_acc.max_abs_energy_drift_ha,
                sum_ref.max_abs_energy_drift_ha
            ) < 1.0e-14
        );
        assert!(rel(sum_acc.rms_energy_drift_ha, sum_ref.rms_energy_drift_ha) < 1.0e-14);
        assert!(rel(sum_acc.mean_temperature_k, sum_ref.mean_temperature_k) < 1.0e-14);
        assert!(
            rel(
                sum_acc.max_com_momentum_norm_au,
                sum_ref.max_com_momentum_norm_au
            ) < 1.0e-14
        );
        assert!(rel(sum_acc.thermostat_heat_ha, sum_ref.thermostat_heat_ha) < 1.0e-14);
        assert!(
            rel(
                sum_acc.initial_conserved_quantity_ha,
                sum_ref.initial_conserved_quantity_ha
            ) < 1.0e-14
        );
        assert!(
            rel(
                sum_acc.final_conserved_quantity_ha,
                sum_ref.final_conserved_quantity_ha
            ) < 1.0e-14
        );
        assert!(
            rel(
                sum_acc.max_abs_conserved_drift_ha,
                sum_ref.max_abs_conserved_drift_ha
            ) < 1.0e-14
        );
        assert!(
            rel(
                sum_acc.rms_conserved_drift_ha,
                sum_ref.rms_conserved_drift_ha
            ) < 1.0e-14
        );

        // Fail-closed validation checks.
        let mut bad = acc.clone();
        bad.count = 0;
        assert!(bad.validate().is_err());

        let mut bad = acc.clone();
        bad.sum_temperature_k = f64::NAN;
        assert!(bad.validate().is_err());

        let mut bad = acc.clone();
        bad.sum_sq_energy_drift_ha = -1.0e-12;
        assert!(bad.validate().is_err());

        let mut bad = acc.clone();
        bad.max_abs_energy_drift_ha = 0.0;
        assert!(bad.validate().is_err());

        let mut bad = acc.clone();
        bad.max_abs_conserved_drift_ha = 0.0;
        assert!(bad.validate().is_err());

        let mut bad = acc.clone();
        bad.sum_sq_conserved_drift_ha = -1.0e-12;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn rng_domain_separation_distinguishes_mb_init_and_csvr_thermostat_for_equal_and_default_seeds()
    {
        for user_seed in [0u64, 1, 42, 20261210, u64::MAX] {
            let mb_state = derive_domain_seed(RNG_DOMAIN_MB_INIT, user_seed);
            let thr_state = derive_domain_seed(RNG_DOMAIN_CSVR_THERMOSTAT, user_seed);
            assert_ne!(
                mb_state, thr_state,
                "seed={user_seed}: MB init and CSVR thermostat initial RNG states collided"
            );
            assert_ne!(
                thr_state, user_seed,
                "seed={user_seed}: CSVR thermostat RNG state must be domain-derived"
            );
            let mut mb_rng = SplitMix64::new(mb_state);
            let mut thr_rng = SplitMix64::new(thr_state);
            assert_ne!(
                mb_rng.next_normal_pair(),
                thr_rng.next_normal_pair(),
                "seed={user_seed}: MB init and CSVR thermostat first Gaussian variates collided"
            );
        }
        // Distinct user seeds within the same domain map injectively (SplitMix64 bijection).
        assert_ne!(
            derive_domain_seed(RNG_DOMAIN_CSVR_THERMOSTAT, 0),
            derive_domain_seed(RNG_DOMAIN_CSVR_THERMOSTAT, 1)
        );
        assert_ne!(
            derive_domain_seed(RNG_DOMAIN_MB_INIT, 0),
            derive_domain_seed(RNG_DOMAIN_MB_INIT, 1)
        );
    }

    #[test]
    fn weak_coupling_exp_rounding_boundary_validated_before_stepping() {
        let make = |dt_fs: f64, tau_fs: f64| MdSettings {
            dt_fs,
            steps: 4,
            ensemble: MdEnsemble::NvtCsvr {
                temperature_k: 300.0,
                tau_fs,
                seed: 0,
            },
            initial_velocities: InitialVelocities::Zero,
            remove_com_momentum: false,
            warm_start: false,
            mass_overrides_amu: BTreeMap::new(),
        };

        // Strictly below the f64 exp(-dt/(2*tau)) rounding boundary (|ratio| > 2^-53 => c < 1.0): valid.
        assert!(make(1.0, 4.0e15).validate(2).is_ok());

        // At / above the f64 exp(-dt/(2*tau)) rounding boundary (|ratio| < 2^-54 => c == 1.0, or tau_au overflow): fail closed.
        for bad_tau in [1.0e16, 1.0e18, 1.0e308] {
            let err = make(1.0, bad_tau)
                .validate(2)
                .expect_err(&format!("expected rejection for dt=1.0, tau={bad_tau:e}"));
            match err {
                ScfError::InvalidInput(msg) => assert!(
                    msg.contains("rounds to 1.0") || msg.contains("tau_au"),
                    "tau={bad_tau:e}: unexpected error message: {msg}"
                ),
                other => panic!("tau={bad_tau:e}: expected InvalidInput, got {other:?}"),
            }
        }
    }
}
