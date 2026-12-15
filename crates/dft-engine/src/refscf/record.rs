//! Plain in-memory diagnostics; formatting and file I/O belong to the CLI.
#[path = "cuda_run.rs"]
pub mod cuda_run;
use super::broyden::Diagnostics;
use crate::energy::EnergyAudit;
pub use cuda_run::{ExecutionBackend, GpuRunReport};
pub use dft_solvers::ref_davidson::STAGES as INNER_STAGES;
/// Discrete work before/after each Ritz stopping decision; no timers or payloads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CorrectionRecord {
    pub active_bands: Vec<usize>,
    pub basis_before: usize,
    pub h_columns: usize,
    pub reduced_order: usize,
    pub repairs: usize,
    pub dropped_corrections: usize,
    /// May include contraction after the stopping decision.
    pub restarts: usize,
}
#[derive(Clone, Debug)]
pub struct SolveRecord {
    pub ethr_ry: f64,
    pub first_step: bool,
    pub iterations: usize,
    pub active_bands: Vec<usize>,
    pub h_columns: usize,
    pub reduced_orders: Vec<usize>,
    pub restarts: usize,
    pub unconverged: usize,
    pub ritz_changes_ha: Vec<Vec<f64>>,
    /// Full diagnostics only: inclusive solve wall and exclusive stage seconds
    /// in ref_davidson::STAGES order. None means unmeasured, not zero cost.
    pub inner_clocks: Option<(f64, [f64; 8])>,
    pub ritz_values_ha: Vec<Vec<[f64; 2]>>,
    pub band_thresholds_ha: Vec<f64>,
    pub corrections: Vec<CorrectionRecord>,
    pub repairs: usize,
    pub dropped_corrections: usize,
}
#[derive(Clone, Debug)]
pub struct VerificationCost {
    pub gate_enabled: bool,
    pub first_gate_enabled: bool,
    /// Observed secant amplification estimate, also audited on later actual attempts.
    pub first_prediction_ha: Option<f64>,
    /// Mixed-map scalar contraction candidate; never used to skip.
    pub contraction_prediction_ha: Option<f64>,
    pub skipped: bool,
    pub predicted_error_ha: Option<f64>,
    pub actual_error_ha: Option<f64>,
    /// Previous iteration whose failed verification supplied this map. Its
    /// solves and timings are charged there, never counted twice here.
    pub reused_from: Option<usize>,
}
/// Independent-map variational energies before any recovery mixing (Ha).
#[derive(Clone, Debug)]
pub struct VerificationEnergy {
    pub delivered_ha: f64,
    pub checked_ha: f64,
}
impl VerificationEnergy {
    pub const THRESHOLD_HA: f64 = 5e-9;
    pub fn change_ha(&self) -> f64 {
        (self.checked_ha - self.delivered_ha).abs()
    }
    pub fn passed(&self) -> bool {
        self.delivered_ha.is_finite()
            && self.checked_ha.is_finite()
            && self.change_ha() < Self::THRESHOLD_HA
    }
}

#[derive(Clone, Debug)]
pub struct Record {
    /// Zero-based k index for each call; empty on the unchanged real Gamma path.
    pub k_call_indices: Vec<usize>,
    /// An ordinary solve call used supplied HX (false for a reused whole map).
    pub warm_start: bool,
    pub stage: &'static str,
    pub iteration: usize,
    /// Present only when a verification-cost experiment is enabled.
    pub verification_cost: Option<VerificationCost>,
    /// Present for each attempted energy judgment; absent in the old mode.
    pub verification_energy: Option<VerificationEnergy>,
    /// None on maps without an attempt; true when any attempt call used HX.
    pub verification_warm: Option<bool>,
    /// Monotonic seconds since this rank entered the driver, at every diagnostic level.
    pub map_start_s: f64,
    /// Boundary after the stopping estimator is available, before verification.
    pub estimator_s: f64,
    pub verification_start_s: Option<f64>,
    pub verification_end_s: Option<f64>,
    /// Includes post-failure mixing and state handoff; excludes final delivery.
    pub map_end_s: f64,
    pub dr2_ry: f64,
    pub ethr_requested_ry: f64,
    pub ethr_ry: f64,
    pub first_iteration_redo: bool,
    pub beta: f64,
    pub mixing: Diagnostics,
    pub calls: Vec<SolveRecord>,
    /// Calls in Run::verification_calls belonging to this map, including retries.
    pub verification_calls: std::ops::Range<usize>,
    pub davidson_iterations: usize,
    pub h_columns: usize,
    pub map_s: f64,
    pub solve_s: f64,
    pub density_s: f64,
    pub potential_s: f64,
    pub energy_s: f64,
    pub density_transform_s: f64,
    pub metric_s: f64,
    pub mixing_s: f64,
    pub correction_s: f64,
    pub verification_s: f64,
    /// - integral (x_next-y) (V_H[x_next]+V_xc[x_next]) dr, in Ha.
    pub descf_ha: f64,
    pub variational_energy_ha: f64,
    /// Intermediate lean maps use NaN for unavailable audit terms (JSON null).
    /// Delivery and verification candidates always carry a full audit.
    pub energy: EnergyAudit,
    /// E_H and E_xc at the density used in the QE-style variational energy.
    pub variational_hartree_ha: f64,
    pub variational_xc_ha: f64,
}

/// Coarse rank-local phase clocks, always collected (seconds). Collective time
/// is nested inside these phases; it must not be added to their sum.
#[derive(Clone, Debug, Default)]
pub struct SetupTimings {
    pub phases: std::collections::BTreeMap<&'static str, f64>,
    pub collective_s: f64,
    pub total_s: f64,
}
impl SetupTimings {
    pub fn record(&mut self, name: &'static str, clock: std::time::Instant) {
        *self.phases.entry(name).or_default() += clock.elapsed().as_secs_f64();
    }
}

/// A QE label is populated only for a matching semantic boundary. Unavailable
/// rows carry null seconds/calls at the adapter boundary, never invented zeros.
#[derive(Clone, Debug)]
pub struct QeClock {
    pub name: &'static str,
    pub wall_s: Option<f64>,
    pub calls: Option<usize>,
    pub rank: usize,
    pub boundary: &'static str,
}
impl QeClock {
    pub fn measured(
        name: &'static str,
        wall_s: f64,
        calls: usize,
        rank: usize,
        boundary: &'static str,
    ) -> Self {
        Self {
            name,
            wall_s: Some(wall_s),
            calls: Some(calls),
            rank,
            boundary,
        }
    }
    pub fn unavailable(name: &'static str, rank: usize) -> Self {
        Self {
            name,
            wall_s: None,
            calls: None,
            rank,
            boundary: "unavailable",
        }
    }
}
