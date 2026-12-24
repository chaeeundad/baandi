//! Frozen cross-workstream interface contract for experimental nonmagnetic
//! fixed-lattice KKR-ASA / single-site CPA SCF (Issue #221).
//!
//! This module contains pure domain types, traits, and error contracts with no
//! file I/O or serialization dependencies (ADR 0017 / `ownership.toml`).
//!
//! Disjoint ownership:
//! - Workstream A (`dft-cli`): CLI/config/docs/E2E (`baandi kkr`)
//! - Workstream B (`dft-physics::kkr::scf_physics`): contour Green-function
//!   charge, core+valence `E_F` neutrality, radial Hartree+XC potential update,
//!   mixing, pure-metal and single-site binary CPA outer-loop evaluation
//! - Workstream C (`dft-physics::kkr::scf_control` + `dft-cli::kkr_checkpoint`):
//!   residual verification, non-finite/capped CPA step rejection, transactional
//!   commit/restart from last accepted state

use thiserror::Error;

use crate::kkr::conventions::KkrError;

/// Current schema version for serialized KKR SCF state and checkpoints.
pub const KKR_SCF_STATE_SCHEMA_VERSION: u32 = 1;

/// Complex energy contour specification in Hartree atomic units (upper half-plane).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KkrContourConfig {
    /// Lower contour anchor energy `E_bot` in Hartree relative to `v_mtz_ha`
    /// (must lie below the valence band bottom and above deep core states).
    pub e_bot_ha: f64,
    /// Number of Gauss-Legendre quadrature nodes on the semicircular contour.
    pub n_points: usize,
    /// Minimum imaginary offset `Im(z)` floor in Hartree (`> 0`) near the real axis.
    pub min_imag_ha: f64,
}

impl KkrContourConfig {
    pub fn validate(&self) -> Result<(), KkrScfError> {
        if !self.e_bot_ha.is_finite() {
            return Err(KkrScfError::InvalidConfig(
                "contour e_bot_ha must be finite".into(),
            ));
        }
        if self.n_points < 4 {
            return Err(KkrScfError::InvalidConfig(format!(
                "contour n_points must be >= 4, got {}",
                self.n_points
            )));
        }
        if !self.min_imag_ha.is_finite() || self.min_imag_ha <= 0.0 {
            return Err(KkrScfError::InvalidConfig(format!(
                "contour min_imag_ha must be finite and > 0, got {}",
                self.min_imag_ha
            )));
        }
        Ok(())
    }
}

/// Potential mixing scheme for KKR-ASA SCF.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KkrScfMixing {
    /// Simple linear mixing: `V_next = (1 - beta) * V_in + beta * V_out`.
    Linear { beta: f64 },
    /// Anderson / Pulay DIIS mixing with fallback damping `beta` and history length `history`.
    Anderson { beta: f64, history: usize },
}

impl KkrScfMixing {
    pub fn validate(&self) -> Result<(), KkrScfError> {
        match *self {
            Self::Linear { beta } => {
                if !beta.is_finite() || beta <= 0.0 || beta > 1.0 {
                    return Err(KkrScfError::InvalidConfig(format!(
                        "linear mixing beta must be in (0, 1], got {beta}"
                    )));
                }
            }
            Self::Anderson { beta, history } => {
                if !beta.is_finite() || beta <= 0.0 || beta > 1.0 {
                    return Err(KkrScfError::InvalidConfig(format!(
                        "anderson mixing beta must be in (0, 1], got {beta}"
                    )));
                }
                if history < 2 {
                    return Err(KkrScfError::InvalidConfig(format!(
                        "anderson mixing history must be >= 2, got {history}"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Explicit convergence tolerances and hard iteration cap for KKR-ASA SCF.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KkrScfTolerances {
    /// Maximum number of SCF iterations before returning `KkrScfError::NotConverged`.
    pub max_iterations: usize,
    /// Total energy change threshold `|E_k - E_{k-1}|` in Hartree.
    pub energy_tol_ha: f64,
    /// Total charge neutrality tolerance `|Q_tot - Z_bar|` in electrons.
    pub charge_tol: f64,
    /// Potential RMS residual threshold `||V_out - V_in||_rms` in Hartree.
    pub potential_rms_tol_ha: f64,
    /// Strict per-contour-point CPA residual ceiling (`t` and `tau` infinity norms).
    pub cpa_tol: f64,
}

impl KkrScfTolerances {
    pub fn validate(&self) -> Result<(), KkrScfError> {
        if self.max_iterations == 0 {
            return Err(KkrScfError::InvalidConfig(
                "scf max_iterations must be >= 1".into(),
            ));
        }
        for (name, val) in [
            ("energy_tol_ha", self.energy_tol_ha),
            ("charge_tol", self.charge_tol),
            ("potential_rms_tol_ha", self.potential_rms_tol_ha),
            ("cpa_tol", self.cpa_tol),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(KkrScfError::InvalidConfig(format!(
                    "scf tolerance {name} must be finite and > 0, got {val}"
                )));
            }
        }
        Ok(())
    }
}

/// Summary of CPA convergence across all complex energy contour points of an SCF step.
///
/// For pure-metal (single-component) steps, `points_evaluated = 0`, residuals are `0.0`,
/// and both `any_capped` and `any_nonfinite` are `false`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CpaContourSummary {
    /// Number of contour energy points where single-site CPA was solved.
    pub points_evaluated: usize,
    /// Maximum CPA inner iterations observed across the contour.
    pub max_cpa_iterations: usize,
    /// Maximum `t_residual_inf` across all contour points.
    pub max_cpa_t_residual: f64,
    /// Maximum `tau_residual_inf` across all contour points.
    pub max_cpa_tau_residual: f64,
    /// True if ANY contour point hit the CPA iteration cap without converging.
    pub any_capped: bool,
    /// True if ANY contour point produced a non-finite t-matrix, tau, or residual.
    pub any_nonfinite: bool,
}

impl CpaContourSummary {
    /// Pure-metal summary (no CPA inner loop executed).
    pub const fn pure_metal() -> Self {
        Self {
            points_evaluated: 0,
            max_cpa_iterations: 0,
            max_cpa_t_residual: 0.0,
            max_cpa_tau_residual: 0.0,
            any_capped: false,
            any_nonfinite: false,
        }
    }

    pub fn is_finite(&self) -> bool {
        !self.any_nonfinite
            && self.max_cpa_t_residual.is_finite()
            && self.max_cpa_tau_residual.is_finite()
    }
}

/// Complete residual vector recorded for each SCF step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KkrScfResiduals {
    /// `|E_k - E_{k-1}|` in Hartree (`None` on initial/zeroth state before any step).
    pub energy_diff_ha: Option<f64>,
    /// Absolute charge neutrality error `|sum_a c_a (N_core,a + N_val,a) - sum_a c_a Z_a|`.
    pub charge_neutrality_err: f64,
    /// RMS valence radial density change across components (`Bohr^-3`).
    pub density_rms: f64,
    /// RMS radial potential difference `||V_out - V_in||_rms` across components (Hartree).
    pub potential_rms_ha: f64,
    /// Maximum CPA t-matrix infinity residual across contour (`0.0` for pure metal).
    pub max_cpa_t_residual: f64,
    /// Maximum CPA tau-matrix infinity residual across contour (`0.0` for pure metal).
    pub max_cpa_tau_residual: f64,
}

impl KkrScfResiduals {
    pub fn is_finite(&self) -> bool {
        self.energy_diff_ha.is_none_or(f64::is_finite)
            && self.charge_neutrality_err.is_finite()
            && self.density_rms.is_finite()
            && self.potential_rms_ha.is_finite()
            && self.max_cpa_t_residual.is_finite()
            && self.max_cpa_tau_residual.is_finite()
    }

    /// True if all convergence thresholds in `tol` are simultaneously satisfied.
    pub fn satisfies(&self, tol: &KkrScfTolerances) -> bool {
        let Some(de) = self.energy_diff_ha else {
            return false;
        };
        self.is_finite()
            && de <= tol.energy_tol_ha
            && self.charge_neutrality_err <= tol.charge_tol
            && self.potential_rms_ha <= tol.potential_rms_tol_ha
            && self.max_cpa_t_residual <= tol.cpa_tol
            && self.max_cpa_tau_residual <= tol.cpa_tol
    }
}

/// Per-component radial ASA state persisted across SCF iterations and checkpoints.
#[derive(Clone, Debug, PartialEq)]
pub struct KkrScfComponentState {
    /// Species identifier (e.g. `"Al"`, `"A"`, `"B"`).
    pub label: String,
    /// Atomic site concentration `c_alpha in (0, 1]`; sum across components equals `1.0`.
    pub concentration: f64,
    /// Nuclear charge `Z` in elementary charge units (`>= 0.0`; `0.0` permitted for free-electron fixtures).
    pub atomic_number_z: f64,
    /// Fixed core electron count integrated over the ASA sphere.
    pub core_electrons: f64,
    /// Radial mesh points `r` in Bohr (strictly increasing, ending at `R_WS`).
    pub r_bohr: Vec<f64>,
    /// Current input total spherical ASA potential `V_in(r)` in Hartree.
    pub v_in_ha: Vec<f64>,
    /// Output total spherical ASA potential `V_out(r)` produced by Hartree+XC update (Hartree).
    pub v_out_ha: Vec<f64>,
    /// Spherical valence electron density `n_val(r)` (`Bohr^-3`, `int 4 pi r^2 n_val dr = valence_electrons`).
    pub n_val_r: Vec<f64>,
    /// Spherical core electron density `n_core(r)` (`Bohr^-3`, `int 4 pi r^2 n_core dr = core_electrons`).
    pub n_core_r: Vec<f64>,
    /// Integrated valence electron count inside the ASA sphere.
    pub valence_electrons: f64,
}

impl KkrScfComponentState {
    /// Check array lengths and finiteness of all scalar and radial quantities.
    pub fn validate(&self) -> Result<(), KkrScfError> {
        let n = self.r_bohr.len();
        if n < 2 {
            return Err(KkrScfError::InvalidState(format!(
                "component '{}' radial mesh must have >= 2 points, got {n}",
                self.label
            )));
        }
        if self.v_in_ha.len() != n
            || self.v_out_ha.len() != n
            || self.n_val_r.len() != n
            || self.n_core_r.len() != n
        {
            return Err(KkrScfError::InvalidState(format!(
                "component '{}' radial array length mismatch (r={n}, v_in={}, v_out={}, n_val={}, n_core={})",
                self.label,
                self.v_in_ha.len(),
                self.v_out_ha.len(),
                self.n_val_r.len(),
                self.n_core_r.len()
            )));
        }
        if !self.concentration.is_finite() || self.concentration <= 0.0 || self.concentration > 1.0
        {
            return Err(KkrScfError::InvalidState(format!(
                "component '{}' concentration must be finite in (0, 1], got {}",
                self.label, self.concentration
            )));
        }
        if !self.atomic_number_z.is_finite()
            || self.atomic_number_z < 0.0
            || !self.core_electrons.is_finite()
            || self.core_electrons < 0.0
            || !self.valence_electrons.is_finite()
        {
            return Err(KkrScfError::NonFiniteState(format!(
                "component '{}' has invalid or non-finite charge metadata",
                self.label
            )));
        }
        for (name, slice) in [
            ("r_bohr", &self.r_bohr),
            ("v_in_ha", &self.v_in_ha),
            ("v_out_ha", &self.v_out_ha),
            ("n_val_r", &self.n_val_r),
            ("n_core_r", &self.n_core_r),
        ] {
            if slice.iter().any(|v| !v.is_finite()) {
                return Err(KkrScfError::NonFiniteState(format!(
                    "component '{}' array {name} contains non-finite value",
                    self.label
                )));
            }
        }
        for pair in self.r_bohr.windows(2) {
            if pair[0] < 0.0 || pair[1] <= pair[0] {
                return Err(KkrScfError::InvalidState(format!(
                    "component '{}' r_bohr must be non-negative and strictly increasing",
                    self.label
                )));
            }
        }
        Ok(())
    }
}

/// Last accepted transactional KKR-ASA SCF state.
#[derive(Clone, Debug, PartialEq)]
pub struct KkrScfAcceptedState {
    /// Format schema version (`KKR_SCF_STATE_SCHEMA_VERSION`).
    pub schema_version: u32,
    /// Completed SCF iteration index (`0` = initial uniterated state).
    pub iteration: usize,
    /// Fermi energy `E_F` in Hartree relative to `v_mtz_ha`.
    pub e_fermi_ha: f64,
    /// Muffin-tin / ASA sphere zero potential `V_MTZ` in Hartree.
    pub v_mtz_ha: f64,
    /// Total ASA energy per site in Hartree.
    pub total_energy_ha: f64,
    /// Residuals at this accepted iteration.
    pub residuals: KkrScfResiduals,
    /// Per-component potentials and radial charge densities.
    pub components: Vec<KkrScfComponentState>,
    /// True only when all convergence tolerances were met and verified.
    pub converged: bool,
    /// Optional persisted angular-momentum cutoff `lmax` (`None` on legacy v1 checkpoints).
    pub lmax: Option<usize>,
    /// Optional persisted k-mesh dimensions `[nk1, nk2, nk3]` (`None` on legacy v1 checkpoints).
    pub k_mesh: Option<[usize; 3]>,
}

impl KkrScfAcceptedState {
    /// Validate structural integrity, concentration sum, and finiteness.
    pub fn validate(&self) -> Result<(), KkrScfError> {
        if self.schema_version != KKR_SCF_STATE_SCHEMA_VERSION {
            return Err(KkrScfError::CheckpointCorrupt(format!(
                "unsupported KKR SCF state schema_version={}, expected {}",
                self.schema_version, KKR_SCF_STATE_SCHEMA_VERSION
            )));
        }
        if let Some(k_mesh) = self.k_mesh
            && k_mesh.contains(&0)
        {
            return Err(KkrScfError::CheckpointCorrupt(format!(
                "persisted k_mesh dimensions must all be >= 1, got {k_mesh:?}"
            )));
        }
        if !self.e_fermi_ha.is_finite()
            || !self.v_mtz_ha.is_finite()
            || !self.total_energy_ha.is_finite()
            || !self.residuals.is_finite()
        {
            return Err(KkrScfError::NonFiniteState(
                "accepted SCF state contains non-finite scalar or residual".into(),
            ));
        }
        if self.components.is_empty() {
            return Err(KkrScfError::InvalidState(
                "SCF state must have at least one component".into(),
            ));
        }
        let mut c_sum = 0.0;
        for comp in &self.components {
            comp.validate()?;
            c_sum += comp.concentration;
        }
        if (c_sum - 1.0).abs() > 1e-12 {
            return Err(KkrScfError::InvalidState(format!(
                "component concentrations must sum to 1.0, got {c_sum:.15}"
            )));
        }
        Ok(())
    }
}

/// Candidate step produced by the physics backend (`Workstream B`) and audited by
/// the SCF controller (`Workstream C`) before transactional commit.
#[derive(Clone, Debug, PartialEq)]
pub struct KkrScfStepProposal {
    /// Proposed next accepted state (contains mixed `v_in_ha` for the following step,
    /// unmixed `v_out_ha`, updated `n_val_r`, `e_fermi_ha`, `total_energy_ha`, and residuals).
    pub next_state: KkrScfAcceptedState,
    /// Contour-wide CPA convergence summary (audited strictly before accepting the step).
    pub cpa_summary: CpaContourSummary,
}

/// Per-iteration history record retained in memory by the SCF driver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KkrScfHistoryEntry {
    pub iteration: usize,
    pub e_fermi_ha: f64,
    pub total_energy_ha: f64,
    pub residuals: KkrScfResiduals,
    pub cpa_summary: CpaContourSummary,
    /// Number of outer-SCF damping retries executed before this step was accepted (`0` on clean step).
    pub damping_retries: usize,
    /// Effective mixing parameter `beta` active on the accepted attempt (`None` if unreported).
    pub effective_mixing_beta: Option<f64>,
}

/// Completed converged SCF result returned ONLY when all convergence and CPA
/// invariants passed and the final accepted state was committed.
#[derive(Clone, Debug, PartialEq)]
pub struct KkrScfOutcome {
    pub final_state: KkrScfAcceptedState,
    pub history: Vec<KkrScfHistoryEntry>,
    pub resumed_from_iteration: Option<usize>,
    /// Total outer-SCF damping retries executed across all accepted iterations (`0` by default).
    pub total_damping_retries: usize,
}

/// Policy governing composition continuation from legacy v1 checkpoints that omit
/// persisted `lmax` / `k_mesh` metadata.
///
/// Default is strict (`allow_legacy_missing_grid_metadata = false`): legacy checkpoints
/// missing persisted `lmax` or `k_mesh` are rejected fail-closed for composition continuation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KkrContinuationPolicy {
    /// Opt-in flag allowing continuation from a legacy v1 checkpoint missing `lmax`/`k_mesh`.
    /// Even when `true`, any `lmax`/`k_mesh` that IS present in the checkpoint is still
    /// strictly compared against the target configuration.
    pub allow_legacy_missing_grid_metadata: bool,
}

/// Audit report returned by continuation compatibility validation so callers record an
/// explicit provenance flag whenever legacy grid metadata validation was bypassed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ContinuationCompatibilityReport {
    /// True ONLY when `allow_legacy_missing_grid_metadata == true` bypassed missing `lmax`
    /// and/or `k_mesh` fields on a legacy v1 checkpoint.
    pub legacy_grid_metadata_bypassed: bool,
}

/// Fail-closed outer-SCF anomaly guard thresholds enforced before accepting or committing
/// any proposed SCF iteration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KkrScfAnomalyConfig {
    /// Maximum permitted single-step Fermi-level jump `|E_F(iter) - E_F(iter-1)|` in Hartree
    /// (default: `Some(2.0)`).
    pub max_e_fermi_step_ha: Option<f64>,
    /// Minimum permitted integrated valence electron count per component whenever
    /// `Z - core_electrons > min_species_valence_electrons` (default: `1e-4`).
    pub min_species_valence_electrons: f64,
    /// Optional maximum permitted single-step per-component valence electron jump
    /// `|N_val(iter) - N_val(iter-1)|` (default: `None`).
    pub max_species_valence_jump: Option<f64>,
}

impl Default for KkrScfAnomalyConfig {
    fn default() -> Self {
        Self {
            max_e_fermi_step_ha: Some(2.0),
            min_species_valence_electrons: 1e-4,
            max_species_valence_jump: None,
        }
    }
}

impl KkrScfAnomalyConfig {
    /// Validate anomaly guard thresholds fail-closed.
    pub fn validate(&self) -> Result<(), KkrScfError> {
        if let Some(limit) = self.max_e_fermi_step_ha
            && (!limit.is_finite() || limit <= 0.0)
        {
            return Err(KkrScfError::InvalidConfig(format!(
                "max_e_fermi_step_ha must be finite and > 0, got {limit}"
            )));
        }
        if !self.min_species_valence_electrons.is_finite()
            || self.min_species_valence_electrons < 0.0
        {
            return Err(KkrScfError::InvalidConfig(format!(
                "min_species_valence_electrons must be finite and >= 0, got {}",
                self.min_species_valence_electrons
            )));
        }
        if let Some(jump) = self.max_species_valence_jump
            && (!jump.is_finite() || jump <= 0.0)
        {
            return Err(KkrScfError::InvalidConfig(format!(
                "max_species_valence_jump must be finite and > 0, got {jump}"
            )));
        }
        Ok(())
    }
}

/// Deterministic bounded opt-in outer-SCF damping retry configuration.
///
/// Default sets `max_retries_per_step = 0` (zero retries, bit-for-bit identical to existing
/// strict fail-closed behavior).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KkrDampingRetryConfig {
    /// Maximum damped retries per outer SCF iteration (`0` = disabled by default).
    pub max_retries_per_step: usize,
    /// Multiplicative factor in `(0, 1)` applied to mixing `beta` on each retry (default `0.5`).
    pub damping_factor: f64,
    /// Lower floor on damped mixing parameter `beta > 0` (default `1e-3`).
    pub min_mixing_beta: f64,
}

impl Default for KkrDampingRetryConfig {
    fn default() -> Self {
        Self {
            max_retries_per_step: 0,
            damping_factor: 0.5,
            min_mixing_beta: 1e-3,
        }
    }
}

impl KkrDampingRetryConfig {
    /// Validate damping retry configuration fail-closed.
    pub fn validate(&self) -> Result<(), KkrScfError> {
        if !self.damping_factor.is_finite()
            || self.damping_factor <= 0.0
            || self.damping_factor >= 1.0
        {
            return Err(KkrScfError::InvalidConfig(format!(
                "damping_factor must be finite and strictly in (0, 1), got {}",
                self.damping_factor
            )));
        }
        if !self.min_mixing_beta.is_finite() || self.min_mixing_beta <= 0.0 {
            return Err(KkrScfError::InvalidConfig(format!(
                "min_mixing_beta must be finite and > 0, got {}",
                self.min_mixing_beta
            )));
        }
        Ok(())
    }
}

/// Physics step evaluator implemented by Workstream B and mocked by Workstream C tests.
pub trait KkrScfStepEvaluator {
    fn evaluate_step(
        &mut self,
        iteration: usize,
        current: &KkrScfAcceptedState,
    ) -> Result<KkrScfStepProposal, KkrScfError>;

    /// Restore or reset internal mixer/audit state to `accepted` after a rejected trial step
    /// so rejected trial potentials never poison subsequent retries or iterations.
    fn rollback_to_accepted(&mut self, _accepted: &KkrScfAcceptedState) {}

    /// Temporarily override the active mixing parameter `beta` for a bounded damped retry
    /// (`None` restores the configured base `beta`).
    fn set_mixing_beta_override(&mut self, _beta: Option<f64>) -> Result<(), KkrScfError> {
        Ok(())
    }

    /// Return the evaluator's currently active mixing parameter `beta` (`None` if not applicable).
    fn current_mixing_beta(&self) -> Option<f64> {
        None
    }
}

/// Transactional checkpoint persistence implemented in `dft-cli` (Workstream C)
/// and mocked/no-oped in `dft-physics` unit tests.
pub trait KkrScfCheckpointStore {
    /// Load the last atomically committed accepted state, if present.
    fn load_last_accepted(&self) -> Result<Option<KkrScfAcceptedState>, KkrScfError>;

    /// Atomically commit `state` as the new last accepted state.
    /// On error, any previously committed state must remain intact.
    fn commit_accepted(&mut self, state: &KkrScfAcceptedState) -> Result<(), KkrScfError>;
}

/// Typed fail-closed error hierarchy for KKR-ASA / CPA SCF.
#[derive(Debug, Error)]
pub enum KkrScfError {
    #[error("KKR SCF invalid configuration: {0}")]
    InvalidConfig(String),
    #[error("KKR SCF invalid state: {0}")]
    InvalidState(String),
    #[error("KKR SCF non-finite state rejected: {0}")]
    NonFiniteState(String),
    #[error("KKR SCF physics error: {0}")]
    Physics(#[from] KkrError),
    #[error(
        "KKR SCF step {iteration} rejected due to CPA failure (capped={any_capped}, nonfinite={any_nonfinite}, max_t_res={max_cpa_t_residual:.3e}, max_tau_res={max_cpa_tau_residual:.3e}, tol={cpa_tol:.3e})"
    )]
    CpaStepRejected {
        iteration: usize,
        any_capped: bool,
        any_nonfinite: bool,
        max_cpa_t_residual: f64,
        max_cpa_tau_residual: f64,
        cpa_tol: f64,
    },
    #[error(
        "KKR SCF did not converge within {max_iterations} iterations (last_accepted_iter={last_accepted_iteration}, dE={energy_diff_ha:?}, dQ={charge_neutrality_err:.3e}, dV_rms={potential_rms_ha:.3e})"
    )]
    NotConverged {
        max_iterations: usize,
        last_accepted_iteration: usize,
        energy_diff_ha: Option<f64>,
        charge_neutrality_err: f64,
        potential_rms_ha: f64,
    },
    #[error("KKR SCF checkpoint I/O failure: {0}")]
    CheckpointIo(String),
    #[error("KKR SCF checkpoint corrupt or incompatible: {0}")]
    CheckpointCorrupt(String),
    #[error(
        "KKR SCF continuation checkpoint missing persisted lmax/k_mesh metadata (legacy v1 checkpoint): {0}"
    )]
    ContinuationLegacyMetadataMissing(String),
    #[error(
        "KKR SCF step {iteration} rejected due to Fermi-level spike (prev={prev_e_fermi_ha:.6e} Ha, proposed={proposed_e_fermi_ha:.6e} Ha, |dE_F|={delta_ha:.6e} > limit={limit_ha:.6e} Ha)"
    )]
    FermiLevelSpike {
        iteration: usize,
        prev_e_fermi_ha: f64,
        proposed_e_fermi_ha: f64,
        delta_ha: f64,
        limit_ha: f64,
    },
    #[error(
        "KKR SCF step {iteration} rejected due to species charge collapse on component '{label}': {reason}"
    )]
    SpeciesChargeCollapse {
        iteration: usize,
        label: String,
        reason: String,
    },
    #[error("KKR SCF unsupported feature or combination: {0}")]
    Unsupported(String),
}

impl KkrScfError {
    /// True if this error represents a retryable outer-SCF numerical step anomaly (CPA
    /// non-convergence, non-finite residual/state, Fermi-level spike, species charge collapse,
    /// or negative radial density) rather than a structural/config/checkpoint error.
    pub fn is_retryable_step_anomaly(&self) -> bool {
        match self {
            Self::CpaStepRejected { .. }
            | Self::NonFiniteState(_)
            | Self::FermiLevelSpike { .. }
            | Self::SpeciesChargeCollapse { .. } => true,
            Self::Physics(
                KkrError::CpaNotConverged { .. }
                | KkrError::NonFinite(_)
                | KkrError::CausalityViolation(_),
            ) => true,
            Self::InvalidState(msg) => msg.contains("negative radial density"),
            Self::InvalidConfig(_)
            | Self::Physics(_)
            | Self::NotConverged { .. }
            | Self::CheckpointIo(_)
            | Self::CheckpointCorrupt(_)
            | Self::ContinuationLegacyMetadataMissing(_)
            | Self::Unsupported(_) => false,
        }
    }
}
