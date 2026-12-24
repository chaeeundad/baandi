//! Pure SCF control, CPA contour audit, and transactional verification driver
//! for experimental nonmagnetic fixed-lattice KKR-ASA / single-site CPA SCF
//! (Workstream C, Issue #221).
//!
//! Contains pure domain control logic with no serialization or file I/O
//! dependencies (ADR 0017 / `ownership.toml`). Transactional file persistence
//! lives in `dft_cli::kkr_checkpoint`.

pub use crate::kkr::scf_contract::{ContinuationCompatibilityReport, KkrContinuationPolicy};
use crate::kkr::scf_contract::{
    CpaContourSummary, KKR_SCF_STATE_SCHEMA_VERSION, KkrDampingRetryConfig, KkrScfAcceptedState,
    KkrScfAnomalyConfig, KkrScfCheckpointStore, KkrScfComponentState, KkrScfError,
    KkrScfHistoryEntry, KkrScfOutcome, KkrScfResiduals, KkrScfStepEvaluator, KkrScfTolerances,
};
use crate::kkr::w2_contract::KkrCheckpointPhysicsFingerprint;

/// Tolerance for verifying static metadata invariance (concentration, Z, core electrons,
/// radial grid coordinates) across SCF steps and checkpoint resumes.
const STATE_COMPAT_TOL: f64 = 1e-12;

/// Hard lower bound on radial charge densities `n_val(r)` and `n_core(r)` in `Bohr^-3`.
/// Any point below `-1e-10 Bohr^-3` is rejected fail-closed before checkpoint commit.
pub const MAX_ALLOWED_NEGATIVE_DENSITY_BOHR3: f64 = -1e-10;

/// Per-component structural metadata validated when continuing an alloy SCF calculation
/// from a converged neighboring-composition checkpoint.
#[derive(Clone, Debug, PartialEq)]
pub struct KkrContinuationComponentMeta {
    pub label: String,
    pub atomic_number_z: f64,
    pub core_electrons: f64,
    pub concentration: f64,
    pub r_bohr: Vec<f64>,
}

impl KkrContinuationComponentMeta {
    /// Extract component structural metadata directly from an accepted SCF state.
    pub fn from_state(state: &KkrScfAcceptedState) -> Vec<Self> {
        state
            .components
            .iter()
            .map(|c| Self {
                label: c.label.clone(),
                atomic_number_z: c.atomic_number_z,
                core_electrons: c.core_electrons,
                concentration: c.concentration,
                r_bohr: c.r_bohr.clone(),
            })
            .collect()
    }
}

/// Structural and basis metadata validated when seeding a neighboring-composition
/// alloy calculation from a converged checkpoint (`continuation_checkpoint`).
///
/// Requires matching `valence_relativity`, `xc_functional`, `core_mode`, `electrostatics`,
/// `lmax` (when present on both sides), `k_mesh` (when present on both sides), radial mesh,
/// component labels, atomic numbers, and core electron counts, while explicitly allowing
/// component concentrations to differ (`c_i > 0`, `sum c_i == 1.0`).
#[derive(Clone, Debug, PartialEq)]
pub struct KkrContinuationMeta {
    pub lmax: Option<usize>,
    pub k_mesh: Option<[usize; 3]>,
    pub components: Vec<KkrContinuationComponentMeta>,
}

impl KkrContinuationMeta {
    /// Extract continuation metadata directly from an accepted SCF state, reading persisted
    /// `state.lmax` and `state.k_mesh` directly.
    pub fn from_state(state: &KkrScfAcceptedState) -> Self {
        Self {
            lmax: state.lmax,
            k_mesh: state.k_mesh,
            components: KkrContinuationComponentMeta::from_state(state),
        }
    }

    /// Build continuation metadata from an accepted SCF state with explicit `lmax`/`k_mesh`
    /// locks (for example, when constructing the target metadata from a new input deck).
    pub fn from_state_with_grid(
        state: &KkrScfAcceptedState,
        lmax: Option<usize>,
        k_mesh: Option<[usize; 3]>,
    ) -> Self {
        Self {
            lmax,
            k_mesh,
            components: KkrContinuationComponentMeta::from_state(state),
        }
    }
}

/// Verify fail-closed that a converged checkpoint `(ckpt_fp, ckpt_meta)` is structurally
/// and physically compatible for composition continuation into `(target_fp, target_meta)`
/// using the **default strict** [`KkrContinuationPolicy`] (`allow_legacy_missing_grid_metadata = false`).
pub fn verify_continuation_compatibility(
    ckpt_fp: &KkrCheckpointPhysicsFingerprint,
    target_fp: &KkrCheckpointPhysicsFingerprint,
    ckpt_meta: &KkrContinuationMeta,
    target_meta: &KkrContinuationMeta,
) -> Result<(), KkrScfError> {
    let _ = verify_continuation_compatibility_with_policy(
        ckpt_fp,
        target_fp,
        ckpt_meta,
        target_meta,
        KkrContinuationPolicy::default(),
    )?;
    Ok(())
}

/// Verify fail-closed that a converged checkpoint `(ckpt_fp, ckpt_meta)` is structurally
/// and physically compatible for composition continuation into `(target_fp, target_meta)`
/// under an explicit [`KkrContinuationPolicy`].
///
/// - Strict `resume` (`verify_state_compatibility`) remains unchanged and still rejects
///   concentration differences.
/// - When `ckpt_meta.lmax` or `ckpt_meta.k_mesh` IS present, mismatches against `target_meta`
///   are ALWAYS rejected fail-closed (even when `policy.allow_legacy_missing_grid_metadata == true`).
/// - When `target_meta` specifies `lmax` or `k_mesh` and the checkpoint omits it (legacy v1
///   checkpoint), fails closed with [`KkrScfError::ContinuationLegacyMetadataMissing`] unless
///   `policy.allow_legacy_missing_grid_metadata == true`, in which case the returned
///   [`ContinuationCompatibilityReport`] sets `legacy_grid_metadata_bypassed = true`.
pub fn verify_continuation_compatibility_with_policy(
    ckpt_fp: &KkrCheckpointPhysicsFingerprint,
    target_fp: &KkrCheckpointPhysicsFingerprint,
    ckpt_meta: &KkrContinuationMeta,
    target_meta: &KkrContinuationMeta,
    policy: KkrContinuationPolicy,
) -> Result<ContinuationCompatibilityReport, KkrScfError> {
    if !ckpt_fp.matches(target_fp) {
        return Err(KkrScfError::CheckpointCorrupt(format!(
            "continuation checkpoint physics fingerprint mismatch: checkpoint (rel={}, xc={}, core={}, elec={}) != target (rel={}, xc={}, core={}, elec={})",
            ckpt_fp.valence_relativity,
            ckpt_fp.xc_functional,
            ckpt_fp.core_mode,
            ckpt_fp.electrostatics_model,
            target_fp.valence_relativity,
            target_fp.xc_functional,
            target_fp.core_mode,
            target_fp.electrostatics_model
        )));
    }
    let mut legacy_grid_metadata_bypassed = false;
    match (ckpt_meta.lmax, target_meta.lmax) {
        (Some(a), Some(b)) if a != b => {
            return Err(KkrScfError::CheckpointCorrupt(format!(
                "continuation checkpoint lmax mismatch: checkpoint {a} != target {b}"
            )));
        }
        (None, Some(b)) => {
            if !policy.allow_legacy_missing_grid_metadata {
                return Err(KkrScfError::ContinuationLegacyMetadataMissing(format!(
                    "checkpoint omits persisted lmax (target lmax={b}); re-run with a newer checkpoint or explicitly opt in to allow_legacy_continuation_metadata"
                )));
            }
            legacy_grid_metadata_bypassed = true;
        }
        _ => {}
    }
    match (ckpt_meta.k_mesh, target_meta.k_mesh) {
        (Some(a), Some(b)) if a != b => {
            return Err(KkrScfError::CheckpointCorrupt(format!(
                "continuation checkpoint k_mesh mismatch: checkpoint {a:?} != target {b:?}"
            )));
        }
        (None, Some(b)) => {
            if !policy.allow_legacy_missing_grid_metadata {
                return Err(KkrScfError::ContinuationLegacyMetadataMissing(format!(
                    "checkpoint omits persisted k_mesh (target k_mesh={b:?}); re-run with a newer checkpoint or explicitly opt in to allow_legacy_continuation_metadata"
                )));
            }
            legacy_grid_metadata_bypassed = true;
        }
        _ => {}
    }
    if ckpt_meta.components.is_empty() || target_meta.components.is_empty() {
        return Err(KkrScfError::CheckpointCorrupt(
            "continuation requires at least one component".into(),
        ));
    }
    if ckpt_meta.components.len() != target_meta.components.len() {
        return Err(KkrScfError::CheckpointCorrupt(format!(
            "continuation component count mismatch: checkpoint {} != target {}",
            ckpt_meta.components.len(),
            target_meta.components.len()
        )));
    }

    let validate_concs = |comps: &[KkrContinuationComponentMeta],
                          who: &str|
     -> Result<(), KkrScfError> {
        let mut sum = 0.0_f64;
        for comp in comps {
            if !comp.concentration.is_finite()
                || comp.concentration <= 0.0
                || comp.concentration > 1.0
            {
                return Err(KkrScfError::CheckpointCorrupt(format!(
                    "continuation {who} component '{}' concentration must be finite in (0, 1], got {}",
                    comp.label, comp.concentration
                )));
            }
            sum += comp.concentration;
        }
        if (sum - 1.0).abs() > STATE_COMPAT_TOL {
            return Err(KkrScfError::CheckpointCorrupt(format!(
                "continuation {who} concentrations must sum to 1.0, got {sum:.15}"
            )));
        }
        Ok(())
    };
    validate_concs(&ckpt_meta.components, "checkpoint")?;
    validate_concs(&target_meta.components, "target")?;

    for (idx, (ck, tg)) in ckpt_meta
        .components
        .iter()
        .zip(target_meta.components.iter())
        .enumerate()
    {
        if ck.label != tg.label {
            return Err(KkrScfError::CheckpointCorrupt(format!(
                "continuation component[{idx}] label mismatch: checkpoint '{}' != target '{}'",
                ck.label, tg.label
            )));
        }
        if (ck.atomic_number_z - tg.atomic_number_z).abs() > STATE_COMPAT_TOL {
            return Err(KkrScfError::CheckpointCorrupt(format!(
                "continuation component '{}' atomic_number_z mismatch: checkpoint {} != target {}",
                ck.label, ck.atomic_number_z, tg.atomic_number_z
            )));
        }
        if (ck.core_electrons - tg.core_electrons).abs() > STATE_COMPAT_TOL {
            return Err(KkrScfError::CheckpointCorrupt(format!(
                "continuation component '{}' core_electrons mismatch: checkpoint {} != target {}",
                ck.label, ck.core_electrons, tg.core_electrons
            )));
        }
        if ck.r_bohr.len() != tg.r_bohr.len() {
            return Err(KkrScfError::CheckpointCorrupt(format!(
                "continuation component '{}' radial mesh length mismatch: checkpoint {} != target {}",
                ck.label,
                ck.r_bohr.len(),
                tg.r_bohr.len()
            )));
        }
        for (j, (&rc, &rt)) in ck.r_bohr.iter().zip(tg.r_bohr.iter()).enumerate() {
            if !rc.is_finite() || !rt.is_finite() || (rc - rt).abs() > STATE_COMPAT_TOL {
                return Err(KkrScfError::CheckpointCorrupt(format!(
                    "continuation component '{}' radial mesh mismatch at index {j}: checkpoint {rc:.15e} != target {rt:.15e}",
                    ck.label
                )));
            }
        }
    }

    Ok(ContinuationCompatibilityReport {
        legacy_grid_metadata_bypassed,
    })
}

/// Validate a converged neighboring-composition checkpoint under the default strict
/// [`KkrContinuationPolicy`] and build a fresh iteration-`0` initial [`KkrScfAcceptedState`].
pub fn seed_state_from_continuation(
    converged_ckpt: &KkrScfAcceptedState,
    ckpt_fp: &KkrCheckpointPhysicsFingerprint,
    ckpt_meta: &KkrContinuationMeta,
    target_fp: &KkrCheckpointPhysicsFingerprint,
    target_meta: &KkrContinuationMeta,
) -> Result<KkrScfAcceptedState, KkrScfError> {
    let (seeded, _) = seed_state_from_continuation_with_policy(
        converged_ckpt,
        ckpt_fp,
        ckpt_meta,
        target_fp,
        target_meta,
        KkrContinuationPolicy::default(),
    )?;
    Ok(seeded)
}

/// Validate a converged neighboring-composition checkpoint under an explicit
/// [`KkrContinuationPolicy`] and build a fresh iteration-`0` initial [`KkrScfAcceptedState`]
/// seeded with the checkpoint's potentials, densities, and `E_F` / `V_MTZ`, updated to the
/// target component concentrations and persisted `lmax` / `k_mesh`.
pub fn seed_state_from_continuation_with_policy(
    converged_ckpt: &KkrScfAcceptedState,
    ckpt_fp: &KkrCheckpointPhysicsFingerprint,
    ckpt_meta: &KkrContinuationMeta,
    target_fp: &KkrCheckpointPhysicsFingerprint,
    target_meta: &KkrContinuationMeta,
    policy: KkrContinuationPolicy,
) -> Result<(KkrScfAcceptedState, ContinuationCompatibilityReport), KkrScfError> {
    if !converged_ckpt.converged {
        return Err(KkrScfError::CheckpointCorrupt(format!(
            "continuation_checkpoint requires a converged checkpoint (got converged=false at iteration {})",
            converged_ckpt.iteration
        )));
    }
    converged_ckpt.validate()?;
    validate_non_negative_densities(converged_ckpt, "continuation checkpoint")?;
    let report = verify_continuation_compatibility_with_policy(
        ckpt_fp,
        target_fp,
        ckpt_meta,
        target_meta,
        policy,
    )?;

    let actual_meta =
        KkrContinuationMeta::from_state_with_grid(converged_ckpt, ckpt_meta.lmax, ckpt_meta.k_mesh);
    if actual_meta.components.len() != ckpt_meta.components.len() {
        return Err(KkrScfError::CheckpointCorrupt(
            "continuation checkpoint metadata component count does not match checkpoint state"
                .into(),
        ));
    }
    for (idx, (act, decl)) in actual_meta
        .components
        .iter()
        .zip(ckpt_meta.components.iter())
        .enumerate()
    {
        if act.label != decl.label
            || (act.concentration - decl.concentration).abs() > STATE_COMPAT_TOL
            || (act.atomic_number_z - decl.atomic_number_z).abs() > STATE_COMPAT_TOL
            || (act.core_electrons - decl.core_electrons).abs() > STATE_COMPAT_TOL
            || act.r_bohr.len() != decl.r_bohr.len()
        {
            return Err(KkrScfError::CheckpointCorrupt(format!(
                "continuation checkpoint metadata mismatch at component[{idx}]"
            )));
        }
    }

    let mut seeded_components = Vec::with_capacity(converged_ckpt.components.len());
    for (ck_comp, tg_meta) in converged_ckpt
        .components
        .iter()
        .zip(target_meta.components.iter())
    {
        seeded_components.push(KkrScfComponentState {
            label: ck_comp.label.clone(),
            concentration: tg_meta.concentration,
            atomic_number_z: ck_comp.atomic_number_z,
            core_electrons: ck_comp.core_electrons,
            r_bohr: ck_comp.r_bohr.clone(),
            v_in_ha: ck_comp.v_in_ha.clone(),
            v_out_ha: ck_comp.v_out_ha.clone(),
            n_val_r: ck_comp.n_val_r.clone(),
            n_core_r: ck_comp.n_core_r.clone(),
            valence_electrons: ck_comp.valence_electrons,
        });
    }

    let seeded = KkrScfAcceptedState {
        schema_version: KKR_SCF_STATE_SCHEMA_VERSION,
        iteration: 0,
        e_fermi_ha: converged_ckpt.e_fermi_ha,
        v_mtz_ha: converged_ckpt.v_mtz_ha,
        total_energy_ha: 0.0,
        residuals: KkrScfResiduals {
            energy_diff_ha: None,
            charge_neutrality_err: 0.0,
            density_rms: 0.0,
            potential_rms_ha: 0.0,
            max_cpa_t_residual: 0.0,
            max_cpa_tau_residual: 0.0,
        },
        components: seeded_components,
        converged: false,
        lmax: target_meta.lmax.or(converged_ckpt.lmax),
        k_mesh: target_meta.k_mesh.or(converged_ckpt.k_mesh),
    };
    seeded.validate()?;
    Ok((seeded, report))
}

/// Fail-closed outer-SCF anomaly guard rejecting unphysical negative radial valence or core
/// electron densities below [`MAX_ALLOWED_NEGATIVE_DENSITY_BOHR3`] (`-1e-10 Bohr^-3`).
pub fn validate_non_negative_densities(
    state: &KkrScfAcceptedState,
    context: &str,
) -> Result<(), KkrScfError> {
    for comp in &state.components {
        for (array_name, values) in [("n_val_r", &comp.n_val_r), ("n_core_r", &comp.n_core_r)] {
            for (idx, &val) in values.iter().enumerate() {
                if !val.is_finite() {
                    return Err(KkrScfError::NonFiniteState(format!(
                        "{context} component '{}' has non-finite {array_name}[{idx}]",
                        comp.label
                    )));
                }
                if val < MAX_ALLOWED_NEGATIVE_DENSITY_BOHR3 {
                    return Err(KkrScfError::InvalidState(format!(
                        "{context} component '{}' has negative radial density {array_name}[{idx}]={val:.3e} < {MAX_ALLOWED_NEGATIVE_DENSITY_BOHR3:.1e} Bohr^-3",
                        comp.label
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Pure control and verification driver for experimental KKR-ASA / single-site CPA SCF.
///
/// Enforces fail-closed invariants on every proposed SCF step:
/// 1. Strict CPA contour audit: rejects the entire step with
///    [`KkrScfError::CpaStepRejected`] if any contour point was capped, non-finite,
///    or exceeded `tolerances.cpa_tol`, without updating `last_accepted` or committing.
/// 2. Strict state and residual audit: rejects any non-finite scalar/array or
///    structural incompatibility without mutating `last_accepted` or committing.
/// 3. Transactional checkpoint commit: commits the verified accepted state via
///    [`KkrScfCheckpointStore::commit_accepted`] BEFORE advancing `last_accepted`.
/// 4. Explicit non-convergence: returns [`KkrScfError::NotConverged`] when
///    `max_iterations` steps are exhausted without satisfying all tolerances.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KkrScfDriver {
    tolerances: KkrScfTolerances,
    resume: bool,
    anomaly_config: KkrScfAnomalyConfig,
    damping_retry: KkrDampingRetryConfig,
}

impl KkrScfDriver {
    /// Construct a validated KKR SCF control driver with default fail-closed anomaly guards
    /// and zero retries (`max_retries_per_step = 0`, bit-identical to existing behavior).
    pub fn new(tolerances: KkrScfTolerances, resume: bool) -> Result<Self, KkrScfError> {
        tolerances.validate()?;
        Ok(Self {
            tolerances,
            resume,
            anomaly_config: KkrScfAnomalyConfig::default(),
            damping_retry: KkrDampingRetryConfig::default(),
        })
    }

    /// Override outer-SCF anomaly guard thresholds fail-closed.
    pub fn with_anomaly_config(
        mut self,
        anomaly_config: KkrScfAnomalyConfig,
    ) -> Result<Self, KkrScfError> {
        anomaly_config.validate()?;
        self.anomaly_config = anomaly_config;
        Ok(self)
    }

    /// Configure opt-in bounded outer-SCF damping retries (`max_retries_per_step = 0` default).
    pub fn with_damping_retry_config(
        mut self,
        damping_retry: KkrDampingRetryConfig,
    ) -> Result<Self, KkrScfError> {
        damping_retry.validate()?;
        self.damping_retry = damping_retry;
        Ok(self)
    }

    #[inline]
    pub fn tolerances(&self) -> KkrScfTolerances {
        self.tolerances
    }

    #[inline]
    pub fn resume_enabled(&self) -> bool {
        self.resume
    }

    #[inline]
    pub fn anomaly_config(&self) -> KkrScfAnomalyConfig {
        self.anomaly_config
    }

    #[inline]
    pub fn damping_retry_config(&self) -> KkrDampingRetryConfig {
        self.damping_retry
    }

    /// Execute the audited KKR SCF loop starting from `initial_state` (or from the
    /// last atomically committed checkpoint in `store` when `resume == true`).
    pub fn run<E, S>(
        &self,
        initial_state: KkrScfAcceptedState,
        evaluator: &mut E,
        store: &mut S,
    ) -> Result<KkrScfOutcome, KkrScfError>
    where
        E: KkrScfStepEvaluator + ?Sized,
        S: KkrScfCheckpointStore + ?Sized,
    {
        self.tolerances.validate()?;
        self.anomaly_config.validate()?;
        self.damping_retry.validate()?;
        initial_state.validate()?;
        validate_non_negative_residuals(&initial_state.residuals, "initial state")?;
        validate_non_negative_densities(&initial_state, "initial state")?;

        let (mut last_accepted, resumed_from_iteration) = if self.resume {
            match store.load_last_accepted()? {
                Some(resumed) => {
                    resumed.validate()?;
                    validate_non_negative_residuals(&resumed.residuals, "resumed checkpoint")?;
                    validate_non_negative_densities(&resumed, "resumed checkpoint")?;
                    verify_state_compatibility(&initial_state, &resumed, true)?;
                    let from_iter = resumed.iteration;
                    (resumed, Some(from_iter))
                }
                None => (initial_state, None),
            }
        } else {
            (initial_state, None)
        };

        // If resuming from a checkpoint that already satisfies all current tolerances,
        // return it directly without executing redundant iterations.
        if resumed_from_iteration.is_some()
            && last_accepted.converged
            && last_accepted.residuals.satisfies(&self.tolerances)
        {
            return Ok(KkrScfOutcome {
                final_state: last_accepted,
                history: Vec::new(),
                resumed_from_iteration,
                total_damping_retries: 0,
            });
        }

        let mut history = Vec::new();
        let mut total_damping_retries = 0usize;

        for _ in 0..self.tolerances.max_iterations {
            let next_iter = last_accepted.iteration.checked_add(1).ok_or_else(|| {
                KkrScfError::InvalidState("SCF iteration counter overflowed".into())
            })?;

            evaluator.set_mixing_beta_override(None)?;

            let mut accepted_step: Option<(
                KkrScfAcceptedState,
                CpaContourSummary,
                usize,
                Option<f64>,
            )> = None;

            for attempt in 0..=self.damping_retry.max_retries_per_step {
                let eval_and_audit =
                    (|| -> Result<(KkrScfAcceptedState, CpaContourSummary), KkrScfError> {
                        let proposal = evaluator.evaluate_step(next_iter, &last_accepted)?;

                        // 1. Strict CPA contour audit before inspecting or committing state.
                        audit_cpa_summary(next_iter, &proposal.cpa_summary, &self.tolerances)?;

                        // 2. Strict state, residual, density non-negativity, anomaly, and structural audit.
                        let mut candidate = proposal.next_state;
                        candidate.validate()?;
                        validate_non_negative_residuals(&candidate.residuals, "proposed step")?;
                        validate_non_negative_densities(&candidate, "proposed step")?;

                        if candidate.iteration != next_iter {
                            return Err(KkrScfError::InvalidState(format!(
                                "proposed step iteration mismatch: expected {next_iter}, got {}",
                                candidate.iteration
                            )));
                        }
                        verify_state_compatibility(&last_accepted, &candidate, false)?;
                        audit_state_cpa_consistency(
                            next_iter,
                            &candidate.residuals,
                            &proposal.cpa_summary,
                            &self.tolerances,
                        )?;
                        audit_step_anomalies(
                            next_iter,
                            &last_accepted,
                            &candidate,
                            &self.anomaly_config,
                        )?;

                        if candidate.lmax.is_none() {
                            candidate.lmax = last_accepted.lmax;
                        }
                        if candidate.k_mesh.is_none() {
                            candidate.k_mesh = last_accepted.k_mesh;
                        }
                        Ok((candidate, proposal.cpa_summary))
                    })();

                match eval_and_audit {
                    Ok((candidate, cpa_summary)) => {
                        let effective_beta = evaluator.current_mixing_beta();
                        evaluator.set_mixing_beta_override(None)?;
                        accepted_step = Some((candidate, cpa_summary, attempt, effective_beta));
                        break;
                    }
                    Err(err) => {
                        // ALWAYS roll back evaluator mixer/audit state on any rejected trial step
                        // (even when max_retries_per_step == 0).
                        evaluator.rollback_to_accepted(&last_accepted);

                        let can_retry = attempt < self.damping_retry.max_retries_per_step
                            && err.is_retryable_step_anomaly();
                        if can_retry && let Some(cur_beta) = evaluator.current_mixing_beta() {
                            let next_beta = (cur_beta * self.damping_retry.damping_factor)
                                .max(self.damping_retry.min_mixing_beta);
                            if next_beta.is_finite() && next_beta < cur_beta - f64::EPSILON {
                                evaluator.set_mixing_beta_override(Some(next_beta))?;
                                continue;
                            }
                        }

                        let _ = evaluator.set_mixing_beta_override(None);
                        return Err(err);
                    }
                }
            }

            let (mut candidate, cpa_summary, damping_retries, effective_mixing_beta) =
                accepted_step.expect("retry loop either broke with accepted step or returned Err");

            // 3. Convergence check across all tolerances simultaneously.
            let converged = candidate.residuals.satisfies(&self.tolerances);
            candidate.converged = converged;

            // 4. Transactional commit BEFORE advancing `last_accepted`.
            if let Err(commit_err) = store.commit_accepted(&candidate) {
                evaluator.rollback_to_accepted(&last_accepted);
                return Err(commit_err);
            }

            total_damping_retries += damping_retries;
            history.push(KkrScfHistoryEntry {
                iteration: candidate.iteration,
                e_fermi_ha: candidate.e_fermi_ha,
                total_energy_ha: candidate.total_energy_ha,
                residuals: candidate.residuals,
                cpa_summary,
                damping_retries,
                effective_mixing_beta,
            });
            last_accepted = candidate;

            if last_accepted.converged {
                return Ok(KkrScfOutcome {
                    final_state: last_accepted,
                    history,
                    resumed_from_iteration,
                    total_damping_retries,
                });
            }
        }

        Err(KkrScfError::NotConverged {
            max_iterations: self.tolerances.max_iterations,
            last_accepted_iteration: last_accepted.iteration,
            energy_diff_ha: last_accepted.residuals.energy_diff_ha,
            charge_neutrality_err: last_accepted.residuals.charge_neutrality_err,
            potential_rms_ha: last_accepted.residuals.potential_rms_ha,
        })
    }

    /// Execute the audited KKR SCF loop starting from a converged neighboring-composition
    /// checkpoint under the default strict [`KkrContinuationPolicy`].
    #[allow(clippy::too_many_arguments)]
    pub fn run_from_continuation<E, S>(
        &self,
        converged_ckpt: &KkrScfAcceptedState,
        ckpt_fp: &KkrCheckpointPhysicsFingerprint,
        ckpt_meta: &KkrContinuationMeta,
        target_fp: &KkrCheckpointPhysicsFingerprint,
        target_meta: &KkrContinuationMeta,
        evaluator: &mut E,
        store: &mut S,
    ) -> Result<KkrScfOutcome, KkrScfError>
    where
        E: KkrScfStepEvaluator + ?Sized,
        S: KkrScfCheckpointStore + ?Sized,
    {
        let (outcome, _) = self.run_from_continuation_with_policy(
            converged_ckpt,
            ckpt_fp,
            ckpt_meta,
            target_fp,
            target_meta,
            KkrContinuationPolicy::default(),
            evaluator,
            store,
        )?;
        Ok(outcome)
    }

    /// Execute the audited KKR SCF loop starting from a converged neighboring-composition
    /// checkpoint under an explicit [`KkrContinuationPolicy`], returning both the converged
    /// [`KkrScfOutcome`] and [`ContinuationCompatibilityReport`].
    #[allow(clippy::too_many_arguments)]
    pub fn run_from_continuation_with_policy<E, S>(
        &self,
        converged_ckpt: &KkrScfAcceptedState,
        ckpt_fp: &KkrCheckpointPhysicsFingerprint,
        ckpt_meta: &KkrContinuationMeta,
        target_fp: &KkrCheckpointPhysicsFingerprint,
        target_meta: &KkrContinuationMeta,
        policy: KkrContinuationPolicy,
        evaluator: &mut E,
        store: &mut S,
    ) -> Result<(KkrScfOutcome, ContinuationCompatibilityReport), KkrScfError>
    where
        E: KkrScfStepEvaluator + ?Sized,
        S: KkrScfCheckpointStore + ?Sized,
    {
        if self.resume {
            return Err(KkrScfError::InvalidConfig(
                "cannot combine strict resume with continuation_checkpoint".into(),
            ));
        }
        let (seeded_initial, report) = seed_state_from_continuation_with_policy(
            converged_ckpt,
            ckpt_fp,
            ckpt_meta,
            target_fp,
            target_meta,
            policy,
        )?;
        let outcome = self.run(seeded_initial, evaluator, store)?;
        Ok((outcome, report))
    }
}

fn audit_step_anomalies(
    iteration: usize,
    prev: &KkrScfAcceptedState,
    candidate: &KkrScfAcceptedState,
    cfg: &KkrScfAnomalyConfig,
) -> Result<(), KkrScfError> {
    if let Some(limit_ha) = cfg.max_e_fermi_step_ha {
        let delta_ha = (candidate.e_fermi_ha - prev.e_fermi_ha).abs();
        if !delta_ha.is_finite() || delta_ha > limit_ha {
            return Err(KkrScfError::FermiLevelSpike {
                iteration,
                prev_e_fermi_ha: prev.e_fermi_ha,
                proposed_e_fermi_ha: candidate.e_fermi_ha,
                delta_ha,
                limit_ha,
            });
        }
    }

    for (prev_c, cand_c) in prev.components.iter().zip(candidate.components.iter()) {
        let neutral_valence = cand_c.atomic_number_z - cand_c.core_electrons;
        if neutral_valence > cfg.min_species_valence_electrons
            && cand_c.valence_electrons < cfg.min_species_valence_electrons
        {
            return Err(KkrScfError::SpeciesChargeCollapse {
                iteration,
                label: cand_c.label.clone(),
                reason: format!(
                    "valence_electrons={:.6e} fell below floor {:.6e} (neutral Z-N_core={:.6})",
                    cand_c.valence_electrons, cfg.min_species_valence_electrons, neutral_valence
                ),
            });
        }
        if let Some(max_jump) = cfg.max_species_valence_jump {
            let jump = (cand_c.valence_electrons - prev_c.valence_electrons).abs();
            if !jump.is_finite() || jump > max_jump {
                return Err(KkrScfError::SpeciesChargeCollapse {
                    iteration,
                    label: cand_c.label.clone(),
                    reason: format!(
                        "|dN_val|={jump:.6e} exceeded max_species_valence_jump={max_jump:.6e} (prev={:.6e}, proposed={:.6e})",
                        prev_c.valence_electrons, cand_c.valence_electrons
                    ),
                });
            }
        }
    }

    Ok(())
}

fn audit_cpa_summary(
    iteration: usize,
    summary: &CpaContourSummary,
    tol: &KkrScfTolerances,
) -> Result<(), KkrScfError> {
    let nonfinite = summary.any_nonfinite || !summary.is_finite();
    let negative = summary.max_cpa_t_residual < 0.0 || summary.max_cpa_tau_residual < 0.0;
    let exceeds_tol =
        summary.max_cpa_t_residual > tol.cpa_tol || summary.max_cpa_tau_residual > tol.cpa_tol;

    if nonfinite || summary.any_capped || negative || exceeds_tol {
        return Err(KkrScfError::CpaStepRejected {
            iteration,
            any_capped: summary.any_capped,
            any_nonfinite: nonfinite,
            max_cpa_t_residual: summary.max_cpa_t_residual,
            max_cpa_tau_residual: summary.max_cpa_tau_residual,
            cpa_tol: tol.cpa_tol,
        });
    }
    Ok(())
}

fn audit_state_cpa_consistency(
    iteration: usize,
    residuals: &KkrScfResiduals,
    summary: &CpaContourSummary,
    tol: &KkrScfTolerances,
) -> Result<(), KkrScfError> {
    if residuals.max_cpa_t_residual > tol.cpa_tol || residuals.max_cpa_tau_residual > tol.cpa_tol {
        return Err(KkrScfError::CpaStepRejected {
            iteration,
            any_capped: summary.any_capped,
            any_nonfinite: summary.any_nonfinite,
            max_cpa_t_residual: residuals.max_cpa_t_residual.max(summary.max_cpa_t_residual),
            max_cpa_tau_residual: residuals
                .max_cpa_tau_residual
                .max(summary.max_cpa_tau_residual),
            cpa_tol: tol.cpa_tol,
        });
    }
    if residuals.max_cpa_t_residual + STATE_COMPAT_TOL < summary.max_cpa_t_residual
        || residuals.max_cpa_tau_residual + STATE_COMPAT_TOL < summary.max_cpa_tau_residual
    {
        return Err(KkrScfError::InvalidState(format!(
            "step {iteration} state CPA residuals ({:.3e}, {:.3e}) under-report contour summary ({:.3e}, {:.3e})",
            residuals.max_cpa_t_residual,
            residuals.max_cpa_tau_residual,
            summary.max_cpa_t_residual,
            summary.max_cpa_tau_residual
        )));
    }
    Ok(())
}

fn validate_non_negative_residuals(
    residuals: &KkrScfResiduals,
    context: &str,
) -> Result<(), KkrScfError> {
    if let Some(de) = residuals.energy_diff_ha
        && de < 0.0
    {
        return Err(KkrScfError::InvalidState(format!(
            "{context} has negative energy_diff_ha={de:.3e}"
        )));
    }
    for (name, val) in [
        ("charge_neutrality_err", residuals.charge_neutrality_err),
        ("density_rms", residuals.density_rms),
        ("potential_rms_ha", residuals.potential_rms_ha),
        ("max_cpa_t_residual", residuals.max_cpa_t_residual),
        ("max_cpa_tau_residual", residuals.max_cpa_tau_residual),
    ] {
        if val < 0.0 {
            return Err(KkrScfError::InvalidState(format!(
                "{context} has negative residual {name}={val:.3e}"
            )));
        }
    }
    Ok(())
}

fn verify_state_compatibility(
    expected: &KkrScfAcceptedState,
    actual: &KkrScfAcceptedState,
    is_checkpoint: bool,
) -> Result<(), KkrScfError> {
    let make_err = |msg: String| {
        if is_checkpoint {
            KkrScfError::CheckpointCorrupt(msg)
        } else {
            KkrScfError::InvalidState(msg)
        }
    };

    if expected.components.len() != actual.components.len() {
        return Err(make_err(format!(
            "component count mismatch: expected {}, got {}",
            expected.components.len(),
            actual.components.len()
        )));
    }

    for (idx, (exp, act)) in expected
        .components
        .iter()
        .zip(actual.components.iter())
        .enumerate()
    {
        if exp.label != act.label {
            return Err(make_err(format!(
                "component[{idx}] label mismatch: expected '{}', got '{}'",
                exp.label, act.label
            )));
        }
        if (exp.concentration - act.concentration).abs() > STATE_COMPAT_TOL {
            return Err(make_err(format!(
                "component '{}' concentration mismatch: expected {:.15}, got {:.15}",
                exp.label, exp.concentration, act.concentration
            )));
        }
        if (exp.atomic_number_z - act.atomic_number_z).abs() > STATE_COMPAT_TOL {
            return Err(make_err(format!(
                "component '{}' atomic_number_z mismatch: expected {}, got {}",
                exp.label, exp.atomic_number_z, act.atomic_number_z
            )));
        }
        if (exp.core_electrons - act.core_electrons).abs() > STATE_COMPAT_TOL {
            return Err(make_err(format!(
                "component '{}' core_electrons mismatch: expected {}, got {}",
                exp.label, exp.core_electrons, act.core_electrons
            )));
        }
        if exp.r_bohr.len() != act.r_bohr.len() {
            return Err(make_err(format!(
                "component '{}' radial mesh length mismatch: expected {}, got {}",
                exp.label,
                exp.r_bohr.len(),
                act.r_bohr.len()
            )));
        }
        for (j, (&re, &ra)) in exp.r_bohr.iter().zip(act.r_bohr.iter()).enumerate() {
            if (re - ra).abs() > STATE_COMPAT_TOL {
                return Err(make_err(format!(
                    "component '{}' radial mesh coordinate mismatch at index {j}: expected {re:.15e}, got {ra:.15e}",
                    exp.label
                )));
            }
        }
    }

    Ok(())
}

/// No-op checkpoint store for ephemeral in-memory runs that do not persist restarts.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopCheckpointStore;

impl KkrScfCheckpointStore for NoopCheckpointStore {
    fn load_last_accepted(&self) -> Result<Option<KkrScfAcceptedState>, KkrScfError> {
        Ok(None)
    }

    fn commit_accepted(&mut self, _state: &KkrScfAcceptedState) -> Result<(), KkrScfError> {
        Ok(())
    }
}

/// In-memory transactional checkpoint store with optional commit failure injection
/// for deterministic testing of rollback and restart semantics.
#[derive(Clone, Debug, Default)]
pub struct InMemoryCheckpointStore {
    last_accepted: Option<KkrScfAcceptedState>,
    commit_count: usize,
    fail_commit_on_iteration: Option<usize>,
}

impl InMemoryCheckpointStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_initial(state: KkrScfAcceptedState) -> Self {
        Self {
            last_accepted: Some(state),
            commit_count: 0,
            fail_commit_on_iteration: None,
        }
    }

    /// Inject a simulated [`KkrScfError::CheckpointIo`] failure when committing the
    /// specified SCF iteration index, leaving the previously committed state intact.
    pub fn with_fail_on_iteration(mut self, iteration: usize) -> Self {
        self.fail_commit_on_iteration = Some(iteration);
        self
    }

    /// Update or clear the failure-injection iteration trigger.
    pub fn set_fail_on_iteration(&mut self, iteration: Option<usize>) {
        self.fail_commit_on_iteration = iteration;
    }

    #[inline]
    pub fn last_accepted(&self) -> Option<&KkrScfAcceptedState> {
        self.last_accepted.as_ref()
    }

    #[inline]
    pub fn commit_count(&self) -> usize {
        self.commit_count
    }
}

impl KkrScfCheckpointStore for InMemoryCheckpointStore {
    fn load_last_accepted(&self) -> Result<Option<KkrScfAcceptedState>, KkrScfError> {
        Ok(self.last_accepted.clone())
    }

    fn commit_accepted(&mut self, state: &KkrScfAcceptedState) -> Result<(), KkrScfError> {
        if self.fail_commit_on_iteration == Some(state.iteration) {
            return Err(KkrScfError::CheckpointIo(format!(
                "injected commit failure at iteration {}",
                state.iteration
            )));
        }
        state.validate()?;
        self.last_accepted = Some(state.clone());
        self.commit_count += 1;
        Ok(())
    }
}
