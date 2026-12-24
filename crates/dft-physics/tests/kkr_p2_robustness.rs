//! Nonmagnetic P2 robustness unit tests (Issue #221):
//! 1. Persisted `lmax`/`k_mesh` continuation metadata & default-strict legacy v1 policy
//!    (`allow_legacy_missing_grid_metadata = false` fails closed; opt-in reports bypass;
//!    mismatched persisted `lmax`/`k_mesh` ALWAYS fails even with opt-in).
//! 2. Fail-closed `Delta E_F` spike and species-charge-collapse anomaly guards with zero
//!    commit of rejected states.
//! 3. Transactional rollback & bounded opt-in damping retries (`max_retries_per_step = 0`
//!    default stays zero-retry & bit-identical; opt-in retries deterministically halve `beta`,
//!    restore mixer history via `rollback_to_accepted`, record retry counts & effective `beta`,
//!    and fail closed on exhaustion or non-retryable errors).
//! 4. Real `AsaKkrScfEvaluator` Anderson-mixer rollback bit-for-bit (`to_bits()`) parity test.

use std::f64::consts::PI;

use dft_geometry::Cell;
use dft_physics::kkr::conventions::SpinNormalization;
use dft_physics::kkr::cpa::CpaConfig;
use dft_physics::kkr::cpa_electrostatics::CpaElectrostaticsModel;
use dft_physics::kkr::scalar_rel::ValenceRelativityMode;
use dft_physics::kkr::scf_contract::{
    CpaContourSummary, KKR_SCF_STATE_SCHEMA_VERSION, KkrContinuationPolicy, KkrContourConfig,
    KkrDampingRetryConfig, KkrScfAcceptedState, KkrScfAnomalyConfig, KkrScfComponentState,
    KkrScfError, KkrScfMixing, KkrScfResiduals, KkrScfStepEvaluator, KkrScfStepProposal,
    KkrScfTolerances,
};
use dft_physics::kkr::scf_control::{
    InMemoryCheckpointStore, KkrContinuationMeta, KkrScfDriver,
    seed_state_from_continuation_with_policy, verify_continuation_compatibility,
    verify_continuation_compatibility_with_policy,
};
use dft_physics::kkr::scf_physics::{
    AsaKkrScfConfig, AsaKkrScfEvaluator, FermiSolveConfig, make_initial_scf_state,
};
use dft_physics::kkr::tau_dos::{BrillouinZoneTau, fcc_cubic_ibz_kpoints};
use dft_physics::kkr::vwn::KkrXcFunctional;
use dft_physics::kkr::w2_contract::{KkrCoreUpdateMode, KkrWeek2PhysicsOptions};

fn log_radial_mesh(r_min: f64, r_max: f64, n: usize) -> Vec<f64> {
    let ratio = (r_max / r_min).powf(1.0 / ((n - 1) as f64));
    (0..n)
        .map(|i| {
            if i + 1 == n {
                r_max
            } else {
                r_min * ratio.powi(i as i32)
            }
        })
        .collect()
}

fn screened_coulomb_vec(r_bohr: &[f64], z: f64, kappa_scr: f64) -> Vec<f64> {
    let r_ws = *r_bohr.last().expect("non-empty mesh");
    let v_edge = -(z / r_ws) * (-kappa_scr * r_ws).exp();
    r_bohr
        .iter()
        .map(|&r| -(z / r) * (-kappa_scr * r).exp() - v_edge)
        .collect()
}

fn fcc_cell_for_r_ws(r_ws_bohr: f64) -> Cell {
    let a = ((16.0 * PI) / 3.0).cbrt() * r_ws_bohr;
    Cell::from_user_rows_bohr([
        [0.0, 0.5 * a, 0.5 * a],
        [0.5 * a, 0.0, 0.5 * a],
        [0.5 * a, 0.5 * a, 0.0],
    ])
    .expect("valid fcc cell")
}

fn make_binary_state(
    c_a: f64,
    c_b: f64,
    r_bohr: &[f64],
    iteration: usize,
    converged: bool,
    lmax: Option<usize>,
    k_mesh: Option<[usize; 3]>,
) -> KkrScfAcceptedState {
    let make_comp = |label: &str, c: f64, kappa: f64| KkrScfComponentState {
        label: label.to_string(),
        concentration: c,
        atomic_number_z: 4.0,
        core_electrons: 2.0,
        r_bohr: r_bohr.to_vec(),
        v_in_ha: screened_coulomb_vec(r_bohr, 4.0, kappa),
        v_out_ha: screened_coulomb_vec(r_bohr, 4.0, kappa),
        n_val_r: vec![0.05; r_bohr.len()],
        n_core_r: vec![0.02; r_bohr.len()],
        valence_electrons: 2.0,
    };
    KkrScfAcceptedState {
        schema_version: KKR_SCF_STATE_SCHEMA_VERSION,
        iteration,
        e_fermi_ha: 0.25,
        v_mtz_ha: -0.10,
        total_energy_ha: -12.0,
        residuals: KkrScfResiduals {
            energy_diff_ha: if iteration == 0 { None } else { Some(1e-9) },
            charge_neutrality_err: 1e-10,
            density_rms: 1e-9,
            potential_rms_ha: 1e-9,
            max_cpa_t_residual: 1e-12,
            max_cpa_tau_residual: 1e-12,
        },
        components: vec![make_comp("A", c_a, 1.8), make_comp("B", c_b, 1.95)],
        converged,
        lmax,
        k_mesh,
    }
}

struct CleanStepEvaluator;

impl KkrScfStepEvaluator for CleanStepEvaluator {
    fn evaluate_step(
        &mut self,
        iteration: usize,
        current: &KkrScfAcceptedState,
    ) -> Result<KkrScfStepProposal, KkrScfError> {
        let mut next = current.clone();
        next.iteration = iteration;
        next.e_fermi_ha = current.e_fermi_ha + 0.01;
        next.total_energy_ha = current.total_energy_ha - 1e-9;
        next.residuals = KkrScfResiduals {
            energy_diff_ha: Some(1e-9),
            charge_neutrality_err: 1e-10,
            density_rms: 1e-9,
            potential_rms_ha: 1e-9,
            max_cpa_t_residual: 1e-12,
            max_cpa_tau_residual: 1e-12,
        };
        Ok(KkrScfStepProposal {
            next_state: next,
            cpa_summary: CpaContourSummary {
                points_evaluated: 8,
                max_cpa_iterations: 4,
                max_cpa_t_residual: 1e-12,
                max_cpa_tau_residual: 1e-12,
                any_capped: false,
                any_nonfinite: false,
            },
        })
    }
}

#[test]
fn persisted_lmax_kmesh_and_default_strict_legacy_continuation_policy() {
    let r_bohr = log_radial_mesh(1e-5, 2.4, 33);
    let fp = KkrWeek2PhysicsOptions {
        valence_relativity: ValenceRelativityMode::NonRelativistic,
        xc_functional: KkrXcFunctional::LdaVwn5,
        core_update: KkrCoreUpdateMode::FrozenCore,
        electrostatics: CpaElectrostaticsModel::None,
        ..KkrWeek2PhysicsOptions::week1_default()
    }
    .checkpoint_fingerprint();

    let persisted_ckpt = make_binary_state(0.6, 0.4, &r_bohr, 5, true, Some(2), Some([4, 4, 4]));
    let target_state = make_binary_state(0.7, 0.3, &r_bohr, 0, false, Some(2), Some([4, 4, 4]));

    let ckpt_meta = KkrContinuationMeta::from_state(&persisted_ckpt);
    let target_meta = KkrContinuationMeta::from_state(&target_state);
    assert_eq!(ckpt_meta.lmax, Some(2));
    assert_eq!(ckpt_meta.k_mesh, Some([4, 4, 4]));

    // 1. Matching persisted lmax & k_mesh succeeds with legacy_grid_metadata_bypassed == false.
    let report = verify_continuation_compatibility_with_policy(
        &fp,
        &fp,
        &ckpt_meta,
        &target_meta,
        KkrContinuationPolicy::default(),
    )
    .expect("matching persisted metadata succeeds");
    assert!(!report.legacy_grid_metadata_bypassed);

    let (seeded, seed_report) = seed_state_from_continuation_with_policy(
        &persisted_ckpt,
        &fp,
        &ckpt_meta,
        &fp,
        &target_meta,
        KkrContinuationPolicy::default(),
    )
    .expect("seed from persisted ckpt");
    assert!(!seed_report.legacy_grid_metadata_bypassed);
    assert_eq!(seeded.lmax, Some(2));
    assert_eq!(seeded.k_mesh, Some([4, 4, 4]));

    // 2. Legacy v1 checkpoint (lmax=None, k_mesh=None):
    let legacy_ckpt = make_binary_state(0.6, 0.4, &r_bohr, 5, true, None, None);
    let legacy_meta = KkrContinuationMeta::from_state(&legacy_ckpt);
    assert_eq!(legacy_meta.lmax, None);
    assert_eq!(legacy_meta.k_mesh, None);

    // 2a. Strict resume on legacy v1 checkpoint STILL SUCCEEDS!
    let tol = KkrScfTolerances {
        max_iterations: 4,
        energy_tol_ha: 1e-6,
        charge_tol: 1e-6,
        potential_rms_tol_ha: 1e-6,
        cpa_tol: 1e-8,
    };
    let resume_driver = KkrScfDriver::new(tol, true).expect("resume driver");
    let mut legacy_store = InMemoryCheckpointStore::with_initial(legacy_ckpt.clone());
    let mut ev = CleanStepEvaluator;
    let same_conc_init = make_binary_state(0.6, 0.4, &r_bohr, 0, false, Some(2), Some([4, 4, 4]));
    let resumed = resume_driver
        .run(same_conc_init, &mut ev, &mut legacy_store)
        .expect("legacy v1 strict resume must succeed");
    assert_eq!(resumed.resumed_from_iteration, Some(5));
    assert!(resumed.final_state.converged);

    // 2b. Default continuation from legacy v1 checkpoint FAILS CLOSED!
    let default_err = verify_continuation_compatibility(&fp, &fp, &legacy_meta, &target_meta)
        .expect_err("default continuation must reject legacy v1 checkpoint missing lmax/k_mesh");
    assert!(
        matches!(
            default_err,
            KkrScfError::ContinuationLegacyMetadataMissing(_)
        ),
        "expected ContinuationLegacyMetadataMissing, got {default_err:?}"
    );

    // 2c. Explicit opt-in allow_legacy_missing_grid_metadata=true succeeds AND flags bypass!
    let opt_in = KkrContinuationPolicy {
        allow_legacy_missing_grid_metadata: true,
    };
    let bypass_driver = KkrScfDriver::new(tol, false).expect("driver");
    let mut cont_store = InMemoryCheckpointStore::new();
    let (cont_outcome, cont_report) = bypass_driver
        .run_from_continuation_with_policy(
            &legacy_ckpt,
            &fp,
            &legacy_meta,
            &fp,
            &target_meta,
            opt_in,
            &mut ev,
            &mut cont_store,
        )
        .expect("opt-in legacy continuation succeeds");
    assert!(cont_report.legacy_grid_metadata_bypassed);
    assert_eq!(cont_outcome.final_state.lmax, Some(2));
    assert_eq!(cont_outcome.final_state.k_mesh, Some([4, 4, 4]));
    assert_eq!(cont_outcome.final_state.components[0].concentration, 0.7);

    // 3. Mismatched persisted lmax or k_mesh ALWAYS FAILS even when allow_legacy_missing_grid_metadata=true!
    let bad_lmax_target = make_binary_state(0.7, 0.3, &r_bohr, 0, false, Some(3), Some([4, 4, 4]));
    let bad_lmax_err = verify_continuation_compatibility_with_policy(
        &fp,
        &fp,
        &ckpt_meta,
        &KkrContinuationMeta::from_state(&bad_lmax_target),
        opt_in,
    )
    .expect_err("persisted lmax mismatch must ALWAYS fail closed");
    assert!(matches!(bad_lmax_err, KkrScfError::CheckpointCorrupt(_)));

    let bad_kmesh_target = make_binary_state(0.7, 0.3, &r_bohr, 0, false, Some(2), Some([8, 8, 8]));
    let bad_kmesh_err = verify_continuation_compatibility_with_policy(
        &fp,
        &fp,
        &ckpt_meta,
        &KkrContinuationMeta::from_state(&bad_kmesh_target),
        opt_in,
    )
    .expect_err("persisted k_mesh mismatch must ALWAYS fail closed");
    assert!(matches!(bad_kmesh_err, KkrScfError::CheckpointCorrupt(_)));
}

#[derive(Clone, Copy)]
enum AnomalyFault {
    FermiSpike,
    SpeciesCollapse,
    SpeciesJump,
}

struct AnomalyInjectingEvaluator {
    fault: AnomalyFault,
}

impl KkrScfStepEvaluator for AnomalyInjectingEvaluator {
    fn evaluate_step(
        &mut self,
        iteration: usize,
        current: &KkrScfAcceptedState,
    ) -> Result<KkrScfStepProposal, KkrScfError> {
        let mut next = current.clone();
        next.iteration = iteration;
        next.total_energy_ha = current.total_energy_ha - 0.05;
        next.residuals = KkrScfResiduals {
            energy_diff_ha: Some(0.05),
            charge_neutrality_err: 1e-10,
            density_rms: 1e-3,
            potential_rms_ha: 1e-3,
            max_cpa_t_residual: 1e-12,
            max_cpa_tau_residual: 1e-12,
        };
        if iteration == 2 {
            match self.fault {
                AnomalyFault::FermiSpike => next.e_fermi_ha = current.e_fermi_ha + 3.5,
                AnomalyFault::SpeciesCollapse => next.components[1].valence_electrons = 1e-7,
                AnomalyFault::SpeciesJump => next.components[0].valence_electrons += 0.6,
            }
        }
        Ok(KkrScfStepProposal {
            next_state: next,
            cpa_summary: CpaContourSummary {
                points_evaluated: 8,
                max_cpa_iterations: 4,
                max_cpa_t_residual: 1e-12,
                max_cpa_tau_residual: 1e-12,
                any_capped: false,
                any_nonfinite: false,
            },
        })
    }
}

#[test]
fn fermi_level_spike_and_species_charge_collapse_fail_closed_zero_commit() {
    let r_bohr = log_radial_mesh(1e-5, 2.4, 33);
    let init = make_binary_state(0.6, 0.4, &r_bohr, 0, false, Some(2), Some([4, 4, 4]));
    let tol = KkrScfTolerances {
        max_iterations: 5,
        energy_tol_ha: 1e-8,
        charge_tol: 1e-8,
        potential_rms_tol_ha: 1e-8,
        cpa_tol: 1e-8,
    };

    // (a) Fermi-level spike rejected BEFORE commit; step 1 preserved intact.
    let driver = KkrScfDriver::new(tol, false).expect("driver");
    let mut store = InMemoryCheckpointStore::new();
    let mut ev = AnomalyInjectingEvaluator {
        fault: AnomalyFault::FermiSpike,
    };
    let err = driver
        .run(init.clone(), &mut ev, &mut store)
        .expect_err("Delta E_F spike must fail closed");
    assert!(
        matches!(
            err,
            KkrScfError::FermiLevelSpike {
                iteration: 2,
                delta_ha,
                limit_ha,
                ..
            } if delta_ha > limit_ha
        ),
        "unexpected error: {err:?}"
    );
    assert_eq!(store.commit_count(), 1);
    assert_eq!(store.last_accepted().expect("step 1").iteration, 1);

    // (b) Species charge collapse rejected BEFORE commit.
    let mut store_col = InMemoryCheckpointStore::new();
    let mut ev_col = AnomalyInjectingEvaluator {
        fault: AnomalyFault::SpeciesCollapse,
    };
    let err_col = driver
        .run(init.clone(), &mut ev_col, &mut store_col)
        .expect_err("species charge collapse must fail closed");
    assert!(
        matches!(
            err_col,
            KkrScfError::SpeciesChargeCollapse {
                iteration: 2,
                ref label,
                ..
            } if label == "B"
        ),
        "unexpected error: {err_col:?}"
    );
    assert_eq!(store_col.commit_count(), 1);
    assert_eq!(store_col.last_accepted().expect("step 1").iteration, 1);

    // (c) Opt-in max_species_valence_jump rejects excessive single-step jump BEFORE commit.
    let jump_driver = KkrScfDriver::new(tol, false)
        .expect("driver")
        .with_anomaly_config(KkrScfAnomalyConfig {
            max_species_valence_jump: Some(0.25),
            ..KkrScfAnomalyConfig::default()
        })
        .expect("anomaly cfg");
    let mut store_jmp = InMemoryCheckpointStore::new();
    let mut ev_jmp = AnomalyInjectingEvaluator {
        fault: AnomalyFault::SpeciesJump,
    };
    let err_jmp = jump_driver
        .run(init, &mut ev_jmp, &mut store_jmp)
        .expect_err("species valence jump must fail closed");
    assert!(matches!(
        err_jmp,
        KkrScfError::SpeciesChargeCollapse { iteration: 2, .. }
    ));
    assert_eq!(store_jmp.commit_count(), 1);
}

#[derive(Clone, Copy)]
enum RetryScenario {
    RecoverBelowBeta(f64),
    AlwaysFailRetryable,
    NonRetryableConfigError,
}

struct RetryTrackingEvaluator {
    base_beta: f64,
    beta_override: Option<f64>,
    scenario: RetryScenario,
    mixer_history_len: usize,
    accepted_history_len: usize,
    step2_betas_seen: Vec<f64>,
    step3_betas_seen: Vec<f64>,
    rollback_calls: usize,
}

impl RetryTrackingEvaluator {
    fn new(base_beta: f64, scenario: RetryScenario) -> Self {
        Self {
            base_beta,
            beta_override: None,
            scenario,
            mixer_history_len: 0,
            accepted_history_len: 0,
            step2_betas_seen: Vec::new(),
            step3_betas_seen: Vec::new(),
            rollback_calls: 0,
        }
    }
}

impl KkrScfStepEvaluator for RetryTrackingEvaluator {
    fn evaluate_step(
        &mut self,
        iteration: usize,
        current: &KkrScfAcceptedState,
    ) -> Result<KkrScfStepProposal, KkrScfError> {
        let beta = self.beta_override.unwrap_or(self.base_beta);
        // Verify previous rejected trial was rolled back cleanly (no poisoned mixer history).
        assert_eq!(
            self.mixer_history_len, current.iteration,
            "mixer history must match last accepted iteration before evaluating step {iteration}"
        );
        self.accepted_history_len = self.mixer_history_len;
        self.mixer_history_len += 1;

        if iteration == 2 {
            self.step2_betas_seen.push(beta);
            match self.scenario {
                RetryScenario::RecoverBelowBeta(thresh) if beta > thresh => {
                    let mut bad = current.clone();
                    bad.iteration = iteration;
                    bad.e_fermi_ha = current.e_fermi_ha + 5.0; // triggers FermiLevelSpike
                    bad.residuals.energy_diff_ha = Some(1e-2);
                    return Ok(KkrScfStepProposal {
                        next_state: bad,
                        cpa_summary: CpaContourSummary::pure_metal(),
                    });
                }
                RetryScenario::AlwaysFailRetryable => {
                    return Err(KkrScfError::CpaStepRejected {
                        iteration,
                        any_capped: true,
                        any_nonfinite: false,
                        max_cpa_t_residual: 1e-2,
                        max_cpa_tau_residual: 1e-2,
                        cpa_tol: 1e-8,
                    });
                }
                RetryScenario::NonRetryableConfigError => {
                    return Err(KkrScfError::InvalidConfig("non-retryable error".into()));
                }
                _ => {}
            }
        }
        if iteration == 3 {
            self.step3_betas_seen.push(beta);
        }

        let mut next = current.clone();
        next.iteration = iteration;
        next.e_fermi_ha = current.e_fermi_ha + 0.01 * beta;
        next.total_energy_ha = current.total_energy_ha - 0.01;
        let converged_step = iteration >= 3;
        next.residuals = KkrScfResiduals {
            energy_diff_ha: Some(if converged_step { 1e-9 } else { 1e-2 }),
            charge_neutrality_err: 1e-10,
            density_rms: if converged_step { 1e-9 } else { 1e-2 },
            potential_rms_ha: if converged_step { 1e-9 } else { 1e-2 },
            max_cpa_t_residual: 0.0,
            max_cpa_tau_residual: 0.0,
        };
        Ok(KkrScfStepProposal {
            next_state: next,
            cpa_summary: CpaContourSummary::pure_metal(),
        })
    }

    fn rollback_to_accepted(&mut self, accepted: &KkrScfAcceptedState) {
        self.rollback_calls += 1;
        self.mixer_history_len = self.accepted_history_len.min(accepted.iteration);
    }

    fn set_mixing_beta_override(&mut self, beta: Option<f64>) -> Result<(), KkrScfError> {
        self.beta_override = beta;
        Ok(())
    }

    fn current_mixing_beta(&self) -> Option<f64> {
        Some(self.beta_override.unwrap_or(self.base_beta))
    }
}

#[test]
fn transactional_rollback_and_bounded_opt_in_damping_retries() {
    let r_bohr = log_radial_mesh(1e-5, 2.4, 33);
    let init = make_binary_state(0.6, 0.4, &r_bohr, 0, false, Some(2), Some([4, 4, 4]));
    let tol = KkrScfTolerances {
        max_iterations: 6,
        energy_tol_ha: 1e-6,
        charge_tol: 1e-6,
        potential_rms_tol_ha: 1e-6,
        cpa_tol: 1e-8,
    };

    // (a) Default (max_retries_per_step = 0): zero retries, rolls back cleanly, leaves step 1 intact.
    let default_driver = KkrScfDriver::new(tol, false).expect("default driver");
    assert_eq!(
        default_driver.damping_retry_config().max_retries_per_step,
        0
    );
    let mut store_def = InMemoryCheckpointStore::new();
    let mut ev_def = RetryTrackingEvaluator::new(0.4, RetryScenario::RecoverBelowBeta(0.15));
    let err_def = default_driver
        .run(init.clone(), &mut ev_def, &mut store_def)
        .expect_err("default max_retries_per_step=0 must fail on first anomaly");
    assert!(matches!(
        err_def,
        KkrScfError::FermiLevelSpike { iteration: 2, .. }
    ));
    assert_eq!(ev_def.step2_betas_seen, vec![0.4]);
    assert_eq!(ev_def.rollback_calls, 1);
    assert_eq!(store_def.commit_count(), 1);
    assert_eq!(store_def.last_accepted().expect("step 1").iteration, 1);

    // (b) Opt-in max_retries_per_step = 2: deterministically halves beta (0.4 -> 0.2 -> 0.1),
    //     recovers cleanly at 0.1, restores base beta 0.4 on step 3, logs retry counts!
    let retry_driver = KkrScfDriver::new(tol, false)
        .expect("driver")
        .with_damping_retry_config(KkrDampingRetryConfig {
            max_retries_per_step: 2,
            damping_factor: 0.5,
            min_mixing_beta: 1e-3,
        })
        .expect("retry cfg");
    let mut store_ok = InMemoryCheckpointStore::new();
    let mut ev_ok = RetryTrackingEvaluator::new(0.4, RetryScenario::RecoverBelowBeta(0.15));
    let outcome = retry_driver
        .run(init.clone(), &mut ev_ok, &mut store_ok)
        .expect("bounded damping retry should recover cleanly");
    assert!(outcome.final_state.converged);
    assert_eq!(ev_ok.step2_betas_seen, vec![0.4, 0.2, 0.1]);
    assert_eq!(ev_ok.step3_betas_seen, vec![0.4]);
    assert_eq!(ev_ok.rollback_calls, 2);
    assert_eq!(outcome.total_damping_retries, 2);
    assert_eq!(outcome.history[0].damping_retries, 0);
    assert_eq!(outcome.history[0].effective_mixing_beta, Some(0.4));
    assert_eq!(outcome.history[1].damping_retries, 2);
    assert_eq!(outcome.history[1].effective_mixing_beta, Some(0.1));
    assert_eq!(outcome.history[2].damping_retries, 0);
    assert_eq!(outcome.history[2].effective_mixing_beta, Some(0.4));

    // (c) Exhausted retries fail closed with zero partial commit & unchanged last-good checkpoint.
    let mut store_ex = InMemoryCheckpointStore::new();
    let mut ev_ex = RetryTrackingEvaluator::new(0.4, RetryScenario::AlwaysFailRetryable);
    let err_ex = retry_driver
        .run(init.clone(), &mut ev_ex, &mut store_ex)
        .expect_err("exhausted retries must fail closed");
    assert!(matches!(
        err_ex,
        KkrScfError::CpaStepRejected { iteration: 2, .. }
    ));
    assert_eq!(ev_ex.step2_betas_seen, vec![0.4, 0.2, 0.1]);
    assert_eq!(ev_ex.rollback_calls, 3);
    assert_eq!(store_ex.commit_count(), 1);
    assert_eq!(store_ex.last_accepted().expect("step 1").iteration, 1);

    // (d) Non-retryable error fails closed immediately with ZERO retries even when max_retries_per_step=2.
    let mut store_nr = InMemoryCheckpointStore::new();
    let mut ev_nr = RetryTrackingEvaluator::new(0.4, RetryScenario::NonRetryableConfigError);
    let err_nr = retry_driver
        .run(init, &mut ev_nr, &mut store_nr)
        .expect_err("non-retryable error must abort immediately");
    assert!(matches!(err_nr, KkrScfError::InvalidConfig(_)));
    assert_eq!(ev_nr.step2_betas_seen, vec![0.4]);
    assert_eq!(ev_nr.rollback_calls, 1);
    assert_eq!(store_nr.commit_count(), 1);
}

#[test]
fn asa_evaluator_real_anderson_rollback_preserves_bit_exact_mixer_state() {
    let r_ws = 2.4_f64;
    let lmax = 1usize;
    let r_bohr = log_radial_mesh(1e-5, r_ws, 49);
    let cell = fcc_cell_for_r_ws(r_ws);
    let kpoints = fcc_cubic_ibz_kpoints(2).expect("2^3 IBZ");
    let v_in = screened_coulomb_vec(&r_bohr, 4.0, 1.8);
    let vol_ws = (4.0 * PI / 3.0) * r_ws.powi(3);
    let comp = KkrScfComponentState {
        label: "M4".to_string(),
        concentration: 1.0,
        atomic_number_z: 4.0,
        core_electrons: 2.0,
        r_bohr: r_bohr.clone(),
        v_in_ha: v_in.clone(),
        v_out_ha: v_in,
        n_val_r: vec![2.0 / vol_ws; r_bohr.len()],
        n_core_r: vec![0.0; r_bohr.len()],
        valence_electrons: 2.0,
    };
    let init = make_initial_scf_state(0.15, 0.0, vec![comp]).expect("init");
    let scf_cfg = AsaKkrScfConfig {
        lmax,
        spin: SpinNormalization::NonmagneticSpinSummed,
        contour: KkrContourConfig {
            e_bot_ha: -1.2,
            n_points: 8,
            min_imag_ha: 0.01,
        },
        mixing: KkrScfMixing::Anderson {
            beta: 0.25,
            history: 4,
        },
        cpa: CpaConfig::default(),
        fermi_solve: FermiSolveConfig {
            charge_tol: 1e-7,
            ..FermiSolveConfig::default()
        },
    };

    // Reference clean evaluator: step 1 -> step 2 directly.
    let mut ev_ref = AsaKkrScfEvaluator::new(
        BrillouinZoneTau::new(cell.clone(), kpoints.clone(), lmax).expect("bz"),
        scf_cfg,
    )
    .expect("ev ref");
    let prop1_ref = ev_ref.evaluate_step(1, &init).expect("ref step 1");
    let prop2_ref = ev_ref
        .evaluate_step(2, &prop1_ref.next_state)
        .expect("ref step 2");

    // Rollback evaluator: step 1 -> damped trial step 2 (beta=0.125) -> rollback -> step 2 (beta=0.25).
    let mut ev_rb = AsaKkrScfEvaluator::new(
        BrillouinZoneTau::new(cell, kpoints, lmax).expect("bz"),
        scf_cfg,
    )
    .expect("ev rb");
    let prop1_rb = ev_rb.evaluate_step(1, &init).expect("rb step 1");
    assert_eq!(ev_rb.current_mixing_beta(), Some(0.25));
    ev_rb
        .set_mixing_beta_override(Some(0.125))
        .expect("override");
    assert_eq!(ev_rb.current_mixing_beta(), Some(0.125));
    let _trial2 = ev_rb
        .evaluate_step(2, &prop1_rb.next_state)
        .expect("trial step 2");
    ev_rb.rollback_to_accepted(&prop1_rb.next_state);
    ev_rb
        .set_mixing_beta_override(None)
        .expect("clear override");
    assert_eq!(ev_rb.current_mixing_beta(), Some(0.25));
    let prop2_rb = ev_rb
        .evaluate_step(2, &prop1_rb.next_state)
        .expect("re-evaluated step 2");

    assert_eq!(
        prop2_ref.next_state.total_energy_ha.to_bits(),
        prop2_rb.next_state.total_energy_ha.to_bits()
    );
    assert_eq!(
        prop2_ref.next_state.e_fermi_ha.to_bits(),
        prop2_rb.next_state.e_fermi_ha.to_bits()
    );
    for (a, b) in prop2_ref.next_state.components[0]
        .v_in_ha
        .iter()
        .zip(prop2_rb.next_state.components[0].v_in_ha.iter())
    {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "Anderson rollback must restore bit-identical mixed v_in_ha"
        );
    }
}
