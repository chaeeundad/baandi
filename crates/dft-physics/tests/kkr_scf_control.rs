//! Unit and integration tests for `dft_physics::kkr::scf_control`
//! (Workstream C, Issue #221 — abstract mock/analytic fixtures only).

use dft_physics::kkr::scf_contract::{
    CpaContourSummary, KKR_SCF_STATE_SCHEMA_VERSION, KkrScfAcceptedState, KkrScfCheckpointStore,
    KkrScfComponentState, KkrScfError, KkrScfResiduals, KkrScfStepEvaluator, KkrScfStepProposal,
    KkrScfTolerances,
};
use dft_physics::kkr::scf_control::{InMemoryCheckpointStore, KkrScfDriver, NoopCheckpointStore};

fn default_tolerances(max_iterations: usize) -> KkrScfTolerances {
    KkrScfTolerances {
        max_iterations,
        energy_tol_ha: 1e-6,
        charge_tol: 1e-6,
        potential_rms_tol_ha: 1e-5,
        cpa_tol: 1e-8,
    }
}

fn abstract_component(label: &str, concentration: f64, z: f64, shift: f64) -> KkrScfComponentState {
    let r = vec![0.1, 0.5, 1.2, 2.4];
    let v_in: Vec<f64> = r.iter().map(|&ri| -z / ri + shift).collect();
    let v_out = v_in.clone();
    let n_val = vec![0.08, 0.05, 0.02, 0.01];
    let n_core = vec![0.50, 0.10, 0.01, 0.0];
    KkrScfComponentState {
        label: label.to_string(),
        concentration,
        atomic_number_z: z,
        core_electrons: 2.0,
        r_bohr: r,
        v_in_ha: v_in,
        v_out_ha: v_out,
        n_val_r: n_val,
        n_core_r: n_core,
        valence_electrons: z - 2.0,
    }
}

fn initial_pure_state() -> KkrScfAcceptedState {
    KkrScfAcceptedState {
        schema_version: KKR_SCF_STATE_SCHEMA_VERSION,
        iteration: 0,
        e_fermi_ha: 0.20,
        v_mtz_ha: 0.0,
        total_energy_ha: -10.0,
        residuals: KkrScfResiduals {
            energy_diff_ha: None,
            charge_neutrality_err: 1e-2,
            density_rms: 1e-2,
            potential_rms_ha: 1e-2,
            max_cpa_t_residual: 0.0,
            max_cpa_tau_residual: 0.0,
        },
        components: vec![abstract_component("M", 1.0, 4.0, 0.10)],
        converged: false,
        lmax: None,
        k_mesh: None,
    }
}

fn initial_two_component_state() -> KkrScfAcceptedState {
    KkrScfAcceptedState {
        schema_version: KKR_SCF_STATE_SCHEMA_VERSION,
        iteration: 0,
        e_fermi_ha: 0.25,
        v_mtz_ha: 0.0,
        total_energy_ha: -14.5,
        residuals: KkrScfResiduals {
            energy_diff_ha: None,
            charge_neutrality_err: 2e-2,
            density_rms: 2e-2,
            potential_rms_ha: 2e-2,
            max_cpa_t_residual: 0.0,
            max_cpa_tau_residual: 0.0,
        },
        components: vec![
            abstract_component("A", 0.4, 4.0, 0.05),
            abstract_component("B", 0.6, 5.0, -0.05),
        ],
        converged: false,
        lmax: None,
        k_mesh: None,
    }
}

#[derive(Clone, Copy, Debug)]
enum StepFault {
    None,
    NonFiniteEnergy,
    NonFinitePotential,
    NonFiniteResidual,
    CpaCappedTinyResiduals,
    CpaTResidualAboveTol,
    CpaTauResidualAboveTol,
    CpaNonFiniteFlag,
    WrongIterationNumber,
    UnderReportedStateCpaResidual,
}

/// Deterministic mock evaluator that decays residuals geometrically and converges
/// on `converge_at_iteration`, with optional fault injection on a target iteration.
struct MockScfEvaluator {
    converge_at_iteration: usize,
    is_cpa: bool,
    fault_iteration: Option<usize>,
    fault: StepFault,
    calls: Vec<usize>,
}

impl MockScfEvaluator {
    fn new(converge_at_iteration: usize, is_cpa: bool) -> Self {
        Self {
            converge_at_iteration,
            is_cpa,
            fault_iteration: None,
            fault: StepFault::None,
            calls: Vec::new(),
        }
    }

    fn with_fault(mut self, iteration: usize, fault: StepFault) -> Self {
        self.fault_iteration = Some(iteration);
        self.fault = fault;
        self
    }
}

impl KkrScfStepEvaluator for MockScfEvaluator {
    fn evaluate_step(
        &mut self,
        iteration: usize,
        current: &KkrScfAcceptedState,
    ) -> Result<KkrScfStepProposal, KkrScfError> {
        self.calls.push(iteration);
        let at_goal = iteration >= self.converge_at_iteration;
        let scale = if at_goal {
            1e-9
        } else {
            10.0_f64.powi(-(iteration as i32))
        };

        let mut next = current.clone();
        next.iteration = iteration;
        next.e_fermi_ha = current.e_fermi_ha + 0.001 * scale;
        next.total_energy_ha = current.total_energy_ha - scale;
        for comp in &mut next.components {
            for (v_in, v_out) in comp.v_in_ha.iter_mut().zip(comp.v_out_ha.iter_mut()) {
                *v_out = *v_in + 0.5 * scale;
                *v_in += 0.25 * scale;
            }
        }

        let mut cpa_summary = if self.is_cpa {
            CpaContourSummary {
                points_evaluated: 16,
                max_cpa_iterations: 18,
                max_cpa_t_residual: 1e-11,
                max_cpa_tau_residual: 2e-11,
                any_capped: false,
                any_nonfinite: false,
            }
        } else {
            CpaContourSummary::pure_metal()
        };

        next.residuals = KkrScfResiduals {
            energy_diff_ha: Some(scale),
            charge_neutrality_err: 0.5 * scale,
            density_rms: 0.5 * scale,
            potential_rms_ha: 0.5 * scale,
            max_cpa_t_residual: cpa_summary.max_cpa_t_residual,
            max_cpa_tau_residual: cpa_summary.max_cpa_tau_residual,
        };
        next.converged = false;

        if self.fault_iteration == Some(iteration) {
            match self.fault {
                StepFault::None => {}
                StepFault::NonFiniteEnergy => next.total_energy_ha = f64::NAN,
                StepFault::NonFinitePotential => next.components[0].v_out_ha[2] = f64::INFINITY,
                StepFault::NonFiniteResidual => next.residuals.potential_rms_ha = f64::NAN,
                StepFault::CpaCappedTinyResiduals => {
                    cpa_summary.any_capped = true;
                    cpa_summary.max_cpa_t_residual = 1e-13;
                    cpa_summary.max_cpa_tau_residual = 1e-13;
                    next.residuals.max_cpa_t_residual = 1e-13;
                    next.residuals.max_cpa_tau_residual = 1e-13;
                }
                StepFault::CpaTResidualAboveTol => {
                    cpa_summary.max_cpa_t_residual = 1e-5;
                    next.residuals.max_cpa_t_residual = 1e-5;
                }
                StepFault::CpaTauResidualAboveTol => {
                    cpa_summary.max_cpa_tau_residual = 2e-5;
                    next.residuals.max_cpa_tau_residual = 2e-5;
                }
                StepFault::CpaNonFiniteFlag => {
                    cpa_summary.any_nonfinite = true;
                }
                StepFault::WrongIterationNumber => {
                    next.iteration = iteration + 7;
                }
                StepFault::UnderReportedStateCpaResidual => {
                    cpa_summary.max_cpa_t_residual = 5e-9;
                    next.residuals.max_cpa_t_residual = 0.0;
                }
            }
        }

        Ok(KkrScfStepProposal {
            next_state: next,
            cpa_summary,
        })
    }
}

#[test]
fn test_pure_metal_clean_convergence() {
    let tol = default_tolerances(10);
    let driver = KkrScfDriver::new(tol, false).unwrap();
    let mut eval = MockScfEvaluator::new(4, false);
    let mut store = InMemoryCheckpointStore::new();

    let outcome = driver
        .run(initial_pure_state(), &mut eval, &mut store)
        .unwrap();
    assert!(outcome.final_state.converged);
    assert_eq!(outcome.final_state.iteration, 4);
    assert_eq!(outcome.history.len(), 4);
    assert_eq!(outcome.resumed_from_iteration, None);
    assert_eq!(store.commit_count(), 4);
    assert_eq!(store.last_accepted(), Some(&outcome.final_state));
    assert_eq!(eval.calls, vec![1, 2, 3, 4]);
}

#[test]
fn test_two_component_cpa_clean_convergence() {
    let tol = default_tolerances(10);
    let driver = KkrScfDriver::new(tol, false).unwrap();
    let mut eval = MockScfEvaluator::new(5, true);
    let mut store = NoopCheckpointStore;

    let outcome = driver
        .run(initial_two_component_state(), &mut eval, &mut store)
        .unwrap();
    assert!(outcome.final_state.converged);
    assert_eq!(outcome.final_state.iteration, 5);
    assert_eq!(outcome.history.len(), 5);
    for entry in &outcome.history {
        assert_eq!(entry.cpa_summary.points_evaluated, 16);
        assert!(entry.cpa_summary.max_cpa_t_residual <= tol.cpa_tol);
        assert!(entry.cpa_summary.max_cpa_tau_residual <= tol.cpa_tol);
    }
}

#[test]
fn test_nonfinite_energy_potential_and_residual_reject_entire_step() {
    for fault in [
        StepFault::NonFiniteEnergy,
        StepFault::NonFinitePotential,
        StepFault::NonFiniteResidual,
    ] {
        let driver = KkrScfDriver::new(default_tolerances(10), false).unwrap();
        let mut eval = MockScfEvaluator::new(5, false).with_fault(3, fault);
        let mut store = InMemoryCheckpointStore::new();

        let err = driver
            .run(initial_pure_state(), &mut eval, &mut store)
            .unwrap_err();
        assert!(
            matches!(err, KkrScfError::NonFiniteState(_)),
            "fault {fault:?} expected NonFiniteState, got {err:?}"
        );
        // Step 2 must remain the last accepted committed state; step 3 was never committed.
        assert_eq!(store.commit_count(), 2);
        let kept = store.last_accepted().expect("step 2 committed");
        assert_eq!(kept.iteration, 2);
        assert!(!kept.converged);
        kept.validate().unwrap();
    }
}

#[test]
fn test_cpa_capped_and_residual_violations_reject_entire_step() {
    let tol = default_tolerances(10);

    // 1. Capped CPA contour point MUST reject even when reported residuals are tiny (1e-13).
    {
        let driver = KkrScfDriver::new(tol, false).unwrap();
        let mut eval =
            MockScfEvaluator::new(5, true).with_fault(3, StepFault::CpaCappedTinyResiduals);
        let mut store = InMemoryCheckpointStore::new();

        let err = driver
            .run(initial_two_component_state(), &mut eval, &mut store)
            .unwrap_err();
        match err {
            KkrScfError::CpaStepRejected {
                iteration,
                any_capped,
                any_nonfinite,
                cpa_tol,
                ..
            } => {
                assert_eq!(iteration, 3);
                assert!(any_capped);
                assert!(!any_nonfinite);
                assert_eq!(cpa_tol, tol.cpa_tol);
            }
            other => panic!("expected CpaStepRejected for capped CPA, got {other:?}"),
        }
        assert_eq!(store.commit_count(), 2);
        assert_eq!(store.last_accepted().unwrap().iteration, 2);
    }

    // 2. CPA t/tau residuals exceeding cpa_tol or non-finite flag MUST reject entire step.
    for fault in [
        StepFault::CpaTResidualAboveTol,
        StepFault::CpaTauResidualAboveTol,
        StepFault::CpaNonFiniteFlag,
    ] {
        let driver = KkrScfDriver::new(tol, false).unwrap();
        let mut eval = MockScfEvaluator::new(5, true).with_fault(3, fault);
        let mut store = InMemoryCheckpointStore::new();

        let err = driver
            .run(initial_two_component_state(), &mut eval, &mut store)
            .unwrap_err();
        assert!(
            matches!(err, KkrScfError::CpaStepRejected { iteration: 3, .. }),
            "fault {fault:?} expected CpaStepRejected at iter 3, got {err:?}"
        );
        assert_eq!(store.commit_count(), 2);
        assert_eq!(store.last_accepted().unwrap().iteration, 2);
    }
}

#[test]
fn test_iteration_cap_exhaustion_returns_not_converged() {
    let tol = default_tolerances(3);
    let driver = KkrScfDriver::new(tol, false).unwrap();
    let mut eval = MockScfEvaluator::new(8, true);
    let mut store = InMemoryCheckpointStore::new();

    let err = driver
        .run(initial_two_component_state(), &mut eval, &mut store)
        .unwrap_err();
    match err {
        KkrScfError::NotConverged {
            max_iterations,
            last_accepted_iteration,
            energy_diff_ha,
            ..
        } => {
            assert_eq!(max_iterations, 3);
            assert_eq!(last_accepted_iteration, 3);
            assert!(energy_diff_ha.is_some());
        }
        other => panic!("expected NotConverged, got {other:?}"),
    }
    assert_eq!(store.commit_count(), 3);
    assert!(!store.last_accepted().unwrap().converged);
}

#[test]
fn test_commit_failure_preserves_previous_state_and_resumes_cleanly() {
    let tol = default_tolerances(6);
    let initial = initial_two_component_state();

    // First run: commit steps 1 and 2, inject I/O failure on step 3 commit.
    let mut store = InMemoryCheckpointStore::new().with_fail_on_iteration(3);
    let mut eval_run1 = MockScfEvaluator::new(4, true);
    let driver_run1 = KkrScfDriver::new(tol, false).unwrap();
    let err = driver_run1
        .run(initial.clone(), &mut eval_run1, &mut store)
        .unwrap_err();
    assert!(matches!(err, KkrScfError::CheckpointIo(_)));
    assert_eq!(store.commit_count(), 2);
    assert_eq!(store.last_accepted().unwrap().iteration, 2);

    // Clear fault injection and resume from step 2 -> should converge on step 4.
    store.set_fail_on_iteration(None);
    let mut eval_run2 = MockScfEvaluator::new(4, true);
    let driver_run2 = KkrScfDriver::new(tol, true).unwrap();
    let outcome = driver_run2
        .run(initial, &mut eval_run2, &mut store)
        .unwrap();
    assert_eq!(outcome.resumed_from_iteration, Some(2));
    assert_eq!(eval_run2.calls, vec![3, 4]);
    assert!(outcome.final_state.converged);
    assert_eq!(outcome.final_state.iteration, 4);
    assert_eq!(outcome.history.len(), 2);
    assert_eq!(store.last_accepted().unwrap().iteration, 4);
}

#[test]
fn test_structural_and_consistency_audits_fail_closed() {
    let tol = default_tolerances(10);

    // 1. Wrong proposed iteration index fails closed.
    let driver = KkrScfDriver::new(tol, false).unwrap();
    let mut bad_iter =
        MockScfEvaluator::new(4, false).with_fault(2, StepFault::WrongIterationNumber);
    let mut store = InMemoryCheckpointStore::new();
    let err = driver
        .run(initial_pure_state(), &mut bad_iter, &mut store)
        .unwrap_err();
    assert!(matches!(err, KkrScfError::InvalidState(_)));
    assert_eq!(store.last_accepted().unwrap().iteration, 1);

    // 2. State residuals under-reporting contour CPA summary fail closed.
    let mut under_rep =
        MockScfEvaluator::new(4, true).with_fault(2, StepFault::UnderReportedStateCpaResidual);
    let mut store2 = InMemoryCheckpointStore::new();
    let err2 = driver
        .run(initial_two_component_state(), &mut under_rep, &mut store2)
        .unwrap_err();
    assert!(matches!(err2, KkrScfError::InvalidState(_)));
    assert_eq!(store2.last_accepted().unwrap().iteration, 1);

    // 3. Resuming from a checkpoint with mismatched component labels fails closed with CheckpointCorrupt.
    let mut mismatched = initial_two_component_state();
    mismatched.iteration = 2;
    mismatched.components[0].label = "X".into();
    let mut store3 = InMemoryCheckpointStore::with_initial(mismatched);
    let mut eval3 = MockScfEvaluator::new(4, true);
    let resume_driver = KkrScfDriver::new(tol, true).unwrap();
    let err3 = resume_driver
        .run(initial_two_component_state(), &mut eval3, &mut store3)
        .unwrap_err();
    assert!(matches!(err3, KkrScfError::CheckpointCorrupt(_)));
    assert!(eval3.calls.is_empty());
}

#[test]
fn test_resume_from_converged_checkpoint_respects_tolerance_tightening() {
    let loose = default_tolerances(6);
    let initial = initial_pure_state();
    let mut store = InMemoryCheckpointStore::new();
    let mut eval1 = MockScfEvaluator::new(3, false);
    let out1 = KkrScfDriver::new(loose, false)
        .unwrap()
        .run(initial.clone(), &mut eval1, &mut store)
        .unwrap();
    assert_eq!(out1.final_state.iteration, 3);

    // Resume with same tolerance -> short-circuits cleanly without extra steps.
    let mut eval_noop = MockScfEvaluator::new(10, false);
    let out_same = KkrScfDriver::new(loose, true)
        .unwrap()
        .run(initial.clone(), &mut eval_noop, &mut store)
        .unwrap();
    assert_eq!(out_same.resumed_from_iteration, Some(3));
    assert!(out_same.history.is_empty());
    assert!(eval_noop.calls.is_empty());

    // Resume with much tighter tolerance -> continues iterating until satisfied.
    let mut tight = loose;
    tight.energy_tol_ha = 1e-12;
    tight.potential_rms_tol_ha = 1e-12;
    tight.charge_tol = 1e-12;
    // Note: store's state had 1e-9 residuals, which do not satisfy 1e-12.
    let loaded = store.load_last_accepted().unwrap().unwrap();
    assert!(!loaded.residuals.satisfies(&tight));
    let mut eval_tight = MockScfEvaluator::new(5, false);
    // MockScfEvaluator uses 1e-9 at goal, so tighten tol to 5e-9 only on step 5? No:
    // verify it attempts iterations 4.. and hits NotConverged rather than blindly trusting converged=true!
    let err_tight = KkrScfDriver::new(tight, true)
        .unwrap()
        .run(initial, &mut eval_tight, &mut store)
        .unwrap_err();
    assert!(matches!(err_tight, KkrScfError::NotConverged { .. }));
    assert!(!eval_tight.calls.is_empty());
    assert_eq!(eval_tight.calls[0], 4);
}
