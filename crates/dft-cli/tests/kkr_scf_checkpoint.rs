//! Transactional file checkpoint commit, restart, and fault-injection tests for
//! `dft_cli::kkr_checkpoint` (Workstream C, Issue #221 — abstract fixtures only).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use dft_cli::kkr_checkpoint::{FileTransactionalKkrStore, sha256_hex, write_file_atomic};
use dft_physics::kkr::cpa_electrostatics::CpaElectrostaticsModel;
use dft_physics::kkr::dirac_core::{C_LIGHT_AU, DiracCoreSolverConfig, DiracCoreStateSpec};
use dft_physics::kkr::scalar_rel::ValenceRelativityMode;
use dft_physics::kkr::scf_contract::{
    CpaContourSummary, KKR_SCF_STATE_SCHEMA_VERSION, KkrScfAcceptedState, KkrScfCheckpointStore,
    KkrScfComponentState, KkrScfError, KkrScfResiduals, KkrScfStepEvaluator, KkrScfStepProposal,
    KkrScfTolerances,
};
use dft_physics::kkr::scf_control::KkrScfDriver;
use dft_physics::kkr::vwn::KkrXcFunctional;
use dft_physics::kkr::w2_contract::{
    KkrCheckpointPhysicsFingerprint, KkrCoreUpdateMode, KkrWeek2PhysicsOptions,
};

static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let pid = std::process::id();
        let seq = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("baandi_kkr_ckpt_{tag}_{pid}_{seq}"));
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn count_tmp_files(dir: &Path) -> usize {
    fs::read_dir(dir)
        .expect("read temp dir")
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
        .count()
}

fn default_tolerances(max_iterations: usize) -> KkrScfTolerances {
    KkrScfTolerances {
        max_iterations,
        energy_tol_ha: 1e-6,
        charge_tol: 1e-6,
        potential_rms_tol_ha: 1e-5,
        cpa_tol: 1e-8,
    }
}

fn abstract_initial_state() -> KkrScfAcceptedState {
    let r = vec![0.05, 0.25, 0.85, 2.10];
    let mk = |label: &str, conc: f64, z: f64, shift: f64| KkrScfComponentState {
        label: label.into(),
        concentration: conc,
        atomic_number_z: z,
        core_electrons: 2.0,
        r_bohr: r.clone(),
        v_in_ha: r.iter().map(|&ri| -z / ri + shift).collect(),
        v_out_ha: r.iter().map(|&ri| -z / ri + shift).collect(),
        n_val_r: vec![0.12, 0.07, 0.03, 0.01],
        n_core_r: vec![0.40, 0.08, 0.01, 0.0],
        valence_electrons: z - 2.0,
    };
    KkrScfAcceptedState {
        schema_version: KKR_SCF_STATE_SCHEMA_VERSION,
        iteration: 0,
        e_fermi_ha: 0.22,
        v_mtz_ha: 0.0,
        total_energy_ha: -12.25,
        residuals: KkrScfResiduals {
            energy_diff_ha: None,
            charge_neutrality_err: 1e-2,
            density_rms: 1e-2,
            potential_rms_ha: 1e-2,
            max_cpa_t_residual: 0.0,
            max_cpa_tau_residual: 0.0,
        },
        components: vec![mk("A", 0.5, 4.0, 0.04), mk("B", 0.5, 5.0, -0.04)],
        converged: false,
        lmax: None,
        k_mesh: None,
    }
}

struct MockStepEvaluator {
    converge_at: usize,
    cpa_fail_at: Option<usize>,
    calls: Vec<usize>,
}

impl MockStepEvaluator {
    fn new(converge_at: usize, cpa_fail_at: Option<usize>) -> Self {
        Self {
            converge_at,
            cpa_fail_at,
            calls: Vec::new(),
        }
    }
}

impl KkrScfStepEvaluator for MockStepEvaluator {
    fn evaluate_step(
        &mut self,
        iteration: usize,
        current: &KkrScfAcceptedState,
    ) -> Result<KkrScfStepProposal, KkrScfError> {
        self.calls.push(iteration);
        let scale = if iteration >= self.converge_at {
            1e-9
        } else {
            10.0_f64.powi(-(iteration as i32))
        };

        let mut next = current.clone();
        next.iteration = iteration;
        next.e_fermi_ha = current.e_fermi_ha + 0.002 * scale;
        next.total_energy_ha = current.total_energy_ha - scale;
        for comp in &mut next.components {
            for (vi, vo) in comp.v_in_ha.iter_mut().zip(comp.v_out_ha.iter_mut()) {
                *vo = *vi + 0.4 * scale;
                *vi += 0.2 * scale;
            }
        }

        let capped = self.cpa_fail_at == Some(iteration);
        let cpa_summary = CpaContourSummary {
            points_evaluated: 12,
            max_cpa_iterations: if capped { 200 } else { 14 },
            max_cpa_t_residual: if capped { 1e-3 } else { 2e-11 },
            max_cpa_tau_residual: if capped { 1e-3 } else { 3e-11 },
            any_capped: capped,
            any_nonfinite: false,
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

        Ok(KkrScfStepProposal {
            next_state: next,
            cpa_summary,
        })
    }
}

#[test]
fn test_file_store_roundtrip_and_sha256_integrity() {
    let tmp = TempDirGuard::new("roundtrip");
    let ckpt_path = tmp.path().join("kkr_scf_checkpoint.json");
    let mut store = FileTransactionalKkrStore::new(&ckpt_path);

    assert!(store.load_last_accepted().unwrap().is_none());
    assert!(store.read_verified_payload_sha256().unwrap().is_none());

    let mut state = abstract_initial_state();
    state.iteration = 2;
    state.residuals.energy_diff_ha = Some(1.25e-4);
    store.commit_accepted(&state).unwrap();

    assert_eq!(count_tmp_files(tmp.path()), 0);
    let sha = store
        .read_verified_payload_sha256()
        .unwrap()
        .expect("digest present");
    assert_eq!(sha.len(), 64);
    assert!(sha.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));

    let loaded = store.load_last_accepted().unwrap().expect("state reloaded");
    assert_eq!(loaded, state);
}

#[test]
fn test_transactional_restart_after_step3_cpa_failure() {
    let tmp = TempDirGuard::new("restart_cpa_fail");
    let ckpt_path = tmp.path().join("checkpoint.json");
    let initial = abstract_initial_state();
    let tol = default_tolerances(6);

    // Run 1: commits steps 1 and 2, rejects step 3 due to capped CPA point.
    let mut store1 = FileTransactionalKkrStore::new(&ckpt_path);
    let mut eval1 = MockStepEvaluator::new(4, Some(3));
    let err = KkrScfDriver::new(tol, false)
        .unwrap()
        .run(initial.clone(), &mut eval1, &mut store1)
        .unwrap_err();
    assert!(matches!(
        err,
        KkrScfError::CpaStepRejected {
            iteration: 3,
            any_capped: true,
            ..
        }
    ));
    assert_eq!(count_tmp_files(tmp.path()), 0);

    // Verify checkpoint on disk still equals step 2 with valid SHA-256.
    let sha_step2 = store1
        .read_verified_payload_sha256()
        .unwrap()
        .expect("step 2 digest");
    let step2 = store1
        .load_last_accepted()
        .unwrap()
        .expect("step 2 persisted");
    assert_eq!(step2.iteration, 2);
    assert!(!step2.converged);

    // Run 2: resume from disk checkpoint with healthy evaluator -> converges at step 4.
    let mut store2 = FileTransactionalKkrStore::new(&ckpt_path);
    let mut eval2 = MockStepEvaluator::new(4, None);
    let outcome = KkrScfDriver::new(tol, true)
        .unwrap()
        .run(initial, &mut eval2, &mut store2)
        .unwrap();
    assert_eq!(outcome.resumed_from_iteration, Some(2));
    assert_eq!(eval2.calls, vec![3, 4]);
    assert!(outcome.final_state.converged);
    assert_eq!(outcome.final_state.iteration, 4);
    assert_eq!(outcome.history.len(), 2);
    assert_eq!(count_tmp_files(tmp.path()), 0);

    let sha_step4 = store2
        .read_verified_payload_sha256()
        .unwrap()
        .expect("step 4 digest");
    assert_ne!(sha_step2, sha_step4);
    let step4 = store2.load_last_accepted().unwrap().unwrap();
    assert_eq!(step4, outcome.final_state);
}

#[test]
fn test_transactional_restart_after_step3_io_commit_failure() {
    let tmp = TempDirGuard::new("restart_io_fail");
    let ckpt_path = tmp.path().join("checkpoint.json");
    let initial = abstract_initial_state();
    let tol = default_tolerances(6);

    // Run 1: inject commit I/O failure on step 3.
    let mut store1 = FileTransactionalKkrStore::new(&ckpt_path).with_fail_on_iteration(3);
    let mut eval1 = MockStepEvaluator::new(4, None);
    let err = KkrScfDriver::new(tol, false)
        .unwrap()
        .run(initial.clone(), &mut eval1, &mut store1)
        .unwrap_err();
    assert!(matches!(err, KkrScfError::CheckpointIo(_)));
    assert_eq!(count_tmp_files(tmp.path()), 0);

    let kept = store1.load_last_accepted().unwrap().unwrap();
    assert_eq!(kept.iteration, 2);
    assert!(!kept.converged);

    // Run 2: clear fault, resume from step 2 -> converge cleanly at step 4.
    store1.set_fail_on_iteration(None);
    let mut eval2 = MockStepEvaluator::new(4, None);
    let outcome = KkrScfDriver::new(tol, true)
        .unwrap()
        .run(initial, &mut eval2, &mut store1)
        .unwrap();
    assert_eq!(outcome.resumed_from_iteration, Some(2));
    assert_eq!(eval2.calls, vec![3, 4]);
    assert!(outcome.final_state.converged);
    assert_eq!(outcome.final_state.iteration, 4);
}

#[test]
fn test_corrupt_truncated_bitflip_and_unknown_field_checkpoints_fail_closed() {
    let tmp = TempDirGuard::new("corrupt");
    let ckpt_path = tmp.path().join("checkpoint.json");
    let mut store = FileTransactionalKkrStore::new(&ckpt_path);

    let mut state = abstract_initial_state();
    state.iteration = 1;
    state.residuals.energy_diff_ha = Some(1e-3);
    store.commit_accepted(&state).unwrap();
    let original = fs::read_to_string(&ckpt_path).unwrap();

    // 1. Truncated file fails closed with CheckpointCorrupt.
    fs::write(&ckpt_path, &original[..original.len() / 2]).unwrap();
    assert!(matches!(
        store.load_last_accepted(),
        Err(KkrScfError::CheckpointCorrupt(_))
    ));

    // 2. Single-value tamper inside valid JSON fails SHA-256 check with CheckpointCorrupt.
    let tampered_val = original.replacen("\"iteration\": 1", "\"iteration\": 9", 1);
    assert_ne!(tampered_val, original);
    fs::write(&ckpt_path, &tampered_val).unwrap();
    assert!(matches!(
        store.load_last_accepted(),
        Err(KkrScfError::CheckpointCorrupt(_))
    ));

    // 3. Tampered payload_sha256 fails with CheckpointCorrupt.
    let mut parsed: serde_json::Value = serde_json::from_str(&original).unwrap();
    parsed["payload_sha256"] = serde_json::Value::String("0".repeat(64));
    fs::write(&ckpt_path, serde_json::to_vec_pretty(&parsed).unwrap()).unwrap();
    assert!(matches!(
        store.load_last_accepted(),
        Err(KkrScfError::CheckpointCorrupt(_))
    ));

    // 4. Unsupported schema_version fails with CheckpointCorrupt.
    let mut bad_ver: serde_json::Value = serde_json::from_str(&original).unwrap();
    bad_ver["schema_version"] = serde_json::json!(99);
    fs::write(&ckpt_path, serde_json::to_vec_pretty(&bad_ver).unwrap()).unwrap();
    assert!(matches!(
        store.load_last_accepted(),
        Err(KkrScfError::CheckpointCorrupt(_))
    ));

    // 5. Unknown field rejected by deny_unknown_fields -> CheckpointCorrupt.
    let mut extra_field: serde_json::Value = serde_json::from_str(&original).unwrap();
    extra_field["unexpected_key"] = serde_json::json!(true);
    fs::write(&ckpt_path, serde_json::to_vec_pretty(&extra_field).unwrap()).unwrap();
    assert!(matches!(
        store.load_last_accepted(),
        Err(KkrScfError::CheckpointCorrupt(_))
    ));
}

#[test]
fn test_iteration_cap_writes_no_final_good_artifact() {
    let tmp = TempDirGuard::new("cap_no_artifact");
    let ckpt_path = tmp.path().join("checkpoint.json");
    let final_artifact_path = tmp.path().join("final_scf_result.json");

    let mut store = FileTransactionalKkrStore::new(&ckpt_path);
    let mut eval = MockStepEvaluator::new(6, None);
    let driver = KkrScfDriver::new(default_tolerances(2), false).unwrap();

    let res = driver.run(abstract_initial_state(), &mut eval, &mut store);
    assert!(matches!(
        res,
        Err(KkrScfError::NotConverged {
            max_iterations: 2,
            last_accepted_iteration: 2,
            ..
        })
    ));

    // Transactional artifact publication occurs only on Ok(outcome).
    if let Ok(outcome) = res {
        let payload = format!("converged_iter={}", outcome.final_state.iteration);
        write_file_atomic(&final_artifact_path, payload.as_bytes()).unwrap();
    }
    assert!(!final_artifact_path.exists());
    let persisted = store.load_last_accepted().unwrap().unwrap();
    assert_eq!(persisted.iteration, 2);
    assert!(!persisted.converged);
}

#[test]
fn test_write_file_atomic_replaces_and_cleans_up_on_error() {
    let tmp = TempDirGuard::new("atomic_write");
    let target = tmp.path().join("artifact.dat");

    write_file_atomic(&target, b"first-version").unwrap();
    assert_eq!(fs::read(&target).unwrap(), b"first-version");
    assert_eq!(count_tmp_files(tmp.path()), 0);
    assert_eq!(
        sha256_hex(b"first-version"),
        "84029356610e459263420df02206b06643128d0d45bb32879caecb0cbfb90d0a"
    );

    write_file_atomic(&target, b"second-version").unwrap();
    assert_eq!(fs::read(&target).unwrap(), b"second-version");
    assert_eq!(count_tmp_files(tmp.path()), 0);

    // Renaming a file over an existing directory fails on Unix; temp file must be cleaned up.
    let existing_dir = tmp.path().join("cannot_overwrite_dir");
    fs::create_dir(&existing_dir).unwrap();
    let err = write_file_atomic(&existing_dir, b"should-fail").unwrap_err();
    assert!(matches!(err, KkrScfError::CheckpointIo(_)));
    assert!(existing_dir.is_dir());
    assert_eq!(count_tmp_files(tmp.path()), 0);
}

fn week2_full_opt_in_options() -> KkrWeek2PhysicsOptions {
    let mut opts = KkrWeek2PhysicsOptions::week1_default();
    opts.valence_relativity = ValenceRelativityMode::ScalarRelativistic {
        speed_of_light_au: C_LIGHT_AU,
    };
    opts.xc_functional = KkrXcFunctional::LdaVwn5;
    opts.core_update = KkrCoreUpdateMode::LiveCore {
        solver: DiracCoreSolverConfig::fully_relativistic(),
        component_shells: vec![
            vec![DiracCoreStateSpec { n: 1, kappa: -1 }],
            vec![DiracCoreStateSpec { n: 1, kappa: -1 }],
        ],
    };
    opts.electrostatics = CpaElectrostaticsModel::ScreenedImpurityAsa { beta_scr: 0.7 };
    opts
}

#[test]
fn test_legacy_week1_checkpoint_without_fingerprint_loads_and_resumes_under_week1_default() {
    let tmp = TempDirGuard::new("legacy_w1");
    let ckpt_path = tmp.path().join("legacy_checkpoint.json");
    let initial = abstract_initial_state();
    let tol = default_tolerances(6);

    // Produce a step-2 checkpoint, then explicitly strip the Week-2 fingerprint keys
    // so the file on disk is bit-for-bit a legacy Week-1 v1 checkpoint.
    let mut store1 = FileTransactionalKkrStore::new(&ckpt_path);
    let mut eval1 = MockStepEvaluator::new(4, Some(3));
    let _ = KkrScfDriver::new(tol, false)
        .unwrap()
        .run(initial.clone(), &mut eval1, &mut store1)
        .unwrap_err();

    let mut json_val: serde_json::Value =
        serde_json::from_slice(&fs::read(&ckpt_path).unwrap()).unwrap();
    let obj = json_val.as_object_mut().unwrap();
    obj.remove("physics_fingerprint");
    obj.remove("physics_fingerprint_sha256");
    assert!(!obj.contains_key("physics_fingerprint"));
    assert!(!obj.contains_key("physics_fingerprint_sha256"));
    fs::write(&ckpt_path, serde_json::to_vec_pretty(&json_val).unwrap()).unwrap();

    // Legacy checkpoint loads cleanly under week1_default and resumes to convergence.
    let mut store2 = FileTransactionalKkrStore::new(&ckpt_path);
    assert_eq!(
        store2.read_verified_physics_fingerprint().unwrap(),
        Some(KkrCheckpointPhysicsFingerprint::week1_default())
    );
    let mut eval2 = MockStepEvaluator::new(4, None);
    let outcome = KkrScfDriver::new(tol, true)
        .unwrap()
        .run(initial, &mut eval2, &mut store2)
        .unwrap();
    assert_eq!(outcome.resumed_from_iteration, Some(2));
    assert_eq!(eval2.calls, vec![3, 4]);
    assert!(outcome.final_state.converged);
    assert_eq!(outcome.final_state.iteration, 4);
}

#[test]
fn test_week1_checkpoint_rejects_incompatible_week2_resume_and_preserves_disk_file() {
    let tmp = TempDirGuard::new("w1_vs_w2_reject");
    let ckpt_path = tmp.path().join("checkpoint.json");
    let initial = abstract_initial_state();
    let tol = default_tolerances(6);

    // Write a legacy Week-1 checkpoint at step 2 (omitting physics_fingerprint).
    let mut store_w1 = FileTransactionalKkrStore::new(&ckpt_path);
    let mut eval1 = MockStepEvaluator::new(4, Some(3));
    let _ = KkrScfDriver::new(tol, false)
        .unwrap()
        .run(initial.clone(), &mut eval1, &mut store_w1)
        .unwrap_err();
    let mut json_val: serde_json::Value =
        serde_json::from_slice(&fs::read(&ckpt_path).unwrap()).unwrap();
    json_val
        .as_object_mut()
        .unwrap()
        .remove("physics_fingerprint");
    json_val
        .as_object_mut()
        .unwrap()
        .remove("physics_fingerprint_sha256");
    let legacy_bytes = serde_json::to_vec_pretty(&json_val).unwrap();
    fs::write(&ckpt_path, &legacy_bytes).unwrap();

    // Build 4 incompatible Week-2 fingerprints: scalar_relativistic, lda_vwn5, dirac_live, screened_impurity_asa.
    let mut opt_sr = KkrWeek2PhysicsOptions::week1_default();
    opt_sr.valence_relativity = ValenceRelativityMode::ScalarRelativistic {
        speed_of_light_au: C_LIGHT_AU,
    };

    let mut opt_vwn5 = KkrWeek2PhysicsOptions::week1_default();
    opt_vwn5.xc_functional = KkrXcFunctional::LdaVwn5;

    let mut opt_dirac = KkrWeek2PhysicsOptions::week1_default();
    opt_dirac.core_update = KkrCoreUpdateMode::LiveCore {
        solver: DiracCoreSolverConfig::fully_relativistic(),
        component_shells: vec![
            vec![DiracCoreStateSpec { n: 1, kappa: -1 }],
            vec![DiracCoreStateSpec { n: 1, kappa: -1 }],
        ],
    };

    let mut opt_sim = KkrWeek2PhysicsOptions::week1_default();
    opt_sim.electrostatics = CpaElectrostaticsModel::ScreenedImpurityAsa { beta_scr: 0.7 };

    for (expected_field, opts) in [
        ("valence_relativity", opt_sr),
        ("xc_functional", opt_vwn5),
        ("core_mode", opt_dirac),
        ("electrostatics_model", opt_sim),
    ] {
        let mut store_w2 = FileTransactionalKkrStore::with_expected_fingerprint(
            &ckpt_path,
            opts.checkpoint_fingerprint(),
        );
        let mut eval2 = MockStepEvaluator::new(4, None);
        let err = KkrScfDriver::new(tol, true)
            .unwrap()
            .run(initial.clone(), &mut eval2, &mut store_w2)
            .unwrap_err();
        match err {
            KkrScfError::CheckpointCorrupt(msg) => {
                assert!(
                    msg.contains(expected_field),
                    "expected mismatch message to cite '{expected_field}', got: {msg}"
                );
            }
            other => panic!("expected CheckpointCorrupt for {expected_field}, got {other:?}"),
        }
        assert!(eval2.calls.is_empty());
        // Checkpoint file on disk must remain byte-for-byte intact.
        assert_eq!(fs::read(&ckpt_path).unwrap(), legacy_bytes);
    }
}

#[test]
fn test_week2_opt_in_checkpoint_commit_resume_tamper_and_param_mismatch() {
    let tmp = TempDirGuard::new("w2_opt_in");
    let ckpt_path = tmp.path().join("w2_checkpoint.json");
    let initial = abstract_initial_state();
    let tol = default_tolerances(6);
    let opts = week2_full_opt_in_options();
    let fp = opts.checkpoint_fingerprint();

    // 1. Commit steps 1 & 2 with full Week-2 fingerprint, fail step 3, resume to step 4.
    let mut store1 = FileTransactionalKkrStore::with_expected_fingerprint(&ckpt_path, fp.clone());
    let mut eval1 = MockStepEvaluator::new(4, Some(3));
    let err = KkrScfDriver::new(tol, false)
        .unwrap()
        .run(initial.clone(), &mut eval1, &mut store1)
        .unwrap_err();
    assert!(matches!(
        err,
        KkrScfError::CpaStepRejected { iteration: 3, .. }
    ));
    assert_eq!(
        store1.read_verified_physics_fingerprint().unwrap(),
        Some(fp.clone())
    );

    let mut store2 =
        FileTransactionalKkrStore::new(&ckpt_path).with_physics_fingerprint(fp.clone());
    let mut eval2 = MockStepEvaluator::new(4, None);
    let outcome = KkrScfDriver::new(tol, true)
        .unwrap()
        .run(initial, &mut eval2, &mut store2)
        .unwrap();
    assert_eq!(outcome.resumed_from_iteration, Some(2));
    assert_eq!(eval2.calls, vec![3, 4]);
    assert!(outcome.final_state.converged);
    assert_eq!(outcome.final_state.iteration, 4);
    assert_eq!(count_tmp_files(tmp.path()), 0);

    let valid_bytes = fs::read(&ckpt_path).unwrap();

    // 2. Reject mismatched beta_scr, core_shell_specs, and valence_speed_of_light_au.
    let mut bad_beta = fp.clone();
    bad_beta.beta_scr = Some(0.65);
    let err_beta = FileTransactionalKkrStore::with_expected_fingerprint(&ckpt_path, bad_beta)
        .load_last_accepted()
        .unwrap_err();
    assert!(
        matches!(&err_beta, KkrScfError::CheckpointCorrupt(m) if m.contains("beta_scr")),
        "expected beta_scr mismatch, got {err_beta:?}"
    );

    let mut bad_shells = fp.clone();
    bad_shells.core_shell_specs = vec![vec![(1, -1), (2, -1)], vec![(1, -1)]];
    let err_shells = FileTransactionalKkrStore::with_expected_fingerprint(&ckpt_path, bad_shells)
        .load_last_accepted()
        .unwrap_err();
    assert!(
        matches!(&err_shells, KkrScfError::CheckpointCorrupt(m) if m.contains("core_shell_specs")),
        "expected core_shell_specs mismatch, got {err_shells:?}"
    );

    let mut bad_c = fp.clone();
    bad_c.valence_speed_of_light_au = Some(130.0);
    let err_c = FileTransactionalKkrStore::with_expected_fingerprint(&ckpt_path, bad_c)
        .load_last_accepted()
        .unwrap_err();
    assert!(
        matches!(&err_c, KkrScfError::CheckpointCorrupt(m) if m.contains("valence_speed_of_light_au")),
        "expected valence_speed_of_light_au mismatch, got {err_c:?}"
    );

    // 3. Tampering with physics_fingerprint on disk (or stripping its digest) fails closed.
    let valid_text = String::from_utf8(valid_bytes.clone()).unwrap();
    let tampered_fp = valid_text.replacen("\"lda_vwn5\"", "\"lda_pz81\"", 1);
    assert_ne!(tampered_fp, valid_text);
    fs::write(&ckpt_path, &tampered_fp).unwrap();
    let err_tamper = FileTransactionalKkrStore::with_expected_fingerprint(&ckpt_path, fp.clone())
        .load_last_accepted()
        .unwrap_err();
    assert!(
        matches!(&err_tamper, KkrScfError::CheckpointCorrupt(m) if m.contains("physics_fingerprint SHA-256 mismatch")),
        "expected fingerprint digest mismatch, got {err_tamper:?}"
    );

    let mut stripped_sha: serde_json::Value = serde_json::from_slice(&valid_bytes).unwrap();
    stripped_sha
        .as_object_mut()
        .unwrap()
        .remove("physics_fingerprint_sha256");
    fs::write(
        &ckpt_path,
        serde_json::to_vec_pretty(&stripped_sha).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        FileTransactionalKkrStore::with_expected_fingerprint(&ckpt_path, fp).load_last_accepted(),
        Err(KkrScfError::CheckpointCorrupt(_))
    ));
}
