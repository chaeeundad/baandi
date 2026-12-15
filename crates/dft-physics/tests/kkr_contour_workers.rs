//! Synthetic tests for bounded pure-metal and multicomponent CPA contour worker parallelism
//! (Issue #221).
//!
//! Covers all pure-metal and multicomponent CPA invariants on fast synthetic fixtures
//! (`< 10 s` total in debug):
//! 1. Bit-for-bit (`to_bits()`) parity across `contour_workers = 1, 2, 8` (and cap `> n_nodes`)
//!    for both `NonRelativistic` and `ScalarRelativistic` modes over multi-step live-core SCF
//!    for pure metals AND binary CPA alloys (including `cpa_dual_start_check = true`).
//! 2. Out-of-order completion under staggered reverse per-index delays proving non-sequential
//!    completion order while producing bit-identical reduced outputs to serial.
//! 3. Forced indexed failures (single index `k`, simultaneous `i < j` where `j` finishes first,
//!    and unconverged/bad-contour CPA) proving lowest-index deterministic error reporting, zero
//!    silent retries (exact atomic call count `== 1` per started node), and zero mutation of
//!    `AsaKkrScfEvaluator` state across failed steps.
//! 4. Binary CPA physics invariants at `contour_workers = 8`: identical-species (`A == B`)
//!    reduction to pure metal, pure-endpoint limit `c = (0.9999, 0.0001)`, and component swap
//!    symmetry `[(A, 0.6), (B, 0.4)]` vs `[(B, 0.4), (A, 0.6)]`.
//! 5. Default serial (`contour_workers == 1`) preservation and fail-closed `contour_workers == 0`
//!    guards.

use std::f64::consts::PI;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use dft_geometry::Cell;
use dft_physics::kkr::conventions::{KkrConventions, SpinNormalization};
use dft_physics::kkr::cpa::CpaConfig;
use dft_physics::kkr::dirac_core::{DiracCoreSolverConfig, DiracCoreStateSpec};
use dft_physics::kkr::scalar_rel::ValenceRelativityMode;
use dft_physics::kkr::scattering::SphericalMuffinTinPotential;
use dft_physics::kkr::scf_contract::{
    KkrContourConfig, KkrScfAcceptedState, KkrScfComponentState, KkrScfError, KkrScfMixing,
    KkrScfStepEvaluator, KkrScfStepProposal,
};
use dft_physics::kkr::scf_physics::{
    AsaKkrScfConfig, AsaKkrScfEvaluator, ContourNodeTestHook, FermiSolveConfig,
    build_semicircular_contour, evaluate_contour_valence_charge_with_workers,
    evaluate_contour_valence_charge_with_workers_and_hook, make_initial_scf_state,
};
use dft_physics::kkr::tau_dos::{BrillouinZoneTau, fcc_cubic_ibz_kpoints};
use dft_physics::kkr::vwn::KkrXcFunctional;
use dft_physics::kkr::w2_contract::{KkrCoreUpdateMode, KkrWeek2PhysicsOptions};

fn fcc_cell_for_r_ws(r_ws_bohr: f64) -> Cell {
    let a = ((16.0 * PI) / 3.0).cbrt() * r_ws_bohr;
    Cell::from_user_rows_bohr([
        [0.0, 0.5 * a, 0.5 * a],
        [0.5 * a, 0.0, 0.5 * a],
        [0.5 * a, 0.5 * a, 0.0],
    ])
    .expect("valid fcc cell")
}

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

struct SyntheticPureFixture {
    cell: Cell,
    kpoints: Vec<dft_geometry::kpoints::KPoint>,
    scf_cfg: AsaKkrScfConfig,
    init: KkrScfAcceptedState,
    r_bohr: Vec<f64>,
    v_in_ha: Vec<f64>,
}

fn build_synthetic_pure_fixture(
    lmax: usize,
    n_k_mesh: usize,
    n_contour: usize,
) -> SyntheticPureFixture {
    let r_ws = 2.4_f64;
    let r_bohr = log_radial_mesh(1e-5, r_ws, 65);
    let cell = fcc_cell_for_r_ws(r_ws);
    let kpoints = fcc_cubic_ibz_kpoints(n_k_mesh).expect("valid IBZ mesh");
    let v_in_ha = screened_coulomb_vec(&r_bohr, 4.0, 1.8);
    let vol_ws = (4.0 * PI / 3.0) * r_ws.powi(3);
    let comp = KkrScfComponentState {
        label: "M4".to_string(),
        concentration: 1.0,
        atomic_number_z: 4.0,
        core_electrons: 2.0,
        r_bohr: r_bohr.clone(),
        v_in_ha: v_in_ha.clone(),
        v_out_ha: v_in_ha.clone(),
        n_val_r: vec![2.0 / vol_ws; r_bohr.len()],
        n_core_r: vec![0.0; r_bohr.len()],
        valence_electrons: 2.0,
    };
    let init = make_initial_scf_state(0.15, 0.0, vec![comp]).expect("valid initial state");
    let scf_cfg = AsaKkrScfConfig {
        lmax,
        spin: SpinNormalization::NonmagneticSpinSummed,
        contour: KkrContourConfig {
            e_bot_ha: -1.2,
            n_points: n_contour,
            min_imag_ha: 0.01,
        },
        mixing: KkrScfMixing::Anderson {
            beta: 0.25,
            history: 4,
        },
        cpa: CpaConfig::default(),
        fermi_solve: FermiSolveConfig {
            charge_tol: 1e-8,
            ..FermiSolveConfig::default()
        },
    };
    SyntheticPureFixture {
        cell,
        kpoints,
        scf_cfg,
        init,
        r_bohr,
        v_in_ha,
    }
}

fn week2_live_core_opts(valence_relativity: ValenceRelativityMode) -> KkrWeek2PhysicsOptions {
    let spec_1s = DiracCoreStateSpec::new(1, -1).expect("1s1/2");
    let solver = match valence_relativity {
        ValenceRelativityMode::NonRelativistic => DiracCoreSolverConfig::non_relativistic(),
        ValenceRelativityMode::ScalarRelativistic { .. }
        | ValenceRelativityMode::FullyRelativistic => DiracCoreSolverConfig::fully_relativistic(),
    };
    KkrWeek2PhysicsOptions {
        valence_relativity,
        core_update: KkrCoreUpdateMode::LiveCore {
            solver,
            component_shells: vec![vec![spec_1s]],
        },
        xc_functional: KkrXcFunctional::LdaVwn5,
        ..KkrWeek2PhysicsOptions::week1_default()
    }
}

fn assert_vec_bits_eq(label: &str, a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (idx, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}[{idx}] bit mismatch: {x:.17e} (0x{:016x}) vs {y:.17e} (0x{:016x})",
            x.to_bits(),
            y.to_bits()
        );
    }
}

fn assert_proposal_bits_eq(label: &str, a: &KkrScfStepProposal, b: &KkrScfStepProposal) {
    let sa = &a.next_state;
    let sb = &b.next_state;
    assert_eq!(
        sa.e_fermi_ha.to_bits(),
        sb.e_fermi_ha.to_bits(),
        "{label}: e_fermi_ha"
    );
    assert_eq!(
        sa.v_mtz_ha.to_bits(),
        sb.v_mtz_ha.to_bits(),
        "{label}: v_mtz_ha"
    );
    assert_eq!(
        sa.total_energy_ha.to_bits(),
        sb.total_energy_ha.to_bits(),
        "{label}: total_energy_ha"
    );
    assert_eq!(
        sa.residuals.energy_diff_ha.map(f64::to_bits),
        sb.residuals.energy_diff_ha.map(f64::to_bits),
        "{label}: energy_diff_ha"
    );
    assert_eq!(
        sa.residuals.charge_neutrality_err.to_bits(),
        sb.residuals.charge_neutrality_err.to_bits(),
        "{label}: charge_neutrality_err"
    );
    assert_eq!(
        sa.residuals.density_rms.to_bits(),
        sb.residuals.density_rms.to_bits(),
        "{label}: density_rms"
    );
    assert_eq!(
        sa.residuals.potential_rms_ha.to_bits(),
        sb.residuals.potential_rms_ha.to_bits(),
        "{label}: potential_rms_ha"
    );
    assert_eq!(
        sa.residuals.max_cpa_t_residual.to_bits(),
        sb.residuals.max_cpa_t_residual.to_bits(),
        "{label}: max_cpa_t_residual"
    );
    assert_eq!(
        sa.residuals.max_cpa_tau_residual.to_bits(),
        sb.residuals.max_cpa_tau_residual.to_bits(),
        "{label}: max_cpa_tau_residual"
    );
    assert_eq!(
        a.cpa_summary.points_evaluated, b.cpa_summary.points_evaluated,
        "{label}: cpa_summary.points_evaluated"
    );
    assert_eq!(
        a.cpa_summary.max_cpa_iterations, b.cpa_summary.max_cpa_iterations,
        "{label}: cpa_summary.max_cpa_iterations"
    );
    assert_eq!(
        a.cpa_summary.max_cpa_t_residual.to_bits(),
        b.cpa_summary.max_cpa_t_residual.to_bits(),
        "{label}: cpa_summary.max_cpa_t_residual"
    );
    assert_eq!(
        a.cpa_summary.max_cpa_tau_residual.to_bits(),
        b.cpa_summary.max_cpa_tau_residual.to_bits(),
        "{label}: cpa_summary.max_cpa_tau_residual"
    );
    assert_eq!(
        sa.components.len(),
        sb.components.len(),
        "{label}: components len"
    );
    for (i, (ca, cb)) in sa.components.iter().zip(sb.components.iter()).enumerate() {
        assert_eq!(
            ca.valence_electrons.to_bits(),
            cb.valence_electrons.to_bits(),
            "{label}: comp[{i}].valence_electrons"
        );
        assert_vec_bits_eq(
            &format!("{label}: comp[{i}].n_val_r"),
            &ca.n_val_r,
            &cb.n_val_r,
        );
        assert_vec_bits_eq(
            &format!("{label}: comp[{i}].n_core_r"),
            &ca.n_core_r,
            &cb.n_core_r,
        );
        assert_vec_bits_eq(
            &format!("{label}: comp[{i}].v_out_ha"),
            &ca.v_out_ha,
            &cb.v_out_ha,
        );
        assert_vec_bits_eq(
            &format!("{label}: comp[{i}].v_in_ha"),
            &ca.v_in_ha,
            &cb.v_in_ha,
        );
    }
}

fn accept_proposal(prop: &KkrScfStepProposal) -> KkrScfAcceptedState {
    prop.next_state.clone()
}

#[test]
fn workers_1_2_8_bit_for_bit_parity_nr_and_scalar_rel() {
    let fixture = build_synthetic_pure_fixture(1, 2, 12);

    for (mode_name, mode) in [
        ("non_relativistic", ValenceRelativityMode::NonRelativistic),
        (
            "scalar_relativistic",
            ValenceRelativityMode::scalar_relativistic_codata(),
        ),
    ] {
        let opts = week2_live_core_opts(mode);
        let run_two_steps = |workers: usize| {
            let bz = BrillouinZoneTau::new(
                fixture.cell.clone(),
                fixture.kpoints.clone(),
                fixture.scf_cfg.lmax,
            )
            .expect("bz");
            let mut ev = AsaKkrScfEvaluator::new_with_week2(bz, fixture.scf_cfg, opts.clone())
                .expect("ev")
                .with_contour_workers(workers)
                .expect("workers");
            let step1 = ev.evaluate_step(1, &fixture.init).expect("step 1");
            let b1 = ev.last_energy_breakdown().expect("breakdown 1");
            let executed1 = ev.last_contour_workers_executed();
            let state1 = accept_proposal(&step1);
            let step2 = ev.evaluate_step(2, &state1).expect("step 2");
            let b2 = ev.last_energy_breakdown().expect("breakdown 2");
            let executed2 = ev.last_contour_workers_executed();
            (step1, b1, executed1, step2, b2, executed2)
        };

        let (s1_ref, b1_ref, exec1_ref, s2_ref, b2_ref, exec2_ref) = run_two_steps(1);
        assert_eq!(exec1_ref, Some(1));
        assert_eq!(exec2_ref, Some(1));

        for (workers, expected_exec) in [(2usize, 2usize), (8usize, 8usize), (16usize, 12usize)] {
            let (s1, b1, exec1, s2, b2, exec2) = run_two_steps(workers);
            assert_eq!(
                exec1,
                Some(expected_exec),
                "{mode_name} workers={workers} step 1 executed count"
            );
            assert_eq!(
                exec2,
                Some(expected_exec),
                "{mode_name} workers={workers} step 2 executed count"
            );
            assert_proposal_bits_eq(&format!("{mode_name} w={workers} step1"), &s1_ref, &s1);
            assert_proposal_bits_eq(&format!("{mode_name} w={workers} step2"), &s2_ref, &s2);
            assert_eq!(
                b1_ref.total_energy_all_electron_ha.map(f64::to_bits),
                b1.total_energy_all_electron_ha.map(f64::to_bits),
                "{mode_name} w={workers} step1 total_energy_all_electron_ha"
            );
            assert_eq!(
                b2_ref.total_energy_all_electron_ha.map(f64::to_bits),
                b2.total_energy_all_electron_ha.map(f64::to_bits),
                "{mode_name} w={workers} step2 total_energy_all_electron_ha"
            );
            assert_eq!(
                b2_ref.core_kinetic_energy_ha.map(f64::to_bits),
                b2.core_kinetic_energy_ha.map(f64::to_bits),
                "{mode_name} w={workers} step2 core_kinetic_energy_ha"
            );
        }
    }
}

#[test]
fn out_of_order_completion_staggered_delays_bit_identical() {
    let fixture = build_synthetic_pure_fixture(1, 2, 12);
    let n_nodes = fixture.scf_cfg.contour.n_points;
    let bz = BrillouinZoneTau::new(
        fixture.cell.clone(),
        fixture.kpoints.clone(),
        fixture.scf_cfg.lmax,
    )
    .expect("bz");
    let pot = SphericalMuffinTinPotential::new(
        fixture.r_bohr.clone(),
        fixture.v_in_ha.clone(),
        fixture.scf_cfg.lmax,
    )
    .expect("pot");
    let conv = KkrConventions::new(
        fixture.scf_cfg.lmax,
        0.0,
        SpinNormalization::NonmagneticSpinSummed,
    )
    .expect("conv");
    let contour = build_semicircular_contour(fixture.scf_cfg.contour, 0.15).expect("contour");

    let serial = evaluate_contour_valence_charge_with_workers(
        conv,
        &bz,
        std::slice::from_ref(&pot),
        &[4.0],
        &["M4".to_string()],
        &[1.0],
        &contour,
        &CpaConfig::default(),
        ValenceRelativityMode::scalar_relativistic_codata(),
        1,
        1,
    )
    .expect("serial contour eval");

    // Staggered reverse delays: worker 0 (idx 0) sleeps longest so higher indices finish first.
    let completion_order = Arc::new(Mutex::new(Vec::<usize>::new()));
    let order_clone = Arc::clone(&completion_order);
    let delay_hook: ContourNodeTestHook = Arc::new(move |node_idx: usize| {
        let delay_ms = match node_idx {
            0 => 30,
            1 => 18,
            2 => 8,
            3 => 0,
            _ => ((n_nodes - 1 - node_idx) as u64) % 4,
        };
        if delay_ms > 0 {
            std::thread::sleep(Duration::from_millis(delay_ms));
        }
        order_clone.lock().expect("order mutex").push(node_idx);
        Ok(())
    });

    let parallel = evaluate_contour_valence_charge_with_workers_and_hook(
        conv,
        &bz,
        std::slice::from_ref(&pot),
        &[4.0],
        &["M4".to_string()],
        &[1.0],
        &contour,
        &CpaConfig::default(),
        ValenceRelativityMode::scalar_relativistic_codata(),
        1,
        4,
        Some(&delay_hook),
    )
    .expect("parallel contour eval");

    let recorded = completion_order.lock().expect("order mutex").clone();
    assert_eq!(recorded.len(), n_nodes, "every contour node must run once");
    let sequential: Vec<usize> = (0..n_nodes).collect();
    assert_ne!(
        recorded, sequential,
        "staggered reverse delays must force out-of-order completion (got {recorded:?})"
    );
    let mut sorted = recorded;
    sorted.sort_unstable();
    assert_eq!(sorted, sequential, "exact permutation of 0..n_nodes");

    assert_eq!(
        serial.total_valence_electrons.to_bits(),
        parallel.total_valence_electrons.to_bits()
    );
    assert_eq!(
        serial.components[0].band_energy_rel_ha.to_bits(),
        parallel.components[0].band_energy_rel_ha.to_bits()
    );
    assert_vec_bits_eq(
        "out_of_order n_val_r",
        &serial.components[0].n_val_r,
        &parallel.components[0].n_val_r,
    );

    // Also verify end-to-end AsaKkrScfEvaluator parity with the same out-of-order hook.
    let opts = week2_live_core_opts(ValenceRelativityMode::NonRelativistic);
    let mut ev_serial = AsaKkrScfEvaluator::new_with_week2(
        BrillouinZoneTau::new(
            fixture.cell.clone(),
            fixture.kpoints.clone(),
            fixture.scf_cfg.lmax,
        )
        .expect("bz"),
        fixture.scf_cfg,
        opts.clone(),
    )
    .expect("ev serial");
    let prop_serial = ev_serial
        .evaluate_step(1, &fixture.init)
        .expect("serial step");

    let step_order = Arc::new(Mutex::new(Vec::<usize>::new()));
    let step_order_clone = Arc::clone(&step_order);
    let step_hook: ContourNodeTestHook = Arc::new(move |node_idx: usize| {
        if node_idx == 0 {
            std::thread::sleep(Duration::from_millis(12));
        }
        step_order_clone.lock().expect("step order").push(node_idx);
        Ok(())
    });
    let mut ev_parallel = AsaKkrScfEvaluator::new_with_week2(
        BrillouinZoneTau::new(
            fixture.cell.clone(),
            fixture.kpoints.clone(),
            fixture.scf_cfg.lmax,
        )
        .expect("bz"),
        fixture.scf_cfg,
        opts,
    )
    .expect("ev parallel")
    .with_contour_workers(4)
    .expect("workers=4")
    .with_contour_node_test_hook(step_hook);
    let prop_parallel = ev_parallel
        .evaluate_step(1, &fixture.init)
        .expect("parallel step");

    assert_proposal_bits_eq("out_of_order evaluate_step", &prop_serial, &prop_parallel);
    assert!(
        step_order.lock().expect("step order").len() >= n_nodes,
        "hook must execute on every contour node"
    );
}

#[test]
fn forced_indexed_failure_lowest_index_zero_retry_and_no_state_mutation() {
    let fixture = build_synthetic_pure_fixture(1, 2, 12);
    let n_nodes = fixture.scf_cfg.contour.n_points;
    let bz = BrillouinZoneTau::new(
        fixture.cell.clone(),
        fixture.kpoints.clone(),
        fixture.scf_cfg.lmax,
    )
    .expect("bz");
    let pot = SphericalMuffinTinPotential::new(
        fixture.r_bohr.clone(),
        fixture.v_in_ha.clone(),
        fixture.scf_cfg.lmax,
    )
    .expect("pot");
    let conv = KkrConventions::new(
        fixture.scf_cfg.lmax,
        0.0,
        SpinNormalization::NonmagneticSpinSummed,
    )
    .expect("conv");
    let contour = build_semicircular_contour(fixture.scf_cfg.contour, 0.15).expect("contour");

    // (a) Simultaneous failures at i = 2 and j = 7 where j = 7 finishes BEFORE i = 2:
    //     must deterministically return lowest index (2) with exact call count == 1 per node (zero retries).
    let counts: Arc<Vec<AtomicUsize>> =
        Arc::new((0..n_nodes).map(|_| AtomicUsize::new(0)).collect());
    let counts_clone = Arc::clone(&counts);
    let dual_fail_hook: ContourNodeTestHook = Arc::new(move |node_idx: usize| {
        counts_clone[node_idx].fetch_add(1, Ordering::SeqCst);
        if node_idx == 2 {
            std::thread::sleep(Duration::from_millis(25));
            return Err(KkrScfError::InvalidState(
                "injected contour node failure at index 2".into(),
            ));
        }
        if node_idx == 7 {
            return Err(KkrScfError::InvalidState(
                "injected contour node failure at index 7".into(),
            ));
        }
        Ok(())
    });

    let err = evaluate_contour_valence_charge_with_workers_and_hook(
        conv,
        &bz,
        std::slice::from_ref(&pot),
        &[4.0],
        &["M4".to_string()],
        &[1.0],
        &contour,
        &CpaConfig::default(),
        ValenceRelativityMode::NonRelativistic,
        1,
        4,
        Some(&dual_fail_hook),
    )
    .expect_err("dual injected failure must return Err");

    let msg = err.to_string();
    assert!(
        msg.contains("index 2"),
        "must deterministically return lowest failing index 2 (got: {msg})"
    );
    assert!(
        !msg.contains("index 7"),
        "must not report higher failing index 7 when index 2 also failed (got: {msg})"
    );
    for (idx, c) in counts.iter().enumerate() {
        assert_eq!(
            c.load(Ordering::SeqCst),
            1,
            "node {idx} must be invoked exactly once with zero silent retries"
        );
    }

    // (b) Failed step k = 5 on AsaKkrScfEvaluator after an accepted step 1:
    //     must return Err naming index 5, invoke failing node once (no retry), and leave
    //     all evaluator state (`last_energy_breakdown`, `last_execution_audit`,
    //     `last_contour_workers_executed`) completely unchanged from step 1.
    let opts = week2_live_core_opts(ValenceRelativityMode::NonRelativistic);
    let fail_on_step2 = Arc::new(AtomicUsize::new(0));
    let fail_counts: Arc<Vec<AtomicUsize>> =
        Arc::new((0..n_nodes).map(|_| AtomicUsize::new(0)).collect());
    let fail_on_step2_clone = Arc::clone(&fail_on_step2);
    let fail_counts_clone = Arc::clone(&fail_counts);
    let step_fail_hook: ContourNodeTestHook = Arc::new(move |node_idx: usize| {
        if fail_on_step2_clone.load(Ordering::SeqCst) == 1 {
            fail_counts_clone[node_idx].fetch_add(1, Ordering::SeqCst);
            if node_idx == 5 {
                return Err(KkrScfError::InvalidState(
                    "injected step-2 failure at index 5".into(),
                ));
            }
        }
        Ok(())
    });

    let mut ev = AsaKkrScfEvaluator::new_with_week2(
        BrillouinZoneTau::new(
            fixture.cell.clone(),
            fixture.kpoints.clone(),
            fixture.scf_cfg.lmax,
        )
        .expect("bz"),
        fixture.scf_cfg,
        opts,
    )
    .expect("ev")
    .with_contour_workers(4)
    .expect("workers=4")
    .with_contour_node_test_hook(step_fail_hook);

    let prop1 = ev.evaluate_step(1, &fixture.init).expect("step 1 succeeds");
    let state1 = accept_proposal(&prop1);
    let breakdown_before = ev.last_energy_breakdown().expect("step 1 breakdown");
    let audit_before = ev.last_execution_audit().expect("step 1 audit").clone();
    let workers_before = ev.last_contour_workers_executed();
    assert_eq!(workers_before, Some(4));

    fail_on_step2.store(1, Ordering::SeqCst);
    let step2_err = ev
        .evaluate_step(2, &state1)
        .expect_err("step 2 must fail closed on injected node 5 error");
    assert!(
        step2_err.to_string().contains("index 5"),
        "expected index 5 error, got: {step2_err}"
    );
    assert_eq!(
        fail_counts[5].load(Ordering::SeqCst),
        1,
        "failing node 5 must run exactly once (zero silent retries)"
    );
    assert_eq!(ev.last_contour_workers_executed(), workers_before);
    assert_eq!(
        ev.last_energy_breakdown()
            .expect("preserved breakdown")
            .total_energy_ha
            .to_bits(),
        breakdown_before.total_energy_ha.to_bits()
    );
    assert_eq!(
        ev.last_execution_audit().expect("preserved audit"),
        &audit_before
    );
}

#[test]
fn serial_default_and_binary_cpa_fail_closed_guards() {
    let fixture = build_synthetic_pure_fixture(1, 2, 12);
    let opts = week2_live_core_opts(ValenceRelativityMode::NonRelativistic);

    // 1. Default evaluator has contour_workers == 1 and matches explicit with_contour_workers(1) bit-for-bit.
    let mut ev_default = AsaKkrScfEvaluator::new_with_week2(
        BrillouinZoneTau::new(
            fixture.cell.clone(),
            fixture.kpoints.clone(),
            fixture.scf_cfg.lmax,
        )
        .expect("bz"),
        fixture.scf_cfg,
        opts.clone(),
    )
    .expect("default ev");
    assert_eq!(ev_default.contour_workers(), 1);
    assert_eq!(ev_default.last_contour_workers_executed(), None);

    let mut ev_explicit_1 = AsaKkrScfEvaluator::new_with_week2(
        BrillouinZoneTau::new(
            fixture.cell.clone(),
            fixture.kpoints.clone(),
            fixture.scf_cfg.lmax,
        )
        .expect("bz"),
        fixture.scf_cfg,
        opts,
    )
    .expect("explicit 1 ev")
    .with_contour_workers(1)
    .expect("workers=1");
    let prop_default = ev_default
        .evaluate_step(1, &fixture.init)
        .expect("default step");
    let prop_explicit_1 = ev_explicit_1
        .evaluate_step(1, &fixture.init)
        .expect("explicit 1 step");
    assert_proposal_bits_eq("default vs workers=1", &prop_default, &prop_explicit_1);
    assert_eq!(ev_default.last_contour_workers_executed(), Some(1));

    // 2. contour_workers == 0 fails closed on both builder and free function.
    let zero_err = AsaKkrScfEvaluator::new(
        BrillouinZoneTau::new(
            fixture.cell.clone(),
            fixture.kpoints.clone(),
            fixture.scf_cfg.lmax,
        )
        .expect("bz"),
        fixture.scf_cfg,
    )
    .expect("ev")
    .with_contour_workers(0)
    .err()
    .expect("contour_workers=0 must fail closed");
    assert!(
        matches!(zero_err, KkrScfError::InvalidConfig(_)),
        "expected InvalidConfig, got {zero_err:?}"
    );

    let pot = SphericalMuffinTinPotential::new(
        fixture.r_bohr.clone(),
        fixture.v_in_ha.clone(),
        fixture.scf_cfg.lmax,
    )
    .expect("pot");
    let conv = KkrConventions::new(
        fixture.scf_cfg.lmax,
        0.0,
        SpinNormalization::NonmagneticSpinSummed,
    )
    .expect("conv");
    let contour = build_semicircular_contour(fixture.scf_cfg.contour, 0.15).expect("contour");
    let bz = BrillouinZoneTau::new(
        fixture.cell.clone(),
        fixture.kpoints.clone(),
        fixture.scf_cfg.lmax,
    )
    .expect("bz");

    let zero_fn_err = evaluate_contour_valence_charge_with_workers(
        conv,
        &bz,
        std::slice::from_ref(&pot),
        &[4.0],
        &["M4".to_string()],
        &[1.0],
        &contour,
        &CpaConfig::default(),
        ValenceRelativityMode::NonRelativistic,
        1,
        0,
    )
    .expect_err("workers=0 must fail closed");
    assert!(matches!(zero_fn_err, KkrScfError::InvalidConfig(_)));

    // 3. Binary CPA (n_comp == 2) rejects contour_workers == 0 fail-closed and succeeds
    //    with bit-for-bit parity at contour_workers == 1 and contour_workers == 2.
    let vol_ws = (4.0 * PI / 3.0) * 2.4_f64.powi(3);
    let v_b = screened_coulomb_vec(&fixture.r_bohr, 4.0, 1.9);
    let comp_a = KkrScfComponentState {
        label: "A".to_string(),
        concentration: 0.5,
        atomic_number_z: 4.0,
        core_electrons: 2.0,
        r_bohr: fixture.r_bohr.clone(),
        v_in_ha: fixture.v_in_ha.clone(),
        v_out_ha: fixture.v_in_ha.clone(),
        n_val_r: vec![2.0 / vol_ws; fixture.r_bohr.len()],
        n_core_r: vec![0.0; fixture.r_bohr.len()],
        valence_electrons: 2.0,
    };
    let comp_b = KkrScfComponentState {
        label: "B".to_string(),
        concentration: 0.5,
        atomic_number_z: 4.0,
        core_electrons: 2.0,
        r_bohr: fixture.r_bohr.clone(),
        v_in_ha: v_b.clone(),
        v_out_ha: v_b.clone(),
        n_val_r: vec![2.0 / vol_ws; fixture.r_bohr.len()],
        n_core_r: vec![0.0; fixture.r_bohr.len()],
        valence_electrons: 2.0,
    };
    let binary_init = make_initial_scf_state(0.15, 0.0, vec![comp_a, comp_b]).expect("binary init");
    let pot_b = SphericalMuffinTinPotential::new(fixture.r_bohr.clone(), v_b, fixture.scf_cfg.lmax)
        .expect("pot_b");

    let cpa_zero_err = evaluate_contour_valence_charge_with_workers(
        conv,
        &bz,
        &[pot.clone(), pot_b.clone()],
        &[4.0, 4.0],
        &["A".to_string(), "B".to_string()],
        &[0.5, 0.5],
        &contour,
        &CpaConfig::default(),
        ValenceRelativityMode::NonRelativistic,
        1,
        0,
    )
    .expect_err("binary CPA with contour_workers=0 must fail closed");
    assert!(matches!(cpa_zero_err, KkrScfError::InvalidConfig(_)));

    let cpa_fn_w1 = evaluate_contour_valence_charge_with_workers(
        conv,
        &bz,
        &[pot.clone(), pot_b.clone()],
        &[4.0, 4.0],
        &["A".to_string(), "B".to_string()],
        &[0.5, 0.5],
        &contour,
        &CpaConfig::default(),
        ValenceRelativityMode::NonRelativistic,
        1,
        1,
    )
    .expect("binary CPA free fn w=1 succeeds");
    let cpa_fn_w2 = evaluate_contour_valence_charge_with_workers(
        conv,
        &bz,
        &[pot, pot_b],
        &[4.0, 4.0],
        &["A".to_string(), "B".to_string()],
        &[0.5, 0.5],
        &contour,
        &CpaConfig::default(),
        ValenceRelativityMode::NonRelativistic,
        1,
        2,
    )
    .expect("binary CPA free fn w=2 succeeds");
    assert_eq!(
        cpa_fn_w1.total_valence_electrons.to_bits(),
        cpa_fn_w2.total_valence_electrons.to_bits()
    );
    assert_vec_bits_eq(
        "binary free fn w=1 vs w=2 comp 0 n_val_r",
        &cpa_fn_w1.components[0].n_val_r,
        &cpa_fn_w2.components[0].n_val_r,
    );
    assert_vec_bits_eq(
        "binary free fn w=1 vs w=2 comp 1 n_val_r",
        &cpa_fn_w1.components[1].n_val_r,
        &cpa_fn_w2.components[1].n_val_r,
    );

    let mut ev_binary_w1 = AsaKkrScfEvaluator::new(
        BrillouinZoneTau::new(
            fixture.cell.clone(),
            fixture.kpoints.clone(),
            fixture.scf_cfg.lmax,
        )
        .expect("bz"),
        fixture.scf_cfg,
    )
    .expect("ev binary w1");
    let prop_binary_w1 = ev_binary_w1
        .evaluate_step(1, &binary_init)
        .expect("binary CPA with contour_workers=1 succeeds");
    assert_eq!(ev_binary_w1.last_contour_workers_executed(), Some(1));

    let mut ev_binary_w2 = AsaKkrScfEvaluator::new(
        BrillouinZoneTau::new(
            fixture.cell.clone(),
            fixture.kpoints.clone(),
            fixture.scf_cfg.lmax,
        )
        .expect("bz"),
        fixture.scf_cfg,
    )
    .expect("ev binary w2")
    .with_contour_workers(2)
    .expect("builder allows binary CPA contour_workers=2");
    let prop_binary_w2 = ev_binary_w2
        .evaluate_step(1, &binary_init)
        .expect("binary CPA with contour_workers=2 succeeds");
    assert_eq!(ev_binary_w2.last_contour_workers_executed(), Some(2));
    assert_proposal_bits_eq("binary CPA w=1 vs w=2", &prop_binary_w1, &prop_binary_w2);
}

fn week2_binary_live_core_opts(
    valence_relativity: ValenceRelativityMode,
) -> KkrWeek2PhysicsOptions {
    let spec_1s = DiracCoreStateSpec::new(1, -1).expect("1s1/2");
    let solver = match valence_relativity {
        ValenceRelativityMode::NonRelativistic => DiracCoreSolverConfig::non_relativistic(),
        ValenceRelativityMode::ScalarRelativistic { .. }
        | ValenceRelativityMode::FullyRelativistic => DiracCoreSolverConfig::fully_relativistic(),
    };
    KkrWeek2PhysicsOptions {
        valence_relativity,
        core_update: KkrCoreUpdateMode::LiveCore {
            solver,
            component_shells: vec![vec![spec_1s], vec![spec_1s]],
        },
        xc_functional: KkrXcFunctional::LdaVwn5,
        ..KkrWeek2PhysicsOptions::week1_default()
    }
}

fn build_synthetic_binary_state(
    r_bohr: &[f64],
    c_a: f64,
    c_b: f64,
    kappa_a: f64,
    kappa_b: f64,
    label_a: &str,
    label_b: &str,
) -> KkrScfAcceptedState {
    let r_ws = *r_bohr.last().expect("non-empty mesh");
    let vol_ws = (4.0 * PI / 3.0) * r_ws.powi(3);
    let v_a = screened_coulomb_vec(r_bohr, 4.0, kappa_a);
    let v_b = screened_coulomb_vec(r_bohr, 4.0, kappa_b);
    let comp_a = KkrScfComponentState {
        label: label_a.to_string(),
        concentration: c_a,
        atomic_number_z: 4.0,
        core_electrons: 2.0,
        r_bohr: r_bohr.to_vec(),
        v_in_ha: v_a.clone(),
        v_out_ha: v_a,
        n_val_r: vec![2.0 / vol_ws; r_bohr.len()],
        n_core_r: vec![0.0; r_bohr.len()],
        valence_electrons: 2.0,
    };
    let comp_b = KkrScfComponentState {
        label: label_b.to_string(),
        concentration: c_b,
        atomic_number_z: 4.0,
        core_electrons: 2.0,
        r_bohr: r_bohr.to_vec(),
        v_in_ha: v_b.clone(),
        v_out_ha: v_b,
        n_val_r: vec![2.0 / vol_ws; r_bohr.len()],
        n_core_r: vec![0.0; r_bohr.len()],
        valence_electrons: 2.0,
    };
    make_initial_scf_state(0.15, 0.0, vec![comp_a, comp_b]).expect("valid binary state")
}

#[test]
fn binary_cpa_workers_1_2_8_bit_exact_parity_nr_sr_live_core_dual_start_and_ooo() {
    let fixture = build_synthetic_pure_fixture(1, 2, 12);
    let n_nodes = fixture.scf_cfg.contour.n_points;
    let binary_init = build_synthetic_binary_state(&fixture.r_bohr, 0.6, 0.4, 1.8, 2.05, "A", "B");

    for (mode_name, mode) in [
        ("non_relativistic", ValenceRelativityMode::NonRelativistic),
        (
            "scalar_relativistic",
            ValenceRelativityMode::scalar_relativistic_codata(),
        ),
    ] {
        let opts = week2_binary_live_core_opts(mode);
        let run_two_steps = |workers: usize, hook: Option<ContourNodeTestHook>| {
            let bz = BrillouinZoneTau::new(
                fixture.cell.clone(),
                fixture.kpoints.clone(),
                fixture.scf_cfg.lmax,
            )
            .expect("bz");
            let mut ev = AsaKkrScfEvaluator::new_with_week2(bz, fixture.scf_cfg, opts.clone())
                .expect("ev")
                .with_contour_workers(workers)
                .expect("workers")
                .with_cpa_dual_start_check(true);
            if let Some(h) = hook {
                ev = ev.with_contour_node_test_hook(h);
            }
            let step1 = ev.evaluate_step(1, &binary_init).expect("step 1");
            let b1 = ev.last_energy_breakdown().expect("breakdown 1");
            let executed1 = ev.last_contour_workers_executed();
            let state1 = accept_proposal(&step1);
            let step2 = ev.evaluate_step(2, &state1).expect("step 2");
            let b2 = ev.last_energy_breakdown().expect("breakdown 2");
            let executed2 = ev.last_contour_workers_executed();
            (step1, b1, executed1, step2, b2, executed2)
        };

        let (s1_ref, b1_ref, exec1_ref, s2_ref, b2_ref, exec2_ref) = run_two_steps(1, None);
        assert_eq!(exec1_ref, Some(1));
        assert_eq!(exec2_ref, Some(1));
        assert_eq!(s1_ref.cpa_summary.points_evaluated, n_nodes);
        assert_eq!(s2_ref.cpa_summary.points_evaluated, n_nodes);

        for (workers, expected_exec) in [(2usize, 2usize), (8usize, 8usize), (16usize, 12usize)] {
            let (s1, b1, exec1, s2, b2, exec2) = run_two_steps(workers, None);
            assert_eq!(
                exec1,
                Some(expected_exec),
                "binary {mode_name} workers={workers} step 1 executed count"
            );
            assert_eq!(
                exec2,
                Some(expected_exec),
                "binary {mode_name} workers={workers} step 2 executed count"
            );
            assert_proposal_bits_eq(
                &format!("binary {mode_name} w={workers} step1"),
                &s1_ref,
                &s1,
            );
            assert_proposal_bits_eq(
                &format!("binary {mode_name} w={workers} step2"),
                &s2_ref,
                &s2,
            );
            assert_eq!(
                b1_ref.total_energy_all_electron_ha.map(f64::to_bits),
                b1.total_energy_all_electron_ha.map(f64::to_bits),
                "binary {mode_name} w={workers} step1 total_energy_all_electron_ha"
            );
            assert_eq!(
                b2_ref.total_energy_all_electron_ha.map(f64::to_bits),
                b2.total_energy_all_electron_ha.map(f64::to_bits),
                "binary {mode_name} w={workers} step2 total_energy_all_electron_ha"
            );
            assert_eq!(
                b2_ref.core_kinetic_energy_ha.map(f64::to_bits),
                b2.core_kinetic_energy_ha.map(f64::to_bits),
                "binary {mode_name} w={workers} step2 core_kinetic_energy_ha"
            );
        }

        // Staggered reverse-delay out-of-order completion under w=4 with dual-start enabled.
        let completion_order = Arc::new(Mutex::new(Vec::<usize>::new()));
        let order_clone = Arc::clone(&completion_order);
        let delay_hook: ContourNodeTestHook = Arc::new(move |node_idx: usize| {
            if node_idx == 0 {
                std::thread::sleep(Duration::from_millis(18));
            } else if node_idx == 1 {
                std::thread::sleep(Duration::from_millis(8));
            }
            order_clone.lock().expect("order mutex").push(node_idx);
            Ok(())
        });
        let (s1_ooo, _, exec1_ooo, s2_ooo, _, exec2_ooo) = run_two_steps(4, Some(delay_hook));
        assert_eq!(exec1_ooo, Some(4));
        assert_eq!(exec2_ooo, Some(4));
        assert_proposal_bits_eq(&format!("binary {mode_name} ooo step1"), &s1_ref, &s1_ooo);
        assert_proposal_bits_eq(&format!("binary {mode_name} ooo step2"), &s2_ref, &s2_ooo);
        let recorded = completion_order.lock().expect("order mutex").clone();
        assert!(recorded.len() >= 2 * n_nodes);
        let first_pass = &recorded[..n_nodes];
        let sequential: Vec<usize> = (0..n_nodes).collect();
        assert_ne!(
            first_pass,
            sequential.as_slice(),
            "binary {mode_name} staggered delays must force out-of-order completion (got {first_pass:?})"
        );
    }
}

#[test]
fn binary_cpa_w8_identical_species_pure_endpoint_and_swap_symmetry() {
    let fixture = build_synthetic_pure_fixture(1, 2, 12);
    let pure_opts = week2_live_core_opts(ValenceRelativityMode::scalar_relativistic_codata());
    let binary_opts =
        week2_binary_live_core_opts(ValenceRelativityMode::scalar_relativistic_codata());

    // Reference pure-metal A at w=8.
    let mut ev_pure = AsaKkrScfEvaluator::new_with_week2(
        BrillouinZoneTau::new(
            fixture.cell.clone(),
            fixture.kpoints.clone(),
            fixture.scf_cfg.lmax,
        )
        .expect("bz"),
        fixture.scf_cfg,
        pure_opts,
    )
    .expect("ev pure")
    .with_contour_workers(8)
    .expect("w=8");
    let prop_pure = ev_pure
        .evaluate_step(1, &fixture.init)
        .expect("pure step 1");

    // 1. Identical-species CPA (A == B, c = (0.5, 0.5)) at w=8 matches pure metal A.
    let ident_init = build_synthetic_binary_state(&fixture.r_bohr, 0.5, 0.5, 1.8, 1.8, "A1", "A2");
    let mut ev_ident = AsaKkrScfEvaluator::new_with_week2(
        BrillouinZoneTau::new(
            fixture.cell.clone(),
            fixture.kpoints.clone(),
            fixture.scf_cfg.lmax,
        )
        .expect("bz"),
        fixture.scf_cfg,
        binary_opts.clone(),
    )
    .expect("ev ident")
    .with_contour_workers(8)
    .expect("w=8")
    .with_cpa_dual_start_check(true);
    let prop_ident = ev_ident
        .evaluate_step(1, &ident_init)
        .expect("identical-species CPA step 1");
    assert_eq!(ev_ident.last_contour_workers_executed(), Some(8));
    assert!(
        (prop_ident.next_state.e_fermi_ha - prop_pure.next_state.e_fermi_ha).abs() < 1e-11,
        "identical species E_F mismatch: {} vs {}",
        prop_ident.next_state.e_fermi_ha,
        prop_pure.next_state.e_fermi_ha
    );
    assert!(
        (prop_ident.next_state.total_energy_ha - prop_pure.next_state.total_energy_ha).abs()
            < 1e-11,
        "identical species E_tot mismatch: {} vs {}",
        prop_ident.next_state.total_energy_ha,
        prop_pure.next_state.total_energy_ha
    );
    assert!(
        (prop_ident.next_state.v_mtz_ha - prop_pure.next_state.v_mtz_ha).abs() < 1e-11,
        "identical species v_mtz mismatch"
    );
    for alpha in 0..2 {
        assert!(
            (prop_ident.next_state.components[alpha].valence_electrons
                - prop_pure.next_state.components[0].valence_electrons)
                .abs()
                < 1e-11
        );
        let max_dn = prop_ident.next_state.components[alpha]
            .n_val_r
            .iter()
            .zip(prop_pure.next_state.components[0].n_val_r.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_dn < 1e-11,
            "identical species comp[{alpha}] max |dn_val| = {max_dn:.3e}"
        );
    }

    // 2. Pure-endpoint limit c = (0.9999, 0.0001) at w=8 approaches pure metal A cleanly.
    let endpoint_init =
        build_synthetic_binary_state(&fixture.r_bohr, 0.9999, 0.0001, 1.8, 2.05, "A", "B");
    let mut ev_endpoint = AsaKkrScfEvaluator::new_with_week2(
        BrillouinZoneTau::new(
            fixture.cell.clone(),
            fixture.kpoints.clone(),
            fixture.scf_cfg.lmax,
        )
        .expect("bz"),
        fixture.scf_cfg,
        binary_opts.clone(),
    )
    .expect("ev endpoint")
    .with_contour_workers(8)
    .expect("w=8")
    .with_cpa_dual_start_check(true);
    let prop_endpoint = ev_endpoint
        .evaluate_step(1, &endpoint_init)
        .expect("pure-endpoint CPA step 1");
    assert_eq!(ev_endpoint.last_contour_workers_executed(), Some(8));
    assert!(
        (prop_endpoint.next_state.e_fermi_ha - prop_pure.next_state.e_fermi_ha).abs() < 1e-3,
        "pure-endpoint E_F deviation too large: {} vs {}",
        prop_endpoint.next_state.e_fermi_ha,
        prop_pure.next_state.e_fermi_ha
    );
    assert!(
        (prop_endpoint.next_state.total_energy_ha - prop_pure.next_state.total_energy_ha).abs()
            < 1e-3,
        "pure-endpoint E_tot deviation too large: {} vs {}",
        prop_endpoint.next_state.total_energy_ha,
        prop_pure.next_state.total_energy_ha
    );
    assert!(
        (prop_endpoint.next_state.components[0].valence_electrons
            - prop_pure.next_state.components[0].valence_electrons)
            .abs()
            < 1e-3
    );

    // 3. Component swap symmetry at w=8: [(A, 0.6), (B, 0.4)] vs [(B, 0.4), (A, 0.6)].
    let ab_init = build_synthetic_binary_state(&fixture.r_bohr, 0.6, 0.4, 1.8, 2.05, "A", "B");
    let ba_init = build_synthetic_binary_state(&fixture.r_bohr, 0.4, 0.6, 2.05, 1.8, "B", "A");

    let mut ev_ab = AsaKkrScfEvaluator::new_with_week2(
        BrillouinZoneTau::new(
            fixture.cell.clone(),
            fixture.kpoints.clone(),
            fixture.scf_cfg.lmax,
        )
        .expect("bz"),
        fixture.scf_cfg,
        binary_opts.clone(),
    )
    .expect("ev ab")
    .with_contour_workers(8)
    .expect("w=8")
    .with_cpa_dual_start_check(true);
    let prop_ab = ev_ab.evaluate_step(1, &ab_init).expect("AB step 1");
    let break_ab = ev_ab.last_energy_breakdown().expect("AB breakdown");

    let mut ev_ba = AsaKkrScfEvaluator::new_with_week2(
        BrillouinZoneTau::new(
            fixture.cell.clone(),
            fixture.kpoints.clone(),
            fixture.scf_cfg.lmax,
        )
        .expect("bz"),
        fixture.scf_cfg,
        binary_opts,
    )
    .expect("ev ba")
    .with_contour_workers(8)
    .expect("w=8")
    .with_cpa_dual_start_check(true);
    let prop_ba = ev_ba.evaluate_step(1, &ba_init).expect("BA step 1");
    let break_ba = ev_ba.last_energy_breakdown().expect("BA breakdown");

    assert!(
        (prop_ab.next_state.e_fermi_ha - prop_ba.next_state.e_fermi_ha).abs() < 1e-11,
        "swap E_F mismatch: {} vs {}",
        prop_ab.next_state.e_fermi_ha,
        prop_ba.next_state.e_fermi_ha
    );
    assert!(
        (prop_ab.next_state.total_energy_ha - prop_ba.next_state.total_energy_ha).abs() < 1e-11,
        "swap E_tot mismatch: {} vs {}",
        prop_ab.next_state.total_energy_ha,
        prop_ba.next_state.total_energy_ha
    );
    assert!(
        (prop_ab.next_state.v_mtz_ha - prop_ba.next_state.v_mtz_ha).abs() < 1e-11,
        "swap v_mtz mismatch"
    );
    assert!(
        (break_ab.total_energy_all_electron_ha.expect("ae ab")
            - break_ba.total_energy_all_electron_ha.expect("ae ba"))
        .abs()
            < 1e-11,
        "swap total_energy_all_electron_ha mismatch"
    );
    for (idx_ab, idx_ba) in [(0usize, 1usize), (1usize, 0usize)] {
        let ca = &prop_ab.next_state.components[idx_ab];
        let cb = &prop_ba.next_state.components[idx_ba];
        assert!(
            (ca.valence_electrons - cb.valence_electrons).abs() < 1e-11,
            "swap comp ({idx_ab}<->{idx_ba}) valence_electrons mismatch"
        );
        let max_dn = ca
            .n_val_r
            .iter()
            .zip(cb.n_val_r.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_dn < 1e-11,
            "swap comp ({idx_ab}<->{idx_ba}) max |dn_val| = {max_dn:.3e}"
        );
        let max_dv = ca
            .v_out_ha
            .iter()
            .zip(cb.v_out_ha.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_dv < 1e-11,
            "swap comp ({idx_ab}<->{idx_ba}) max |dv_out| = {max_dv:.3e}"
        );
    }
}

#[test]
fn binary_cpa_w8_forced_indexed_and_unconverged_cpa_fail_closed() {
    let fixture = build_synthetic_pure_fixture(1, 2, 12);
    let n_nodes = fixture.scf_cfg.contour.n_points;
    let binary_init = build_synthetic_binary_state(&fixture.r_bohr, 0.6, 0.4, 1.8, 2.05, "A", "B");
    let bz = BrillouinZoneTau::new(
        fixture.cell.clone(),
        fixture.kpoints.clone(),
        fixture.scf_cfg.lmax,
    )
    .expect("bz");
    let pot_a = SphericalMuffinTinPotential::new(
        fixture.r_bohr.clone(),
        binary_init.components[0].v_in_ha.clone(),
        fixture.scf_cfg.lmax,
    )
    .expect("pot_a");
    let pot_b = SphericalMuffinTinPotential::new(
        fixture.r_bohr.clone(),
        binary_init.components[1].v_in_ha.clone(),
        fixture.scf_cfg.lmax,
    )
    .expect("pot_b");
    let conv = KkrConventions::new(
        fixture.scf_cfg.lmax,
        0.0,
        SpinNormalization::NonmagneticSpinSummed,
    )
    .expect("conv");
    let contour = build_semicircular_contour(fixture.scf_cfg.contour, 0.15).expect("contour");

    // (a) Simultaneous injected failures at i = 2 (delayed) and j = 7 (immediate) under w=8:
    //     must deterministically return lowest failing index 2 with call count == 1 per node.
    let counts: Arc<Vec<AtomicUsize>> =
        Arc::new((0..n_nodes).map(|_| AtomicUsize::new(0)).collect());
    let counts_clone = Arc::clone(&counts);
    let dual_fail_hook: ContourNodeTestHook = Arc::new(move |node_idx: usize| {
        counts_clone[node_idx].fetch_add(1, Ordering::SeqCst);
        if node_idx == 2 {
            std::thread::sleep(Duration::from_millis(25));
            return Err(KkrScfError::InvalidState(
                "injected binary CPA failure at index 2".into(),
            ));
        }
        if node_idx == 7 {
            return Err(KkrScfError::InvalidState(
                "injected binary CPA failure at index 7".into(),
            ));
        }
        Ok(())
    });

    let err = evaluate_contour_valence_charge_with_workers_and_hook(
        conv,
        &bz,
        &[pot_a, pot_b],
        &[4.0, 4.0],
        &["A".to_string(), "B".to_string()],
        &[0.6, 0.4],
        &contour,
        &CpaConfig::default(),
        ValenceRelativityMode::NonRelativistic,
        1,
        8,
        Some(&dual_fail_hook),
    )
    .expect_err("binary CPA dual injected failure must return Err");
    let msg = err.to_string();
    assert!(
        msg.contains("index 2"),
        "must deterministically return lowest failing index 2 (got: {msg})"
    );
    assert!(
        !msg.contains("index 7"),
        "must not report higher failing index 7 when index 2 also failed (got: {msg})"
    );
    for (idx, c) in counts.iter().enumerate() {
        assert_eq!(
            c.load(Ordering::SeqCst),
            1,
            "binary CPA node {idx} must be invoked exactly once with zero silent retries"
        );
    }

    // (b) Step-2 injected failure at k = 5 on AsaKkrScfEvaluator under w=8:
    //     leaves step-1 evaluator state completely unchanged (zero partial commit).
    let opts = week2_binary_live_core_opts(ValenceRelativityMode::NonRelativistic);
    let fail_on_step2 = Arc::new(AtomicUsize::new(0));
    let fail_counts: Arc<Vec<AtomicUsize>> =
        Arc::new((0..n_nodes).map(|_| AtomicUsize::new(0)).collect());
    let fail_on_step2_clone = Arc::clone(&fail_on_step2);
    let fail_counts_clone = Arc::clone(&fail_counts);
    let step_fail_hook: ContourNodeTestHook = Arc::new(move |node_idx: usize| {
        if fail_on_step2_clone.load(Ordering::SeqCst) == 1 {
            fail_counts_clone[node_idx].fetch_add(1, Ordering::SeqCst);
            if node_idx == 5 {
                return Err(KkrScfError::InvalidState(
                    "injected binary step-2 failure at index 5".into(),
                ));
            }
        }
        Ok(())
    });

    let mut ev = AsaKkrScfEvaluator::new_with_week2(
        BrillouinZoneTau::new(
            fixture.cell.clone(),
            fixture.kpoints.clone(),
            fixture.scf_cfg.lmax,
        )
        .expect("bz"),
        fixture.scf_cfg,
        opts.clone(),
    )
    .expect("ev")
    .with_contour_workers(8)
    .expect("w=8")
    .with_contour_node_test_hook(step_fail_hook);

    let prop1 = ev
        .evaluate_step(1, &binary_init)
        .expect("binary step 1 succeeds");
    let state1 = accept_proposal(&prop1);
    let breakdown_before = ev.last_energy_breakdown().expect("step 1 breakdown");
    let audit_before = ev.last_execution_audit().expect("step 1 audit").clone();
    assert_eq!(ev.last_contour_workers_executed(), Some(8));

    fail_on_step2.store(1, Ordering::SeqCst);
    let step2_err = ev
        .evaluate_step(2, &state1)
        .expect_err("binary step 2 must fail closed on injected node 5 error");
    assert!(
        step2_err.to_string().contains("index 5"),
        "expected index 5 error, got: {step2_err}"
    );
    assert_eq!(
        fail_counts[5].load(Ordering::SeqCst),
        1,
        "failing binary node 5 must run exactly once (zero silent retries)"
    );
    assert_eq!(ev.last_contour_workers_executed(), Some(8));
    assert_eq!(
        ev.last_energy_breakdown()
            .expect("preserved breakdown")
            .total_energy_ha
            .to_bits(),
        breakdown_before.total_energy_ha.to_bits()
    );
    assert_eq!(
        ev.last_execution_audit().expect("preserved audit"),
        &audit_before
    );

    // (c) Unconverged / capped CPA on bad contour config under w=8 fails closed with
    //     CpaStepRejected { any_capped: true, .. } and zero state mutation.
    let mut bad_cpa_cfg = fixture.scf_cfg;
    bad_cpa_cfg.cpa = CpaConfig {
        max_iterations: 1,
        tolerance: 1e-15,
        ..CpaConfig::default()
    };
    let mut ev_bad_cpa = AsaKkrScfEvaluator::new_with_week2(
        BrillouinZoneTau::new(
            fixture.cell.clone(),
            fixture.kpoints.clone(),
            bad_cpa_cfg.lmax,
        )
        .expect("bz"),
        bad_cpa_cfg,
        opts,
    )
    .expect("ev bad cpa")
    .with_contour_workers(8)
    .expect("w=8");
    let cpa_err = ev_bad_cpa
        .evaluate_step(1, &binary_init)
        .expect_err("capped CPA under w=8 must fail closed");
    assert!(
        matches!(
            cpa_err,
            KkrScfError::CpaStepRejected {
                any_capped: true,
                ..
            }
        ),
        "expected CpaStepRejected {{ any_capped: true, .. }}, got {cpa_err:?}"
    );
    assert_eq!(ev_bad_cpa.last_contour_workers_executed(), None);
    assert!(ev_bad_cpa.last_energy_breakdown().is_none());
    assert!(ev_bad_cpa.last_execution_audit().is_none());
}
