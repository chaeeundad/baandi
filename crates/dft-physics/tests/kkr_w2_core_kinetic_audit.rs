//! Targeted audit for gauge-invariant live core kinetic energy (`T_core`) and
//! all-electron `O6` total energy (`total_energy_all_electron_ha`) in
//! `dft_physics::kkr::scf_physics` (Issue #221).
//!
//! Uses ONLY pure Coulomb virial benchmarks and abstract synthetic fixtures.
//! Zero physical Al SCF or real alloy runs.

use std::f64::consts::PI;

use dft_geometry::Cell;
use dft_physics::kkr::conventions::SpinNormalization;
use dft_physics::kkr::cpa::CpaConfig;
use dft_physics::kkr::dirac_core::{
    DiracCoreSolverConfig, DiracCoreStateSpec, solve_dirac_core_shells,
};
use dft_physics::kkr::scf_contract::{
    KkrContourConfig, KkrScfComponentState, KkrScfMixing, KkrScfStepEvaluator,
};
use dft_physics::kkr::scf_physics::{
    AsaKkrScfConfig, AsaKkrScfEvaluator, FermiSolveConfig, compute_live_core_kinetic_energy_ha,
    make_initial_scf_state,
};
use dft_physics::kkr::tau_dos::{BrillouinZoneTau, fcc_cubic_ibz_kpoints};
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

fn fast_scf_cfg(lmax: usize, e_bot_ha: f64) -> AsaKkrScfConfig {
    AsaKkrScfConfig {
        lmax,
        spin: SpinNormalization::NonmagneticSpinSummed,
        contour: KkrContourConfig {
            e_bot_ha,
            n_points: 10,
            min_imag_ha: 0.01,
        },
        mixing: KkrScfMixing::Anderson {
            beta: 0.35,
            history: 5,
        },
        cpa: CpaConfig::default(),
        fermi_solve: FermiSolveConfig {
            charge_tol: 1e-11,
            ..FermiSolveConfig::default()
        },
    }
}

#[test]
fn live_core_kinetic_exact_coulomb_virial_theorem_and_gauge_invariance() {
    // Pure Coulomb potential V(r) = -Z / r for Z = 4.0 on wide radial grid [1e-6, 15.0] Bohr.
    // Exact non-relativistic 1s^2 virial theorem:
    //   E_1s = -Z^2 / 2 = -8.0 Ha, <V> = -Z^2 = -16.0 Ha per electron,
    //   T_core = 2 * (Z^2 / 2) = Z^2 = 16.0 Ha.
    let z = 4.0_f64;
    let r_bohr = log_radial_mesh(1e-6, 15.0, 201);
    let v_coul: Vec<f64> = r_bohr.iter().map(|&r| -z / r).collect();
    let shift = 0.37_f64;
    let v_shifted: Vec<f64> = v_coul.iter().map(|&v| v + shift).collect();
    let spec_1s = DiracCoreStateSpec::new(1, -1).expect("1s1/2");

    // 1. Non-relativistic exact virial check (< 1e-7 Ha) + shift invariance (< 1e-12 Ha).
    let nr_cfg = DiracCoreSolverConfig::non_relativistic();
    let sol_nr = solve_dirac_core_shells(&r_bohr, &v_coul, z, &[spec_1s], nr_cfg).expect("NR 1s");
    let sol_nr_sh =
        solve_dirac_core_shells(&r_bohr, &v_shifted, z, &[spec_1s], nr_cfg).expect("NR 1s shifted");

    let t_nr = compute_live_core_kinetic_energy_ha(&r_bohr, &v_coul, z, &sol_nr).expect("T NR");
    let t_nr_sh =
        compute_live_core_kinetic_energy_ha(&r_bohr, &v_shifted, z, &sol_nr_sh).expect("T NR sh");

    let virial_err = (t_nr - z * z).abs();
    let nr_gauge_err = (t_nr_sh - t_nr).abs();
    let nr_eig_shift_err =
        ((sol_nr_sh.states[0].epsilon_ha - sol_nr.states[0].epsilon_ha) - shift).abs();
    assert!(
        virial_err < 1e-7,
        "NR pure Coulomb Z=4 1s^2 virial check failed: got T_core={t_nr:.12}, expected 16.0 (err={virial_err:.3e})"
    );
    assert!(
        nr_gauge_err < 1e-12 && nr_eig_shift_err < 1e-12,
        "NR T_core gauge invariance failed: dt={nr_gauge_err:.3e}, deig={nr_eig_shift_err:.3e}"
    );

    // 2. Fully relativistic Dirac 1s^2 check (T_Dirac > T_NR > 0) + shift invariance (< 1e-12 Ha).
    let dirac_cfg = DiracCoreSolverConfig::fully_relativistic();
    let sol_d =
        solve_dirac_core_shells(&r_bohr, &v_coul, z, &[spec_1s], dirac_cfg).expect("Dirac 1s");
    let sol_d_sh = solve_dirac_core_shells(&r_bohr, &v_shifted, z, &[spec_1s], dirac_cfg)
        .expect("Dirac 1s shifted");

    let t_d = compute_live_core_kinetic_energy_ha(&r_bohr, &v_coul, z, &sol_d).expect("T Dirac");
    let t_d_sh =
        compute_live_core_kinetic_energy_ha(&r_bohr, &v_shifted, z, &sol_d_sh).expect("T Dirac sh");
    let d_gauge_err = (t_d_sh - t_d).abs();
    assert!(
        t_d > t_nr && (t_d - t_nr) < 0.1,
        "expected Dirac relativistic T_core slightly above NR 16.0 Ha, got T_Dirac={t_d:.10} vs T_NR={t_nr:.10}"
    );
    assert!(
        d_gauge_err < 1e-12,
        "Dirac T_core gauge invariance failed: dt={d_gauge_err:.3e}"
    );

    println!(
        "CORE_KINETIC_VIRIAL T_NR={t_nr:.12} (virial_err={virial_err:.3e}, gauge_err={nr_gauge_err:.3e}) T_Dirac={t_d:.12} (gauge_err={d_gauge_err:.3e})"
    );
}

#[test]
fn scf_live_core_gauge_invariance_both_modes_and_frozen_core_none_parity() {
    let r_ws = 2.4_f64;
    let lmax = 1usize;
    let r_bohr = log_radial_mesh(1e-5, r_ws, 121);
    let cell = fcc_cell_for_r_ws(r_ws);
    let kpoints = fcc_cubic_ibz_kpoints(2).expect("2^3 IBZ");
    let cfg = fast_scf_cfg(lmax, -1.2);

    let v_in_ha = screened_coulomb_vec(&r_bohr, 4.0, 1.8);
    let vol_ws = (4.0 * PI / 3.0) * r_ws.powi(3);
    let comp = KkrScfComponentState {
        label: "M4".to_string(),
        concentration: 1.0,
        atomic_number_z: 4.0,
        core_electrons: 2.0,
        r_bohr: r_bohr.clone(),
        v_in_ha: v_in_ha.clone(),
        v_out_ha: v_in_ha,
        n_val_r: vec![2.0 / vol_ws; r_bohr.len()],
        n_core_r: vec![0.0; r_bohr.len()],
        valence_electrons: 2.0,
    };

    let v_mtz_base = -0.10_f64;
    let shift = 0.37_f64;
    let state_base = make_initial_scf_state(0.15, v_mtz_base, vec![comp.clone()]).expect("base");
    let state_shifted = make_initial_scf_state(0.15, v_mtz_base + shift, vec![comp]).expect("sh");

    let spec_1s = DiracCoreStateSpec::new(1, -1).expect("1s1/2");

    // 1. Both live core modes (`non_relativistic_live` and `dirac_live`) populate
    //    Some(core_band_energy_rel_ha), Some(core_kinetic_energy_ha > 0), and
    //    Some(total_energy_all_electron_ha = total_energy_ha + T_core), and are
    //    invariant to < 1e-12 Ha under v_mtz_ha -> v_mtz_ha + 0.37 Ha!
    for (label, solver_cfg) in [
        (
            "non_relativistic_live",
            DiracCoreSolverConfig::non_relativistic(),
        ),
        ("dirac_live", DiracCoreSolverConfig::fully_relativistic()),
    ] {
        let mut opts = KkrWeek2PhysicsOptions::week1_default();
        opts.core_update = KkrCoreUpdateMode::LiveCore {
            solver: solver_cfg,
            component_shells: vec![vec![spec_1s]],
        };

        let mut ev_a = AsaKkrScfEvaluator::new_with_week2(
            BrillouinZoneTau::new(cell.clone(), kpoints.clone(), lmax).expect("bz a"),
            cfg,
            opts.clone(),
        )
        .expect("ev a");
        let mut ev_b = AsaKkrScfEvaluator::new_with_week2(
            BrillouinZoneTau::new(cell.clone(), kpoints.clone(), lmax).expect("bz b"),
            cfg,
            opts,
        )
        .expect("ev b");

        let prop_a = ev_a.evaluate_step(1, &state_base).expect("step base");
        let _prop_b = ev_b.evaluate_step(1, &state_shifted).expect("step shifted");

        let bd_a = ev_a.last_energy_breakdown().expect("bd a");
        let bd_b = ev_b.last_energy_breakdown().expect("bd b");
        let au_a = ev_a.last_execution_audit().expect("audit a");
        let au_b = ev_b.last_execution_audit().expect("audit b");
        let au_bd_a = au_a.total_energy_breakdown_ha.expect("audit bd a");

        assert_eq!(au_a.core_mode_executed, label);
        assert_eq!(
            au_bd_a.core_band_energy_rel_ha,
            bd_a.core_band_energy_rel_ha
        );
        assert_eq!(au_bd_a.core_kinetic_energy_ha, bd_a.core_kinetic_energy_ha);
        assert_eq!(
            au_bd_a.total_energy_all_electron_ha,
            bd_a.total_energy_all_electron_ha
        );

        let e_cb_a = bd_a.core_band_energy_rel_ha.expect("Some core band");
        let e_cb_b = bd_b.core_band_energy_rel_ha.expect("Some core band sh");
        let t_c_a = bd_a.core_kinetic_energy_ha.expect("Some T_core");
        let t_c_b = bd_b.core_kinetic_energy_ha.expect("Some T_core sh");
        let e_ae_a = bd_a.total_energy_all_electron_ha.expect("Some E_AE");
        let e_ae_b = bd_b.total_energy_all_electron_ha.expect("Some E_AE sh");

        assert!(
            t_c_a > 1.0 && t_c_a.is_finite(),
            "{label}: expected T_core > 1 Ha, got {t_c_a}"
        );
        assert!(
            (e_ae_a - (bd_a.total_energy_ha + t_c_a)).abs() < 1e-13,
            "{label}: E_AE must equal total_energy_ha + T_core"
        );
        assert!(
            (prop_a.next_state.total_energy_ha - bd_a.total_energy_ha).abs() < 1e-13,
            "{label}: total_energy_ha unchanged"
        );

        let eig_shift = au_b.component_core_eigenvalues[0][0].eigenvalue_ha
            - au_a.component_core_eigenvalues[0][0].eigenvalue_ha;
        assert!(
            (eig_shift - shift).abs() < 1e-12,
            "{label}: core eigenvalue must shift by +{shift}, got {eig_shift:.12}"
        );
        assert!(
            (e_cb_b - e_cb_a).abs() < 1e-12,
            "{label}: core_band_energy_rel_ha gauge error {:.3e}",
            (e_cb_b - e_cb_a).abs()
        );
        assert!(
            (t_c_b - t_c_a).abs() < 1e-12,
            "{label}: core_kinetic_energy_ha gauge error {:.3e}",
            (t_c_b - t_c_a).abs()
        );
        assert!(
            (e_ae_b - e_ae_a).abs() < 1e-12,
            "{label}: total_energy_all_electron_ha gauge error {:.3e}",
            (e_ae_b - e_ae_a).abs()
        );

        println!(
            "SCF_CORE_KINETIC mode={label} T_core={t_c_a:.8} E_val_ref={:.8} E_AE={e_ae_a:.8} dt_gauge={:.3e} dae_gauge={:.3e}",
            bd_a.total_energy_ha,
            (t_c_b - t_c_a).abs(),
            (e_ae_b - e_ae_a).abs()
        );
    }

    // 2. FrozenCore returns None for all 3 live-core energy fields and preserves
    //    Week-1 total_energy_ha bit-identically.
    let mut ev_w1 = AsaKkrScfEvaluator::new(
        BrillouinZoneTau::new(cell.clone(), kpoints.clone(), lmax).expect("bz w1"),
        cfg,
    )
    .expect("ev w1");
    let mut ev_frz = AsaKkrScfEvaluator::new_with_week2(
        BrillouinZoneTau::new(cell, kpoints, lmax).expect("bz frz"),
        cfg,
        KkrWeek2PhysicsOptions::week1_default(),
    )
    .expect("ev frz");

    let p_w1 = ev_w1.evaluate_step(1, &state_base).expect("w1 step");
    let p_frz = ev_frz.evaluate_step(1, &state_base).expect("frz step");
    assert_eq!(
        p_w1.next_state.total_energy_ha.to_bits(),
        p_frz.next_state.total_energy_ha.to_bits(),
        "FrozenCore Week-1 total_energy_ha must remain bit-identical"
    );

    let bd_frz = ev_frz.last_energy_breakdown().expect("bd frz");
    let au_bd_frz = ev_frz
        .last_execution_audit()
        .expect("audit frz")
        .total_energy_breakdown_ha
        .expect("audit bd frz");
    assert_eq!(bd_frz.core_band_energy_rel_ha, None);
    assert_eq!(bd_frz.core_kinetic_energy_ha, None);
    assert_eq!(bd_frz.total_energy_all_electron_ha, None);
    assert_eq!(au_bd_frz.core_band_energy_rel_ha, None);
    assert_eq!(au_bd_frz.core_kinetic_energy_ha, None);
    assert_eq!(au_bd_frz.total_energy_all_electron_ha, None);
}
