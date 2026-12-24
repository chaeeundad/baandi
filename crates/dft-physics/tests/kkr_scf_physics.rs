//! Integration tests for Workstream B (`dft_physics::kkr::scf_physics`, Issue #221).
//!
//! Uses ONLY analytic benchmarks, pure-metal / identical-species CPA limits, and
//! abstract synthetic model potentials (`"A"`, `"B"`). No real material alloy is
//! selected, prepared, or executed here.

use std::f64::consts::PI;

use dft_geometry::Cell;
use dft_physics::kkr::conventions::{KkrConventions, SpinNormalization};
use dft_physics::kkr::cpa::CpaConfig;
use dft_physics::kkr::scattering::SphericalMuffinTinPotential;
use dft_physics::kkr::scf_contract::{
    CpaContourSummary, KkrContourConfig, KkrScfComponentState, KkrScfError, KkrScfMixing,
    KkrScfStepEvaluator, KkrScfTolerances,
};
use dft_physics::kkr::scf_physics::{
    ANDERSON_EXTRAP_MAX_STEP_HA, ANDERSON_MAX_WEIGHT_ABS, AndersonComponentSpec, AsaKkrScfConfig,
    AsaKkrScfEvaluator, FermiSolveConfig, build_semicircular_contour,
    evaluate_contour_valence_charge, evaluate_radial_hartree_xc, integrate_radial_sphere,
    make_initial_scf_state, mix_anderson_step, normalized_spherical_shell_weights,
    solve_fermi_level_neutrality, solve_weighted_anderson_weights, spherical_hartree_potential,
};
use dft_physics::kkr::tau_dos::{BrillouinZoneTau, fcc_cubic_ibz_kpoints};

/// Build an fcc primitive cell whose unit-cell volume equals `(4 pi / 3) R_WS^3`.
fn fcc_cell_for_r_ws(r_ws_bohr: f64) -> Cell {
    // V_fcc = a^3 / 4 = (4 pi / 3) R_WS^3  =>  a = (16 pi / 3)^{1/3} R_WS.
    let a = ((16.0 * PI) / 3.0).cbrt() * r_ws_bohr;
    Cell::from_user_rows_bohr([
        [0.0, 0.5 * a, 0.5 * a],
        [0.5 * a, 0.0, 0.5 * a],
        [0.5 * a, 0.5 * a, 0.0],
    ])
    .expect("valid fcc cell")
}

/// Logarithmic (exponential) radial mesh from `r_min` to `r_max` (`n` points).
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

/// Uniform radial mesh from `0.0` to `r_max` (`n` points).
fn uniform_radial_mesh(r_max: f64, n: usize) -> Vec<f64> {
    let dr = r_max / ((n - 1) as f64);
    (0..n)
        .map(|i| if i + 1 == n { r_max } else { (i as f64) * dr })
        .collect()
}

/// Abstract synthetic screened-Coulomb initial potential shifted to `0.0` at `R_WS`.
fn synthetic_screened_coulomb_potential(r_bohr: &[f64], z: f64, kappa_scr: f64) -> Vec<f64> {
    let r_ws = *r_bohr.last().expect("non-empty mesh");
    let v_edge = -(z / r_ws) * (-kappa_scr * r_ws).exp();
    r_bohr
        .iter()
        .map(|&r| -(z / r) * (-kappa_scr * r).exp() - v_edge)
        .collect()
}

/// Build an abstract synthetic `KkrScfComponentState` with zero core electrons.
fn synthetic_component(
    label: &str,
    concentration: f64,
    z: f64,
    kappa_scr: f64,
    r_bohr: &[f64],
) -> KkrScfComponentState {
    let n = r_bohr.len();
    let v_in_ha = synthetic_screened_coulomb_potential(r_bohr, z, kappa_scr);
    let r_ws = *r_bohr.last().expect("non-empty mesh");
    let vol_ws = (4.0 * PI / 3.0) * r_ws.powi(3);
    let n_unif = z / vol_ws;
    KkrScfComponentState {
        label: label.to_string(),
        concentration,
        atomic_number_z: z,
        core_electrons: 0.0,
        r_bohr: r_bohr.to_vec(),
        v_in_ha: v_in_ha.clone(),
        v_out_ha: v_in_ha,
        n_val_r: vec![n_unif; n],
        n_core_r: vec![0.0; n],
        valence_electrons: z,
    }
}

#[test]
fn analytic_spherical_hartree_uniform_and_exponential_spheres() {
    let r_ws = 2.5_f64;
    let n0 = 0.045_f64;
    let q_exact = (4.0 * PI / 3.0) * n0 * r_ws.powi(3);
    let eh_exact = 0.6 * q_exact * q_exact / r_ws;
    let w0_exact = 2.0 * PI * n0 * r_ws * r_ws;

    for (mesh_name, r_bohr) in [
        ("uniform", uniform_radial_mesh(r_ws, 61)),
        ("logarithmic", log_radial_mesh(1e-5, r_ws, 91)),
    ] {
        let n_r = vec![n0; r_bohr.len()];
        let res = spherical_hartree_potential(&r_bohr, &n_r).expect("uniform Hartree");

        assert!(
            (res.total_charge - q_exact).abs() / q_exact < 1e-12,
            "{mesh_name}: total charge mismatch: got {}, exact {q_exact}",
            res.total_charge
        );
        assert!(
            (res.hartree_energy_ha - eh_exact).abs() / eh_exact < 1e-12,
            "{mesh_name}: Hartree energy mismatch: got {}, exact {eh_exact}",
            res.hartree_energy_ha
        );
        assert!(
            (res.nuclear_moment - w0_exact).abs() / w0_exact < 1e-12,
            "{mesh_name}: nuclear moment mismatch: got {}, exact {w0_exact}",
            res.nuclear_moment
        );

        let mut max_rel_err = 0.0_f64;
        for (&r, &vh) in r_bohr.iter().zip(res.v_hartree_ha.iter()) {
            let exact = 2.0 * PI * n0 * (r_ws * r_ws - (r * r) / 3.0);
            let rel = (vh - exact).abs() / exact.abs();
            max_rel_err = max_rel_err.max(rel);
        }
        assert!(
            max_rel_err < 1e-12,
            "{mesh_name}: uniform sphere V_H(r) max rel err = {max_rel_err:.3e}"
        );
    }

    // Non-constant cusped exponential density n(r) = exp(-beta * r) on logarithmic meshes,
    // verifying both high accuracy and 4th-order convergence (121 -> 241 log points).
    let beta = 1.8_f64;
    let q_exp_exact = 4.0
        * PI
        * (2.0 / beta.powi(3)
            - (-beta * r_ws).exp()
                * (r_ws * r_ws / beta + 2.0 * r_ws / (beta * beta) + 2.0 / beta.powi(3)));
    let outer_edge = (-beta * r_ws).exp() * (r_ws / beta + 1.0 / (beta * beta));

    let r_log_coarse = log_radial_mesh(1e-5, r_ws, 121);
    let n_exp_coarse: Vec<f64> = r_log_coarse.iter().map(|&r| (-beta * r).exp()).collect();
    let res_coarse =
        spherical_hartree_potential(&r_log_coarse, &n_exp_coarse).expect("coarse exp Hartree");
    let q_err_coarse = (res_coarse.total_charge - q_exp_exact).abs() / q_exp_exact;

    let r_log = log_radial_mesh(1e-5, r_ws, 241);
    let n_exp: Vec<f64> = r_log.iter().map(|&r| (-beta * r).exp()).collect();
    let res_exp = spherical_hartree_potential(&r_log, &n_exp).expect("exponential Hartree");
    let q_err_fine = (res_exp.total_charge - q_exp_exact).abs() / q_exp_exact;

    assert!(
        q_err_fine < 1e-5,
        "exponential sphere Q rel err too large: {q_err_fine:.3e} (got {}, exact {q_exp_exact})",
        res_exp.total_charge
    );
    assert!(
        q_err_fine < q_err_coarse / 10.0,
        "expected ~4th-order radial convergence (coarse={q_err_coarse:.3e}, fine={q_err_fine:.3e})"
    );

    let mut max_exp_rel_err = 0.0_f64;
    for (&r, &vh) in r_log.iter().zip(res_exp.v_hartree_ha.iter()) {
        let exact = 4.0
            * PI
            * (2.0 / (beta.powi(3) * r)
                - (-beta * r).exp() * (1.0 / (beta * beta) + 2.0 / (beta.powi(3) * r))
                - outer_edge);
        let rel = (vh - exact).abs() / exact.abs();
        max_exp_rel_err = max_exp_rel_err.max(rel);
    }
    assert!(
        max_exp_rel_err < 1e-5,
        "exponential sphere V_H(r) max rel err = {max_exp_rel_err:.3e}"
    );

    // Also verify evaluate_radial_hartree_xc runs cleanly via BAANDI's lda_pz.
    let upd = evaluate_radial_hartree_xc(&r_log, 1.0, &n_exp).expect("Hartree+XC");
    assert!(upd.v_xc_ha.iter().all(|&v| v.is_finite() && v <= 0.0));
    assert!(upd.xc_energy_ha < 0.0 && upd.nuclear_energy_ha < 0.0 && upd.hartree_energy_ha > 0.0);
}

#[test]
fn analytic_free_electron_contour_green_function_charge_and_ef() {
    let r_ws = 2.0_f64;
    let vol_ws = (4.0 * PI / 3.0) * r_ws.powi(3);
    let e_fermi_ha = 0.25_f64;
    let cell = fcc_cell_for_r_ws(r_ws);

    // 1. Exact discrete-k Bloch free-electron residue verification on 4^3 fcc IBZ (lmax=4):
    //    Below E_F = 0.25 Ha, exactly 15 of 64 k-points are occupied:
    //    Gamma (1), {(-1,1,1)}*pi/(2a) (8, E = 0.1414 Ha), {(0,0,2)}*pi/(2a) (6, E = 0.1885 Ha).
    let lmax_4 = 4usize;
    let kpoints_4 = fcc_cubic_ibz_kpoints(4).expect("4^3 fcc IBZ");
    let bz_tau_4 = BrillouinZoneTau::new(cell.clone(), kpoints_4, lmax_4).expect("BZ tau 4^3");
    let conv_4 =
        KkrConventions::new(lmax_4, 0.0, SpinNormalization::NonmagneticSpinSummed).expect("conv");
    let empty_pot_4 =
        SphericalMuffinTinPotential::empty(r_ws, 61, lmax_4).expect("empty potential");
    let contour_cfg_4 = KkrContourConfig {
        e_bot_ha: -0.10,
        n_points: 20,
        min_imag_ha: 1e-4,
    };
    let contour_4 = build_semicircular_contour(contour_cfg_4, e_fermi_ha).expect("semicircle");
    assert_eq!(contour_4.nodes.len(), 20);
    assert!(
        contour_4
            .nodes
            .iter()
            .all(|n| n.z.z_ha.im >= contour_cfg_4.min_imag_ha)
    );

    let eval_4 = evaluate_contour_valence_charge(
        conv_4,
        &bz_tau_4,
        std::slice::from_ref(&empty_pot_4),
        &["FE".to_string()],
        &[1.0],
        &contour_4,
        &CpaConfig::default(),
        1,
    )
    .expect("empty-lattice 4^3 contour charge");
    assert_eq!(eval_4.cpa_summary, CpaContourSummary::pure_metal());

    let a_fcc = ((16.0 * PI) / 3.0).cbrt() * r_ws;
    let k_unit = (2.0 * PI) / (4.0 * a_fcc);
    let n_discrete_4 = 2.0 * (15.0 / 64.0);
    let e_band_discrete_4 = 2.0 * (8.0 * 1.5 + 6.0 * 2.0) * (k_unit * k_unit) / 64.0;
    let dens_discrete_4 = n_discrete_4 / vol_ws;

    let comp_4 = &eval_4.components[0];
    let q_disc_err = (comp_4.valence_electrons - n_discrete_4).abs() / n_discrete_4;
    let e_disc_err = (comp_4.band_energy_rel_ha - e_band_discrete_4).abs() / e_band_discrete_4;
    assert!(
        q_disc_err < 1e-4,
        "4^3 discrete-k contour N_val rel err = {q_disc_err:.4e} (got {}, exact {n_discrete_4})",
        comp_4.valence_electrons
    );
    assert!(
        e_disc_err < 1e-4,
        "4^3 discrete-k contour E_band rel err = {e_disc_err:.4e} (got {}, exact {e_band_discrete_4})",
        comp_4.band_energy_rel_ha
    );

    // Radial density must integrate consistently to valence_electrons and be uniform inside the sphere.
    let q_from_radial =
        integrate_radial_sphere(empty_pot_4.r_bohr(), &comp_4.n_val_r).expect("integrate n_val(r)");
    let radial_consistency = (q_from_radial - comp_4.valence_electrons).abs() / n_discrete_4;
    assert!(
        radial_consistency < 1e-4,
        "radial vs sphere integral mismatch: {radial_consistency:.4e}"
    );
    for (&r, &nr) in empty_pot_4.r_bohr().iter().zip(comp_4.n_val_r.iter()) {
        if r <= 0.85 * r_ws {
            let rel = (nr - dens_discrete_4).abs() / dens_discrete_4;
            assert!(
                rel < 1e-3,
                "4^3 free-electron radial density n({r:.3})={nr:.6} deviates from {dens_discrete_4:.6} (rel={rel:.3e})"
            );
        }
    }

    // 2. Continuum free-electron comparison on 8^3 fcc IBZ (29 k-pts, lmax=3) at E_F = 0.35 Ha,
    //    where the 8^3 discrete shell count (169/512 -> 0.660156) matches continuum N_FE(0.35)
    //    = 0.662834 within 0.40%, plus Fermi-level neutrality solver verification.
    let e_fermi_cont = 0.35_f64;
    let lmax_3 = 3usize;
    let kpoints_8 = fcc_cubic_ibz_kpoints(8).expect("8^3 fcc IBZ");
    let bz_tau_8 = BrillouinZoneTau::new(cell, kpoints_8, lmax_3).expect("BZ tau 8^3");
    let conv_3 =
        KkrConventions::new(lmax_3, 0.0, SpinNormalization::NonmagneticSpinSummed).expect("conv3");
    let empty_pot_3 =
        SphericalMuffinTinPotential::empty(r_ws, 51, lmax_3).expect("empty potential 3");
    let contour_cfg_8 = KkrContourConfig {
        e_bot_ha: -0.10,
        n_points: 16,
        min_imag_ha: 1e-4,
    };
    let contour_8 = build_semicircular_contour(contour_cfg_8, e_fermi_cont).expect("semicircle 8");
    let eval_8 = evaluate_contour_valence_charge(
        conv_3,
        &bz_tau_8,
        std::slice::from_ref(&empty_pot_3),
        &["FE".to_string()],
        &[1.0],
        &contour_8,
        &CpaConfig::default(),
        1,
    )
    .expect("empty-lattice 8^3 contour charge");

    let n_fe_continuum = 2.0 * (vol_ws / (6.0 * PI * PI)) * (2.0 * e_fermi_cont).powf(1.5);
    let q_cont_err = (eval_8.total_valence_electrons - n_fe_continuum).abs() / n_fe_continuum;
    assert!(
        q_cont_err < 0.015,
        "8^3 free-electron contour vs continuum N_FE rel err = {q_cont_err:.4e} (got {}, analytic {n_fe_continuum})",
        eval_8.total_valence_electrons
    );

    // Verify Fermi-level neutrality solver recovers E_F cleanly for target Q = N_FE(0.35).
    let (solved, neut_err) = solve_fermi_level_neutrality(
        conv_3,
        &bz_tau_8,
        &[empty_pot_3],
        &["FE".to_string()],
        &[1.0],
        n_fe_continuum,
        0.28,
        KkrContourConfig {
            e_bot_ha: -0.10,
            n_points: 16,
            min_imag_ha: 0.005,
        },
        &CpaConfig::default(),
        FermiSolveConfig {
            charge_tol: 1e-8,
            ..FermiSolveConfig::default()
        },
        1,
    )
    .expect("solve free-electron E_F");
    assert!(
        neut_err < 1e-7,
        "neutrality residual too large: {neut_err:.3e}"
    );
    assert!(
        (solved.e_fermi_ha - e_fermi_cont).abs() < 0.02,
        "solved E_F={} deviates from analytic continuum {e_fermi_cont}",
        solved.e_fermi_ha
    );
    println!(
        "FREE_ELECTRON_CONTOUR_PASS discrete4_err={q_disc_err:.2e} cont8_err={q_cont_err:.2e} solved_EF={:.5}",
        solved.e_fermi_ha
    );
}

#[test]
fn pure_metal_vs_identical_species_two_component_cpa_scf_parity() {
    let r_ws = 2.5_f64;
    let lmax = 2usize;
    let r_bohr = log_radial_mesh(1e-4, r_ws, 49);
    let cell = fcc_cell_for_r_ws(r_ws);
    let kpoints = fcc_cubic_ibz_kpoints(4).expect("4^3 fcc IBZ");

    let scf_cfg = AsaKkrScfConfig {
        lmax,
        spin: SpinNormalization::NonmagneticSpinSummed,
        contour: KkrContourConfig {
            e_bot_ha: -1.5,
            n_points: 12,
            min_imag_ha: 0.01,
        },
        mixing: KkrScfMixing::Anderson {
            beta: 0.3,
            history: 4,
        },
        cpa: CpaConfig {
            max_iterations: 100,
            tolerance: 1e-12,
            mixing_alpha: 0.5,
            check_causality: true,
        },
        fermi_solve: FermiSolveConfig {
            charge_tol: 1e-11,
            ..FermiSolveConfig::default()
        },
    };

    let mut pure_eval = AsaKkrScfEvaluator::new(
        BrillouinZoneTau::new(cell.clone(), kpoints.clone(), lmax).expect("pure bz"),
        scf_cfg,
    )
    .expect("pure evaluator");
    let mut cpa_eval = AsaKkrScfEvaluator::new(
        BrillouinZoneTau::new(cell, kpoints, lmax).expect("cpa bz"),
        scf_cfg,
    )
    .expect("cpa evaluator");

    let mut pure_state = make_initial_scf_state(
        0.15,
        0.0,
        vec![synthetic_component("A", 1.0, 1.0, 1.2, &r_bohr)],
    )
    .expect("pure init");

    let mut cpa_state = make_initial_scf_state(
        0.15,
        0.0,
        vec![
            synthetic_component("A", 0.5, 1.0, 1.2, &r_bohr),
            synthetic_component("B", 0.5, 1.0, 1.2, &r_bohr),
        ],
    )
    .expect("cpa init");

    // Verify exact parity across 2 consecutive steps (exercising both step 1 linear
    // start and step 2 Anderson DIIS mixing).
    for iter in 1..=2 {
        let pure_prop = pure_eval
            .evaluate_step(iter, &pure_state)
            .expect("pure step");
        let cpa_prop = cpa_eval.evaluate_step(iter, &cpa_state).expect("cpa step");

        assert_eq!(pure_prop.cpa_summary, CpaContourSummary::pure_metal());
        assert_eq!(cpa_prop.cpa_summary.points_evaluated, 12);
        assert!(!cpa_prop.cpa_summary.any_capped);
        assert!(!cpa_prop.cpa_summary.any_nonfinite);
        assert!(cpa_prop.cpa_summary.max_cpa_t_residual <= 1e-12);
        assert!(cpa_prop.cpa_summary.max_cpa_tau_residual <= 1e-12);

        let ps = &pure_prop.next_state;
        let cs = &cpa_prop.next_state;

        assert!(
            (ps.e_fermi_ha - cs.e_fermi_ha).abs() < 1e-10,
            "iter {iter}: E_F mismatch pure={} cpa={}",
            ps.e_fermi_ha,
            cs.e_fermi_ha
        );
        assert!(
            (ps.v_mtz_ha - cs.v_mtz_ha).abs() < 1e-10,
            "iter {iter}: V_MTZ mismatch pure={} cpa={}",
            ps.v_mtz_ha,
            cs.v_mtz_ha
        );
        assert!(
            (ps.total_energy_ha - cs.total_energy_ha).abs() < 1e-10,
            "iter {iter}: E_tot mismatch pure={} cpa={}",
            ps.total_energy_ha,
            cs.total_energy_ha
        );
        assert!(
            (ps.residuals.potential_rms_ha - cs.residuals.potential_rms_ha).abs() < 1e-10,
            "iter {iter}: potential_rms mismatch pure={} cpa={}",
            ps.residuals.potential_rms_ha,
            cs.residuals.potential_rms_ha
        );

        let pc = &ps.components[0];
        for comp_idx in 0..2 {
            let cc = &cs.components[comp_idx];
            assert!(
                (pc.valence_electrons - cc.valence_electrons).abs() < 1e-10,
                "iter {iter} comp {comp_idx}: N_val mismatch"
            );
            let max_dn = pc
                .n_val_r
                .iter()
                .zip(cc.n_val_r.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let max_dv_out = pc
                .v_out_ha
                .iter()
                .zip(cc.v_out_ha.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let max_dv_in = pc
                .v_in_ha
                .iter()
                .zip(cc.v_in_ha.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_dn < 1e-10 && max_dv_out < 1e-10 && max_dv_in < 1e-10,
                "iter {iter} comp {comp_idx}: radial parity failed (dn={max_dn:.3e}, dv_out={max_dv_out:.3e}, dv_in={max_dv_in:.3e})"
            );
        }

        pure_state = pure_prop.next_state;
        cpa_state = cpa_prop.next_state;
    }
}

#[test]
fn abstract_synthetic_binary_cpa_step_convergence_and_fail_closed_rejection() {
    let r_ws = 2.5_f64;
    let lmax = 2usize;
    let r_bohr = log_radial_mesh(1e-4, r_ws, 49);
    let cell = fcc_cell_for_r_ws(r_ws);
    let kpoints = fcc_cubic_ibz_kpoints(4).expect("4^3 fcc IBZ");

    let scf_cfg = AsaKkrScfConfig {
        lmax,
        spin: SpinNormalization::NonmagneticSpinSummed,
        contour: KkrContourConfig {
            e_bot_ha: -1.5,
            n_points: 12,
            min_imag_ha: 0.01,
        },
        mixing: KkrScfMixing::Anderson {
            beta: 0.3,
            history: 4,
        },
        cpa: CpaConfig {
            max_iterations: 150,
            tolerance: 1e-10,
            mixing_alpha: 0.5,
            check_causality: true,
        },
        fermi_solve: FermiSolveConfig {
            charge_tol: 1e-9,
            ..FermiSolveConfig::default()
        },
    };

    let mut evaluator = AsaKkrScfEvaluator::new(
        BrillouinZoneTau::new(cell.clone(), kpoints.clone(), lmax).expect("bz"),
        scf_cfg,
    )
    .expect("cpa evaluator");

    // Abstract synthetic species "A" (Z=1.0, c=0.6) and "B" (non-integer Z=1.25, c=0.4).
    let init_state = make_initial_scf_state(
        0.15,
        0.0,
        vec![
            synthetic_component("A", 0.6, 1.0, 1.1, &r_bohr),
            synthetic_component("B", 0.4, 1.25, 1.3, &r_bohr),
        ],
    )
    .expect("synthetic binary init");

    let mut state = init_state.clone();
    let mut pot_rms_history = Vec::new();
    for iter in 1..=4 {
        let prop = evaluator
            .evaluate_step(iter, &state)
            .expect("synthetic CPA SCF step");
        assert_eq!(prop.cpa_summary.points_evaluated, 12);
        assert!(!prop.cpa_summary.any_capped);
        assert!(!prop.cpa_summary.any_nonfinite);
        assert!(prop.cpa_summary.max_cpa_t_residual <= scf_cfg.cpa.tolerance);
        assert!(prop.cpa_summary.max_cpa_tau_residual <= scf_cfg.cpa.tolerance);

        let ns = &prop.next_state;
        assert!(
            ns.residuals.charge_neutrality_err < 1e-8,
            "iter {iter}: charge neutrality error {}",
            ns.residuals.charge_neutrality_err
        );
        assert!(ns.total_energy_ha.is_finite());
        assert!(ns.v_mtz_ha.is_finite());

        // Species A and B must carry distinct local charges while preserving total neutrality 1.10.
        let qa = ns.components[0].valence_electrons;
        let qb = ns.components[1].valence_electrons;
        assert!(
            (qa - qb).abs() > 1e-3,
            "expected species-resolved CPA charge difference, got qa={qa}, qb={qb}"
        );
        assert!(((0.6 * qa + 0.4 * qb) - 1.10).abs() < 1e-8);

        pot_rms_history.push(ns.residuals.potential_rms_ha);
        state = prop.next_state;
    }

    assert!(
        *pot_rms_history.last().unwrap() < 0.25 * pot_rms_history[0],
        "expected Anderson mixing convergence trend in synthetic CPA: {pot_rms_history:?}"
    );

    // Fail-closed CPA cap test: force max_iterations = 1 with tight tolerance -> CpaStepRejected.
    let mut capped_cfg = scf_cfg;
    capped_cfg.cpa = CpaConfig {
        max_iterations: 1,
        tolerance: 1e-14,
        mixing_alpha: 0.5,
        check_causality: true,
    };
    let mut capped_eval = AsaKkrScfEvaluator::new(
        BrillouinZoneTau::new(cell, kpoints, lmax).expect("bz capped"),
        capped_cfg,
    )
    .expect("capped evaluator");
    let err = capped_eval
        .evaluate_step(1, &init_state)
        .expect_err("capped CPA step must fail closed");
    match err {
        KkrScfError::CpaStepRejected {
            iteration,
            any_capped,
            ..
        } => {
            assert_eq!(iteration, 1);
            assert!(any_capped, "expected any_capped=true");
        }
        other => panic!("expected CpaStepRejected, got {other:?}"),
    }

    // Fail-closed non-finite potential rejection.
    let mut nan_state = init_state;
    nan_state.components[0].v_in_ha[10] = f64::NAN;
    let nan_err = evaluator
        .evaluate_step(7, &nan_state)
        .expect_err("NaN potential must fail closed");
    assert!(
        matches!(nan_err, KkrScfError::NonFiniteState(_)),
        "expected NonFiniteState, got {nan_err:?}"
    );
}

#[test]
fn pure_metal_synthetic_asa_scf_end_to_end_convergence() {
    let r_ws = 2.5_f64;
    let lmax = 1usize;
    let r_bohr = log_radial_mesh(1e-4, r_ws, 45);
    let cell = fcc_cell_for_r_ws(r_ws);
    let kpoints = fcc_cubic_ibz_kpoints(4).expect("4^3 fcc IBZ");

    let tol = KkrScfTolerances {
        max_iterations: 25,
        energy_tol_ha: 1e-6,
        charge_tol: 1e-8,
        potential_rms_tol_ha: 1e-5,
        cpa_tol: 1e-10,
    };

    let base_cfg = AsaKkrScfConfig {
        lmax,
        spin: SpinNormalization::NonmagneticSpinSummed,
        contour: KkrContourConfig {
            e_bot_ha: -1.5,
            n_points: 12,
            min_imag_ha: 0.01,
        },
        mixing: KkrScfMixing::Anderson {
            beta: 0.35,
            history: 5,
        },
        cpa: CpaConfig::default(),
        fermi_solve: FermiSolveConfig {
            charge_tol: 1e-9,
            ..FermiSolveConfig::default()
        },
    };

    let init = make_initial_scf_state(
        0.10,
        0.0,
        vec![synthetic_component("M", 1.0, 1.0, 1.4, &r_bohr)],
    )
    .expect("init pure model");

    // 1. Converge with Anderson mixing.
    let mut anderson_eval = AsaKkrScfEvaluator::new(
        BrillouinZoneTau::new(cell.clone(), kpoints.clone(), lmax).expect("bz anderson"),
        base_cfg,
    )
    .expect("anderson evaluator");
    let mut state_a = init.clone();
    let mut converged_iter_a = None;
    for iter in 1..=tol.max_iterations {
        let prop = anderson_eval
            .evaluate_step(iter, &state_a)
            .expect("anderson scf step");
        state_a = prop.next_state;
        if state_a.residuals.satisfies(&tol) {
            converged_iter_a = Some(iter);
            break;
        }
    }
    let iter_a = converged_iter_a.unwrap_or_else(|| {
        panic!(
            "Anderson SCF did not converge in {} iters; last residuals: {:?}",
            tol.max_iterations, state_a.residuals
        )
    });
    assert!(iter_a <= 20, "Anderson took {iter_a} iterations");

    // Verify ASA energy decomposition sum identity.
    let breakdown = anderson_eval
        .last_energy_breakdown()
        .expect("energy breakdown recorded");
    let recomposed = breakdown.kinetic_valence_ha
        + breakdown.nuclear_energy_ha
        + breakdown.hartree_energy_ha
        + breakdown.xc_energy_ha;
    assert!(
        (recomposed - breakdown.total_energy_ha).abs() < 1e-14,
        "energy breakdown mismatch: recomposed={recomposed}, total={}",
        breakdown.total_energy_ha
    );
    assert!(breakdown.kinetic_valence_ha > 0.0);
    assert!(breakdown.nuclear_energy_ha < 0.0);
    assert!(breakdown.hartree_energy_ha > 0.0);
    assert!(breakdown.xc_energy_ha < 0.0);

    // 2. Converge with Linear mixing and confirm same self-consistent fixed point.
    let mut linear_cfg = base_cfg;
    linear_cfg.mixing = KkrScfMixing::Linear { beta: 0.45 };
    let mut linear_eval = AsaKkrScfEvaluator::new(
        BrillouinZoneTau::new(cell, kpoints, lmax).expect("bz linear"),
        linear_cfg,
    )
    .expect("linear evaluator");
    let mut state_l = init;
    let mut converged_iter_l = None;
    for iter in 1..=30 {
        let prop = linear_eval
            .evaluate_step(iter, &state_l)
            .expect("linear scf step");
        state_l = prop.next_state;
        if state_l.residuals.satisfies(&tol) {
            converged_iter_l = Some(iter);
            break;
        }
    }
    assert!(
        converged_iter_l.is_some(),
        "Linear SCF did not converge in 40 iters; last residuals: {:?}",
        state_l.residuals
    );

    assert!(
        (state_a.total_energy_ha - state_l.total_energy_ha).abs() < 1e-5,
        "Anderson vs Linear total energy mismatch: {} vs {}",
        state_a.total_energy_ha,
        state_l.total_energy_ha
    );
    assert!(
        (state_a.e_fermi_ha - state_l.e_fermi_ha).abs() < 1e-4,
        "Anderson vs Linear E_F mismatch: {} vs {}",
        state_a.e_fermi_ha,
        state_l.e_fermi_ha
    );
    println!(
        "PURE_SYNTHETIC_SCF_CONVERGED anderson_iters={iter_a} linear_iters={} E_tot={:.8} E_F={:.6} V_MTZ={:.6} dV_rms={:.3e}",
        converged_iter_l.unwrap(),
        state_a.total_energy_ha,
        state_a.e_fermi_ha,
        state_a.v_mtz_ha,
        state_a.residuals.potential_rms_ha
    );
}

#[test]
fn weighted_anderson_suppresses_deep_core_log_grid_spike_without_boundary_overshoot() {
    let r = log_radial_mesh(1e-5, 2.97, 500);
    let w = normalized_spherical_shell_weights(&r).expect("valid shell weights");
    assert_eq!(w.len(), r.len());
    let w_sum: f64 = w.iter().sum();
    assert!(
        (w_sum - 1.0).abs() < 1e-14,
        "weights must sum to 1, got {w_sum}"
    );
    assert!(w.iter().all(|&wk| wk.is_finite() && wk > 0.0));

    // Deep-core logarithmic cluster (r < 0.05 Bohr, >200 points) carries < 5e-4 of r dr radial weight.
    let w_core: f64 = r
        .iter()
        .zip(w.iter())
        .filter(|&(&rk, _)| rk < 0.05)
        .map(|(_, &wk)| wk)
        .sum();
    assert!(
        w_core < 5e-4,
        "deep-core r dr weight fraction should be < 5e-4, got {w_core:.3e}"
    );

    // Construct 2-step history where:
    // - Outer valence points (r >= 0.05) follow f(x) = -x (exact root x = 0 via alpha = [-1, +2]),
    // - Deep-core points (r < 0.05) have an adversarial +25 -> +30 Ha spike that would drive
    //   unweighted DIIS to alpha = [+6, -5] and blow up x_next(R_WS) to +3.15 Ha!
    let mut x0 = vec![0.0_f64; r.len()];
    let mut f0 = vec![0.0_f64; r.len()];
    let mut x1 = vec![0.0_f64; r.len()];
    let mut f1 = vec![0.0_f64; r.len()];
    for (k, &rk) in r.iter().enumerate() {
        if rk < 0.05 {
            x0[k] = 0.0;
            f0[k] = 25.0;
            x1[k] = 2.5;
            f1[k] = 30.0;
        } else {
            x0[k] = 1.0;
            f0[k] = -1.0;
            x1[k] = 0.5;
            f1[k] = -0.5;
        }
    }

    let specs = vec![AndersonComponentSpec {
        label: "A".to_string(),
        concentration: 1.0,
        offset: 0,
        shell_weights: w,
    }];
    let history = vec![(x0, f0), (x1, f1)];
    let (next, used_weights) =
        mix_anderson_step(&history, &specs, 0.1).expect("valid Anderson step");
    let alpha = used_weights.expect("weighted Anderson should produce well-conditioned weights");
    assert!((alpha[0] + alpha[1] - 1.0).abs() < 1e-13);
    assert!(
        (alpha[1] - 1.805).abs() < 0.05,
        "expected outer-valence r dr DIIS weight ~1.805, got {:?}",
        alpha
    );
    let boundary_next = *next.last().expect("non-empty next");
    assert!(
        boundary_next.abs() < 0.12,
        "boundary v_next(R_WS) should move cleanly toward 0 without overshoot, got {boundary_next}"
    );
}

#[test]
fn weighted_anderson_exact_zero_ulp_component_swap_and_pure_endpoint_invariance() {
    let r_a = log_radial_mesh(1e-5, 2.6, 61);
    let r_b = log_radial_mesh(1e-5, 2.6, 61);
    let r_c = log_radial_mesh(1e-5, 2.6, 61);
    let w_a = normalized_spherical_shell_weights(&r_a).expect("w_a");
    let w_b = normalized_spherical_shell_weights(&r_b).expect("w_b");
    let w_c = normalized_spherical_shell_weights(&r_c).expect("w_c");

    type HistoryStep = (Vec<f64>, Vec<f64>);
    type CompSlice<'a> = (&'a str, f64, &'a [f64], &'a [HistoryStep]);

    let make_comp_history = |seed: f64, len: usize| -> Vec<HistoryStep> {
        (0..3)
            .map(|step| {
                let sf = (step as f64) + 1.0;
                let scale = 0.5_f64.powi(step);
                let x: Vec<f64> = (0..len)
                    .map(|k| (0.17 * (k as f64) + seed * sf).sin() + 0.05 * seed * sf)
                    .collect();
                let f: Vec<f64> = (0..len)
                    .map(|k| {
                        let kf = k as f64;
                        scale
                            * ((0.31 * kf + 1.7 * sf - 0.7 * seed).cos()
                                + 0.3 * (0.19 * kf - 1.3 * sf + seed).sin())
                    })
                    .collect();
                (x, f)
            })
            .collect()
    };

    let ha = make_comp_history(1.3, r_a.len());
    let hb = make_comp_history(2.7, r_b.len());
    let hc = make_comp_history(4.1, r_c.len());

    let combine = |parts: &[CompSlice<'_>]| -> (Vec<HistoryStep>, Vec<AndersonComponentSpec>) {
        let mut specs = Vec::with_capacity(parts.len());
        let mut offset = 0usize;
        for &(lbl, conc, w, _) in parts {
            specs.push(AndersonComponentSpec {
                label: lbl.to_string(),
                concentration: conc,
                offset,
                shell_weights: w.to_vec(),
            });
            offset += w.len();
        }
        let n_steps = parts[0].3.len();
        let mut hist = Vec::with_capacity(n_steps);
        for s in 0..n_steps {
            let mut x_flat = Vec::with_capacity(offset);
            let mut f_flat = Vec::with_capacity(offset);
            for &(_, _, _, h) in parts {
                x_flat.extend_from_slice(&h[s].0);
                f_flat.extend_from_slice(&h[s].1);
            }
            hist.push((x_flat, f_flat));
        }
        (hist, specs)
    };

    // 1. 2-component swap: [(A, 0.6), (B, 0.4)] vs [(B, 0.4), (A, 0.6)]
    let (h_ab, s_ab) = combine(&[("A", 0.6, &w_a, &ha), ("B", 0.4, &w_b, &hb)]);
    let (h_ba, s_ba) = combine(&[("B", 0.4, &w_b, &hb), ("A", 0.6, &w_a, &ha)]);
    let (next_ab, w_ab_opt) = mix_anderson_step(&h_ab, &s_ab, 0.25).expect("ab");
    let (next_ba, w_ba_opt) = mix_anderson_step(&h_ba, &s_ba, 0.25).expect("ba");
    let weights_ab = w_ab_opt.expect("ab DIIS weights");
    let weights_ba = w_ba_opt.expect("ba DIIS weights");
    assert_eq!(weights_ab.len(), weights_ba.len());
    for (wa, wb) in weights_ab.iter().zip(weights_ba.iter()) {
        assert_eq!(
            wa.to_bits(),
            wb.to_bits(),
            "2-comp swap DIIS weight ULP mismatch"
        );
    }
    let m = r_a.len();
    for k in 0..m {
        assert_eq!(
            next_ab[k].to_bits(),
            next_ba[m + k].to_bits(),
            "swap A ULP mismatch at {k}"
        );
        assert_eq!(
            next_ab[m + k].to_bits(),
            next_ba[k].to_bits(),
            "swap B ULP mismatch at {k}"
        );
    }

    // 2. 3-component permutation: [(A, 0.5), (B, 0.3), (C, 0.2)] vs [(C, 0.2), (A, 0.5), (B, 0.3)]
    let (h_abc, s_abc) = combine(&[
        ("A", 0.5, &w_a, &ha),
        ("B", 0.3, &w_b, &hb),
        ("C", 0.2, &w_c, &hc),
    ]);
    let (h_cab, s_cab) = combine(&[
        ("C", 0.2, &w_c, &hc),
        ("A", 0.5, &w_a, &ha),
        ("B", 0.3, &w_b, &hb),
    ]);
    let (next_abc, w_abc_opt) = mix_anderson_step(&h_abc, &s_abc, 0.2).expect("abc");
    let (next_cab, w_cab_opt) = mix_anderson_step(&h_cab, &s_cab, 0.2).expect("cab");
    let weights_abc = w_abc_opt.expect("abc DIIS weights");
    let weights_cab = w_cab_opt.expect("cab DIIS weights");
    for (w1, w2) in weights_abc.iter().zip(weights_cab.iter()) {
        assert_eq!(
            w1.to_bits(),
            w2.to_bits(),
            "3-comp permutation DIIS weight ULP mismatch"
        );
    }
    for k in 0..m {
        assert_eq!(next_abc[k].to_bits(), next_cab[m + k].to_bits());
        assert_eq!(next_abc[m + k].to_bits(), next_cab[2 * m + k].to_bits());
        assert_eq!(next_abc[2 * m + k].to_bits(), next_cab[k].to_bits());
    }

    // 3. Pure-endpoint exactness: [(A, 1.0), (B, 0.0)] == [(A, 1.0)] bit-for-bit even with
    //    huge residuals on zero-concentration species B.
    let hb_huge: Vec<(Vec<f64>, Vec<f64>)> = hb
        .iter()
        .map(|(x, f)| (x.clone(), f.iter().map(|&v| v * 1e6).collect()))
        .collect();
    let (h_pure, s_pure) = combine(&[("A", 1.0, &w_a, &ha)]);
    let (h_end, s_end) = combine(&[("A", 1.0, &w_a, &ha), ("B", 0.0, &w_b, &hb_huge)]);
    let (next_pure, w_pure_opt) = mix_anderson_step(&h_pure, &s_pure, 0.2).expect("pure");
    let (next_end, w_end_opt) = mix_anderson_step(&h_end, &s_end, 0.2).expect("endpoint");
    let weights_pure = w_pure_opt.expect("pure DIIS weights");
    let weights_end = w_end_opt.expect("endpoint DIIS weights");
    for (wp, we) in weights_pure.iter().zip(weights_end.iter()) {
        assert_eq!(
            wp.to_bits(),
            we.to_bits(),
            "pure-endpoint DIIS weight ULP mismatch"
        );
    }
    for k in 0..m {
        assert_eq!(
            next_pure[k].to_bits(),
            next_end[k].to_bits(),
            "pure-endpoint A ULP mismatch at {k}"
        );
    }
}

#[test]
fn weighted_anderson_excessive_weight_guard_falls_back_to_linear_mixing() {
    let r = log_radial_mesh(1e-5, 2.5, 41);
    let w = normalized_spherical_shell_weights(&r).expect("shell weights");
    let specs = vec![AndersonComponentSpec {
        label: "A".to_string(),
        concentration: 1.0,
        offset: 0,
        shell_weights: w,
    }];

    // f1 = 0.99 * f0 => unconstrained DIIS requires alpha = [-99.0, +100.0], which exceeds
    // ANDERSON_MAX_WEIGHT_ABS (12.0) and must fall back cleanly to damped linear mixing.
    let x0 = vec![1.0_f64; r.len()];
    let f0 = vec![2.0_f64; r.len()];
    let x1 = vec![1.2_f64; r.len()];
    let f1 = vec![1.98_f64; r.len()];
    let history = vec![(x0, f0), (x1.clone(), f1.clone())];

    const _: () = assert!(ANDERSON_MAX_WEIGHT_ABS == 12.0);
    assert!(
        solve_weighted_anderson_weights(&history, &specs).is_none(),
        "expected excessive DIIS weights (|alpha| ~ 100 > 12) to be rejected"
    );

    let beta = 0.1_f64;
    let (next, used_weights) =
        mix_anderson_step(&history, &specs, beta).expect("linear fallback step");
    assert!(
        used_weights.is_none(),
        "expected linear fallback (used_weights = None)"
    );
    for k in 0..r.len() {
        let expected = x1[k] + beta * f1[k];
        assert_eq!(
            next[k].to_bits(),
            expected.to_bits(),
            "linear fallback mismatch at index {k}"
        );
    }
}

#[test]
fn weighted_anderson_extrapolation_step_guard_falls_back_to_linear_mixing() {
    const _: () = assert!(ANDERSON_EXTRAP_MAX_STEP_HA == 0.50);

    let r = log_radial_mesh(1e-5, 2.6, 41);
    let m = r.len();
    let w = normalized_spherical_shell_weights(&r).expect("shell weights");
    let single_spec = vec![AndersonComponentSpec {
        label: "A".to_string(),
        concentration: 1.0,
        offset: 0,
        shell_weights: w.clone(),
    }];
    let beta = 0.1_f64;

    // 1. Healthy positive-slope contraction tail with |alpha| <= 12.0 and ||dx||_W <= 0.50 Ha:
    //    alpha = [-3, +4] => x_diis = 0.40, ||dx||_W = 0.30 <= 0.50 Ha (even though ||dx||/||f|| = 3.33)
    //    must be accepted so contraction-tail Anderson acceleration is preserved.
    let hist_tail = vec![
        (vec![0.0_f64; m], vec![0.12_f64; m]),
        (vec![0.10_f64; m], vec![0.09_f64; m]),
    ];
    let raw_w_tail = solve_weighted_anderson_weights(&hist_tail, &single_spec)
        .expect("weights |alpha| <= 4 must pass weight bound");
    assert!(raw_w_tail.iter().any(|&a| a < 0.0));
    let (next_tail, used_tail) =
        mix_anderson_step(&hist_tail, &single_spec, beta).expect("tail extrap step");
    let alpha_tail = used_tail.expect("small-residual contraction-tail step must be accepted");
    assert!((alpha_tail[1] - 4.0).abs() < 1e-9);
    assert!(next_tail.iter().all(|&v| (v - 0.40).abs() < 1e-9));

    // 2. Startup step-cap violation with |alpha| <= 12.0:
    //    alpha = [-1, +2] => x_diis = 0.0, ||dx||_W = 1.0 > max(0.50, 0.1 * 1.2) = 0.50 Ha
    //    must fall back bit-identically to damped linear mixing.
    let hist_cap = vec![
        (vec![2.0_f64; m], vec![-2.4_f64; m]),
        (vec![1.0_f64; m], vec![-1.2_f64; m]),
    ];
    let raw_w_cap = solve_weighted_anderson_weights(&hist_cap, &single_spec)
        .expect("weights |alpha| <= 2 must pass weight bound");
    assert!(raw_w_cap.iter().any(|&a| a < 0.0));
    let (next_cap, used_cap) =
        mix_anderson_step(&hist_cap, &single_spec, beta).expect("cap fallback step");
    assert!(
        used_cap.is_none(),
        "extrapolative startup step with ||dx||_W = 1.0 > 0.50 Ha must fall back to linear mixing"
    );
    for (&got, (&x1_k, &f1_k)) in next_cap
        .iter()
        .zip(hist_cap[1].0.iter().zip(hist_cap[1].1.iter()))
    {
        let expected = x1_k + beta * f1_k;
        assert_eq!(got.to_bits(), expected.to_bits());
    }

    // 3. Healthy extrapolative step within cap (||dx||_W = 0.30 <= 0.50) is accepted cleanly.
    let hist_ok = vec![
        (vec![0.6_f64; m], vec![-0.72_f64; m]),
        (vec![0.3_f64; m], vec![-0.36_f64; m]),
    ];
    let (next_ok, used_ok) =
        mix_anderson_step(&hist_ok, &single_spec, beta).expect("healthy extrap step");
    let alpha_ok = used_ok.expect("healthy extrapolative step must be accepted");
    assert!((alpha_ok[1] - 2.0).abs() < 1e-9);
    assert!(next_ok.iter().all(|&v| v.abs() < 1e-9));

    // 4. 0-ULP component-swap invariance on a startup-capped asymmetric 0.9 / 0.1 alloy step
    //    (||dx||_W = sqrt(0.9*0.36^2 + 0.1*3.24^2) = 1.08 Ha > 0.50 Ha => guarded fallback).
    let x0_a = vec![0.0_f64; m];
    let f0_a = vec![-0.15_f64; m];
    let x1_a = vec![-0.12_f64; m];
    let f1_a = vec![-0.1125_f64; m];
    let x0_b = vec![0.0_f64; m];
    let f0_b = vec![1.35_f64; m];
    let x1_b = vec![1.08_f64; m];
    let f1_b = vec![1.0125_f64; m];

    let mut h_ab_0_x = x0_a.clone();
    h_ab_0_x.extend_from_slice(&x0_b);
    let mut h_ab_0_f = f0_a.clone();
    h_ab_0_f.extend_from_slice(&f0_b);
    let mut h_ab_1_x = x1_a.clone();
    h_ab_1_x.extend_from_slice(&x1_b);
    let mut h_ab_1_f = f1_a.clone();
    h_ab_1_f.extend_from_slice(&f1_b);
    let hist_ab = vec![(h_ab_0_x, h_ab_0_f), (h_ab_1_x, h_ab_1_f)];
    let specs_ab = vec![
        AndersonComponentSpec {
            label: "A".to_string(),
            concentration: 0.9,
            offset: 0,
            shell_weights: w.clone(),
        },
        AndersonComponentSpec {
            label: "B".to_string(),
            concentration: 0.1,
            offset: m,
            shell_weights: w.clone(),
        },
    ];

    let mut h_ba_0_x = x0_b;
    h_ba_0_x.extend_from_slice(&x0_a);
    let mut h_ba_0_f = f0_b;
    h_ba_0_f.extend_from_slice(&f0_a);
    let mut h_ba_1_x = x1_b;
    h_ba_1_x.extend_from_slice(&x1_a);
    let mut h_ba_1_f = f1_b;
    h_ba_1_f.extend_from_slice(&f1_a);
    let hist_ba = vec![(h_ba_0_x, h_ba_0_f), (h_ba_1_x, h_ba_1_f)];
    let specs_ba = vec![
        AndersonComponentSpec {
            label: "B".to_string(),
            concentration: 0.1,
            offset: 0,
            shell_weights: w.clone(),
        },
        AndersonComponentSpec {
            label: "A".to_string(),
            concentration: 0.9,
            offset: m,
            shell_weights: w,
        },
    ];

    let (next_ab, used_ab) = mix_anderson_step(&hist_ab, &specs_ab, beta).expect("ab guarded");
    let (next_ba, used_ba) = mix_anderson_step(&hist_ba, &specs_ba, beta).expect("ba guarded");
    assert!(used_ab.is_none() && used_ba.is_none());
    for k in 0..m {
        assert_eq!(next_ab[k].to_bits(), next_ba[m + k].to_bits());
        assert_eq!(next_ab[m + k].to_bits(), next_ba[k].to_bits());
    }
}
