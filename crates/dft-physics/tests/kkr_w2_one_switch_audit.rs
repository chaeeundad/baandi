//! One-switch-at-a-time pre-mixing proposal wiring audit for Week-2 KKR-ASA / CPA
//! opt-in physics (`AsaKkrScfEvaluator`, Issue #221).
//!
//! Audits every single Week-2 switch in complete isolation from an identical accepted
//! starting state, inspecting the unmixed step-1 proposal (`v_out_ha`, `n_val_r`,
//! `n_core_r`, `e_fermi_ha`, `total_energy_ha`, `last_energy_breakdown`, and
//! `last_execution_audit`) against direct standalone physics module calls.
//!
//! Uses ONLY abstract synthetic fixtures (`"M"`, `"A"`, `"B"`). Zero real alloy or
//! external-code runs.

use std::f64::consts::PI;

use dft_geometry::Cell;
use dft_physics::kkr::conventions::{ComplexEnergy, SpinNormalization};
use dft_physics::kkr::cpa::CpaConfig;
use dft_physics::kkr::cpa_electrostatics::CpaElectrostaticsModel;
use dft_physics::kkr::dirac_core::{
    DiracCoreSolverConfig, DiracCoreStateSpec, solve_dirac_core_shells,
};
use dft_physics::kkr::scalar_rel::{
    C_LIGHT_AU, ScalarRelativisticScatterer, ValenceRelativityMode,
};
use dft_physics::kkr::scattering::SphericalMuffinTinPotential;
use dft_physics::kkr::scf_contract::{
    KkrContourConfig, KkrScfCheckpointStore, KkrScfComponentState, KkrScfMixing,
    KkrScfStepEvaluator, KkrScfTolerances,
};
use dft_physics::kkr::scf_control::{InMemoryCheckpointStore, KkrScfDriver};
use dft_physics::kkr::scf_physics::{
    AsaKkrScfConfig, AsaKkrScfEvaluator, FermiSolveConfig,
    evaluate_radial_hartree_xc_with_functional, integrate_radial_sphere, make_initial_scf_state,
};
use dft_physics::kkr::tau_dos::{BrillouinZoneTau, fcc_cubic_ibz_kpoints};
use dft_physics::kkr::vwn::{KkrXcFunctional, evaluate_kkr_xc_point};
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

fn synthetic_component(
    label: &str,
    concentration: f64,
    z: f64,
    core_electrons: f64,
    kappa_scr: f64,
    r_bohr: &[f64],
) -> KkrScfComponentState {
    let n = r_bohr.len();
    let v_in_ha = screened_coulomb_vec(r_bohr, z, kappa_scr);
    let r_ws = *r_bohr.last().expect("non-empty mesh");
    let vol_ws = (4.0 * PI / 3.0) * r_ws.powi(3);
    let val_e = (z - core_electrons).max(0.0);
    KkrScfComponentState {
        label: label.to_string(),
        concentration,
        atomic_number_z: z,
        core_electrons,
        r_bohr: r_bohr.to_vec(),
        v_in_ha: v_in_ha.clone(),
        v_out_ha: v_in_ha,
        n_val_r: vec![val_e / vol_ws; n],
        n_core_r: vec![0.0; n],
        valence_electrons: val_e,
    }
}

fn audit_scf_cfg(
    lmax: usize,
    e_bot_ha: f64,
    n_points: usize,
    charge_tol: f64,
    cpa_tol: f64,
) -> AsaKkrScfConfig {
    AsaKkrScfConfig {
        lmax,
        spin: SpinNormalization::NonmagneticSpinSummed,
        contour: KkrContourConfig {
            e_bot_ha,
            n_points,
            min_imag_ha: 0.01,
        },
        mixing: KkrScfMixing::Anderson {
            beta: 0.35,
            history: 5,
        },
        cpa: CpaConfig {
            max_iterations: 150,
            tolerance: cpa_tol,
            mixing_alpha: 0.5,
            check_causality: true,
        },
        fermi_solve: FermiSolveConfig {
            charge_tol,
            max_evaluations: 60,
            ..FermiSolveConfig::default()
        },
    }
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

#[test]
fn switch1_scalar_relativistic_valence_only_pre_mixing_audit() {
    let r_ws = 2.4_f64;
    let lmax = 1usize;
    let r_bohr = log_radial_mesh(1e-4, r_ws, 61);
    let cell = fcc_cell_for_r_ws(r_ws);
    let kpoints = fcc_cubic_ibz_kpoints(4).expect("4^3 IBZ");
    let cfg = audit_scf_cfg(lmax, -1.8, 12, 1e-12, 1e-12);
    let init = make_initial_scf_state(
        0.15,
        0.0,
        vec![synthetic_component("M", 1.0, 2.0, 0.0, 1.5, &r_bohr)],
    )
    .expect("init");

    // 1. Standalone single-site relativistic scattering verification on the exact same v_in_ha.
    let pot =
        SphericalMuffinTinPotential::new(r_bohr.clone(), init.components[0].v_in_ha.clone(), lmax)
            .expect("pot");
    let z_contour = ComplexEnergy::retarded_ha(-0.20, 0.35).expect("z_contour");
    let z_real = ComplexEnergy::retarded_ha(0.25, 0.01).expect("z_real");

    let sc_nr = ScalarRelativisticScatterer::new(&pot, 2.0, ValenceRelativityMode::NonRelativistic)
        .expect("sc_nr");
    let sc_c15 = ScalarRelativisticScatterer::new(
        &pot,
        2.0,
        ValenceRelativityMode::ScalarRelativistic {
            speed_of_light_au: 15.0,
        },
    )
    .expect("sc_c15");
    let sc_codata = ScalarRelativisticScatterer::new(
        &pot,
        2.0,
        ValenceRelativityMode::scalar_relativistic_codata(),
    )
    .expect("sc_codata");

    for (tag, z_pt) in [("contour", z_contour), ("real_axis", z_real)] {
        let nr_ch = sc_nr.solve_channel(0, z_pt).expect("nr l=0");
        let c15_ch = sc_c15.solve_channel(0, z_pt).expect("c15 l=0");
        let codata_ch = sc_codata.solve_channel(0, z_pt).expect("codata l=0");

        let d_delta_c15 = (c15_ch.phase_shift - nr_ch.phase_shift).norm();
        let d_t_c15 = (c15_ch.t_l - nr_ch.t_l).norm();
        let d_delta_codata = (codata_ch.phase_shift - nr_ch.phase_shift).norm();
        let d_t_codata = (codata_ch.t_l - nr_ch.t_l).norm();
        assert!(
            d_delta_c15 > 1e-4 && d_t_c15 > 1e-4,
            "{tag}: expected measurable c=15 scattering shift, got d_delta={d_delta_c15:.3e}, d_t={d_t_c15:.3e}"
        );
        assert!(
            d_delta_codata > 1e-6 && d_t_codata > 1e-6 && d_delta_codata < d_delta_c15,
            "{tag}: expected measurable CODATA scattering shift, got d_delta={d_delta_codata:.3e}, d_t={d_t_codata:.3e}"
        );
    }

    // 2. One-switch step-1 pre-mixing proposal audit (only valence_relativity changes).
    let run_step1 = |mode: ValenceRelativityMode| {
        let mut opts = KkrWeek2PhysicsOptions::week1_default();
        opts.valence_relativity = mode;
        let mut ev = AsaKkrScfEvaluator::new_with_week2(
            BrillouinZoneTau::new(cell.clone(), kpoints.clone(), lmax).expect("bz"),
            cfg,
            opts,
        )
        .expect("ev");
        let prop = ev.evaluate_step(1, &init).expect("step 1");
        let audit = ev.last_execution_audit().expect("audit").clone();
        let bd = ev.last_energy_breakdown().expect("breakdown");
        (prop.next_state, audit, bd)
    };

    let (nr_st, nr_audit, _) = run_step1(ValenceRelativityMode::NonRelativistic);
    let (c15_st, c15_audit, _) = run_step1(ValenceRelativityMode::ScalarRelativistic {
        speed_of_light_au: 15.0,
    });
    let (codata_st, codata_audit, _) =
        run_step1(ValenceRelativityMode::scalar_relativistic_codata());
    let (c1000_st, c1000_audit, _) = run_step1(ValenceRelativityMode::ScalarRelativistic {
        speed_of_light_au: 1000.0 * C_LIGHT_AU,
    });

    assert_eq!(nr_audit.valence_relativity_executed, "non_relativistic");
    for (audit, c_exp) in [
        (&c15_audit, 15.0),
        (&codata_audit, C_LIGHT_AU),
        (&c1000_audit, 1000.0 * C_LIGHT_AU),
    ] {
        assert_eq!(audit.valence_relativity_executed, "scalar_relativistic");
        assert_eq!(audit.speed_of_light_au, Some(c_exp));
        assert_eq!(audit.xc_functional_executed, "lda_pz81");
        assert_eq!(audit.core_mode_executed, "frozen");
        assert_eq!(audit.electrostatics_executed, "none");
    }

    let dv_c15 = max_abs_diff(
        &c15_st.components[0].v_out_ha,
        &nr_st.components[0].v_out_ha,
    );
    let dn_c15 = max_abs_diff(&c15_st.components[0].n_val_r, &nr_st.components[0].n_val_r);
    let def_c15 = (c15_st.e_fermi_ha - nr_st.e_fermi_ha).abs();
    let de_c15 = (c15_st.total_energy_ha - nr_st.total_energy_ha).abs();

    let dv_codata = max_abs_diff(
        &codata_st.components[0].v_out_ha,
        &nr_st.components[0].v_out_ha,
    );
    let dn_codata = max_abs_diff(
        &codata_st.components[0].n_val_r,
        &nr_st.components[0].n_val_r,
    );
    let def_codata = (codata_st.e_fermi_ha - nr_st.e_fermi_ha).abs();
    let de_codata = (codata_st.total_energy_ha - nr_st.total_energy_ha).abs();

    let dv_1000c = max_abs_diff(
        &c1000_st.components[0].v_out_ha,
        &nr_st.components[0].v_out_ha,
    );
    let dn_1000c = max_abs_diff(
        &c1000_st.components[0].n_val_r,
        &nr_st.components[0].n_val_r,
    );
    let def_1000c = (c1000_st.e_fermi_ha - nr_st.e_fermi_ha).abs();
    let de_1000c = (c1000_st.total_energy_ha - nr_st.total_energy_ha).abs();

    assert!(
        dv_c15 > 1e-3 && dn_c15 > 1e-4 && def_c15 > 1e-4 && de_c15 > 1e-3,
        "expected strong c=15 step-1 shifts: dv={dv_c15:.3e}, dn={dn_c15:.3e}, def={def_c15:.3e}, de={de_c15:.3e}"
    );
    assert!(
        dv_codata > 1e-6 && dn_codata > 1e-6 && def_codata > 1e-6 && de_codata > 1e-6,
        "expected measurable CODATA step-1 shifts: dv={dv_codata:.3e}, dn={dn_codata:.3e}, def={def_codata:.3e}, de={de_codata:.3e}"
    );

    // Exact O(1/c^2) scaling between c = 15 and CODATA c_0 = 137.036: (c_0 / 15)^2 ~= 83.46.
    let ratio_e = de_c15 / de_codata;
    let ratio_v = dv_c15 / dv_codata;
    assert!(
        (60.0..=115.0).contains(&ratio_e) && (60.0..=115.0).contains(&ratio_v),
        "expected ~83.5x O(1/c^2) scaling from c=15 to c_0, got ratio_e={ratio_e:.2}, ratio_v={ratio_v:.2}"
    );

    // Non-relativistic limit at c = 1000 * c_0: ~1e-6 smaller than CODATA.
    assert!(
        dv_1000c < 1e-8 && dn_1000c < 1e-8 && def_1000c < 1e-8 && de_1000c < 1e-8,
        "expected c=1000*c_0 to converge to NR < 1e-8: dv={dv_1000c:.3e}, dn={dn_1000c:.3e}, def={def_1000c:.3e}, de={de_1000c:.3e}"
    );
    assert!(
        de_1000c < de_codata * 1e-4 && dv_1000c < dv_codata * 1e-4,
        "expected c=1000*c_0 << CODATA shift: de_1000c={de_1000c:.3e}, dv_1000c={dv_1000c:.3e}"
    );

    println!(
        "AUDIT_SWITCH1_SR dv_c15={dv_c15:.3e} de_c15={de_c15:.3e} dv_codata={dv_codata:.3e} de_codata={de_codata:.3e} ratio_e={ratio_e:.2} dv_1000c={dv_1000c:.3e} de_1000c={de_1000c:.3e}"
    );
}

#[test]
fn switch2_live_dirac_core_only_pre_mixing_audit() {
    let r_ws = 2.4_f64;
    let lmax = 1usize;
    let r_bohr = log_radial_mesh(1e-5, r_ws, 121);
    let cell = fcc_cell_for_r_ws(r_ws);
    let kpoints = fcc_cubic_ibz_kpoints(4).expect("4^3 IBZ");
    let cfg = audit_scf_cfg(lmax, -1.2, 12, 1e-12, 1e-12);

    // Non-zero placeholder initial n_core_r distinct from Dirac 1s1/2, plus non-zero v_mtz_ha
    // to verify V_core(r) = V_in(r) + v_mtz_ha is passed identically to dirac_core.
    let mut comp = synthetic_component("M4", 1.0, 4.0, 2.0, 1.8, &r_bohr);
    let alpha_placeholder = 2.5_f64;
    comp.n_core_r = r_bohr
        .iter()
        .map(|&r| 2.0 * (alpha_placeholder.powi(3) / PI) * (-2.0 * alpha_placeholder * r).exp())
        .collect();
    let v_mtz_init = -0.15_f64;
    let init = make_initial_scf_state(0.15, v_mtz_init, vec![comp]).expect("init Z=4");

    // 1. Standalone Dirac 1s1/2 solve on exact same V_in(r) + v_mtz_ha.
    let spec_1s = DiracCoreStateSpec::new(1, -1).expect("1s1/2");
    let v_core_ha: Vec<f64> = init.components[0]
        .v_in_ha
        .iter()
        .map(|&v| v + init.v_mtz_ha)
        .collect();
    let standalone = solve_dirac_core_shells(
        &r_bohr,
        &v_core_ha,
        4.0,
        &[spec_1s],
        DiracCoreSolverConfig::fully_relativistic(),
    )
    .expect("standalone Dirac 1s1/2");

    // 2. Step-1 FrozenCore vs LiveCore ONLY (all other switches OFF).
    let mut ev_frozen = AsaKkrScfEvaluator::new_with_week2(
        BrillouinZoneTau::new(cell.clone(), kpoints.clone(), lmax).expect("bz frozen"),
        cfg,
        KkrWeek2PhysicsOptions::week1_default(),
    )
    .expect("ev frozen");
    let prop_frozen = ev_frozen.evaluate_step(1, &init).expect("frozen step 1");

    let mut opts_live = KkrWeek2PhysicsOptions::week1_default();
    opts_live.core_update = KkrCoreUpdateMode::LiveCore {
        solver: DiracCoreSolverConfig::fully_relativistic(),
        component_shells: vec![vec![spec_1s]],
    };
    let mut ev_live = AsaKkrScfEvaluator::new_with_week2(
        BrillouinZoneTau::new(cell, kpoints, lmax).expect("bz live"),
        cfg,
        opts_live,
    )
    .expect("ev live");
    let prop_live = ev_live.evaluate_step(1, &init).expect("live step 1");
    let audit_live = ev_live.last_execution_audit().expect("audit live");

    assert_eq!(audit_live.core_mode_executed, "dirac_live");
    assert_eq!(audit_live.core_shells_solved, 1);
    assert_eq!(audit_live.valence_relativity_executed, "non_relativistic");
    assert_eq!(audit_live.xc_functional_executed, "lda_pz81");
    assert_eq!(audit_live.electrostatics_executed, "none");

    // Exact match to standalone Dirac core density & eigenvalue (< 1e-13).
    let max_ncore_err = max_abs_diff(
        &prop_live.next_state.components[0].n_core_r,
        &standalone.n_core_bohr3,
    );
    let eig_err = (audit_live.component_core_eigenvalues[0][0].eigenvalue_ha
        - standalone.states[0].epsilon_ha)
        .abs();
    assert!(
        max_ncore_err < 1e-13,
        "live n_core_r must match standalone Dirac solve < 1e-13, got {max_ncore_err:.3e}"
    );
    assert!(
        eig_err < 1e-13,
        "live 1s1/2 eigenvalue must match standalone < 1e-13, got {eig_err:.3e}"
    );

    let core_q = integrate_radial_sphere(&r_bohr, &prop_live.next_state.components[0].n_core_r)
        .expect("integrate live n_core_r");
    assert!(
        (core_q - 2.0).abs() < 1e-3,
        "expected integrated live n_core_r ~= 2.0 within 1e-3, got {core_q:.8}"
    );

    // FrozenCore keeps placeholder n_core_r untouched; step-1 valence density is bit-identical.
    assert_eq!(
        prop_frozen.next_state.components[0].n_core_r,
        init.components[0].n_core_r
    );
    let core_diff = max_abs_diff(
        &prop_live.next_state.components[0].n_core_r,
        &prop_frozen.next_state.components[0].n_core_r,
    );
    assert!(
        core_diff > 1.0,
        "expected placeholder vs Dirac 1s1/2 core density difference > 1.0, got {core_diff:.3e}"
    );
    assert_eq!(
        prop_live.next_state.components[0].n_val_r, prop_frozen.next_state.components[0].n_val_r,
        "step-1 valence density must be bit-identical before mixing"
    );

    // Verify unmixed v_out_ha shift matches exact standalone Hartree+XC shift induced by n_core_r.
    let n_val = &prop_live.next_state.components[0].n_val_r;
    let n_tot_live: Vec<f64> = prop_live.next_state.components[0]
        .n_core_r
        .iter()
        .zip(n_val.iter())
        .map(|(&nc, &nv)| nc + nv)
        .collect();
    let n_tot_frozen: Vec<f64> = prop_frozen.next_state.components[0]
        .n_core_r
        .iter()
        .zip(n_val.iter())
        .map(|(&nc, &nv)| nc + nv)
        .collect();
    let upd_live = evaluate_radial_hartree_xc_with_functional(
        &r_bohr,
        4.0,
        &n_tot_live,
        KkrXcFunctional::LdaPz81,
    )
    .expect("upd live");
    let upd_frozen = evaluate_radial_hartree_xc_with_functional(
        &r_bohr,
        4.0,
        &n_tot_frozen,
        KkrXcFunctional::LdaPz81,
    )
    .expect("upd frozen");

    let mut max_v_shift_err = 0.0_f64;
    let mut max_v_shift_mag = 0.0_f64;
    for i in 0..r_bohr.len() {
        let lhs = (prop_live.next_state.components[0].v_out_ha[i] + prop_live.next_state.v_mtz_ha)
            - (prop_frozen.next_state.components[0].v_out_ha[i] + prop_frozen.next_state.v_mtz_ha);
        let rhs = upd_live.v_raw_ha[i] - upd_frozen.v_raw_ha[i];
        max_v_shift_err = max_v_shift_err.max((lhs - rhs).abs());
        max_v_shift_mag = max_v_shift_mag.max(rhs.abs());
    }
    assert!(
        max_v_shift_mag > 1e-2,
        "expected measurable Hartree+XC shift from live core update, got {max_v_shift_mag:.3e}"
    );
    assert!(
        max_v_shift_err < 1e-12,
        "unmixed v_out_ha shift must match standalone Hartree+XC shift < 1e-12, got {max_v_shift_err:.3e}"
    );

    println!(
        "AUDIT_SWITCH2_DIRAC_CORE E_1s={:.8} Q_core={core_q:.6} max_ncore_err={max_ncore_err:.3e} eig_err={eig_err:.3e} max_v_shift_mag={max_v_shift_mag:.3e} max_v_shift_err={max_v_shift_err:.3e}",
        standalone.states[0].epsilon_ha
    );
}

#[test]
fn switch3_xc_vwn5_and_vwn_rpa_only_exact_same_density_audit() {
    let r_ws = 2.4_f64;
    let lmax = 1usize;
    // Valence-only Z = 2 mesh with r_0 = 2e-3 Bohr keeps |V_nuc(r_0)| = 1000 Ha so IEEE-754
    // subtraction rounding (<= 2 ULP ~= 4e-13 Ha) stays strictly below 1e-12 at every node i.
    let r_bohr = log_radial_mesh(2e-3, r_ws, 61);
    let cell = fcc_cell_for_r_ws(r_ws);
    let kpoints = fcc_cubic_ibz_kpoints(4).expect("4^3 IBZ");
    let cfg = audit_scf_cfg(lmax, -1.8, 12, 1e-12, 1e-12);
    let init = make_initial_scf_state(
        0.15,
        0.0,
        vec![synthetic_component("M", 1.0, 2.0, 0.0, 1.5, &r_bohr)],
    )
    .expect("init");

    let run_xc = |xc: KkrXcFunctional| {
        let mut opts = KkrWeek2PhysicsOptions::week1_default();
        opts.xc_functional = xc;
        let mut ev = AsaKkrScfEvaluator::new_with_week2(
            BrillouinZoneTau::new(cell.clone(), kpoints.clone(), lmax).expect("bz"),
            cfg,
            opts,
        )
        .expect("ev");
        let prop = ev.evaluate_step(1, &init).expect("step 1");
        let bd = ev.last_energy_breakdown().expect("breakdown");
        let audit = ev.last_execution_audit().expect("audit").clone();
        (prop.next_state, bd, audit)
    };

    let (st_pz, bd_pz, au_pz) = run_xc(KkrXcFunctional::LdaPz81);
    let (st_vwn5, bd_vwn5, au_vwn5) = run_xc(KkrXcFunctional::LdaVwn5);
    let (st_rpa, bd_rpa, au_rpa) = run_xc(KkrXcFunctional::LdaVwnRpa);

    assert_eq!(au_pz.xc_functional_executed, "lda_pz81");
    assert_eq!(au_vwn5.xc_functional_executed, "lda_vwn5");
    assert_eq!(au_rpa.xc_functional_executed, "lda_vwn_rpa");
    for au in [&au_pz, &au_vwn5, &au_rpa] {
        assert_eq!(au.valence_relativity_executed, "non_relativistic");
        assert_eq!(au.core_mode_executed, "frozen");
        assert_eq!(au.electrostatics_executed, "none");
    }

    // Step-1 n_val_r and n_core_r (and n_tot) must be BIT-IDENTICAL across all three XC switches.
    for i in 0..r_bohr.len() {
        assert_eq!(
            st_vwn5.components[0].n_val_r[i].to_bits(),
            st_pz.components[0].n_val_r[i].to_bits(),
            "VWN5 vs PZ81 step-1 n_val_r must be bit-identical at i={i}"
        );
        assert_eq!(
            st_rpa.components[0].n_val_r[i].to_bits(),
            st_pz.components[0].n_val_r[i].to_bits(),
            "VWN-RPA vs PZ81 step-1 n_val_r must be bit-identical at i={i}"
        );
        assert_eq!(
            st_vwn5.components[0].n_core_r[i].to_bits(),
            st_pz.components[0].n_core_r[i].to_bits()
        );
        assert_eq!(
            st_rpa.components[0].n_core_r[i].to_bits(),
            st_pz.components[0].n_core_r[i].to_bits()
        );
    }

    let n_tot: Vec<f64> = st_pz.components[0]
        .n_core_r
        .iter()
        .zip(st_pz.components[0].n_val_r.iter())
        .map(|(&nc, &nv)| nc + nv)
        .collect();

    let mut max_err_vwn5_pz = 0.0_f64;
    let mut max_err_rpa_vwn5 = 0.0_f64;
    let mut max_mag_vwn5_pz = 0.0_f64;
    let mut max_mag_rpa_vwn5 = 0.0_f64;
    let mut deps_vwn5_pz = Vec::with_capacity(r_bohr.len());
    let mut deps_rpa_vwn5 = Vec::with_capacity(r_bohr.len());

    for (i, &n_i) in n_tot.iter().enumerate() {
        let pt_pz = evaluate_kkr_xc_point(KkrXcFunctional::LdaPz81, n_i).expect("pz pt");
        let pt_vwn5 = evaluate_kkr_xc_point(KkrXcFunctional::LdaVwn5, n_i).expect("vwn5 pt");
        let pt_rpa = evaluate_kkr_xc_point(KkrXcFunctional::LdaVwnRpa, n_i).expect("rpa pt");

        let v_pz = pt_pz.v_x + pt_pz.v_c;
        let v_vwn5 = pt_vwn5.v_x + pt_vwn5.v_c;
        let v_rpa = pt_rpa.v_x + pt_rpa.v_c;

        let lhs_vwn5_pz = (st_vwn5.components[0].v_out_ha[i] + st_vwn5.v_mtz_ha)
            - (st_pz.components[0].v_out_ha[i] + st_pz.v_mtz_ha);
        let rhs_vwn5_pz = v_vwn5 - v_pz;
        max_err_vwn5_pz = max_err_vwn5_pz.max((lhs_vwn5_pz - rhs_vwn5_pz).abs());
        max_mag_vwn5_pz = max_mag_vwn5_pz.max(rhs_vwn5_pz.abs());

        let lhs_rpa_vwn5 = (st_rpa.components[0].v_out_ha[i] + st_rpa.v_mtz_ha)
            - (st_vwn5.components[0].v_out_ha[i] + st_vwn5.v_mtz_ha);
        let rhs_rpa_vwn5 = v_rpa - v_vwn5;
        max_err_rpa_vwn5 = max_err_rpa_vwn5.max((lhs_rpa_vwn5 - rhs_rpa_vwn5).abs());
        max_mag_rpa_vwn5 = max_mag_rpa_vwn5.max(rhs_rpa_vwn5.abs());

        let e_pz = pt_pz.eps_x + pt_pz.eps_c;
        let e_vwn5 = pt_vwn5.eps_x + pt_vwn5.eps_c;
        let e_rpa = pt_rpa.eps_x + pt_rpa.eps_c;
        deps_vwn5_pz.push(n_i * (e_vwn5 - e_pz));
        deps_rpa_vwn5.push(n_i * (e_rpa - e_vwn5));
    }

    assert!(
        max_mag_vwn5_pz > 1e-4 && max_mag_rpa_vwn5 > 1e-3,
        "expected non-trivial XC potential shifts: vwn5-pz={max_mag_vwn5_pz:.3e}, rpa-vwn5={max_mag_rpa_vwn5:.3e}"
    );
    assert!(
        max_err_vwn5_pz < 1e-12,
        "pointwise VWN5-PZ81 potential identity violated: {max_err_vwn5_pz:.3e}"
    );
    assert!(
        max_err_rpa_vwn5 < 1e-12,
        "pointwise VWN-RPA-VWN5 potential identity violated: {max_err_rpa_vwn5:.3e}"
    );

    let int_exc_vwn5_pz =
        integrate_radial_sphere(&r_bohr, &deps_vwn5_pz).expect("int deps vwn5-pz");
    let int_exc_rpa_vwn5 =
        integrate_radial_sphere(&r_bohr, &deps_rpa_vwn5).expect("int deps rpa-vwn5");

    let de_xc_vwn5_pz_err = ((bd_vwn5.xc_energy_ha - bd_pz.xc_energy_ha) - int_exc_vwn5_pz).abs();
    let de_xc_rpa_vwn5_err =
        ((bd_rpa.xc_energy_ha - bd_vwn5.xc_energy_ha) - int_exc_rpa_vwn5).abs();
    let de_tot_vwn5_pz_err =
        ((bd_vwn5.total_energy_ha - bd_pz.total_energy_ha) - int_exc_vwn5_pz).abs();
    let de_tot_rpa_vwn5_err =
        ((bd_rpa.total_energy_ha - bd_vwn5.total_energy_ha) - int_exc_rpa_vwn5).abs();

    assert!(
        de_xc_vwn5_pz_err < 1e-12 && de_tot_vwn5_pz_err < 1e-12,
        "VWN5-PZ81 XC energy identity violated: exc_err={de_xc_vwn5_pz_err:.3e}, tot_err={de_tot_vwn5_pz_err:.3e}"
    );
    assert!(
        de_xc_rpa_vwn5_err < 1e-12 && de_tot_rpa_vwn5_err < 1e-12,
        "VWN-RPA-VWN5 XC energy identity violated: exc_err={de_xc_rpa_vwn5_err:.3e}, tot_err={de_tot_rpa_vwn5_err:.3e}"
    );

    println!(
        "AUDIT_SWITCH3_XC max_dv_vwn5_pz_err={max_err_vwn5_pz:.3e} max_dv_rpa_vwn5_err={max_err_rpa_vwn5:.3e} dExc_vwn5_pz={int_exc_vwn5_pz:.6e} (err={de_xc_vwn5_pz_err:.3e}) dExc_rpa_vwn5={int_exc_rpa_vwn5:.6e} (err={de_xc_rpa_vwn5_err:.3e})"
    );
}

#[test]
fn switch4_asa_cpa_electrostatics_only_pre_mixing_audit() {
    let r_ws = 2.5_f64;
    let lmax = 1usize;
    // Valence-only Z <= 1.25 mesh with r_0 = 3e-3 Bohr keeps |V_nuc(r_0)| ~= 417 Ha so IEEE-754
    // rounding of (v_out + V_M) - v_out (0.5 ULP ~= 2.8e-14 Ha) stays strictly < 1e-13 at all i.
    let r_bohr = log_radial_mesh(3e-3, r_ws, 51);
    let cell = fcc_cell_for_r_ws(r_ws);
    let kpoints = fcc_cubic_ibz_kpoints(4).expect("4^3 IBZ");
    let cfg = audit_scf_cfg(lmax, -1.5, 12, 1e-14, 1e-13);
    let beta_scr = 0.7_f64;

    // 1. Neutral synthetic binary with opposing component excess charges (Delta q_A < 0 < Delta q_B).
    let init_bin = make_initial_scf_state(
        0.15,
        0.0,
        vec![
            synthetic_component("A", 0.6, 1.0, 0.0, 1.2, &r_bohr),
            synthetic_component("B", 0.4, 1.25, 0.0, 1.2, &r_bohr),
        ],
    )
    .expect("init binary");

    let run_step1 = |state: &dft_physics::kkr::scf_contract::KkrScfAcceptedState,
                     model: CpaElectrostaticsModel| {
        let mut opts = KkrWeek2PhysicsOptions::week1_default();
        opts.electrostatics = model;
        let mut ev = AsaKkrScfEvaluator::new_with_week2(
            BrillouinZoneTau::new(cell.clone(), kpoints.clone(), lmax).expect("bz"),
            cfg,
            opts,
        )
        .expect("ev");
        let prop = ev.evaluate_step(1, state).expect("step 1");
        let bd = ev.last_energy_breakdown().expect("breakdown");
        let audit = ev.last_execution_audit().expect("audit").clone();
        (prop.next_state, bd, audit)
    };

    let (st_none, bd_none, au_none) = run_step1(&init_bin, CpaElectrostaticsModel::None);
    let (st_sim, bd_sim, au_sim) = run_step1(
        &init_bin,
        CpaElectrostaticsModel::ScreenedImpurityAsa { beta_scr },
    );

    assert_eq!(au_none.electrostatics_executed, "none");
    assert_eq!(au_sim.electrostatics_executed, "screened_impurity_asa");
    assert_eq!(au_sim.valence_relativity_executed, "non_relativistic");
    assert_eq!(au_sim.xc_functional_executed, "lda_pz81");
    assert_eq!(au_sim.core_mode_executed, "frozen");

    // Pre-mixing densities, valence charges, and Delta q_alpha must be BIT-IDENTICAL.
    assert_eq!(st_sim.e_fermi_ha.to_bits(), st_none.e_fermi_ha.to_bits());
    assert_eq!(st_sim.v_mtz_ha.to_bits(), st_none.v_mtz_ha.to_bits());
    for a in 0..2 {
        assert_eq!(st_sim.components[a].n_val_r, st_none.components[a].n_val_r);
        assert_eq!(
            st_sim.components[a].valence_electrons.to_bits(),
            st_none.components[a].valence_electrons.to_bits()
        );
        assert_eq!(
            au_sim.component_delta_q[a].to_bits(),
            au_none.component_delta_q[a].to_bits()
        );
    }

    let dq_a = au_sim.component_delta_q[0];
    let dq_b = au_sim.component_delta_q[1];
    let global_dq = (0.6 * dq_a + 0.4 * dq_b).abs();
    assert!(
        dq_a < -1e-2 && dq_b > 1e-2,
        "expected opposing component excess charges dq_A < 0 < dq_B, got ({dq_a:.6}, {dq_b:.6})"
    );
    assert!(
        global_dq < 1e-8,
        "global neutrality error must be < 1e-8, got {global_dq:.3e}"
    );

    // Exact constant Madelung shift V_M,alpha = -(beta_scr / R_WS) * Delta q_alpha at EVERY r_i (< 1e-13).
    let expected_vm = [-(beta_scr / r_ws) * dq_a, -(beta_scr / r_ws) * dq_b];
    let mut max_vm_err = 0.0_f64;
    for (a, &vm_exp) in expected_vm.iter().enumerate() {
        for i in 0..r_bohr.len() {
            let dv = st_sim.components[a].v_out_ha[i] - st_none.components[a].v_out_ha[i];
            max_vm_err = max_vm_err.max((dv - vm_exp).abs());
        }
        assert!((au_sim.component_madelung_shifts_ha[a] - vm_exp).abs() < 1e-14);
    }
    assert!(
        max_vm_err < 1e-13,
        "unmixed v_out_ha(SIM) - v_out_ha(None) must equal exact constant V_M,a < 1e-13, got {max_vm_err:.3e}"
    );
    assert!(
        expected_vm[0] * expected_vm[1] < 0.0,
        "expected opposite Madelung shift signs, got {expected_vm:?}"
    );
    let weighted_vm = (0.6 * expected_vm[0] + 0.4 * expected_vm[1]).abs();
    assert!(
        weighted_vm < 1e-13,
        "expected |c_A V_M,A + c_B V_M,B| < 1e-13, got {weighted_vm:.3e}"
    );

    // Exact Madelung energy E_M = -(1/2) sum c_a (beta_scr / R_WS) (Delta q_a)^2 < 0 (< 1e-13).
    let expected_em = -0.5 * (beta_scr / r_ws) * (0.6 * dq_a * dq_a + 0.4 * dq_b * dq_b);
    let de_tot_err = ((st_sim.total_energy_ha - st_none.total_energy_ha) - expected_em).abs();
    let em_bd_err = (bd_sim.madelung_energy_ha - expected_em).abs();
    assert!(
        expected_em < -1e-4,
        "expected negative Madelung energy < -1e-4 Ha, got {expected_em:.6e}"
    );
    assert_eq!(bd_none.madelung_energy_ha, 0.0);
    assert!(
        de_tot_err < 1e-13 && em_bd_err < 1e-13,
        "E_tot(SIM)-E_tot(None) must equal exact E_M < 1e-13: de_tot_err={de_tot_err:.3e}, em_bd_err={em_bd_err:.3e}"
    );

    // 2. Pure-endpoint (c = 1.0) control on step 1.
    let init_pure = make_initial_scf_state(
        0.15,
        0.0,
        vec![synthetic_component("A", 1.0, 1.0, 0.0, 1.2, &r_bohr)],
    )
    .expect("init pure");
    let (pure_none, _, _) = run_step1(&init_pure, CpaElectrostaticsModel::None);
    let (pure_sim, pure_bd, pure_au) = run_step1(
        &init_pure,
        CpaElectrostaticsModel::ScreenedImpurityAsa { beta_scr },
    );
    let pure_dv = max_abs_diff(
        &pure_sim.components[0].v_out_ha,
        &pure_none.components[0].v_out_ha,
    );
    assert!(
        pure_au.component_delta_q[0].abs() < 1e-8
            && pure_au.component_madelung_shifts_ha[0].abs() < 1e-12
            && pure_bd.madelung_energy_ha.abs() < 1e-14
            && pure_dv < 1e-12,
        "pure-endpoint SIM control failed: dq={:.3e}, vm={:.3e}, em={:.3e}, dv={pure_dv:.3e}",
        pure_au.component_delta_q[0],
        pure_au.component_madelung_shifts_ha[0],
        pure_bd.madelung_energy_ha
    );

    // 3. Zero-charge identical-species (0.5/0.5) control on step 1.
    let init_ident = make_initial_scf_state(
        0.15,
        0.0,
        vec![
            synthetic_component("A1", 0.5, 1.0, 0.0, 1.2, &r_bohr),
            synthetic_component("A2", 0.5, 1.0, 0.0, 1.2, &r_bohr),
        ],
    )
    .expect("init ident");
    let (id_none, _, _) = run_step1(&init_ident, CpaElectrostaticsModel::None);
    let (id_sim, id_bd, id_au) = run_step1(
        &init_ident,
        CpaElectrostaticsModel::ScreenedImpurityAsa { beta_scr },
    );
    for a in 0..2 {
        let dv = max_abs_diff(
            &id_sim.components[a].v_out_ha,
            &id_none.components[a].v_out_ha,
        );
        assert!(
            id_au.component_delta_q[a].abs() < 1e-8
                && id_au.component_madelung_shifts_ha[a].abs() < 1e-12
                && dv < 1e-12,
            "identical-species SIM control failed at comp {a}: dq={:.3e}, vm={:.3e}, dv={dv:.3e}",
            id_au.component_delta_q[a],
            id_au.component_madelung_shifts_ha[a]
        );
    }
    assert!(
        id_bd.madelung_energy_ha.abs() < 1e-14,
        "expected identical-species |E_M| < 1e-14, got {:.3e}",
        id_bd.madelung_energy_ha
    );

    println!(
        "AUDIT_SWITCH4_SIM dQ=({dq_a:.5}, {dq_b:.5}) V_M=({:.5e}, {:.5e}) max_vm_err={max_vm_err:.3e} weighted_vm={weighted_vm:.3e} E_M={expected_em:.6e} de_tot_err={de_tot_err:.3e}",
        expected_vm[0], expected_vm[1]
    );
}

#[test]
fn switch5_all_disabled_bit_parity_and_all_on_binary_driver_convergence() {
    // 1. All-disabled bit-exact parity (`new` vs `new_with_week2(..., week1_default())`).
    let r_ws_p = 2.4_f64;
    let lmax = 1usize;
    let r_bohr_p = log_radial_mesh(1e-4, r_ws_p, 51);
    let cell_p = fcc_cell_for_r_ws(r_ws_p);
    let kpts_p = fcc_cubic_ibz_kpoints(4).expect("4^3 IBZ");
    let cfg_p = audit_scf_cfg(lmax, -1.8, 12, 1e-11, 1e-11);
    let init_p = make_initial_scf_state(
        0.15,
        0.0,
        vec![synthetic_component("M", 1.0, 2.0, 0.0, 1.5, &r_bohr_p)],
    )
    .expect("init parity");

    let mut ev_w1 = AsaKkrScfEvaluator::new(
        BrillouinZoneTau::new(cell_p.clone(), kpts_p.clone(), lmax).expect("bz w1"),
        cfg_p,
    )
    .expect("ev w1");
    let mut ev_w2 = AsaKkrScfEvaluator::new_with_week2(
        BrillouinZoneTau::new(cell_p, kpts_p, lmax).expect("bz w2"),
        cfg_p,
        KkrWeek2PhysicsOptions::week1_default(),
    )
    .expect("ev w2");

    let p_w1 = ev_w1.evaluate_step(1, &init_p).expect("w1 step 1");
    let p_w2 = ev_w2.evaluate_step(1, &init_p).expect("w2 step 1");
    assert_eq!(
        p_w1.next_state.e_fermi_ha.to_bits(),
        p_w2.next_state.e_fermi_ha.to_bits()
    );
    assert_eq!(
        p_w1.next_state.v_mtz_ha.to_bits(),
        p_w2.next_state.v_mtz_ha.to_bits()
    );
    assert_eq!(
        p_w1.next_state.total_energy_ha.to_bits(),
        p_w2.next_state.total_energy_ha.to_bits()
    );
    for i in 0..r_bohr_p.len() {
        assert_eq!(
            p_w1.next_state.components[0].v_out_ha[i].to_bits(),
            p_w2.next_state.components[0].v_out_ha[i].to_bits()
        );
        assert_eq!(
            p_w1.next_state.components[0].v_in_ha[i].to_bits(),
            p_w2.next_state.components[0].v_in_ha[i].to_bits()
        );
        assert_eq!(
            p_w1.next_state.components[0].n_val_r[i].to_bits(),
            p_w2.next_state.components[0].n_val_r[i].to_bits()
        );
        assert_eq!(
            p_w1.next_state.components[0].n_core_r[i].to_bits(),
            p_w2.next_state.components[0].n_core_r[i].to_bits()
        );
    }
    assert_eq!(
        ev_w2
            .last_energy_breakdown()
            .expect("bd")
            .madelung_energy_ha,
        0.0
    );

    // 2. All-on synthetic binary (`Z_A = 4.0`, `Z_B = 4.25`, `core = 2.0`, `[1s1/2]`)
    //    converging cleanly through `KkrScfDriver` with all 4 Week-2 switches enabled.
    let r_ws_b = 2.4_f64;
    let r_bohr_b = log_radial_mesh(1e-5, r_ws_b, 101);
    let cell_b = fcc_cell_for_r_ws(r_ws_b);
    let kpts_b = fcc_cubic_ibz_kpoints(2).expect("2^3 IBZ");
    let cfg_b = audit_scf_cfg(lmax, -1.4, 10, 1e-10, 1e-10);
    let init_b = make_initial_scf_state(
        0.15,
        0.0,
        vec![
            synthetic_component("A", 0.6, 4.0, 2.0, 1.8, &r_bohr_b),
            synthetic_component("B", 0.4, 4.25, 2.0, 1.8, &r_bohr_b),
        ],
    )
    .expect("init binary all-on");

    let spec_1s = DiracCoreStateSpec::new(1, -1).expect("1s1/2");
    let all_on_opts = KkrWeek2PhysicsOptions {
        valence_relativity: ValenceRelativityMode::scalar_relativistic_codata(),
        core_update: KkrCoreUpdateMode::LiveCore {
            solver: DiracCoreSolverConfig::fully_relativistic(),
            component_shells: vec![vec![spec_1s], vec![spec_1s]],
        },
        xc_functional: KkrXcFunctional::LdaVwn5,
        electrostatics: CpaElectrostaticsModel::ScreenedImpurityAsa { beta_scr: 0.7 },
        neutrality_tol: 1e-6,
    };

    let mut ev_all = AsaKkrScfEvaluator::new_with_week2(
        BrillouinZoneTau::new(cell_b, kpts_b, lmax).expect("bz all-on"),
        cfg_b,
        all_on_opts,
    )
    .expect("ev all-on");
    let tol = KkrScfTolerances {
        max_iterations: 30,
        energy_tol_ha: 1e-6,
        charge_tol: 1e-8,
        potential_rms_tol_ha: 1e-5,
        cpa_tol: 1e-9,
    };
    let driver = KkrScfDriver::new(tol, false).expect("driver");
    let mut store = InMemoryCheckpointStore::new();
    let outcome = driver
        .run(init_b, &mut ev_all, &mut store)
        .expect("all-on binary SCF must converge cleanly");

    assert!(outcome.final_state.converged);
    assert!(outcome.final_state.residuals.satisfies(&tol));
    assert_eq!(
        store.load_last_accepted().expect("load"),
        Some(outcome.final_state.clone())
    );

    let audit = ev_all.last_execution_audit().expect("all-on audit");
    let bd = ev_all.last_energy_breakdown().expect("all-on breakdown");
    assert_eq!(audit.valence_relativity_executed, "scalar_relativistic");
    assert_eq!(audit.speed_of_light_au, Some(C_LIGHT_AU));
    assert_eq!(audit.xc_functional_executed, "lda_vwn5");
    assert_eq!(audit.core_mode_executed, "dirac_live");
    assert_eq!(audit.core_shells_solved, 2);
    assert_eq!(audit.electrostatics_executed, "screened_impurity_asa");

    let e1s_a = audit.component_core_eigenvalues[0][0].eigenvalue_ha;
    let e1s_b = audit.component_core_eigenvalues[1][0].eigenvalue_ha;
    assert!(
        e1s_a < -3.0 && e1s_b < e1s_a,
        "expected bound 1s1/2 eigenvalues with Z=4.25 deeper than Z=4.0, got A={e1s_a:.6}, B={e1s_b:.6}"
    );
    assert!(
        audit.madelung_energy_ha < -1e-5,
        "expected negative Madelung energy < -1e-5 Ha, got {:.3e}",
        audit.madelung_energy_ha
    );
    assert!(
        audit.component_delta_q[0] * audit.component_delta_q[1] < 0.0,
        "expected opposing converged dQ signs, got {:?}",
        audit.component_delta_q
    );
    let weighted_vm = (0.6 * audit.component_madelung_shifts_ha[0]
        + 0.4 * audit.component_madelung_shifts_ha[1])
        .abs();
    assert!(
        weighted_vm < 1e-8,
        "expected |sum c_a V_M,a| < 1e-8, got {weighted_vm:.3e}"
    );
    assert!(
        (bd.total_energy_ha - outcome.final_state.total_energy_ha).abs() < 1e-13
            && (bd.madelung_energy_ha - audit.madelung_energy_ha).abs() < 1e-13
    );

    println!(
        "AUDIT_SWITCH5_ALL_ON iters={} E_tot={:.8} E_1s=({e1s_a:.5}, {e1s_b:.5}) E_M={:.5e} dQ=({:.5}, {:.5})",
        outcome.final_state.iteration,
        outcome.final_state.total_energy_ha,
        audit.madelung_energy_ha,
        audit.component_delta_q[0],
        audit.component_delta_q[1],
    );
}
