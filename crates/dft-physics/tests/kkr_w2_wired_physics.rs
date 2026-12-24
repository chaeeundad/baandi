//! Synthetic & analytic E2E tests for Workstream W2W-1 (Week-2 physics wiring
//! into `AsaKkrScfEvaluator` and `KkrDosCalculator`, Issue #221).
//!
//! Uses ONLY analytic benchmarks and abstract synthetic fixtures (`"M"`, `"A"`,
//! `"B"`). Zero real alloy or Ni90Cr10 runs.

use std::f64::consts::PI;

use dft_geometry::Cell;
use dft_physics::kkr::conventions::{ComplexEnergy, KkrConventions, KkrError, SpinNormalization};
use dft_physics::kkr::cpa::CpaConfig;
use dft_physics::kkr::cpa_electrostatics::CpaElectrostaticsModel;
use dft_physics::kkr::dirac_core::{DiracCoreSolverConfig, DiracCoreStateSpec};
use dft_physics::kkr::scalar_rel::{C_LIGHT_AU, ValenceRelativityMode};
use dft_physics::kkr::scattering::SphericalMuffinTinPotential;
use dft_physics::kkr::scf_contract::{
    KkrContourConfig, KkrScfComponentState, KkrScfError, KkrScfMixing, KkrScfStepEvaluator,
    KkrScfTolerances,
};
use dft_physics::kkr::scf_physics::{
    AsaKkrScfConfig, AsaKkrScfEvaluator, FermiSolveConfig, build_semicircular_contour,
    evaluate_contour_valence_charge_with_relativity, integrate_radial_sphere,
    make_initial_scf_state,
};
use dft_physics::kkr::tau_dos::{BrillouinZoneTau, KkrDosCalculator, fcc_cubic_ibz_kpoints};
use dft_physics::kkr::vwn::{KkrXcFunctional, VwnVariant};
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

fn default_fast_scf_cfg(lmax: usize, e_bot_ha: f64) -> AsaKkrScfConfig {
    AsaKkrScfConfig {
        lmax,
        spin: SpinNormalization::NonmagneticSpinSummed,
        contour: KkrContourConfig {
            e_bot_ha,
            n_points: 12,
            min_imag_ha: 0.01,
        },
        mixing: KkrScfMixing::Anderson {
            beta: 0.35,
            history: 5,
        },
        cpa: CpaConfig {
            max_iterations: 120,
            tolerance: 1e-10,
            mixing_alpha: 0.5,
            check_causality: true,
        },
        fermi_solve: FermiSolveConfig {
            charge_tol: 1e-9,
            ..FermiSolveConfig::default()
        },
    }
}

#[test]
fn week1_default_bit_identity_and_relativistic_dos_parity() {
    let r_ws = 2.5_f64;
    let lmax = 1usize;
    let r_bohr = log_radial_mesh(1e-4, r_ws, 45);
    let cell = fcc_cell_for_r_ws(r_ws);
    let kpoints = fcc_cubic_ibz_kpoints(4).expect("4^3 IBZ");
    let cfg = default_fast_scf_cfg(lmax, -1.5);

    let mut eval_w1 = AsaKkrScfEvaluator::new(
        BrillouinZoneTau::new(cell.clone(), kpoints.clone(), lmax).expect("bz1"),
        cfg,
    )
    .expect("w1 evaluator");
    let mut eval_w2_def = AsaKkrScfEvaluator::new_with_week2(
        BrillouinZoneTau::new(cell.clone(), kpoints.clone(), lmax).expect("bz2"),
        cfg,
        KkrWeek2PhysicsOptions::week1_default(),
    )
    .expect("w2 default evaluator");

    let mut s1 = make_initial_scf_state(
        0.10,
        0.0,
        vec![synthetic_component("M", 1.0, 1.0, 0.0, 1.3, &r_bohr)],
    )
    .expect("init");
    let mut s2 = s1.clone();

    for iter in 1..=2 {
        let p1 = eval_w1.evaluate_step(iter, &s1).expect("w1 step");
        let p2 = eval_w2_def.evaluate_step(iter, &s2).expect("w2 def step");
        assert_eq!(
            p1, p2,
            "Week-1 default must remain bit-for-bit identical at iter {iter}"
        );
        s1 = p1.next_state;
        s2 = p2.next_state;
    }

    let audit = eval_w2_def.last_execution_audit().expect("audit recorded");
    assert_eq!(audit.valence_relativity_executed, "non_relativistic");
    assert_eq!(audit.speed_of_light_au, None);
    assert_eq!(audit.xc_functional_executed, "lda_pz81");
    assert_eq!(audit.vwn_variant_executed, None);
    assert_eq!(audit.core_mode_executed, "frozen");
    assert_eq!(audit.core_shells_solved, 0);
    assert_eq!(audit.electrostatics_executed, "none");
    assert_eq!(audit.madelung_energy_ha, 0.0);

    // Fixed-potential ASA DOS: NonRelativistic must be bit-identical to dos_asa_grid_muffin_tin,
    // while ScalarRelativistic converges smoothly as c -> 1000 * C_LIGHT_AU.
    let conv =
        KkrConventions::new(lmax, 0.0, SpinNormalization::NonmagneticSpinSummed).expect("conv");
    let calc = KkrDosCalculator::new(
        conv,
        BrillouinZoneTau::new(cell, kpoints, lmax).expect("dos bz"),
    )
    .expect("dos calc");
    let pot = SphericalMuffinTinPotential::new(
        r_bohr.clone(),
        screened_coulomb_vec(&r_bohr, 1.0, 1.3),
        lmax,
    )
    .expect("pot");
    let energies = [0.05, 0.15, 0.30];
    let eta = 0.02;

    let dos_base = calc
        .dos_asa_grid_muffin_tin(&pot, &energies, eta)
        .expect("base dos");
    let dos_nr = calc
        .dos_asa_grid_relativistic(
            &pot,
            1.0,
            ValenceRelativityMode::NonRelativistic,
            &energies,
            eta,
        )
        .expect("nr dos");
    assert_eq!(
        dos_base, dos_nr,
        "NR dos_asa_grid_relativistic must be bit-identical"
    );

    let dos_sr_strong = calc
        .dos_asa_grid_relativistic(
            &pot,
            1.0,
            ValenceRelativityMode::ScalarRelativistic {
                speed_of_light_au: 10.0,
            },
            &energies,
            eta,
        )
        .expect("sr strong dos");
    let dos_sr_large_c = calc
        .dos_asa_grid_relativistic(
            &pot,
            1.0,
            ValenceRelativityMode::ScalarRelativistic {
                speed_of_light_au: 1000.0 * C_LIGHT_AU,
            },
            &energies,
            eta,
        )
        .expect("sr large c dos");

    let diff_strong: f64 = dos_sr_strong
        .iter()
        .zip(dos_base.iter())
        .map(|(a, b)| (a.total_dos_per_ha - b.total_dos_per_ha).abs())
        .fold(0.0_f64, f64::max);
    let diff_large_c: f64 = dos_sr_large_c
        .iter()
        .zip(dos_base.iter())
        .map(|(a, b)| (a.total_dos_per_ha - b.total_dos_per_ha).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        diff_strong > 1e-2,
        "expected measurable strong-SR DOS shift at c=10, got {diff_strong:.3e}"
    );
    assert!(
        diff_large_c < 1e-5,
        "expected c=1000*c_0 DOS to approach NR, got {diff_large_c:.3e}"
    );
}

#[test]
fn pure_metal_scalar_relativistic_scf_and_free_electron_residue() {
    let r_ws = 2.4_f64;
    let lmax = 1usize;
    let r_bohr = log_radial_mesh(1e-4, r_ws, 51);
    let cell = fcc_cell_for_r_ws(r_ws);
    let kpoints = fcc_cubic_ibz_kpoints(4).expect("4^3 IBZ");
    let cfg = default_fast_scf_cfg(lmax, -1.8);
    let tol = KkrScfTolerances {
        max_iterations: 25,
        energy_tol_ha: 1e-6,
        charge_tol: 1e-8,
        potential_rms_tol_ha: 1e-5,
        cpa_tol: 1e-10,
    };
    let init = make_initial_scf_state(
        0.15,
        0.0,
        vec![synthetic_component("M", 1.0, 2.0, 0.0, 1.5, &r_bohr)],
    )
    .expect("init");

    let run_mode = |mode: ValenceRelativityMode| {
        let mut opts = KkrWeek2PhysicsOptions::week1_default();
        opts.valence_relativity = mode;
        let mut ev = AsaKkrScfEvaluator::new_with_week2(
            BrillouinZoneTau::new(cell.clone(), kpoints.clone(), lmax).expect("bz"),
            cfg,
            opts,
        )
        .expect("ev");
        let mut st = init.clone();
        let mut conv_iter = None;
        for iter in 1..=tol.max_iterations {
            let prop = ev.evaluate_step(iter, &st).expect("step");
            st = prop.next_state;
            if st.residuals.satisfies(&tol) {
                conv_iter = Some(iter);
                break;
            }
        }
        assert!(conv_iter.is_some(), "mode {mode:?} did not converge");
        let audit = ev.last_execution_audit().expect("audit").clone();
        (st, audit)
    };

    let (st_nr, _) = run_mode(ValenceRelativityMode::NonRelativistic);
    let (st_c10, audit_c10) = run_mode(ValenceRelativityMode::ScalarRelativistic {
        speed_of_light_au: 10.0,
    });
    let (st_codata, audit_codata) = run_mode(ValenceRelativityMode::scalar_relativistic_codata());

    // Non-relativistic limit c = 1000 * c_0 evaluated directly at the converged NR fixed point
    // (avoids 25x outer iterations of 14-decade ultra-large-c RK4 bridging while testing exact
    // fixed-point energy and Fermi-level agreement).
    let mut opts_1000c = KkrWeek2PhysicsOptions::week1_default();
    opts_1000c.valence_relativity = ValenceRelativityMode::ScalarRelativistic {
        speed_of_light_au: 1000.0 * C_LIGHT_AU,
    };
    let mut ev_1000c = AsaKkrScfEvaluator::new_with_week2(
        BrillouinZoneTau::new(cell.clone(), kpoints.clone(), lmax).expect("bz 1000c"),
        cfg,
        opts_1000c,
    )
    .expect("ev 1000c");
    let mut ev_nr_chk = AsaKkrScfEvaluator::new_with_week2(
        BrillouinZoneTau::new(cell, kpoints, lmax).expect("bz nr chk"),
        cfg,
        KkrWeek2PhysicsOptions::week1_default(),
    )
    .expect("ev nr chk");
    let step_nr = ev_nr_chk.evaluate_step(1, &st_nr).expect("nr chk step");
    let step_1000c = ev_1000c.evaluate_step(1, &st_nr).expect("1000c chk step");

    assert_eq!(audit_c10.valence_relativity_executed, "scalar_relativistic");
    assert_eq!(audit_c10.speed_of_light_au, Some(10.0));
    assert_eq!(
        audit_codata.valence_relativity_executed,
        "scalar_relativistic"
    );
    assert_eq!(audit_codata.speed_of_light_au, Some(C_LIGHT_AU));

    let de_c10 = (st_c10.total_energy_ha - st_nr.total_energy_ha).abs();
    let de_codata = (st_codata.total_energy_ha - st_nr.total_energy_ha).abs();
    let de_1000c =
        (step_1000c.next_state.total_energy_ha - step_nr.next_state.total_energy_ha).abs();
    let def_1000c = (step_1000c.next_state.e_fermi_ha - step_nr.next_state.e_fermi_ha).abs();
    assert!(
        de_c10 > 1e-3,
        "expected strong relativistic SCF energy shift at c=10, got {de_c10:.3e}"
    );
    assert!(
        de_codata > 1e-6 && de_codata < de_c10,
        "expected CODATA SR shift between 1e-6 and c=10 shift, got {de_codata:.3e}"
    );
    assert!(
        de_1000c < 1e-6 && def_1000c < 1e-6 && de_1000c < de_codata * 0.05,
        "expected c=1000*c_0 SCF to approach NR, got de_1000c={de_1000c:.3e}, def_1000c={def_1000c:.3e}, de_codata={de_codata:.3e}"
    );
    println!(
        "SR_SCF_CONVERGED E_NR={:.8} E_c10={:.8} E_CODATA={:.8} dE_1000c={de_1000c:.3e}",
        st_nr.total_energy_ha, st_c10.total_energy_ha, st_codata.total_energy_ha,
    );

    // Exact V = 0 scalar-relativistic free-electron contour residue check at strong c = 15.0:
    // proves M_0(z) propagator factor + z_eff = z * M_0(z) give exact 15/32 = 0.46875 electrons!
    let r_fe = 2.0_f64;
    let lmax_fe = 3usize;
    let bz_fe = BrillouinZoneTau::new(
        fcc_cell_for_r_ws(r_fe),
        fcc_cubic_ibz_kpoints(4).expect("4^3 fe"),
        lmax_fe,
    )
    .expect("bz fe");
    let conv_fe =
        KkrConventions::new(lmax_fe, 0.0, SpinNormalization::NonmagneticSpinSummed).expect("conv");
    let empty_pot = SphericalMuffinTinPotential::empty(r_fe, 61, lmax_fe).expect("empty");
    let contour = build_semicircular_contour(
        KkrContourConfig {
            e_bot_ha: -0.10,
            n_points: 20,
            min_imag_ha: 1e-4,
        },
        0.25,
    )
    .expect("contour");
    let fe_eval = evaluate_contour_valence_charge_with_relativity(
        conv_fe,
        &bz_fe,
        &[empty_pot],
        &[0.0],
        &["FE".to_string()],
        &[1.0],
        &contour,
        &CpaConfig::default(),
        ValenceRelativityMode::ScalarRelativistic {
            speed_of_light_au: 15.0,
        },
        1,
    )
    .expect("SR free-electron contour");
    let exact_discrete = 2.0 * (15.0 / 64.0);
    let fe_rel = (fe_eval.total_valence_electrons - exact_discrete).abs() / exact_discrete;
    assert!(
        fe_rel < 5e-4,
        "SR free-electron residue mismatch: got {}, exact {exact_discrete}, rel={fe_rel:.3e}",
        fe_eval.total_valence_electrons
    );
}

#[test]
fn pure_metal_live_dirac_core_scf_converges_and_updates_core_density() {
    // Synthetic Z = 4.0 model atom: 2 deeply bound 1s1/2 core electrons + 2 valence electrons.
    let r_ws = 2.4_f64;
    let lmax = 1usize;
    let r_bohr = log_radial_mesh(1e-5, r_ws, 121);
    let cell = fcc_cell_for_r_ws(r_ws);
    let kpoints = fcc_cubic_ibz_kpoints(4).expect("4^3 IBZ");
    let cfg = default_fast_scf_cfg(lmax, -1.2);

    let tol = KkrScfTolerances {
        max_iterations: 25,
        energy_tol_ha: 1e-6,
        charge_tol: 1e-8,
        potential_rms_tol_ha: 1e-5,
        cpa_tol: 1e-10,
    };

    let spec_1s = DiracCoreStateSpec::new(1, -1).expect("1s1/2");
    let mut w2 = KkrWeek2PhysicsOptions::week1_default();
    w2.core_update = KkrCoreUpdateMode::LiveCore {
        solver: DiracCoreSolverConfig::fully_relativistic(),
        component_shells: vec![vec![spec_1s]],
    };

    let mut ev = AsaKkrScfEvaluator::new_with_week2(
        BrillouinZoneTau::new(cell, kpoints, lmax).expect("bz"),
        cfg,
        w2,
    )
    .expect("live core evaluator");

    // Start with zero initial n_core_r to prove live Dirac core solver genuinely populates it.
    let init = make_initial_scf_state(
        0.15,
        0.0,
        vec![synthetic_component("M4", 1.0, 4.0, 2.0, 1.8, &r_bohr)],
    )
    .expect("init Z=4");
    assert!(init.components[0].n_core_r.iter().all(|&v| v == 0.0));

    let mut st = init;
    let mut converged_iter = None;
    for iter in 1..=tol.max_iterations {
        let prop = ev.evaluate_step(iter, &st).expect("live core scf step");
        st = prop.next_state;
        if st.residuals.satisfies(&tol) {
            converged_iter = Some(iter);
            break;
        }
    }
    let iter_done = converged_iter.unwrap_or_else(|| {
        panic!(
            "Live Dirac core SCF did not converge; last residuals: {:?}",
            st.residuals
        )
    });

    let audit = ev.last_execution_audit().expect("audit");
    assert_eq!(audit.core_mode_executed, "dirac_live");
    assert_eq!(audit.core_shells_solved, 1);
    assert_eq!(audit.component_core_eigenvalues.len(), 1);
    assert_eq!(audit.component_core_eigenvalues[0].len(), 1);
    let eig = audit.component_core_eigenvalues[0][0];
    assert_eq!(eig.n, 1);
    assert_eq!(eig.kappa, -1);
    assert_eq!(eig.degeneracy, 2);
    assert!(
        eig.eigenvalue_ha < -3.0 && eig.eigenvalue_ha.is_finite(),
        "expected bound 1s1/2 core eigenvalue < -3 Ha, got {}",
        eig.eigenvalue_ha
    );

    let core_q = integrate_radial_sphere(&r_bohr, &st.components[0].n_core_r)
        .expect("integrate live n_core_r");
    assert!(
        (core_q - 2.0).abs() < 1e-3,
        "live n_core_r integral mismatch: got {core_q}, expected 2.0"
    );
    assert!(
        st.components[0].n_core_r[0] > 1.0,
        "expected finite positive nuclear core density"
    );
    println!(
        "LIVE_DIRAC_CORE_SCF_CONVERGED iters={iter_done} E_tot={:.8} E_1s={:.6} Q_core={:.6}",
        st.total_energy_ha, eig.eigenvalue_ha, core_q
    );
}

#[test]
fn xc_functional_vwn5_vs_vwn_rpa_vs_pz81_scf_distinction() {
    let r_ws = 2.5_f64;
    let lmax = 1usize;
    let r_bohr = log_radial_mesh(1e-4, r_ws, 45);
    let cell = fcc_cell_for_r_ws(r_ws);
    let kpoints = fcc_cubic_ibz_kpoints(4).expect("4^3 IBZ");
    let cfg = default_fast_scf_cfg(lmax, -1.5);
    let tol = KkrScfTolerances {
        max_iterations: 25,
        energy_tol_ha: 1e-6,
        charge_tol: 1e-8,
        potential_rms_tol_ha: 1e-5,
        cpa_tol: 1e-10,
    };
    let init = make_initial_scf_state(
        0.10,
        0.0,
        vec![synthetic_component("M", 1.0, 1.0, 0.0, 1.4, &r_bohr)],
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
        let mut st = init.clone();
        let mut converged = false;
        for iter in 1..=tol.max_iterations {
            let prop = ev.evaluate_step(iter, &st).expect("step");
            st = prop.next_state;
            if st.residuals.satisfies(&tol) {
                converged = true;
                break;
            }
        }
        assert!(converged, "XC {xc:?} did not converge");
        let audit = ev.last_execution_audit().expect("audit").clone();
        (st.total_energy_ha, audit)
    };

    let (e_pz, a_pz) = run_xc(KkrXcFunctional::LdaPz81);
    let (e_vwn5, a_vwn5) = run_xc(KkrXcFunctional::LdaVwn5);
    let (e_rpa, a_rpa) = run_xc(KkrXcFunctional::LdaVwnRpa);

    assert_eq!(a_pz.xc_functional_executed, "lda_pz81");
    assert_eq!(a_pz.vwn_variant_executed, None);
    assert_eq!(a_vwn5.xc_functional_executed, "lda_vwn5");
    assert_eq!(a_vwn5.vwn_variant_executed, Some(VwnVariant::Vwn5));
    assert_eq!(a_rpa.xc_functional_executed, "lda_vwn_rpa");
    assert_eq!(a_rpa.vwn_variant_executed, Some(VwnVariant::VwnRpa));

    assert!(
        (e_vwn5 - e_rpa).abs() > 1e-3,
        "VWN5 and VWN-RPA must produce distinct SCF energies: {e_vwn5} vs {e_rpa}"
    );
    assert!(
        (e_vwn5 - e_pz).abs() > 1e-4,
        "VWN5 and PZ81 must produce distinct SCF energies: {e_vwn5} vs {e_pz}"
    );
    println!("XC_SCF_DISTINCTION E_PZ81={e_pz:.8} E_VWN5={e_vwn5:.8} E_VWN_RPA={e_rpa:.8}");
}

#[test]
fn abstract_binary_cpa_scf_with_electrostatics_scalar_rel_vwn5_and_limits() {
    let r_ws = 2.5_f64;
    let lmax = 1usize;
    let r_bohr = log_radial_mesh(1e-4, r_ws, 45);
    let cell = fcc_cell_for_r_ws(r_ws);
    let kpoints = fcc_cubic_ibz_kpoints(4).expect("4^3 IBZ");
    let mut cfg = default_fast_scf_cfg(lmax, -1.5);
    // Tighten CPA + Fermi charge neutrality tolerances so |sum c_a V_M,a| = (beta/R_WS)|sum c_a dq_a| < 1e-12
    // holds deterministically rather than relying on Illinois root-finder overshoot past 1e-9.
    cfg.cpa.tolerance = 1e-13;
    cfg.fermi_solve.charge_tol = 1e-12;

    let init_ab = make_initial_scf_state(
        0.15,
        0.0,
        vec![
            synthetic_component("A", 0.6, 1.0, 0.0, 1.1, &r_bohr),
            synthetic_component("B", 0.4, 1.25, 0.0, 1.3, &r_bohr),
        ],
    )
    .expect("init AB");

    let run_ab = |electrostatics: CpaElectrostaticsModel| {
        let mut opts = KkrWeek2PhysicsOptions::week1_default();
        opts.valence_relativity = ValenceRelativityMode::scalar_relativistic_codata();
        opts.xc_functional = KkrXcFunctional::LdaVwn5;
        opts.electrostatics = electrostatics;
        let mut ev = AsaKkrScfEvaluator::new_with_week2(
            BrillouinZoneTau::new(cell.clone(), kpoints.clone(), lmax).expect("bz"),
            cfg,
            opts,
        )
        .expect("ev AB");
        let mut st = init_ab.clone();
        for iter in 1..=4 {
            let prop = ev.evaluate_step(iter, &st).expect("step AB");
            assert!(prop.next_state.residuals.charge_neutrality_err < 1e-8);
            st = prop.next_state;
        }
        (
            st,
            ev.last_energy_breakdown().expect("breakdown"),
            ev.last_execution_audit().expect("audit").clone(),
        )
    };

    let (st_none, _bd_none, audit_none) = run_ab(CpaElectrostaticsModel::None);
    let (st_sim, bd_sim, audit_sim) =
        run_ab(CpaElectrostaticsModel::ScreenedImpurityAsa { beta_scr: 0.7 });

    assert_eq!(audit_none.electrostatics_executed, "none");
    assert_eq!(audit_none.madelung_energy_ha, 0.0);

    assert_eq!(audit_sim.valence_relativity_executed, "scalar_relativistic");
    assert_eq!(audit_sim.xc_functional_executed, "lda_vwn5");
    assert_eq!(audit_sim.vwn_variant_executed, Some(VwnVariant::Vwn5));
    assert_eq!(audit_sim.electrostatics_executed, "screened_impurity_asa");
    assert!(
        audit_sim.madelung_energy_ha < -1e-6,
        "expected stabilizing negative Madelung energy, got {:.6e}",
        audit_sim.madelung_energy_ha
    );
    let mean_shift = 0.6 * audit_sim.component_madelung_shifts_ha[0]
        + 0.4 * audit_sim.component_madelung_shifts_ha[1];
    assert!(
        mean_shift.abs() < 1e-12,
        "expected zero concentration-weighted mean Madelung shift, got {mean_shift:.3e}"
    );
    assert!(
        (st_sim.total_energy_ha - st_none.total_energy_ha).abs() > 1e-6,
        "expected distinct total energy with SIM electrostatics vs None"
    );
    let recomposed = bd_sim.kinetic_valence_ha
        + bd_sim.nuclear_energy_ha
        + bd_sim.hartree_energy_ha
        + bd_sim.xc_energy_ha
        + bd_sim.madelung_energy_ha;
    assert!((recomposed - bd_sim.total_energy_ha).abs() < 1e-14);
    println!(
        "CPA_W2_WIRED E_SIM={:.8} E_NONE={:.8} E_M={:.6e} dQ=({:.4}, {:.4})",
        st_sim.total_energy_ha,
        st_none.total_energy_ha,
        audit_sim.madelung_energy_ha,
        audit_sim.component_delta_q[0],
        audit_sim.component_delta_q[1]
    );

    // Pure-endpoint / identical-species parity with ScreenedImpurityAsa: E_M == 0 and exact parity!
    let mut opts_sim = KkrWeek2PhysicsOptions::week1_default();
    opts_sim.valence_relativity = ValenceRelativityMode::scalar_relativistic_codata();
    opts_sim.xc_functional = KkrXcFunctional::LdaVwn5;
    opts_sim.electrostatics = CpaElectrostaticsModel::ScreenedImpurityAsa { beta_scr: 0.7 };

    let mut ev_pure = AsaKkrScfEvaluator::new_with_week2(
        BrillouinZoneTau::new(cell.clone(), kpoints.clone(), lmax).expect("bz pure"),
        cfg,
        opts_sim.clone(),
    )
    .expect("ev pure");
    let mut ev_ident = AsaKkrScfEvaluator::new_with_week2(
        BrillouinZoneTau::new(cell, kpoints, lmax).expect("bz ident"),
        cfg,
        opts_sim,
    )
    .expect("ev ident");

    let s_pure = make_initial_scf_state(
        0.15,
        0.0,
        vec![synthetic_component("A", 1.0, 1.0, 0.0, 1.2, &r_bohr)],
    )
    .expect("init pure");
    let s_ident = make_initial_scf_state(
        0.15,
        0.0,
        vec![
            synthetic_component("A", 0.5, 1.0, 0.0, 1.2, &r_bohr),
            synthetic_component("B", 0.5, 1.0, 0.0, 1.2, &r_bohr),
        ],
    )
    .expect("init ident");

    let p_pure = ev_pure.evaluate_step(1, &s_pure).expect("pure step");
    let p_ident = ev_ident.evaluate_step(1, &s_ident).expect("ident step");
    let audit_ident = ev_ident.last_execution_audit().expect("audit ident");
    assert!(audit_ident.madelung_energy_ha.abs() < 1e-12);
    assert!((p_pure.next_state.total_energy_ha - p_ident.next_state.total_energy_ha).abs() < 1e-10);
    assert!((p_pure.next_state.e_fermi_ha - p_ident.next_state.e_fermi_ha).abs() < 1e-10);
}

#[test]
fn week2_fail_closed_validation_checks() {
    let r_ws = 2.5_f64;
    let lmax = 1usize;
    let r_bohr = log_radial_mesh(1e-4, r_ws, 45);
    let cell = fcc_cell_for_r_ws(r_ws);
    let kpoints = fcc_cubic_ibz_kpoints(4).expect("4^3 IBZ");
    let cfg = default_fast_scf_cfg(lmax, -1.5);

    // 1. FullyRelativistic valence rejected fail-closed in SCF evaluator and DOS calculator.
    let mut bad_rel = KkrWeek2PhysicsOptions::week1_default();
    bad_rel.valence_relativity = ValenceRelativityMode::FullyRelativistic;
    assert!(matches!(
        AsaKkrScfEvaluator::new_with_week2(
            BrillouinZoneTau::new(cell.clone(), kpoints.clone(), lmax).expect("bz"),
            cfg,
            bad_rel,
        ),
        Err(KkrScfError::Physics(KkrError::InvalidInput(_)))
    ));

    let calc = KkrDosCalculator::new(
        KkrConventions::new(lmax, 0.0, SpinNormalization::NonmagneticSpinSummed).expect("conv"),
        BrillouinZoneTau::new(cell.clone(), kpoints.clone(), lmax).expect("bz dos"),
    )
    .expect("calc");
    let pot = SphericalMuffinTinPotential::empty(r_ws, 21, lmax).expect("empty");
    assert!(matches!(
        calc.dos_asa_relativistic(
            &pot,
            0.0,
            ValenceRelativityMode::FullyRelativistic,
            ComplexEnergy::retarded_ha(0.2, 0.01).expect("z"),
        ),
        Err(KkrError::InvalidInput(_))
    ));

    // 2. Negative or NaN beta_scr rejected fail-closed.
    for bad_beta in [-0.5, f64::NAN] {
        let mut bad_sim = KkrWeek2PhysicsOptions::week1_default();
        bad_sim.electrostatics = CpaElectrostaticsModel::ScreenedImpurityAsa { beta_scr: bad_beta };
        assert!(matches!(
            AsaKkrScfEvaluator::new_with_week2(
                BrillouinZoneTau::new(cell.clone(), kpoints.clone(), lmax).expect("bz"),
                cfg,
                bad_sim,
            ),
            Err(KkrScfError::InvalidConfig(_))
        ));
    }

    // 3. LiveCore shell degeneracy mismatch against core_electrons rejected fail-closed.
    let mut bad_core = KkrWeek2PhysicsOptions::week1_default();
    bad_core.core_update = KkrCoreUpdateMode::LiveCore {
        solver: DiracCoreSolverConfig::fully_relativistic(),
        // 1s1/2 has degeneracy 2, but component declares core_electrons = 4.0.
        component_shells: vec![vec![DiracCoreStateSpec::new(1, -1).expect("1s")]],
    };
    let mut ev_bad_core = AsaKkrScfEvaluator::new_with_week2(
        BrillouinZoneTau::new(cell, kpoints, lmax).expect("bz"),
        cfg,
        bad_core,
    )
    .expect("constructs before state check");
    let mismatched_state = make_initial_scf_state(
        0.15,
        0.0,
        vec![synthetic_component("M6", 1.0, 6.0, 4.0, 1.8, &r_bohr)],
    )
    .expect("init");
    assert!(matches!(
        ev_bad_core.evaluate_step(1, &mismatched_state),
        Err(KkrScfError::InvalidConfig(_))
    ));
}
