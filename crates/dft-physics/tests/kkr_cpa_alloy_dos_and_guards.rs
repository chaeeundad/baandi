//! Wave-1 synthetic unit tests for ASA sphere CPA DOS (NR + SR), dual-start CPA
//! branch-uniqueness guard (`ATA` vs `VCA`), composition `continuation_checkpoint`
//! compatibility validation, and outer-SCF negative-density anomaly guards (Issue #221).

use std::f64::consts::PI;

use dft_geometry::Cell;
use dft_physics::kkr::conventions::{
    ComplexEnergy, KkrConventions, KkrError, SingleSiteScatterer, SiteTMatrix, SpinNormalization,
    TauIntegrator,
};
use dft_physics::kkr::cpa::{
    AsaCpaComponent, CpaComponent, CpaConfig, CpaDualStartConfig, average_t_matrix,
    compute_asa_cpa_dos, compute_asa_cpa_dos_point, solve_cpa, solve_cpa_with_dual_start,
    vca_t_matrix,
};
use dft_physics::kkr::cpa_electrostatics::CpaElectrostaticsModel;
use dft_physics::kkr::scalar_rel::ValenceRelativityMode;
use dft_physics::kkr::scattering::SphericalMuffinTinPotential;
use dft_physics::kkr::scf_contract::{
    CpaContourSummary, KkrContourConfig, KkrScfAcceptedState, KkrScfComponentState, KkrScfError,
    KkrScfMixing, KkrScfResiduals, KkrScfStepEvaluator, KkrScfStepProposal, KkrScfTolerances,
};
use dft_physics::kkr::scf_control::{
    InMemoryCheckpointStore, KkrContinuationMeta, KkrScfDriver, seed_state_from_continuation,
    verify_continuation_compatibility,
};
use dft_physics::kkr::scf_physics::{
    AsaKkrScfConfig, AsaKkrScfEvaluator, FermiSolveConfig, make_initial_scf_state,
};
use dft_physics::kkr::tau_dos::{BrillouinZoneTau, KkrDosCalculator, fcc_cubic_ibz_kpoints};
use dft_physics::kkr::vwn::KkrXcFunctional;
use dft_physics::kkr::w2_contract::{KkrCoreUpdateMode, KkrWeek2PhysicsOptions};
use num_complex::Complex64;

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

#[test]
fn equal_species_binary_alloy_asa_cpa_dos_matches_pure_metal_nr_and_sr() {
    let r_ws = 2.4_f64;
    let lmax = 2usize;
    let r_bohr = log_radial_mesh(1e-5, r_ws, 65);
    let v_ha = screened_coulomb_vec(&r_bohr, 4.0, 1.8);
    let pot = SphericalMuffinTinPotential::new(r_bohr, v_ha, lmax).expect("pot");
    let cell = fcc_cell_for_r_ws(r_ws);
    let kpoints = fcc_cubic_ibz_kpoints(2).expect("2^3 IBZ");
    let bz = BrillouinZoneTau::new(cell.clone(), kpoints.clone(), lmax).expect("bz");

    let v_mtz_ha = -0.125_f64;
    let conv = KkrConventions::new(lmax, v_mtz_ha, SpinNormalization::NonmagneticSpinSummed)
        .expect("conv");
    let calc = KkrDosCalculator::new(
        conv,
        BrillouinZoneTau::new(cell, kpoints, lmax).expect("bz2"),
    )
    .expect("calc");

    let energies_ha = [-0.05, 0.05, 0.25, 0.55];
    let eta_ha = 0.01;
    let cpa_cfg = CpaConfig::default();
    let comps = [
        AsaCpaComponent::new("A", 0.5, 4.0, &pot).expect("A"),
        AsaCpaComponent::new("B", 0.5, 4.0, &pot).expect("B"),
    ];

    for (label, mode) in [
        ("NR", ValenceRelativityMode::NonRelativistic),
        ("SR", ValenceRelativityMode::scalar_relativistic_codata()),
    ] {
        let pure_grid = calc
            .dos_asa_grid_relativistic(&pot, 4.0, mode, &energies_ha, eta_ha)
            .expect("pure ASA DOS");
        let alloy_grid =
            compute_asa_cpa_dos(conv, &bz, &comps, mode, &energies_ha, eta_ha, &cpa_cfg)
                .expect("equal-species ASA CPA DOS");

        assert_eq!(pure_grid.len(), alloy_grid.len());
        for (p, a) in pure_grid.iter().zip(alloy_grid.iter()) {
            assert!(
                (a.energy_abs_ha - (a.energy_ha + v_mtz_ha)).abs() < 1e-15,
                "{label}: energy_abs_ha mismatch"
            );
            assert!(
                (a.total_dos_per_ha - p.total_dos_per_ha).abs() < 1e-11,
                "{label} E={}: total DOS mismatch alloy={} vs pure={}",
                p.energy_ha,
                a.total_dos_per_ha,
                p.total_dos_per_ha
            );
            assert_eq!(a.dos_by_l_per_ha.len(), lmax + 1);
            for l in 0..=lmax {
                assert!(
                    (a.dos_by_l_per_ha[l] - p.dos_l_per_ha[l]).abs() < 1e-11,
                    "{label} E={} l={l}: l-DOS mismatch {} vs {}",
                    p.energy_ha,
                    a.dos_by_l_per_ha[l],
                    p.dos_l_per_ha[l]
                );
            }
            for comp in &a.components {
                assert!(
                    (comp.total_dos_per_ha - p.total_dos_per_ha).abs() < 1e-11,
                    "{label} E={} comp={}: component DOS mismatch",
                    p.energy_ha,
                    comp.label
                );
            }
        }
    }
}

#[test]
fn pure_endpoint_limit_and_exact_sum_rules_nr_and_sr() {
    let r_ws = 2.4_f64;
    let lmax = 1usize;
    let r_bohr = log_radial_mesh(1e-5, r_ws, 65);
    let pot_a = SphericalMuffinTinPotential::new(
        r_bohr.clone(),
        screened_coulomb_vec(&r_bohr, 4.0, 1.8),
        lmax,
    )
    .expect("pot A");
    let pot_b = SphericalMuffinTinPotential::new(
        r_bohr.clone(),
        screened_coulomb_vec(&r_bohr, 4.0, 2.0),
        lmax,
    )
    .expect("pot B");
    let pot_c = SphericalMuffinTinPotential::new(
        r_bohr.clone(),
        screened_coulomb_vec(&r_bohr, 4.0, 1.65),
        lmax,
    )
    .expect("pot C");

    let cell = fcc_cell_for_r_ws(r_ws);
    let kpoints = fcc_cubic_ibz_kpoints(2).expect("2^3 IBZ");
    let bz = BrillouinZoneTau::new(cell.clone(), kpoints.clone(), lmax).expect("bz");
    let conv =
        KkrConventions::new(lmax, 0.0, SpinNormalization::NonmagneticSpinSummed).expect("conv");
    let calc = KkrDosCalculator::new(
        conv,
        BrillouinZoneTau::new(cell, kpoints, lmax).expect("bz2"),
    )
    .expect("calc");
    let cpa_cfg = CpaConfig::default();
    let energies_ha = [0.10, 0.30, 0.55];
    let eta_ha = 0.015;

    for (label, mode) in [
        ("NR", ValenceRelativityMode::NonRelativistic),
        ("SR", ValenceRelativityMode::scalar_relativistic_codata()),
    ] {
        // 1. Pure-endpoint limit c = (0.9999, 0.0001) approaches pure-metal A cleanly.
        let pure_a = calc
            .dos_asa_grid_relativistic(&pot_a, 4.0, mode, &energies_ha, eta_ha)
            .expect("pure A");
        let endpoint_comps = [
            AsaCpaComponent::new("A", 0.9999, 4.0, &pot_a).expect("A"),
            AsaCpaComponent::new("B", 0.0001, 4.0, &pot_b).expect("B"),
        ];
        let endpoint_dos = compute_asa_cpa_dos(
            conv,
            &bz,
            &endpoint_comps,
            mode,
            &energies_ha,
            eta_ha,
            &cpa_cfg,
        )
        .expect("endpoint DOS");
        for (pa, ep) in pure_a.iter().zip(endpoint_dos.iter()) {
            let rel = (ep.total_dos_per_ha - pa.total_dos_per_ha).abs()
                / pa.total_dos_per_ha.abs().max(1e-12);
            assert!(
                rel < 1e-2,
                "{label} E={}: pure-endpoint DOS rel diff {rel:.3e} >= 1e-2 (ep={} vs pure={})",
                pa.energy_ha,
                ep.total_dos_per_ha,
                pa.total_dos_per_ha
            );
        }

        // 2. Binary (0.6/0.4) and Ternary (0.5/0.3/0.2) exact sum rules.
        let ternary_comps = [
            AsaCpaComponent::new("A", 0.5, 4.0, &pot_a).expect("A"),
            AsaCpaComponent::new("B", 0.3, 4.0, &pot_b).expect("B"),
            AsaCpaComponent::new("C", 0.2, 4.0, &pot_c).expect("C"),
        ];
        let ternary_dos = compute_asa_cpa_dos(
            conv,
            &bz,
            &ternary_comps,
            mode,
            &energies_ha,
            eta_ha,
            &cpa_cfg,
        )
        .expect("ternary ASA CPA DOS");
        for pt in &ternary_dos {
            assert_eq!(pt.components.len(), 3);
            let weighted_total: f64 = pt
                .components
                .iter()
                .map(|c| c.concentration * c.total_dos_per_ha)
                .sum();
            assert!(
                (pt.total_dos_per_ha - weighted_total).abs() < 1e-13,
                "{label}: total != sum c_a * comp_a"
            );
            let sum_by_l: f64 = pt.dos_by_l_per_ha.iter().sum();
            assert!(
                (pt.total_dos_per_ha - sum_by_l).abs() < 1e-13,
                "{label}: total != sum_l dos_by_l"
            );
            for comp in &pt.components {
                let comp_sum_l: f64 = comp.dos_by_l_per_ha.iter().sum();
                assert!(
                    (comp.total_dos_per_ha - comp_sum_l).abs() < 1e-13,
                    "{label} comp {}: total != sum_l dos_by_l",
                    comp.label
                );
            }
            for l in 0..=lmax {
                let weighted_l: f64 = pt
                    .components
                    .iter()
                    .map(|c| c.concentration * c.dos_by_l_per_ha[l])
                    .sum();
                assert!(
                    (pt.dos_by_l_per_ha[l] - weighted_l).abs() < 1e-13,
                    "{label} l={l}: dos_by_l != sum c_a * comp_a.dos_by_l"
                );
            }
        }
    }
}

/// Synthetic `lmax = 0` (`1x1`) two-basin `TauIntegrator` whose exact CPA fixed point
/// belongs to one of two distinct causal basins depending on whether `t_eff` starts near
/// `t_ATA` or `t_VCA`.
struct TwoBranchSyntheticTau {
    delta_ata: Complex64,
    delta_vca: Complex64,
    t_ata: Complex64,
    t_vca: Complex64,
}

impl TauIntegrator for TwoBranchSyntheticTau {
    fn lmax(&self) -> usize {
        0
    }

    fn integrate_tau(
        &self,
        _z: ComplexEnergy,
        t_eff: &SiteTMatrix,
    ) -> Result<Vec<Complex64>, KkrError> {
        let t = t_eff.data[0];
        let delta = if (t - self.t_ata).norm() <= (t - self.t_vca).norm() {
            self.delta_ata
        } else {
            self.delta_vca
        };
        let tau = Complex64::new(1.0, 0.0) / (Complex64::new(1.0, 0.0) / t - delta);
        Ok(vec![tau])
    }
}

#[test]
fn dual_start_ata_vs_vca_guard_passes_unique_and_rejects_two_branch_fixture() {
    // (a) Well-behaved synthetic binary alloy: dual-start passes and matches ATA bit-for-bit.
    let r_ws = 2.4_f64;
    let lmax = 1usize;
    let r_bohr = log_radial_mesh(1e-5, r_ws, 65);
    let v_a = screened_coulomb_vec(&r_bohr, 4.0, 1.8);
    let v_b = screened_coulomb_vec(&r_bohr, 4.0, 1.95);
    let pot_a = SphericalMuffinTinPotential::new(r_bohr.clone(), v_a.clone(), lmax).expect("A");
    let pot_b = SphericalMuffinTinPotential::new(r_bohr.clone(), v_b.clone(), lmax).expect("B");
    let cell = fcc_cell_for_r_ws(r_ws);
    let kpoints = fcc_cubic_ibz_kpoints(2).expect("2^3 IBZ");
    let bz = BrillouinZoneTau::new(cell.clone(), kpoints.clone(), lmax).expect("bz");

    let z = ComplexEnergy::retarded_ha(0.25, 0.015).expect("z");
    let comps = [
        CpaComponent::new("A", 0.6, pot_a.t_matrix(z).expect("tA")).expect("cA"),
        CpaComponent::new("B", 0.4, pot_b.t_matrix(z).expect("tB")).expect("cB"),
    ];
    let cfg = CpaConfig::default();
    let sol_ata = solve_cpa(z, &comps, &bz, &cfg).expect("ATA solve");
    let sol_dual = solve_cpa_with_dual_start(z, &comps, &bz, &cfg, CpaDualStartConfig::enabled())
        .expect("dual-start solve on unique alloy");
    assert_eq!(sol_ata.t_eff.data, sol_dual.t_eff.data);
    assert_eq!(sol_ata.tau_eff, sol_dual.tau_eff);

    // Also verify AsaKkrScfEvaluator::with_cpa_dual_start_check(true) runs cleanly on binary SCF.
    let vol_ws = (4.0 * PI / 3.0) * r_ws.powi(3);
    let make_comp = |label: &str, c: f64, v: Vec<f64>| KkrScfComponentState {
        label: label.to_string(),
        concentration: c,
        atomic_number_z: 4.0,
        core_electrons: 2.0,
        r_bohr: r_bohr.clone(),
        v_in_ha: v.clone(),
        v_out_ha: v,
        n_val_r: vec![2.0 / vol_ws; r_bohr.len()],
        n_core_r: vec![0.0; r_bohr.len()],
        valence_electrons: 2.0,
    };
    let init = make_initial_scf_state(
        0.15,
        0.0,
        vec![make_comp("A", 0.6, v_a), make_comp("B", 0.4, v_b)],
    )
    .expect("init");
    let scf_cfg = AsaKkrScfConfig {
        lmax,
        spin: SpinNormalization::NonmagneticSpinSummed,
        contour: KkrContourConfig {
            e_bot_ha: -1.2,
            n_points: 8,
            min_imag_ha: 0.01,
        },
        mixing: KkrScfMixing::Linear { beta: 0.2 },
        cpa: CpaConfig::default(),
        fermi_solve: FermiSolveConfig {
            charge_tol: 1e-6,
            ..FermiSolveConfig::default()
        },
    };
    let mut ev_dual = AsaKkrScfEvaluator::new(
        BrillouinZoneTau::new(cell, kpoints, lmax).expect("bz2"),
        scf_cfg,
    )
    .expect("ev")
    .with_cpa_dual_start_check(true);
    assert!(ev_dual.cpa_dual_start_check());
    let prop = ev_dual
        .evaluate_step(1, &init)
        .expect("dual-start binary SCF step");
    assert!(prop.next_state.total_energy_ha.is_finite());

    // (b) Synthetic two-branch fixture: ATA and VCA converge to two distinct causal fixed points,
    //     and solve_cpa_with_dual_start MUST fail closed with KkrError::CpaNonUniqueSolution.
    let t_a = SiteTMatrix::from_spherical_l(&[Complex64::new(0.2, -0.15)]).expect("tA");
    let t_b = SiteTMatrix::from_spherical_l(&[Complex64::new(2.0, -0.25)]).expect("tB");
    let two_branch_comps = [
        CpaComponent::new("A", 0.5, t_a).expect("cA"),
        CpaComponent::new("B", 0.5, t_b).expect("cB"),
    ];
    let t_ata = average_t_matrix(&two_branch_comps).expect("ATA").data[0];
    let t_vca = vca_t_matrix(&two_branch_comps).expect("VCA").data[0];
    assert!((t_ata - t_vca).norm() > 0.5);

    let mock = TwoBranchSyntheticTau {
        delta_ata: Complex64::new(0.05, -0.05),
        delta_vca: Complex64::new(-10.0, -1.0),
        t_ata,
        t_vca,
    };
    let err = solve_cpa_with_dual_start(
        z,
        &two_branch_comps,
        &mock,
        &CpaConfig::default(),
        CpaDualStartConfig::enabled(),
    )
    .expect_err("distinct ATA vs VCA fixed points must fail closed");
    match err {
        KkrError::CpaNonUniqueSolution {
            t_diff_inf,
            tau_diff_inf,
            tolerance,
        } => {
            assert!(
                t_diff_inf > tolerance,
                "t_diff_inf={t_diff_inf} <= {tolerance}"
            );
            assert!(
                tau_diff_inf > tolerance,
                "tau_diff_inf={tau_diff_inf} <= {tolerance}"
            );
        }
        other => panic!("expected KkrError::CpaNonUniqueSolution, got {other:?}"),
    }
}

fn make_converged_binary_state(c_a: f64, c_b: f64, r_bohr: &[f64]) -> KkrScfAcceptedState {
    let make_comp = |label: &str, c: f64, v_scale: f64| KkrScfComponentState {
        label: label.to_string(),
        concentration: c,
        atomic_number_z: 4.0,
        core_electrons: 2.0,
        r_bohr: r_bohr.to_vec(),
        v_in_ha: screened_coulomb_vec(r_bohr, 4.0, v_scale),
        v_out_ha: screened_coulomb_vec(r_bohr, 4.0, v_scale),
        n_val_r: vec![0.05; r_bohr.len()],
        n_core_r: vec![0.02; r_bohr.len()],
        valence_electrons: 2.0,
    };
    KkrScfAcceptedState {
        schema_version: dft_physics::kkr::scf_contract::KKR_SCF_STATE_SCHEMA_VERSION,
        iteration: 7,
        e_fermi_ha: 0.22,
        v_mtz_ha: -0.15,
        total_energy_ha: -12.345,
        residuals: KkrScfResiduals {
            energy_diff_ha: Some(1e-9),
            charge_neutrality_err: 1e-10,
            density_rms: 1e-9,
            potential_rms_ha: 1e-9,
            max_cpa_t_residual: 1e-12,
            max_cpa_tau_residual: 1e-12,
        },
        components: vec![make_comp("A", c_a, 1.8), make_comp("B", c_b, 1.95)],
        converged: true,
        lmax: Some(2),
        k_mesh: Some([4, 4, 4]),
    }
}

struct MockConvergingEvaluator;

impl KkrScfStepEvaluator for MockConvergingEvaluator {
    fn evaluate_step(
        &mut self,
        iteration: usize,
        current: &KkrScfAcceptedState,
    ) -> Result<KkrScfStepProposal, KkrScfError> {
        let mut next = current.clone();
        next.iteration = iteration;
        next.total_energy_ha = -12.4;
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
fn continuation_compatibility_accepts_neighboring_composition_and_keeps_resume_strict() {
    let r_bohr = log_radial_mesh(1e-5, 2.4, 33);
    let ckpt_state = make_converged_binary_state(0.6, 0.4, &r_bohr);
    let target_state = make_converged_binary_state(0.7, 0.3, &r_bohr);

    let fp = KkrWeek2PhysicsOptions {
        valence_relativity: ValenceRelativityMode::NonRelativistic,
        xc_functional: KkrXcFunctional::LdaVwn5,
        core_update: KkrCoreUpdateMode::FrozenCore,
        electrostatics: CpaElectrostaticsModel::None,
        ..KkrWeek2PhysicsOptions::week1_default()
    }
    .checkpoint_fingerprint();

    let ckpt_meta = KkrContinuationMeta::from_state(&ckpt_state);
    let target_meta = KkrContinuationMeta::from_state(&target_state);

    // 1. Neighboring composition (0.6/0.4 -> 0.7/0.3) passes continuation validation and seeds iter 0.
    verify_continuation_compatibility(&fp, &fp, &ckpt_meta, &target_meta)
        .expect("neighboring composition must be accepted");
    let seeded = seed_state_from_continuation(&ckpt_state, &fp, &ckpt_meta, &fp, &target_meta)
        .expect("seed from continuation");
    assert_eq!(seeded.iteration, 0);
    assert!(!seeded.converged);
    assert_eq!(seeded.components[0].concentration, 0.7);
    assert_eq!(seeded.components[1].concentration, 0.3);
    assert_eq!(
        seeded.components[0].v_in_ha,
        ckpt_state.components[0].v_in_ha
    );
    assert_eq!(
        seeded.components[1].n_core_r,
        ckpt_state.components[1].n_core_r
    );

    // 2. KkrScfDriver::run_from_continuation executes cleanly and commits new composition.
    let tol = KkrScfTolerances {
        max_iterations: 5,
        energy_tol_ha: 1e-6,
        charge_tol: 1e-6,
        potential_rms_tol_ha: 1e-6,
        cpa_tol: 1e-8,
    };
    let driver = KkrScfDriver::new(tol, false).expect("driver");
    let mut store = InMemoryCheckpointStore::new();
    let mut ev = MockConvergingEvaluator;
    let outcome = driver
        .run_from_continuation(
            &ckpt_state,
            &fp,
            &ckpt_meta,
            &fp,
            &target_meta,
            &mut ev,
            &mut store,
        )
        .expect("run_from_continuation succeeds");
    assert_eq!(outcome.final_state.iteration, 1);
    assert!(outcome.final_state.converged);
    assert_eq!(outcome.final_state.components[0].concentration, 0.7);
    assert_eq!(outcome.final_state.components[1].concentration, 0.3);

    // 3. Strict resume MUST STILL reject 0.6/0.4 -> 0.7/0.3!
    let strict_resume_driver = KkrScfDriver::new(tol, true).expect("strict resume");
    let mut resume_store = InMemoryCheckpointStore::with_initial(ckpt_state.clone());
    let resume_target_init =
        make_initial_scf_state(0.22, -0.15, target_state.components.clone()).expect("init");
    let resume_err = strict_resume_driver
        .run(resume_target_init, &mut ev, &mut resume_store)
        .expect_err("strict resume must still reject concentration mismatch");
    assert!(matches!(resume_err, KkrScfError::CheckpointCorrupt(_)));

    // 4. Combining resume = true with run_from_continuation fails closed.
    let mut fresh_store = InMemoryCheckpointStore::new();
    let combo_err = strict_resume_driver
        .run_from_continuation(
            &ckpt_state,
            &fp,
            &ckpt_meta,
            &fp,
            &target_meta,
            &mut ev,
            &mut fresh_store,
        )
        .expect_err("cannot combine resume and continuation");
    assert!(matches!(combo_err, KkrScfError::InvalidConfig(_)));

    // 5. Reject unconverged checkpoint.
    let mut unconverged = ckpt_state.clone();
    unconverged.converged = false;
    assert!(matches!(
        seed_state_from_continuation(&unconverged, &fp, &ckpt_meta, &fp, &target_meta),
        Err(KkrScfError::CheckpointCorrupt(_))
    ));

    // 6. Reject mismatched lmax, k_mesh, XC, relativity, labels, and radial grid.
    let mut bad_lmax = target_meta.clone();
    bad_lmax.lmax = Some(3);
    assert!(matches!(
        verify_continuation_compatibility(&fp, &fp, &ckpt_meta, &bad_lmax),
        Err(KkrScfError::CheckpointCorrupt(_))
    ));

    let mut bad_kmesh = target_meta.clone();
    bad_kmesh.k_mesh = Some([8, 8, 8]);
    assert!(matches!(
        verify_continuation_compatibility(&fp, &fp, &ckpt_meta, &bad_kmesh),
        Err(KkrScfError::CheckpointCorrupt(_))
    ));

    let fp_diff_xc = KkrWeek2PhysicsOptions {
        xc_functional: KkrXcFunctional::LdaPz81,
        ..KkrWeek2PhysicsOptions::week1_default()
    }
    .checkpoint_fingerprint();
    assert!(matches!(
        verify_continuation_compatibility(&fp, &fp_diff_xc, &ckpt_meta, &target_meta),
        Err(KkrScfError::CheckpointCorrupt(_))
    ));

    let fp_diff_rel = KkrWeek2PhysicsOptions {
        valence_relativity: ValenceRelativityMode::scalar_relativistic_codata(),
        xc_functional: KkrXcFunctional::LdaVwn5,
        ..KkrWeek2PhysicsOptions::week1_default()
    }
    .checkpoint_fingerprint();
    assert!(matches!(
        verify_continuation_compatibility(&fp, &fp_diff_rel, &ckpt_meta, &target_meta),
        Err(KkrScfError::CheckpointCorrupt(_))
    ));

    let mut bad_label = target_meta.clone();
    bad_label.components[1].label = "C".to_string();
    assert!(matches!(
        verify_continuation_compatibility(&fp, &fp, &ckpt_meta, &bad_label),
        Err(KkrScfError::CheckpointCorrupt(_))
    ));

    let mut bad_grid = target_meta.clone();
    bad_grid.components[0].r_bohr[5] += 1e-4;
    assert!(matches!(
        verify_continuation_compatibility(&fp, &fp, &ckpt_meta, &bad_grid),
        Err(KkrScfError::CheckpointCorrupt(_))
    ));
}

struct PoisonedDensityEvaluator {
    poison_core: bool,
}

impl KkrScfStepEvaluator for PoisonedDensityEvaluator {
    fn evaluate_step(
        &mut self,
        iteration: usize,
        current: &KkrScfAcceptedState,
    ) -> Result<KkrScfStepProposal, KkrScfError> {
        let mut next = current.clone();
        next.iteration = iteration;
        next.total_energy_ha = -10.0 - 0.1 * (iteration as f64);
        next.residuals = KkrScfResiduals {
            energy_diff_ha: Some(1e-2),
            charge_neutrality_err: 1e-10,
            density_rms: 1e-2,
            potential_rms_ha: 1e-2,
            max_cpa_t_residual: 0.0,
            max_cpa_tau_residual: 0.0,
        };
        if iteration == 1 {
            // Tiny benign roundoff above -1e-10 must pass.
            next.components[0].n_val_r[2] = -1e-12;
        } else if iteration == 2 {
            // Unphysical negative density below -1e-10 must fail closed BEFORE commit.
            if self.poison_core {
                next.components[0].n_core_r[4] = -5e-7;
            } else {
                next.components[0].n_val_r[4] = -5e-7;
            }
        }
        Ok(KkrScfStepProposal {
            next_state: next,
            cpa_summary: CpaContourSummary::pure_metal(),
        })
    }
}

#[test]
fn negative_density_anomaly_guard_rejects_poisoned_step_before_checkpoint_commit() {
    let r_bohr = log_radial_mesh(1e-5, 2.4, 33);
    let comp = KkrScfComponentState {
        label: "Al".to_string(),
        concentration: 1.0,
        atomic_number_z: 13.0,
        core_electrons: 10.0,
        r_bohr: r_bohr.clone(),
        v_in_ha: screened_coulomb_vec(&r_bohr, 13.0, 1.5),
        v_out_ha: screened_coulomb_vec(&r_bohr, 13.0, 1.5),
        n_val_r: vec![0.05; r_bohr.len()],
        n_core_r: vec![0.10; r_bohr.len()],
        valence_electrons: 3.0,
    };
    let init = make_initial_scf_state(0.2, 0.0, vec![comp]).expect("init");
    let tol = KkrScfTolerances {
        max_iterations: 5,
        energy_tol_ha: 1e-8,
        charge_tol: 1e-8,
        potential_rms_tol_ha: 1e-8,
        cpa_tol: 1e-8,
    };
    let driver = KkrScfDriver::new(tol, false).expect("driver");

    for poison_core in [false, true] {
        let mut store = InMemoryCheckpointStore::new();
        let mut ev = PoisonedDensityEvaluator { poison_core };
        let err = driver
            .run(init.clone(), &mut ev, &mut store)
            .expect_err("poisoned negative density must be rejected before checkpoint commit");
        let msg = err.to_string();
        assert!(
            matches!(err, KkrScfError::InvalidState(_)) && msg.contains("negative radial density"),
            "unexpected error for poison_core={poison_core}: {msg}"
        );
        // Step 1 committed cleanly; step 2 was rejected BEFORE commit!
        assert_eq!(store.commit_count(), 1);
        assert_eq!(
            store.last_accepted().expect("step 1 preserved").iteration,
            1
        );
    }
}

#[test]
fn asa_cpa_dos_fails_closed_on_uncapped_or_non_converged_cpa() {
    let r_ws = 2.4_f64;
    let lmax = 1usize;
    let r_bohr = log_radial_mesh(1e-5, r_ws, 65);
    let pot_a = SphericalMuffinTinPotential::new(
        r_bohr.clone(),
        screened_coulomb_vec(&r_bohr, 4.0, 1.8),
        lmax,
    )
    .expect("pot A");
    let pot_b = SphericalMuffinTinPotential::new(
        r_bohr.clone(),
        screened_coulomb_vec(&r_bohr, 4.0, 2.2),
        lmax,
    )
    .expect("pot B");
    let cell = fcc_cell_for_r_ws(r_ws);
    let kpoints = fcc_cubic_ibz_kpoints(2).expect("2^3 IBZ");
    let bz = BrillouinZoneTau::new(cell, kpoints, lmax).expect("bz");
    let conv =
        KkrConventions::new(lmax, 0.0, SpinNormalization::NonmagneticSpinSummed).expect("conv");
    let comps = [
        AsaCpaComponent::new("A", 0.5, 4.0, &pot_a).expect("A"),
        AsaCpaComponent::new("B", 0.5, 4.0, &pot_b).expect("B"),
    ];
    let bad_cfg = CpaConfig {
        max_iterations: 1,
        tolerance: 1e-15,
        mixing_alpha: 0.5,
        check_causality: true,
    };
    let z = ComplexEnergy::retarded_ha(0.25, 0.01).expect("z");
    let err = compute_asa_cpa_dos_point(
        conv,
        &bz,
        &comps,
        ValenceRelativityMode::NonRelativistic,
        z,
        &bad_cfg,
    )
    .expect_err("non-converged CPA point must fail closed");
    assert!(matches!(err, KkrError::CpaNotConverged { .. }));
}
