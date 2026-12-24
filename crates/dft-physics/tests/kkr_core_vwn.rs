//! Analytic, asymptotic, and fail-closed verification suite for Week-2 Workstream W2-2:
//! - Relativistic radial Dirac & non-relativistic Schrödinger core solver (`kkr::dirac_core`)
//! - Exact unpolarized VWN5 & VWN-RPA LDA exchange-correlation (`kkr::vwn`)

use std::f64::consts::PI;

use dft_physics::kkr::dirac_core::{
    C_LIGHT_AU, CoreRelativityMode, DiracCoreSolverConfig, DiracCoreStateSpec,
    analytic_dirac_hydrogenic_energy_ha, analytic_nonrel_hydrogenic_energy_ha,
    build_logarithmic_radial_grid, integrate_spherical_density_charge, solve_dirac_core_shells,
    solve_dirac_core_state,
};
use dft_physics::kkr::vwn::{
    KkrXcFunctional, VWN5_A_HA, VwnVariant, evaluate_kkr_xc_point, evaluate_kkr_xc_radial, lda_vwn,
    lda_vwn_rpa, lda_vwn5, vwn_correlation_from_rs,
};
use dft_physics::xc::lda_pz;

fn coulomb_grid_and_potential(z: f64, n_points: usize) -> (Vec<f64>, Vec<f64>) {
    let r = build_logarithmic_radial_grid(1e-6 / z, 90.0 / z, n_points)
        .expect("valid logarithmic radial grid");
    let v: Vec<f64> = r.iter().map(|&ri| -z / ri).collect();
    (r, v)
}

#[test]
fn dirac_hydrogenic_eigenvalues_and_spin_orbit_splitting() {
    let specs = [
        DiracCoreStateSpec::new(1, -1).unwrap(), // 1s1/2
        DiracCoreStateSpec::new(2, -1).unwrap(), // 2s1/2
        DiracCoreStateSpec::new(2, 1).unwrap(),  // 2p1/2
        DiracCoreStateSpec::new(2, -2).unwrap(), // 2p3/2
        DiracCoreStateSpec::new(3, -1).unwrap(), // 3s1/2
        DiracCoreStateSpec::new(3, 1).unwrap(),  // 3p1/2
        DiracCoreStateSpec::new(3, -2).unwrap(), // 3p3/2
    ];
    let config = DiracCoreSolverConfig::fully_relativistic();

    for &z in &[1.0_f64, 13.0, 24.0, 28.0, 79.0] {
        let (r, v) = coulomb_grid_and_potential(z, 1000);
        let mut e_2s = 0.0_f64;
        let mut e_2p12 = 0.0_f64;
        let mut e_2p32 = 0.0_f64;
        let mut e_3s = 0.0_f64;
        let mut e_3p12 = 0.0_f64;

        for &spec in &specs {
            let sol = solve_dirac_core_state(&r, &v, z, spec, config).unwrap_or_else(|err| {
                panic!("failed solving {} at Z={z}: {err}", spec.label());
            });
            let exact = analytic_dirac_hydrogenic_energy_ha(z, spec, C_LIGHT_AU).unwrap();
            let rel_err = (sol.epsilon_ha - exact).abs() / exact.abs();
            assert!(
                rel_err < 1e-7,
                "Z={z} {}: got {:.12e} Ha, exact {:.12e} Ha, rel_err={rel_err:.3e}",
                spec.label(),
                sol.epsilon_ha,
                exact
            );
            assert_eq!(sol.n_r, spec.radial_quantum_number());
            assert_eq!(sol.g_nodes, spec.large_component_nodes());
            assert!(
                (sol.norm_integral - 1.0).abs() < 1e-11,
                "Z={z} {}: norm={:.15}",
                spec.label(),
                sol.norm_integral
            );

            match (spec.n, spec.kappa) {
                (2, -1) => e_2s = sol.epsilon_ha,
                (2, 1) => e_2p12 = sol.epsilon_ha,
                (2, -2) => e_2p32 = sol.epsilon_ha,
                (3, -1) => e_3s = sol.epsilon_ha,
                (3, 1) => e_3p12 = sol.epsilon_ha,
                _ => {}
            }
        }

        // Exact Dirac hydrogenic degeneracy: E(2s1/2) == E(2p1/2), E(3s1/2) == E(3p1/2).
        assert!(
            (e_2s - e_2p12).abs() / e_2s.abs() < 1e-7,
            "Z={z}: 2s1/2 ({e_2s:.12e}) vs 2p1/2 ({e_2p12:.12e})"
        );
        assert!(
            (e_3s - e_3p12).abs() / e_3s.abs() < 1e-7,
            "Z={z}: 3s1/2 ({e_3s:.12e}) vs 3p1/2 ({e_3p12:.12e})"
        );

        // Exact 2p3/2 - 2p1/2 spin-orbit splitting (positive: 2p1/2 is more tightly bound).
        let exact_2p12 = analytic_dirac_hydrogenic_energy_ha(
            z,
            DiracCoreStateSpec::new(2, 1).unwrap(),
            C_LIGHT_AU,
        )
        .unwrap();
        let exact_2p32 = analytic_dirac_hydrogenic_energy_ha(
            z,
            DiracCoreStateSpec::new(2, -2).unwrap(),
            C_LIGHT_AU,
        )
        .unwrap();
        let exact_so = exact_2p32 - exact_2p12;
        let num_so = e_2p32 - e_2p12;
        assert!(num_so > 0.0 && exact_so > 0.0);
        let so_rel_err = (num_so - exact_so).abs() / exact_so.abs();
        assert!(
            so_rel_err < 1e-5,
            "Z={z}: 2p SO splitting got {num_so:.12e} Ha, exact {exact_so:.12e} Ha, rel_err={so_rel_err:.3e}"
        );
    }
}

#[test]
fn dirac_core_shells_density_integrates_to_exact_electron_count() {
    let ar_core_specs = [
        DiracCoreStateSpec::new(1, -1).unwrap(), // 2
        DiracCoreStateSpec::new(2, -1).unwrap(), // 2
        DiracCoreStateSpec::new(2, 1).unwrap(),  // 2
        DiracCoreStateSpec::new(2, -2).unwrap(), // 4
        DiracCoreStateSpec::new(3, -1).unwrap(), // 2
        DiracCoreStateSpec::new(3, 1).unwrap(),  // 2
        DiracCoreStateSpec::new(3, -2).unwrap(), // 4
    ]; // Total = 18 core electrons.
    let config = DiracCoreSolverConfig::fully_relativistic();

    // 1. Heavy relativistic atom (Z = 79, Au) in Coulomb potential.
    let (r_au, v_au) = coulomb_grid_and_potential(79.0, 1000);
    let shells_au = solve_dirac_core_shells(&r_au, &v_au, 79.0, &ar_core_specs, config).unwrap();
    assert_eq!(shells_au.states.len(), 7);
    assert!((shells_au.total_core_electrons - 18.0).abs() < 1e-15);
    assert!(
        (shells_au.integrated_core_electrons - 18.0).abs() < 1e-9,
        "Au core charge mismatch: got {:.12}",
        shells_au.integrated_core_electrons
    );
    assert!(
        shells_au
            .n_core_bohr3
            .iter()
            .all(|&n| n.is_finite() && n >= 0.0)
    );

    // Independent log-grid check via integrate_spherical_density_charge.
    let min_gamma = shells_au
        .states
        .iter()
        .map(|s| s.gamma)
        .fold(f64::INFINITY, f64::min);
    let q_indep =
        integrate_spherical_density_charge(&r_au, &shells_au.n_core_bohr3, 2.0 * min_gamma)
            .unwrap();
    assert!((q_indep - 18.0).abs() < 1e-9);

    // 2. Screened Yukawa-like atomic core potential for Ni (Z = 28, soft screening lambda = 0.25).
    let r_ni = build_logarithmic_radial_grid(1e-6 / 28.0, 5.0, 1000).unwrap();
    let v_ni: Vec<f64> = r_ni
        .iter()
        .map(|&ri| -(28.0 / ri) * (-0.25 * ri).exp())
        .collect();
    let shells_ni = solve_dirac_core_shells(&r_ni, &v_ni, 28.0, &ar_core_specs, config).unwrap();
    assert!((shells_ni.total_core_electrons - 18.0).abs() < 1e-15);
    assert!(
        (shells_ni.integrated_core_electrons - 18.0).abs() < 1e-9,
        "Screened Ni core charge mismatch: got {:.12}",
        shells_ni.integrated_core_electrons
    );
    // Screening lifts the 2s1/2 vs 2p1/2 hydrogenic degeneracy (2s is more penetrating -> lower energy).
    let e_2s = shells_ni.states[1].epsilon_ha;
    let e_2p12 = shells_ni.states[2].epsilon_ha;
    let e_2p32 = shells_ni.states[3].epsilon_ha;
    assert!(
        e_2s < e_2p12 && e_2p12 < e_2p32,
        "expected screened ordering E(2s1/2) < E(2p1/2) < E(2p3/2), got ({e_2s:.6}, {e_2p12:.6}, {e_2p32:.6})"
    );
}

#[test]
fn dirac_nonrelativistic_and_c_to_infinity_o_inv_c2_convergence() {
    let z = 28.0_f64;
    let (r, v) = coulomb_grid_and_potential(z, 1000);
    let specs = [
        DiracCoreStateSpec::new(1, -1).unwrap(), // 1s1/2
        DiracCoreStateSpec::new(2, -1).unwrap(), // 2s1/2
        DiracCoreStateSpec::new(2, 1).unwrap(),  // 2p1/2
        DiracCoreStateSpec::new(2, -2).unwrap(), // 2p3/2
        DiracCoreStateSpec::new(3, 1).unwrap(),  // 3p1/2
    ];

    let cfg_nr = DiracCoreSolverConfig::non_relativistic();
    let cfg_1c = DiracCoreSolverConfig::fully_relativistic_with_c(C_LIGHT_AU);
    let cfg_10c = DiracCoreSolverConfig::fully_relativistic_with_c(10.0 * C_LIGHT_AU);
    let cfg_100c = DiracCoreSolverConfig::fully_relativistic_with_c(100.0 * C_LIGHT_AU);

    for &spec in &specs {
        let sol_nr = solve_dirac_core_state(&r, &v, z, spec, cfg_nr).unwrap();
        let exact_nr = analytic_nonrel_hydrogenic_energy_ha(z, spec.n).unwrap();
        let nr_rel_err = (sol_nr.epsilon_ha - exact_nr).abs() / exact_nr.abs();
        assert!(
            nr_rel_err < 1e-7,
            "NR {}: got {:.12e}, exact {:.12e}, rel_err={nr_rel_err:.3e}",
            spec.label(),
            sol_nr.epsilon_ha,
            exact_nr
        );
        assert_eq!(sol_nr.mode, CoreRelativityMode::NonRelativistic);
        assert!(sol_nr.f_r.iter().all(|&fv| fv == 0.0));

        let sol_1c = solve_dirac_core_state(&r, &v, z, spec, cfg_1c).unwrap();
        let sol_10c = solve_dirac_core_state(&r, &v, z, spec, cfg_10c).unwrap();
        let sol_100c = solve_dirac_core_state(&r, &v, z, spec, cfg_100c).unwrap();

        let d_1c = (sol_1c.epsilon_ha - sol_nr.epsilon_ha).abs();
        let d_10c = (sol_10c.epsilon_ha - sol_nr.epsilon_ha).abs();
        let d_100c = (sol_100c.epsilon_ha - sol_nr.epsilon_ha).abs();

        // Monotonic O(1/c^2) convergence: increasing c by 10x shrinks relativistic shift by ~100x.
        assert!(d_1c > d_10c && d_10c > d_100c);
        let ratio_1_10 = d_1c / d_10c;
        let ratio_10_100 = d_10c / d_100c;
        assert!(
            (ratio_1_10 - 100.0).abs() < 6.0,
            "{}: expected ~100x O(1/c^2) drop from c to 10c, got {ratio_1_10:.4}",
            spec.label()
        );
        assert!(
            (ratio_10_100 - 100.0).abs() < 1.0,
            "{}: expected ~100x O(1/c^2) drop from 10c to 100c, got {ratio_10_100:.4}",
            spec.label()
        );

        // Small component F(r) scales as O(1/c): 10x smaller from c -> 10c -> 100c.
        let fmax_1c = sol_1c.f_r.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let fmax_10c = sol_10c.f_r.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let fmax_100c = sol_100c.f_r.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        assert!((fmax_1c / fmax_10c - 10.0).abs() < 0.5);
        assert!((fmax_10c / fmax_100c - 10.0).abs() < 0.05);
    }

    // In NonRelativistic mode, 2p1/2 and 2p3/2 are exactly degenerate.
    let nr_2p12 =
        solve_dirac_core_state(&r, &v, z, DiracCoreStateSpec::new(2, 1).unwrap(), cfg_nr).unwrap();
    let nr_2p32 =
        solve_dirac_core_state(&r, &v, z, DiracCoreStateSpec::new(2, -2).unwrap(), cfg_nr).unwrap();
    assert!(
        (nr_2p12.epsilon_ha - nr_2p32.epsilon_ha).abs() / nr_2p12.epsilon_ha.abs() < 1e-9,
        "NR 2p1/2 vs 2p3/2 should match: {} vs {}",
        nr_2p12.epsilon_ha,
        nr_2p32.epsilon_ha
    );
}

#[test]
fn dirac_core_fail_closed_checks() {
    // Invalid (n, kappa) quantum numbers.
    assert!(DiracCoreStateSpec::new(0, -1).is_err());
    assert!(DiracCoreStateSpec::new(1, 0).is_err());
    assert!(DiracCoreStateSpec::new(1, 1).is_err()); // no 1p1/2
    assert!(DiracCoreStateSpec::new(2, 2).is_err()); // no 2d3/2
    assert!(DiracCoreStateSpec::new(2, -3).is_err()); // |kappa| > n

    let s1 = DiracCoreStateSpec::new(1, -1).unwrap();
    let cfg = DiracCoreSolverConfig::fully_relativistic();
    let (r, v) = coulomb_grid_and_potential(1.0, 200);

    // Supercritical Z / c >= |kappa|.
    assert!(
        solve_dirac_core_state(
            &r,
            &v,
            138.0,
            s1,
            DiracCoreSolverConfig::fully_relativistic()
        )
        .is_err()
    );
    assert!(
        solve_dirac_core_state(
            &r,
            &v,
            C_LIGHT_AU,
            s1,
            DiracCoreSolverConfig::fully_relativistic()
        )
        .is_err()
    );
    assert!(
        solve_dirac_core_state(
            &r,
            &v,
            28.0,
            s1,
            DiracCoreSolverConfig::fully_relativistic_with_c(20.0)
        )
        .is_err()
    );
    assert!(analytic_dirac_hydrogenic_energy_ha(138.0, s1, C_LIGHT_AU).is_err());

    // Non-finite potential and bad grids.
    let mut v_nan = v.clone();
    v_nan[10] = f64::NAN;
    assert!(solve_dirac_core_state(&r, &v_nan, 1.0, s1, cfg).is_err());

    let mut v_inf = v.clone();
    v_inf[10] = f64::NEG_INFINITY;
    assert!(solve_dirac_core_state(&r, &v_inf, 1.0, s1, cfg).is_err());

    let mut r_zero = r.clone();
    r_zero[0] = 0.0;
    assert!(solve_dirac_core_state(&r_zero, &v, 1.0, s1, cfg).is_err());

    let mut r_nonmono = r.clone();
    r_nonmono[5] = r_nonmono[4];
    assert!(solve_dirac_core_state(&r_nonmono, &v, 1.0, s1, cfg).is_err());

    assert!(solve_dirac_core_state(&r[..100], &v, 1.0, s1, cfg).is_err());
    assert!(solve_dirac_core_state(&r[..4], &v[..4], 1.0, s1, cfg).is_err());

    // Unbound / repulsive potential fails closed.
    let v_repulsive: Vec<f64> = r.iter().map(|&ri| 1.0 / ri).collect();
    assert!(solve_dirac_core_state(&r, &v_repulsive, 0.0, s1, cfg).is_err());

    // Box too small to bind 1s below V(r_max) fails closed.
    let r_tiny = build_logarithmic_radial_grid(1e-5, 0.5, 200).unwrap();
    let v_tiny: Vec<f64> = r_tiny.iter().map(|&ri| -1.0 / ri).collect();
    assert!(solve_dirac_core_state(&r_tiny, &v_tiny, 1.0, s1, cfg).is_err());

    // Duplicate shell spec and invalid solver config fail closed.
    assert!(solve_dirac_core_shells(&r, &v, 1.0, &[s1, s1], cfg).is_err());
    let mut bad_cfg = cfg;
    bad_cfg.speed_of_light_au = 0.0;
    assert!(solve_dirac_core_state(&r, &v, 1.0, s1, bad_cfg).is_err());
    let mut bad_iter = cfg;
    bad_iter.max_iterations = 0;
    assert!(solve_dirac_core_state(&r, &v, 1.0, s1, bad_iter).is_err());
}

#[test]
fn vwn_central_fd_derivative_accuracy_across_rs() {
    let rs_grid = [
        0.05_f64, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0, 50.0,
    ];

    for variant in [VwnVariant::Vwn5, VwnVariant::VwnRpa] {
        for &rs in &rs_grid {
            let n = 3.0 / (4.0 * PI * rs.powi(3));
            let pt = lda_vwn(n, variant).unwrap();
            let h = 1e-4 * n;
            let p_p1 = lda_vwn(n + h, variant).unwrap();
            let p_m1 = lda_vwn(n - h, variant).unwrap();
            let p_p2 = lda_vwn(n + 2.0 * h, variant).unwrap();
            let p_m2 = lda_vwn(n - 2.0 * h, variant).unwrap();

            let vc_fd = (-(n + 2.0 * h) * p_p2.eps_c + 8.0 * (n + h) * p_p1.eps_c
                - 8.0 * (n - h) * p_m1.eps_c
                + (n - 2.0 * h) * p_m2.eps_c)
                / (12.0 * h);
            let vx_fd = (-(n + 2.0 * h) * p_p2.eps_x + 8.0 * (n + h) * p_p1.eps_x
                - 8.0 * (n - h) * p_m1.eps_x
                + (n - 2.0 * h) * p_m2.eps_x)
                / (12.0 * h);

            let err_c = (pt.v_c - vc_fd).abs();
            let err_x = (pt.v_x - vx_fd).abs();
            assert!(
                err_c < 1e-10,
                "{variant:?} r_s={rs}: |v_c - fd| = {err_c:.3e} (v_c={:.12e}, fd={vc_fd:.12e})",
                pt.v_c
            );
            assert!(
                err_x < 1e-10,
                "{variant:?} r_s={rs}: |v_x - fd| = {err_x:.3e} (v_x={:.12e}, fd={vx_fd:.12e})",
                pt.v_x
            );
        }
    }
}

#[test]
fn vwn5_vs_vwn_rpa_vs_pz81_explicit_distinction() {
    for &rs in &[0.5_f64, 1.0, 2.0, 4.0, 10.0] {
        let n = 3.0 / (4.0 * PI * rs.powi(3));
        let pz_direct = lda_pz(n).unwrap();
        let pz = evaluate_kkr_xc_point(KkrXcFunctional::LdaPz81, n).unwrap();
        let vwn5 = evaluate_kkr_xc_point(KkrXcFunctional::LdaVwn5, n).unwrap();
        let rpa = evaluate_kkr_xc_point(KkrXcFunctional::LdaVwnRpa, n).unwrap();

        // Exact delegation of LdaPz81 to crate::xc::lda_pz.
        assert_eq!(pz.eps_x, pz_direct.eps_x);
        assert_eq!(pz.eps_c, pz_direct.eps_c);
        assert_eq!(pz.v_x, pz_direct.v_x);
        assert_eq!(pz.v_c, pz_direct.v_c);

        // Identical Slater exchange across all three unpolarized LDA functionals.
        assert!((vwn5.eps_x - pz.eps_x).abs() < 1e-15);
        assert!((rpa.eps_x - pz.eps_x).abs() < 1e-15);
        assert!((vwn5.v_x - pz.v_x).abs() < 1e-15);
        assert!((rpa.v_x - pz.v_x).abs() < 1e-15);

        // Explicit distinction: VWN-RPA correlation is strictly more negative than VWN5,
        // and VWN5 differs measurably from both VWN-RPA and PZ81.
        assert!(
            rpa.eps_c < vwn5.eps_c - 5e-3,
            "r_s={rs}: expected RPA eps_c ({:.6}) < VWN5 eps_c ({:.6}) - 5e-3",
            rpa.eps_c,
            vwn5.eps_c
        );
        assert!(
            (vwn5.eps_c - pz.eps_c).abs() > 1e-5,
            "r_s={rs}: VWN5 ({:.8}) and PZ81 ({:.8}) must be distinct parametrizations",
            vwn5.eps_c,
            pz.eps_c
        );
    }

    // Spot-check known published magnitude at r_s = 1.0 Bohr (VWN 1980 Table 2 / Formula V).
    let (eps_vwn5_rs1, _) = vwn_correlation_from_rs(1.0, VwnVariant::Vwn5).unwrap();
    let (eps_rpa_rs1, _) = vwn_correlation_from_rs(1.0, VwnVariant::VwnRpa).unwrap();
    assert!(
        eps_vwn5_rs1 < -0.0595 && eps_vwn5_rs1 > -0.0605,
        "VWN5 eps_c(r_s=1) = {eps_vwn5_rs1:.8} Ha"
    );
    assert!(
        eps_rpa_rs1 < -0.075 && eps_rpa_rs1 > -0.082,
        "VWN-RPA eps_c(r_s=1) = {eps_rpa_rs1:.8} Ha"
    );
}

#[test]
fn vwn_high_and_low_density_asymptotics() {
    for variant in [VwnVariant::Vwn5, VwnVariant::VwnRpa] {
        let p = variant.parameters();

        // High-density Gell-Mann-Brueckner limit (r_s -> 0):
        //   eps_c(r_s) ~ A * ln(r_s) + const,  v_c - eps_c -> -A / 3.
        let (ec_hi1, vc_hi1) = vwn_correlation_from_rs(1e-4, variant).unwrap();
        let (ec_hi2, _) = vwn_correlation_from_rs(1e-3, variant).unwrap();
        let slope_ln_rs = (ec_hi2 - ec_hi1) / (1e-3_f64 / 1e-4_f64).ln();
        assert!(
            (slope_ln_rs - VWN5_A_HA).abs() < 2e-3,
            "{variant:?}: high-density d(eps_c)/d(ln r_s) = {slope_ln_rs:.6}, expected {VWN5_A_HA:.6}"
        );
        assert!(
            ((vc_hi1 - ec_hi1) + p.a_ha / 3.0).abs() < 2e-3,
            "{variant:?}: high-density (v_c - eps_c) = {:.6}, expected {:.6}",
            vc_hi1 - ec_hi1,
            -p.a_ha / 3.0
        );

        // Low-density limit (r_s -> infinity, x = sqrt(r_s) >> b):
        //   eps_c(r_s) ~ A * (b * x_0 - c) / r_s < 0,  v_c / eps_c -> 4 / 3.
        let rs_lo = 1e6_f64;
        let (ec_lo, vc_lo) = vwn_correlation_from_rs(rs_lo, variant).unwrap();
        let asymp_ec = p.a_ha * (p.b * p.x0 - p.c) / rs_lo;
        assert!(ec_lo < 0.0 && asymp_ec < 0.0);
        let rel_asymp = (ec_lo - asymp_ec).abs() / asymp_ec.abs();
        assert!(
            rel_asymp < 5e-2,
            "{variant:?}: low-density eps_c={ec_lo:.6e}, asymp={asymp_ec:.6e}, rel={rel_asymp:.3e}"
        );
        assert!(
            (vc_lo / ec_lo - 4.0 / 3.0).abs() < 5e-2,
            "{variant:?}: low-density v_c/eps_c = {:.6}",
            vc_lo / ec_lo
        );
    }
}

#[test]
fn vwn_zero_and_fail_closed_densities() {
    for func in [
        KkrXcFunctional::LdaPz81,
        KkrXcFunctional::LdaVwn5,
        KkrXcFunctional::LdaVwnRpa,
    ] {
        // n = 0.0 and tiny negative roundoff within [-1e-14, 0] evaluate cleanly to zero.
        for &n_ok in &[0.0_f64, -1e-15] {
            let pt = evaluate_kkr_xc_point(func, n_ok).unwrap();
            assert_eq!(pt.eps_x, 0.0);
            assert_eq!(pt.eps_c, 0.0);
            assert_eq!(pt.v_x, 0.0);
            assert_eq!(pt.v_c, 0.0);
        }

        // Negative (< -1e-14) and non-finite densities fail closed.
        for &n_bad in &[-1e-12_f64, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                evaluate_kkr_xc_point(func, n_bad).is_err(),
                "{func:?} failed to reject n={n_bad}"
            );
        }
        assert!(evaluate_kkr_xc_radial(func, &[0.1, -1e-10, 0.2]).is_err());
    }

    assert!(lda_vwn5(-1e-13).is_err());
    assert!(lda_vwn_rpa(f64::NAN).is_err());
    assert!(vwn_correlation_from_rs(0.0, VwnVariant::Vwn5).is_err());
    assert!(vwn_correlation_from_rs(-1.0, VwnVariant::VwnRpa).is_err());
    assert!(vwn_correlation_from_rs(f64::NAN, VwnVariant::Vwn5).is_err());
}
