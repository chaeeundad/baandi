//! Transport T1 numerical core verification tests:
//! 1. Independent analytic 3D parabolic band oracle (m* = 0.5 m_e, mu - E_c = 0.2 eV,
//!    T = 300 K): checks S ≈ -53.25 uV/K, sigma/tau ≈ 8.264e18 S/(m*s),
//!    kappa_e/tau, and sigma/tau = n e^2 / m*.
//! 2. Exact anisotropic 5-pair matrix test catching multiplication order and
//!    transpose bugs in S = -L_0^-1 L_1 / (e T) and kappa_e/tau = (L_2 - L_1 L_0^-1 L_1) / T.
//! 3. Fail-closed guards: uniform full-BZ k-mesh validation (rejects k-paths,
//!    symmetry-reduced meshes, unnormalized weights), insufficient bands,
//!    transport-significant vs thermally inactive degeneracies, and singular L_0.

use dft_geometry::kpoints::{monkhorst_pack, reduce_time_reversal};
use dft_response::transport::{
    PointStatus, TransportPointConfig, TricubicHermiteGrid, accumulate_moments_from_pairs,
    evaluate_transport_point_au, from_band_data, solve_onsager_from_pairs, solve_onsager_moments,
    validate_uniform_full_bz_mesh,
};
use dft_units::{
    BOHR_IN_METER, BOLTZMANN_J_PER_K, ELEMENTARY_CHARGE_C, HARTREE_IN_EV, HARTREE_IN_JOULE,
    HBAR_J_S, SIGMA_OVER_TAU_AU_TO_SI, T_KAPPA_OVER_TAU_AU_TO_SI, kelvin_to_hartree,
};
use std::f64::consts::PI;

/// High-precision composite Simpson quadrature for the unnormalized Fermi-Dirac
/// integral `F_j(eta) = int_0^inf x^j / (exp(x - eta) + 1) dx`.
///
/// Substituting `x = u^2` (`dx = 2 u du`) transforms the integrand to
/// `2 u^(2j + 1) / (exp(u^2 - eta) + 1)`, removing the `x^(1/2)` derivative
/// singularity at `x = 0` for half-integer `j in {1/2, 3/2, 5/2}` so the
/// integrand is C^inf smooth and matches `scipy.integrate.quad` to `< 1e-14`.
fn fermi_dirac_integral(j: f64, eta: f64) -> f64 {
    let n = 20_000usize; // even for composite Simpson's rule
    let u_max = (eta.max(0.0) + 80.0).sqrt();
    let h = u_max / n as f64;
    let power = 2.0 * j + 1.0;
    let eval = |u: f64| -> f64 {
        let x = u * u;
        let arg = x - eta;
        let f = if arg > 700.0 {
            0.0
        } else if arg < -700.0 {
            1.0
        } else {
            1.0 / (arg.exp() + 1.0)
        };
        2.0 * u.powf(power) * f
    };
    let mut sum = eval(0.0) + eval(u_max);
    for i in 1..n {
        let coeff = if i % 2 == 1 { 4.0 } else { 2.0 };
        sum += coeff * eval(i as f64 * h);
    }
    sum * (h / 3.0)
}

#[test]
fn anisotropic_five_pair_matrix_test_catches_order_and_transpose() {
    // Common prefactor = 1, weights = 1, five (v, e - mu) pairs from the T1 spec.
    let pairs = [
        ([1.0, 0.0, 0.0], -1.0, 1.0),
        ([1.0, 1.0, 0.0], 1.0, 1.0),
        ([0.0, 1.0, 0.0], 2.0, 1.0),
        ([0.0, 0.0, 1.0], -1.0, 1.0),
        ([0.0, 0.0, 1.0], 1.0, 1.0),
    ];
    let moments = accumulate_moments_from_pairs(&pairs, 1.0).unwrap();
    let expected_l0 = [[2.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 2.0]];
    let expected_l1 = [[0.0, 1.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 0.0]];
    let expected_l2 = [[2.0, 1.0, 0.0], [1.0, 5.0, 0.0], [0.0, 0.0, 2.0]];
    for i in 0..3 {
        for j in 0..3 {
            assert!((moments.l0[i][j] - expected_l0[i][j]).abs() < 1e-15);
            assert!((moments.l1[i][j] - expected_l1[i][j]).abs() < 1e-15);
            assert!((moments.l2[i][j] - expected_l2[i][j]).abs() < 1e-15);
        }
    }

    let sol = solve_onsager_moments(moments, 1e-12)
        .unwrap()
        .expect("L_0 is SPD");

    // -e T S = L_0^{-1} L_1 = [[-1, -1, 0], [2, 5, 0], [0, 0, 0]] / 3.
    let expected_neg_ets = [
        [-1.0 / 3.0, -1.0 / 3.0, 0.0],
        [2.0 / 3.0, 5.0 / 3.0, 0.0],
        [0.0, 0.0, 0.0],
    ];
    // T kappa_e / tau = L_2 - L_1 L_0^{-1} L_1 = [[4, -2, 0], [-2, 1, 0], [0, 0, 6]] / 3.
    let expected_tkappa = [
        [4.0 / 3.0, -2.0 / 3.0, 0.0],
        [-2.0 / 3.0, 1.0 / 3.0, 0.0],
        [0.0, 0.0, 2.0],
    ];
    for i in 0..3 {
        for j in 0..3 {
            assert!(
                (sol.x_ha[i][j] - expected_neg_ets[i][j]).abs() < 1e-14,
                "-eTS[{i}][{j}] = {} != {}",
                sol.x_ha[i][j],
                expected_neg_ets[i][j]
            );
            assert!(
                (sol.schur_k_au[i][j] - expected_tkappa[i][j]).abs() < 1e-14,
                "T*kappa_e/tau[{i}][{j}] = {} != {}",
                sol.schur_k_au[i][j],
                expected_tkappa[i][j]
            );
        }
    }
    // Explicitly verify non-symmetry of S (catches transposed L_1 L_0^-1).
    assert!((sol.x_ha[0][1] - sol.x_ha[1][0]).abs() > 0.99);
    assert!(sol.l0_solve_rel_residual < 1e-14);
    assert!(sol.schur_max_asymmetry_au < 1e-14);

    // Squared-sum kernel from pairs matches exact analytic K and preserves X bit-for-bit.
    let sol_sq = solve_onsager_from_pairs(&pairs, 1.0, 1e-12)
        .unwrap()
        .expect("L_0 is SPD");
    assert_eq!(sol_sq.x_ha, sol.x_ha);
    for (got_row, exp_row) in sol_sq.schur_k_au.iter().zip(expected_tkappa.iter()) {
        for (&got, &exp) in got_row.iter().zip(exp_row.iter()) {
            assert!((got - exp).abs() < 1e-14);
        }
    }
    assert!(sol_sq.schur_max_asymmetry_au < 1e-15);
    assert!(sol_sq.schur_min_eigenvalue_au >= -1e-15);
}

#[test]
fn squared_sum_schur_survives_severe_cancellation_and_exact_zero_shell() {
    // 1. 18-digit cancellation: delta_i = 8.0 + eps_i * 1e-8 (L_2 - L_1 X loses all 16 f64 digits).
    let base_vs = [
        [1.2, 0.3, -0.2],
        [0.4, 1.5, 0.6],
        [-0.3, 0.8, 1.3],
        [1.1, -0.9, 0.5],
        [0.2, 1.0, -1.4],
        [-0.7, -0.4, 0.9],
    ];
    let offs = [-1.5, 0.8, 2.1, -0.6, 1.2, -2.0];
    let ws = [0.18, 0.17, 0.16, 0.19, 0.15, 0.15];
    let pairs_18: Vec<_> = (0..6)
        .map(|i| (base_vs[i], 8.0 + offs[i] * 1e-8, ws[i]))
        .collect();
    let sol_sq = solve_onsager_from_pairs(&pairs_18, 1.0, 1e-12)
        .unwrap()
        .expect("L_0 is SPD");
    // True K scales as (1e-8)^2 ~ 1e-16 while L_2 ~ 1e2; squared-sum stays PSD & accurate!
    assert!(sol_sq.schur_min_eigenvalue_au > 0.0);
    assert!(sol_sq.schur_max_asymmetry_au < 1e-30);
    assert!(sol_sq.l0_solve_rel_residual < 1e-14);

    // 2. Exact single-energy shell (delta_i = const -> exact K = 0): stays PSD with ||K|| / ||L_2|| <= 1e-28.
    let pairs_zero: Vec<_> = (0..6).map(|i| (base_vs[i], 5.25, ws[i])).collect();
    let sol_zero = solve_onsager_from_pairs(&pairs_zero, 1.0, 1e-12)
        .unwrap()
        .expect("L_0 is SPD");
    let l2_norm = sol_zero
        .moments
        .l2
        .iter()
        .flatten()
        .map(|v| v * v)
        .sum::<f64>()
        .sqrt();
    let k_norm = sol_zero
        .schur_k_au
        .iter()
        .flatten()
        .map(|v| v * v)
        .sum::<f64>()
        .sqrt();
    assert!(
        k_norm / l2_norm < 1e-28,
        "k_norm/l2_norm = {}",
        k_norm / l2_norm
    );
    assert!(sol_zero.schur_min_eigenvalue_au >= 0.0);
}

#[test]
fn analytic_3d_parabolic_band_matches_fermi_dirac_integrals_and_drude_identity() {
    // 3D isotropic parabolic electron band: m* = 0.5 m_e, mu - E_c = 0.2 eV, T = 300 K.
    let m_star_au = 0.5_f64;
    let temp_k = 300.0_f64;
    let kbt_ha = kelvin_to_hartree(temp_k);
    let e_c_ha = 0.123_f64; // arbitrary energy offset to confirm shift invariance
    let mu_minus_ec_ev = 0.2_f64;
    let mu_ha = e_c_ha + mu_minus_ec_ev / HARTREE_IN_EV;

    // Cubic box a = 15.0 Bohr: BZ face |k_alpha| = pi / a = 0.2094 Bohr^-1,
    // where E_face - E_c = k^2 / (2 m*) = 0.0439 Ha ~ 1.19 eV (38.5 kBT above
    // mu, so boundary aliasing is < 2e-17), while the Fermi sphere
    // (k_F = 0.0857 Bohr^-1) and thermal shell are smoothly resolved.
    let a_bohr = 15.0_f64;
    let volume_bohr3 = a_bohr.powi(3);
    let b_inv_bohr = 2.0 * PI / a_bohr;
    let n_grid = 48usize;
    let mesh = monkhorst_pack([n_grid; 3], [0.0; 3]).unwrap();

    let pts_check: Vec<([f64; 3], f64)> = mesh.iter().map(|p| (p.fractional, p.weight)).collect();
    assert_eq!(
        validate_uniform_full_bz_mesh(&pts_check, Some([n_grid; 3]), Some([0.0; 3])).unwrap(),
        [n_grid; 3]
    );

    let config = TransportPointConfig::default();
    let mut k_data = Vec::with_capacity(mesh.len());
    for p in &mesh {
        let k_cart = p.fractional.map(|f| f * b_inv_bohr);
        let k2 = k_cart[0] * k_cart[0] + k_cart[1] * k_cart[1] + k_cart[2] * k_cart[2];
        let e0 = e_c_ha + k2 / (2.0 * m_star_au);
        let v0 = k_cart.map(|kc| kc / m_star_au);
        // Include a high-energy upper band well above mu + 20 kBT to satisfy the
        // finite-band truncation guard without contributing to the thermal integrals.
        let e1 = e_c_ha + 5.0;
        let v1 = [0.0, 0.0, 0.0];
        k_data.push(
            from_band_data(
                p.fractional,
                p.weight,
                vec![e0, e1],
                vec![v0, v1],
                config.degeneracy_tolerance_ha,
            )
            .unwrap(),
        );
    }

    let status = evaluate_transport_point_au(&k_data, volume_bohr3, mu_ha, kbt_ha, config).unwrap();
    let PointStatus::Ok(eval) = status else {
        panic!("expected Ok evaluation, got {status:?}");
    };
    let sol = eval.solution;

    // Convert to SI units.
    let sigma_over_tau_si = sol
        .moments
        .l0
        .map(|r| r.map(|v| v * SIGMA_OVER_TAU_AU_TO_SI));
    let seebeck_v_per_k = sol.x_ha.map(|r| r.map(|v| -(HARTREE_IN_EV / temp_k) * v));
    let kappa_over_tau_si = sol
        .schur_k_au
        .map(|r| r.map(|v| (T_KAPPA_OVER_TAU_AU_TO_SI / temp_k) * v));

    // Independent analytic oracle from Fermi-Dirac integrals.
    let kbt_j = BOLTZMANN_J_PER_K * temp_k;
    let eta = (mu_minus_ec_ev * ELEMENTARY_CHARGE_C) / kbt_j;
    let f12 = fermi_dirac_integral(0.5, eta);
    let f32 = fermi_dirac_integral(1.5, eta);
    let f52 = fermi_dirac_integral(2.5, eta);
    let me_kg = HBAR_J_S.powi(2) / (HARTREE_IN_JOULE * BOHR_IN_METER.powi(2));
    let m_star_kg = m_star_au * me_kg;
    let pref = (1.0 / (2.0 * PI * PI)) * (2.0 * m_star_kg * kbt_j / HBAR_J_S.powi(2)).powf(1.5);
    let n_analytic = pref * f12;
    let sigma_analytic = n_analytic * ELEMENTARY_CHARGE_C.powi(2) / m_star_kg;
    let seebeck_analytic_uv =
        -(BOLTZMANN_J_PER_K / ELEMENTARY_CHARGE_C) * ((5.0 / 3.0) * f32 / f12 - eta) * 1e6;
    let l0_a = n_analytic / m_star_kg;
    let l1_a = l0_a * kbt_j * ((5.0 / 3.0) * f32 / f12 - eta);
    let l2_a = l0_a
        * kbt_j.powi(2)
        * ((7.0 / 3.0) * f52 / f12 - (10.0 / 3.0) * eta * f32 / f12 + eta * eta);
    let kappa_analytic = (l2_a - l1_a * l1_a / l0_a) / temp_k;

    // Carrier density from BAANDI's own discrete sum -> Drude check sigma/tau = n e^2 / m*.
    let n_discrete_m3 = eval.electron_count / (volume_bohr3 * BOHR_IN_METER.powi(3));
    let sigma_drude_from_n = n_discrete_m3 * ELEMENTARY_CHARGE_C.powi(2) / m_star_kg;

    let sigma_xx = sigma_over_tau_si[0][0];
    let seebeck_xx_uv = seebeck_v_per_k[0][0] * 1e6;
    let kappa_xx = kappa_over_tau_si[0][0];

    println!(
        "3D parabolic band (N={n_grid}^3): sigma/tau={sigma_xx:.6e} S/(m*s) (analytic {sigma_analytic:.6e}, ne^2/m* {sigma_drude_from_n:.6e}); S={seebeck_xx_uv:.6} uV/K (analytic {seebeck_analytic_uv:.6}); kappa_e/tau={kappa_xx:.6e} W/(m*K*s) (analytic {kappa_analytic:.6e})"
    );

    // Check against target numbers in T1 spec and independent analytic oracle.
    assert!(
        ((sigma_xx - sigma_analytic) / sigma_analytic).abs() < 1e-4,
        "sigma/tau {sigma_xx:.6e} vs analytic {sigma_analytic:.6e}"
    );
    assert!(
        ((sigma_xx - sigma_drude_from_n) / sigma_drude_from_n).abs() < 1e-4,
        "sigma/tau {sigma_xx:.6e} vs n e^2 / m* {sigma_drude_from_n:.6e}"
    );
    assert!(
        (seebeck_xx_uv - (-53.248_258)).abs() < 0.01,
        "S = {seebeck_xx_uv:.6} uV/K"
    );
    assert!(
        ((seebeck_xx_uv - seebeck_analytic_uv) / seebeck_analytic_uv).abs() < 1e-4,
        "S {seebeck_xx_uv:.6} vs analytic {seebeck_analytic_uv:.6}"
    );
    assert!(
        ((kappa_xx - kappa_analytic) / kappa_analytic).abs() < 1e-4,
        "kappa_e/tau {kappa_xx:.6e} vs analytic {kappa_analytic:.6e}"
    );

    // Isotropy check: diagonal entries equal, off-diagonals ~ 0.
    for i in 0..3 {
        assert!(((sigma_over_tau_si[i][i] - sigma_xx) / sigma_xx).abs() < 1e-13);
        assert!(
            ((seebeck_v_per_k[i][i] - seebeck_v_per_k[0][0]) / seebeck_v_per_k[0][0]).abs() < 1e-13
        );
        assert!(((kappa_over_tau_si[i][i] - kappa_xx) / kappa_xx).abs() < 1e-13);
        for j in 0..3 {
            if i != j {
                assert!(sigma_over_tau_si[i][j].abs() / sigma_xx < 1e-13);
                assert!(seebeck_v_per_k[i][j].abs() / seebeck_v_per_k[0][0].abs() < 1e-13);
                assert!(kappa_over_tau_si[i][j].abs() / kappa_xx < 1e-13);
            }
        }
    }
}

#[test]
fn guards_reject_kpath_reduced_mesh_insufficient_bands_degeneracy_and_singular_l0() {
    // 1. Reject band-plot k-path (zero weights).
    let kpath_zero = [
        ([0.0, 0.0, 0.0], 0.0),
        ([0.25, 0.0, 0.0], 0.0),
        ([0.5, 0.0, 0.0], 0.0),
    ];
    assert!(validate_uniform_full_bz_mesh(&kpath_zero, None, None).is_err());

    // 2. Reject 1D k-path even if given artificial equal weights summing to 1.
    let kpath_1d = [
        ([0.0, 0.0, 0.0], 0.25),
        ([0.1, 0.0, 0.0], 0.25),
        ([0.2, 0.0, 0.0], 0.25),
        ([0.3, 0.0, 0.0], 0.25),
    ];
    assert!(validate_uniform_full_bz_mesh(&kpath_1d, None, None).is_err());

    // 3. Reject multi-segment k-path Gamma -> X -> M with equal weights.
    let kpath_seg = [
        ([0.0, 0.0, 0.0], 0.25),
        ([0.25, 0.0, 0.0], 0.25),
        ([0.5, 0.0, 0.0], 0.25),
        ([0.5, 0.25, 0.0], 0.25),
    ];
    assert!(validate_uniform_full_bz_mesh(&kpath_seg, None, None).is_err());

    // 4. Reject time-reversal symmetry-reduced k-mesh.
    let full = monkhorst_pack([4, 4, 4], [0.0; 3]).unwrap();
    let reduced = reduce_time_reversal(&full).unwrap();
    let reduced_pts: Vec<([f64; 3], f64)> =
        reduced.iter().map(|p| (p.fractional, p.weight)).collect();
    assert!(validate_uniform_full_bz_mesh(&reduced_pts, None, None).is_err());

    // 5. Reject unnormalized weights.
    let mut bad_w: Vec<([f64; 3], f64)> = full.iter().map(|p| (p.fractional, p.weight)).collect();
    bad_w[0].1 *= 1.01;
    assert!(validate_uniform_full_bz_mesh(&bad_w, None, None).is_err());

    // Helper for small 2x2x2 mesh checks.
    let mesh2 = monkhorst_pack([2, 2, 2], [0.0; 3]).unwrap();
    let kbt_ha = kelvin_to_hartree(300.0);
    let cfg = TransportPointConfig::default();

    // 6. Insufficient bands above mu.
    let low_top: Vec<_> = mesh2
        .iter()
        .map(|p| {
            from_band_data(
                p.fractional,
                p.weight,
                vec![-0.1, 0.005],
                vec![[0.5, 0.0, 0.0], [0.5, 0.5, 0.5]],
                cfg.degeneracy_tolerance_ha,
            )
            .unwrap()
        })
        .collect();
    let st = evaluate_transport_point_au(&low_top, 100.0, 0.0, kbt_ha, cfg).unwrap();
    assert!(matches!(st, PointStatus::InsufficientBands(_)), "{st:?}");

    // 7. Transport-significant degeneracy near mu is rejected with diagnostic.
    let deg_active: Vec<_> = mesh2
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let v = match i % 3 {
                0 => [1.0, 0.0, 0.0],
                1 => [0.0, 1.0, 0.0],
                _ => [0.0, 0.0, 1.0],
            };
            from_band_data(
                p.fractional,
                p.weight,
                vec![-0.5, 0.0, 1e-6, 1.0],
                vec![[0.0; 3], v, [0.2, 0.3, 0.4], [0.0; 3]],
                cfg.degeneracy_tolerance_ha,
            )
            .unwrap()
        })
        .collect();
    let st = evaluate_transport_point_au(&deg_active, 100.0, 0.0, kbt_ha, cfg).unwrap();
    assert!(matches!(st, PointStatus::DegenerateStates(_)), "{st:?}");

    // 8. Thermally inactive deep-core / high-empty degeneracy (like Na 2p at -25 eV)
    //    does NOT trigger a false positive when active conduction band is non-degenerate.
    let deg_inactive: Vec<_> = mesh2
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let v = match i % 3 {
                0 => [1.0, 0.0, 0.0],
                1 => [0.0, 1.0, 0.0],
                _ => [0.0, 0.0, 1.0],
            };
            from_band_data(
                p.fractional,
                p.weight,
                vec![-1.0, -1.0, 0.0, 1.0, 1.0],
                vec![[0.1; 3], [0.2; 3], v, [0.3; 3], [0.4; 3]],
                cfg.degeneracy_tolerance_ha,
            )
            .unwrap()
        })
        .collect();
    let st = evaluate_transport_point_au(&deg_inactive, 100.0, 0.0, kbt_ha, cfg).unwrap();
    assert!(matches!(st, PointStatus::Ok(_)), "{st:?}");

    // 9. Singular L_0 (zero velocity along z => rank 2) returns SingularL0.
    let rank2: Vec<_> = mesh2
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let v = if i % 2 == 0 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            from_band_data(
                p.fractional,
                p.weight,
                vec![0.0, 1.0],
                vec![v, [0.0; 3]],
                cfg.degeneracy_tolerance_ha,
            )
            .unwrap()
        })
        .collect();
    let st = evaluate_transport_point_au(&rank2, 100.0, 0.0, kbt_ha, cfg).unwrap();
    assert!(matches!(st, PointStatus::SingularL0(_)), "{st:?}");
}

#[test]
fn tricubic_hermite_recovers_3d_parabolic_continuum_from_coarse_mesh() {
    // Same 300 K parabolic conduction band (m* = 0.5 m_e, mu - E_c = 0.2 eV) on
    // a coarse 12^3 mesh where direct summation has large discretization error,
    // while periodic tricubic Hermite (sub=6) recovers the analytic continuum
    // to < 1e-3 relative accuracy!
    let temp_k = 300.0;
    let kbt_ha = kelvin_to_hartree(temp_k);
    let m_star_au = 0.5;
    let mu_minus_ec_ev = 0.2;
    let ec_ha = 0.10;
    let mu_ha = ec_ha + mu_minus_ec_ev / HARTREE_IN_EV;
    let a_bohr = 15.0_f64;
    let volume_bohr3 = a_bohr.powi(3);
    let lattice_cols = [[a_bohr, 0.0, 0.0], [0.0, a_bohr, 0.0], [0.0, 0.0, a_bohr]];
    let b_len = 2.0 * PI / a_bohr;

    let n_grid = 8usize;
    let mesh = monkhorst_pack([n_grid, n_grid, n_grid], [0.0, 0.0, 0.0]).unwrap();
    let cfg = TransportPointConfig::default();
    let mut k_data = Vec::with_capacity(mesh.len());
    for kp in &mesh {
        let mut kc = [0.0; 3];
        for (a, &f) in kp.fractional.iter().enumerate() {
            let mut fs = f.rem_euclid(1.0);
            if fs >= 0.5 {
                fs -= 1.0;
            }
            kc[a] = fs * b_len;
        }
        let k2 = kc[0] * kc[0] + kc[1] * kc[1] + kc[2] * kc[2];
        let e0 = ec_ha + k2 / (2.0 * m_star_au);
        let v0 = [kc[0] / m_star_au, kc[1] / m_star_au, kc[2] / m_star_au];
        k_data.push(
            from_band_data(
                kp.fractional,
                kp.weight,
                vec![e0, e0.max(mu_ha) + 40.0 * kbt_ha],
                vec![v0, [0.0; 3]],
                cfg.degeneracy_tolerance_ha,
            )
            .unwrap(),
        );
    }

    let grid = TricubicHermiteGrid::from_uniform_mesh([n_grid; 3], lattice_cols, &k_data).unwrap();
    let PointStatus::Ok(eval) = grid
        .evaluate_point_au(&k_data, volume_bohr3, mu_ha, kbt_ha, 6, cfg)
        .unwrap()
    else {
        panic!("expected Ok from tricubic Hermite parabolic evaluation");
    };
    let sol = eval.solution;
    let sigma_xx = sol.moments.l0[0][0] * SIGMA_OVER_TAU_AU_TO_SI;
    let seebeck_xx_uv = -(HARTREE_IN_EV / temp_k) * sol.x_ha[0][0] * 1e6;
    let kappa_xx = sol.schur_k_au[0][0] * (T_KAPPA_OVER_TAU_AU_TO_SI / temp_k);

    let kbt_j = BOLTZMANN_J_PER_K * temp_k;
    let eta = (mu_minus_ec_ev * ELEMENTARY_CHARGE_C) / kbt_j;
    let f12 = fermi_dirac_integral(0.5, eta);
    let f32 = fermi_dirac_integral(1.5, eta);
    let f52 = fermi_dirac_integral(2.5, eta);
    let me_kg = HBAR_J_S.powi(2) / (HARTREE_IN_JOULE * BOHR_IN_METER.powi(2));
    let m_star_kg = m_star_au * me_kg;
    let pref = (1.0 / (2.0 * PI * PI)) * (2.0 * m_star_kg * kbt_j / HBAR_J_S.powi(2)).powf(1.5);
    let n_a = pref * f12;
    let sigma_a = n_a * ELEMENTARY_CHARGE_C.powi(2) / m_star_kg;
    let seebeck_a_uv =
        -(BOLTZMANN_J_PER_K / ELEMENTARY_CHARGE_C) * ((5.0 / 3.0) * f32 / f12 - eta) * 1e6;
    let l0_a = n_a / m_star_kg;
    let l1_a = l0_a * kbt_j * ((5.0 / 3.0) * f32 / f12 - eta);
    let l2_a = l0_a
        * kbt_j.powi(2)
        * ((7.0 / 3.0) * f52 / f12 - (10.0 / 3.0) * eta * f32 / f12 + eta * eta);
    let kappa_a = (l2_a - l1_a * l1_a / l0_a) / temp_k;

    assert!(
        ((sigma_xx - sigma_a) / sigma_a).abs() < 1e-3,
        "Hermite 12^3 sigma {sigma_xx:.6e} vs analytic {sigma_a:.6e}"
    );
    assert!(
        (seebeck_xx_uv - seebeck_a_uv).abs() < 0.05,
        "Hermite 12^3 S {seebeck_xx_uv:.6} vs analytic {seebeck_a_uv:.6}"
    );
    assert!(
        ((kappa_xx - kappa_a) / kappa_a).abs() < 1e-3,
        "Hermite 12^3 kappa {kappa_xx:.6e} vs analytic {kappa_a:.6e}"
    );
    assert!(sol.schur_min_eigenvalue_au > 0.0);
}

#[test]
fn tricubic_hermite_exact_nodal_and_heldout_nonorthogonal_lattice() {
    // Non-orthogonal BCC primitive lattice (matches Na geometry) with smooth
    // periodic band E(k_frac) = -0.2*(cos 2pi u + cos 2pi v + cos 2pi w)
    //                           -0.06*cos(2pi(u - v)) + 0.04*sin(2pi(v + w)).
    let a = 3.992_f64;
    let lattice_cols = [[-a, a, a], [a, -a, a], [a, a, -a]];
    let exact_ev = |f: [f64; 3]| -> (f64, [f64; 3]) {
        let [u, v, w] = [2.0 * PI * f[0], 2.0 * PI * f[1], 2.0 * PI * f[2]];
        let e = -0.2 * (u.cos() + v.cos() + w.cos()) - 0.06 * (u - v).cos() + 0.04 * (v + w).sin();
        // Fractional gradient dE / d(f_0, f_1, f_2)
        let gf = [
            2.0 * PI * (0.2 * u.sin() + 0.06 * (u - v).sin()),
            2.0 * PI * (0.2 * v.sin() - 0.06 * (u - v).sin() + 0.04 * (v + w).cos()),
            2.0 * PI * (0.2 * w.sin() + 0.04 * (v + w).cos()),
        ];
        // v_cart = (A / 2pi) * g_frac
        let inv_2pi = 1.0 / (2.0 * PI);
        let mut vc = [0.0; 3];
        for c in 0..3 {
            vc[c] = (lattice_cols[0][c] * gf[0]
                + lattice_cols[1][c] * gf[1]
                + lattice_cols[2][c] * gf[2])
                * inv_2pi;
        }
        (e, vc)
    };

    let build_grid = |n: usize| {
        let mesh = monkhorst_pack([n, n, n], [0.0, 0.0, 0.0]).unwrap();
        let kd: Vec<_> = mesh
            .iter()
            .map(|kp| {
                let (e, v) = exact_ev(kp.fractional);
                from_band_data(kp.fractional, kp.weight, vec![e], vec![v], 1e-5).unwrap()
            })
            .collect();
        (
            TricubicHermiteGrid::from_uniform_mesh([n; 3], lattice_cols, &kd).unwrap(),
            kd,
        )
    };

    let (g8, kd8) = build_grid(8);
    let (g16, _) = build_grid(16);

    // 1. Exact nodal reproduction on 8^3.
    for kp in &kd8 {
        let (ep, vp) = g8.eval_at_fractional(kp.fractional, 0).unwrap();
        assert!((ep - kp.eigenvalues_ha[0]).abs() < 1e-14);
        for (&v_got, &v_exp) in vp.iter().zip(kp.velocities_au[0].iter()) {
            assert!((v_got - v_exp).abs() < 1e-13);
        }
    }

    // 2. Held-out midpoint accuracy shrinks sharply from 8^3 to 16^3.
    let probe = [0.1875, 0.3125, 0.4375];
    let (e_ref, v_ref) = exact_ev(probe);
    let (e8, v8) = g8.eval_at_fractional(probe, 0).unwrap();
    let (e16, v16) = g16.eval_at_fractional(probe, 0).unwrap();
    let err_e8 = (e8 - e_ref).abs();
    let err_e16 = (e16 - e_ref).abs();
    let err_v8 = (0..3)
        .map(|c| (v8[c] - v_ref[c]).powi(2))
        .sum::<f64>()
        .sqrt();
    let err_v16 = (0..3)
        .map(|c| (v16[c] - v_ref[c]).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(err_e16 < 1e-5, "16^3 held-out E err = {err_e16:.3e}");
    assert!(err_v16 < 5e-4, "16^3 held-out v err = {err_v16:.3e}");
    assert!(
        err_e16 < err_e8 / 8.0 && err_v16 < err_v8 / 4.0,
        "expected rapid refinement: E {err_e8:.3e} -> {err_e16:.3e}, v {err_v8:.3e} -> {err_v16:.3e}"
    );

    // 3. Invalid inputs fail closed.
    assert!(
        g8.evaluate_point_au(&kd8, 100.0, 0.0, 1e-3, 0, TransportPointConfig::default())
            .is_err()
    );
    assert!(TricubicHermiteGrid::from_uniform_mesh([1, 2, 2], lattice_cols, &kd8).is_err());
}

#[test]
fn deep_insulator_gap_reports_singular_l0_rather_than_degenerate_abort() {
    // Insulator with 3-fold degenerate VBM at 0.0 Ha and wide gap (CBM at 0.20 Ha ~ 5.4 eV):
    // - Deep mid-gap mu = 0.09 Ha (~95 k_B T from VBM, ~116 k_B T from CBM at 300 K):
    //   physically zero carriers => point-level SingularL0 (not whole-run DegenerateStates).
    // - Near-VBM p-type mu = 0.005 Ha (~5.3 k_B T from VBM):
    //   thermally active degenerate VBM => DegenerateStates abort.
    let mesh2 = monkhorst_pack([2, 2, 2], [0.0; 3]).unwrap();
    let kbt_ha = kelvin_to_hartree(300.0);
    let cfg = TransportPointConfig::default();
    let insulator: Vec<_> = mesh2
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let v = match i % 3 {
                0 => [0.4, 0.0, 0.0],
                1 => [0.0, 0.4, 0.0],
                _ => [0.0, 0.0, 0.4],
            };
            from_band_data(
                p.fractional,
                p.weight,
                vec![0.0, 0.0, 0.0, 0.20, 0.80],
                vec![v, [0.1, 0.2, 0.3], [0.3, 0.2, 0.1], v, [0.0; 3]],
                cfg.degeneracy_tolerance_ha,
            )
            .unwrap()
        })
        .collect();
    let deep_gap = evaluate_transport_point_au(&insulator, 100.0, 0.09, kbt_ha, cfg).unwrap();
    assert!(
        matches!(deep_gap, PointStatus::SingularL0(_)),
        "expected deep-gap SingularL0, got {deep_gap:?}"
    );
    let near_vbm = evaluate_transport_point_au(&insulator, 100.0, 0.005, kbt_ha, cfg).unwrap();
    assert!(
        matches!(near_vbm, PointStatus::DegenerateStates(_)),
        "expected near-VBM DegenerateStates, got {near_vbm:?}"
    );
}

#[test]
fn tricubic_hermite_unpruned_catches_derivative_overshoot_band_and_cell_counterexamples() {
    use dft_response::transport::{fermi_dirac, minus_df_de_au};

    // Counterexamples to nodal/corner energy pruning:
    //   1. Whole-band overshoot: (E(t) - mu) / kBT = 70 - 320 * t * (1 - t)
    //      (nodal +70, derivatives -320/+320, midpoint -10 — crosses mu twice).
    //   2. Cell-level overshoot: (E(t) - mu) / kBT = 50 - 240 * t * (1 - t)
    //      (nodal +50, derivatives -240/+240, midpoint -10 — below +60 band cutoff
    //       but above +45 cell cutoff).
    // Both must match an independent unpruned `eval_at_fractional` reference on
    // `electron_count` AND all 9 entries of `L_0, L_1, L_2` (not just Seebeck).
    let kbt = kelvin_to_hartree(300.0);
    let mu = 0.0_f64;
    let a = 2.0 * PI;
    let lattice = [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]];
    let vol = a.powi(3);
    let sub = 8usize;

    for (label, c_end, slope_end, expected_mid_kt) in [
        ("whole_band_70_276", 70.0_f64, 276.0_f64, 1.0_f64),
        ("cell_level_50_196", 50.0_f64, 196.0_f64, 1.0_f64),
    ] {
        let mut kd = Vec::with_capacity(8);
        for ix in 0..2 {
            for iy in 0..2 {
                for iz in 0..2 {
                    let df_du = if ix == 0 {
                        -slope_end * kbt
                    } else {
                        slope_end * kbt
                    };
                    kd.push(
                        from_band_data(
                            [ix as f64 / 2.0, iy as f64 / 2.0, iz as f64 / 2.0],
                            1.0 / 8.0,
                            vec![mu - 12.0 * kbt, mu + c_end * kbt, mu + 200.0 * kbt],
                            vec![[0.002, 0.0025, 0.003], [2.0 * df_du, 0.0, 0.0], [0.0; 3]],
                            1e-5,
                        )
                        .unwrap(),
                    );
                }
            }
        }
        let grid = TricubicHermiteGrid::from_uniform_mesh([2, 2, 2], lattice, &kd).unwrap();

        // Confirm the embedded polynomial dips to +1 kBT at midpoint t = 0.5
        // (thermally active near mu while remaining strictly above band 0 at -2 kBT).
        let (e_mid, _) = grid.eval_at_fractional([0.25, 0.0, 0.0], 1).unwrap();
        assert!(
            ((e_mid - mu) / kbt - expected_mid_kt).abs() < 1e-11,
            "{label}: unexpected midpoint {}",
            (e_mid - mu) / kbt
        );

        let PointStatus::Ok(got) = grid
            .evaluate_point_au(&kd, vol, mu, kbt, sub, TransportPointConfig::default())
            .unwrap()
        else {
            panic!("{label}: expected Ok evaluation");
        };

        // Independent unpruned reference via `eval_at_fractional` over every band & sub-point.
        let total_sub = ((2 * sub) * (2 * sub) * (2 * sub)) as f64;
        let w_sub = 1.0 / total_sub;
        let mut ref_pairs = Vec::new();
        let mut ref_ne = 0.0_f64;
        let mut ref_ne_comp = 0.0_f64;
        for b in 0..3 {
            for ix in 0..2 {
                for q in 0..sub {
                    let fx = (ix as f64 + (q as f64 + 0.5) / sub as f64) / 2.0;
                    for iy in 0..2 {
                        for r in 0..sub {
                            let fy = (iy as f64 + (r as f64 + 0.5) / sub as f64) / 2.0;
                            for iz in 0..2 {
                                for s in 0..sub {
                                    let fz = (iz as f64 + (s as f64 + 0.5) / sub as f64) / 2.0;
                                    let (e, v) = grid.eval_at_fractional([fx, fy, fz], b).unwrap();
                                    let de = e - mu;
                                    let term = 2.0 * fermi_dirac(de, kbt) / total_sub;
                                    let y = term - ref_ne_comp;
                                    let t = ref_ne + y;
                                    ref_ne_comp = (t - ref_ne) - y;
                                    ref_ne = t;
                                    let df = minus_df_de_au(de, kbt);
                                    if df > 0.0 {
                                        ref_pairs.push((v, de, w_sub * df));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let ref_sol = solve_onsager_from_pairs(&ref_pairs, 2.0 / vol, 1e-12)
            .unwrap()
            .unwrap();

        // Measure band-0 background contribution alone, then confirm the overshoot
        // band (band 1) contributes > 2x background on top of it.
        let mut bg_pairs = Vec::new();
        for ix in 0..2 {
            for q in 0..sub {
                let fx = (ix as f64 + (q as f64 + 0.5) / sub as f64) / 2.0;
                for iy in 0..2 {
                    for r in 0..sub {
                        let fy = (iy as f64 + (r as f64 + 0.5) / sub as f64) / 2.0;
                        for iz in 0..2 {
                            for s in 0..sub {
                                let fz = (iz as f64 + (s as f64 + 0.5) / sub as f64) / 2.0;
                                let (e, v) = grid.eval_at_fractional([fx, fy, fz], 0).unwrap();
                                let de = e - mu;
                                let df = minus_df_de_au(de, kbt);
                                if df > 0.0 {
                                    bg_pairs.push((v, de, w_sub * df));
                                }
                            }
                        }
                    }
                }
            }
        }
        let bg_sol = solve_onsager_from_pairs(&bg_pairs, 2.0 / vol, 1e-12)
            .unwrap()
            .unwrap();
        assert!(
            got.solution.moments.l0[0][0] > 3.0 * bg_sol.moments.l0[0][0],
            "{label}: overshoot band was missed! L0_xx={:.3e} vs bg={:.3e}",
            got.solution.moments.l0[0][0],
            bg_sol.moments.l0[0][0]
        );
        assert!(
            (got.electron_count - ref_ne).abs() <= 1e-13 * ref_ne.abs().max(1.0),
            "{label}: electron_count got={} ref={}",
            got.electron_count,
            ref_ne
        );
        for (mname, got_m, ref_m) in [
            ("L0", got.solution.moments.l0, ref_sol.moments.l0),
            ("L1", got.solution.moments.l1, ref_sol.moments.l1),
            ("L2", got.solution.moments.l2, ref_sol.moments.l2),
        ] {
            let scale = ref_m
                .iter()
                .flatten()
                .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
                .max(1e-30);
            for i in 0..3 {
                for j in 0..3 {
                    assert!(
                        (got_m[i][j] - ref_m[i][j]).abs() <= 1e-12 * scale,
                        "{label} {mname}[{i}][{j}]: got={:.6e} ref={:.6e}",
                        got_m[i][j],
                        ref_m[i][j]
                    );
                }
            }
        }
    }
}

#[test]
fn tricubic_hermite_bypasses_nodal_deep_gap_cutoff_and_keeps_genuine_deep_gap_singular() {
    use dft_response::transport::{fermi_dirac, minus_df_de_au};

    // Counterexample to applying a nodal deep-gap cutoff before Hermite integration:
    //   (E(tx, ty, tz) - mu) / kBT = 90 - (400/3) * (tx(1-tx) + ty(1-ty) + tz(1-tz))
    // Nodal energies are all >= +90 kBT (nodal max thermal activity ~ 2.7e-35 < 1e-30),
    // so direct quadrature sees a deep gap and returns SingularL0.
    // Yet the single smooth 3D band dips to -10 kBT at the cell center (0.5, 0.5, 0.5)
    // with isotropic full-rank SPD L_0 and no crossing with the upper band at +250 kBT.
    let kbt = kelvin_to_hartree(300.0);
    let mu = 0.0_f64;
    let a = 2.0 * PI;
    let lattice = [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]];
    let vol = a.powi(3);
    let sub = 8usize;
    let cfg = TransportPointConfig::default();

    let mut kd = Vec::with_capacity(8);
    let slope_axis = (400.0 / 3.0) * kbt;
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let dx = if ix == 0 { -slope_axis } else { slope_axis };
                let dy = if iy == 0 { -slope_axis } else { slope_axis };
                let dz = if iz == 0 { -slope_axis } else { slope_axis };
                kd.push(
                    from_band_data(
                        [ix as f64 / 2.0, iy as f64 / 2.0, iz as f64 / 2.0],
                        1.0 / 8.0,
                        vec![mu + 90.0 * kbt, mu + 250.0 * kbt],
                        vec![[2.0 * dx, 2.0 * dy, 2.0 * dz], [0.0; 3]],
                        cfg.degeneracy_tolerance_ha,
                    )
                    .unwrap(),
                );
            }
        }
    }

    // 1. Direct quadrature sees only +90 kBT nodes -> SingularL0 (deep-gap guard works for direct).
    let direct_st = evaluate_transport_point_au(&kd, vol, mu, kbt, cfg).unwrap();
    assert!(
        matches!(direct_st, PointStatus::SingularL0(_)),
        "expected direct mode SingularL0 on +90 kBT nodes, got {direct_st:?}"
    );

    // 2. Hermite quadrature MUST NOT be rejected by the nodal deep-gap guard:
    //    it reaches integration, yields full-rank SPD L_0, and matches an independent
    //    unpruned reference on electron_count and all entries of L_0, L_1, L_2.
    let grid = TricubicHermiteGrid::from_uniform_mesh([2, 2, 2], lattice, &kd).unwrap();
    let (e_mid, _) = grid.eval_at_fractional([0.25, 0.25, 0.25], 0).unwrap();
    assert!(((e_mid - mu) / kbt - (-10.0)).abs() < 1e-11);

    let PointStatus::Ok(got) = grid.evaluate_point_au(&kd, vol, mu, kbt, sub, cfg).unwrap() else {
        panic!("Hermite was spuriously rejected by nodal deep-gap guard!");
    };
    assert!(
        got.solution.l0_min_eigenvalue_au > 5e-5,
        "expected substantial SPD L_0, got min_eig={:.3e}",
        got.solution.l0_min_eigenvalue_au
    );

    let w_sub = 1.0 / ((2 * sub) * (2 * sub) * (2 * sub)) as f64;
    let mut ref_pairs = Vec::new();
    let mut ref_ne = 0.0_f64;
    for b in 0..2 {
        for ix in 0..2 {
            for q in 0..sub {
                let fx = (ix as f64 + (q as f64 + 0.5) / sub as f64) / 2.0;
                for iy in 0..2 {
                    for r in 0..sub {
                        let fy = (iy as f64 + (r as f64 + 0.5) / sub as f64) / 2.0;
                        for iz in 0..2 {
                            for s in 0..sub {
                                let fz = (iz as f64 + (s as f64 + 0.5) / sub as f64) / 2.0;
                                let (e, v) = grid.eval_at_fractional([fx, fy, fz], b).unwrap();
                                let de = e - mu;
                                ref_ne += 2.0 * w_sub * fermi_dirac(de, kbt);
                                let df = minus_df_de_au(de, kbt);
                                if df > 0.0 {
                                    ref_pairs.push((v, de, w_sub * df));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let ref_sol = solve_onsager_from_pairs(&ref_pairs, 2.0 / vol, 1e-12)
        .unwrap()
        .unwrap();
    assert!((got.electron_count - ref_ne).abs() <= 1e-13 * ref_ne.abs().max(1.0));
    for (mname, got_m, ref_m) in [
        ("L0", got.solution.moments.l0, ref_sol.moments.l0),
        ("L1", got.solution.moments.l1, ref_sol.moments.l1),
        ("L2", got.solution.moments.l2, ref_sol.moments.l2),
    ] {
        let scale = ref_m
            .iter()
            .flatten()
            .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
            .max(1e-30);
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (got_m[i][j] - ref_m[i][j]).abs() <= 1e-12 * scale,
                    "90/-400 {mname}[{i}][{j}]: got={:.6e} ref={:.6e}",
                    got_m[i][j],
                    ref_m[i][j]
                );
            }
        }
    }

    // 3. Genuine deep-gap control (degenerate flat valence bands at -90 kBT,
    //    flat conduction band at +90 kBT, zero slopes everywhere): Hermite must
    //    report point-level SingularL0 rather than DegenerateStates or Ok.
    let mut deep_kd = Vec::with_capacity(8);
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                deep_kd.push(
                    from_band_data(
                        [ix as f64 / 2.0, iy as f64 / 2.0, iz as f64 / 2.0],
                        1.0 / 8.0,
                        vec![
                            mu - 90.0 * kbt,
                            mu - 90.0 * kbt,
                            mu + 90.0 * kbt,
                            mu + 250.0 * kbt,
                        ],
                        vec![[0.0; 3]; 4],
                        cfg.degeneracy_tolerance_ha,
                    )
                    .unwrap(),
                );
            }
        }
    }
    let deep_grid = TricubicHermiteGrid::from_uniform_mesh([2, 2, 2], lattice, &deep_kd).unwrap();
    let deep_st = deep_grid
        .evaluate_point_au(&deep_kd, vol, mu, kbt, 4, cfg)
        .unwrap();
    assert!(
        matches!(deep_st, PointStatus::SingularL0(_)),
        "expected genuine deep-gap SingularL0 in Hermite mode, got {deep_st:?}"
    );
}

#[test]
fn tricubic_hermite_fermi_root_achieves_charge_neutrality_at_zero_offset() {
    use dft_response::transport::fermi_dirac;

    // Coarse 4^3 periodic 3D tight-binding band at 300 K with target N_e = 0.8 e-/cell:
    // Nodal Fermi root differs substantially from the Hermite subgrid root (> 5 meV,
    // leaving a large carrier-count residual if the nodal root is fed into Hermite).
    // Solving with `TricubicHermiteGrid::solve_fermi_level_ha` closes charge neutrality
    // under Hermite quadrature to <= 1e-11 at zero mu offset.
    let kbt = kelvin_to_hartree(300.0);
    let a = 6.0_f64;
    let lattice = [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]];
    let vol = a.powi(3);
    let n = 4usize;
    let sub = 8usize;
    let target_ne = 0.8_f64;

    let mesh = monkhorst_pack([n, n, n], [0.0, 0.0, 0.0]).unwrap();
    let kd: Vec<_> = mesh
        .iter()
        .map(|kp| {
            let [u, v, w] = kp.fractional.map(|f| 2.0 * PI * f);
            let e0 = -0.05 * (u.cos() + v.cos() + w.cos());
            // v_cart = (a / 2pi) * dE/dk_frac = a * 0.05 * sin(2pi f)
            let v0 = [a * 0.05 * u.sin(), a * 0.05 * v.sin(), a * 0.05 * w.sin()];
            from_band_data(
                kp.fractional,
                kp.weight,
                vec![e0, 0.5],
                vec![v0, [0.0; 3]],
                1e-5,
            )
            .unwrap()
        })
        .collect();

    // 1. Solve nodal Fermi root by bisection for comparison.
    let mut lo = -0.5_f64;
    let mut hi = 0.5_f64;
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        let ne_nodal: f64 = kd
            .iter()
            .flat_map(|p| {
                p.eigenvalues_ha
                    .iter()
                    .map(move |&e| 2.0 * p.weight * fermi_dirac(e - mid, kbt))
            })
            .sum();
        if ne_nodal < target_ne {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mu_nodal = 0.5 * (lo + hi);

    let grid = TricubicHermiteGrid::from_uniform_mesh([n; 3], lattice, &kd).unwrap();
    let (ne_hermite_at_nodal, _) = grid.electron_count_and_dn_dmu(mu_nodal, kbt, sub).unwrap();
    assert!(
        (ne_hermite_at_nodal - target_ne).abs() > 1e-3,
        "fixture should separate nodal and Hermite roots (got {ne_hermite_at_nodal})"
    );

    // 2. Solve Hermite Fermi root and verify zero-offset charge neutrality <= 1e-11.
    let mu_hermite = grid.solve_fermi_level_ha(target_ne, kbt, sub).unwrap();
    let PointStatus::Ok(eval) = grid
        .evaluate_point_au(
            &kd,
            vol,
            mu_hermite,
            kbt,
            sub,
            TransportPointConfig::default(),
        )
        .unwrap()
    else {
        panic!("expected Ok at Hermite Fermi root");
    };
    assert!(
        (eval.electron_count - target_ne).abs() <= 1e-11,
        "charge-neutrality residual too large: got {}, target {}, diff {:.3e}",
        eval.electron_count,
        target_ne,
        (eval.electron_count - target_ne).abs()
    );
}

#[test]
fn tricubic_hermite_internal_crossing_fermi_quadrature_and_top_headroom() {
    use dft_response::transport::fermi_dirac;

    // 1. Lower-band synthetic interior pocket (non-crossing):
    //    All nodal energies of band 0 lie at +90 kBT, while derivative overshoot
    //    dips band 0 to -10 kBT at the cell center (band 1 flat at +250 kBT).
    //    Verify that `solve_fermi_level_ha` and `evaluate_point_au` BOTH use the
    //    unpruned Hermite quadrature for target_ne = 0.5 (unlike nodal direct mode).
    let kbt = kelvin_to_hartree(300.0);
    let a = 2.0 * PI;
    let lattice = [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]];
    let vol = a.powi(3);
    let sub = 6usize;
    let cfg = TransportPointConfig::default();
    let target_ne = 0.15_f64;

    let mut kd = Vec::with_capacity(8);
    let slope_axis = (400.0 / 3.0) * kbt;
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let dx = if ix == 0 { -slope_axis } else { slope_axis };
                let dy = if iy == 0 { -slope_axis } else { slope_axis };
                let dz = if iz == 0 { -slope_axis } else { slope_axis };
                kd.push(
                    from_band_data(
                        [ix as f64 / 2.0, iy as f64 / 2.0, iz as f64 / 2.0],
                        1.0 / 8.0,
                        vec![90.0 * kbt, 250.0 * kbt],
                        vec![[2.0 * dx, 2.0 * dy, 2.0 * dz], [0.0; 3]],
                        cfg.degeneracy_tolerance_ha,
                    )
                    .unwrap(),
                );
            }
        }
    }

    let grid = TricubicHermiteGrid::from_uniform_mesh([2, 2, 2], lattice, &kd).unwrap();
    let mu_hermite = grid.solve_fermi_level_ha(target_ne, kbt, sub).unwrap();
    assert!(
        mu_hermite / kbt < 50.0,
        "Hermite Fermi root failed to track interior crossing: mu/kBT = {:.3}",
        mu_hermite / kbt
    );
    let ne_nodal_at_hermite: f64 = kd
        .iter()
        .flat_map(|p| {
            p.eigenvalues_ha
                .iter()
                .map(move |&e| 2.0 * p.weight * fermi_dirac(e - mu_hermite, kbt))
        })
        .sum();
    assert!(
        ne_nodal_at_hermite < 1e-10,
        "nodal electron count at Hermite root should be ~0, got {ne_nodal_at_hermite:.3e}"
    );
    let PointStatus::Ok(eval) = grid
        .evaluate_point_au(&kd, vol, mu_hermite, kbt, sub, cfg)
        .unwrap()
    else {
        panic!("expected Ok at Hermite Fermi root for internal crossing");
    };
    assert!(
        (eval.electron_count - target_ne).abs() <= 1e-12,
        "internal-crossing Fermi charge conservation failed: got {}, target {}, diff {:.3e}",
        eval.electron_count,
        target_ne,
        (eval.electron_count - target_ne).abs()
    );

    // 2. Top-band internal crossing:
    //    Top band has nodal energy +90 kBT (far above mu + 12 kBT), yet dips to
    //    0 kBT inside the cell via derivative overshoot. Hermite headroom guard
    //    must detect this interior top-band drop as InsufficientBands instead of Ok.
    let mut top_dip_kd = Vec::with_capacity(8);
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let dx = if ix == 0 { -360.0 * kbt } else { 360.0 * kbt };
                let dy = if iy == 0 { -360.0 * kbt } else { 360.0 * kbt };
                let dz = if iz == 0 { -360.0 * kbt } else { 360.0 * kbt };
                top_dip_kd.push(
                    from_band_data(
                        [ix as f64 / 2.0, iy as f64 / 2.0, iz as f64 / 2.0],
                        1.0 / 8.0,
                        vec![-kbt + 0.2 * kbt * (ix as f64), 90.0 * kbt],
                        vec![[0.1, 0.1, 0.1], [2.0 * dx, 2.0 * dy, 2.0 * dz]],
                        cfg.degeneracy_tolerance_ha,
                    )
                    .unwrap(),
                );
            }
        }
    }
    let top_grid = TricubicHermiteGrid::from_uniform_mesh([2, 2, 2], lattice, &top_dip_kd).unwrap();
    let top_st = top_grid
        .evaluate_point_au(&top_dip_kd, vol, 0.0, kbt, 6, cfg)
        .unwrap();
    assert!(
        matches!(top_st, PointStatus::InsufficientBands(_)),
        "top-band interior crossing below mu + 12 kBT must trigger InsufficientBands, got {top_st:?}"
    );
}

#[test]
fn tricubic_hermite_fermi_and_electron_count_preserve_charge_without_summation_drift() {
    use dft_response::transport::{FermiLevelStatus, solve_direct_fermi_level_status_ha};

    // 1. Wide-gap insulator (8 filled flat bands -0.25..-0.20 Ha + 1 empty +0.20 Ha,
    //    6^3 mesh with sub=6, 373,248 filled sub-points):
    //    Hierarchical accumulation preserves exact N(0.0) == 16.0 (0 drift, unlike
    //    naive f64 +1.1875e-10 drift), AND automatic Fermi solving MUST return
    //    UnresolvedGapPlateau (never success) with explicit vbm/absolute guidance.
    let kbt = kelvin_to_hartree(300.0);
    let a = 6.0_f64;
    let lattice = [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]];
    let n = 6usize;
    let sub = 6usize;
    let mesh = monkhorst_pack([n, n, n], [0.0, 0.0, 0.0]).unwrap();
    let kd: Vec<_> = mesh
        .iter()
        .map(|kp| {
            let es = vec![
                -0.25, -0.24, -0.23, -0.22, -0.21, -0.205, -0.202, -0.20, 0.20,
            ];
            let vs = vec![[0.0; 3]; es.len()];
            from_band_data(kp.fractional, kp.weight, es, vs, 1e-5).unwrap()
        })
        .collect();

    let grid = TricubicHermiteGrid::from_uniform_mesh([n; 3], lattice, &kd).unwrap();
    let target_ne = 16.0_f64;

    let (ne_midgap, _) = grid.electron_count_and_dn_dmu(0.0, kbt, sub).unwrap();
    assert!(
        (ne_midgap - target_ne).abs() <= 1e-13,
        "mid-gap filled-band electron_count drifted by {:.3e} (got {ne_midgap:.16})",
        ne_midgap - target_ne
    );

    assert!(
        matches!(
            grid.solve_fermi_level_status_ha(target_ne, kbt, sub)
                .unwrap(),
            FermiLevelStatus::UnresolvedGapPlateau(_)
        ),
        "wide-gap insulator plateau must return UnresolvedGapPlateau, not Resolved"
    );
    assert!(
        matches!(
            solve_direct_fermi_level_status_ha(&kd, target_ne, kbt).unwrap(),
            FermiLevelStatus::UnresolvedGapPlateau(_)
        ),
        "direct wide-gap insulator plateau must also return UnresolvedGapPlateau"
    );
    let err_msg = grid
        .solve_fermi_level_ha(target_ne, kbt, sub)
        .expect_err("solve_fermi_level_ha must refuse wide-gap plateau")
        .to_string();
    assert!(
        err_msg.contains("\"vbm\"") && err_msg.contains("\"absolute\""),
        "unresolved Fermi error must guide users to vbm/absolute, got: {err_msg}"
    );

    // 2. Weight-formula consistency check on (n=3, sub=7) where
    //    `1.0 / (n^3 * sub^3)` != `(1.0 / n^3) / sub^3` by 1 ULP:
    //    `electron_count_and_dn_dmu` and `evaluate_point_au` must agree to <= 1e-14.
    let mesh3 = monkhorst_pack([3, 3, 3], [0.0, 0.0, 0.0]).unwrap();
    let kd3: Vec<_> = mesh3
        .iter()
        .map(|kp| {
            let [u, v, w] = kp.fractional.map(|f| 2.0 * PI * f);
            let e1 = -0.05 * (u.cos() + v.cos() + w.cos());
            let v1 = [a * 0.05 * u.sin(), a * 0.05 * v.sin(), a * 0.05 * w.sin()];
            from_band_data(
                kp.fractional,
                kp.weight,
                vec![-0.30, e1, 0.50],
                vec![[0.0; 3], v1, [0.0; 3]],
                1e-5,
            )
            .unwrap()
        })
        .collect();
    let grid3 = TricubicHermiteGrid::from_uniform_mesh([3, 3, 3], lattice, &kd3).unwrap();
    let target3 = 2.8_f64;
    let mu3 = grid3.solve_fermi_level_ha(target3, kbt, 7).unwrap();
    let (ne_solve, _) = grid3.electron_count_and_dn_dmu(mu3, kbt, 7).unwrap();
    let PointStatus::Ok(eval3) = grid3
        .evaluate_point_au(
            &kd3,
            a.powi(3),
            mu3,
            kbt,
            7,
            TransportPointConfig::default(),
        )
        .unwrap()
    else {
        panic!("expected Ok on 3^3 sub=7 fixture");
    };
    assert!(
        (eval3.electron_count - ne_solve).abs() <= 1e-14,
        "electron_count mismatch between Fermi solver and evaluate_point_au: {:.3e}",
        eval3.electron_count - ne_solve
    );
}

#[test]
fn wide_gap_symmetric_150kt_plateau_returns_unresolved_while_narrow_gap_constrains_mu() {
    use dft_response::transport::{FermiLevelStatus, solve_direct_fermi_level_status_ha};

    let kbt = kelvin_to_hartree(300.0);
    let a = 6.0_f64;
    let lattice = [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]];
    let target_ne = 16.0_f64;

    // Two distinct sample grids (6^3 sub=6 non-power-of-2; 8^3 sub=8 power-of-2):
    for (n, sub) in [(6usize, 6usize), (8usize, 8usize)] {
        let mesh = monkhorst_pack([n, n, n], [0.0, 0.0, 0.0]).unwrap();

        // A. Symmetric +/-150 kBT wide-gap flat bands:
        //    Rounded N(0.0) == 16.0 exactly (zero summation drift), yet N(mu) is
        //    identically 16.0 across the +/-100 kBT mid-gap plateau in f64, so
        //    both direct and tricubic_hermite automatic Fermi solvers MUST return
        //    structured UnresolvedGapPlateau with explicit vbm/absolute guidance.
        let kd_wide_sym: Vec<_> = mesh
            .iter()
            .map(|kp| {
                let mut es = Vec::with_capacity(16);
                for i in (0..8).rev() {
                    es.push(-(150.0 + i as f64) * kbt);
                }
                for i in 0..8 {
                    es.push((150.0 + i as f64) * kbt);
                }
                from_band_data(kp.fractional, kp.weight, es, vec![[0.0; 3]; 16], 1e-5).unwrap()
            })
            .collect();
        let grid_wide =
            TricubicHermiteGrid::from_uniform_mesh([n; 3], lattice, &kd_wide_sym).unwrap();
        let (ne0, _) = grid_wide.electron_count_and_dn_dmu(0.0, kbt, sub).unwrap();
        assert_eq!(
            ne0, target_ne,
            "symmetric +/-150 kBT {n}^3 sub={sub} must preserve exact N(0)=16.0"
        );
        let st_h = grid_wide
            .solve_fermi_level_status_ha(target_ne, kbt, sub)
            .unwrap();
        let FermiLevelStatus::UnresolvedGapPlateau(info_h) = st_h else {
            panic!(
                "symmetric +/-150 kBT {n}^3 sub={sub}: expected UnresolvedGapPlateau, got {st_h:?}"
            );
        };
        assert_eq!(info_h.ne_at_minus_probe, target_ne);
        assert_eq!(info_h.ne_at_plus_probe, target_ne);
        let guidance = info_h.format_guidance("tricubic_hermite");
        assert!(guidance.contains("\"vbm\"") && guidance.contains("\"absolute\""));

        let st_d = solve_direct_fermi_level_status_ha(&kd_wide_sym, target_ne, kbt).unwrap();
        assert!(
            matches!(st_d, FermiLevelStatus::UnresolvedGapPlateau(_)),
            "direct symmetric +/-150 kBT {n}^3: expected UnresolvedGapPlateau, got {st_d:?}"
        );

        // B. Asymmetric wide-gap flat bands (-150..-157 kBT, +150 kBT, +350 kBT):
        //    Refuses the arbitrary bracket midpoint (+96.5 kBT) as UnresolvedGapPlateau.
        let kd_wide_asym: Vec<_> = mesh
            .iter()
            .map(|kp| {
                let mut es = Vec::with_capacity(10);
                for i in (0..8).rev() {
                    es.push(-(150.0 + i as f64) * kbt);
                }
                es.push(150.0 * kbt);
                es.push(350.0 * kbt);
                from_band_data(kp.fractional, kp.weight, es, vec![[0.0; 3]; 10], 1e-5).unwrap()
            })
            .collect();
        let grid_asym =
            TricubicHermiteGrid::from_uniform_mesh([n; 3], lattice, &kd_wide_asym).unwrap();
        assert!(
            matches!(
                grid_asym
                    .solve_fermi_level_status_ha(target_ne, kbt, sub)
                    .unwrap(),
                FermiLevelStatus::UnresolvedGapPlateau(_)
            ),
            "asymmetric wide-gap {n}^3 sub={sub} must return UnresolvedGapPlateau"
        );

        // C. Resolved narrow-gap symmetric bands (+/-10 kBT, gap = 20 kBT):
        //    N(mu) genuinely crosses 16.0 with non-degenerate slope, so both
        //    Hermite and direct solvers return Resolved(mu) constraining BOTH
        //    |mu - 0.0| <= 1e-10 Ha AND |N(mu) - 16.0| <= 1e-12.
        let kd_narrow: Vec<_> = mesh
            .iter()
            .map(|kp| {
                let mut es = Vec::with_capacity(16);
                for i in (0..8).rev() {
                    es.push(-(10.0 + i as f64) * kbt);
                }
                for i in 0..8 {
                    es.push((10.0 + i as f64) * kbt);
                }
                from_band_data(kp.fractional, kp.weight, es, vec![[0.0; 3]; 16], 1e-5).unwrap()
            })
            .collect();
        let grid_narrow =
            TricubicHermiteGrid::from_uniform_mesh([n; 3], lattice, &kd_narrow).unwrap();
        let FermiLevelStatus::Resolved(mu_h) = grid_narrow
            .solve_fermi_level_status_ha(target_ne, kbt, sub)
            .unwrap()
        else {
            panic!("narrow-gap +/-10 kBT {n}^3 sub={sub} should resolve cleanly");
        };
        let (ne_h, _) = grid_narrow
            .electron_count_and_dn_dmu(mu_h, kbt, sub)
            .unwrap();
        assert!(
            mu_h.abs() <= 1e-10,
            "narrow-gap +/-10 kBT {n}^3 sub={sub}: mu not constrained to 0 (got {mu_h:.3e} Ha)"
        );
        assert!(
            (ne_h - target_ne).abs() <= 1e-12,
            "narrow-gap +/-10 kBT {n}^3 sub={sub}: |N - 16| = {:.3e}",
            (ne_h - target_ne).abs()
        );
        let FermiLevelStatus::Resolved(mu_d) =
            solve_direct_fermi_level_status_ha(&kd_narrow, target_ne, kbt).unwrap()
        else {
            panic!("direct narrow-gap +/-10 kBT {n}^3 should resolve cleanly");
        };
        assert!(mu_d.abs() <= 1e-10);
    }
}

#[test]
fn tricubic_hermite_independent_heldout_energy_and_velocity_convergence() {
    // Non-orthogonal triclinic lattice + smooth periodic multi-harmonic band with
    // exact first-principles analytic energy and Cartesian group velocity:
    //   v_cart = (1 / 2pi) * sum_j a_j * (dE / df_j).
    let lattice = [
        [5.4_f64, 0.8_f64, -0.3_f64],
        [-0.5_f64, 5.1_f64, 0.9_f64],
        [0.7_f64, -0.4_f64, 5.8_f64],
    ];
    let analytic = |f: [f64; 3]| -> (f64, [f64; 3]) {
        let [u, v, w] = f.map(|x| 2.0 * PI * x);
        let e = -0.12 * u.cos() - 0.08 * v.cos() - 0.05 * w.cos()
            + 0.03 * (u - v).cos()
            + 0.02 * (v + w).sin()
            - 0.015 * (2.0 * u).cos();
        let de_df0 = 2.0 * PI * (0.12 * u.sin() - 0.03 * (u - v).sin() + 0.03 * (2.0 * u).sin());
        let de_df1 = 2.0 * PI * (0.08 * v.sin() + 0.03 * (u - v).sin() + 0.02 * (v + w).cos());
        let de_df2 = 2.0 * PI * (0.05 * w.sin() + 0.02 * (v + w).cos());
        let mut vel = [0.0_f64; 3];
        for c in 0..3 {
            vel[c] = (lattice[0][c] * de_df0 + lattice[1][c] * de_df1 + lattice[2][c] * de_df2)
                / (2.0 * PI);
        }
        (e, vel)
    };

    // 64 deterministic off-grid held-out fractional k-points (strictly avoiding
    // all coarse planes for both 8^3 and 16^3 meshes).
    let alphas = [
        0.6180339887498949_f64,
        0.7548776662466927,
        0.5698402909980532,
    ];
    let heldout: Vec<[f64; 3]> = (1..=64)
        .map(|m| {
            let mf = m as f64;
            let f = [
                (mf * alphas[0]).fract(),
                (mf * alphas[1]).fract(),
                (mf * alphas[2]).fract(),
            ];
            for &coord in &f {
                let d16 = (coord * 16.0 - (coord * 16.0).round()).abs();
                assert!(
                    d16 > 1e-4,
                    "held-out point accidentally landed on 16^3 plane"
                );
            }
            f
        })
        .collect();

    let eval_errors = |n: usize| -> (f64, f64, f64, f64) {
        let mesh = monkhorst_pack([n, n, n], [0.0, 0.0, 0.0]).unwrap();
        let kd: Vec<_> = mesh
            .iter()
            .map(|kp| {
                let (e0, v0) = analytic(kp.fractional);
                from_band_data(
                    kp.fractional,
                    kp.weight,
                    vec![e0, 0.8],
                    vec![v0, [0.0; 3]],
                    1e-5,
                )
                .unwrap()
            })
            .collect();
        let grid = TricubicHermiteGrid::from_uniform_mesh([n; 3], lattice, &kd).unwrap();

        let mut e_sq = 0.0_f64;
        let mut e_max = 0.0_f64;
        let mut v_sq = 0.0_f64;
        let mut v_ref_sq = 0.0_f64;
        let mut v_max = 0.0_f64;
        for &f in &heldout {
            let (e_ref, v_ref) = analytic(f);
            let (e_got, v_got) = grid.eval_at_fractional(f, 0).unwrap();
            let de = (e_got - e_ref).abs();
            e_sq += de * de;
            e_max = e_max.max(de);
            let dv2 = (v_got[0] - v_ref[0]).powi(2)
                + (v_got[1] - v_ref[1]).powi(2)
                + (v_got[2] - v_ref[2]).powi(2);
            let vr2 = v_ref[0].powi(2) + v_ref[1].powi(2) + v_ref[2].powi(2);
            v_sq += dv2;
            v_ref_sq += vr2;
            v_max = v_max.max(dv2.sqrt());
        }
        let n_h = heldout.len() as f64;
        ((e_sq / n_h).sqrt(), e_max, (v_sq / v_ref_sq).sqrt(), v_max)
    };

    let (e_rmse_8, _e_max_8, v_rel_8, _v_max_8) = eval_errors(8);
    let (e_rmse_16, e_max_16, v_rel_16, v_max_16) = eval_errors(16);

    assert!(
        e_rmse_16 < 1e-5 && e_max_16 < 3e-5,
        "16^3 held-out energy error too large: rmse={e_rmse_16:.3e} Ha, max={e_max_16:.3e} Ha"
    );
    assert!(
        v_rel_16 < 1e-3 && v_max_16 < 2e-3,
        "16^3 held-out velocity error too large: rel_rmse={v_rel_16:.3e}, max={v_max_16:.3e} au"
    );
    assert!(
        e_rmse_8 / e_rmse_16 > 12.0,
        "expected ~O(h^4) held-out energy convergence from 8^3 to 16^3: {e_rmse_8:.3e} -> {e_rmse_16:.3e}"
    );
    assert!(
        v_rel_8 / v_rel_16 > 6.0,
        "expected ~O(h^3) held-out velocity convergence from 8^3 to 16^3: {v_rel_8:.3e} -> {v_rel_16:.3e}"
    );
}

#[test]
fn tricubic_hermite_thermal_window_internal_crossing_fails_closed_and_preserves_inactive_negatives()
{
    let kbt = kelvin_to_hartree(300.0);
    let mu = 0.0_f64;
    let a = 2.0 * PI;
    let lattice = [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]];
    let vol = a.powi(3);
    let cfg = TransportPointConfig::default();

    // Case A: Coarse nodes are strictly non-degenerate (e_0 = -15 kBT, e_1 = +15 kBT,
    // gap = 30 kBT >> 1e-5 Ha), yet opposing nodal slopes cause bands 0 and 1 to cross
    // inside the cell right across mu = 0 inside the thermal window.
    // Hermite MUST fail closed with DegenerateStates before producing transport.
    let mut kd_cross = Vec::with_capacity(8);
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let s = if ix == 0 { 120.0 * kbt } else { -120.0 * kbt };
                kd_cross.push(
                    from_band_data(
                        [ix as f64 / 2.0, iy as f64 / 2.0, iz as f64 / 2.0],
                        1.0 / 8.0,
                        vec![-15.0 * kbt, 15.0 * kbt, 250.0 * kbt],
                        vec![[2.0 * s, 0.2, 0.2], [-2.0 * s, 0.2, 0.2], [0.0; 3]],
                        cfg.degeneracy_tolerance_ha,
                    )
                    .unwrap(),
                );
            }
        }
    }
    assert!(
        kd_cross.iter().all(|p| p.degenerate_clusters.is_empty()),
        "coarse nodes must have zero nodal degenerate clusters"
    );
    let grid_cross = TricubicHermiteGrid::from_uniform_mesh([2, 2, 2], lattice, &kd_cross).unwrap();
    let (e0_mid, _) = grid_cross.eval_at_fractional([0.25, 0.0, 0.0], 0).unwrap();
    let (e1_mid, _) = grid_cross.eval_at_fractional([0.25, 0.0, 0.0], 1).unwrap();
    assert!(
        e1_mid < e0_mid,
        "fixture must genuinely invert band ordering inside the cell: e0={e0_mid:.3e}, e1={e1_mid:.3e}"
    );
    let st_cross = grid_cross
        .evaluate_point_au(&kd_cross, vol, mu, kbt, 6, cfg)
        .unwrap();
    match st_cross {
        PointStatus::DegenerateStates(info) => {
            assert_eq!(info.band_start, 0);
            assert_eq!(info.band_end, 1);
            assert_eq!(info.max_adjacent_gap_ha, 0.0);
            assert!(info.relative_thermal_activity >= cfg.thermal_activity_rel_tol);
        }
        other => panic!(
            "thermal-window internal band crossing must fail closed with DegenerateStates, got {other:?}"
        ),
    }

    // Case B: Near-touching inside the thermal window (0 < e_1 - e_0 = 0.25 * deg_tol
    // at exact cell midpoint t = 0.5 with sub = 5) without strict inversion must also
    // fail closed with DegenerateStates.
    let mut kd_touch = Vec::with_capacity(8);
    let touch_slope = 60.0 * kbt - 0.5 * cfg.degeneracy_tolerance_ha;
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let s = if ix == 0 { touch_slope } else { -touch_slope };
                kd_touch.push(
                    from_band_data(
                        [ix as f64 / 2.0, iy as f64 / 2.0, iz as f64 / 2.0],
                        1.0 / 8.0,
                        vec![-15.0 * kbt, 15.0 * kbt, 250.0 * kbt],
                        vec![[2.0 * s, 0.2, 0.2], [-2.0 * s, 0.2, 0.2], [0.0; 3]],
                        cfg.degeneracy_tolerance_ha,
                    )
                    .unwrap(),
                );
            }
        }
    }
    let grid_touch = TricubicHermiteGrid::from_uniform_mesh([2, 2, 2], lattice, &kd_touch).unwrap();
    let st_touch = grid_touch
        .evaluate_point_au(&kd_touch, vol, mu, kbt, 5, cfg)
        .unwrap();
    match st_touch {
        PointStatus::DegenerateStates(info) => {
            assert_eq!(info.band_start, 0);
            assert_eq!(info.band_end, 1);
            assert!(
                info.max_adjacent_gap_ha > 0.0
                    && info.max_adjacent_gap_ha <= cfg.degeneracy_tolerance_ha,
                "expected near-touching gap in (0, tol], got {:.3e}",
                info.max_adjacent_gap_ha
            );
        }
        other => panic!(
            "thermal-window internal near-touching must fail closed with DegenerateStates, got {other:?}"
        ),
    }

    // Case C (preserve negative): Thermally INACTIVE internal crossing far below mu
    // (bands 0 & 1 crossing around -150 kBT, rel_act << 1e-10) while an isolated band 2
    // smoothly crosses mu = 0 with full-rank SPD L_0 must return Ok rather than falsely aborting.
    let n_neg = 4usize;
    let a_neg = 6.0_f64;
    let lat_neg = [[a_neg, 0.0, 0.0], [0.0, a_neg, 0.0], [0.0, 0.0, a_neg]];
    let vol_neg = a_neg.powi(3);
    let mesh_neg = monkhorst_pack([n_neg, n_neg, n_neg], [0.0, 0.0, 0.0]).unwrap();
    let kd_neg: Vec<_> = mesh_neg
        .iter()
        .map(|kp| {
            let ix = (kp.fractional[0] * n_neg as f64).round() as usize % n_neg;
            let deep_slope = if ix.is_multiple_of(2) {
                120.0 * kbt
            } else {
                -120.0 * kbt
            };
            let v_deep = (a_neg / (2.0 * PI)) * (n_neg as f64) * deep_slope;
            let [u, v, w] = kp.fractional.map(|x| 2.0 * PI * x);
            let e_active = -0.015 * (u.cos() + v.cos() + w.cos());
            let v_active = [
                a_neg * 0.015 * u.sin(),
                a_neg * 0.015 * v.sin(),
                a_neg * 0.015 * w.sin(),
            ];
            from_band_data(
                kp.fractional,
                kp.weight,
                vec![-165.0 * kbt, -135.0 * kbt, e_active, 250.0 * kbt],
                vec![[v_deep, 0.0, 0.0], [-v_deep, 0.0, 0.0], v_active, [0.0; 3]],
                cfg.degeneracy_tolerance_ha,
            )
            .unwrap()
        })
        .collect();
    let grid_neg = TricubicHermiteGrid::from_uniform_mesh([n_neg; 3], lat_neg, &kd_neg).unwrap();
    let (e0_deep, _) = grid_neg.eval_at_fractional([0.125, 0.0, 0.0], 0).unwrap();
    let (e1_deep, _) = grid_neg.eval_at_fractional([0.125, 0.0, 0.0], 1).unwrap();
    assert!(
        e1_deep < e0_deep,
        "deep control bands 0 & 1 must actually cross inside the cell: e0={e0_deep:.3e}, e1={e1_deep:.3e}"
    );
    let st_neg = grid_neg
        .evaluate_point_au(&kd_neg, vol_neg, mu, kbt, 6, cfg)
        .unwrap();
    match st_neg {
        PointStatus::Ok(eval) => {
            assert!(eval.solution.l0_min_eigenvalue_au > 0.0);
            assert!(eval.solution.schur_min_eigenvalue_au >= 0.0);
        }
        other => panic!(
            "thermally inactive deep internal crossing must preserve Ok negative, got {other:?}"
        ),
    }
}
