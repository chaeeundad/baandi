//! Comprehensive independent verification tests for Stage 4D-3D scoped 3D
//! self-consistent open-boundary Poisson–NEGF coupling
//! (`dft_engine::negf_poisson_3d`, model `"tight_binding_poisson_negf_3d_model"`).

use dft_engine::negf_poisson_3d::{
    BasisGridMap, BasisProjectionKind, MODEL_TAG, NegfPoisson3dConfig, NegfPoisson3dError,
    ReferenceDensityMatrix, bond_current_matrix_au, bond_cut_current_au,
    check_projected_potential_hermitian, integrate_signed_terminal_window,
    meir_wingreen_signed_influx_at_energy, solve_poisson_negf_3d,
};
use dft_negf::greens::{frobenius, hermiticity_deviation};
use dft_negf::keldysh_scf::{
    KeldyshSystem, PoissonNegfConfig, WideBandSystem, solve_poisson_negf_1d,
};
use dft_negf::landauer_iv::fermi_dirac;
use dft_negf::two_terminal::{Lead, SolverSettings, TwoTerminalSystem};
use dft_physics::mixed_poisson::{
    ChargeDensityGrid, DirichletZBoundary, MixedPoissonGrid, solve_mixed_poisson,
};
use dft_units::{Bohr, ElectrostaticPotentialHaPerE};
use faer::Mat;
use ndarray::Array3;
use num_complex::Complex64 as C64;
use std::f64::consts::PI;

fn tight_solver_settings() -> SolverSettings {
    SolverSettings {
        eta: 1.0e-11,
        ..SolverSettings::default()
    }
}

/// Build a 1D tight-binding chain in Hartree units (`t = 1.0 Ha`, custom on-site
/// energies on the device, semi-infinite uniform leads).
fn build_1d_chain_ha(onsite: &[f64], t: f64) -> TwoTerminalSystem {
    let n = onsite.len();
    let mut device = Mat::<C64>::zeros(n, n);
    for (i, &e) in onsite.iter().enumerate() {
        device[(i, i)] = C64::new(e, 0.0);
        if i + 1 < n {
            device[(i, i + 1)] = C64::new(-t, 0.0);
            device[(i + 1, i)] = C64::new(-t, 0.0);
        }
    }
    let mut h00 = Mat::<C64>::zeros(1, 1);
    h00[(0, 0)] = C64::new(0.0, 0.0);
    let mut h01 = Mat::<C64>::zeros(1, 1);
    h01[(0, 0)] = C64::new(-t, 0.0);
    let mut v_ld = Mat::<C64>::zeros(1, n);
    v_ld[(0, 0)] = C64::new(-t, 0.0);
    let mut v_dr = Mat::<C64>::zeros(n, 1);
    v_dr[(n - 1, 0)] = C64::new(-t, 0.0);

    TwoTerminalSystem {
        device,
        left: Lead {
            h00: h00.clone(),
            h01: h01.clone(),
        },
        v_left_device: v_ld,
        right: Lead { h00, h01 },
        v_device_right: v_dr,
        energy_unit: "Ha".to_string(),
    }
}

/// Build a 2-leg 3D ladder junction (`n_layers * 2` device orbitals, 2-channel
/// semi-infinite leads) in Hartree units. Site index `layer * 2 + leg`.
fn build_two_leg_ladder_ha(
    onsite_leg0: &[f64],
    onsite_leg1: &[f64],
    t_long: f64,
    t_trans: f64,
    t_diag: f64,
) -> TwoTerminalSystem {
    assert_eq!(onsite_leg0.len(), onsite_leg1.len());
    let nl = onsite_leg0.len();
    let nd = 2 * nl;
    let mut device = Mat::<C64>::zeros(nd, nd);
    for l in 0..nl {
        let a = 2 * l;
        let b = 2 * l + 1;
        device[(a, a)] = C64::new(onsite_leg0[l], 0.0);
        device[(b, b)] = C64::new(onsite_leg1[l], 0.0);
        device[(a, b)] = C64::new(-t_trans, 0.0);
        device[(b, a)] = C64::new(-t_trans, 0.0);
        if l + 1 < nl {
            let a_next = 2 * (l + 1);
            let b_next = 2 * (l + 1) + 1;
            device[(a, a_next)] = C64::new(-t_long, 0.0);
            device[(a_next, a)] = C64::new(-t_long, 0.0);
            device[(b, b_next)] = C64::new(-t_long, 0.0);
            device[(b_next, b)] = C64::new(-t_long, 0.0);
            if t_diag != 0.0 {
                device[(a, b_next)] = C64::new(-t_diag, 0.0);
                device[(b_next, a)] = C64::new(-t_diag, 0.0);
                device[(b, a_next)] = C64::new(-t_diag, 0.0);
                device[(a_next, b)] = C64::new(-t_diag, 0.0);
            }
        }
    }

    let mut h00 = Mat::<C64>::zeros(2, 2);
    h00[(0, 1)] = C64::new(-t_trans, 0.0);
    h00[(1, 0)] = C64::new(-t_trans, 0.0);
    let mut h01 = Mat::<C64>::zeros(2, 2);
    h01[(0, 0)] = C64::new(-t_long, 0.0);
    h01[(1, 1)] = C64::new(-t_long, 0.0);

    let mut v_ld = Mat::<C64>::zeros(2, nd);
    v_ld[(0, 0)] = C64::new(-t_long, 0.0);
    v_ld[(1, 1)] = C64::new(-t_long, 0.0);
    let mut v_dr = Mat::<C64>::zeros(nd, 2);
    v_dr[(nd - 2, 0)] = C64::new(-t_long, 0.0);
    v_dr[(nd - 1, 1)] = C64::new(-t_long, 0.0);

    TwoTerminalSystem {
        device,
        left: Lead {
            h00: h00.clone(),
            h01: h01.clone(),
        },
        v_left_device: v_ld,
        right: Lead { h00, h01 },
        v_device_right: v_dr,
        energy_unit: "Ha".to_string(),
    }
}

fn max_abs_array3(a: &Array3<f64>) -> f64 {
    a.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()))
}

fn max_abs_diff_array3(a: &Array3<f64>, b: &Array3<f64>) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

fn max_abs_mat(m: &Mat<C64>) -> f64 {
    let mut out = 0.0_f64;
    for i in 0..m.nrows() {
        for j in 0..m.ncols() {
            out = out.max(m[(i, j)].norm());
        }
    }
    out
}

/// Independent Breit–Wigner quadrature for a 1-site wide-band resonant level
/// using the exact arctangent change of variables `E = E0 + (Gamma/2) tan(theta)`.
fn wide_band_single_level_exact(
    e_star: f64,
    gamma_l: f64,
    gamma_r: f64,
    mu_l: f64,
    mu_r: f64,
    kt: f64,
    spin_degeneracy: f64,
) -> (f64, f64) {
    let gamma = gamma_l + gamma_r;
    let half_gamma = 0.5 * gamma;
    let n_pts = 4000_usize;
    let dtheta = PI / n_pts as f64;
    let mut occ_sum = 0.0_f64;
    let mut curr_sum = 0.0_f64;
    for k in 0..n_pts {
        let theta = -0.5 * PI + (k as f64 + 0.5) * dtheta;
        let e = e_star + half_gamma * theta.tan();
        let fl = fermi_dirac(e, mu_l, kt);
        let fr = fermi_dirac(e, mu_r, kt);
        occ_sum += (gamma_l * fl + gamma_r * fr) / gamma;
        curr_sum += fl - fr;
    }
    let occ = (spin_degeneracy / PI) * occ_sum * dtheta;
    let current_au =
        (spin_degeneracy / (2.0 * PI)) * (2.0 * gamma_l * gamma_r / gamma) * curr_sum * dtheta;
    (occ, current_au)
}

#[test]
fn zero_bias_invariance_on_nontrivial_3d_device() {
    let sys = build_two_leg_ladder_ha(
        &[0.05, 0.35, -0.10, 0.12],
        &[-0.08, 0.22, 0.18, -0.04],
        1.0,
        0.35,
        0.08,
    );
    let grid = MixedPoissonGrid::new([Bohr(8.0), Bohr(8.0), Bohr(12.0)], [8, 8, 13]).unwrap();
    let centers = [
        [4.0, 2.5, 2.5],
        [4.0, 5.5, 2.5],
        [4.0, 2.5, 5.0],
        [4.0, 5.5, 5.0],
        [4.0, 2.5, 7.0],
        [4.0, 5.5, 7.0],
        [4.0, 2.5, 9.5],
        [4.0, 5.5, 9.5],
    ];
    let sigmas = [1.1; 8];
    let map_weights =
        BasisGridMap::localized_gaussian_site_weights(grid, &centers, &sigmas).unwrap();
    let map_ortho = BasisGridMap::lowdin_gaussian_orbitals(grid, &centers, &sigmas).unwrap();

    let cfg = NegfPoisson3dConfig::symmetric(0.05, 0.0, 0.04, 1.8);
    let settings = tight_solver_settings();

    for (label, map) in [("site_weights", &map_weights), ("orthonormal", &map_ortho)] {
        let res =
            solve_poisson_negf_3d(KeldyshSystem::TwoTerminal(&sys), map, &cfg, &settings).unwrap();
        assert_eq!(res.model, MODEL_TAG);
        assert_eq!(res.iterations, 0, "{label}: expected 0 iterations at V=0");
        assert!(max_abs_array3(&res.electron_potential_energy_ha) <= 1.0e-13);
        assert!(max_abs_mat(&res.projected_delta_h_ha) <= 1.0e-13);
        assert!(frobenius(&(&res.rho - &res.reference_rho)) <= 1.0e-13);
        assert!(res.current_au.abs() <= 1.0e-13);
        assert!(res.transmission_reciprocity_error_au <= 1.0e-13);
        // At eta = 1e-11 on this 8-site 2-channel ladder, the explicit O(eta) thermal-window
        // Meir–Wingreen leakage is ~1.2e-10 Ha (consistent with 1e-9 = 100 * eta bound).
        assert!(res.signed_terminal_window_continuity_error_au <= 1.0e-9);
        assert!(res.max_interior_bond_divergence_au.unwrap() <= 1.0e-11);
        assert!(res.charge_deposition_error_e <= 1.0e-13);
        assert!(res.poisson_diagnostics.gauss_flux_balance_error <= 1.0e-13);
        assert!(res.anchor_diff_frob <= 1.0e-10);
    }
    println!("zero_bias_invariance: PASS (site_weights & orthonormal, 0 iters, <= 1e-13)");
}

#[test]
fn planar_limit_matches_1d_poisson_negf_oracle() {
    // Asymmetric 7-site double-barrier resonant tunneling junction (matching #238 P4-A geometry).
    let onsite = [0.0, 0.85, 0.15, -0.10, 0.15, 0.55, 0.0];
    let sys = build_1d_chain_ha(&onsite, 1.0);
    let kappa_1d = 0.45;
    let eps_r = 2.0;
    let dz = 1.5;
    // Exact planar-limit mapping: kappa_1d = 4 * pi * dz / (eps_r * L_x * L_y).
    let area = 4.0 * PI * dz / (eps_r * kappa_1d);
    let lx = area.sqrt();
    let ly = area / lx;
    let lz = dz * 8.0; // nz = 9 = 7 interior sites + 2 Dirichlet boundary planes.
    let grid = MixedPoissonGrid::new([Bohr(lx), Bohr(ly), Bohr(lz)], [4, 4, 9]).unwrap();
    let map = BasisGridMap::uniform_planar_sites(grid, 7).unwrap();
    let settings = tight_solver_settings();

    for &bias_split in &[0.25_f64, 0.75] {
        let mut cfg_1d = PoissonNegfConfig::symmetric(0.05, 0.4, 0.04, kappa_1d);
        cfg_1d.bias_split = bias_split;
        let res_1d =
            solve_poisson_negf_1d(KeldyshSystem::TwoTerminal(&sys), &cfg_1d, &settings).unwrap();

        let mut cfg_3d = NegfPoisson3dConfig::symmetric(0.05, 0.4, 0.04, eps_r);
        cfg_3d.bias_split = bias_split;
        let res_3d =
            solve_poisson_negf_3d(KeldyshSystem::TwoTerminal(&sys), &map, &cfg_3d, &settings)
                .unwrap();

        let v_3d: Vec<f64> = (0..7)
            .map(|i| res_3d.projected_delta_h_ha[(i, i)].re)
            .collect();
        let max_v_diff = v_3d
            .iter()
            .zip(&res_1d.potential)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let max_n_diff = res_3d
            .occupations
            .iter()
            .zip(&res_1d.occupations)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let curr_diff = (res_3d.current_au - res_1d.current_au).abs();
        let charging_norm = v_3d
            .iter()
            .zip(&res_1d.vacuum_ramp)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);

        assert!(
            max_v_diff <= 1.0e-10,
            "alpha={bias_split}: 3D vs 1D potential diff={max_v_diff:.3e}"
        );
        assert!(
            max_n_diff <= 1.0e-10,
            "alpha={bias_split}: 3D vs 1D occupation diff={max_n_diff:.3e}"
        );
        assert!(
            curr_diff <= 1.0e-10,
            "alpha={bias_split}: 3D vs 1D current diff={curr_diff:.3e}"
        );
        assert!(
            charging_norm > 1.0e-3,
            "expected nontrivial Hartree charging, got {charging_norm:.3e}"
        );
        assert!(res_3d.poisson_diagnostics.gauss_flux_balance_error <= 1.0e-12);
        assert!(res_3d.charge_deposition_error_e <= 1.0e-12);
        assert!(res_3d.transmission_reciprocity_error_au <= 1.0e-12);
        assert!(res_3d.signed_terminal_window_continuity_error_au <= 1.0e-9);
        assert!(res_3d.max_interior_bond_divergence_au.unwrap() <= 1.0e-9);
        println!(
            "planar_limit alpha={bias_split}: v_diff={max_v_diff:.3e}, n_diff={max_n_diff:.3e}, \
             I_diff={curr_diff:.3e}, charging={charging_norm:.3e}, iters={}",
            res_3d.iterations
        );
    }
}

#[test]
fn single_level_3d_hartree_charging_matches_independent_bisection() {
    let e0 = 0.20;
    let gamma_l = 0.25;
    let gamma_r = 0.15;
    let wb = WideBandSystem::single_level(e0, gamma_l, gamma_r, "Ha");
    let grid = MixedPoissonGrid::new([Bohr(8.0), Bohr(8.0), Bohr(10.0)], [8, 8, 17]).unwrap();
    let eps_r = 1.5;
    let map =
        BasisGridMap::localized_gaussian_site_weights(grid, &[[4.0, 4.0, 4.2]], &[1.0]).unwrap();

    // Independently measure the 3D self-Hartree charging energy U_eff (Ha/e) and
    // bare vacuum ramp projection v_ramp_proj from standalone mixed_poisson solves.
    let mut unit_rho_mat = Mat::<C64>::zeros(1, 1);
    unit_rho_mat[(0, 0)] = C64::new(1.0, 0.0);
    let unit_ne = map.map_excess_electron_density(&unit_rho_mat, 1).unwrap();
    let grounded = DirichletZBoundary::uniform_potentials(
        ElectrostaticPotentialHaPerE(0.0),
        ElectrostaticPotentialHaPerE(0.0),
    )
    .unwrap();
    let unit_sol = solve_mixed_poisson(
        grid,
        eps_r,
        &ChargeDensityGrid::from_electron_density_delta(&unit_ne).unwrap(),
        &grounded,
    )
    .unwrap();
    let u_eff = map
        .project_electron_potential(&unit_sol.electron_potential_energy_ha())
        .unwrap()[(0, 0)]
        .re;
    assert!(
        u_eff > 0.1,
        "expected positive repulsive U_eff, got {u_eff}"
    );

    let ef = 0.0;
    let bias = 0.7;
    let kt = 0.04;
    let n0 = 0.5;
    let mut ref_rho = Mat::<C64>::zeros(1, 1);
    ref_rho[(0, 0)] = C64::new(n0, 0.0);
    let settings = tight_solver_settings();

    for &alpha in &[0.5_f64, 0.2] {
        let v_l = alpha * bias;
        let v_r = -(1.0 - alpha) * bias;
        let mu_l = ef + v_l;
        let mu_r = ef + v_r;
        let ramp_bc = DirichletZBoundary::uniform_potentials(
            ElectrostaticPotentialHaPerE(-v_l),
            ElectrostaticPotentialHaPerE(-v_r),
        )
        .unwrap();
        let ramp_sol =
            solve_mixed_poisson(grid, eps_r, &ChargeDensityGrid::zero(&grid), &ramp_bc).unwrap();
        let v_ramp_proj = map
            .project_electron_potential(&ramp_sol.electron_potential_energy_ha())
            .unwrap()[(0, 0)]
            .re;

        // Solve f(n_d) = n_d - n_exact(e0 + v_ramp_proj + u_eff * (n_d - n0)) = 0 by bisection.
        let mut lo = 0.0_f64;
        let mut hi = 1.0_f64;
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            let e_star = e0 + v_ramp_proj + u_eff * (mid - n0);
            let (n_rhs, _) =
                wide_band_single_level_exact(e_star, gamma_l, gamma_r, mu_l, mu_r, kt, 1.0);
            if mid - n_rhs < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let n_bisect = 0.5 * (lo + hi);
        let e_star_bisect = e0 + v_ramp_proj + u_eff * (n_bisect - n0);
        let (_, i_bisect) =
            wide_band_single_level_exact(e_star_bisect, gamma_l, gamma_r, mu_l, mu_r, kt, 1.0);

        let mut cfg = NegfPoisson3dConfig::symmetric(ef, bias, kt, eps_r);
        cfg.bias_split = alpha;
        cfg.spin_degeneracy = 1;
        cfg.reference_density = ReferenceDensityMatrix::ExplicitSingleSpin(ref_rho.clone());
        let res =
            solve_poisson_negf_3d(KeldyshSystem::WideBand(&wb), &map, &cfg, &settings).unwrap();

        let n_err = (res.occupations[0] - n_bisect).abs();
        let i_err = (res.current_au - i_bisect).abs();
        assert!(
            n_err <= 1.0e-10,
            "alpha={alpha}: single-level n_err={n_err:.3e}"
        );
        assert!(
            i_err <= 1.0e-10,
            "alpha={alpha}: single-level i_err={i_err:.3e}"
        );
        assert!(res.poisson_diagnostics.gauss_flux_balance_error <= 1.0e-12);
        assert!(res.charge_deposition_error_e <= 1.0e-12);
        assert!(res.transmission_reciprocity_error_au <= 1.0e-12);
        assert!(res.signed_terminal_window_continuity_error_au <= 1.0e-12);
        assert!(res.max_interior_bond_divergence_au.is_none());
        println!(
            "single_level_3d alpha={alpha}: U_eff={u_eff:.6}, n_err={n_err:.3e}, I_err={i_err:.3e}"
        );
    }
}

#[test]
fn gauge_shift_invariance_site_weights_and_orthonormal_orbitals() {
    let sys = build_two_leg_ladder_ha(
        &[0.05, 0.55, -0.12, 0.18],
        &[-0.06, 0.25, 0.30, -0.05],
        1.0,
        0.4,
        0.12,
    );
    let grid = MixedPoissonGrid::new([Bohr(8.0), Bohr(8.0), Bohr(12.0)], [8, 8, 13]).unwrap();
    let centers = [
        [4.0, 2.5, 2.5],
        [4.0, 5.5, 2.5],
        [4.0, 2.5, 4.8],
        [4.0, 5.5, 4.8],
        [4.0, 2.5, 7.2],
        [4.0, 5.5, 7.2],
        [4.0, 2.5, 9.5],
        [4.0, 5.5, 9.5],
    ];
    let sigmas = [1.2; 8];
    let map_w = BasisGridMap::localized_gaussian_site_weights(grid, &centers, &sigmas).unwrap();
    let map_o = BasisGridMap::lowdin_gaussian_orbitals(grid, &centers, &sigmas).unwrap();
    assert_eq!(map_w.kind(), BasisProjectionKind::SiteWeights);
    assert_eq!(map_o.kind(), BasisProjectionKind::OrthonormalOrbitals);
    assert!(map_o.max_overlap_error() <= 1.0e-11);

    let settings = tight_solver_settings();
    let bias = 0.45;
    let alpha_a = 0.2;
    let alpha_b = 0.8;
    let shift = (alpha_b - alpha_a) * bias;

    for (label, map) in [("site_weights", &map_w), ("orthonormal", &map_o)] {
        let mut cfg_a = NegfPoisson3dConfig::symmetric(0.05, bias, 0.04, 2.0);
        cfg_a.bias_split = alpha_a;
        let mut cfg_b = NegfPoisson3dConfig::symmetric(0.05, bias, 0.04, 2.0);
        cfg_b.bias_split = alpha_b;

        let res_a = solve_poisson_negf_3d(KeldyshSystem::TwoTerminal(&sys), map, &cfg_a, &settings)
            .unwrap();
        let res_b = solve_poisson_negf_3d(KeldyshSystem::TwoTerminal(&sys), map, &cfg_b, &settings)
            .unwrap();

        let i_diff = (res_a.current_au - res_b.current_au).abs();
        let rho_diff = frobenius(&(&res_a.rho - &res_b.rho));
        let u_shifted = res_a.electron_potential_energy_ha.mapv(|v| v + shift);
        let u_diff = max_abs_diff_array3(&res_b.electron_potential_energy_ha, &u_shifted);
        let mut dh_expected = res_a.projected_delta_h_ha.clone();
        for i in 0..8 {
            dh_expected[(i, i)] += C64::new(shift, 0.0);
        }
        let dh_diff = frobenius(&(&res_b.projected_delta_h_ha - &dh_expected));

        assert!(i_diff <= 1.0e-9, "{label}: gauge current diff={i_diff:.3e}");
        assert!(rho_diff <= 1.0e-9, "{label}: gauge rho diff={rho_diff:.3e}");
        assert!(u_diff <= 1.0e-9, "{label}: gauge U_el diff={u_diff:.3e}");
        assert!(
            dh_diff <= 1.0e-9,
            "{label}: gauge DeltaH diff={dh_diff:.3e}"
        );
        assert!(res_a.anchor_diff_frob <= 1.0e-9);
        assert!(res_b.anchor_diff_frob <= 1.0e-9);
        println!(
            "gauge_shift ({label}): I_diff={i_diff:.3e}, rho_diff={rho_diff:.3e}, \
             U_diff={u_diff:.3e}, dH_diff={dh_diff:.3e}"
        );
    }

    // Contrast check: fixed-H (non-self-consistent) Landauer current depends strongly on alpha_V.
    let mut iv_a = dft_negf::landauer_iv::LandauerIvConfig::symmetric(0.05, 0.04);
    iv_a.bias_split = alpha_a;
    let mut iv_b = iv_a.clone();
    iv_b.bias_split = alpha_b;
    let fixed_a = dft_negf::landauer_iv::landauer_iv_point(
        |e| dft_negf::two_terminal::transmission_at(&sys, e, &settings).map(|p| p.transmission),
        bias,
        &iv_a,
    )
    .unwrap();
    let fixed_b = dft_negf::landauer_iv::landauer_iv_point(
        |e| dft_negf::two_terminal::transmission_at(&sys, e, &settings).map(|p| p.transmission),
        bias,
        &iv_b,
    )
    .unwrap();
    let fixed_diff_e_over_h = (fixed_a.current_e_over_h - fixed_b.current_e_over_h).abs();
    assert!(
        fixed_diff_e_over_h > 1.0e-3,
        "expected fixed-H bias-split dependence > 1e-3 (e/h*Ha), got {fixed_diff_e_over_h:.3e}"
    );
}

#[test]
fn transverse_asymmetric_external_source_screening_offdiagonal_and_conservation() {
    // Perfectly symmetric 2-leg bridge: leg 0 at y = 2.5 Bohr, leg 1 at y = 5.5 Bohr.
    let sys = build_two_leg_ladder_ha(
        &[0.10, 0.10, 0.10, 0.10],
        &[0.10, 0.10, 0.10, 0.10],
        1.0,
        0.35,
        0.0,
    );
    let grid = MixedPoissonGrid::new([Bohr(8.0), Bohr(8.0), Bohr(12.0)], [8, 8, 13]).unwrap();
    let centers = [
        [4.0, 2.5, 2.5],
        [4.0, 5.5, 2.5],
        [4.0, 2.5, 4.8],
        [4.0, 5.5, 4.8],
        [4.0, 2.5, 7.2],
        [4.0, 5.5, 7.2],
        [4.0, 2.5, 9.5],
        [4.0, 5.5, 9.5],
    ];
    let sigmas = [1.35; 8];
    let map_w = BasisGridMap::localized_gaussian_site_weights(grid, &centers, &sigmas).unwrap();
    let map_o = BasisGridMap::lowdin_gaussian_orbitals(grid, &centers, &sigmas).unwrap();

    // Positive external charge placed asymmetrically near leg 0 (y = 2.0 Bohr, z = 6.0 Bohr).
    let ext_charge = Array3::from_shape_fn(grid.dims(), |(i, j, k)| {
        if k == 0 || k == grid.dims()[2] - 1 {
            return 0.0;
        }
        let x = grid.x_bohr(i).unwrap().0;
        let y = grid.y_bohr(j).unwrap().0;
        let z = grid.z_bohr(k).unwrap().0;
        let r2 = (x - 4.0).powi(2) + (y - 2.0).powi(2) + (z - 6.0).powi(2);
        0.015 * (-0.5 * r2 / 1.2).exp()
    });
    let settings = tight_solver_settings();

    for (label, map, expect_offdiag) in [
        ("site_weights", &map_w, false),
        ("orthonormal", &map_o, true),
    ] {
        let mut cfg_a = NegfPoisson3dConfig::symmetric(0.0, 0.30, 0.04, 2.0);
        cfg_a.bias_split = 0.3;
        cfg_a.external_charge_e_per_bohr3 = Some(ext_charge.clone());

        let mut cfg_b = cfg_a.clone();
        cfg_b.bias_split = 0.7;

        let res_a = solve_poisson_negf_3d(KeldyshSystem::TwoTerminal(&sys), map, &cfg_a, &settings)
            .unwrap();
        let res_b = solve_poisson_negf_3d(KeldyshSystem::TwoTerminal(&sys), map, &cfg_b, &settings)
            .unwrap();

        // Physical screening canary: positive external charge near leg 0 lowers U_el on leg 0
        // and attracts strictly more excess electrons onto leg 0 than onto leg 1.
        let leg0_occ: f64 = (0..4).map(|l| res_a.occupations[2 * l]).sum();
        let leg1_occ: f64 = (0..4).map(|l| res_a.occupations[2 * l + 1]).sum();
        assert!(
            leg0_occ > leg1_occ + 1.0e-3,
            "{label}: expected positive charge near leg 0 to attract electrons (leg0={leg0_occ:.6}, leg1={leg1_occ:.6})"
        );

        // Off-diagonal Hermitian projection check for full orthonormal orbitals.
        let mut offdiag_frob_sq = 0.0_f64;
        for a in 0..8 {
            for b in 0..8 {
                if a != b {
                    offdiag_frob_sq += res_a.projected_delta_h_ha[(a, b)].norm_sqr();
                }
            }
        }
        let offdiag_frob = offdiag_frob_sq.sqrt();
        if expect_offdiag {
            assert!(
                offdiag_frob > 1.0e-4,
                "{label}: expected nonzero Hermitian off-diagonal DeltaH, got {offdiag_frob:.3e}"
            );
        } else {
            assert_eq!(offdiag_frob, 0.0);
        }
        check_projected_potential_hermitian(&res_a.projected_delta_h_ha, 1.0e-13).unwrap();
        assert!(res_a.delta_h_hermiticity_error_ha <= 1.0e-14);

        // Discrete Gauss's law, charge conservation, current conservation, dual-anchor audit.
        assert!(
            res_a
                .poisson_diagnostics
                .max_discrete_residual_ha_per_e_bohr2
                <= 1.0e-12
        );
        assert!(res_a.poisson_diagnostics.gauss_flux_balance_error <= 1.0e-12);
        assert!(res_a.charge_deposition_error_e <= 1.0e-11);
        assert!(res_a.transmission_reciprocity_error_au <= 1.0e-12);
        assert!(res_a.signed_terminal_window_continuity_error_au <= 1.0e-9);
        assert!(res_a.max_interior_bond_divergence_au.unwrap() <= 1.0e-9);
        assert!(res_a.anchor_diff_frob <= 1.0e-9);

        // Gauge-shift invariance even in the presence of asymmetric 3D external charge!
        let i_diff = (res_a.current_au - res_b.current_au).abs();
        let rho_diff = frobenius(&(&res_a.rho - &res_b.rho));
        assert!(
            i_diff <= 1.0e-9,
            "{label}: external-source gauge I_diff={i_diff:.3e}"
        );
        assert!(
            rho_diff <= 1.0e-9,
            "{label}: external-source gauge rho_diff={rho_diff:.3e}"
        );
        println!(
            "transverse_asym ({label}): leg0-leg1={:.5}, offdiag_dH={offdiag_frob:.3e}, \
             gauss_err={:.3e}, q_dep_err={:.3e}, t_recip_err={:.3e}, \
             mw_cont_err={:.3e}, bond_div={:.3e}, gauge_I_diff={i_diff:.3e}",
            leg0_occ - leg1_occ,
            res_a.poisson_diagnostics.gauss_flux_balance_error,
            res_a.charge_deposition_error_e,
            res_a.transmission_reciprocity_error_au,
            res_a.signed_terminal_window_continuity_error_au,
            res_a.max_interior_bond_divergence_au.unwrap()
        );
    }
}

#[test]
fn independent_nontrivial_3d_bent_two_path_junction_convergence_and_conservation() {
    // Independent nontrivial 6-orbital 3D non-coplanar staggered molecular bridge
    // coupled to 2-channel semi-infinite leads with asymmetric barriers and cross-links.
    let mut device = Mat::<C64>::zeros(6, 6);
    let onsite = [0.15, -0.05, 0.42, -0.18, 0.28, 0.08];
    for (i, &e) in onsite.iter().enumerate() {
        device[(i, i)] = C64::new(e, 0.0);
    }
    let edges = [
        (0, 1, -0.30),
        (0, 2, -0.75),
        (1, 3, -0.85),
        (0, 3, -0.20),
        (2, 3, -0.45),
        (2, 4, -0.80),
        (3, 5, -0.70),
        (2, 5, -0.18),
        (4, 5, -0.35),
    ];
    for &(i, j, t) in &edges {
        device[(i, j)] = C64::new(t, 0.0);
        device[(j, i)] = C64::new(t, 0.0);
    }

    let mut h00 = Mat::<C64>::zeros(2, 2);
    h00[(0, 1)] = C64::new(-0.30, 0.0);
    h00[(1, 0)] = C64::new(-0.30, 0.0);
    let mut h01 = Mat::<C64>::zeros(2, 2);
    h01[(0, 0)] = C64::new(-1.0, 0.0);
    h01[(1, 1)] = C64::new(-1.0, 0.0);
    let mut v_ld = Mat::<C64>::zeros(2, 6);
    v_ld[(0, 0)] = C64::new(-0.85, 0.0);
    v_ld[(1, 1)] = C64::new(-0.65, 0.0);
    let mut v_dr = Mat::<C64>::zeros(6, 2);
    v_dr[(4, 0)] = C64::new(-0.70, 0.0);
    v_dr[(5, 1)] = C64::new(-0.90, 0.0);

    let sys = TwoTerminalSystem {
        device,
        left: Lead {
            h00: h00.clone(),
            h01: h01.clone(),
        },
        v_left_device: v_ld,
        right: Lead { h00, h01 },
        v_device_right: v_dr,
        energy_unit: "Ha".to_string(),
    };

    let grid = MixedPoissonGrid::new([Bohr(9.0), Bohr(9.0), Bohr(12.0)], [10, 10, 15]).unwrap();
    // Distinct non-coplanar 3D orbital coordinates well inside interior z planes.
    let centers = [
        [3.2, 3.0, 2.8],
        [5.8, 6.0, 3.2],
        [2.6, 5.5, 5.6],
        [6.2, 3.5, 6.4],
        [3.4, 2.8, 8.8],
        [5.6, 6.2, 9.2],
    ];
    let sigmas = [1.25; 6];
    let map = BasisGridMap::lowdin_gaussian_orbitals(grid, &centers, &sigmas).unwrap();
    let settings = tight_solver_settings();
    let eps_r = 2.2;

    // 1. V = 0 invariance.
    let cfg0 = NegfPoisson3dConfig::symmetric(0.05, 0.0, 0.04, eps_r);
    let res0 =
        solve_poisson_negf_3d(KeldyshSystem::TwoTerminal(&sys), &map, &cfg0, &settings).unwrap();
    assert_eq!(res0.iterations, 0);
    assert!(res0.current_au.abs() <= 1.0e-13);

    // 2. Finite bias V = 0.25, 0.50 Ha: convergence, nontrivial 3D screening, conservation, gauge.
    for &bias in &[0.25_f64, 0.50] {
        let mut cfg_a = NegfPoisson3dConfig::symmetric(0.05, bias, 0.04, eps_r);
        cfg_a.bias_split = 0.3;
        let mut cfg_b = cfg_a.clone();
        cfg_b.bias_split = 0.7;

        let res_a =
            solve_poisson_negf_3d(KeldyshSystem::TwoTerminal(&sys), &map, &cfg_a, &settings)
                .unwrap();
        let res_b =
            solve_poisson_negf_3d(KeldyshSystem::TwoTerminal(&sys), &map, &cfg_b, &settings)
                .unwrap();

        // Compare converged Delta H against bare vacuum-ramp projection to verify nontrivial screening.
        let ramp_bc =
            DirichletZBoundary::uniform_electron_energies(res_a.v_left_ha, res_a.v_right_ha)
                .unwrap();
        let ramp_sol =
            solve_mixed_poisson(grid, eps_r, &ChargeDensityGrid::zero(&grid), &ramp_bc).unwrap();
        let dh_ramp = map
            .project_electron_potential(&ramp_sol.electron_potential_energy_ha())
            .unwrap();
        let screening_norm = frobenius(&(&res_a.projected_delta_h_ha - &dh_ramp));
        assert!(
            screening_norm > 1.0e-3,
            "V={bias}: expected nontrivial 3D Hartree screening, got {screening_norm:.3e}"
        );

        assert!(res_a.iterations >= 2);
        assert!(res_a.scf_delta_h_residual_ha <= cfg_a.tol_scf_ha);
        assert!(res_a.delta_h_hermiticity_error_ha <= 1.0e-14);
        assert!(
            res_a
                .poisson_diagnostics
                .max_discrete_residual_ha_per_e_bohr2
                <= 1.0e-12
        );
        assert!(res_a.poisson_diagnostics.gauss_flux_balance_error <= 1.0e-12);
        assert!(res_a.charge_deposition_error_e <= 1.0e-11);
        assert!(res_a.transmission_reciprocity_error_au <= 1.0e-12);
        assert!(res_a.signed_terminal_window_continuity_error_au <= 1.0e-9);
        assert!(res_a.max_interior_bond_divergence_au.unwrap() <= 1.0e-9);
        assert!(res_a.anchor_diff_frob <= 1.0e-9);
        assert!(res_a.current_au > 0.0);

        let i_diff = (res_a.current_au - res_b.current_au).abs();
        let rho_diff = frobenius(&(&res_a.rho - &res_b.rho));
        assert!(i_diff <= 1.0e-9, "V={bias}: gauge I_diff={i_diff:.3e}");
        assert!(
            rho_diff <= 1.0e-9,
            "V={bias}: gauge rho_diff={rho_diff:.3e}"
        );
        println!(
            "bent_3d_device V={bias}: iters={}, I_au={:.6}, screen={screening_norm:.3e}, \
             gauss_err={:.3e}, q_dep_err={:.3e}, t_recip={:.3e}, mw_cont={:.3e}, \
             bond_div={:.3e}, gauge_I={i_diff:.3e}",
            res_a.iterations,
            res_a.current_au,
            res_a.poisson_diagnostics.gauss_flux_balance_error,
            res_a.charge_deposition_error_e,
            res_a.transmission_reciprocity_error_au,
            res_a.signed_terminal_window_continuity_error_au,
            res_a.max_interior_bond_divergence_au.unwrap()
        );
    }
}

#[test]
fn adjoint_projection_identity_and_fail_closed_failure_modes() {
    let grid = MixedPoissonGrid::new([Bohr(8.0), Bohr(8.0), Bohr(10.0)], [6, 6, 9]).unwrap();
    let centers = [[3.0, 3.0, 3.0], [5.0, 5.0, 6.5]];
    let sigmas = [1.2, 1.2];
    let map_o = BasisGridMap::lowdin_gaussian_orbitals(grid, &centers, &sigmas).unwrap();

    // 1. Exact variational adjoint identity:
    //    Tr(Delta rho_orb * Delta H) == sum_{int} delta_n_e(r) * U_el(r) * dV.
    let mut drho = Mat::<C64>::zeros(2, 2);
    drho[(0, 0)] = C64::new(0.17, 0.0);
    drho[(1, 1)] = C64::new(-0.11, 0.0);
    drho[(0, 1)] = C64::new(0.06, -0.04);
    drho[(1, 0)] = C64::new(0.06, 0.04);
    let u_field = Array3::from_shape_fn(grid.dims(), |(i, j, k)| {
        0.2 * (i as f64) - 0.15 * (j as f64) + 0.08 * (k as f64)
    });
    let delta_ne = map_o.map_excess_electron_density(&drho, 2).unwrap();
    let delta_h = map_o.project_electron_potential(&u_field).unwrap();
    assert!(hermiticity_deviation(&delta_h) <= 1.0e-15);

    let mut lhs = 0.0_f64;
    for a in 0..2 {
        for b in 0..2 {
            lhs += (2.0 * drho[(a, b)] * delta_h[(b, a)]).re;
        }
    }
    let dv = grid.voxel_volume_bohr3();
    let mut rhs = 0.0_f64;
    for i in 0..grid.dims()[0] {
        for j in 0..grid.dims()[1] {
            for k in 1..(grid.dims()[2] - 1) {
                rhs += delta_ne[[i, j, k]] * u_field[[i, j, k]] * dv;
            }
        }
    }
    assert!(
        (lhs - rhs).abs() <= 1.0e-13,
        "adjoint identity failed: lhs={lhs:.16e}, rhs={rhs:.16e}"
    );

    // 2. Unsupported energy unit ("eV") rejected fail-closed.
    let mut ev_sys = build_1d_chain_ha(&[0.0, 0.2], 1.0);
    ev_sys.energy_unit = "eV".to_string();
    let cfg = NegfPoisson3dConfig::symmetric(0.0, 0.2, 0.04, 1.0);
    let settings = tight_solver_settings();
    assert!(matches!(
        solve_poisson_negf_3d(KeldyshSystem::TwoTerminal(&ev_sys), &map_o, &cfg, &settings),
        Err(NegfPoisson3dError::UnsupportedEnergyUnit { .. })
    ));

    // 3. Outer SCF non-convergence failure mode (`max_iterations = 1` on strongly coupled device).
    let sys_ha = build_1d_chain_ha(&[0.0, 0.5], 1.0);
    let mut bad_iter_cfg = NegfPoisson3dConfig::symmetric(0.0, 0.5, 0.04, 1.0);
    bad_iter_cfg.max_iterations = 1;
    assert!(matches!(
        solve_poisson_negf_3d(
            KeldyshSystem::TwoTerminal(&sys_ha),
            &map_o,
            &bad_iter_cfg,
            &settings
        ),
        Err(NegfPoisson3dError::ScfNotConverged {
            iterations: 1,
            max_iterations: 1,
            ..
        })
    ));

    // 4. Boundary-plane support violation rejected fail-closed.
    let mut bc_bad = Array3::<f64>::zeros(grid.dims());
    bc_bad[[1, 1, 0]] = 0.1;
    assert!(matches!(
        BasisGridMap::from_site_weights(grid, vec![bc_bad]),
        Err(NegfPoisson3dError::BoundarySupportViolation { .. })
    ));

    // 5. Unnormalized site weight and negative site weight rejected fail-closed.
    let unnorm = Array3::from_shape_fn(grid.dims(), |(_i, _j, k)| if k == 4 { 0.5 } else { 0.0 });
    assert!(matches!(
        BasisGridMap::from_site_weights(grid, vec![unnorm]),
        Err(NegfPoisson3dError::BasisNormalization { .. })
    ));
    let mut neg_w = Array3::<f64>::zeros(grid.dims());
    neg_w[[2, 2, 4]] = -1.0e-3;
    assert!(matches!(
        BasisGridMap::from_site_weights(grid, vec![neg_w]),
        Err(NegfPoisson3dError::NegativeSiteWeight { .. })
    ));

    // 6. Non-orthogonal raw orbitals rejected directly; linearly dependent rejected in Löwdin.
    let raw_g = Array3::from_shape_fn(grid.dims(), |(i, j, k)| {
        if k == 0 || k == grid.dims()[2] - 1 {
            0.0
        } else {
            let x = grid.x_bohr(i).unwrap().0 - 4.0;
            let y = grid.y_bohr(j).unwrap().0 - 4.0;
            let z = grid.z_bohr(k).unwrap().0 - 5.0;
            (-(x * x + y * y + z * z) / 4.0).exp()
        }
    });
    assert!(matches!(
        BasisGridMap::from_orthonormal_real_orbitals(grid, vec![raw_g.clone(), raw_g.clone()]),
        Err(NegfPoisson3dError::BasisNonOrthogonal { .. })
    ));
    assert!(matches!(
        BasisGridMap::from_lowdin_orthogonalized_real_orbitals(grid, &[raw_g.clone(), raw_g]),
        Err(NegfPoisson3dError::SingularBasisOverlap { .. })
    ));

    // 7. Invalid config parameters, external charge shape/NaN, non-Hermitian ref/H, Ozaki failure.
    let mut bad_split = cfg.clone();
    bad_split.bias_split = 1.5;
    assert!(matches!(
        solve_poisson_negf_3d(
            KeldyshSystem::TwoTerminal(&sys_ha),
            &map_o,
            &bad_split,
            &settings
        ),
        Err(NegfPoisson3dError::InvalidParameter { .. })
    ));
    let mut bad_eps = cfg.clone();
    bad_eps.relative_permittivity = 0.5;
    assert!(matches!(
        solve_poisson_negf_3d(
            KeldyshSystem::TwoTerminal(&sys_ha),
            &map_o,
            &bad_eps,
            &settings
        ),
        Err(NegfPoisson3dError::InvalidParameter { .. })
    ));
    let mut bad_mix = cfg.clone();
    bad_mix.mixing = 0.0;
    assert!(matches!(
        solve_poisson_negf_3d(
            KeldyshSystem::TwoTerminal(&sys_ha),
            &map_o,
            &bad_mix,
            &settings
        ),
        Err(NegfPoisson3dError::InvalidParameter { .. })
    ));
    let mut bad_ext = cfg.clone();
    bad_ext.external_charge_e_per_bohr3 = Some(Array3::zeros((6, 6, 10)));
    assert!(matches!(
        solve_poisson_negf_3d(
            KeldyshSystem::TwoTerminal(&sys_ha),
            &map_o,
            &bad_ext,
            &settings
        ),
        Err(NegfPoisson3dError::ExternalChargeShapeMismatch { .. })
    ));
    let mut nan_ext = cfg.clone();
    let mut nan_arr = Array3::zeros(grid.dims());
    nan_arr[[1, 1, 2]] = f64::NAN;
    nan_ext.external_charge_e_per_bohr3 = Some(nan_arr);
    assert!(matches!(
        solve_poisson_negf_3d(
            KeldyshSystem::TwoTerminal(&sys_ha),
            &map_o,
            &nan_ext,
            &settings
        ),
        Err(NegfPoisson3dError::NonFiniteExternalCharge)
    ));
    let mut bad_ref = cfg.clone();
    let mut nh_ref = Mat::<C64>::zeros(2, 2);
    nh_ref[(0, 1)] = C64::new(0.5, 0.0);
    bad_ref.reference_density = ReferenceDensityMatrix::ExplicitSingleSpin(nh_ref);
    assert!(matches!(
        solve_poisson_negf_3d(
            KeldyshSystem::TwoTerminal(&sys_ha),
            &map_o,
            &bad_ref,
            &settings
        ),
        Err(NegfPoisson3dError::NonHermitianReference { .. })
    ));
    let mut bad_ozaki = cfg.clone();
    bad_ozaki.ozaki_poles = 2;
    bad_ozaki.max_ozaki_poles = 2;
    assert!(matches!(
        solve_poisson_negf_3d(
            KeldyshSystem::TwoTerminal(&sys_ha),
            &map_o,
            &bad_ozaki,
            &settings
        ),
        Err(NegfPoisson3dError::Keldysh(_))
    ));
    let mut nh_sys = sys_ha;
    nh_sys.device[(0, 1)] = C64::new(-1.0, 0.5);
    assert!(matches!(
        solve_poisson_negf_3d(KeldyshSystem::TwoTerminal(&nh_sys), &map_o, &cfg, &settings),
        Err(NegfPoisson3dError::Greens(_))
    ));

    println!(
        "adjoint_and_fail_closed: PASS (adjoint err <= 1e-13, all 15 negative controls rejected)"
    );
}

#[test]
fn signed_terminal_third_absorbing_reservoir_negative_control() {
    // Analytic single-level negative control: adding a third absorbing reservoir
    // Gamma_3 > 0 preserves T_LR == T_RL identically, while physical signed lead
    // influxes fail to sum to zero (I_L^in + I_R^in = absorbed third-bath current > 0).
    let e0 = 0.15;
    let gamma_l = 0.25;
    let gamma_r = 0.15;
    let gamma_3 = 0.10;
    let wb = WideBandSystem::single_level(e0, gamma_l, gamma_r, "Ha");
    let mut g3_mat = Mat::<C64>::zeros(1, 1);
    g3_mat[(0, 0)] = C64::new(gamma_3, 0.0);

    let mu_l = 0.25;
    let mu_r = -0.25;
    let kt = 0.04;
    let tail = 40.0;
    let settings = tight_solver_settings();

    // 1. Pointwise check: T_LR == T_RL even with Gamma_3 > 0, while j_L + j_R > 0.
    let pt_lossy = meir_wingreen_signed_influx_at_energy(
        KeldyshSystem::WideBand(&wb),
        0.10,
        mu_l,
        kt,
        mu_r,
        kt,
        Some(&g3_mat),
        &settings,
    )
    .unwrap();
    let gamma_tot = gamma_l + gamma_r + gamma_3;
    let denom = (0.10 - e0).powi(2) + (0.5 * gamma_tot).powi(2);
    let fl = fermi_dirac(0.10, mu_l, kt);
    let fr = fermi_dirac(0.10, mu_r, kt);
    let expected_leak = (fl * gamma_l + fr * gamma_r) * gamma_3 / denom;
    assert!((pt_lossy.t_lr - pt_lossy.t_rl).abs() <= 1.0e-15);
    assert!(((pt_lossy.j_left + pt_lossy.j_right) - expected_leak).abs() <= 1.0e-14);
    assert!(expected_leak > 0.1);

    // 2. Integrated bias-window check with Gamma_3 > 0 vs exact independent quadrature.
    let (il_lossy, ir_lossy) = integrate_signed_terminal_window(
        KeldyshSystem::WideBand(&wb),
        mu_l,
        kt,
        mu_r,
        kt,
        1,
        tail,
        1.0e-12,
        1.0e-10,
        4096,
        Some(&g3_mat),
        &settings,
    )
    .unwrap();
    let e_lo = mu_r - tail * kt;
    let e_hi = mu_l + tail * kt;
    let n_steps = 8000_usize; // even count for 4th-order composite Simpson's rule.
    let de = (e_hi - e_lo) / n_steps as f64;
    let integrand = |e: f64| -> f64 {
        let d = (e - e0).powi(2) + (0.5 * gamma_tot).powi(2);
        let fl_e = fermi_dirac(e, mu_l, kt);
        let fr_e = fermi_dirac(e, mu_r, kt);
        (fl_e * gamma_l + fr_e * gamma_r) * gamma_3 / d
    };
    let mut simpson_sum = integrand(e_lo) + integrand(e_hi);
    for k in 1..n_steps {
        let e = e_lo + (k as f64) * de;
        let w = if k % 2 == 1 { 4.0 } else { 2.0 };
        simpson_sum += w * integrand(e);
    }
    let analytic_leak = simpson_sum * (de / 3.0) / (2.0 * PI);
    let measured_leak = il_lossy + ir_lossy;
    assert!(measured_leak > 1.0e-2);
    assert!(
        (measured_leak - analytic_leak).abs() <= 1.0e-11,
        "lossy leak={measured_leak:.12e} vs analytic={analytic_leak:.12e}"
    );

    // 3. Control with Gamma_3 = 0: signed terminal influxes sum to zero to <= 1e-13.
    let (il_clean, ir_clean) = integrate_signed_terminal_window(
        KeldyshSystem::WideBand(&wb),
        mu_l,
        kt,
        mu_r,
        kt,
        1,
        tail,
        1.0e-12,
        1.0e-10,
        4096,
        None,
        &settings,
    )
    .unwrap();
    assert!((il_clean + ir_clean).abs() <= 1.0e-13);
    assert!(il_clean > 1.0e-2 && ir_clean < -1.0e-2);
    println!(
        "absorbing_reservoir_canary: |T_LR-T_RL|={:.3e}, lossy(I_L+I_R)={measured_leak:.6e} \
         (analytic={analytic_leak:.6e}), clean|I_L+I_R|={:.3e}",
        (pt_lossy.t_lr - pt_lossy.t_rl).abs(),
        (il_clean + ir_clean).abs()
    );
}

#[test]
fn signed_terminal_and_bond_current_continuity_with_eta_sensitivity() {
    // 6-orbital 3D non-coplanar bent two-path junction with strictly interior sites {2, 3}.
    let mut device = Mat::<C64>::zeros(6, 6);
    for (i, &e) in [0.15, -0.05, 0.42, -0.18, 0.28, 0.08].iter().enumerate() {
        device[(i, i)] = C64::new(e, 0.0);
    }
    for &(i, j, t) in &[
        (0, 1, -0.30),
        (0, 2, -0.75),
        (1, 3, -0.85),
        (0, 3, -0.20),
        (2, 3, -0.45),
        (2, 4, -0.80),
        (3, 5, -0.70),
        (2, 5, -0.18),
        (4, 5, -0.35),
    ] {
        device[(i, j)] = C64::new(t, 0.0);
        device[(j, i)] = C64::new(t, 0.0);
    }
    let mut h00 = Mat::<C64>::zeros(2, 2);
    h00[(0, 1)] = C64::new(-0.30, 0.0);
    h00[(1, 0)] = C64::new(-0.30, 0.0);
    let mut h01 = Mat::<C64>::zeros(2, 2);
    h01[(0, 0)] = C64::new(-1.0, 0.0);
    h01[(1, 1)] = C64::new(-1.0, 0.0);
    let mut v_ld = Mat::<C64>::zeros(2, 6);
    v_ld[(0, 0)] = C64::new(-0.85, 0.0);
    v_ld[(1, 1)] = C64::new(-0.65, 0.0);
    let mut v_dr = Mat::<C64>::zeros(6, 2);
    v_dr[(4, 0)] = C64::new(-0.70, 0.0);
    v_dr[(5, 1)] = C64::new(-0.90, 0.0);
    let sys = TwoTerminalSystem {
        device,
        left: Lead {
            h00: h00.clone(),
            h01: h01.clone(),
        },
        v_left_device: v_ld,
        right: Lead { h00, h01 },
        v_device_right: v_dr,
        energy_unit: "Ha".to_string(),
    };

    let grid = MixedPoissonGrid::new([Bohr(9.0), Bohr(9.0), Bohr(12.0)], [10, 10, 15]).unwrap();
    let centers = [
        [3.2, 3.0, 2.8],
        [5.8, 6.0, 3.2],
        [2.6, 5.5, 5.6],
        [6.2, 3.5, 6.4],
        [3.4, 2.8, 8.8],
        [5.6, 6.2, 9.2],
    ];
    let map = BasisGridMap::lowdin_gaussian_orbitals(grid, &centers, &[1.25; 6]).unwrap();
    let cfg = NegfPoisson3dConfig::symmetric(0.05, 0.40, 0.04, 2.2);

    let mut mw_errs = Vec::new();
    let mut bond_divs = Vec::new();
    for &eta in &[1.0e-5_f64, 1.0e-8, 1.0e-11] {
        let settings = SolverSettings {
            eta,
            ..SolverSettings::default()
        };
        let mut cfg_eta = cfg.clone();
        // Dual-anchor discrepancy is also O(eta); allow relaxed audit at coarse eta = 1e-5.
        cfg_eta.anchor_tol = Some((1.0e-9_f64).max(1.0e2 * eta));
        let res =
            solve_poisson_negf_3d(KeldyshSystem::TwoTerminal(&sys), &map, &cfg_eta, &settings)
                .unwrap();

        let h_star = &sys.device + &res.projected_delta_h_ha;
        let bonds = bond_current_matrix_au(&h_star, &res.rho, res.spin_degeneracy);
        let cut_left = bond_cut_current_au(&bonds, &[0, 1]);
        let cut_right = bond_cut_current_au(&bonds, &[0, 1, 2, 3]);
        let bond_div = res.max_interior_bond_divergence_au.unwrap();
        let mw_err = res.signed_terminal_window_continuity_error_au;

        mw_errs.push(mw_err);
        bond_divs.push(bond_div);
        println!(
            "eta_sweep eta={eta:.0e}: I_L={:.6}, I_R={:.6}, mw_cont_err={mw_err:.3e}, \
             bond_div={bond_div:.3e}, cut_L={cut_left:.6}, cut_R={cut_right:.6}, \
             I_landauer={:.6}",
            res.signed_terminal_window_left_au, res.signed_terminal_window_right_au, res.current_au
        );

        if eta <= 1.0e-10 {
            assert!(mw_err <= 1.0e-9, "fine-eta mw_cont_err={mw_err:.3e}");
            assert!(bond_div <= 1.0e-9, "fine-eta bond_div={bond_div:.3e}");
            assert!((res.signed_terminal_window_left_au - res.current_au).abs() <= 1.0e-9);
            assert!((res.signed_terminal_window_right_au + res.current_au).abs() <= 1.0e-9);
            assert!((cut_left - cut_right).abs() <= 1.0e-9);
            assert!((cut_left - res.current_au).abs() <= 1.0e-9);
        }
    }

    // Explicit O(eta) convergence: each 1e-3 drop in eta must reduce both continuity
    // residuals by at least 1e2x.
    assert!(
        mw_errs[1] < 1.0e-2 * mw_errs[0] && mw_errs[2] < 1.0e-2 * mw_errs[1],
        "expected O(eta) scaling for signed-terminal residual, got {mw_errs:?}"
    );
    assert!(
        bond_divs[1] < 1.0e-2 * bond_divs[0] && bond_divs[2] < 1.0e-2 * bond_divs[1],
        "expected O(eta) scaling for interior bond divergence, got {bond_divs:?}"
    );
}

#[test]
fn separate_charge_deposition_and_discrete_gauss_law_audits() {
    // Explicitly separates (A) basis-to-grid charge deposition conservation from
    // (B) 3D Poisson solver discrete Gauss-law flux balance.
    let grid = MixedPoissonGrid::new([Bohr(8.0), Bohr(8.0), Bohr(10.0)], [8, 8, 13]).unwrap();
    let centers = [[3.0, 2.5, 3.0], [5.0, 5.5, 7.0]];
    let map = BasisGridMap::lowdin_gaussian_orbitals(grid, &centers, &[1.2, 1.2]).unwrap();

    // (A) Charge deposition test alone (no Poisson solve).
    let mut drho = Mat::<C64>::zeros(2, 2);
    drho[(0, 0)] = C64::new(0.21, 0.0);
    drho[(1, 1)] = C64::new(-0.09, 0.0);
    drho[(0, 1)] = C64::new(0.05, -0.03);
    drho[(1, 0)] = C64::new(0.05, 0.03);
    let delta_ne = map.map_excess_electron_density(&drho, 2).unwrap();
    let [nx, ny, nz] = grid.dims();
    let mut bc_max = 0.0_f64;
    let mut int_sum = 0.0_f64;
    for i in 0..nx {
        for j in 0..ny {
            bc_max = bc_max
                .max(delta_ne[[i, j, 0]].abs())
                .max(delta_ne[[i, j, nz - 1]].abs());
            for k in 1..(nz - 1) {
                int_sum += delta_ne[[i, j, k]];
            }
        }
    }
    let deposited_electrons = int_sum * grid.voxel_volume_bohr3();
    let expected_electrons = 2.0 * (drho[(0, 0)].re + drho[(1, 1)].re);
    assert_eq!(bc_max, 0.0, "charge deposition leaked onto Dirichlet plane");
    assert!(
        (deposited_electrons - expected_electrons).abs() <= 1.0e-12,
        "charge deposition mismatch: {deposited_electrons:.15e} vs {expected_electrons:.15e}"
    );

    // (B) Separate discrete Gauss-law flux balance test on the deposited charge.
    let eps_r = 2.5;
    let charge = ChargeDensityGrid::from_electron_density_delta(&delta_ne).unwrap();
    let bc = DirichletZBoundary::uniform_potentials(
        ElectrostaticPotentialHaPerE(0.15),
        ElectrostaticPotentialHaPerE(-0.25),
    )
    .unwrap();
    let psol = solve_mixed_poisson(grid, eps_r, &charge, &bc).unwrap();
    let diag = psol.diagnostics();
    let expected_flux_diff = (4.0 * PI / eps_r) * (-deposited_electrons);
    let actual_flux_diff =
        diag.right_boundary_flux_ha_bohr_per_e - diag.left_boundary_flux_ha_bohr_per_e;
    assert!((actual_flux_diff - expected_flux_diff).abs() <= 1.0e-12);
    assert!(diag.gauss_flux_balance_error <= 1.0e-12);
    println!(
        "separate_charge_and_gauss: q_dep_err={:.3e}, gauss_err={:.3e}",
        (deposited_electrons - expected_electrons).abs(),
        diag.gauss_flux_balance_error
    );
}
