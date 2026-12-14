//! Independent manufactured-solution, convergence, conservation, invariance,
//! and fail-closed validation tests for `dft_physics::mixed_poisson` (Stage 4D-3D).

use dft_geometry::Cell;
use dft_physics::mixed_poisson::{
    ChargeDensityGrid, DirichletZBoundary, MixedPoissonError, MixedPoissonGrid, MixedPoissonSolver,
    ZEndpointConvention, apply_discrete_neg_laplacian_interior, solve_mixed_poisson,
};
use dft_units::{Bohr, ElectronPotentialEnergyHa, ElectrostaticPotentialHaPerE};
use ndarray::{Array2, Array3, ShapeBuilder};
use std::f64::consts::{PI, TAU};

fn max_abs_diff_3d(a: &Array3<f64>, b: &Array3<f64>) -> f64 {
    assert_eq!(a.shape(), b.shape());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

fn rms_diff_3d(a: &Array3<f64>, b: &Array3<f64>) -> f64 {
    assert_eq!(a.shape(), b.shape());
    let sum_sq: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let d = x - y;
            d * d
        })
        .sum();
    (sum_sq / a.len() as f64).sqrt()
}

/// Independent inline real-space 7-point residual check that does not call any
/// helper inside `mixed_poisson.rs`.
fn independent_7pt_residual_max(
    grid: &MixedPoissonGrid,
    eps_r: f64,
    rho: &Array3<f64>,
    phi: &Array3<f64>,
) -> f64 {
    let [nx, ny, nz] = grid.dims();
    let [dx, dy, dz] = grid.spacing_bohr().map(|b| b.0);
    let idx2 = 1.0 / (dx * dx);
    let idy2 = 1.0 / (dy * dy);
    let idz2 = 1.0 / (dz * dz);
    let rhs_scale = 4.0 * PI / eps_r;
    let mut max_r = 0.0_f64;
    for i in 0..nx {
        let im = (i + nx - 1) % nx;
        let ip = (i + 1) % nx;
        for j in 0..ny {
            let jm = (j + ny - 1) % ny;
            let jp = (j + 1) % ny;
            for k in 1..(nz - 1) {
                let c = phi[[i, j, k]];
                let lap = (phi[[im, j, k]] - 2.0 * c + phi[[ip, j, k]]) * idx2
                    + (phi[[i, jm, k]] - 2.0 * c + phi[[i, jp, k]]) * idy2
                    + (phi[[i, j, k - 1]] - 2.0 * c + phi[[i, j, k + 1]]) * idz2;
                let r = (-lap - rhs_scale * rho[[i, j, k]]).abs();
                max_r = max_r.max(r);
            }
        }
    }
    max_r
}

#[test]
fn vacuum_nonzero_boundary_ramp_and_parallel_plate_field() {
    let phi_l = ElectrostaticPotentialHaPerE(-0.35);
    let phi_r = ElectrostaticPotentialHaPerE(0.85);
    let lx = 7.5;
    let ly = 5.2;
    let lz = 12.0;

    for dims in [[8, 6, 17], [4, 4, 3], [1, 1, 11], [5, 7, 10]] {
        let grid = MixedPoissonGrid::new([Bohr(lx), Bohr(ly), Bohr(lz)], dims).unwrap();
        assert_eq!(
            grid.endpoint_convention(),
            ZEndpointConvention::InclusiveDirichletPlanes
        );
        let rho = ChargeDensityGrid::zero(&grid);
        let bc = DirichletZBoundary::uniform_potentials(phi_l, phi_r).unwrap();

        let sol_vac = solve_mixed_poisson(grid, 1.0, &rho, &bc).unwrap();
        let sol_diel = solve_mixed_poisson(grid, 11.7, &rho, &bc).unwrap();

        let expected_phi = Array3::from_shape_fn(dims, |(_i, _j, k)| {
            let z = grid.z_bohr(k).unwrap().0;
            phi_l.0 + (phi_r.0 - phi_l.0) * (z / lz)
        });
        let err_vac = max_abs_diff_3d(sol_vac.electrostatic_potential_ha_per_e(), &expected_phi);
        let err_diel = max_abs_diff_3d(
            sol_vac.electrostatic_potential_ha_per_e(),
            sol_diel.electrostatic_potential_ha_per_e(),
        );
        assert!(
            err_vac < 1.0e-14,
            "dims={dims:?}: vacuum ramp err={err_vac:.3e}"
        );
        assert!(
            err_diel < 1.0e-14,
            "dims={dims:?}: vacuum ramp should be eps_r-invariant, diff={err_diel:.3e}"
        );

        // Verify electron potential energy U_el = -phi everywhere.
        let u_el = sol_vac.electron_potential_energy_ha();
        let expected_u = expected_phi.mapv(|v| -v);
        assert!(max_abs_diff_3d(&u_el, &expected_u) < 1.0e-14);
        assert_eq!(
            sol_vac.electron_energy_at(0, 0, 0).unwrap(),
            phi_l.to_electron_energy()
        );
        assert_eq!(
            sol_vac.electron_energy_at(0, 0, dims[2] - 1).unwrap(),
            phi_r.to_electron_energy()
        );

        // Verify uniform electric field E_z = -(phi_R - phi_L) / L_z and flux balance.
        let expected_flux = -(phi_r.0 - phi_l.0) / lz * (lx * ly);
        let diag = sol_vac.diagnostics();
        assert!(diag.max_discrete_residual_ha_per_e_bohr2 < 1.0e-13);
        assert_eq!(diag.max_boundary_error_ha_per_e, 0.0);
        assert!(diag.max_fft_imaginary_residual_ha_per_e < 1.0e-14);
        assert!((diag.left_boundary_flux_ha_bohr_per_e - expected_flux).abs() < 1.0e-12);
        assert!((diag.right_boundary_flux_ha_bohr_per_e - expected_flux).abs() < 1.0e-12);
        assert!(diag.gauss_flux_balance_error < 1.0e-12);
        assert_eq!(diag.interior_charge_e, 0.0);

        // Verify Planes boundary filled with constants matches Uniform boundary.
        let plane_bc = DirichletZBoundary::planes_ha_per_e(
            Array2::from_elem((dims[0], dims[1]), phi_l.0),
            Array2::from_elem((dims[0], dims[1]), phi_r.0),
        )
        .unwrap();
        let sol_plane = solve_mixed_poisson(grid, 1.0, &rho, &plane_bc).unwrap();
        let plane_diff = max_abs_diff_3d(
            sol_vac.electrostatic_potential_ha_per_e(),
            sol_plane.electrostatic_potential_ha_per_e(),
        );
        assert!(
            plane_diff < 1.0e-13,
            "plane vs uniform diff={plane_diff:.3e}"
        );

        // Verify uniform_electron_energies boundary constructor sign contract.
        let u_bc = DirichletZBoundary::uniform_electron_energies(
            ElectronPotentialEnergyHa(0.35),
            ElectronPotentialEnergyHa(-0.85),
        )
        .unwrap();
        let sol_u_bc = solve_mixed_poisson(grid, 1.0, &rho, &u_bc).unwrap();
        assert!(
            max_abs_diff_3d(
                sol_vac.electrostatic_potential_ha_per_e(),
                sol_u_bc.electrostatic_potential_ha_per_e()
            ) < 1.0e-15
        );
    }
    println!("vacuum_ramp: PASS across 4 orthorhombic grids (err < 1e-14 Ha/e, eps_r-invariant)");
}

#[test]
fn transverse_fourier_harmonic_mode_discrete_exact_and_second_order_convergence() {
    let lx = 10.0;
    let ly = 12.0;
    let lz = 8.0;
    let mx = 1_usize;
    let my = 2_usize;
    let theta_x = 0.37;
    let theta_y = -0.51;
    let amp_l = 0.6;
    let amp_r = -0.4;
    let kx = TAU * (mx as f64) / lx;
    let ky = TAU * (my as f64) / ly;
    let kappa_cont = (kx * kx + ky * ky).sqrt();

    // Part A: exact discrete hyperbolic decay on a coarse non-cubic grid.
    let dims_disc = [12, 14, 17];
    let grid_disc = MixedPoissonGrid::new([Bohr(lx), Bohr(ly), Bohr(lz)], dims_disc).unwrap();
    let [dx, dy, dz] = grid_disc.spacing_bohr().map(|b| b.0);
    let sx = (PI * (mx as f64) / dims_disc[0] as f64).sin();
    let sy = (PI * (my as f64) / dims_disc[1] as f64).sin();
    let lambda_perp = (4.0 / (dx * dx)) * sx * sx + (4.0 / (dy * dy)) * sy * sy;
    let kappa_disc = (2.0 / dz) * (0.5 * dz * lambda_perp.sqrt()).asinh();

    let left = Array2::from_shape_fn((dims_disc[0], dims_disc[1]), |(i, j)| {
        let x = grid_disc.x_bohr(i).unwrap().0;
        let y = grid_disc.y_bohr(j).unwrap().0;
        amp_l * (kx * x + theta_x).cos() * (ky * y + theta_y).cos()
    });
    let right = Array2::from_shape_fn((dims_disc[0], dims_disc[1]), |(i, j)| {
        let x = grid_disc.x_bohr(i).unwrap().0;
        let y = grid_disc.y_bohr(j).unwrap().0;
        amp_r * (kx * x + theta_x).cos() * (ky * y + theta_y).cos()
    });
    let bc = DirichletZBoundary::planes_ha_per_e(left, right).unwrap();
    let rho = ChargeDensityGrid::zero(&grid_disc);
    let sol = solve_mixed_poisson(grid_disc, 1.0, &rho, &bc).unwrap();

    let denom_disc = (kappa_disc * lz).sinh();
    let exact_disc = Array3::from_shape_fn(dims_disc, |(i, j, k)| {
        let x = grid_disc.x_bohr(i).unwrap().0;
        let y = grid_disc.y_bohr(j).unwrap().0;
        let z = grid_disc.z_bohr(k).unwrap().0;
        let transverse = (kx * x + theta_x).cos() * (ky * y + theta_y).cos();
        let axial =
            (amp_l * (kappa_disc * (lz - z)).sinh() + amp_r * (kappa_disc * z).sinh()) / denom_disc;
        transverse * axial
    });
    let disc_err = max_abs_diff_3d(sol.electrostatic_potential_ha_per_e(), &exact_disc);
    let indep_res = independent_7pt_residual_max(
        &grid_disc,
        1.0,
        rho.as_array(),
        sol.electrostatic_potential_ha_per_e(),
    );
    assert!(
        disc_err < 1.0e-13,
        "discrete transverse harmonic error={disc_err:.3e}"
    );
    assert!(
        indep_res < 1.0e-12,
        "independent 7pt residual={indep_res:.3e}"
    );
    assert!(sol.diagnostics().gauss_flux_balance_error < 1.0e-12);

    // Part B: 2nd-order O(h^2) grid convergence to the continuous harmonic mode.
    let lz_conv = 6.0;
    let mut l2_errors = Vec::new();
    let mut linf_errors = Vec::new();
    let denom_cont = (kappa_cont * lz_conv).sinh();
    for &n in &[8_usize, 16, 32, 64] {
        let dims = [n, n, n + 1];
        let grid = MixedPoissonGrid::new([Bohr(lx), Bohr(ly), Bohr(lz_conv)], dims).unwrap();
        let l_plane = Array2::from_shape_fn((n, n), |(i, j)| {
            let x = grid.x_bohr(i).unwrap().0;
            let y = grid.y_bohr(j).unwrap().0;
            amp_l * (kx * x + theta_x).cos() * (ky * y + theta_y).cos()
        });
        let r_plane = Array2::from_shape_fn((n, n), |(i, j)| {
            let x = grid.x_bohr(i).unwrap().0;
            let y = grid.y_bohr(j).unwrap().0;
            amp_r * (kx * x + theta_x).cos() * (ky * y + theta_y).cos()
        });
        let bc_n = DirichletZBoundary::planes_ha_per_e(l_plane, r_plane).unwrap();
        let rho_n = ChargeDensityGrid::zero(&grid);
        let sol_n = solve_mixed_poisson(grid, 1.0, &rho_n, &bc_n).unwrap();
        let exact_cont = Array3::from_shape_fn(dims, |(i, j, k)| {
            let x = grid.x_bohr(i).unwrap().0;
            let y = grid.y_bohr(j).unwrap().0;
            let z = grid.z_bohr(k).unwrap().0;
            let transverse = (kx * x + theta_x).cos() * (ky * y + theta_y).cos();
            let axial = (amp_l * (kappa_cont * (lz_conv - z)).sinh()
                + amp_r * (kappa_cont * z).sinh())
                / denom_cont;
            transverse * axial
        });
        l2_errors.push((
            n,
            rms_diff_3d(sol_n.electrostatic_potential_ha_per_e(), &exact_cont),
        ));
        linf_errors.push((
            n,
            max_abs_diff_3d(sol_n.electrostatic_potential_ha_per_e(), &exact_cont),
        ));
    }

    let l2_orders: Vec<f64> = l2_errors
        .windows(2)
        .map(|w| (w[0].1 / w[1].1).log2())
        .collect();
    let linf_orders: Vec<f64> = linf_errors
        .windows(2)
        .map(|w| (w[0].1 / w[1].1).log2())
        .collect();
    println!(
        "transverse_harmonic: discrete_err={disc_err:.3e}, indep_res={indep_res:.3e}, \
         l2_orders={l2_orders:.4?}, linf_orders={linf_orders:.4?}"
    );
    assert!(
        l2_orders[1] > 1.95
            && l2_orders[1] < 2.05
            && l2_orders[2] > 1.98
            && l2_orders[2] < 2.02
            && linf_orders[2] > 1.95
            && linf_orders[2] < 2.05,
        "expected O(h^2) convergence, got l2_orders={l2_orders:?}, linf_orders={linf_orders:?}"
    );
}

#[test]
fn transverse_fourier_3d_interior_source_discrete_exact_and_convergence() {
    let lx = 9.0;
    let ly = 7.0;
    let lz = 11.0;
    let eps_r = 3.9;
    let phi_l = ElectrostaticPotentialHaPerE(0.15);
    let phi_r = ElectrostaticPotentialHaPerE(-0.45);
    let mx = 2_usize;
    let my = 1_usize;
    let mz = 2_usize;
    let theta_x = 0.23;
    let theta_y = 0.89;
    let amp = 0.75;

    let kx = TAU * (mx as f64) / lx;
    let ky = TAU * (my as f64) / ly;
    let kz = PI * (mz as f64) / lz;
    let cont_eig = kx * kx + ky * ky + kz * kz;

    // Part A: discrete exactness with the exact 7-point eigenvalue.
    let dims_disc = [10, 12, 15];
    let grid_disc = MixedPoissonGrid::new([Bohr(lx), Bohr(ly), Bohr(lz)], dims_disc).unwrap();
    let [dx, dy, dz] = grid_disc.spacing_bohr().map(|b| b.0);
    let sx = (PI * (mx as f64) / dims_disc[0] as f64).sin();
    let sy = (PI * (my as f64) / dims_disc[1] as f64).sin();
    let sz = (0.5 * kz * dz).sin();
    let disc_eig =
        (4.0 / (dx * dx)) * sx * sx + (4.0 / (dy * dy)) * sy * sy + (4.0 / (dz * dz)) * sz * sz;

    let exact_phi = Array3::from_shape_fn(dims_disc, |(i, j, k)| {
        let x = grid_disc.x_bohr(i).unwrap().0;
        let y = grid_disc.y_bohr(j).unwrap().0;
        let z = grid_disc.z_bohr(k).unwrap().0;
        phi_l.0
            + (phi_r.0 - phi_l.0) * (z / lz)
            + amp * (kx * x + theta_x).cos() * (ky * y + theta_y).sin() * (kz * z).sin()
    });
    let rho_disc_arr = Array3::from_shape_fn(dims_disc, |(i, j, k)| {
        let x = grid_disc.x_bohr(i).unwrap().0;
        let y = grid_disc.y_bohr(j).unwrap().0;
        let z = grid_disc.z_bohr(k).unwrap().0;
        (eps_r / (4.0 * PI))
            * disc_eig
            * amp
            * (kx * x + theta_x).cos()
            * (ky * y + theta_y).sin()
            * (kz * z).sin()
    });
    let rho_disc = ChargeDensityGrid::from_net_charge_e_per_bohr3(rho_disc_arr).unwrap();
    let bc = DirichletZBoundary::uniform_potentials(phi_l, phi_r).unwrap();
    let sol_disc = solve_mixed_poisson(grid_disc, eps_r, &rho_disc, &bc).unwrap();
    let disc_err = max_abs_diff_3d(sol_disc.electrostatic_potential_ha_per_e(), &exact_phi);
    assert!(
        disc_err < 1.0e-13,
        "3D interior-source discrete error={disc_err:.3e}"
    );
    assert!(sol_disc.diagnostics().max_discrete_residual_ha_per_e_bohr2 < 1.0e-12);
    assert!(sol_disc.diagnostics().gauss_flux_balance_error < 1.0e-12);

    // Part B: 2nd-order convergence to continuous PDE under uniform 3D refinement.
    let mut l2_errors = Vec::new();
    let mut linf_errors = Vec::new();
    for &n in &[8_usize, 16, 32, 64] {
        let dims = [n, n, n + 1];
        let grid = MixedPoissonGrid::new([Bohr(lx), Bohr(ly), Bohr(lz)], dims).unwrap();
        let rho_arr = Array3::from_shape_fn(dims, |(i, j, k)| {
            let x = grid.x_bohr(i).unwrap().0;
            let y = grid.y_bohr(j).unwrap().0;
            let z = grid.z_bohr(k).unwrap().0;
            (eps_r / (4.0 * PI))
                * cont_eig
                * amp
                * (kx * x + theta_x).cos()
                * (ky * y + theta_y).sin()
                * (kz * z).sin()
        });
        let exact_n = Array3::from_shape_fn(dims, |(i, j, k)| {
            let x = grid.x_bohr(i).unwrap().0;
            let y = grid.y_bohr(j).unwrap().0;
            let z = grid.z_bohr(k).unwrap().0;
            phi_l.0
                + (phi_r.0 - phi_l.0) * (z / lz)
                + amp * (kx * x + theta_x).cos() * (ky * y + theta_y).sin() * (kz * z).sin()
        });
        let rho_n = ChargeDensityGrid::from_net_charge_e_per_bohr3(rho_arr).unwrap();
        let sol_n = solve_mixed_poisson(grid, eps_r, &rho_n, &bc).unwrap();
        l2_errors.push((
            n,
            rms_diff_3d(sol_n.electrostatic_potential_ha_per_e(), &exact_n),
        ));
        linf_errors.push((
            n,
            max_abs_diff_3d(sol_n.electrostatic_potential_ha_per_e(), &exact_n),
        ));
    }
    let l2_orders: Vec<f64> = l2_errors
        .windows(2)
        .map(|w| (w[0].1 / w[1].1).log2())
        .collect();
    let linf_orders: Vec<f64> = linf_errors
        .windows(2)
        .map(|w| (w[0].1 / w[1].1).log2())
        .collect();
    println!(
        "transverse_3d_source: discrete_err={disc_err:.3e}, \
         l2_orders={l2_orders:.4?}, linf_orders={linf_orders:.4?}"
    );
    assert!(
        l2_orders[1] > 1.95
            && l2_orders[1] < 2.05
            && l2_orders[2] > 1.98
            && l2_orders[2] < 2.02
            && linf_orders[2] > 1.95
            && linf_orders[2] < 2.05,
        "expected O(h^2) 3D convergence, got l2_orders={l2_orders:?}, linf_orders={linf_orders:?}"
    );
}

#[test]
fn k_perp_zero_planar_sources_parabola_sinusoid_and_lever_rule() {
    let lx = 6.0;
    let ly = 8.0;
    let lz = 10.0;
    let eps_r = 2.5;
    let phi_l = ElectrostaticPotentialHaPerE(0.2);
    let phi_r = ElectrostaticPotentialHaPerE(-0.5);
    let bc = DirichletZBoundary::uniform_potentials(phi_l, phi_r).unwrap();

    // Part A: uniform planar charge density rho_0 -> exact quadratic parabola on every grid.
    let rho0 = 0.025;
    for &nz in &[5_usize, 17, 33] {
        let dims = [4, 6, nz];
        let grid = MixedPoissonGrid::new([Bohr(lx), Bohr(ly), Bohr(lz)], dims).unwrap();
        let rho =
            ChargeDensityGrid::from_net_charge_e_per_bohr3(Array3::from_elem(dims, rho0)).unwrap();
        let sol = solve_mixed_poisson(grid, eps_r, &rho, &bc).unwrap();
        let exact = Array3::from_shape_fn(dims, |(_i, _j, k)| {
            let z = grid.z_bohr(k).unwrap().0;
            phi_l.0 + (phi_r.0 - phi_l.0) * (z / lz) + (2.0 * PI * rho0 / eps_r) * z * (lz - z)
        });
        let err = max_abs_diff_3d(sol.electrostatic_potential_ha_per_e(), &exact);
        assert!(err < 1.0e-13, "nz={nz}: uniform parabola err={err:.3e}");
        assert!(sol.diagnostics().max_discrete_residual_ha_per_e_bohr2 < 1.0e-13);
        assert!(sol.diagnostics().gauss_flux_balance_error < 1.0e-12);
    }

    // Part B: smooth k_perp = 0 sinusoidal source -> strict O(dz^2) convergence.
    let m = 3.0;
    let kz = m * PI / lz;
    let rho_amp = 0.04;
    let mut sin_errors = Vec::new();
    for &n_seg in &[16_usize, 32, 64, 128] {
        let dims = [4, 4, n_seg + 1];
        let grid = MixedPoissonGrid::new([Bohr(lx), Bohr(ly), Bohr(lz)], dims).unwrap();
        let rho_arr = Array3::from_shape_fn(dims, |(_i, _j, k)| {
            let z = grid.z_bohr(k).unwrap().0;
            rho_amp * (kz * z).sin()
        });
        let exact = Array3::from_shape_fn(dims, |(_i, _j, k)| {
            let z = grid.z_bohr(k).unwrap().0;
            phi_l.0
                + (phi_r.0 - phi_l.0) * (z / lz)
                + (4.0 * PI * rho_amp / (eps_r * kz * kz)) * (kz * z).sin()
        });
        let rho = ChargeDensityGrid::from_net_charge_e_per_bohr3(rho_arr).unwrap();
        let sol = solve_mixed_poisson(grid, eps_r, &rho, &bc).unwrap();
        let err = max_abs_diff_3d(sol.electrostatic_potential_ha_per_e(), &exact);
        sin_errors.push((n_seg, err));
    }
    let sin_orders: Vec<f64> = sin_errors
        .windows(2)
        .map(|w| (w[0].1 / w[1].1).log2())
        .collect();
    assert!(
        sin_orders[1] > 1.98
            && sin_orders[1] < 2.02
            && sin_orders[2] > 1.99
            && sin_orders[2] < 2.01,
        "expected O(dz^2) k_perp=0 convergence, got {sin_orders:?}"
    );

    // Part C: off-center narrow positive planar Gaussian sheet -> lever-rule flux partitioning.
    let dims_sheet = [4, 4, 201];
    let grid_sheet = MixedPoissonGrid::new([Bohr(lx), Bohr(ly), Bohr(lz)], dims_sheet).unwrap();
    let z_c = 0.3 * lz;
    let sigma = 0.25;
    let sheet_arr = Array3::from_shape_fn(dims_sheet, |(_i, _j, k)| {
        let z = grid_sheet.z_bohr(k).unwrap().0;
        let dz_c = z - z_c;
        0.1 * (-0.5 * dz_c * dz_c / (sigma * sigma)).exp()
    });
    let sheet_rho = ChargeDensityGrid::from_net_charge_e_per_bohr3(sheet_arr).unwrap();
    let grounded = DirichletZBoundary::uniform_potentials(
        ElectrostaticPotentialHaPerE(0.0),
        ElectrostaticPotentialHaPerE(0.0),
    )
    .unwrap();
    let sol_sheet = solve_mixed_poisson(grid_sheet, 1.0, &sheet_rho, &grounded).unwrap();
    let diag = sol_sheet.diagnostics();
    assert!(diag.left_boundary_flux_ha_bohr_per_e < 0.0);
    assert!(diag.right_boundary_flux_ha_bohr_per_e > 0.0);
    assert!(diag.gauss_flux_balance_error < 1.0e-12);
    let lever_ratio =
        diag.right_boundary_flux_ha_bohr_per_e / (-diag.left_boundary_flux_ha_bohr_per_e);
    let expected_ratio = z_c / (lz - z_c);
    assert!(
        (lever_ratio - expected_ratio).abs() < 1.0e-6,
        "lever ratio={lever_ratio:.8}, expected={expected_ratio:.8}"
    );
    println!(
        "k_perp_zero: parabola<1e-13, sin_orders={sin_orders:.4?}, lever_ratio={lever_ratio:.8} (expected {expected_ratio:.8})"
    );
}

#[test]
fn independent_residual_flux_superposition_reuse_and_boundary_rho_invariance() {
    let dims = [12, 10, 21];
    let lx = 9.0;
    let ly = 7.5;
    let lz = 14.0;
    let eps_r = 4.2;
    let grid = MixedPoissonGrid::new([Bohr(lx), Bohr(ly), Bohr(lz)], dims).unwrap();

    let rho1_arr = Array3::from_shape_fn(dims, |(i, j, k)| {
        let x = grid.x_bohr(i).unwrap().0;
        let y = grid.y_bohr(j).unwrap().0;
        let z = grid.z_bohr(k).unwrap().0;
        let r2 = (x - 3.2).powi(2) + (y - 4.1).powi(2) + (z - 5.3).powi(2);
        0.08 * (-0.5 * r2 / 1.4).exp()
            + 0.015
                * (TAU * x / lx + 0.4).cos()
                * (TAU * 2.0 * y / ly - 0.2).sin()
                * (PI * z / lz).sin()
    });
    let rho2_arr = Array3::from_shape_fn(dims, |(i, j, k)| {
        let x = grid.x_bohr(i).unwrap().0;
        let y = grid.y_bohr(j).unwrap().0;
        let z = grid.z_bohr(k).unwrap().0;
        let r2 = (x - 6.1).powi(2) + (y - 2.3).powi(2) + (z - 9.4).powi(2);
        -0.06 * (-0.5 * r2 / 1.8).exp()
    });
    let rho_sum_arr = &rho1_arr + &rho2_arr;

    let bc1 = DirichletZBoundary::planes_ha_per_e(
        Array2::from_shape_fn((dims[0], dims[1]), |(i, j)| {
            let x = grid.x_bohr(i).unwrap().0;
            let y = grid.y_bohr(j).unwrap().0;
            0.25 + 0.1 * (TAU * x / lx).sin() - 0.05 * (TAU * y / ly).cos()
        }),
        Array2::from_shape_fn((dims[0], dims[1]), |(i, j)| {
            let x = grid.x_bohr(i).unwrap().0;
            let y = grid.y_bohr(j).unwrap().0;
            -0.4 + 0.08 * (TAU * x / lx + 0.3).cos() * (TAU * y / ly).sin()
        }),
    )
    .unwrap();
    let bc2 = DirichletZBoundary::uniform_potentials(
        ElectrostaticPotentialHaPerE(-0.18),
        ElectrostaticPotentialHaPerE(0.31),
    )
    .unwrap();
    let bc_sum = match (&bc1, &bc2) {
        (
            DirichletZBoundary::Planes { left, right },
            DirichletZBoundary::Uniform {
                left: ul,
                right: ur,
            },
        ) => DirichletZBoundary::planes_ha_per_e(left.mapv(|v| v + ul.0), right.mapv(|v| v + ur.0))
            .unwrap(),
        _ => unreachable!(),
    };

    let rho1 = ChargeDensityGrid::from_net_charge_e_per_bohr3(rho1_arr).unwrap();
    let rho2 = ChargeDensityGrid::from_net_charge_e_per_bohr3(rho2_arr).unwrap();
    let rho_sum = ChargeDensityGrid::from_net_charge_e_per_bohr3(rho_sum_arr.clone()).unwrap();

    let mut solver = MixedPoissonSolver::new(grid, eps_r).unwrap();
    let sol1 = solver.solve(&rho1, &bc1).unwrap();
    let sol2 = solver.solve(&rho2, &bc2).unwrap();
    let sol_sum = solver.solve(&rho_sum, &bc_sum).unwrap();

    // Independent residual (inline loop + exported operator) and Gauss flux balance.
    let indep_res = independent_7pt_residual_max(
        &grid,
        eps_r,
        rho_sum.as_array(),
        sol_sum.electrostatic_potential_ha_per_e(),
    );
    let op_lap =
        apply_discrete_neg_laplacian_interior(&grid, sol_sum.electrostatic_potential_ha_per_e())
            .unwrap();
    let mut op_res = 0.0_f64;
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            for k in 1..(dims[2] - 1) {
                op_res = op_res.max(
                    (op_lap[[i, j, k]] - (4.0 * PI / eps_r) * rho_sum.as_array()[[i, j, k]]).abs(),
                );
            }
        }
    }
    assert!(indep_res < 1.0e-12, "indep_res={indep_res:.3e}");
    assert!((indep_res - op_res).abs() < 1.0e-15);
    assert!(sol_sum.diagnostics().gauss_flux_balance_error < 1.0e-12);

    // Superposition linearity check.
    let combined =
        sol1.electrostatic_potential_ha_per_e() + sol2.electrostatic_potential_ha_per_e();
    let sup_err = max_abs_diff_3d(sol_sum.electrostatic_potential_ha_per_e(), &combined);
    assert!(sup_err < 1.0e-13, "superposition error={sup_err:.3e}");

    // Solver reuse vs fresh solver must be bit-identical.
    let sol_fresh = solve_mixed_poisson(grid, eps_r, &rho_sum, &bc_sum).unwrap();
    assert_eq!(
        sol_sum.electrostatic_potential_ha_per_e(),
        sol_fresh.electrostatic_potential_ha_per_e()
    );

    // Non-standard (Fortran-order) Array3 input must produce bit-identical results to C-order.
    let mut rho_f = Array3::<f64>::zeros(dims.f());
    rho_f.assign(&rho_sum_arr);
    assert!(!rho_f.is_standard_layout());
    let sol_f = solver
        .solve(
            &ChargeDensityGrid::from_net_charge_e_per_bohr3(rho_f).unwrap(),
            &bc_sum,
        )
        .unwrap();
    assert_eq!(
        sol_sum.electrostatic_potential_ha_per_e(),
        sol_f.electrostatic_potential_ha_per_e()
    );

    // Perturbing rho on Dirichlet boundary planes k = 0 and k = nz - 1 must not alter interior PDE.
    let mut rho_bc_perturbed = rho_sum_arr;
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            rho_bc_perturbed[[i, j, 0]] = 123.456;
            rho_bc_perturbed[[i, j, dims[2] - 1]] = -987.654;
        }
    }
    let rho_pert = ChargeDensityGrid::from_net_charge_e_per_bohr3(rho_bc_perturbed).unwrap();
    let sol_pert = solver.solve(&rho_pert, &bc_sum).unwrap();
    assert_eq!(
        sol_sum.electrostatic_potential_ha_per_e(),
        sol_pert.electrostatic_potential_ha_per_e()
    );
    assert_eq!(sol_sum.diagnostics(), sol_pert.diagnostics());
    println!(
        "general_3d: indep_res={indep_res:.3e}, gauss_err={:.3e}, sup_err={sup_err:.3e}",
        sol_sum.diagnostics().gauss_flux_balance_error
    );
}

#[test]
fn gauge_shift_invariance() {
    let dims = [10, 8, 17];
    let lx = 8.0;
    let ly = 6.5;
    let lz = 11.0;
    let eps_r = 3.1;
    let grid = MixedPoissonGrid::new([Bohr(lx), Bohr(ly), Bohr(lz)], dims).unwrap();
    let rho_arr = Array3::from_shape_fn(dims, |(i, j, k)| {
        let x = grid.x_bohr(i).unwrap().0;
        let y = grid.y_bohr(j).unwrap().0;
        let z = grid.z_bohr(k).unwrap().0;
        0.05 * (TAU * x / lx).cos() * (TAU * y / ly + 0.5).sin() * (PI * z / lz).sin()
            + 0.01 * (2.0 * PI * z / lz).sin()
    });
    let rho = ChargeDensityGrid::from_net_charge_e_per_bohr3(rho_arr).unwrap();
    let bc = DirichletZBoundary::planes_ha_per_e(
        Array2::from_shape_fn((dims[0], dims[1]), |(i, j)| {
            0.12 + 0.04 * (TAU * (i as f64) / dims[0] as f64).cos() * (j as f64 / dims[1] as f64)
        }),
        Array2::from_shape_fn((dims[0], dims[1]), |(i, j)| {
            -0.28
                + 0.03 * (TAU * (j as f64) / dims[1] as f64).sin()
                + 0.01 * (i as f64 / dims[0] as f64)
        }),
    )
    .unwrap();

    let delta_phi = ElectrostaticPotentialHaPerE(1.73);
    let bc_shifted = bc.shifted(delta_phi).unwrap();

    let mut solver = MixedPoissonSolver::new(grid, eps_r).unwrap();
    let sol = solver.solve(&rho, &bc).unwrap();
    let sol_shifted = solver.solve(&rho, &bc_shifted).unwrap();

    let expected_phi = sol
        .electrostatic_potential_ha_per_e()
        .mapv(|v| v + delta_phi.0);
    let phi_diff = max_abs_diff_3d(
        sol_shifted.electrostatic_potential_ha_per_e(),
        &expected_phi,
    );
    assert!(phi_diff < 1.0e-13, "gauge shift phi diff={phi_diff:.3e}");

    let expected_u = sol.electron_potential_energy_ha().mapv(|v| v - delta_phi.0);
    let u_diff = max_abs_diff_3d(&sol_shifted.electron_potential_energy_ha(), &expected_u);
    assert!(u_diff < 1.0e-13, "gauge shift U_el diff={u_diff:.3e}");

    // Electric field and boundary fluxes must be invariant under constant gauge shift.
    let d0 = sol.diagnostics();
    let d1 = sol_shifted.diagnostics();
    assert!(
        (d1.left_boundary_flux_ha_bohr_per_e - d0.left_boundary_flux_ha_bohr_per_e).abs() < 1.0e-12
    );
    assert!(
        (d1.right_boundary_flux_ha_bohr_per_e - d0.right_boundary_flux_ha_bohr_per_e).abs()
            < 1.0e-12
    );
    assert!(d1.max_discrete_residual_ha_per_e_bohr2 < 1.0e-12);
    assert!(d1.gauss_flux_balance_error < 1.0e-12);
    println!("gauge_shift: phi_diff={phi_diff:.3e}, u_el_diff={u_diff:.3e}");
}

#[test]
fn sign_permittivity_reflection_translation_and_cell_canaries() {
    let dims = [10, 8, 17];
    let lx = 9.0;
    let ly = 7.0;
    let lz = 12.0;
    let grid = MixedPoissonGrid::new([Bohr(lx), Bohr(ly), Bohr(lz)], dims).unwrap();

    // Positive localized Gaussian blob.
    let blob = Array3::from_shape_fn(dims, |(i, j, k)| {
        let x = grid.x_bohr(i).unwrap().0;
        let y = grid.y_bohr(j).unwrap().0;
        let z = grid.z_bohr(k).unwrap().0;
        let r2 = (x - 4.0).powi(2) + (y - 3.0).powi(2) + (z - 4.5).powi(2);
        0.12 * (-0.5 * r2 / 1.5).exp()
    });
    let grounded = DirichletZBoundary::uniform_potentials(
        ElectrostaticPotentialHaPerE(0.0),
        ElectrostaticPotentialHaPerE(0.0),
    )
    .unwrap();

    // Canary 1: positive net charge -> phi >= 0 everywhere (M-matrix max principle), U_el <= 0 (attractive).
    let rho_pos = ChargeDensityGrid::from_net_charge_e_per_bohr3(blob.clone()).unwrap();
    let sol_pos = solve_mixed_poisson(grid, 1.0, &rho_pos, &grounded).unwrap();
    let phi_pos = sol_pos.electrostatic_potential_ha_per_e();
    let u_pos = sol_pos.electron_potential_energy_ha();
    let min_phi_pos = phi_pos.iter().copied().fold(f64::INFINITY, f64::min);
    let max_phi_pos = phi_pos.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let min_u_pos = u_pos.iter().copied().fold(f64::INFINITY, f64::min);
    let max_u_pos = u_pos.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(min_phi_pos >= -1.0e-15 && max_phi_pos > 0.05);
    assert!(max_u_pos <= 1.0e-15 && min_u_pos < -0.05);

    // Canary 2: electron number density n_e > 0 (rho = -n_e < 0) -> phi <= 0, U_el >= 0 (repulsive Hartree).
    let rho_el = ChargeDensityGrid::from_electron_number_density(&blob).unwrap();
    let sol_el = solve_mixed_poisson(grid, 1.0, &rho_el, &grounded).unwrap();
    let neg_phi_pos = phi_pos.mapv(|v| -v);
    assert!(max_abs_diff_3d(sol_el.electrostatic_potential_ha_per_e(), &neg_phi_pos) < 1.0e-14);
    assert!(
        sol_el
            .electron_potential_energy_ha()
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
            > 0.05
    );

    // Canary 3: exact ionic + electron neutralization -> phi == 0.
    let rho_neutral = ChargeDensityGrid::from_ionic_and_electron_densities(&blob, &blob).unwrap();
    let sol_neutral = solve_mixed_poisson(grid, 1.0, &rho_neutral, &grounded).unwrap();
    assert_eq!(
        max_abs_diff_3d(
            sol_neutral.electrostatic_potential_ha_per_e(),
            &Array3::zeros(dims)
        ),
        0.0
    );

    // Canary 4: electron density delta sign check.
    let rho_delta = ChargeDensityGrid::from_electron_density_delta(&blob).unwrap();
    assert_eq!(rho_delta.as_array(), rho_el.as_array());

    // Canary 5: permittivity scaling 1 / eps_r for grounded-plate source response.
    for &eps_r in &[2.0_f64, 7.5] {
        let sol_eps = solve_mixed_poisson(grid, eps_r, &rho_pos, &grounded).unwrap();
        let scaled = phi_pos.mapv(|v| v / eps_r);
        let diff = max_abs_diff_3d(sol_eps.electrostatic_potential_ha_per_e(), &scaled);
        assert!(diff < 1.0e-13, "eps_r={eps_r} scaling diff={diff:.3e}");
    }

    // Canary 6: z-reflection swaps left/right boundaries and reverses z profile & fluxes.
    let bc_asym = DirichletZBoundary::uniform_potentials(
        ElectrostaticPotentialHaPerE(0.3),
        ElectrostaticPotentialHaPerE(-0.7),
    )
    .unwrap();
    let bc_swapped = DirichletZBoundary::uniform_potentials(
        ElectrostaticPotentialHaPerE(-0.7),
        ElectrostaticPotentialHaPerE(0.3),
    )
    .unwrap();
    let blob_rev = Array3::from_shape_fn(dims, |(i, j, k)| blob[[i, j, dims[2] - 1 - k]]);
    let sol_fwd = solve_mixed_poisson(grid, 2.0, &rho_pos, &bc_asym).unwrap();
    let sol_rev = solve_mixed_poisson(
        grid,
        2.0,
        &ChargeDensityGrid::from_net_charge_e_per_bohr3(blob_rev).unwrap(),
        &bc_swapped,
    )
    .unwrap();
    let phi_fwd_rev = Array3::from_shape_fn(dims, |(i, j, k)| {
        sol_fwd.electrostatic_potential_ha_per_e()[[i, j, dims[2] - 1 - k]]
    });
    assert!(max_abs_diff_3d(sol_rev.electrostatic_potential_ha_per_e(), &phi_fwd_rev) < 1.0e-13);
    assert!(
        (sol_rev.diagnostics().left_boundary_flux_ha_bohr_per_e
            + sol_fwd.diagnostics().right_boundary_flux_ha_bohr_per_e)
            .abs()
            < 1.0e-12
    );
    assert!(
        (sol_rev.diagnostics().right_boundary_flux_ha_bohr_per_e
            + sol_fwd.diagnostics().left_boundary_flux_ha_bohr_per_e)
            .abs()
            < 1.0e-12
    );

    // Canary 7: periodic transverse (x, y) translation equivariance.
    let shift_i = 3_usize;
    let shift_j = 5_usize;
    let blob_shifted = Array3::from_shape_fn(dims, |(i, j, k)| {
        blob[[
            (i + dims[0] - shift_i) % dims[0],
            (j + dims[1] - shift_j) % dims[1],
            k,
        ]]
    });
    let sol_shift = solve_mixed_poisson(
        grid,
        2.0,
        &ChargeDensityGrid::from_net_charge_e_per_bohr3(blob_shifted).unwrap(),
        &bc_asym,
    )
    .unwrap();
    let expected_shift = Array3::from_shape_fn(dims, |(i, j, k)| {
        sol_fwd.electrostatic_potential_ha_per_e()[[
            (i + dims[0] - shift_i) % dims[0],
            (j + dims[1] - shift_j) % dims[1],
            k,
        ]]
    });
    assert!(
        max_abs_diff_3d(
            sol_shift.electrostatic_potential_ha_per_e(),
            &expected_shift
        ) < 1.0e-13
    );

    // Canary 8: orthorhombic periodic Cell constructor preserves exact DFT FFT spacing
    // and places right electrode at (nz - 1) * C_z / nz (no nz/(nz-1) distortion).
    let cell =
        Cell::from_user_rows_bohr([[12.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 20.0]]).unwrap();
    let cgrid = MixedPoissonGrid::from_orthorhombic_periodic_cell(&cell, [6, 5, 10]).unwrap();
    let [dx, dy, dz] = cgrid.spacing_bohr().map(|b| b.0);
    assert!((dx - 2.0).abs() < 1.0e-15);
    assert!((dy - 2.0).abs() < 1.0e-15);
    assert!((dz - 2.0).abs() < 1.0e-15);
    assert!((cgrid.dirichlet_span_z_bohr().0 - 18.0).abs() < 1.0e-14);
    assert!((cgrid.z_bohr(9).unwrap().0 - 18.0).abs() < 1.0e-14);
    assert!(cgrid.z_bohr(10).is_none());

    println!("canaries: sign/eps_r/reflection/translation/cell PASS");
}

#[test]
fn fail_closed_validation_guards() {
    // Grid dimensions.
    assert!(matches!(
        MixedPoissonGrid::new([Bohr(5.0), Bohr(5.0), Bohr(5.0)], [0, 4, 5]),
        Err(MixedPoissonError::InvalidGridDimensions { .. })
    ));
    assert!(matches!(
        MixedPoissonGrid::new([Bohr(5.0), Bohr(5.0), Bohr(5.0)], [4, 0, 5]),
        Err(MixedPoissonError::InvalidGridDimensions { .. })
    ));
    for bad_nz in [0_usize, 1, 2] {
        assert!(matches!(
            MixedPoissonGrid::new([Bohr(5.0), Bohr(5.0), Bohr(5.0)], [4, 4, bad_nz]),
            Err(MixedPoissonError::InvalidGridDimensions { .. })
        ));
    }
    assert!(matches!(
        MixedPoissonGrid::new([Bohr(5.0), Bohr(5.0), Bohr(5.0)], [usize::MAX, 2, 3]),
        Err(MixedPoissonError::GridTooLarge { .. })
    ));

    // Invalid lengths and extreme subnormal scale.
    for bad in [0.0_f64, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            MixedPoissonGrid::new([Bohr(bad), Bohr(5.0), Bohr(5.0)], [4, 4, 5]),
            Err(MixedPoissonError::InvalidLength { .. })
        ));
        assert!(matches!(
            MixedPoissonGrid::from_spacing_bohr([Bohr(1.0), Bohr(bad), Bohr(1.0)], [4, 4, 5]),
            Err(MixedPoissonError::InvalidLength { .. })
        ));
    }
    assert!(matches!(
        MixedPoissonGrid::new([Bohr(1.0e-200), Bohr(5.0), Bohr(5.0)], [4, 4, 5]),
        Err(MixedPoissonError::UnrepresentableScale)
    ));

    // Non-orthorhombic and negative-diagonal cells rejected.
    let skewed =
        Cell::from_user_rows_bohr([[10.0, 0.0, 0.0], [1.0, 10.0, 0.0], [0.0, 0.0, 10.0]]).unwrap();
    assert!(matches!(
        MixedPoissonGrid::from_orthorhombic_periodic_cell(&skewed, [4, 4, 5]),
        Err(MixedPoissonError::NonOrthorhombicCell { .. })
    ));
    let left_handed =
        Cell::from_user_rows_bohr([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, -10.0]]).unwrap();
    assert!(matches!(
        MixedPoissonGrid::from_orthorhombic_periodic_cell(&left_handed, [4, 4, 5]),
        Err(MixedPoissonError::NonOrthorhombicCell { .. })
    ));

    let grid = MixedPoissonGrid::new([Bohr(6.0), Bohr(6.0), Bohr(6.0)], [4, 4, 5]).unwrap();

    // Invalid relative permittivity (< 1.0 or non-finite).
    for bad_eps in [0.0_f64, -1.0, 0.5, 0.999999, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            MixedPoissonSolver::new(grid, bad_eps),
            Err(MixedPoissonError::InvalidPermittivity(_))
        ));
    }

    // Invalid charge density inputs (NaN, Inf, negative electron density, shape mismatch).
    let mut nan_rho = Array3::zeros((4, 4, 5));
    nan_rho[[0, 0, 0]] = f64::NAN; // Even on Dirichlet boundary plane, NaN must be rejected!
    assert!(matches!(
        ChargeDensityGrid::from_net_charge_e_per_bohr3(nan_rho),
        Err(MixedPoissonError::NonFinite { .. })
    ));
    let mut neg_ne = Array3::zeros((4, 4, 5));
    neg_ne[[1, 1, 2]] = -1.0e-6;
    assert!(matches!(
        ChargeDensityGrid::from_electron_number_density(&neg_ne),
        Err(MixedPoissonError::NegativeElectronDensity { .. })
    ));
    assert!(matches!(
        ChargeDensityGrid::from_ionic_and_electron_densities(&Array3::zeros((4, 4, 5)), &neg_ne),
        Err(MixedPoissonError::NegativeElectronDensity { .. })
    ));
    assert!(matches!(
        ChargeDensityGrid::from_ionic_and_electron_densities(
            &Array3::zeros((4, 4, 5)),
            &Array3::zeros((4, 4, 6))
        ),
        Err(MixedPoissonError::ShapeMismatch { .. })
    ));

    // Invalid boundaries and solver shape mismatches.
    assert!(matches!(
        DirichletZBoundary::uniform_potentials(
            ElectrostaticPotentialHaPerE(f64::NAN),
            ElectrostaticPotentialHaPerE(0.0)
        ),
        Err(MixedPoissonError::NonFinite { .. })
    ));
    assert!(matches!(
        DirichletZBoundary::planes_ha_per_e(Array2::zeros((4, 4)), Array2::zeros((4, 5))),
        Err(MixedPoissonError::ShapeMismatch { .. })
    ));
    let mut solver = MixedPoissonSolver::new(grid, 1.0).unwrap();
    let wrong_rho =
        ChargeDensityGrid::from_net_charge_e_per_bohr3(Array3::zeros((4, 4, 6))).unwrap();
    let good_bc = DirichletZBoundary::uniform_potentials(
        ElectrostaticPotentialHaPerE(0.0),
        ElectrostaticPotentialHaPerE(0.0),
    )
    .unwrap();
    assert!(matches!(
        solver.solve(&wrong_rho, &good_bc),
        Err(MixedPoissonError::ShapeMismatch { .. })
    ));
    let wrong_bc =
        DirichletZBoundary::planes_ha_per_e(Array2::zeros((5, 4)), Array2::zeros((5, 4))).unwrap();
    let good_rho = ChargeDensityGrid::zero(&grid);
    assert!(matches!(
        solver.solve(&good_rho, &wrong_bc),
        Err(MixedPoissonError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        apply_discrete_neg_laplacian_interior(&grid, &Array3::zeros((4, 4, 6))),
        Err(MixedPoissonError::ShapeMismatch { .. })
    ));
    let mut huge_phi = Array3::zeros((4, 4, 5));
    huge_phi[[1, 1, 2]] = f64::MAX;
    assert!(matches!(
        apply_discrete_neg_laplacian_interior(&grid, &huge_phi),
        Err(MixedPoissonError::NonFiniteOutput { .. })
    ));

    // Non-finite gauge shift rejected.
    assert!(matches!(
        good_bc.shifted(ElectrostaticPotentialHaPerE(f64::INFINITY)),
        Err(MixedPoissonError::NonFinite { .. })
    ));

    println!("fail_closed_validation: PASS (all negative controls rejected)");
}
