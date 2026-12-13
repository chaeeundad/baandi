//! Integration tests for the single-site KKR-CPA solver (`dft_physics::kkr::cpa`, Issue #221).

use std::f64::consts::PI;

use dft_geometry::Cell;
use dft_physics::kkr::cpa::{
    CpaComponent, CpaConfig, MuffinTinCpaComponent, ScattererComponent, cpa_dos_grid_muffin_tin,
    cpa_dos_muffin_tin, embed_component_tau, integrate_cpa_dos_trapezoid, solve_cpa,
    solve_cpa_from_scatterers, spectral_weight_from_tau,
};
use dft_physics::kkr::scattering::SphericalMuffinTinPotential;
use dft_physics::kkr::tau_dos::{BrillouinZoneTau, KkrDosCalculator};
use dft_physics::kkr::{
    ComplexEnergy, KkrConventions, KkrError, SingleSiteScatterer, SiteTMatrix, SpinNormalization,
    TauIntegrator, index_to_lm, lmmax_for,
};
use nalgebra::DMatrix;
use num_complex::Complex64;

/// Discrete 3D Brillouin-zone `TauIntegrator` with coupled `s-p` (`lmax = 1`, `lmmax = 4`)
/// tight-binding structure constants `G^0(k)` so that `t_eff`, `tau_eff`, and `tau_alpha`
/// are genuinely non-diagonal complex matrices.
struct CoupledCubicBzTau {
    nk_per_axis: usize,
    t_s: f64,
    t_p_sigma: f64,
    t_p_pi: f64,
    v_sp: f64,
    v_pp: f64,
}

impl CoupledCubicBzTau {
    fn default_sp() -> Self {
        Self {
            nk_per_axis: 4,
            t_s: 0.12,
            t_p_sigma: 0.10,
            t_p_pi: 0.03,
            v_sp: 0.06,
            v_pp: 0.025,
        }
    }

    fn structure_matrix(&self, kx: f64, ky: f64, kz: f64) -> DMatrix<Complex64> {
        let mut g0 = DMatrix::<Complex64>::zeros(4, 4);
        let (cx, cy, cz) = (kx.cos(), ky.cos(), kz.cos());
        let (sx, sy, sz) = (kx.sin(), ky.sin(), kz.sin());

        // Channel ordering from conventions::lm_index:
        // 0 -> (l=0, m=0)  [s]
        // 1 -> (l=1, m=-1) [p_y]
        // 2 -> (l=1, m=0)  [p_z]
        // 3 -> (l=1, m=+1) [p_x]
        g0[(0, 0)] = Complex64::new(-2.0 * self.t_s * (cx + cy + cz), 0.0);
        g0[(1, 1)] = Complex64::new(
            -2.0 * self.t_p_sigma * cy - 2.0 * self.t_p_pi * (cx + cz),
            0.0,
        );
        g0[(2, 2)] = Complex64::new(
            -2.0 * self.t_p_sigma * cz - 2.0 * self.t_p_pi * (cx + cy),
            0.0,
        );
        g0[(3, 3)] = Complex64::new(
            -2.0 * self.t_p_sigma * cx - 2.0 * self.t_p_pi * (cy + cz),
            0.0,
        );

        // Hermitian s-p hybridization: G^0_{0,p} = 2 i v_sp sin(k_p), G^0_{p,0} = -2 i v_sp sin(k_p)
        let sp = [sy, sz, sx];
        for (idx, &s_val) in sp.iter().enumerate() {
            let c = Complex64::new(0.0, 2.0 * self.v_sp * s_val);
            g0[(0, idx + 1)] = c;
            g0[(idx + 1, 0)] = c.conj();
        }

        // Real symmetric p-p off-diagonal hopping
        let p_pairs = [(1, 2, sy * sz), (1, 3, sy * sx), (2, 3, sz * sx)];
        for (i, j, prod) in p_pairs {
            let c = Complex64::new(2.0 * self.v_pp * prod, 0.0);
            g0[(i, j)] = c;
            g0[(j, i)] = c;
        }
        g0
    }
}

impl TauIntegrator for CoupledCubicBzTau {
    fn lmax(&self) -> usize {
        1
    }

    fn integrate_tau(
        &self,
        _z: ComplexEnergy,
        t_eff: &SiteTMatrix,
    ) -> Result<Vec<Complex64>, KkrError> {
        let n = lmmax_for(self.lmax());
        if t_eff.lmmax != n || t_eff.data.len() != n * n {
            return Err(KkrError::DimensionMismatch {
                expected: n,
                got: t_eff.lmmax,
            });
        }
        let t_mat = DMatrix::from_row_slice(n, n, &t_eff.data);
        let id = DMatrix::<Complex64>::identity(n, n);
        let t_inv = t_mat
            .lu()
            .solve(&id)
            .ok_or_else(|| KkrError::SingularMatrix("CoupledCubicBzTau t_eff".into()))?;

        let nk = self.nk_per_axis;
        let weight = 1.0 / ((nk * nk * nk) as f64);
        let mut tau_sum = DMatrix::<Complex64>::zeros(n, n);

        for ix in 0..nk {
            let kx = 2.0 * PI * (ix as f64 + 0.5) / (nk as f64) - PI;
            for iy in 0..nk {
                let ky = 2.0 * PI * (iy as f64 + 0.5) / (nk as f64) - PI;
                for iz in 0..nk {
                    let kz = 2.0 * PI * (iz as f64 + 0.5) / (nk as f64) - PI;
                    let g0 = self.structure_matrix(kx, ky, kz);
                    let m = &t_inv - &g0;
                    let tau_k = m.lu().solve(&id).ok_or_else(|| {
                        KkrError::SingularMatrix("CoupledCubicBzTau (t_inv - G0)".into())
                    })?;
                    tau_sum += tau_k * Complex64::new(weight, 0.0);
                }
            }
        }

        let mut out = Vec::with_capacity(n * n);
        for r in 0..n {
            for c in 0..n {
                out.push(tau_sum[(r, c)]);
            }
        }
        Ok(out)
    }
}

/// Multi-channel retarded Bethe-lattice (semicircular DOS) `TauIntegrator` where the exact
/// single-site CPA equation has the closed-form algebraic relation
/// `tau_eff[i,i] = sum_alpha c_alpha / (t_alpha[i,i]^{-1} - (W_i^2 / 4) * tau_eff[i,i])`.
struct BetheLatticeTau {
    lmax: usize,
    half_bandwidth_per_l: Vec<f64>,
}

impl BetheLatticeTau {
    fn new(half_bandwidth_per_l: Vec<f64>) -> Self {
        let lmax = half_bandwidth_per_l.len() - 1;
        Self {
            lmax,
            half_bandwidth_per_l,
        }
    }

    fn channel_bandwidth(&self, idx: usize) -> f64 {
        let (l, _) = index_to_lm(idx);
        self.half_bandwidth_per_l[l]
    }
}

impl TauIntegrator for BetheLatticeTau {
    fn lmax(&self) -> usize {
        self.lmax
    }

    fn integrate_tau(
        &self,
        _z: ComplexEnergy,
        t_eff: &SiteTMatrix,
    ) -> Result<Vec<Complex64>, KkrError> {
        let n = lmmax_for(self.lmax);
        if t_eff.lmmax != n {
            return Err(KkrError::DimensionMismatch {
                expected: n,
                got: t_eff.lmmax,
            });
        }
        let mut out = vec![Complex64::new(0.0, 0.0); n * n];
        for i in 0..n {
            let t_ii = t_eff.get(i, i);
            if t_ii.norm() == 0.0 {
                return Err(KkrError::SingularMatrix("BetheLatticeTau t_eff".into()));
            }
            let zeta = Complex64::new(1.0, 0.0) / t_ii;
            let w = self.channel_bandwidth(i);
            let s_raw = (zeta * zeta - Complex64::new(w * w, 0.0)).sqrt();
            // Pick physical retarded branch: Im(zeta - s) <= 0 => Im(tau) <= 0.
            let s = if (zeta - s_raw).im > 0.0 {
                -s_raw
            } else {
                s_raw
            };
            out[i * n + i] = (zeta - s) * (2.0 / (w * w));
        }
        Ok(out)
    }
}

/// Simple spherical locator scatterer `t_l(z) = 1 / (z - eps_l)` implementing `SingleSiteScatterer`.
struct SphericalLocatorScatterer {
    onsite_ha_per_l: Vec<f64>,
}

impl SingleSiteScatterer for SphericalLocatorScatterer {
    fn lmax(&self) -> usize {
        self.onsite_ha_per_l.len() - 1
    }

    fn t_matrix(&self, z: ComplexEnergy) -> Result<SiteTMatrix, KkrError> {
        let t_l: Vec<Complex64> = self
            .onsite_ha_per_l
            .iter()
            .map(|&eps| Complex64::new(1.0, 0.0) / (z.z_ha - Complex64::new(eps, 0.0)))
            .collect();
        SiteTMatrix::from_spherical_l(&t_l)
    }
}

/// Build a spherical locator `SiteTMatrix` with `t_l(z) = 1 / (z - eps_l)`.
fn locator_t_matrix(z: ComplexEnergy, onsite_ha_per_l: &[f64]) -> SiteTMatrix {
    let t_l: Vec<Complex64> = onsite_ha_per_l
        .iter()
        .map(|&eps| Complex64::new(1.0, 0.0) / (z.z_ha - Complex64::new(eps, 0.0)))
        .collect();
    SiteTMatrix::from_spherical_l(&t_l).expect("valid spherical t-matrix")
}

fn vec_inf_diff(a: &[Complex64], b: &[Complex64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (*x - *y).norm())
        .fold(0.0_f64, f64::max)
}

#[test]
fn test_cpa_pure_endpoints() {
    let z = ComplexEnergy::retarded_ha(0.15, 0.02).unwrap();
    let integrator = CoupledCubicBzTau::default_sp();
    let t_a = locator_t_matrix(z, &[-0.25, 0.10]);
    let t_b = locator_t_matrix(z, &[0.35, -0.20]);
    let tau_a_ref = integrator.integrate_tau(z, &t_a).unwrap();
    let tau_b_ref = integrator.integrate_tau(z, &t_b).unwrap();
    let cfg = CpaConfig::default();

    // Pure A: c = [1.0, 0.0]
    let comps_a = vec![
        CpaComponent::new("A", 1.0, t_a.clone()).unwrap(),
        CpaComponent::new("B", 0.0, t_b.clone()).unwrap(),
    ];
    let sol_a = solve_cpa(z, &comps_a, &integrator, &cfg).unwrap();
    assert!(sol_a.converged);
    assert_eq!(sol_a.iterations, 1);
    let t_err_a = vec_inf_diff(&sol_a.t_eff.data, &t_a.data);
    let tau_err_a = vec_inf_diff(&sol_a.tau_eff, &tau_a_ref);
    assert!(t_err_a < 1e-13, "pure A t_eff err={t_err_a:.3e}");
    assert!(tau_err_a < 1e-13, "pure A tau_eff err={tau_err_a:.3e}");
    assert!(sol_a.t_residual_inf < 1e-13);
    assert!(sol_a.tau_residual_inf < 1e-13);
    println!(
        "[pure A] iters={} t_err={:.3e} tau_err={:.3e} t_res={:.3e} tau_res={:.3e}",
        sol_a.iterations, t_err_a, tau_err_a, sol_a.t_residual_inf, sol_a.tau_residual_inf
    );

    // Pure B: c = [0.0, 1.0]
    let comps_b = vec![
        CpaComponent::new("A", 0.0, t_a).unwrap(),
        CpaComponent::new("B", 1.0, t_b.clone()).unwrap(),
    ];
    let sol_b = solve_cpa(z, &comps_b, &integrator, &cfg).unwrap();
    assert!(sol_b.converged);
    assert_eq!(sol_b.iterations, 1);
    let t_err_b = vec_inf_diff(&sol_b.t_eff.data, &t_b.data);
    let tau_err_b = vec_inf_diff(&sol_b.tau_eff, &tau_b_ref);
    assert!(t_err_b < 1e-13, "pure B t_eff err={t_err_b:.3e}");
    assert!(tau_err_b < 1e-13, "pure B tau_eff err={tau_err_b:.3e}");
    assert!(sol_b.t_residual_inf < 1e-13);
    assert!(sol_b.tau_residual_inf < 1e-13);
    println!(
        "[pure B] iters={} t_err={:.3e} tau_err={:.3e} t_res={:.3e} tau_res={:.3e}",
        sol_b.iterations, t_err_b, tau_err_b, sol_b.t_residual_inf, sol_b.tau_residual_inf
    );
}

#[test]
fn test_cpa_identical_components() {
    let z = ComplexEnergy::retarded_ha(-0.05, 0.015).unwrap();
    let integrator = CoupledCubicBzTau::default_sp();
    let t_a = locator_t_matrix(z, &[-0.18, 0.12]);
    let tau_a_ref = integrator.integrate_tau(z, &t_a).unwrap();
    let cfg = CpaConfig::default();

    for (c0, c1) in [(0.3, 0.7), (0.5, 0.5)] {
        let comps = vec![
            CpaComponent::new("A1", c0, t_a.clone()).unwrap(),
            CpaComponent::new("A2", c1, t_a.clone()).unwrap(),
        ];
        let sol = solve_cpa(z, &comps, &integrator, &cfg).unwrap();
        assert!(sol.converged);
        assert_eq!(
            sol.iterations, 1,
            "identical components ({c0}, {c1}) should converge in 1 iteration"
        );
        let t_err = vec_inf_diff(&sol.t_eff.data, &t_a.data);
        let tau_err = vec_inf_diff(&sol.tau_eff, &tau_a_ref);
        let tau0_err = vec_inf_diff(&sol.component_taus[0], &tau_a_ref);
        let tau1_err = vec_inf_diff(&sol.component_taus[1], &tau_a_ref);
        assert!(t_err < 1e-13, "t_err={t_err:.3e}");
        assert!(tau_err < 1e-13, "tau_err={tau_err:.3e}");
        assert!(tau0_err < 1e-13, "tau0_err={tau0_err:.3e}");
        assert!(tau1_err < 1e-13, "tau1_err={tau1_err:.3e}");
        assert!(sol.t_residual_inf < 1e-13);
        assert!(sol.tau_residual_inf < 1e-13);
        println!(
            "[identical c=({c0},{c1})] iters={} t_err={:.3e} tau_err={:.3e} t_res={:.3e} tau_res={:.3e}",
            sol.iterations, t_err, tau_err, sol.t_residual_inf, sol.tau_residual_inf
        );
    }
}

#[test]
fn test_cpa_component_swap_symmetry() {
    let z = ComplexEnergy::retarded_ha(0.10, 0.02).unwrap();
    let integrator = CoupledCubicBzTau::default_sp();
    // Strong-scattering multi-channel binary alloy with large channel-dependent splitting.
    let t_a = locator_t_matrix(z, &[-0.65, -0.30]);
    let t_b = locator_t_matrix(z, &[0.55, 0.45]);
    let cfg = CpaConfig {
        max_iterations: 300,
        tolerance: 1e-13,
        mixing_alpha: 0.6,
        check_causality: true,
    };

    let c_a = 0.35;
    let c_b = 1.0 - c_a;

    let ab = vec![
        CpaComponent::new("A", c_a, t_a.clone()).unwrap(),
        CpaComponent::new("B", c_b, t_b.clone()).unwrap(),
    ];
    let ba = vec![
        CpaComponent::new("B", c_b, t_b).unwrap(),
        CpaComponent::new("A", c_a, t_a).unwrap(),
    ];

    let sol_ab = solve_cpa(z, &ab, &integrator, &cfg).unwrap();
    let sol_ba = solve_cpa(z, &ba, &integrator, &cfg).unwrap();

    assert!(sol_ab.converged && sol_ba.converged);
    let t_diff = vec_inf_diff(&sol_ab.t_eff.data, &sol_ba.t_eff.data);
    let tau_diff = vec_inf_diff(&sol_ab.tau_eff, &sol_ba.tau_eff);
    let tau_a_diff = vec_inf_diff(&sol_ab.component_taus[0], &sol_ba.component_taus[1]);
    let tau_b_diff = vec_inf_diff(&sol_ab.component_taus[1], &sol_ba.component_taus[0]);

    assert!(t_diff < 1e-12, "swap t_eff diff={t_diff:.3e}");
    assert!(tau_diff < 1e-12, "swap tau_eff diff={tau_diff:.3e}");
    assert!(tau_a_diff < 1e-12, "swap tau_A diff={tau_a_diff:.3e}");
    assert!(tau_b_diff < 1e-12, "swap tau_B diff={tau_b_diff:.3e}");
    println!(
        "[swap symmetry] iters=({},{}) t_diff={:.3e} tau_diff={:.3e} tau_A_diff={:.3e} tau_B_diff={:.3e}",
        sol_ab.iterations, sol_ba.iterations, t_diff, tau_diff, tau_a_diff, tau_b_diff
    );
}

#[test]
fn test_cpa_explicit_non_convergence() {
    let z = ComplexEnergy::retarded_ha(0.05, 0.01).unwrap();
    let integrator = CoupledCubicBzTau::default_sp();
    // Strongly split binary alloy: ATA is far from the CPA fixed point.
    let t_a = locator_t_matrix(z, &[-0.90, -0.75]);
    let t_b = locator_t_matrix(z, &[0.85, 0.70]);
    let comps = vec![
        CpaComponent::new("A", 0.5, t_a).unwrap(),
        CpaComponent::new("B", 0.5, t_b).unwrap(),
    ];
    let cfg = CpaConfig {
        max_iterations: 1,
        tolerance: 1e-12,
        mixing_alpha: 0.5,
        check_causality: true,
    };

    let err = solve_cpa(z, &comps, &integrator, &cfg).unwrap_err();
    match err {
        KkrError::CpaNotConverged {
            iterations,
            residual,
            tolerance,
        } => {
            assert_eq!(iterations, 1);
            assert_eq!(tolerance, 1e-12);
            assert!(
                residual.is_finite() && residual > tolerance,
                "expected finite residual > tolerance, got {residual:.3e}"
            );
            println!(
                "[non-convergence] iterations={iterations} residual={residual:.3e} tolerance={tolerance:.3e}"
            );
        }
        other => panic!("expected KkrError::CpaNotConverged, got {other:?}"),
    }
}

#[test]
fn test_cpa_interior_binary_convergence_and_spectral_weights() {
    let z = ComplexEnergy::retarded_ha(0.08, 0.015).unwrap();
    let integrator = CoupledCubicBzTau::default_sp();
    let t_a = locator_t_matrix(z, &[-0.45, -0.15]);
    let t_b = locator_t_matrix(z, &[0.40, 0.30]);
    let cfg = CpaConfig {
        max_iterations: 300,
        tolerance: 1e-12,
        mixing_alpha: 0.5,
        check_causality: true,
    };

    for (c_a, c_b) in [(0.5, 0.5), (0.25, 0.75)] {
        let comps = vec![
            CpaComponent::new("A", c_a, t_a.clone()).unwrap(),
            CpaComponent::new("B", c_b, t_b.clone()).unwrap(),
        ];
        let sol = solve_cpa(z, &comps, &integrator, &cfg).unwrap();
        assert!(sol.converged);
        assert!(
            sol.tau_residual_inf < 1e-11,
            "({c_a},{c_b}) tau_residual_inf={:.3e}",
            sol.tau_residual_inf
        );
        assert!(
            sol.t_residual_inf < 1e-11,
            "({c_a},{c_b}) t_residual_inf={:.3e}",
            sol.t_residual_inf
        );

        // Verify returned tau_eff matches integrator(z, t_eff) directly.
        let tau_recheck = integrator.integrate_tau(z, &sol.t_eff).unwrap();
        assert!(vec_inf_diff(&sol.tau_eff, &tau_recheck) < 1e-14);

        // Verify Soven average directly from returned component_taus.
        let tau_avg: Vec<Complex64> = sol.component_taus[0]
            .iter()
            .zip(sol.component_taus[1].iter())
            .map(|(a, b)| *a * c_a + *b * c_b)
            .collect();
        assert!(vec_inf_diff(&tau_avg, &sol.tau_eff) < 1e-11);

        // Verify non-negative component and total spectral weights -(1/pi) Im Tr(tau).
        let w_total = sol.total_spectral_weight().unwrap();
        let w_comps = sol.component_spectral_weights().unwrap();
        assert!(
            w_total > 0.0,
            "total spectral weight must be > 0, got {w_total}"
        );
        assert!(w_comps[0] >= 0.0, "w_A must be >= 0, got {}", w_comps[0]);
        assert!(w_comps[1] >= 0.0, "w_B must be >= 0, got {}", w_comps[1]);
        let w_avg = c_a * w_comps[0] + c_b * w_comps[1];
        assert!(
            (w_avg - w_total).abs() < 1e-11,
            "weighted spectral trace mismatch: avg={w_avg:.12e}, total={w_total:.12e}"
        );
        println!(
            "[interior c=({c_a},{c_b})] iters={} t_res={:.3e} tau_res={:.3e} w_total={:.6} w_A={:.6} w_B={:.6} |w_avg-w_tot|={:.3e}",
            sol.iterations,
            sol.t_residual_inf,
            sol.tau_residual_inf,
            w_total,
            w_comps[0],
            w_comps[1],
            (w_avg - w_total).abs()
        );
    }
}

#[test]
fn test_cpa_exact_bethe_lattice_analytic_identity() {
    // lmax = 2 -> lmmax = 9 (s + p + d) on exact semicircular Bethe lattice.
    let z = ComplexEnergy::retarded_ha(0.12, 0.015).unwrap();
    let integrator = BetheLatticeTau::new(vec![0.8, 0.6, 0.35]);
    let cfg = CpaConfig {
        max_iterations: 400,
        tolerance: 1e-13,
        mixing_alpha: 0.7,
        check_causality: true,
    };

    // Ternary strong-scattering split-band alloy (verifies multi-component N=3 too).
    let eps = [
        [-0.50, -0.20, -0.35],
        [0.10, 0.25, 0.05],
        [0.65, 0.55, 0.45],
    ];
    let concs = [0.5, 0.3, 0.2];
    let comps: Vec<CpaComponent> = eps
        .iter()
        .zip(concs.iter())
        .enumerate()
        .map(|(k, (e_l, &conc))| {
            CpaComponent::new(format!("S{k}"), conc, locator_t_matrix(z, e_l)).unwrap()
        })
        .collect();

    let sol = solve_cpa(z, &comps, &integrator, &cfg).unwrap();
    assert!(sol.converged);
    assert!(sol.tau_residual_inf < 1e-12);
    assert!(sol.t_residual_inf < 1e-12);

    // Exact analytic Bethe-lattice CPA condition per channel i:
    // tau_eff[i,i] == sum_alpha c_alpha / (t_alpha[i,i]^{-1} - (W_i^2 / 4) * tau_eff[i,i]).
    let n = lmmax_for(integrator.lmax());
    let mut max_analytic_err = 0.0_f64;
    for i in 0..n {
        let tau_i = sol.tau_eff[i * n + i];
        let w = integrator.channel_bandwidth(i);
        let delta_i = Complex64::new(0.25 * w * w, 0.0) * tau_i;
        let mut rhs = Complex64::new(0.0, 0.0);
        for comp in &comps {
            let t_inv_i = Complex64::new(1.0, 0.0) / comp.t_matrix.get(i, i);
            rhs += Complex64::new(comp.concentration, 0.0) / (t_inv_i - delta_i);
        }
        max_analytic_err = max_analytic_err.max((tau_i - rhs).norm());
    }
    assert!(
        max_analytic_err < 1e-12,
        "Bethe analytic CPA identity err={max_analytic_err:.3e}"
    );
    println!(
        "[Bethe ternary lmax=2] iters={} t_res={:.3e} tau_res={:.3e} analytic_err={:.3e}",
        sol.iterations, sol.t_residual_inf, sol.tau_residual_inf, max_analytic_err
    );
}

#[test]
fn test_cpa_validation_causality_empty_sphere_and_scatterer_trait() {
    let z = ComplexEnergy::retarded_ha(0.05, 0.02).unwrap();
    let integrator = CoupledCubicBzTau::default_sp();
    let t_a = locator_t_matrix(z, &[-0.25, 0.10]);
    let t_b = locator_t_matrix(z, &[0.30, -0.15]);
    let cfg = CpaConfig::default();

    // 1. Invalid concentration sum -> InvalidInput.
    let bad_sum = vec![
        CpaComponent::new("A", 0.4, t_a.clone()).unwrap(),
        CpaComponent::new("B", 0.4, t_b.clone()).unwrap(),
    ];
    assert!(matches!(
        solve_cpa(z, &bad_sum, &integrator, &cfg),
        Err(KkrError::InvalidInput(_))
    ));

    // 2. Negative concentration -> InvalidInput.
    assert!(matches!(
        CpaComponent::new("Bad", -0.1, t_a.clone()),
        Err(KkrError::InvalidInput(_))
    ));

    // 3. Dimension / lmax mismatch -> DimensionMismatch.
    let t_l0 = locator_t_matrix(z, &[0.0]);
    let bad_lmax = vec![CpaComponent::new("L0", 1.0, t_l0).unwrap()];
    assert!(matches!(
        solve_cpa(z, &bad_lmax, &integrator, &cfg),
        Err(KkrError::DimensionMismatch { .. })
    ));

    // 4. Empty-sphere / zero-t component (t_vac = 0) works cleanly without SingularMatrix.
    let t_vac = SiteTMatrix::from_spherical_l(&[Complex64::new(0.0, 0.0); 2]).unwrap();
    let vac_alloy = vec![
        CpaComponent::new("Host", 0.85, t_a.clone()).unwrap(),
        CpaComponent::new("Vac", 0.15, t_vac.clone()).unwrap(),
    ];
    let sol_vac = solve_cpa(z, &vac_alloy, &integrator, &cfg).unwrap();
    assert!(sol_vac.converged);
    assert!(sol_vac.tau_residual_inf < 1e-10);
    // Embedded vacancy has identically zero tau_vac.
    let vac_norm = sol_vac.component_taus[1]
        .iter()
        .map(|v| v.norm())
        .fold(0.0_f64, f64::max);
    assert!(
        vac_norm < 1e-14,
        "expected zero tau_vac, got {vac_norm:.3e}"
    );
    // Direct embed_component_tau matches solver's component_taus[0].
    let embedded_host = embed_component_tau(&t_a, &sol_vac.t_eff, &sol_vac.tau_eff).unwrap();
    assert!(vec_inf_diff(&embedded_host, &sol_vac.component_taus[0]) < 1e-13);

    // 5. Non-causal integrator (positive Im(tau)) fails closed with CausalityViolation.
    struct NonCausalTau;
    impl TauIntegrator for NonCausalTau {
        fn lmax(&self) -> usize {
            0
        }
        fn integrate_tau(
            &self,
            _z: ComplexEnergy,
            _t_eff: &SiteTMatrix,
        ) -> Result<Vec<Complex64>, KkrError> {
            Ok(vec![Complex64::new(0.1, 0.25)]) // Unphysical Im(tau) > 0 for Im(z) > 0
        }
    }
    let single_l0 = vec![CpaComponent::new("A", 1.0, locator_t_matrix(z, &[0.0])).unwrap()];
    assert!(matches!(
        solve_cpa(z, &single_l0, &NonCausalTau, &cfg),
        Err(KkrError::CausalityViolation(_))
    ));

    // 6. SingleSiteScatterer trait adapter matches direct solve_cpa identically.
    let sc_a = SphericalLocatorScatterer {
        onsite_ha_per_l: vec![-0.25, 0.10],
    };
    let sc_b = SphericalLocatorScatterer {
        onsite_ha_per_l: vec![0.30, -0.15],
    };
    let direct = solve_cpa(
        z,
        &[
            CpaComponent::new("A", 0.4, t_a).unwrap(),
            CpaComponent::new("B", 0.6, t_b).unwrap(),
        ],
        &integrator,
        &cfg,
    )
    .unwrap();
    let via_trait = solve_cpa_from_scatterers(
        z,
        &[
            ScattererComponent::new("A", 0.4, &sc_a).unwrap(),
            ScattererComponent::new("B", 0.6, &sc_b).unwrap(),
        ],
        &integrator,
        &cfg,
    )
    .unwrap();
    assert!(vec_inf_diff(&direct.t_eff.data, &via_trait.t_eff.data) < 1e-14);
    assert!(vec_inf_diff(&direct.tau_eff, &via_trait.tau_eff) < 1e-14);
    let w_trait = spectral_weight_from_tau(&via_trait.tau_eff, via_trait.t_eff.lmmax).unwrap();
    assert!((w_trait - direct.total_spectral_weight().unwrap()).abs() < 1e-14);
}

// ============================================================================
// Real 3D fcc BrillouinZoneTau + SphericalMuffinTinPotential CPA tests (#221)
// ============================================================================

/// Frozen Week-1 fcc lattice constant (fcc Al, Bohr).
const FCC_AL_A_BOHR: f64 = 7.6534;
/// Non-overlapping muffin-tin radius inside the touching limit `a / (2 sqrt(2)) = 2.7059 Bohr`.
const FCC_R_MT_BOHR: f64 = 2.40;
/// Radial grid points for spherical muffin-tin test potentials.
const FCC_RADIAL_GRID: usize = 151;
/// Frozen Week-1 retarded broadening `0.01 Ry = 0.005 Ha`.
const WEEK1_ETA_HA: f64 = 0.005;

fn fcc_al_cell() -> Cell {
    let half_a = 0.5 * FCC_AL_A_BOHR;
    Cell::from_user_rows_bohr([
        [0.0, half_a, half_a],
        [half_a, 0.0, half_a],
        [half_a, half_a, 0.0],
    ])
    .expect("valid fcc primitive cell")
}

fn fcc_local_bz_tau(lmax: usize) -> BrillouinZoneTau {
    BrillouinZoneTau::from_monkhorst_pack(fcc_al_cell(), [4, 4, 4], [0.5; 3], lmax)
        .expect("valid fcc BrillouinZoneTau")
}

fn fcc_distinct_potentials(
    lmax: usize,
) -> (SphericalMuffinTinPotential, SphericalMuffinTinPotential) {
    let pot_a =
        SphericalMuffinTinPotential::square_well(FCC_R_MT_BOHR, 0.35, FCC_RADIAL_GRID, lmax)
            .expect("valid muffin-tin potential A");
    let pot_b =
        SphericalMuffinTinPotential::square_well(FCC_R_MT_BOHR, 0.65, FCC_RADIAL_GRID, lmax)
            .expect("valid muffin-tin potential B");
    (pot_a, pot_b)
}

#[test]
fn test_fcc_kkr_cpa_pure_endpoints() {
    let lmax = 2;
    let z = ComplexEnergy::retarded_ha(0.25, WEEK1_ETA_HA).unwrap();
    let conv = KkrConventions::new(lmax, 0.0, SpinNormalization::NonmagneticSpinSummed).unwrap();
    let calc = KkrDosCalculator::new(conv, fcc_local_bz_tau(lmax)).unwrap();
    let bz_tau = calc.bz_tau();
    let (pot_a, pot_b) = fcc_distinct_potentials(lmax);

    let t_a = pot_a.t_matrix(z).unwrap();
    let t_b = pot_b.t_matrix(z).unwrap();
    let tau_a_ref = bz_tau.integrate_tau(z, &t_a).unwrap();
    let tau_b_ref = bz_tau.integrate_tau(z, &t_b).unwrap();
    let cfg = CpaConfig::default();

    // Pure A: c = [1.0, 0.0]
    let comps_a = [
        ScattererComponent::new("A", 1.0, &pot_a).unwrap(),
        ScattererComponent::new("B", 0.0, &pot_b).unwrap(),
    ];
    let sol_a = solve_cpa_from_scatterers(z, &comps_a, bz_tau, &cfg).unwrap();
    assert!(sol_a.converged);
    assert_eq!(sol_a.iterations, 1);
    let t_err_a = vec_inf_diff(&sol_a.t_eff.data, &t_a.data);
    let tau_err_a = vec_inf_diff(&sol_a.tau_eff, &tau_a_ref);
    let tau_comp_err_a = vec_inf_diff(&sol_a.component_taus[0], &tau_a_ref);
    assert!(t_err_a < 1e-12, "fcc pure A t_eff err={t_err_a:.3e}");
    assert!(tau_err_a < 1e-12, "fcc pure A tau_eff err={tau_err_a:.3e}");
    assert!(
        tau_comp_err_a < 1e-12,
        "fcc pure A component_tau[0] err={tau_comp_err_a:.3e}"
    );
    assert!(
        sol_a.t_residual_inf < 1e-14,
        "fcc pure A t_res={:.3e}",
        sol_a.t_residual_inf
    );
    assert!(
        sol_a.tau_residual_inf < 1e-14,
        "fcc pure A tau_res={:.3e}",
        sol_a.tau_residual_inf
    );

    // Pure B: c = [0.0, 1.0]
    let comps_b = [
        ScattererComponent::new("A", 0.0, &pot_a).unwrap(),
        ScattererComponent::new("B", 1.0, &pot_b).unwrap(),
    ];
    let sol_b = solve_cpa_from_scatterers(z, &comps_b, bz_tau, &cfg).unwrap();
    assert!(sol_b.converged);
    assert_eq!(sol_b.iterations, 1);
    let t_err_b = vec_inf_diff(&sol_b.t_eff.data, &t_b.data);
    let tau_err_b = vec_inf_diff(&sol_b.tau_eff, &tau_b_ref);
    let tau_comp_err_b = vec_inf_diff(&sol_b.component_taus[1], &tau_b_ref);
    assert!(t_err_b < 1e-12, "fcc pure B t_eff err={t_err_b:.3e}");
    assert!(tau_err_b < 1e-12, "fcc pure B tau_eff err={tau_err_b:.3e}");
    assert!(
        tau_comp_err_b < 1e-12,
        "fcc pure B component_tau[1] err={tau_comp_err_b:.3e}"
    );
    assert!(
        sol_b.t_residual_inf < 1e-14,
        "fcc pure B t_res={:.3e}",
        sol_b.t_residual_inf
    );
    assert!(
        sol_b.tau_residual_inf < 1e-14,
        "fcc pure B tau_res={:.3e}",
        sol_b.tau_residual_inf
    );

    // Cross-check stationary CPA Lloyd DOS at pure A endpoint against pure KkrDosCalculator.
    let pure_dos_a = calc.dos_muffin_tin(&pot_a, z).unwrap();
    let mt_comps_a = [
        MuffinTinCpaComponent::new("A", 1.0, &pot_a).unwrap(),
        MuffinTinCpaComponent::new("B", 0.0, &pot_b).unwrap(),
    ];
    let cpa_dos_a = cpa_dos_muffin_tin(conv, bz_tau, &mt_comps_a, z, &cfg).unwrap();
    let dos_err_a = (cpa_dos_a.total_dos_per_ha - pure_dos_a.total_dos_per_ha).abs();
    assert!(
        dos_err_a < 1e-9,
        "fcc pure A CPA Lloyd DOS mismatch: cpa={:.12}, pure={:.12}, err={dos_err_a:.3e}",
        cpa_dos_a.total_dos_per_ha,
        pure_dos_a.total_dos_per_ha
    );

    println!(
        "[fcc pure endpoints] A: iters={} t_err={t_err_a:.3e} tau_err={tau_err_a:.3e} t_res={:.3e} tau_res={:.3e} dos_err={dos_err_a:.3e} | B: iters={} t_err={t_err_b:.3e} tau_err={tau_err_b:.3e} t_res={:.3e} tau_res={:.3e}",
        sol_a.iterations,
        sol_a.t_residual_inf,
        sol_a.tau_residual_inf,
        sol_b.iterations,
        sol_b.t_residual_inf,
        sol_b.tau_residual_inf
    );
}

#[test]
fn test_fcc_kkr_cpa_identical_components() {
    let lmax = 2;
    let z = ComplexEnergy::retarded_ha(0.25, WEEK1_ETA_HA).unwrap();
    let bz_tau = fcc_local_bz_tau(lmax);
    let pot_a =
        SphericalMuffinTinPotential::square_well(FCC_R_MT_BOHR, 0.45, FCC_RADIAL_GRID, lmax)
            .unwrap();
    let t_a = pot_a.t_matrix(z).unwrap();
    let tau_a_ref = bz_tau.integrate_tau(z, &t_a).unwrap();
    let cfg = CpaConfig::default();

    for (c0, c1) in [(0.3, 0.7), (0.5, 0.5)] {
        let comps = [
            ScattererComponent::new("A1", c0, &pot_a).unwrap(),
            ScattererComponent::new("A2", c1, &pot_a).unwrap(),
        ];
        let sol = solve_cpa_from_scatterers(z, &comps, &bz_tau, &cfg).unwrap();
        assert!(sol.converged);
        assert_eq!(
            sol.iterations, 1,
            "fcc identical components ({c0}, {c1}) should converge in 1 iteration"
        );
        let t_err = vec_inf_diff(&sol.t_eff.data, &t_a.data);
        let tau_err = vec_inf_diff(&sol.tau_eff, &tau_a_ref);
        let tau0_err = vec_inf_diff(&sol.component_taus[0], &tau_a_ref);
        let tau1_err = vec_inf_diff(&sol.component_taus[1], &tau_a_ref);
        assert!(t_err < 1e-12, "fcc identical ({c0},{c1}) t_err={t_err:.3e}");
        assert!(
            tau_err < 1e-12,
            "fcc identical ({c0},{c1}) tau_err={tau_err:.3e}"
        );
        assert!(
            tau0_err < 1e-12,
            "fcc identical ({c0},{c1}) tau0_err={tau0_err:.3e}"
        );
        assert!(
            tau1_err < 1e-12,
            "fcc identical ({c0},{c1}) tau1_err={tau1_err:.3e}"
        );
        assert!(sol.t_residual_inf < 1e-12);
        assert!(sol.tau_residual_inf < 1e-12);
        println!(
            "[fcc identical c=({c0},{c1})] iters={} t_err={t_err:.3e} tau_err={tau_err:.3e} t_res={:.3e} tau_res={:.3e}",
            sol.iterations, sol.t_residual_inf, sol.tau_residual_inf
        );
    }
}

#[test]
fn test_fcc_kkr_cpa_component_swap_invariance() {
    let lmax = 2;
    let z = ComplexEnergy::retarded_ha(0.25, WEEK1_ETA_HA).unwrap();
    let bz_tau = fcc_local_bz_tau(lmax);
    let (pot_a, pot_b) = fcc_distinct_potentials(lmax);

    let cfg = CpaConfig {
        max_iterations: 400,
        tolerance: 1e-12,
        mixing_alpha: 0.5,
        check_causality: true,
    };
    let c_a = 0.35;
    let c_b = 1.0 - c_a;

    let ab = [
        ScattererComponent::new("A", c_a, &pot_a).unwrap(),
        ScattererComponent::new("B", c_b, &pot_b).unwrap(),
    ];
    let ba = [
        ScattererComponent::new("B", c_b, &pot_b).unwrap(),
        ScattererComponent::new("A", c_a, &pot_a).unwrap(),
    ];

    let sol_ab = solve_cpa_from_scatterers(z, &ab, &bz_tau, &cfg).unwrap();
    let sol_ba = solve_cpa_from_scatterers(z, &ba, &bz_tau, &cfg).unwrap();

    assert!(sol_ab.converged && sol_ba.converged);
    assert!(sol_ab.t_residual_inf <= cfg.tolerance);
    assert!(sol_ab.tau_residual_inf <= cfg.tolerance);
    assert!(sol_ba.t_residual_inf <= cfg.tolerance);
    assert!(sol_ba.tau_residual_inf <= cfg.tolerance);

    // Confirm distinct potentials produce genuinely distinct component path operators.
    let species_sep = vec_inf_diff(&sol_ab.component_taus[0], &sol_ab.component_taus[1]);
    assert!(
        species_sep > 1e-2,
        "expected distinct fcc component taus, got diff={species_sep:.3e}"
    );

    let t_diff = vec_inf_diff(&sol_ab.t_eff.data, &sol_ba.t_eff.data);
    let tau_diff = vec_inf_diff(&sol_ab.tau_eff, &sol_ba.tau_eff);
    let tau_a_diff = vec_inf_diff(&sol_ab.component_taus[0], &sol_ba.component_taus[1]);
    let tau_b_diff = vec_inf_diff(&sol_ab.component_taus[1], &sol_ba.component_taus[0]);

    assert!(t_diff < 1e-11, "fcc swap t_eff diff={t_diff:.3e}");
    assert!(tau_diff < 1e-11, "fcc swap tau_eff diff={tau_diff:.3e}");
    assert!(tau_a_diff < 1e-11, "fcc swap tau_A diff={tau_a_diff:.3e}");
    assert!(tau_b_diff < 1e-11, "fcc swap tau_B diff={tau_b_diff:.3e}");

    // Verify per-spin spectral-weight sum rule on real fcc KKR-CPA solution.
    let w_tot = sol_ab.total_spectral_weight().unwrap();
    let w_comps = sol_ab.component_spectral_weights().unwrap();
    let w_avg = c_a * w_comps[0] + c_b * w_comps[1];
    assert!(w_tot > 0.0 && w_comps[0] > 0.0 && w_comps[1] > 0.0);
    assert!(
        (w_avg - w_tot).abs() < 1e-11,
        "fcc spectral sum rule mismatch: avg={w_avg:.12e}, tot={w_tot:.12e}"
    );

    println!(
        "[fcc swap invariance] iters=({},{}) t_res={:.3e} tau_res={:.3e} t_diff={t_diff:.3e} tau_diff={tau_diff:.3e} tau_A_diff={tau_a_diff:.3e} tau_B_diff={tau_b_diff:.3e} species_sep={species_sep:.3e}",
        sol_ab.iterations, sol_ba.iterations, sol_ab.t_residual_inf, sol_ab.tau_residual_inf
    );
}

#[test]
fn test_fcc_kkr_cpa_explicit_non_convergence() {
    let lmax = 2;
    let z = ComplexEnergy::retarded_ha(0.25, WEEK1_ETA_HA).unwrap();
    let bz_tau = fcc_local_bz_tau(lmax);
    let (pot_a, pot_b) = fcc_distinct_potentials(lmax);

    let comps = [
        ScattererComponent::new("A", 0.5, &pot_a).unwrap(),
        ScattererComponent::new("B", 0.5, &pot_b).unwrap(),
    ];
    let cfg = CpaConfig {
        max_iterations: 1,
        tolerance: 1e-12,
        mixing_alpha: 0.5,
        check_causality: true,
    };

    let err = solve_cpa_from_scatterers(z, &comps, &bz_tau, &cfg).unwrap_err();
    match err {
        KkrError::CpaNotConverged {
            iterations,
            residual,
            tolerance,
        } => {
            assert_eq!(iterations, 1);
            assert_eq!(tolerance, 1e-12);
            assert!(
                residual.is_finite() && residual > 0.0 && residual > tolerance,
                "expected finite positive residual > tolerance, got {residual:.3e}"
            );
            println!(
                "[fcc non-convergence] iterations={iterations} residual={residual:.3e} tolerance={tolerance:.3e}"
            );
        }
        other => panic!("expected KkrError::CpaNotConverged, got {other:?}"),
    }
}

/// Fixed-lattice binary alloy CPA sweep (`c = 0.0, 0.5, 1.0`) recording stationary CPA
/// Lloyd DOS, species-resolved spectral weights, and CPA self-consistency residuals.
///
/// Explicitly gated behind the Week-1 pure-metal fcc Al DOS validation gate (#221) so
/// binary alloy production claims are never made before pure-metal fcc Al validation passes.
#[test]
#[ignore = "gated behind Week-1 pure-metal fcc Al DOS gate (#221)"]
fn test_fcc_binary_alloy_cpa_dos_and_spectral_weights_gated() {
    let lmax = 2;
    let conv = KkrConventions::new(lmax, 0.0, SpinNormalization::NonmagneticSpinSummed).unwrap();
    let bz_tau =
        BrillouinZoneTau::from_monkhorst_pack(fcc_al_cell(), [6, 6, 6], [0.5; 3], lmax).unwrap();
    let calc = KkrDosCalculator::new(conv, bz_tau).unwrap();
    let (pot_a, pot_b) = fcc_distinct_potentials(lmax);

    let energies_ha = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45];
    let cfg = CpaConfig {
        max_iterations: 400,
        tolerance: 1e-11,
        mixing_alpha: 0.5,
        check_causality: true,
    };

    println!(
        "# Gated fixed-lattice binary alloy CPA fixture (fcc a={FCC_AL_A_BOHR} Bohr, r_mt={FCC_R_MT_BOHR} Bohr, lmax={lmax}, k=6x6x6, eta={WEEK1_ETA_HA} Ha)"
    );
    println!(
        "# c_A  c_B   E_Ha     n_free       n_CPA_Lloyd  w_total      w_A          w_B          iters  t_res        tau_res"
    );

    for (comp_idx, c_b) in [0.0_f64, 0.5_f64, 1.0_f64].into_iter().enumerate() {
        let c_a = 1.0 - c_b;
        let comps = [
            MuffinTinCpaComponent::new("A", c_a, &pot_a).unwrap(),
            MuffinTinCpaComponent::new("B", c_b, &pot_b).unwrap(),
        ];
        let points = cpa_dos_grid_muffin_tin(
            conv,
            calc.bz_tau(),
            &comps,
            &energies_ha,
            WEEK1_ETA_HA,
            &cfg,
        )
        .unwrap();

        let mut max_t_res = 0.0_f64;
        let mut max_tau_res = 0.0_f64;
        for pt in &points {
            assert!(pt.solution.converged);
            assert!(pt.solution.t_residual_inf <= cfg.tolerance);
            assert!(pt.solution.tau_residual_inf <= cfg.tolerance);
            assert!(pt.total_dos_per_ha.is_finite());
            assert!(pt.total_spectral_weight > 0.0);

            let w_a = pt.component_spectral_weights[0];
            let w_b = pt.component_spectral_weights[1];
            let w_avg = c_a * w_a + c_b * w_b;
            assert!(
                (w_avg - pt.total_spectral_weight).abs() < 1e-10,
                "c_B={c_b} E={} spectral sum mismatch: avg={w_avg:.12e} tot={:.12e}",
                pt.energy_ha,
                pt.total_spectral_weight
            );

            max_t_res = max_t_res.max(pt.solution.t_residual_inf);
            max_tau_res = max_tau_res.max(pt.solution.tau_residual_inf);
            println!(
                "{c_a:4.1}  {c_b:4.1}  {:6.3}  {:11.6}  {:11.6}  {:11.6}  {:11.6}  {:11.6}  {:5}  {:.3e}  {:.3e}",
                pt.energy_ha,
                pt.free_dos_per_ha,
                pt.total_dos_per_ha,
                pt.total_spectral_weight,
                w_a,
                w_b,
                pt.solution.iterations,
                pt.solution.t_residual_inf,
                pt.solution.tau_residual_inf
            );
        }

        // Cross-check pure endpoints against KkrDosCalculator::dos_muffin_tin at midpoint E = 0.30 Ha.
        let mid_idx = 3;
        let z_mid = ComplexEnergy::retarded_ha(energies_ha[mid_idx], WEEK1_ETA_HA).unwrap();
        if comp_idx == 0 {
            let pure = calc.dos_muffin_tin(&pot_a, z_mid).unwrap();
            let err = (points[mid_idx].total_dos_per_ha - pure.total_dos_per_ha).abs();
            assert!(
                err < 1e-9,
                "gated pure A midpoint DOS mismatch: err={err:.3e}"
            );
        } else if comp_idx == 2 {
            let pure = calc.dos_muffin_tin(&pot_b, z_mid).unwrap();
            let err = (points[mid_idx].total_dos_per_ha - pure.total_dos_per_ha).abs();
            assert!(
                err < 1e-9,
                "gated pure B midpoint DOS mismatch: err={err:.3e}"
            );
        }

        let n_integ = integrate_cpa_dos_trapezoid(&points);
        let e_lo = energies_ha[0];
        let e_hi = *energies_ha.last().unwrap();
        println!(
            "# summary c_B={c_b:.1}: integrated_DOS[{e_lo:.2},{e_hi:.2}]={n_integ:.6} states/cell, max_t_res={max_t_res:.3e}, max_tau_res={max_tau_res:.3e}"
        );
    }
}
