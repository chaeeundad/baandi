//! Stage 4C + 4D-1D verification suite: Keldysh nonequilibrium density matrix
//! and 1D self-consistent open-boundary Poisson–NEGF electrostatics
//! (`docs/research/negf-phase4-keldysh-scf-design.md`, issue #222).
//!
//! Dev gates (`dev1_*` .. `dev4_*`) run first; frozen holdouts (`holdout_p4_*`)
//! are evaluated only after all dev gates, `fmt`, and `clippy -D warnings` pass.

use dft_negf::greens::{self, GreensError, min_hermitian_eigenvalue};
use dft_negf::keldysh_scf::{
    ContourAnchor, KeldyshConfig, KeldyshScfError, KeldyshSystem, MODEL_TAG, PoissonNegfConfig,
    ReferenceDensity, WideBandSystem, keldysh_density_matrix, solve_poisson_1d_dirichlet,
    solve_poisson_negf_1d, vacuum_linear_ramp,
};
use dft_negf::landauer_iv::{LandauerIvConfig, fermi_dirac, landauer_iv_point};
use dft_negf::two_terminal::{self, Lead, SolverSettings, TwoTerminalSystem};
use faer::Mat;
use num_complex::Complex64 as C64;
use std::f64::consts::PI;

/// Independent composite Simpson integrator (zero shared quadrature code with `dft-negf`).
fn independent_simpson<F: Fn(f64) -> f64>(a: f64, b: f64, panels: usize, f: F) -> f64 {
    assert!(panels >= 2 && panels.is_multiple_of(2));
    let h = (b - a) / (panels as f64);
    let mut sum = f(a) + f(b);
    for i in 1..panels {
        let x = a + (i as f64) * h;
        let coeff = if i % 2 == 1 { 4.0 } else { 2.0 };
        sum += coeff * f(x);
    }
    sum * h / 3.0
}

/// Independent real-axis tangent-mapped 8192-panel Simpson oracle for single-level
/// wide-band occupation `n_d(E_0; mu_L, kT_L, mu_R, kT_R)`.
fn wideband_level_occ_simpson(
    e0: f64,
    gl: f64,
    gr: f64,
    mu_l: f64,
    kt_l: f64,
    mu_r: f64,
    kt_r: f64,
) -> f64 {
    let gtot = gl + gr;
    let half_g = 0.5 * gtot;
    let y0 = 1.0_f64;
    let eps = 1e-12_f64;
    let a = -0.5 * PI + eps;
    let b = 0.5 * PI - eps;
    independent_simpson(a, b, 8192, |theta| {
        let e = e0 + y0 * theta.tan();
        let cos_t = theta.cos();
        let jac = y0 / (cos_t * cos_t);
        let de = e - e0;
        let lorentz = 1.0 / (de * de + half_g * half_g);
        let fl = fermi_dirac(e, mu_l, kt_l);
        let fr = fermi_dirac(e, mu_r, kt_r);
        (gl * fl + gr * fr) * lorentz * jac / (2.0 * PI)
    })
}

/// Independent real-axis 8192-panel Simpson oracle for single-level wide-band
/// Landauer current integral `J = int T(E) [f_L - f_R] dE`.
fn wideband_level_current_simpson(
    e0: f64,
    gl: f64,
    gr: f64,
    mu_l: f64,
    kt_l: f64,
    mu_r: f64,
    kt_r: f64,
) -> f64 {
    let half_g = 0.5 * (gl + gr);
    let kt_max = kt_l.max(kt_r);
    let e_lo = mu_l.min(mu_r) - 40.0 * kt_max;
    let e_hi = mu_l.max(mu_r) + 40.0 * kt_max;
    independent_simpson(e_lo, e_hi, 8192, |e| {
        let de = e - e0;
        let t = (gl * gr) / (de * de + half_g * half_g);
        t * (fermi_dirac(e, mu_l, kt_l) - fermi_dirac(e, mu_r, kt_r))
    })
}

fn solver_settings_p4() -> SolverSettings {
    SolverSettings {
        eta: 1e-11,
        ..SolverSettings::default()
    }
}

// ============================================================================
// Dev Gate 1: Keldysh WideBand exact oracle + TwoTerminal dual-anchor parity
// ============================================================================

#[test]
fn dev1_keldysh_wideband_exact_and_two_terminal_anchor_parity() {
    let settings = solver_settings_p4();

    // --- Dev 1a: Single-site WideBandSystem ---
    let e0 = 0.25_f64;
    let gl = 0.30_f64;
    let gr = 0.10_f64;
    let gtot = gl + gr;
    let wb = WideBandSystem::single_level(e0, gl, gr, "t");
    let alpha = 0.4_f64;

    let mut worst_wb_t0 = 0.0_f64;
    let mut worst_wb_ft = 0.0_f64;
    let mut worst_wb_anchor = 0.0_f64;

    for &v in &[0.0_f64, 0.6] {
        let mu_l = alpha * v;
        let mu_r = -(1.0 - alpha) * v;

        // T = 0 exact closed-form arctan formula.
        let cfg0 = KeldyshConfig::new(mu_l, mu_r, 0.0, 0.0);
        let res0 = keldysh_density_matrix(KeldyshSystem::WideBand(&wb), &cfg0, &settings).unwrap();
        assert_eq!(res0.model, MODEL_TAG);
        let nd_exact_0 = 0.5
            + (((gl / gtot) * ((mu_l - e0) / (0.5 * gtot)).atan())
                + ((gr / gtot) * ((mu_r - e0) / (0.5 * gtot)).atan()))
                / PI;
        let err0 = (res0.rho[(0, 0)].re - nd_exact_0).abs();
        let ad0 = res0.anchor_diff_frob.unwrap();
        worst_wb_t0 = worst_wb_t0.max(err0);
        worst_wb_anchor = worst_wb_anchor.max(ad0);
        assert!(err0 <= 1e-10, "Dev 1a T=0 V={v}: err={err0:.3e}");
        assert!(ad0 <= 1e-10, "Dev 1a T=0 V={v}: anchor_diff={ad0:.3e}");

        // Finite temperature (both equal kT=0.05 and unequal kT_L=0.04, kT_R=0.08).
        for &(kt_l, kt_r) in &[(0.05_f64, 0.05_f64), (0.04, 0.08)] {
            let cfg_t = KeldyshConfig::new(mu_l, mu_r, kt_l, kt_r);
            let res_t =
                keldysh_density_matrix(KeldyshSystem::WideBand(&wb), &cfg_t, &settings).unwrap();
            let nd_ref = wideband_level_occ_simpson(e0, gl, gr, mu_l, kt_l, mu_r, kt_r);
            let err_t = (res_t.rho[(0, 0)].re - nd_ref).abs();
            let ad_t = res_t.anchor_diff_frob.unwrap();
            worst_wb_ft = worst_wb_ft.max(err_t);
            worst_wb_anchor = worst_wb_anchor.max(ad_t);
            assert!(
                err_t <= 1e-10,
                "Dev 1a V={v} kT=({kt_l},{kt_r}): got {}, ref {nd_ref}, err={err_t:.3e}",
                res_t.rho[(0, 0)].re
            );
            assert!(
                ad_t <= 1e-10,
                "Dev 1a V={v} kT=({kt_l},{kt_r}): anchor_diff={ad_t:.3e}"
            );
        }
    }

    // --- Dev 1b: 5-site TwoTerminalSystem chain ---
    let chain = two_terminal::fixtures::chain_with_device(1.0, &[0.0, 0.3, 0.7, 0.2, 0.0]);
    let ef = 0.1_f64;
    let v = 0.5_f64;
    let kt = 0.05_f64;
    let cfg_c = KeldyshConfig::new(ef + 0.5 * v, ef - 0.5 * v, kt, kt);
    let res_c =
        keldysh_density_matrix(KeldyshSystem::TwoTerminal(&chain), &cfg_c, &settings).unwrap();
    let ad_c = res_c.anchor_diff_frob.unwrap();
    assert!(ad_c <= 1e-10, "Dev 1b anchor_diff={ad_c:.3e}");
    assert!(
        res_c.hermiticity_error <= 1e-12,
        "Dev 1b hermiticity={:.3e}",
        res_c.hermiticity_error
    );
    let min_neq = min_hermitian_eigenvalue(&res_c.delta_rho_neq).unwrap();
    assert!(
        min_neq >= -1e-12,
        "Dev 1b delta_rho_neq min eig={min_neq:.3e}"
    );
    let evals_rho = greens::hermitian_eigenvalues(&res_c.rho).unwrap();
    for &lam in &evals_rho {
        assert!(
            (-1e-12..=1.0 + 1e-12).contains(&lam),
            "Dev 1b rho eigenvalue {lam} outside [0, 1]"
        );
    }

    // Also verify LeftLead anchor explicitly matches RightLead anchor.
    let mut cfg_l = cfg_c.clone();
    cfg_l.anchor = ContourAnchor::LeftLead;
    cfg_l.audit_dual_anchor = false;
    let res_l =
        keldysh_density_matrix(KeldyshSystem::TwoTerminal(&chain), &cfg_l, &settings).unwrap();
    let direct_diff = greens::frobenius(&(&res_c.rho - &res_l.rho));
    assert!(direct_diff <= 1e-10);

    // At V = 0: compare Tr(rho) against independent real-axis DOS integral using
    // the exact Van-Hove-canceling substitution E = -2 cos(u), u in (0, pi), dE = 2 sin(u) du
    // (all on-site energies >= 0, so any discrete state above +2 has f(E; 0.1, 0.05) < 1e-16).
    let cfg_eq = KeldyshConfig::new(ef, ef, kt, kt);
    let res_eq =
        keldysh_density_matrix(KeldyshSystem::TwoTerminal(&chain), &cfg_eq, &settings).unwrap();
    let tr_ozaki = greens::trace(&res_eq.rho).re;
    let eps_u = 1e-9_f64;
    let tr_dos = independent_simpson(eps_u, PI - eps_u, 4096, |u| {
        let e = -2.0 * u.cos();
        let de_du = 2.0 * u.sin();
        let z = C64::new(e, settings.eta);
        let gl = greens::surface_green_modes(
            z,
            &chain.left.h00,
            &greens::adjoint(&chain.left.h01),
            settings.decimation.solve_residual_tol,
            settings.dyson_tol,
        )
        .unwrap()
        .g;
        let gr = greens::surface_green_modes(
            z,
            &chain.right.h00,
            &chain.right.h01,
            settings.decimation.solve_residual_tol,
            settings.dyson_tol,
        )
        .unwrap()
        .g;
        let sl = &greens::adjoint(&chain.v_left_device) * &gl * &chain.v_left_device;
        let sr = &chain.v_device_right * &gr * &greens::adjoint(&chain.v_device_right);
        let g = greens::resolvent(
            z,
            &chain.device,
            &(&sl + &sr),
            settings.decimation.solve_residual_tol,
        )
        .unwrap();
        let a = greens::spectral(&g);
        greens::trace(&a).re * fermi_dirac(e, ef, kt) * de_du / (2.0 * PI)
    });
    let dos_err = (tr_ozaki - tr_dos).abs();
    assert!(
        dos_err <= 1e-9,
        "Dev 1b |Tr(rho) - N_DOS| = {dos_err:.3e} > 1e-9 (ozaki={tr_ozaki}, dos={tr_dos})"
    );
    println!(
        "[P4-Dev-1] WB worst_T0={worst_wb_t0:.3e}, worst_FT={worst_wb_ft:.3e}, WB_anchor={worst_wb_anchor:.3e}; 5-site anchor={ad_c:.3e}, min_neq={min_neq:.3e}, poles={}, |Tr(rho)-N_DOS|={dos_err:.3e}",
        res_c.ozaki_poles_used
    );
}

// ============================================================================
// Dev Gate 2: 1D Discrete Dirichlet Poisson Solver Oracles
// ============================================================================

#[test]
fn dev2_poisson_1d_dirichlet_vacuum_sine_and_shift_covariance() {
    let mut worst_vac = 0.0_f64;
    let mut worst_sine = 0.0_f64;
    let mut worst_shift = 0.0_f64;
    let mut worst_res = 0.0_f64;

    for &n in &[1usize, 5, 20] {
        let vl = 0.37_f64;
        let vr = -0.61_f64;

        // 1. Vacuum linear ramp (delta_n = 0).
        let zeros = vec![0.0_f64; n];
        let (v_vac, res_vac) = solve_poisson_1d_dirichlet(&zeros, 0.75, vl, vr).unwrap();
        let ramp = vacuum_linear_ramp(n, vl, vr);
        worst_res = worst_res.max(res_vac);
        for i in 0..n {
            worst_vac = worst_vac.max((v_vac[i] - ramp[i]).abs());
        }

        // 2. Discrete sine eigenfunction delta_n[i] = sin(pi * (i+1) / (N+1)).
        let kappa = 0.85_f64;
        let dn_sine: Vec<f64> = (0..n)
            .map(|i| (PI * ((i + 1) as f64) / ((n + 1) as f64)).sin())
            .collect();
        let s_half = (PI / (2.0 * ((n + 1) as f64))).sin();
        let eig = 4.0 * s_half * s_half;
        let (v_sine, res_sine) = solve_poisson_1d_dirichlet(&dn_sine, kappa, 0.0, 0.0).unwrap();
        worst_res = worst_res.max(res_sine);
        for i in 0..n {
            let exact = kappa * dn_sine[i] / eig;
            worst_sine = worst_sine.max((v_sine[i] - exact).abs());
        }

        // 3. Constant boundary shift covariance (v_L + c, v_R + c) -> v + c*1.
        let c_shift = 1.43_f64;
        let (v_base, res_b) = solve_poisson_1d_dirichlet(&dn_sine, kappa, vl, vr).unwrap();
        let (v_sh, res_s) =
            solve_poisson_1d_dirichlet(&dn_sine, kappa, vl + c_shift, vr + c_shift).unwrap();
        worst_res = worst_res.max(res_b).max(res_s);
        for i in 0..n {
            worst_shift = worst_shift.max(((v_sh[i] - v_base[i]) - c_shift).abs());
        }
    }

    assert!(worst_vac <= 1e-14, "Dev 2 vacuum err={worst_vac:.3e}");
    assert!(worst_shift <= 1e-14, "Dev 2 shift err={worst_shift:.3e}");
    assert!(worst_sine <= 1e-13, "Dev 2 sine err={worst_sine:.3e}");
    assert!(worst_res <= 1e-13, "Dev 2 residual={worst_res:.3e}");
    println!(
        "[P4-Dev-2] Poisson 1D (N=1,5,20): vac={worst_vac:.3e}, sine={worst_sine:.3e}, shift={worst_shift:.3e}, res={worst_res:.3e}"
    );
}

// ============================================================================
// Dev Gate 3: Gold-Standard Self-Consistent Bias-Gauge Invariance vs Fixed-H
// ============================================================================

#[test]
fn dev3_self_consistent_bias_gauge_invariance_vs_fixed_h() {
    let settings = solver_settings_p4();
    let chain = two_terminal::fixtures::chain_with_device(1.0, &[0.0, 0.6, 0.1, -0.2, 0.0]);
    let ef = 0.1_f64;
    let kt = 0.05_f64;
    let v_bias = 0.6_f64;
    let kappa = 0.5_f64;
    let alphas = [0.0_f64, 0.3, 0.5, 1.0];

    let mut results = Vec::new();
    for &alpha in &alphas {
        let mut cfg = PoissonNegfConfig::symmetric(ef, v_bias, kt, kappa);
        cfg.bias_split = alpha;
        let res =
            solve_poisson_negf_1d(KeldyshSystem::TwoTerminal(&chain), &cfg, &settings).unwrap();
        assert_eq!(res.model, MODEL_TAG);
        assert!(
            res.anchor_diff_frob <= 1e-10,
            "Dev 3 alpha={alpha}: anchor_diff={:.3e}",
            res.anchor_diff_frob
        );
        results.push(res);
    }

    let r0 = &results[0];
    let mut worst_i = 0.0_f64;
    let mut worst_n = 0.0_f64;
    let mut worst_v = 0.0_f64;
    for (idx, r) in results.iter().enumerate().skip(1) {
        let da = alphas[idx] - alphas[0];
        let di = (r.current_e_over_h - r0.current_e_over_h).abs();
        let dn = r
            .occupations
            .iter()
            .zip(&r0.occupations)
            .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
        let dv = r
            .potential
            .iter()
            .zip(&r0.potential)
            .fold(0.0_f64, |acc, (&a, &b)| {
                acc.max(((a - b) - da * v_bias).abs())
            });
        worst_i = worst_i.max(di);
        worst_n = worst_n.max(dn);
        worst_v = worst_v.max(dv);
    }
    assert!(worst_i <= 1e-9, "Dev 3 gauge I_SCF diff={worst_i:.3e}");
    assert!(worst_n <= 1e-9, "Dev 3 gauge n* diff={worst_n:.3e}");
    assert!(worst_v <= 1e-9, "Dev 3 gauge v* shift diff={worst_v:.3e}");

    // Contrast check: Phase 3 fixed-H current MUST vary substantially across alpha_V = 0 vs 1!
    let mut fixed_cfg_0 = LandauerIvConfig::symmetric(ef, kt);
    fixed_cfg_0.bias_split = 0.0;
    let mut fixed_cfg_1 = LandauerIvConfig::symmetric(ef, kt);
    fixed_cfg_1.bias_split = 1.0;
    let i_fixed_0 = landauer_iv_point(
        |e| {
            Ok::<f64, GreensError>(
                two_terminal::transmission_at(&chain, e, &settings)?.transmission,
            )
        },
        v_bias,
        &fixed_cfg_0,
    )
    .unwrap()
    .current_e_over_h;
    let i_fixed_1 = landauer_iv_point(
        |e| {
            Ok::<f64, GreensError>(
                two_terminal::transmission_at(&chain, e, &settings)?.transmission,
            )
        },
        v_bias,
        &fixed_cfg_1,
    )
    .unwrap()
    .current_e_over_h;
    let fixed_drift = (i_fixed_1 - i_fixed_0).abs();
    assert!(
        fixed_drift > 1e-2,
        "Expected fixed-H drift > 1e-2 across alpha_V=0 vs 1, got {fixed_drift:.3e}"
    );
    println!(
        "[P4-Dev-3] Bias-gauge invariance (alpha=0,0.3,0.5,1): I_SCF={:.9} (diff={worst_i:.2e}), dn={worst_n:.2e}, dv={worst_v:.2e}, iters={}, vs fixed-H drift={fixed_drift:.3e}",
        r0.current_e_over_h, r0.iterations
    );
}

// ============================================================================
// Dev Gate 4: Single-Level Hartree Charging Bisection Oracle + Fail-Closed Guards
// ============================================================================

#[test]
fn dev4_single_level_hartree_charging_oracle_and_fail_closed_guards() {
    let settings = solver_settings_p4();
    let e0 = 0.2_f64;
    let gl = 0.25_f64;
    let gr = 0.15_f64;
    let n0 = 0.5_f64;
    let u_hartree = 0.8_f64;
    let kappa = 2.0 * u_hartree; // N = 1 => U = kappa / 2 = 0.8
    let ef = 0.0_f64;
    let v_bias = 0.7_f64;
    let kt = 0.04_f64;
    let wb = WideBandSystem::single_level(e0, gl, gr, "t");

    let mut worst_nd = 0.0_f64;
    let mut worst_i = 0.0_f64;
    let mut prev_res: Option<(f64, f64)> = None;

    for &alpha in &[0.5_f64, 0.2] {
        let v_l = alpha * v_bias;
        let v_r = -(1.0 - alpha) * v_bias;
        let mu_l = ef + v_l;
        let mu_r = ef + v_r;

        // Independent scalar bisection on g(n) = n - n_exact(e0 + (v_l+v_r)/2 + U*(n - n0)) = 0.
        // Strictly increasing in n (since dn_exact/dE_eff < 0 and U > 0) -> unique root in [0, 1].
        let mut lo = 0.0_f64;
        let mut hi = 1.0_f64;
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            let e_eff = e0 + 0.5 * (v_l + v_r) + u_hartree * (mid - n0);
            let n_eval = wideband_level_occ_simpson(e_eff, gl, gr, mu_l, kt, mu_r, kt);
            if mid - n_eval < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let nd_bisect = 0.5 * (lo + hi);
        let e_eff_star = e0 + 0.5 * (v_l + v_r) + u_hartree * (nd_bisect - n0);
        let i_bisect = wideband_level_current_simpson(e_eff_star, gl, gr, mu_l, kt, mu_r, kt);

        let mut cfg = PoissonNegfConfig::symmetric(ef, v_bias, kt, kappa);
        cfg.bias_split = alpha;
        cfg.spin_degeneracy = 1;
        cfg.reference_density = ReferenceDensity::Explicit(vec![n0]);
        let res = solve_poisson_negf_1d(KeldyshSystem::WideBand(&wb), &cfg, &settings).unwrap();
        let err_nd = (res.occupations[0] - nd_bisect).abs();
        let err_i = (res.current_e_over_h - i_bisect).abs();
        worst_nd = worst_nd.max(err_nd);
        worst_i = worst_i.max(err_i);
        assert!(err_nd <= 1e-10, "Dev 4 alpha={alpha} nd err={err_nd:.3e}");
        assert!(err_i <= 1e-10, "Dev 4 alpha={alpha} I err={err_i:.3e}");
        assert!(res.anchor_diff_frob <= 1e-10);

        if let Some((prev_n, prev_i)) = prev_res {
            assert!((res.occupations[0] - prev_n).abs() <= 1e-10);
            assert!((res.current_e_over_h - prev_i).abs() <= 1e-10);
        }
        prev_res = Some((res.occupations[0], res.current_e_over_h));
    }

    // --- 5 Fail-closed negative controls ---
    // 1. Negative kappa -> InvalidParameter.
    let mut bad_k = PoissonNegfConfig::symmetric(ef, v_bias, kt, -0.1);
    bad_k.spin_degeneracy = 1;
    assert!(matches!(
        solve_poisson_negf_1d(KeldyshSystem::WideBand(&wb), &bad_k, &settings),
        Err(KeldyshScfError::InvalidParameter { what: "kappa", .. })
    ));

    // 2. max_iterations = 1 on nontrivial charging -> ScfNotConverged.
    let mut bad_it = PoissonNegfConfig::symmetric(ef, v_bias, kt, kappa);
    bad_it.spin_degeneracy = 1;
    bad_it.reference_density = ReferenceDensity::Explicit(vec![n0]);
    bad_it.max_iterations = 1;
    bad_it.tol_scf = 1e-12;
    assert!(matches!(
        solve_poisson_negf_1d(KeldyshSystem::WideBand(&wb), &bad_it, &settings),
        Err(KeldyshScfError::ScfNotConverged { .. })
    ));

    // 3. Tiny max_ozaki_poles = 2 on TwoTerminalSystem -> ContourNotConverged.
    let chain = two_terminal::fixtures::chain_with_device(1.0, &[0.0, 0.3, 0.0]);
    let mut bad_oz = KeldyshConfig::new(0.0, 0.0, 0.05, 0.05);
    bad_oz.ozaki_poles = 2;
    bad_oz.max_ozaki_poles = 2;
    assert!(matches!(
        keldysh_density_matrix(KeldyshSystem::TwoTerminal(&chain), &bad_oz, &settings),
        Err(KeldyshScfError::ContourNotConverged { .. })
    ));

    // 4. Non-finite input -> InvalidParameter.
    let bad_nan = PoissonNegfConfig::symmetric(ef, f64::NAN, kt, kappa);
    assert!(matches!(
        solve_poisson_negf_1d(KeldyshSystem::WideBand(&wb), &bad_nan, &settings),
        Err(KeldyshScfError::InvalidParameter { what: "bias", .. })
    ));

    // 5. Non-Hermitian H_D -> Greens(NotHermitian).
    let mut bad_wb = wb.clone();
    bad_wb.device[(0, 0)] = C64::new(0.2, 0.1);
    let ok_cfg = PoissonNegfConfig::symmetric(ef, v_bias, kt, kappa);
    assert!(matches!(
        solve_poisson_negf_1d(KeldyshSystem::WideBand(&bad_wb), &ok_cfg, &settings),
        Err(KeldyshScfError::Greens(GreensError::NotHermitian { .. }))
    ));

    println!(
        "[P4-Dev-4] Hartree charging oracle: worst_nd={worst_nd:.3e}, worst_I={worst_i:.3e}, 5/5 fail-closed guards PASS"
    );
}

#[test]
fn dev5_decoupled_level_anchor_mismatch_and_finite_coupled_control() {
    let settings = solver_settings_p4();
    let mu_l = 0.4_f64;
    let mu_r = -0.4_f64;
    let kt_fin = 0.05_f64;
    let kappa = 0.2_f64;

    let build_three_site_tt = |t_mid: f64| -> TwoTerminalSystem {
        let mut dev = Mat::<C64>::zeros(3, 3);
        dev[(0, 1)] = C64::new(-t_mid, 0.0);
        dev[(1, 0)] = C64::new(-t_mid, 0.0);
        dev[(1, 2)] = C64::new(-t_mid, 0.0);
        dev[(2, 1)] = C64::new(-t_mid, 0.0);
        let mut v_ld = Mat::<C64>::zeros(1, 3);
        v_ld[(0, 0)] = C64::new(-1.0, 0.0);
        let mut v_dr = Mat::<C64>::zeros(3, 1);
        v_dr[(2, 0)] = C64::new(-1.0, 0.0);
        let lead = Lead {
            h00: Mat::from_fn(1, 1, |_, _| C64::new(0.0, 0.0)),
            h01: Mat::from_fn(1, 1, |_, _| C64::new(-1.0, 0.0)),
        };
        TwoTerminalSystem {
            device: dev,
            left: lead.clone(),
            v_left_device: v_ld,
            right: lead,
            v_device_right: v_dr,
            energy_unit: "tb".to_string(),
        }
    };

    let build_three_site_wb = |t_mid: f64| -> WideBandSystem {
        let mut dev = Mat::<C64>::zeros(3, 3);
        dev[(0, 1)] = C64::new(-t_mid, 0.0);
        dev[(1, 0)] = C64::new(-t_mid, 0.0);
        dev[(1, 2)] = C64::new(-t_mid, 0.0);
        dev[(2, 1)] = C64::new(-t_mid, 0.0);
        let mut gl = Mat::<C64>::zeros(3, 3);
        gl[(0, 0)] = C64::new(0.8, 0.0);
        let mut gr = Mat::<C64>::zeros(3, 3);
        gr[(2, 2)] = C64::new(0.8, 0.0);
        WideBandSystem {
            device: dev,
            gamma_left: gl,
            gamma_right: gr,
            energy_unit: "tb".to_string(),
        }
    };

    let kcfg_fin = KeldyshConfig::new(mu_l, mu_r, kt_fin, kt_fin);
    let kcfg_t0 = KeldyshConfig::new(mu_l, mu_r, 0.0, 0.0);
    let scf_cfg = PoissonNegfConfig::symmetric(0.0, mu_l - mu_r, kt_fin, kappa);

    // 1. TwoTerminalSystem: decoupled middle site (t_mid = 0) vs finite-coupled control (t_mid = 0.25).
    let tt_dec = build_three_site_tt(0.0);
    let tt_cpl = build_three_site_tt(0.25);

    let err_tt_fin =
        keldysh_density_matrix(KeldyshSystem::TwoTerminal(&tt_dec), &kcfg_fin, &settings);
    let tt_dec_fin_diff = match err_tt_fin {
        Err(KeldyshScfError::AnchorMismatch {
            anchor_diff_frob, ..
        }) => {
            assert!(
                anchor_diff_frob > 0.9,
                "expected ~1.0 anchor mismatch for decoupled TT kT>0, got {anchor_diff_frob:.3e}"
            );
            anchor_diff_frob
        }
        other => panic!("expected AnchorMismatch for decoupled TT kT>0, got {other:?}"),
    };

    let err_tt_t0 =
        keldysh_density_matrix(KeldyshSystem::TwoTerminal(&tt_dec), &kcfg_t0, &settings);
    let tt_dec_t0_diff = match err_tt_t0 {
        Err(KeldyshScfError::AnchorMismatch {
            anchor_diff_frob, ..
        }) => {
            assert!(
                anchor_diff_frob > 0.9,
                "expected ~1.0 anchor mismatch for decoupled TT kT=0, got {anchor_diff_frob:.3e}"
            );
            anchor_diff_frob
        }
        other => panic!("expected AnchorMismatch for decoupled TT kT=0, got {other:?}"),
    };

    let err_tt_scf =
        solve_poisson_negf_1d(KeldyshSystem::TwoTerminal(&tt_dec), &scf_cfg, &settings);
    assert!(
        matches!(
            err_tt_scf,
            Err(KeldyshScfError::AnchorMismatch {
                anchor_diff_frob, ..
            }) if anchor_diff_frob > 0.5
        ),
        "expected AnchorMismatch in TT SCF for decoupled site, got {err_tt_scf:?}"
    );

    let tt_cpl_fin =
        keldysh_density_matrix(KeldyshSystem::TwoTerminal(&tt_cpl), &kcfg_fin, &settings)
            .expect("coupled TT kT>0 control");
    let tt_cpl_t0 =
        keldysh_density_matrix(KeldyshSystem::TwoTerminal(&tt_cpl), &kcfg_t0, &settings)
            .expect("coupled TT kT=0 control");
    let tt_cpl_scf =
        solve_poisson_negf_1d(KeldyshSystem::TwoTerminal(&tt_cpl), &scf_cfg, &settings)
            .expect("coupled TT SCF control");
    assert!(tt_cpl_fin.anchor_diff_frob.unwrap() <= 1e-10);
    assert!(tt_cpl_t0.anchor_diff_frob.unwrap() <= 1e-10);
    assert!(tt_cpl_scf.anchor_diff_frob <= 1e-10);

    // 2. WideBandSystem: decoupled middle site (t_mid = 0) vs finite-coupled control (t_mid = 0.25).
    let wb_dec = build_three_site_wb(0.0);
    let wb_cpl = build_three_site_wb(0.25);

    let err_wb_fin = keldysh_density_matrix(KeldyshSystem::WideBand(&wb_dec), &kcfg_fin, &settings);
    let wb_dec_fin_diff = match err_wb_fin {
        Err(KeldyshScfError::AnchorMismatch {
            anchor_diff_frob, ..
        }) => {
            assert!(
                anchor_diff_frob > 0.9,
                "expected ~1.0 anchor mismatch for decoupled WB kT>0, got {anchor_diff_frob:.3e}"
            );
            anchor_diff_frob
        }
        other => panic!("expected AnchorMismatch for decoupled WB kT>0, got {other:?}"),
    };

    let err_wb_t0 = keldysh_density_matrix(KeldyshSystem::WideBand(&wb_dec), &kcfg_t0, &settings);
    let wb_dec_t0_diff = match err_wb_t0 {
        Err(KeldyshScfError::AnchorMismatch {
            anchor_diff_frob, ..
        }) => {
            assert!(
                anchor_diff_frob > 0.9,
                "expected ~1.0 anchor mismatch for decoupled WB kT=0, got {anchor_diff_frob:.3e}"
            );
            anchor_diff_frob
        }
        other => panic!("expected AnchorMismatch for decoupled WB kT=0, got {other:?}"),
    };

    let err_wb_scf = solve_poisson_negf_1d(KeldyshSystem::WideBand(&wb_dec), &scf_cfg, &settings);
    assert!(
        matches!(
            err_wb_scf,
            Err(KeldyshScfError::AnchorMismatch {
                anchor_diff_frob, ..
            }) if anchor_diff_frob > 0.5
        ),
        "expected AnchorMismatch in WB SCF for decoupled site, got {err_wb_scf:?}"
    );

    // 3. Rotated / degenerate dark state in WideBandSystem (H_D = 0*I_2 rotated by 45 deg,
    //    bright state (|0>+|1>)/sqrt(2) coupled with Gamma=1.0, dark state (|0>-|1>)/sqrt(2) decoupled).
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    let u = Mat::from_fn(2, 2, |i, j| {
        let v = match (i, j) {
            (0, 0) | (1, 0) | (0, 1) => inv_sqrt2,
            _ => -inv_sqrt2,
        };
        C64::new(v, 0.0)
    });
    let mut g_diag = Mat::<C64>::zeros(2, 2);
    g_diag[(0, 0)] = C64::new(0.5, 0.0);
    let g_rot = &u * &g_diag * greens::adjoint(&u);
    let wb_dark = WideBandSystem {
        device: Mat::<C64>::zeros(2, 2),
        gamma_left: g_rot.clone(),
        gamma_right: g_rot,
        energy_unit: "tb".to_string(),
    };
    let err_dark = keldysh_density_matrix(KeldyshSystem::WideBand(&wb_dark), &kcfg_fin, &settings);
    assert!(
        matches!(
            err_dark,
            Err(KeldyshScfError::AnchorMismatch {
                anchor_diff_frob, ..
            }) if anchor_diff_frob > 0.9
        ),
        "expected AnchorMismatch for degenerate rotated dark state, got {err_dark:?}"
    );

    let wb_cpl_fin = keldysh_density_matrix(KeldyshSystem::WideBand(&wb_cpl), &kcfg_fin, &settings)
        .expect("coupled WB kT>0 control");
    let wb_cpl_t0 = keldysh_density_matrix(KeldyshSystem::WideBand(&wb_cpl), &kcfg_t0, &settings)
        .expect("coupled WB kT=0 control");
    let wb_cpl_scf = solve_poisson_negf_1d(KeldyshSystem::WideBand(&wb_cpl), &scf_cfg, &settings)
        .expect("coupled WB SCF control");
    assert!(wb_cpl_fin.anchor_diff_frob.unwrap() <= 1e-10);
    assert!(wb_cpl_t0.anchor_diff_frob.unwrap() <= 1e-10);
    assert!(wb_cpl_scf.anchor_diff_frob <= 1e-10);

    // 4. Long coupled 18-site WideBandSystem chain (leads only on sites 0 & 17) verifying
    //    the Chebyshev observability Gramian never falsely flags distant coupled sites.
    let n_long = 18;
    let mut h_long = Mat::<C64>::zeros(n_long, n_long);
    for i in 0..(n_long - 1) {
        h_long[(i, i + 1)] = C64::new(-1.0, 0.0);
        h_long[(i + 1, i)] = C64::new(-1.0, 0.0);
    }
    let mut gl_long = Mat::<C64>::zeros(n_long, n_long);
    gl_long[(0, 0)] = C64::new(0.8, 0.0);
    let mut gr_long = Mat::<C64>::zeros(n_long, n_long);
    gr_long[(n_long - 1, n_long - 1)] = C64::new(0.8, 0.0);
    let wb_long = WideBandSystem {
        device: h_long,
        gamma_left: gl_long,
        gamma_right: gr_long,
        energy_unit: "tb".to_string(),
    };
    let wb_long_res =
        keldysh_density_matrix(KeldyshSystem::WideBand(&wb_long), &kcfg_fin, &settings)
            .expect("18-site coupled WB chain must not falsely decouple");
    assert!(wb_long_res.anchor_diff_frob.unwrap() <= 1e-10);

    println!(
        "[P4-Dev-5] Decoupled AnchorMismatch (TT kT>0={tt_dec_fin_diff:.3}, TT kT=0={tt_dec_t0_diff:.3}, WB kT>0={wb_dec_fin_diff:.3}, WB kT=0={wb_dec_t0_diff:.3}, +SCF+dark) vs coupled controls (TT={:.2e}/{:.2e}/{:.2e}, WB={:.2e}/{:.2e}/{:.2e}, 18-site={:.2e}): PASS",
        tt_cpl_fin.anchor_diff_frob.unwrap(),
        tt_cpl_t0.anchor_diff_frob.unwrap(),
        tt_cpl_scf.anchor_diff_frob,
        wb_cpl_fin.anchor_diff_frob.unwrap(),
        wb_cpl_t0.anchor_diff_frob.unwrap(),
        wb_cpl_scf.anchor_diff_frob,
        wb_long_res.anchor_diff_frob.unwrap()
    );
}

// ============================================================================
// Frozen Holdouts (evaluated ONCE after Dev Gates 1-4 pass; §4.2)
// ============================================================================

#[test]
fn holdout_p4_a_asymmetric_double_barrier_scf() {
    let settings = solver_settings_p4();
    let chain =
        two_terminal::fixtures::chain_with_device(1.0, &[0.0, 0.85, 0.15, -0.10, 0.15, 0.55, 0.0]);
    let ef = 0.05_f64;
    let kt = 0.04_f64;
    let kappa = 0.45_f64;

    // V = 0 exact equilibrium check.
    let cfg0 = PoissonNegfConfig::symmetric(ef, 0.0, kt, kappa);
    let r0 = solve_poisson_negf_1d(KeldyshSystem::TwoTerminal(&chain), &cfg0, &settings).unwrap();
    let v0_inf = r0
        .potential
        .iter()
        .fold(0.0_f64, |acc, &x| acc.max(x.abs()));
    assert!(v0_inf <= 1e-12, "Holdout P4-A V=0 |v*|={v0_inf:.3e}");
    assert!(
        r0.current_e_over_h.abs() <= 1e-12,
        "Holdout P4-A V=0 |I|={:.3e}",
        r0.current_e_over_h.abs()
    );

    for &v_bias in &[0.4_f64, 0.8] {
        let mut cfg_a = PoissonNegfConfig::symmetric(ef, v_bias, kt, kappa);
        cfg_a.bias_split = 0.25;
        let mut cfg_b = PoissonNegfConfig::symmetric(ef, v_bias, kt, kappa);
        cfg_b.bias_split = 0.75;

        let ra =
            solve_poisson_negf_1d(KeldyshSystem::TwoTerminal(&chain), &cfg_a, &settings).unwrap();
        let rb =
            solve_poisson_negf_1d(KeldyshSystem::TwoTerminal(&chain), &cfg_b, &settings).unwrap();

        let di = (ra.current_e_over_h - rb.current_e_over_h).abs();
        let dn = ra
            .occupations
            .iter()
            .zip(&rb.occupations)
            .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
        let dv = rb
            .potential
            .iter()
            .zip(&ra.potential)
            .fold(0.0_f64, |acc, (&b, &a)| {
                acc.max(((b - a) - 0.5 * v_bias).abs())
            });
        let charging = ra
            .potential
            .iter()
            .zip(&ra.vacuum_ramp)
            .fold(0.0_f64, |acc, (&v, &vr)| acc.max((v - vr).abs()));

        assert!(di <= 1e-9, "Holdout P4-A V={v_bias} dI={di:.3e}");
        assert!(dn <= 1e-9, "Holdout P4-A V={v_bias} dn={dn:.3e}");
        assert!(dv <= 1e-9, "Holdout P4-A V={v_bias} dv={dv:.3e}");
        assert!(ra.anchor_diff_frob <= 1e-10 && rb.anchor_diff_frob <= 1e-10);
        assert!(
            charging > 1e-3,
            "Holdout P4-A V={v_bias} expected nontrivial charging > 1e-3, got {charging:.3e}"
        );
        println!(
            "Holdout P4-A V={v_bias:.1}: I_SCF={:.9}, dI={di:.2e}, dn={dn:.2e}, dv={dv:.2e}, |v*-v_ramp|={charging:.4e}, anchor={:.2e}, iters=({},{})",
            ra.current_e_over_h, ra.anchor_diff_frob, ra.iterations, rb.iterations
        );
    }
}

#[test]
fn holdout_p4_b_metallic_screening_decay() {
    let settings = solver_settings_p4();
    let chain = two_terminal::fixtures::chain_with_device(1.0, &[0.0; 15]);
    let ef = 0.0_f64;
    let kt = 0.05_f64;
    let v_bias = 0.2_f64;

    // 1. Bare capacitor (kappa = 0) matches exact linear ramp.
    let cfg_vac = PoissonNegfConfig::symmetric(ef, v_bias, kt, 0.0);
    let r_vac =
        solve_poisson_negf_1d(KeldyshSystem::TwoTerminal(&chain), &cfg_vac, &settings).unwrap();
    let vac_diff = r_vac
        .potential
        .iter()
        .zip(&r_vac.vacuum_ramp)
        .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
    assert!(vac_diff <= 1e-14);

    // 2. Thomas-Fermi metallic screening (kappa = 0.8) at alpha = 0.5 vs alpha = 0.2.
    let cfg_sym = PoissonNegfConfig::symmetric(ef, v_bias, kt, 0.8);
    let r_sym =
        solve_poisson_negf_1d(KeldyshSystem::TwoTerminal(&chain), &cfg_sym, &settings).unwrap();
    let mut cfg_asym = cfg_sym.clone();
    cfg_asym.bias_split = 0.2;
    let r_asym =
        solve_poisson_negf_1d(KeldyshSystem::TwoTerminal(&chain), &cfg_asym, &settings).unwrap();

    // Spatial antisymmetry v[14-i] == -v[i] and dn[14-i] == -dn[i] at alpha = 0.5.
    let mut max_v_anti = 0.0_f64;
    let mut max_dn_anti = 0.0_f64;
    for i in 0..15 {
        max_v_anti = max_v_anti.max((r_sym.potential[14 - i] + r_sym.potential[i]).abs());
        max_dn_anti =
            max_dn_anti.max((r_sym.excess_occupations[14 - i] + r_sym.excess_occupations[i]).abs());
    }
    assert!(
        max_v_anti <= 1e-9,
        "Holdout P4-B v antisym={max_v_anti:.3e}"
    );
    assert!(
        max_dn_anti <= 1e-9,
        "Holdout P4-B dn antisym={max_dn_anti:.3e}"
    );

    // Thomas-Fermi screening: interior electric field |v_9 - v_8| (0-based: v[8] - v[7]) < 0.5 * V / 16.
    let bare_field = v_bias / 16.0;
    let interior_field = (r_sym.potential[8] - r_sym.potential[7]).abs();
    assert!(
        interior_field < 0.5 * bare_field,
        "Holdout P4-B interior field {interior_field:.4e} not screened below 0.5 * {bare_field:.4e}"
    );

    // Dipole sign: delta n_1 < 0 < delta n_15 (0-based: [0] < 0 < [14]).
    assert!(
        r_sym.excess_occupations[0] < 0.0 && r_sym.excess_occupations[14] > 0.0,
        "Holdout P4-B dipole sign wrong: dn[0]={}, dn[14]={}",
        r_sym.excess_occupations[0],
        r_sym.excess_occupations[14]
    );
    assert!(r_sym.anchor_diff_frob <= 1e-10 && r_asym.anchor_diff_frob <= 1e-10);

    // Bias-gauge invariance alpha=0.5 vs alpha=0.2.
    let di = (r_sym.current_e_over_h - r_asym.current_e_over_h).abs();
    let dn = r_sym
        .occupations
        .iter()
        .zip(&r_asym.occupations)
        .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
    let dv = r_sym
        .potential
        .iter()
        .zip(&r_asym.potential)
        .fold(0.0_f64, |acc, (&a, &b)| {
            acc.max(((a - b) - 0.3 * v_bias).abs())
        });
    assert!(di <= 1e-9, "Holdout P4-B gauge dI={di:.3e}");
    assert!(dn <= 1e-9, "Holdout P4-B gauge dn={dn:.3e}");
    assert!(dv <= 1e-9, "Holdout P4-B gauge dv={dv:.3e}");

    println!(
        "Holdout P4-B (15-site metallic screening, kappa=0.8): PASS, interior_field/bare={:.4}, dn[0]={:+.6}, dn[14]={:+.6}, anti_v={max_v_anti:.2e}, gauge(dI={di:.2e}, dn={dn:.2e}, dv={dv:.2e}), anchor={:.2e}, iters={}",
        interior_field / bare_field,
        r_sym.excess_occupations[0],
        r_sym.excess_occupations[14],
        r_sym.anchor_diff_frob,
        r_sym.iterations
    );
}
