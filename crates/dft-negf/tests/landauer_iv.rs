//! Stage P3 verification suite: fixed-H finite-bias Landauer–Büttiker current
//! `I(V, T_L, T_R)` and differential conductance `dI/dV`
//! (`docs/research/negf-phase3-design.md`, issue #222).
//!
//! Dev gates (`dev1_*` .. `dev4_*`) run first; frozen holdouts (`holdout_p3_*`)
//! are evaluated only after all dev gates, `fmt`, and `clippy -D warnings` pass.

use dft_negf::device_junction::{
    AlignmentMode, DeviceJunctionSpec, DeviceMapping, EnergyFrame, InterfaceTolerances, LeadGauge,
    WrapAroundPolicy, build_pristine_supercell,
};
use dft_negf::landauer_iv::{
    LandauerIvConfig, LandauerIvError, MODEL_TAG, bulk_landauer_iv, device_landauer_iv, fermi_diff,
    fermi_dirac, landauer_iv_curve, landauer_iv_point, linear_response_conductance,
    neg_fermi_deriv,
};
use dft_negf::principal_layer::{
    DEFAULT_HERMITICITY_TOL, HoppingBlock, PackingPolicy, RealSpaceHamiltonian, TransportAxis,
    TransverseMesh,
};
use dft_negf::two_terminal::SolverSettings;
use faer::Mat;
use num_complex::Complex64 as C64;

const EV_TO_HA: f64 = 1.0 / 27.211_386_245_988;
const KB_HA_PER_K: f64 = 1.380_649e-23 / (27.211_386_245_988 * 1.602_176_634e-19);

fn c(re: f64, im: f64) -> C64 {
    C64::new(re, im)
}

/// Independent high-order composite Simpson integrator for cross-checking
/// smooth finite-temperature integrals without sharing any quadrature code
/// with `dft_negf::landauer_iv`.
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

/// Exact overflow-safe primitive `F(E; mu, kT) = -kT * ln(1 + exp(-(E - mu)/kT))`
/// whose derivative `dF/dE = f(E; mu, kT)` identically.
fn exact_fermi_primitive(e: f64, mu: f64, kt: f64) -> f64 {
    assert!(kt > 0.0);
    let x = (e - mu) / kt;
    if x >= 0.0 {
        -kt * (-x).exp().ln_1p()
    } else {
        (e - mu) - kt * x.exp().ln_1p()
    }
}

fn uniform_chain(onsite: f64, t: f64, unit: &str) -> RealSpaceHamiltonian {
    let blk = |r: i32, v: f64| HoppingBlock::from_col_major([0, 0, r], 1, 1, &[(v, 0.0)]).unwrap();
    RealSpaceHamiltonian::new(1, vec![blk(-1, t), blk(0, onsite), blk(1, t)], unit)
}

fn scalar_chain_t1_t2(t1: f64, t2: f64) -> RealSpaceHamiltonian {
    let blk = |r: i32, v: f64| HoppingBlock::from_col_major([0, 0, r], 1, 1, &[(v, 0.0)]).unwrap();
    RealSpaceHamiltonian::new(
        1,
        vec![
            blk(-2, t2),
            blk(-1, t1),
            blk(0, 0.0),
            blk(1, t1),
            blk(2, t2),
        ],
        "t",
    )
}

/// Exact AGNR tight-binding fixture matching P2a/P2b (`tests/device_junction.rs`:
/// coordinate-based armchair ribbon along `TransportAxis::A0`, `t1 = -2.7 eV`,
/// `t_long` at `|rx| == 2` only).
fn fixture_agnr(w: usize, t_long_ev: f64) -> RealSpaceHamiltonian {
    let n_orb = 2 * w;
    let sqrt3 = 3.0_f64.sqrt();
    let t1 = -2.7 * EV_TO_HA;
    let t_long = t_long_ev * EV_TO_HA;
    let mut pos = Vec::with_capacity(n_orb);
    for l in 0..w {
        let y = (l as f64) * 0.5 * sqrt3;
        if l % 2 == 0 {
            pos.push((0.0_f64, y));
            pos.push((1.0_f64, y));
        } else {
            pos.push((1.5_f64, y));
            pos.push((2.5_f64, y));
        }
    }
    let r_lim: i32 = if t_long_ev != 0.0 { 2 } else { 1 };
    let mut blocks = Vec::new();
    for rx in -r_lim..=r_lim {
        let mut m = Mat::<C64>::zeros(n_orb, n_orb);
        let mut nonzero = rx == 0;
        if rx.abs() <= 1 {
            for (i, &(xi, yi)) in pos.iter().enumerate() {
                for (j, &(xj, yj)) in pos.iter().enumerate() {
                    let dx = (rx as f64) * 3.0 + xj - xi;
                    let dy = yj - yi;
                    let d2 = dx * dx + dy * dy;
                    if (d2 - 1.0).abs() < 1e-8 {
                        m[(i, j)] += c(t1, 0.0);
                        nonzero = true;
                    }
                }
            }
        } else if rx.abs() == 2 && t_long != 0.0 {
            for i in 0..n_orb {
                m[(i, i)] = c(t_long, 0.0);
            }
            nonzero = true;
        }
        if nonzero {
            blocks.push(HoppingBlock {
                r: [rx, 0, 0],
                degeneracy: 1,
                matrix: m,
            });
        }
    }
    RealSpaceHamiltonian::new(n_orb, blocks, "Ha")
}

// ============================================================================
// Dev Gate 1: Constant-T0 Ohmic, cancellation-free tiny-bias, extreme |x|
// ============================================================================

#[test]
fn dev1_constant_t0_ohmic_cancellation_free_and_alpha_independence() {
    let t0 = 2.0_f64;
    let biases = [0.0, 1e-12, 1e-6, 0.1, 0.5, -0.5];
    let temps = [0.0, 0.025, 0.1];
    let alphas = [0.0, 0.5, 1.0];

    let mut worst_err = 0.0_f64;
    for &kt in &temps {
        for &alpha in &alphas {
            let mut cfg = LandauerIvConfig::symmetric(0.0, kt);
            cfg.bias_split = alpha;
            for &dmu in &biases {
                let pt = landauer_iv_point(|_| Ok::<f64, &str>(t0), dmu, &cfg).unwrap();
                assert_eq!(pt.model, MODEL_TAG);
                let expected = t0 * dmu;
                let err = (pt.energy_integral - expected).abs();
                let tol = 1e-12 * expected.abs().max(1.0);
                worst_err = worst_err.max(err);
                assert!(
                    err <= tol,
                    "constant-T0 Ohmic mismatch kt={kt} alpha={alpha} dmu={dmu}: got {}, exp {expected}, err={err:.3e}",
                    pt.energy_integral
                );
                assert!(
                    (pt.dj_ddmu - t0).abs() <= 1e-12,
                    "constant-T0 dJ/ddmu mismatch kt={kt} alpha={alpha} dmu={dmu}: got {}",
                    pt.dj_ddmu
                );
                assert!(dmu * pt.energy_integral >= 0.0);
            }
        }
    }

    // Unequal temperatures T_L != T_R with constant T_0: Seebeck current == 0, J = T_0 * dmu!
    let mut cfg_neq = LandauerIvConfig::symmetric(0.0, 0.025);
    cfg_neq.kt_left = 0.025;
    cfg_neq.kt_right = 0.05;
    for &dmu in &biases {
        let pt = landauer_iv_point(|_| Ok::<f64, &str>(t0), dmu, &cfg_neq).unwrap();
        let err = (pt.energy_integral - t0 * dmu).abs();
        assert!(
            err <= 1e-12 * (t0 * dmu).abs().max(1.0),
            "constant-T0 unequal-T mismatch dmu={dmu}: err={err:.3e}"
        );
        assert!((pt.dj_ddmu - t0).abs() <= 1e-12);
    }

    // Mixed T_L = 0, T_R > 0 and T_L > 0, T_R = 0 with constant T_0.
    for (kt_l, kt_r) in [(0.0, 0.03), (0.03, 0.0)] {
        let mut cfg_mix = LandauerIvConfig::symmetric(0.0, 0.0);
        cfg_mix.kt_left = kt_l;
        cfg_mix.kt_right = kt_r;
        let pt = landauer_iv_point(|_| Ok::<f64, &str>(t0), 0.25, &cfg_mix).unwrap();
        assert!((pt.energy_integral - 0.5).abs() <= 1e-11);
        assert!((pt.dj_ddmu - t0).abs() <= 1e-11);
    }

    // Direct kernel overflow & tiny-bias cancellation checks.
    assert_eq!(fermi_diff(1000.0, 0.0, 0.01, -0.1, 0.01), 0.0);
    assert_eq!(fermi_diff(-1000.0, 0.0, 0.01, -0.1, 0.01), 0.0);
    let tiny = 1e-14_f64;
    let kt = 0.025_f64;
    let fd_exact = tiny / (4.0 * kt); // exact first-order at E = mu_L = 0
    let fd_num = fermi_diff(0.0, 0.5 * tiny, kt, -0.5 * tiny, kt);
    assert!(
        (fd_num - fd_exact).abs() / fd_exact <= 1e-12,
        "cancellation in fermi_diff at tiny dmu={tiny}: got {fd_num:.15e}, exp {fd_exact:.15e}"
    );
    assert!(neg_fermi_deriv(1000.0, 0.0, 0.01).is_finite());
    assert_eq!(fermi_dirac(0.0, 0.0, 0.0), 0.5);
    println!(
        "[P3-Dev-1] constant-T0 Ohmic + unequal-T + tiny-bias: PASS, worst_err={worst_err:.3e}"
    );
}

// ============================================================================
// Dev Gate 2: Breit-Wigner Lorentzian resonance (T=0 exact, T>0 Simpson, dI/dV, G(T))
// ============================================================================

#[test]
fn dev2_breit_wigner_lorentzian_t0_finite_t_didv_and_linear_response() {
    let e0 = 0.15_f64;
    let gamma = 0.04_f64;
    let t_bw = |e: f64| -> f64 {
        let de = e - e0;
        (gamma * gamma) / (de * de + gamma * gamma)
    };
    let biases = [0.1, 0.3, 0.6, -0.3];

    // 1. T = 0 exact arctan closed form.
    let cfg0 = LandauerIvConfig::symmetric(0.0, 0.0);
    let mut worst_t0 = 0.0_f64;
    for &dmu in &biases {
        let pt = landauer_iv_point(|e| Ok::<f64, &str>(t_bw(e)), dmu, &cfg0).unwrap();
        let exact =
            gamma * (((pt.mu_left - e0) / gamma).atan() - ((pt.mu_right - e0) / gamma).atan());
        let err = (pt.energy_integral - exact).abs();
        worst_t0 = worst_t0.max(err);
        assert!(err <= 1e-10, "BW T=0 dmu={dmu}: err={err:.3e}");
        let exact_g = 0.5 * (t_bw(pt.mu_left) + t_bw(pt.mu_right));
        assert!((pt.dj_ddmu - exact_g).abs() <= 1e-14);
        assert!(dmu * pt.energy_integral >= 0.0);
    }

    // 2. Finite temperature kT = 0.025 vs independent 4096-panel composite Simpson + central FD dI/dV.
    let kt = 0.025_f64;
    let cfg_t = LandauerIvConfig::symmetric(0.0, kt);
    let pts = landauer_iv_curve(|e| Ok::<f64, &str>(t_bw(e)), &biases, &cfg_t).unwrap();
    let mut worst_simpson = 0.0_f64;
    let mut worst_fd = 0.0_f64;
    let h = 1e-6_f64;
    for pt in &pts {
        let simpson = independent_simpson(pt.window[0], pt.window[1], 4096, |e| {
            t_bw(e) * fermi_diff(e, pt.mu_left, kt, pt.mu_right, kt)
        });
        let err = (pt.energy_integral - simpson).abs();
        worst_simpson = worst_simpson.max(err);
        assert!(err <= 1e-10, "BW T>0 dmu={}: err={err:.3e}", pt.bias);
        assert!(pt.bias * pt.energy_integral >= 0.0);

        let p_plus = landauer_iv_point(|e| Ok::<f64, &str>(t_bw(e)), pt.bias + h, &cfg_t).unwrap();
        let p_minus = landauer_iv_point(|e| Ok::<f64, &str>(t_bw(e)), pt.bias - h, &cfg_t).unwrap();
        let fd = (p_plus.energy_integral - p_minus.energy_integral) / (2.0 * h);
        let rel = (pt.dj_ddmu - fd).abs() / fd.abs().max(1e-12);
        worst_fd = worst_fd.max(rel);
        assert!(
            rel <= 1e-8,
            "BW dI/dV FD mismatch dmu={}: rel={rel:.3e}",
            pt.bias
        );
    }

    // Bias antisymmetry at alpha_V = 0.5, T_L = T_R: I(-0.3) == -I(+0.3).
    let anti = (pts[1].energy_integral + pts[3].energy_integral).abs();
    assert!(anti <= 1e-12 * pts[1].energy_integral.abs().max(1.0));

    // V -> 0 linear-response limit & alpha_V-independence of G(T).
    let g_lin = linear_response_conductance(|e| Ok::<f64, &str>(t_bw(e)), &cfg_t).unwrap();
    let tiny_v = 1e-7_f64;
    let p_tiny = landauer_iv_point(|e| Ok::<f64, &str>(t_bw(e)), tiny_v, &cfg_t).unwrap();
    let rel_lim = (p_tiny.energy_integral / tiny_v - g_lin.dj_ddmu).abs() / g_lin.dj_ddmu;
    assert!(rel_lim <= 1e-9, "BW V->0 vs G(T) rel={rel_lim:.3e}");
    for &alpha in &[0.0, 0.25, 0.5, 0.85, 1.0] {
        let mut cfg_a = cfg_t.clone();
        cfg_a.bias_split = alpha;
        let p0 = landauer_iv_point(|e| Ok::<f64, &str>(t_bw(e)), 0.0, &cfg_a).unwrap();
        assert!(
            (p0.dj_ddmu - g_lin.dj_ddmu).abs() / g_lin.dj_ddmu <= 1e-12,
            "G(T) must be independent of alpha_V={alpha}"
        );
    }
    println!(
        "[P3-Dev-2] Breit-Wigner: worst_T0={worst_t0:.3e}, worst_Simpson={worst_simpson:.3e}, worst_FD={worst_fd:.3e}, V->0_rel={rel_lim:.3e}, anti={anti:.3e}"
    );
}

// ============================================================================
// Dev Gate 3: Boxcar closed-form F(b)-F(a) & thermoelectric Seebeck (V=0, T_L != T_R)
// ============================================================================

#[test]
fn dev3_boxcar_closed_form_and_thermoelectric_seebeck() {
    let a = 0.05_f64;
    let b = 0.80_f64;
    let t_box = |e: f64| -> f64 { if e >= a && e <= b { 1.0 } else { 0.0 } };

    // 1. Finite bias at equal temperature kT = 0.03.
    let kt = 0.03_f64;
    let mut cfg = LandauerIvConfig::symmetric(0.0, kt);
    cfg.breakpoints = vec![a, b];
    let mut worst_bias = 0.0_f64;
    for &dmu in &[0.2, 0.5, -0.2] {
        let pt = landauer_iv_point(|e| Ok::<f64, &str>(t_box(e)), dmu, &cfg).unwrap();
        let exact = (exact_fermi_primitive(b, pt.mu_left, kt)
            - exact_fermi_primitive(a, pt.mu_left, kt))
            - (exact_fermi_primitive(b, pt.mu_right, kt)
                - exact_fermi_primitive(a, pt.mu_right, kt));
        let err = (pt.energy_integral - exact).abs();
        worst_bias = worst_bias.max(err);
        assert!(err <= 1e-11, "boxcar dmu={dmu}: err={err:.3e}");

        // Exact analytic dJ/ddmu = alpha*(f_L(a) - f_L(b)) + (1-alpha)*(f_R(a) - f_R(b)).
        let exact_g = 0.5 * (fermi_dirac(a, pt.mu_left, kt) - fermi_dirac(b, pt.mu_left, kt))
            + 0.5 * (fermi_dirac(a, pt.mu_right, kt) - fermi_dirac(b, pt.mu_right, kt));
        assert!(
            (pt.dj_ddmu - exact_g).abs() <= 1e-11,
            "boxcar dJ/ddmu dmu={dmu}: got {}, exp {exact_g}",
            pt.dj_ddmu
        );
    }

    // 2. Pure thermoelectric Seebeck current at V = 0, kT_L = 0.05 != kT_R = 0.01.
    let mut cfg_th = LandauerIvConfig::symmetric(0.0, 0.05);
    cfg_th.kt_left = 0.05;
    cfg_th.kt_right = 0.01;
    cfg_th.breakpoints = vec![a, b];
    let pt_th = landauer_iv_point(|e| Ok::<f64, &str>(t_box(e)), 0.0, &cfg_th).unwrap();
    let exact_th = (exact_fermi_primitive(b, 0.0, 0.05) - exact_fermi_primitive(a, 0.0, 0.05))
        - (exact_fermi_primitive(b, 0.0, 0.01) - exact_fermi_primitive(a, 0.0, 0.01));
    assert!(
        exact_th.abs() > 1e-3,
        "Seebeck test must produce nontrivial nonzero current"
    );
    let err_th = (pt_th.energy_integral - exact_th).abs();
    assert!(
        err_th <= 1e-11,
        "boxcar Seebeck V=0 T_L!=T_R mismatch: got {}, exp {exact_th}, err={err_th:.3e}",
        pt_th.energy_integral
    );
    println!(
        "[P3-Dev-3] Boxcar closed-form: worst_bias={worst_bias:.3e}, Seebeck_J={:.9} (err={err_th:.3e})",
        pt_th.energy_integral
    );
}

// ============================================================================
// Dev Gate 4: End-to-end P2b junctions (U=2 barrier, asymmetric heterojunction)
//             + P2a bulk_landauer_iv + all fail-closed guards
// ============================================================================

#[test]
fn dev4_p2b_verified_junctions_and_fail_closed_guards() {
    let mesh = TransverseMesh::gamma_only();
    let settings = SolverSettings::default();

    // 1. P2b single-site U=2 barrier inside shifted 5-site uniform t=-1 supercell.
    let lead_u = uniform_chain(0.0, -1.0, "t");
    let shift_u = -1.25;
    let mut sc_u = build_pristine_supercell(
        &lead_u,
        TransportAxis::A2,
        5,
        WrapAroundPolicy::ZeroAllInterSupercell,
        shift_u,
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    sc_u.blocks
        .iter_mut()
        .find(|b| b.r == [0, 0, 0])
        .unwrap()
        .matrix[(2, 2)] += c(2.0, 0.0);
    let spec_u = DeviceJunctionSpec {
        left_lead: &lead_u,
        right_lead: &lead_u,
        device_supercell: &sc_u,
        axis: TransportAxis::A2,
        mapping: DeviceMapping::contiguous(1, 1, 5).unwrap(),
        wrap_policy: WrapAroundPolicy::ZeroAllInterSupercell,
        left_packing: PackingPolicy::default(),
        right_packing: PackingPolicy::default(),
        left_gauge: LeadGauge::Identity,
        right_gauge: LeadGauge::Identity,
        alignment: AlignmentMode::AutoScalar {
            require_symmetric_shift: Some(1e-12),
        },
        tolerances: InterfaceTolerances::exact(),
        energy_frame: EnergyFrame::LeftLead,
    };

    // 1a. T = 0 exact analytic antiderivative for U=2: F(E) = E - (1/sqrt(2)) ln((2*sqrt(2)+E)/(2*sqrt(2)-E)).
    let exact_u2_prim = |e: f64| -> f64 {
        let r = 8.0_f64.sqrt();
        e - (1.0 / 2.0_f64.sqrt()) * ((r + e) / (r - e)).ln()
    };
    let cfg_u0 = LandauerIvConfig::symmetric(0.0, 0.0);
    let res_u0 =
        device_landauer_iv(&spec_u, &mesh, &[-1.2, 0.0, 0.6, 1.2], &cfg_u0, &settings).unwrap();
    assert_eq!(res_u0.model, MODEL_TAG);
    assert_eq!(res_u0.points[1].energy_integral, 0.0);
    for pt in &res_u0.points {
        let exact = exact_u2_prim(pt.mu_left) - exact_u2_prim(pt.mu_right);
        assert!(
            (pt.energy_integral - exact).abs() <= 1e-6,
            "U=2 T=0 dmu={}: got {}, exact {exact}",
            pt.bias,
            pt.energy_integral
        );
        assert!(pt.bias * pt.energy_integral >= 0.0);
    }
    assert!(
        (res_u0.points[0].energy_integral + res_u0.points[3].energy_integral).abs()
            <= 1e-12 * res_u0.points[3].energy_integral.abs().max(1.0)
    );

    // 1b. Finite temperature kT = 0.02 (window [-1.2, +1.2] strictly inside (-2, +2)).
    let cfg_ut = LandauerIvConfig::symmetric(0.0, 0.02);
    let res_ut =
        device_landauer_iv(&spec_u, &mesh, &[-0.8, 0.0, 0.4, 0.8], &cfg_ut, &settings).unwrap();
    let anti_u = (res_ut.points[0].energy_integral + res_ut.points[3].energy_integral).abs();
    assert!(anti_u <= 1e-12 * res_ut.points[3].energy_integral.abs().max(1.0));
    let h = 1e-5_f64;
    let res_u_fd = device_landauer_iv(
        &spec_u,
        &mesh,
        &[0.4 - h, 0.4 + h, 1e-6],
        &cfg_ut,
        &settings,
    )
    .unwrap();
    let fd_u =
        (res_u_fd.points[1].energy_integral - res_u_fd.points[0].energy_integral) / (2.0 * h);
    let rel_fd_u = (res_ut.points[2].dj_ddmu - fd_u).abs() / fd_u.abs();
    assert!(rel_fd_u <= 1e-8, "U=2 finite-T dI/dV FD rel={rel_fd_u:.3e}");
    let g_lin_u = res_ut.linear_conductance.as_ref().unwrap();
    let rel_lim_u =
        (res_u_fd.points[2].energy_integral / 1e-6 - g_lin_u.dj_ddmu).abs() / g_lin_u.dj_ddmu;
    assert!(rel_lim_u <= 1e-9, "U=2 V->0 vs G(T) rel={rel_lim_u:.3e}");

    // 2. P2b asymmetric heterojunction (H_L != H_R, Delta E_L = -0.50, Delta E_R = +0.80).
    let lead_l = uniform_chain(0.0, -1.0, "t");
    let lead_r = uniform_chain(0.35, -0.7, "t");
    let mut h_sc = Mat::<C64>::zeros(6, 6);
    h_sc[(0, 0)] = c(-0.50, 0.0);
    h_sc[(1, 1)] = c(-0.50, 0.0);
    h_sc[(2, 2)] = c(0.20, 0.0);
    h_sc[(3, 3)] = c(-0.10, 0.0);
    h_sc[(4, 4)] = c(1.15, 0.0);
    h_sc[(5, 5)] = c(1.15, 0.0);
    for (i, j, t) in [
        (0, 1, -1.0),
        (1, 2, -0.85),
        (2, 3, -0.60),
        (3, 4, -0.75),
        (4, 5, -0.70),
    ] {
        h_sc[(i, j)] = c(t, 0.0);
        h_sc[(j, i)] = c(t, 0.0);
    }
    let sc_het = RealSpaceHamiltonian::new(
        6,
        vec![HoppingBlock {
            r: [0, 0, 0],
            degeneracy: 1,
            matrix: h_sc,
        }],
        "t",
    );
    let spec_het = DeviceJunctionSpec {
        left_lead: &lead_l,
        right_lead: &lead_r,
        device_supercell: &sc_het,
        axis: TransportAxis::A2,
        mapping: DeviceMapping::contiguous(1, 1, 6).unwrap(),
        wrap_policy: WrapAroundPolicy::ZeroAllInterSupercell,
        left_packing: PackingPolicy::default(),
        right_packing: PackingPolicy::default(),
        left_gauge: LeadGauge::Identity,
        right_gauge: LeadGauge::Identity,
        alignment: AlignmentMode::default(),
        tolerances: InterfaceTolerances::exact(),
        energy_frame: EnergyFrame::DeviceSupercell,
    };
    // Common open band in device frame is (-0.25, +1.50); E_F = +0.60, kT = 0.01,
    // biases [-0.40, 0.0, 0.20, 0.40] stay inside [0.00, +1.20].
    let cfg_het = LandauerIvConfig::symmetric(0.60, 0.01);
    let res_het = device_landauer_iv(
        &spec_het,
        &mesh,
        &[-0.40, 0.0, 0.20, 0.40],
        &cfg_het,
        &settings,
    )
    .unwrap();
    let anti_het = (res_het.points[0].energy_integral + res_het.points[3].energy_integral).abs();
    assert!(anti_het <= 1e-12 * res_het.points[3].energy_integral.abs().max(1.0));
    for pt in &res_het.points {
        assert!(pt.bias * pt.energy_integral >= 0.0);
    }
    let res_het_fd = device_landauer_iv(
        &spec_het,
        &mesh,
        &[0.20 - h, 0.20 + h, 1e-6],
        &cfg_het,
        &settings,
    )
    .unwrap();
    let fd_het =
        (res_het_fd.points[1].energy_integral - res_het_fd.points[0].energy_integral) / (2.0 * h);
    let rel_fd_het = (res_het.points[2].dj_ddmu - fd_het).abs() / fd_het.abs();
    assert!(
        rel_fd_het <= 1e-8,
        "heterojunction dI/dV FD rel={rel_fd_het:.3e}"
    );
    let g_lin_het = res_het.linear_conductance.as_ref().unwrap();
    let rel_lim_het =
        (res_het_fd.points[2].energy_integral / 1e-6 - g_lin_het.dj_ddmu).abs() / g_lin_het.dj_ddmu;
    assert!(
        rel_lim_het <= 1e-9,
        "heterojunction V->0 vs G(T) rel={rel_lim_het:.3e}"
    );

    // 3. P2a bulk_landauer_iv on t1=1/2, t2=1 chain around E=0 (T(E)=2 in (-0.5, +0.5)).
    let chain = scalar_chain_t1_t2(0.5, 1.0);
    let cfg_bulk = LandauerIvConfig::symmetric(0.0, 0.005);
    let res_bulk = bulk_landauer_iv(
        &chain,
        TransportAxis::A2,
        &mesh,
        PackingPolicy::default(),
        &[0.2],
        &cfg_bulk,
        &settings,
    )
    .unwrap();
    assert_eq!(res_bulk.model, MODEL_TAG);
    assert!((res_bulk.points[0].energy_integral - 0.4).abs() <= 1e-6);

    // 4. Fail-closed guards.
    let mut bad = LandauerIvConfig::symmetric(0.0, -0.01);
    assert!(matches!(
        landauer_iv_point(|_| Ok::<f64, &str>(1.0), 0.1, &bad),
        Err(LandauerIvError::InvalidParameter {
            what: "kt_left",
            ..
        })
    ));
    bad = LandauerIvConfig::symmetric(f64::NAN, 0.01);
    assert!(matches!(
        landauer_iv_point(|_| Ok::<f64, &str>(1.0), 0.1, &bad),
        Err(LandauerIvError::InvalidParameter {
            what: "fermi_energy",
            ..
        })
    ));
    bad = LandauerIvConfig::symmetric(0.0, 0.01);
    bad.bias_split = 1.2;
    assert!(matches!(
        landauer_iv_point(|_| Ok::<f64, &str>(1.0), 0.1, &bad),
        Err(LandauerIvError::InvalidBiasSplit { .. })
    ));
    bad = LandauerIvConfig::symmetric(0.0, 0.01);
    bad.spin_degeneracy = 3;
    assert!(matches!(
        landauer_iv_point(|_| Ok::<f64, &str>(1.0), 0.1, &bad),
        Err(LandauerIvError::InvalidSpinDegeneracy { .. })
    ));
    bad = LandauerIvConfig::symmetric(0.0, 0.01);
    bad.tail_multiplier = 5.0;
    assert!(matches!(
        landauer_iv_point(|_| Ok::<f64, &str>(1.0), 0.1, &bad),
        Err(LandauerIvError::InvalidParameter {
            what: "tail_multiplier",
            ..
        })
    ));
    assert!(matches!(
        landauer_iv_point(
            |_| Ok::<f64, &str>(-1e-3),
            0.1,
            &LandauerIvConfig::symmetric(0.0, 0.01)
        ),
        Err(LandauerIvError::NegativeTransmission { .. })
    ));
    assert!(matches!(
        landauer_iv_point(
            |_| Ok::<f64, &str>(f64::NAN),
            0.1,
            &LandauerIvConfig::symmetric(0.0, 0.01)
        ),
        Err(LandauerIvError::NonFiniteTransmission { .. })
    ));
    assert!(matches!(
        landauer_iv_curve(
            |_| Ok::<f64, &str>(1.0),
            &[],
            &LandauerIvConfig::symmetric(0.0, 0.01)
        ),
        Err(LandauerIvError::EmptyBiasGrid)
    ));
    let mut tiny_budget = LandauerIvConfig::symmetric(0.0, 0.0);
    tiny_budget.max_evaluations = 64;
    tiny_budget.abs_tol = 1e-14;
    tiny_budget.rel_tol = 1e-14;
    // Asymmetric oscillatory integrand forces quadrature budget exhaustion -> fail closed.
    assert!(matches!(
        landauer_iv_point(
            |e| Ok::<f64, &str>(0.5 + 0.5 * (200.0 * e + 0.7).cos()),
            1.0,
            &tiny_budget
        ),
        Err(LandauerIvError::QuadratureNotConverged { .. })
    ));
    let mut neq_t = LandauerIvConfig::symmetric(0.0, 0.01);
    neq_t.kt_right = 0.02;
    assert!(matches!(
        linear_response_conductance(|_| Ok::<f64, &str>(1.0), &neq_t),
        Err(LandauerIvError::InvalidParameter { .. })
    ));

    println!(
        "[P3-Dev-4] P2b U=2 (FD={rel_fd_u:.3e}, V->0={rel_lim_u:.3e}) + heterojunction (FD={rel_fd_het:.3e}, V->0={rel_lim_het:.3e}) + fail-closed: PASS"
    );
}

// ============================================================================
// Frozen Holdouts (evaluated ONCE after Dev Gates 1-4 pass; §3)
// ============================================================================

#[test]
fn holdout_p3_a_multi_lorentzian_thermoelectric() {
    let t_ml = |e: f64| -> f64 {
        let d1 = e - (-0.18);
        let g1 = 0.025;
        let d2 = e - 0.27;
        let g2 = 0.035;
        0.6 * (g1 * g1) / (d1 * d1 + g1 * g1) + 0.4 * (g2 * g2) / (d2 * d2 + g2 * g2)
    };
    let mut cfg = LandauerIvConfig::symmetric(0.05, 0.04);
    cfg.kt_left = 0.04;
    cfg.kt_right = 0.015;
    cfg.bias_split = 0.35;
    let biases = [-0.40, 0.0, 0.25, 0.55];
    let pts = landauer_iv_curve(|e| Ok::<f64, &str>(t_ml(e)), &biases, &cfg).unwrap();

    let h = 1e-6_f64;
    let mut worst_simpson = 0.0_f64;
    let mut worst_fd = 0.0_f64;
    for pt in &pts {
        let simpson = independent_simpson(pt.window[0], pt.window[1], 8192, |e| {
            t_ml(e) * fermi_diff(e, pt.mu_left, cfg.kt_left, pt.mu_right, cfg.kt_right)
        });
        let err = (pt.energy_integral - simpson).abs();
        worst_simpson = worst_simpson.max(err);
        assert!(
            err <= 1e-10,
            "Holdout P3-A dmu={}: Simpson err={err:.3e}",
            pt.bias
        );

        let p_plus = landauer_iv_point(|e| Ok::<f64, &str>(t_ml(e)), pt.bias + h, &cfg).unwrap();
        let p_minus = landauer_iv_point(|e| Ok::<f64, &str>(t_ml(e)), pt.bias - h, &cfg).unwrap();
        let fd = (p_plus.energy_integral - p_minus.energy_integral) / (2.0 * h);
        let rel = (pt.dj_ddmu - fd).abs() / fd.abs().max(1e-12);
        worst_fd = worst_fd.max(rel);
        assert!(
            rel <= 1e-8,
            "Holdout P3-A dmu={}: dI/dV FD rel={rel:.3e}",
            pt.bias
        );
        println!(
            "Holdout P3-A dmu={:+.2}: J={:+.12}, dJ/ddmu={:.9}, err_simp={err:.2e}, fd_rel={rel:.2e}, evals=({},{})",
            pt.bias,
            pt.energy_integral,
            pt.dj_ddmu,
            pt.current_evaluations,
            pt.conductance_evaluations
        );
    }
    println!(
        "Holdout P3-A (multi-Lorentzian double barrier, T_L!=T_R, alpha=0.35): PASS, worst_Simpson={worst_simpson:.3e}, worst_FD={worst_fd:.3e}"
    );
}

#[test]
fn holdout_p3_b_agnr_w7_edge_impurity_iv() {
    let lead = fixture_agnr(7, -0.05);
    let shift = -0.29_f64;
    let n_pl_dim = 28; // 2 * (2 * 7)
    let mut sc = build_pristine_supercell(
        &lead,
        TransportAxis::A0,
        5,
        WrapAroundPolicy::ZeroAllInterSupercell,
        shift,
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    // Exact P2b-B substitutional edge impurity (+0.08 Ha on orbitals 56, 57 of central PL).
    let c0 = 2 * n_pl_dim;
    let h0 = &mut sc
        .blocks
        .iter_mut()
        .find(|b| b.r == [0, 0, 0])
        .unwrap()
        .matrix;
    h0[(c0, c0)] += c(0.08, 0.0);
    h0[(c0 + 1, c0 + 1)] += c(0.08, 0.0);

    let spec = DeviceJunctionSpec {
        left_lead: &lead,
        right_lead: &lead,
        device_supercell: &sc,
        axis: TransportAxis::A0,
        mapping: DeviceMapping::contiguous(n_pl_dim, n_pl_dim, 140).unwrap(),
        wrap_policy: WrapAroundPolicy::ZeroAllInterSupercell,
        left_packing: PackingPolicy::default(),
        right_packing: PackingPolicy::default(),
        left_gauge: LeadGauge::Identity,
        right_gauge: LeadGauge::Identity,
        alignment: AlignmentMode::AutoScalar {
            require_symmetric_shift: Some(1e-12),
        },
        tolerances: InterfaceTolerances::exact(),
        energy_frame: EnergyFrame::LeftLead,
    };

    let mesh = TransverseMesh::gamma_only();
    let settings = SolverSettings {
        eta: 1e-10,
        ..SolverSettings::default()
    };
    let kt_100k = 100.0 * KB_HA_PER_K;
    let cfg = LandauerIvConfig::symmetric(0.058, kt_100k);
    let biases = [-0.012, 0.0, 0.006, 0.012];
    let res = device_landauer_iv(&spec, &mesh, &biases, &cfg, &settings).unwrap();
    assert_eq!(res.model, MODEL_TAG);
    assert_eq!(res.points[1].energy_integral, 0.0);

    let anti = (res.points[0].energy_integral + res.points[3].energy_integral).abs();
    assert!(
        anti <= 1e-12 * res.points[3].energy_integral.abs().max(1.0),
        "Holdout P3-B bias antisymmetry failed: anti={anti:.3e}"
    );
    for pt in &res.points {
        assert!(pt.bias * pt.energy_integral >= 0.0);
        println!(
            "Holdout P3-B AGNR W=7 dmu={:+.4} Ha: J={:+.12} Ha, I_au={:+.9}, dJ/ddmu={:.9}, G(e2/h)={:.9}, evals=({},{})",
            pt.bias,
            pt.energy_integral,
            pt.current_au,
            pt.dj_ddmu,
            pt.conductance_e2_over_h,
            pt.current_evaluations,
            pt.conductance_evaluations
        );
    }

    // Central FD check on dI/dV at dmu = +0.006 Ha and V -> 0 linear-response limit vs G(100 K).
    let h = 1e-6_f64;
    let tiny_v = 1e-7_f64;
    let res_check = device_landauer_iv(
        &spec,
        &mesh,
        &[0.006 - h, 0.006 + h, tiny_v],
        &cfg,
        &settings,
    )
    .unwrap();
    let fd =
        (res_check.points[1].energy_integral - res_check.points[0].energy_integral) / (2.0 * h);
    let rel_fd = (res.points[2].dj_ddmu - fd).abs() / fd.abs();
    assert!(rel_fd <= 1e-8, "Holdout P3-B dI/dV FD rel={rel_fd:.3e}");
    let g_lin = res.linear_conductance.as_ref().unwrap();
    let rel_lim =
        (res_check.points[2].energy_integral / tiny_v - g_lin.dj_ddmu).abs() / g_lin.dj_ddmu;
    assert!(
        rel_lim <= 1e-8,
        "Holdout P3-B V->0 vs G(100K) rel={rel_lim:.3e}"
    );
    println!(
        "Holdout P3-B (AGNR W=7 5-PL edge impurity, 100 K, E_F=0.058 Ha): PASS, anti={anti:.3e}, FD_rel={rel_fd:.3e}, V->0_rel={rel_lim:.3e}"
    );
}
