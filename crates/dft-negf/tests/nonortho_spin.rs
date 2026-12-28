//! Stage 4A + 4B-1 Verification Suite: Non-Orthogonal Overlap `S(R) != I`
//! Generalized NEGF & Collinear Spin-Resolved Transport / TMR (issue #222,
//! `docs/research/negf-phase4ab-design.md`).
//!
//! Strict Dev-Before-Holdout Governance:
//! - Dev Gates 1–5 (`dev1_*` .. `dev5_*`) must pass 100% (along with `fmt` and
//!   `clippy -D warnings`) BEFORE evaluating `holdout_p4ab_*`.

use dft_negf::collinear_spin::{
    COLLINEAR_SPIN_MODEL_TAG, CollinearSpinError, DEFAULT_POLARIZATION_TOL, DEFAULT_TMR_TOL,
    SpinResolved, compute_tmr, mtj_landauer_tmr, mtj_nonortho_tmr, single_spin_iv_config,
    spin_device_iv, spin_two_terminal_iv, spin_two_terminal_transmission,
};
use dft_negf::device_junction::{
    AlignmentMode, DeviceJunctionSpec, DeviceMapping, EnergyFrame, InterfaceTolerances, LeadGauge,
    WrapAroundPolicy, build_pristine_supercell,
};
use dft_negf::landauer_iv::{LandauerIvConfig, device_landauer_iv, landauer_iv_curve};
use dft_negf::nonortho::{
    DEFAULT_BLOCH_CHANNEL_SAMPLES, DEFAULT_HERMITICITY_TOL, NONORTHO_MODEL_TAG, NonOrthoError,
    NonOrthoHoppingBlock, NonOrthoLead, NonOrthoRealSpaceHamiltonian, NonOrthoSolverSettings,
    NonOrthoSurfaceMethod, NonOrthoSystem, congruence_transform_system,
    lowdin_orthogonalize_system, transmission_at,
};
use dft_negf::principal_layer::{
    HoppingBlock, PackingPolicy, RealSpaceHamiltonian, TransportAxis, TransverseMesh,
};
use dft_negf::two_terminal::{self, Lead, SolverSettings, TwoTerminalSystem};
use faer::Mat;
use num_complex::Complex64 as C64;
use std::f64::consts::TAU;

fn mat1(v: f64) -> Mat<C64> {
    Mat::from_fn(1, 1, |_, _| C64::new(v, 0.0))
}

fn mat2(a00: C64, a01: C64, a10: C64, a11: C64) -> Mat<C64> {
    Mat::from_fn(2, 2, |i, j| match (i, j) {
        (0, 0) => a00,
        (0, 1) => a01,
        (1, 0) => a10,
        _ => a11,
    })
}

fn build_1d_chain_two_terminal(
    eps_left: f64,
    eps_right: f64,
    t: f64,
    barrier: &[f64],
) -> TwoTerminalSystem {
    let n = barrier.len();
    let mut device = Mat::<C64>::zeros(n, n);
    for (i, &u) in barrier.iter().enumerate() {
        device[(i, i)] = C64::new(u, 0.0);
        if i + 1 < n {
            device[(i, i + 1)] = C64::new(t, 0.0);
            device[(i + 1, i)] = C64::new(t, 0.0);
        }
    }
    let mut v_ld = Mat::<C64>::zeros(1, n);
    v_ld[(0, 0)] = C64::new(t, 0.0);
    let mut v_dr = Mat::<C64>::zeros(n, 1);
    v_dr[(n - 1, 0)] = C64::new(t, 0.0);
    TwoTerminalSystem {
        device,
        left: Lead {
            h00: mat1(eps_left),
            h01: mat1(t),
        },
        v_left_device: v_ld,
        right: Lead {
            h00: mat1(eps_right),
            h01: mat1(t),
        },
        v_device_right: v_dr,
        energy_unit: "tb".to_string(),
    }
}

// ============================================================================
// Dev Gate 1: Exact 1D non-orthogonal chain & barrier analytic oracle
// ============================================================================

#[test]
fn dev1_analytic_1d_nonortho_chain_and_barrier() {
    let eps0 = 0.2_f64;
    let t = -1.0_f64;
    let s = 0.25_f64; // |s| < 1/2 -> band [-1.2, +4.4]
    let settings = NonOrthoSolverSettings {
        eta: 1e-10,
        ..NonOrthoSolverSettings::default()
    };

    let lead = NonOrthoLead {
        h00: mat1(eps0),
        h01: mat1(t),
        s00: mat1(1.0),
        s01: mat1(s),
    };

    // (a) Pristine non-orthogonal chain (U = 0, s_D = 1)
    let pristine = NonOrthoSystem {
        device_h: mat1(eps0),
        device_s: mat1(1.0),
        left: lead.clone(),
        v_ld_h: mat1(t),
        v_ld_s: mat1(s),
        right: lead.clone(),
        v_dr_h: mat1(t),
        v_dr_s: mat1(s),
        energy_unit: "tb".to_string(),
    };

    let mut max_pristine_in_err = 0.0_f64;
    for &e in &[-0.8, 0.0, 0.5, 1.5, 2.5, 3.5] {
        let pt = transmission_at(&pristine, e, &settings).expect("pristine eval");
        assert_eq!(pt.model, NONORTHO_MODEL_TAG);
        max_pristine_in_err = max_pristine_in_err.max((pt.transmission - 1.0).abs());
        assert!(
            (pt.transmission - 1.0).abs() <= 1e-8,
            "pristine in-band E={e}: T={} err={:.3e}",
            pt.transmission,
            (pt.transmission - 1.0).abs()
        );
        assert!(
            pt.ward_relative_error <= 1e-8,
            "pristine Ward error at E={e}: {:.3e}",
            pt.ward_relative_error
        );
    }

    let mut max_pristine_out_err = 0.0_f64;
    for &e in &[-2.0, -1.5, 4.8, 5.5] {
        let pt = transmission_at(&pristine, e, &settings).expect("pristine out-of-band eval");
        max_pristine_out_err = max_pristine_out_err.max(pt.transmission.abs());
        assert!(
            pt.transmission.abs() <= 1e-8,
            "pristine out-of-band E={e}: T={:.3e}",
            pt.transmission
        );
    }

    // (b) Non-orthogonal single-site barrier (U = 0.7, s_D = 1.15)
    let u_imp = 0.7_f64;
    let s_d = 1.15_f64;
    let barrier = NonOrthoSystem {
        device_h: mat1(eps0 + u_imp),
        device_s: mat1(s_d),
        left: lead.clone(),
        v_ld_h: mat1(t),
        v_ld_s: mat1(s),
        right: lead,
        v_dr_h: mat1(t),
        v_dr_s: mat1(s),
        energy_unit: "tb".to_string(),
    };

    let interior_energies = [-0.8, -0.3, 0.2, 0.9, 1.7, 2.6, 3.5];
    let mut max_imp_err = 0.0_f64;
    let mut max_ward = 0.0_f64;
    for &e in &interior_energies {
        let pt = transmission_at(&barrier, e, &settings).expect("barrier eval");
        let cos_k = (e - eps0) / (2.0 * (t - e * s));
        assert!(
            cos_k.abs() < 1.0,
            "energy {e} must lie strictly inside band"
        );
        let sin2_k = 1.0 - cos_k * cos_k;
        let num = 4.0 * (t - e * s).powi(2) * sin2_k;
        let den = num + (u_imp + e * (1.0 - s_d)).powi(2);
        let t_exact = num / den;
        let err = (pt.transmission - t_exact).abs();
        max_imp_err = max_imp_err.max(err);
        max_ward = max_ward.max(pt.ward_relative_error);
        assert!(
            err <= 1e-9,
            "Dev 1 barrier E={e}: T={:.12} exact={:.12} err={:.3e}",
            pt.transmission,
            t_exact,
            err
        );
        assert!(
            (pt.transmission - pt.transmission_reverse).abs() <= 1e-12,
            "reciprocity error at E={e}"
        );
        assert!(pt.transmission_imag.abs() <= 1e-12, "imag T at E={e}");
        assert!(pt.ward_relative_error <= 1e-8, "Ward error at E={e}");
    }

    // Explicitly cross-check generalized decimation against generalized Bloch modes off-center.
    let dec_settings = NonOrthoSolverSettings {
        surface_method: NonOrthoSurfaceMethod::Decimation,
        ..settings
    };
    let pt_modes = transmission_at(&barrier, 1.7, &settings).expect("modes at 1.7");
    let pt_dec = transmission_at(&barrier, 1.7, &dec_settings).expect("decimation at 1.7");
    let modes_dec_diff = (pt_modes.transmission - pt_dec.transmission).abs();
    assert!(
        modes_dec_diff <= 1e-11,
        "modes vs decimation mismatch at E=1.7: {modes_dec_diff:.3e}"
    );
    assert!(pt_dec.decimation_steps_left > 0 && pt_dec.decimation_steps_right > 0);

    println!(
        "DEV1_RECEIPT: pristine_in_err={max_pristine_in_err:.3e} pristine_out_err={max_pristine_out_err:.3e} barrier_oracle_err={max_imp_err:.3e} modes_dec_diff={modes_dec_diff:.3e} max_ward={max_ward:.3e}"
    );
}

// ============================================================================
// Dev Gate 2: Gold-standard Löwdin orthogonalization & general congruence invariance
// ============================================================================

#[test]
fn dev2_lowdin_orthogonalization_and_congruence_invariance() {
    let settings = NonOrthoSolverSettings::default();
    let p1_settings = SolverSettings {
        eta: settings.eta,
        ..SolverSettings::default()
    };

    // (a) 2-orbital 3-site device (N_D = 6, n_L = n_R = 2) with full off-diagonal SPD S_D, S_L00, S_R00
    // and zero inter-block overlap so exact finite-block Löwdin reduction applies.
    let h_l00 = mat2(
        C64::new(0.1, 0.0),
        C64::new(-0.35, 0.12),
        C64::new(-0.35, -0.12),
        C64::new(-0.2, 0.0),
    );
    let h_l01 = mat2(
        C64::new(-0.9, 0.0),
        C64::new(-0.2, 0.05),
        C64::new(-0.15, -0.04),
        C64::new(-0.75, 0.0),
    );
    let s_l00 = mat2(
        C64::new(1.15, 0.0),
        C64::new(0.22, -0.08),
        C64::new(0.22, 0.08),
        C64::new(0.95, 0.0),
    );
    let s_r00 = mat2(
        C64::new(1.05, 0.0),
        C64::new(-0.18, 0.06),
        C64::new(-0.18, -0.06),
        C64::new(1.20, 0.0),
    );
    let h_r00 = mat2(
        C64::new(-0.05, 0.0),
        C64::new(-0.25, -0.1),
        C64::new(-0.25, 0.1),
        C64::new(0.15, 0.0),
    );
    let h_r01 = mat2(
        C64::new(-0.85, 0.0),
        C64::new(0.12, -0.06),
        C64::new(0.18, 0.03),
        C64::new(-0.80, 0.0),
    );

    let nd = 6;
    let mut device_h = Mat::<C64>::zeros(nd, nd);
    let mut device_s = Mat::<C64>::zeros(nd, nd);
    let site_offsets = [0.25, 0.90, -0.15];
    for (site, &off) in site_offsets.iter().enumerate() {
        let base = 2 * site;
        device_h[(base, base)] = C64::new(0.2 + off, 0.0);
        device_h[(base + 1, base + 1)] = C64::new(-0.1 + off, 0.0);
        device_h[(base, base + 1)] = C64::new(-0.3, 0.08);
        device_h[(base + 1, base)] = C64::new(-0.3, -0.08);
        device_s[(base, base)] = C64::new(1.1 + 0.05 * (site as f64), 0.0);
        device_s[(base + 1, base + 1)] = C64::new(0.98 + 0.04 * (site as f64), 0.0);
        device_s[(base, base + 1)] = C64::new(0.18, -0.05);
        device_s[(base + 1, base)] = C64::new(0.18, 0.05);
        if site + 1 < 3 {
            let next = 2 * (site + 1);
            for a in 0..2 {
                for b in 0..2 {
                    device_h[(base + a, next + b)] = h_l01[(a, b)];
                    device_h[(next + b, base + a)] = h_l01[(a, b)].conj();
                }
            }
            // Nonzero off-diagonal device overlap between neighboring device sites!
            device_s[(base, next)] = C64::new(0.08, 0.02);
            device_s[(next, base)] = C64::new(0.08, -0.02);
            device_s[(base + 1, next + 1)] = C64::new(0.06, -0.01);
            device_s[(next + 1, base + 1)] = C64::new(0.06, 0.01);
            device_s[(base, next + 1)] = C64::new(0.03, 0.01);
            device_s[(next + 1, base)] = C64::new(0.03, -0.01);
        }
    }

    let mut v_ld_h = Mat::<C64>::zeros(2, nd);
    let mut v_dr_h = Mat::<C64>::zeros(nd, 2);
    for a in 0..2 {
        for b in 0..2 {
            v_ld_h[(a, b)] = h_l01[(a, b)];
            v_dr_h[(4 + a, b)] = h_r01[(a, b)];
        }
    }

    let sys_block = NonOrthoSystem {
        device_h: device_h.clone(),
        device_s: device_s.clone(),
        left: NonOrthoLead {
            h00: h_l00.clone(),
            h01: h_l01.clone(),
            s00: s_l00.clone(),
            s01: Mat::<C64>::zeros(2, 2),
        },
        v_ld_h: v_ld_h.clone(),
        v_ld_s: Mat::<C64>::zeros(2, nd),
        right: NonOrthoLead {
            h00: h_r00.clone(),
            h01: h_r01.clone(),
            s00: s_r00.clone(),
            s01: Mat::<C64>::zeros(2, 2),
        },
        v_dr_h: v_dr_h.clone(),
        v_dr_s: Mat::<C64>::zeros(nd, 2),
        energy_unit: "tb".to_string(),
    };

    let lowdin_sys = lowdin_orthogonalize_system(&sys_block, &settings).expect("Lowdin reduction");
    let energies = [-0.9, -0.5, -0.1, 0.2, 0.5, 0.85, 1.15];
    let mut max_lowdin_diff = 0.0_f64;
    let mut max_ward_a = 0.0_f64;
    for &e in &energies {
        let pt_no = transmission_at(&sys_block, e, &settings).expect("nonortho eval");
        let pt_p1 = two_terminal::transmission_at(&lowdin_sys, e, &p1_settings)
            .expect("Lowdin Phase 1 eval");
        let diff = (pt_no.transmission - pt_p1.transmission).abs();
        max_lowdin_diff = max_lowdin_diff.max(diff);
        max_ward_a = max_ward_a.max(pt_no.ward_relative_error);
        assert!(
            diff <= 1e-10,
            "Dev 2a Lowdin mismatch at E={e}: T_no={:.12} T_lowdin={:.12} diff={diff:.3e}",
            pt_no.transmission,
            pt_p1.transmission
        );
        assert!(pt_no.ward_relative_error <= 1e-8);
    }

    // (b) General non-orthogonal system WITH nonzero S_01, S_LD, S_DR != 0 under non-unitary
    // invertible congruences P_L, P_D, P_R.
    let s_l01 = mat2(
        C64::new(0.11, 0.0),
        C64::new(0.03, -0.02),
        C64::new(0.02, 0.01),
        C64::new(0.09, 0.0),
    );
    let s_r01 = mat2(
        C64::new(0.09, 0.0),
        C64::new(-0.02, 0.015),
        C64::new(-0.03, -0.01),
        C64::new(0.10, 0.0),
    );
    let mut v_ld_s = Mat::<C64>::zeros(2, nd);
    let mut v_dr_s = Mat::<C64>::zeros(nd, 2);
    for a in 0..2 {
        for b in 0..2 {
            v_ld_s[(a, b)] = s_l01[(a, b)];
            v_dr_s[(4 + a, b)] = s_r01[(a, b)];
        }
    }
    let sys_full = NonOrthoSystem {
        device_h,
        device_s,
        left: NonOrthoLead {
            h00: h_l00,
            h01: h_l01,
            s00: s_l00,
            s01: s_l01,
        },
        v_ld_h,
        v_ld_s,
        right: NonOrthoLead {
            h00: h_r00,
            h01: h_r01,
            s00: s_r00,
            s01: s_r01,
        },
        v_dr_h,
        v_dr_s,
        energy_unit: "tb".to_string(),
    };

    // Confirm finite-block Lowdin fails closed when inter-block overlap is nonzero.
    let err_lowdin = lowdin_orthogonalize_system(&sys_full, &settings);
    assert!(
        matches!(err_lowdin, Err(NonOrthoError::UnsupportedOperation { .. })),
        "expected UnsupportedOperation when s01 != 0, got {err_lowdin:?}"
    );

    // Non-unitary invertible basis transforms P_L, P_D, P_R (complex, skewed, non-orthogonal).
    let p_l = mat2(
        C64::new(1.3, 0.2),
        C64::new(-0.45, 0.3),
        C64::new(0.25, -0.15),
        C64::new(0.85, -0.1),
    );
    let p_r = mat2(
        C64::new(0.9, -0.25),
        C64::new(0.35, 0.15),
        C64::new(-0.2, 0.4),
        C64::new(1.4, 0.1),
    );
    let mut p_d = Mat::<C64>::identity(nd, nd);
    for i in 0..nd {
        p_d[(i, i)] = C64::new(
            1.0 + 0.12 * (i as f64),
            if i % 2 == 0 { 0.1 } else { -0.15 },
        );
        if i + 1 < nd {
            p_d[(i, i + 1)] = C64::new(0.22, -0.09);
            p_d[(i + 1, i)] = C64::new(-0.14, 0.11);
        }
    }
    let sys_cong =
        congruence_transform_system(&sys_full, &p_l, &p_d, &p_r).expect("congruence transform");

    let mut max_cong_diff = 0.0_f64;
    let mut max_ward_b = 0.0_f64;
    for &e in &energies {
        let pt_orig = transmission_at(&sys_full, e, &settings).expect("orig full eval");
        let pt_cong = transmission_at(&sys_cong, e, &settings).expect("congruence eval");
        let diff = (pt_orig.transmission - pt_cong.transmission).abs();
        max_cong_diff = max_cong_diff.max(diff);
        max_ward_b = max_ward_b
            .max(pt_orig.ward_relative_error)
            .max(pt_cong.ward_relative_error);
        assert!(
            diff <= 1e-10,
            "Dev 2b congruence mismatch at E={e}: T_orig={:.12} T_cong={:.12} diff={diff:.3e}",
            pt_orig.transmission,
            pt_cong.transmission
        );
        assert!(pt_orig.ward_relative_error <= 1e-8);
        assert!(pt_cong.ward_relative_error <= 1e-8);
    }

    println!(
        "DEV2_RECEIPT: lowdin_max_diff={max_lowdin_diff:.3e} cong_max_diff={max_cong_diff:.3e} ward_a={max_ward_a:.3e} ward_b={max_ward_b:.3e}"
    );
}

// ============================================================================
// Dev Gate 3: Real-space (H(R), S(R)) packing, folded bands, and SPD controls
// ============================================================================

#[test]
fn dev3_real_space_nonortho_packing_folded_bands_and_spd_controls() {
    let settings = NonOrthoSolverSettings {
        eta: 1e-10,
        ..NonOrthoSolverSettings::default()
    };

    // 2-orbital 1D chain with |R_t| <= 2 (n_PL = 2) and nontrivial g(+-2) = 2.
    let h0 = mat2(
        C64::new(0.3, 0.0),
        C64::new(-0.2, 0.05),
        C64::new(-0.2, -0.05),
        C64::new(-0.1, 0.0),
    );
    let s0 = mat2(
        C64::new(1.05, 0.0),
        C64::new(0.10, -0.03),
        C64::new(0.10, 0.03),
        C64::new(1.00, 0.0),
    );
    let h1 = mat2(
        C64::new(-0.85, 0.0),
        C64::new(-0.15, 0.04),
        C64::new(-0.10, -0.02),
        C64::new(-0.70, 0.0),
    );
    let s1 = mat2(
        C64::new(0.12, 0.0),
        C64::new(0.03, -0.01),
        C64::new(0.02, 0.01),
        C64::new(0.10, 0.0),
    );
    // Stored BEFORE dividing by g(R) = 2 so single 1/g(R) application is tested directly.
    let h2_raw = mat2(
        C64::new(-0.40, 0.0),
        C64::new(0.08, -0.02),
        C64::new(0.06, 0.02),
        C64::new(-0.30, 0.0),
    );
    let s2_raw = mat2(
        C64::new(0.06, 0.0),
        C64::new(0.01, 0.0),
        C64::new(0.01, 0.0),
        C64::new(0.05, 0.0),
    );

    let adj = |m: &Mat<C64>| Mat::from_fn(m.ncols(), m.nrows(), |i, j| m[(j, i)].conj());
    let blocks = vec![
        NonOrthoHoppingBlock {
            r: [0, 0, 0],
            degeneracy: 1,
            h: h0.clone(),
            s: s0.clone(),
        },
        NonOrthoHoppingBlock {
            r: [1, 0, 0],
            degeneracy: 1,
            h: h1.clone(),
            s: s1.clone(),
        },
        NonOrthoHoppingBlock {
            r: [-1, 0, 0],
            degeneracy: 1,
            h: adj(&h1),
            s: adj(&s1),
        },
        NonOrthoHoppingBlock {
            r: [2, 0, 0],
            degeneracy: 2,
            h: h2_raw.clone(),
            s: s2_raw.clone(),
        },
        NonOrthoHoppingBlock {
            r: [-2, 0, 0],
            degeneracy: 2,
            h: adj(&h2_raw),
            s: adj(&s2_raw),
        },
    ];
    let hr = NonOrthoRealSpaceHamiltonian::new(2, blocks, "tb", DEFAULT_HERMITICITY_TOL)
        .expect("valid real-space nonortho pair");
    let pl = hr
        .build_principal_layer(TransportAxis::A0, [0.0, 0.0], &settings)
        .expect("principal layer build");
    assert_eq!(pl.n_pl, 2);

    // Folded generalized band gate: (H_PL(2 k_t), S_PL(2 k_t)) vs direct (H(R), S(R)) at k_t, k_t + 0.5.
    let mut max_band_err = 0.0_f64;
    for &kt in &[0.0, 0.07, 0.19, 0.31, 0.44] {
        let mut direct = hr
            .bloch_eigenvalues([kt, 0.0, 0.0], settings.overlap_spd_tol)
            .expect("direct k_t");
        direct.extend(
            hr.bloch_eigenvalues([kt + 0.5, 0.0, 0.0], settings.overlap_spd_tol)
                .expect("direct k_t+0.5"),
        );
        direct.sort_by(|a, b| a.total_cmp(b));

        let folded = pl
            .lead
            .bloch_eigenvalues(TAU * (pl.n_pl as f64) * kt, &settings)
            .expect("folded eigenvalues");
        assert_eq!(direct.len(), folded.len());
        for (a, b) in direct.iter().zip(folded.iter()) {
            max_band_err = max_band_err.max((a - b).abs());
        }
    }
    assert!(
        max_band_err <= 1e-10,
        "Dev 3 folded band mismatch = {max_band_err:.3e}"
    );

    // Bulk transmission matches exact integer generalized Bloch channel count.
    let bulk_sys = pl.pristine_bulk_system();
    let test_energies = [-1.4, -0.8, -0.2, 0.4, 1.1, 2.0];
    let mut max_bulk_err = 0.0_f64;
    for &e in &test_energies {
        let pt = transmission_at(&bulk_sys, e, &settings).expect("bulk T(E)");
        let n_ch = hr
            .count_generalized_bloch_channels(
                TransportAxis::A0,
                [0.0, 0.0],
                e,
                DEFAULT_BLOCH_CHANNEL_SAMPLES,
                settings.overlap_spd_tol,
            )
            .expect("Bloch channels");
        let err = (pt.transmission - (n_ch as f64)).abs();
        max_bulk_err = max_bulk_err.max(err);
        assert!(
            err <= 1e-8,
            "Dev 3 bulk E={e}: T={:.10} n_ch={n_ch} err={err:.3e}",
            pt.transmission
        );
    }

    // Negative control 1: non-SPD Bloch overlap S(k) with |s| = 0.6 > 0.5.
    let bad_spd_lead = NonOrthoLead {
        h00: mat1(0.0),
        h01: mat1(-1.0),
        s00: mat1(1.0),
        s01: mat1(0.6),
    };
    let err_spd = bad_spd_lead.validate(&settings, "bad_spd_lead");
    assert!(
        matches!(
            err_spd,
            Err(NonOrthoError::OverlapNotPositiveDefinite { .. })
        ),
        "expected OverlapNotPositiveDefinite for s=0.6, got {err_spd:?}"
    );

    // Negative control 2: non-Hermitian S(R).
    let bad_herm = NonOrthoRealSpaceHamiltonian::new(
        1,
        vec![
            NonOrthoHoppingBlock {
                r: [0, 0, 0],
                degeneracy: 1,
                h: mat1(0.0),
                s: mat1(1.0),
            },
            NonOrthoHoppingBlock {
                r: [1, 0, 0],
                degeneracy: 1,
                h: mat1(-1.0),
                s: mat1(0.2),
            },
            NonOrthoHoppingBlock {
                r: [-1, 0, 0],
                degeneracy: 1,
                h: mat1(-1.0),
                s: mat1(0.25), // breaks S(-R) = S(R)^H
            },
        ],
        "tb",
        DEFAULT_HERMITICITY_TOL,
    );
    assert!(
        matches!(
            bad_herm,
            Err(NonOrthoError::NotHermitian { what: "S(R)", .. })
        ),
        "expected NotHermitian S(R), got {bad_herm:?}"
    );

    // Negative control 3: asymmetric degeneracy g(R) != g(-R).
    let bad_deg = NonOrthoRealSpaceHamiltonian::new(
        1,
        vec![
            NonOrthoHoppingBlock {
                r: [0, 0, 0],
                degeneracy: 1,
                h: mat1(0.0),
                s: mat1(1.0),
            },
            NonOrthoHoppingBlock {
                r: [1, 0, 0],
                degeneracy: 2,
                h: mat1(-1.0),
                s: mat1(0.1),
            },
            NonOrthoHoppingBlock {
                r: [-1, 0, 0],
                degeneracy: 1,
                h: mat1(-1.0),
                s: mat1(0.1),
            },
        ],
        "tb",
        DEFAULT_HERMITICITY_TOL,
    );
    assert!(
        matches!(bad_deg, Err(NonOrthoError::DegeneracyMismatch { .. })),
        "expected DegeneracyMismatch, got {bad_deg:?}"
    );

    println!(
        "DEV3_RECEIPT: folded_band_max_err={max_band_err:.3e} bulk_t_max_err={max_bulk_err:.3e} min_bloch_s_eig={:.6} neg_controls=3/3_Err",
        pl.min_bloch_overlap_eig
    );
}

// ============================================================================
// Dev Gate 4: Collinear spin non-magnetic reduction & fail-closed guards
// ============================================================================

#[test]
fn dev4_collinear_spin_nonmagnetic_reduction_and_fail_closed_guards() {
    let solver_settings = SolverSettings::default();
    let kt = 0.03_f64;
    let biases = [-0.4, 0.0, 0.4];

    // Build a 1D bulk lead and a 5-site supercell (2L + 1 barrier + 2R) for P2b/P3 verification.
    let bulk_hr = RealSpaceHamiltonian::new(
        1,
        vec![
            HoppingBlock {
                r: [0, 0, 0],
                degeneracy: 1,
                matrix: mat1(0.0),
            },
            HoppingBlock {
                r: [1, 0, 0],
                degeneracy: 1,
                matrix: mat1(-1.0),
            },
            HoppingBlock {
                r: [-1, 0, 0],
                degeneracy: 1,
                matrix: mat1(-1.0),
            },
        ],
        "tb",
    );
    let mut dev_sc = build_pristine_supercell(
        &bulk_hr,
        TransportAxis::A0,
        5,
        WrapAroundPolicy::ZeroAllInterSupercell,
        0.0,
        DEFAULT_HERMITICITY_TOL,
    )
    .expect("5-site supercell");
    // Place barrier U = 1.2 on central site (index 2).
    for blk in &mut dev_sc.blocks {
        if blk.r == [0, 0, 0] {
            blk.matrix[(2, 2)] += C64::new(1.2, 0.0);
        }
    }
    let mapping = DeviceMapping::contiguous(1, 1, 5).expect("mapping");
    let spec = DeviceJunctionSpec {
        left_lead: &bulk_hr,
        right_lead: &bulk_hr,
        device_supercell: &dev_sc,
        axis: TransportAxis::A0,
        mapping,
        left_packing: PackingPolicy::default(),
        right_packing: PackingPolicy::default(),
        left_gauge: LeadGauge::Identity,
        right_gauge: LeadGauge::Identity,
        alignment: AlignmentMode::default(),
        wrap_policy: WrapAroundPolicy::ZeroAllInterSupercell,
        energy_frame: EnergyFrame::DeviceSupercell,
        tolerances: InterfaceTolerances::exact(),
    };
    let k_mesh = TransverseMesh::gamma_only();

    let mut cfg_gs2 = LandauerIvConfig::symmetric(0.0, kt);
    cfg_gs2.breakpoints = vec![-2.0, 2.0];
    let mut cfg_gs1 = single_spin_iv_config(0.0, kt);
    cfg_gs1.breakpoints = vec![-2.0, 2.0];

    let ref_p3 = device_landauer_iv(&spec, &k_mesh, &biases, &cfg_gs2, &solver_settings)
        .expect("P3 g_s=2 reference");
    let spin_p2b = spin_device_iv(
        &spec,
        &spec,
        &k_mesh,
        &biases,
        &cfg_gs1,
        &solver_settings,
        DEFAULT_POLARIZATION_TOL,
    )
    .expect("collinear spin P2b non-magnetic");
    assert_eq!(spin_p2b.model, COLLINEAR_SPIN_MODEL_TAG);

    let mut max_i_err = 0.0_f64;
    let mut max_g_err = 0.0_f64;
    let mut max_pol = 0.0_f64;
    for (r, s) in ref_p3.points.iter().zip(spin_p2b.points.iter()) {
        let i_err = (s.current_total_e_over_h - r.current_e_over_h).abs();
        let g_err = (s.conductance_total_e2_over_h - r.conductance_e2_over_h).abs();
        max_i_err = max_i_err.max(i_err);
        max_g_err = max_g_err.max(g_err);
        assert!(i_err <= 1e-13, "I reduction err = {i_err:.3e}");
        assert!(g_err <= 1e-13, "G reduction err = {g_err:.3e}");
        if let Some(pi) = s.current_polarization {
            max_pol = max_pol.max(pi.abs());
            assert!(pi.abs() <= 1e-13, "P_I = {pi:.3e}");
        }
        if let Some(pg) = s.conductance_polarization {
            max_pol = max_pol.max(pg.abs());
            assert!(pg.abs() <= 1e-13, "P_G = {pg:.3e}");
        }
    }

    // Also verify transmission T_tot = 2 T_up, P_T = 0, and non-magnetic MTJ TMR = 0.
    let sys_nm = build_1d_chain_two_terminal(0.0, 0.0, -1.0, &[0.0, 0.0, 1.2, 0.0, 0.0]);
    let paired_nm = SpinResolved::non_magnetic(sys_nm.clone());
    let t_pts = spin_two_terminal_transmission(
        &paired_nm,
        &[-0.5, 0.0, 0.5],
        &solver_settings,
        DEFAULT_POLARIZATION_TOL,
    )
    .expect("non-magnetic T");
    let mut max_t_err = 0.0_f64;
    for pt in &t_pts {
        max_t_err = max_t_err.max((pt.t_total - 2.0 * pt.t_up).abs());
        assert!((pt.t_total - 2.0 * pt.t_up).abs() <= 1e-13);
        let p_t = pt.polarization.expect("nonzero T");
        max_pol = max_pol.max(p_t.abs());
        assert!(p_t.abs() <= 1e-13);
    }

    let mtj_nm = mtj_landauer_tmr(
        &paired_nm,
        &paired_nm,
        &biases,
        &cfg_gs1,
        &solver_settings,
        DEFAULT_POLARIZATION_TOL,
        DEFAULT_TMR_TOL,
    )
    .expect("non-magnetic MTJ");
    let mut max_tmr = 0.0_f64;
    for pt in &mtj_nm.points {
        if let Some(tmr) = pt.current_tmr {
            max_tmr = max_tmr.max(tmr.optimistic.abs()).max(tmr.pessimistic.abs());
            assert!(tmr.optimistic.abs() <= 1e-13);
            assert!(tmr.pessimistic.abs() <= 1e-13);
        }
    }
    let lin_tmr = mtj_nm
        .linear_conductance_tmr
        .expect("linear conductance TMR");
    max_tmr = max_tmr
        .max(lin_tmr.optimistic.abs())
        .max(lin_tmr.pessimistic.abs());
    assert!(lin_tmr.optimistic.abs() <= 1e-13);
    assert!(lin_tmr.pessimistic.abs() <= 1e-13);

    // Cross-check standalone landauer_iv_curve g_s = 2 matches spin_two_terminal_iv.
    let ref_tt = landauer_iv_curve(
        |e| two_terminal::transmission_at(&sys_nm, e, &solver_settings).map(|p| p.transmission),
        &biases,
        &cfg_gs2,
    )
    .expect("two_terminal g_s=2");
    for (r, s) in ref_tt.iter().zip(mtj_nm.parallel.points.iter()) {
        assert!((r.current_e_over_h - s.current_total_e_over_h).abs() <= 1e-13);
    }

    // Fail-closed guard 1: passing spin_degeneracy = 2 to spin-resolved API.
    let err_gs = spin_two_terminal_iv(
        &paired_nm,
        &biases,
        &cfg_gs2,
        &solver_settings,
        DEFAULT_POLARIZATION_TOL,
    );
    assert!(
        matches!(
            err_gs,
            Err(CollinearSpinError::InvalidSpinDegeneracy { found: 2 })
        ),
        "expected InvalidSpinDegeneracy(2), got {err_gs:?}"
    );
    let err_gs_dev = spin_device_iv(
        &spec,
        &spec,
        &k_mesh,
        &biases,
        &cfg_gs2,
        &solver_settings,
        DEFAULT_POLARIZATION_TOL,
    );
    assert!(
        matches!(
            err_gs_dev,
            Err(CollinearSpinError::InvalidSpinDegeneracy { found: 2 })
        ),
        "expected InvalidSpinDegeneracy(2) on device iv, got {err_gs_dev:?}"
    );

    // Fail-closed guard 2: zero denominators in compute_tmr.
    let err_tmr_opt = compute_tmr(1.0, 0.0, DEFAULT_TMR_TOL);
    assert!(
        matches!(err_tmr_opt, Err(CollinearSpinError::ZeroDenominator { .. })),
        "expected ZeroDenominator for AP=0, got {err_tmr_opt:?}"
    );
    let err_tmr_pess = compute_tmr(1.0, -1.0, DEFAULT_TMR_TOL);
    assert!(
        matches!(
            err_tmr_pess,
            Err(CollinearSpinError::ZeroDenominator { .. })
        ),
        "expected ZeroDenominator for P+AP=0, got {err_tmr_pess:?}"
    );

    println!(
        "DEV4_RECEIPT: i_err={max_i_err:.3e} g_err={max_g_err:.3e} t_err={max_t_err:.3e} max_pol={max_pol:.3e} max_tmr={max_tmr:.3e} guards=4/4_Err"
    );
}

// ============================================================================
// Dev Gate 5: Stoner-split ferromagnetic MTJ (P vs AP) & half-metal bulk check
// ============================================================================

#[test]
fn dev5_stoner_split_ferromagnetic_mtj_p_vs_ap() {
    let solver_settings = SolverSettings::default();
    let eps_up = -0.7_f64;
    let eps_dn = 0.7_f64;
    let t = -1.0_f64;
    let barrier = [2.0, 2.0, 2.0];

    let parallel = SpinResolved::new(
        build_1d_chain_two_terminal(eps_up, eps_up, t, &barrier),
        build_1d_chain_two_terminal(eps_dn, eps_dn, t, &barrier),
    );
    let antiparallel = SpinResolved::new(
        build_1d_chain_two_terminal(eps_up, eps_dn, t, &barrier),
        build_1d_chain_two_terminal(eps_dn, eps_up, t, &barrier),
    );

    let biases = [-0.3, 0.0, 0.3];
    let mut cfg = single_spin_iv_config(0.0, 0.03);
    cfg.breakpoints = vec![-2.7, -1.3, 1.3, 2.7];

    let mtj = mtj_landauer_tmr(
        &parallel,
        &antiparallel,
        &biases,
        &cfg,
        &solver_settings,
        DEFAULT_POLARIZATION_TOL,
        DEFAULT_TMR_TOL,
    )
    .expect("Dev 5 Stoner MTJ");
    assert_eq!(mtj.model, COLLINEAR_SPIN_MODEL_TAG);

    // Exact antisymmetry I_X(-V) = -I_X(V) for both P and AP.
    let anti_p = (mtj.points[0].i_parallel + mtj.points[2].i_parallel).abs();
    let anti_ap = (mtj.points[0].i_antiparallel + mtj.points[2].i_antiparallel).abs();
    assert!(anti_p <= 1e-12, "P antisymmetry err = {anti_p:.3e}");
    assert!(anti_ap <= 1e-12, "AP antisymmetry err = {anti_ap:.3e}");

    // Positive TMR & exact Jullière identity TMR_pess = TMR_opt / (2 + TMR_opt).
    let mut max_id_err = 0.0_f64;
    for pt in &mtj.points {
        if pt.bias == 0.0 {
            assert!(pt.current_tmr.is_none(), "V=0 current TMR must be None");
        } else {
            let tmr = pt.current_tmr.expect("finite-bias current TMR");
            assert!(
                tmr.optimistic > 0.0,
                "expected positive TMR_opt at V={}",
                pt.bias
            );
            let rhs = tmr.optimistic / (2.0 + tmr.optimistic);
            let id_err = (tmr.pessimistic - rhs).abs();
            max_id_err = max_id_err.max(id_err);
            assert!(id_err <= 1e-13, "TMR identity err = {id_err:.3e}");
        }
    }
    let lin_tmr = mtj
        .linear_conductance_tmr
        .expect("zero-bias conductance TMR");
    assert!(lin_tmr.optimistic > 0.0, "expected positive linear TMR_opt");
    let lin_id_err = (lin_tmr.pessimistic - lin_tmr.optimistic / (2.0 + lin_tmr.optimistic)).abs();
    max_id_err = max_id_err.max(lin_id_err);
    assert!(lin_id_err <= 1e-13);

    // Polarization bounds |P_I| <= 1, |P_T| <= 1.
    for pt in &mtj.parallel.points {
        if let Some(pi) = pt.current_polarization {
            assert!(pi.abs() <= 1.0 + 1e-12, "|P_I| > 1: {pi}");
        }
    }
    let t_mtj = spin_two_terminal_transmission(
        &parallel,
        &[-0.3, 0.0, 0.3],
        &solver_settings,
        DEFAULT_POLARIZATION_TOL,
    )
    .expect("Dev 5 transmission");
    for pt in &t_mtj {
        if let Some(p_t) = pt.polarization {
            assert!(p_t.abs() <= 1.0 + 1e-12, "|P_T| > 1: {p_t}");
        }
    }

    // Exact half-metal channel-count check in the band-gap energy windows of the bulk lead:
    // spin-up band [-2.7, +1.3], spin-down band [-1.3, +2.7].
    let bulk_fm = SpinResolved::new(
        build_1d_chain_two_terminal(eps_up, eps_up, t, &[eps_up]),
        build_1d_chain_two_terminal(eps_dn, eps_dn, t, &[eps_dn]),
    );
    let hm_pts = spin_two_terminal_transmission(
        &bulk_fm,
        &[-2.0, 0.0, 2.0],
        &solver_settings,
        DEFAULT_POLARIZATION_TOL,
    )
    .expect("half-metal bulk check");
    // E = -2.0: T_up = 1, T_down = 0 -> P_T = +1
    assert!((hm_pts[0].t_up - 1.0).abs() <= 1e-8);
    assert!(hm_pts[0].t_down.abs() <= 1e-8);
    assert!((hm_pts[0].polarization.unwrap() - 1.0).abs() <= 1e-8);
    // E = 0.0: T_up = 1, T_down = 1 -> P_T = 0
    assert!((hm_pts[1].t_up - 1.0).abs() <= 1e-8);
    assert!((hm_pts[1].t_down - 1.0).abs() <= 1e-8);
    assert!(hm_pts[1].polarization.unwrap().abs() <= 1e-8);
    // E = +2.0: T_up = 0, T_down = 1 -> P_T = -1
    assert!(hm_pts[2].t_up.abs() <= 1e-8);
    assert!((hm_pts[2].t_down - 1.0).abs() <= 1e-8);
    assert!((hm_pts[2].polarization.unwrap() + 1.0).abs() <= 1e-8);

    let tmr_pos = mtj.points[2].current_tmr.unwrap();
    println!(
        "DEV5_RECEIPT: tmr_opt(V=0.3)={:.6} tmr_pess(V=0.3)={:.6} lin_tmr_opt={:.6} anti_p={anti_p:.3e} anti_ap={anti_ap:.3e} id_err={max_id_err:.3e}",
        tmr_pos.optimistic, tmr_pos.pessimistic, lin_tmr.optimistic
    );
}

// ============================================================================
// Frozen Holdout P4AB-A: 2D transverse-folded non-orthogonal lattice (4x4 k_perp)
// ============================================================================

#[test]
fn holdout_p4ab_a_2d_transverse_nonortho_lattice_4x4() {
    let settings = NonOrthoSolverSettings::default();
    let adj = |m: &Mat<C64>| Mat::from_fn(m.ncols(), m.nrows(), |i, j| m[(j, i)].conj());

    // 2-orbital 3D lattice (transport along a0, 2D transverse k_perp on a1 x a2)
    // with nonzero on-site off-diagonal S00 != I, nearest-neighbor S_x, S_y, S_z != 0,
    // and next-nearest-neighbor R_0 = +-2 (n_PL = 2) strictly SPD at all k.
    let h000 = mat2(
        C64::new(0.25, 0.0),
        C64::new(-0.18, 0.06),
        C64::new(-0.18, -0.06),
        C64::new(-0.20, 0.0),
    );
    let s000 = mat2(
        C64::new(1.05, 0.0),
        C64::new(0.11, -0.03),
        C64::new(0.11, 0.03),
        C64::new(1.00, 0.0),
    );
    let hx = mat2(
        C64::new(-0.90, 0.0),
        C64::new(-0.12, 0.03),
        C64::new(-0.09, -0.02),
        C64::new(-0.75, 0.0),
    );
    let sx = mat2(
        C64::new(0.08, 0.0),
        C64::new(0.015, -0.005),
        C64::new(0.012, 0.004),
        C64::new(0.06, 0.0),
    );
    let h2x = mat2(
        C64::new(-0.14, 0.0),
        C64::new(0.03, -0.01),
        C64::new(0.02, 0.01),
        C64::new(-0.10, 0.0),
    );
    let s2x = mat2(
        C64::new(0.02, 0.0),
        C64::new(0.005, 0.0),
        C64::new(0.005, 0.0),
        C64::new(0.015, 0.0),
    );
    let hy = mat2(
        C64::new(-0.35, 0.0),
        C64::new(0.05, -0.02),
        C64::new(0.04, 0.02),
        C64::new(-0.28, 0.0),
    );
    let sy = mat2(
        C64::new(0.05, 0.0),
        C64::new(-0.01, 0.005),
        C64::new(-0.008, -0.004),
        C64::new(0.04, 0.0),
    );
    let hz = mat2(
        C64::new(-0.22, 0.0),
        C64::new(-0.04, 0.01),
        C64::new(-0.03, -0.01),
        C64::new(-0.18, 0.0),
    );
    let sz = mat2(
        C64::new(0.035, 0.0),
        C64::new(0.006, -0.002),
        C64::new(0.005, 0.002),
        C64::new(0.03, 0.0),
    );

    let blocks = vec![
        NonOrthoHoppingBlock {
            r: [0, 0, 0],
            degeneracy: 1,
            h: h000,
            s: s000,
        },
        NonOrthoHoppingBlock {
            r: [1, 0, 0],
            degeneracy: 1,
            h: hx.clone(),
            s: sx.clone(),
        },
        NonOrthoHoppingBlock {
            r: [-1, 0, 0],
            degeneracy: 1,
            h: adj(&hx),
            s: adj(&sx),
        },
        NonOrthoHoppingBlock {
            r: [2, 0, 0],
            degeneracy: 2,
            h: h2x.clone(),
            s: s2x.clone(),
        },
        NonOrthoHoppingBlock {
            r: [-2, 0, 0],
            degeneracy: 2,
            h: adj(&h2x),
            s: adj(&s2x),
        },
        NonOrthoHoppingBlock {
            r: [0, 1, 0],
            degeneracy: 1,
            h: hy.clone(),
            s: sy.clone(),
        },
        NonOrthoHoppingBlock {
            r: [0, -1, 0],
            degeneracy: 1,
            h: adj(&hy),
            s: adj(&sy),
        },
        NonOrthoHoppingBlock {
            r: [0, 0, 1],
            degeneracy: 1,
            h: hz.clone(),
            s: sz.clone(),
        },
        NonOrthoHoppingBlock {
            r: [0, 0, -1],
            degeneracy: 1,
            h: adj(&hz),
            s: adj(&sz),
        },
    ];
    let hr = NonOrthoRealSpaceHamiltonian::new(2, blocks, "tb", DEFAULT_HERMITICITY_TOL)
        .expect("holdout P4AB-A lattice");
    let k_mesh = TransverseMesh::uniform([4, 4], [0.125, 0.125]).expect("4x4 k_perp mesh");
    assert_eq!(k_mesh.len(), 16);

    // 1. Folded generalized bands vs direct Fourier (H(R), S(R)) & Lowdin Bloch diagonalization
    // across all 16 k_perp points.
    let mut max_folded_err = 0.0_f64;
    let mut max_lowdin_bloch_err = 0.0_f64;
    for &(k_perp, _) in &k_mesh.points {
        let pl = hr
            .build_principal_layer(TransportAxis::A0, k_perp, &settings)
            .expect("PL at k_perp");
        assert_eq!(pl.n_pl, 2);
        for &kt in &[0.03, 0.21, 0.37] {
            let mut direct = hr
                .bloch_eigenvalues([kt, k_perp[0], k_perp[1]], settings.overlap_spd_tol)
                .expect("direct Bloch");
            direct.extend(
                hr.bloch_eigenvalues([kt + 0.5, k_perp[0], k_perp[1]], settings.overlap_spd_tol)
                    .expect("direct Bloch + 0.5"),
            );
            direct.sort_by(|a, b| a.total_cmp(b));

            let folded = pl
                .lead
                .bloch_eigenvalues(TAU * (pl.n_pl as f64) * kt, &settings)
                .expect("folded Bloch");
            for (a, b) in direct.iter().zip(folded.iter()) {
                max_folded_err = max_folded_err.max((a - b).abs());
            }

            // Independent Lowdin check directly on (H(k), S(k)) vs folded lead (H_PL, S_PL).
            let (h_k, s_k) = hr
                .bloch_pair([kt, k_perp[0], k_perp[1]])
                .expect("bloch pair");
            let s_inv_sqrt = dft_negf::nonortho::hermitian_inv_sqrt(
                &s_k,
                settings.overlap_spd_tol,
                DEFAULT_HERMITICITY_TOL,
                "S(k)",
            )
            .expect("S(k)^{-1/2}");
            let h_tilde = &s_inv_sqrt * &h_k * &s_inv_sqrt;
            let mut ev_lowdin = dft_negf::greens::hermitian_eigenvalues(&h_tilde).expect("ev");
            ev_lowdin.sort_by(|a, b| a.total_cmp(b));
            let ev_direct = hr
                .bloch_eigenvalues([kt, k_perp[0], k_perp[1]], settings.overlap_spd_tol)
                .expect("direct");
            for (a, b) in ev_lowdin.iter().zip(ev_direct.iter()) {
                max_lowdin_bloch_err = max_lowdin_bloch_err.max((a - b).abs());
            }
        }
    }
    assert!(
        max_folded_err <= 1e-10,
        "Holdout P4AB-A folded band err = {max_folded_err:.3e}"
    );
    assert!(
        max_lowdin_bloch_err <= 1e-10,
        "Holdout P4AB-A Lowdin Bloch err = {max_lowdin_bloch_err:.3e}"
    );

    // 2. k_perp-averaged bulk transmission T_avg(E) vs exact k_perp-averaged Bloch channel count.
    let energies = [-1.2, -0.5, 0.1, 0.7, 1.4];
    let bulk = hr
        .bulk_transmission(TransportAxis::A0, &k_mesh, &energies, &settings)
        .expect("Holdout P4AB-A bulk_transmission");
    assert_eq!(bulk.model, NONORTHO_MODEL_TAG);

    let mut max_t_avg_err = 0.0_f64;
    let mut max_ward = 0.0_f64;
    for pt in &bulk.points {
        let mut ch_avg = 0.0_f64;
        let mut max_k_ch = 0usize;
        for &(k_perp, weight) in &k_mesh.points {
            let n_ch = hr
                .count_generalized_bloch_channels(
                    TransportAxis::A0,
                    k_perp,
                    pt.energy,
                    DEFAULT_BLOCH_CHANNEL_SAMPLES,
                    settings.overlap_spd_tol,
                )
                .expect("Bloch channels");
            ch_avg += weight * (n_ch as f64);
            max_k_ch = max_k_ch.max(n_ch);
        }
        let err = (pt.transmission_avg - ch_avg).abs();
        max_t_avg_err = max_t_avg_err.max(err);
        max_ward = max_ward.max(pt.max_ward_relative_error);
        assert!(
            err <= 1e-7,
            "Holdout P4AB-A E={}: T_avg={:.10} ch_avg={:.10} err={err:.3e}",
            pt.energy,
            pt.transmission_avg,
            ch_avg
        );
        assert!(
            pt.transmission_avg >= -1e-10 && pt.transmission_avg <= (max_k_ch as f64) + 1e-7,
            "Holdout P4AB-A bounds violated at E={}: T_avg={} max_k_ch={max_k_ch}",
            pt.energy,
            pt.transmission_avg
        );
    }

    println!(
        "HOLDOUT_P4AB_A_RECEIPT: nk=16 n_pl={} min_s_eig={:.6} folded_err={max_folded_err:.3e} lowdin_bloch_err={max_lowdin_bloch_err:.3e} t_avg_err={max_t_avg_err:.3e} max_ward={max_ward:.3e}",
        bulk.n_pl, bulk.min_bloch_overlap_eig
    );
}

// ============================================================================
// Frozen Holdout P4AB-B: Asymmetric Stoner-split MTJ with non-orthogonal barrier
// ============================================================================

fn build_nonortho_mtj_channel(
    eps_left: f64,
    eps_right: f64,
    t: f64,
    barrier_u: &[f64; 4],
    barrier_s_diag: &[f64; 4],
    barrier_s_nn: f64,
) -> NonOrthoSystem {
    let nd = 4;
    let mut device_h = Mat::<C64>::zeros(nd, nd);
    let mut device_s = Mat::<C64>::zeros(nd, nd);
    for i in 0..nd {
        device_h[(i, i)] = C64::new(barrier_u[i], 0.0);
        device_s[(i, i)] = C64::new(barrier_s_diag[i], 0.0);
        if i + 1 < nd {
            device_h[(i, i + 1)] = C64::new(t, 0.0);
            device_h[(i + 1, i)] = C64::new(t, 0.0);
            device_s[(i, i + 1)] = C64::new(barrier_s_nn, 0.0);
            device_s[(i + 1, i)] = C64::new(barrier_s_nn, 0.0);
        }
    }
    let mut v_ld_h = Mat::<C64>::zeros(1, nd);
    v_ld_h[(0, 0)] = C64::new(t, 0.0);
    let mut v_dr_h = Mat::<C64>::zeros(nd, 1);
    v_dr_h[(nd - 1, 0)] = C64::new(t, 0.0);
    let mut v_ld_s = Mat::<C64>::zeros(1, nd);
    v_ld_s[(0, 0)] = C64::new(0.05, 0.0);
    let mut v_dr_s = Mat::<C64>::zeros(nd, 1);
    v_dr_s[(nd - 1, 0)] = C64::new(0.05, 0.0);

    NonOrthoSystem {
        device_h,
        device_s,
        left: NonOrthoLead {
            h00: mat1(eps_left),
            h01: mat1(t),
            s00: mat1(1.0),
            s01: mat1(0.0),
        },
        v_ld_h,
        v_ld_s,
        right: NonOrthoLead {
            h00: mat1(eps_right),
            h01: mat1(t),
            s00: mat1(1.0),
            s01: mat1(0.0),
        },
        v_dr_h,
        v_dr_s,
        energy_unit: "tb".to_string(),
    }
}

#[test]
fn holdout_p4ab_b_asymmetric_stoner_nonortho_mtj_tmr() {
    let settings = NonOrthoSolverSettings::default();
    let t = -1.0_f64;
    // Exchange-split leads: Delta_L = 1.6 (eps_L = -0.8, +0.8), Delta_R = 1.2 (eps_R = -0.6, +0.6).
    let eps_l_up = -0.8_f64;
    let eps_l_dn = 0.8_f64;
    let eps_r_up = -0.6_f64;
    let eps_r_dn = 0.6_f64;
    // Asymmetric 4-site non-orthogonal barrier.
    let barrier_u = [1.8, 2.2, 2.0, 1.6];
    let barrier_s_diag = [1.08, 1.12, 1.10, 1.05];
    let barrier_s_nn = 0.08_f64;

    let parallel = SpinResolved::new(
        build_nonortho_mtj_channel(
            eps_l_up,
            eps_r_up,
            t,
            &barrier_u,
            &barrier_s_diag,
            barrier_s_nn,
        ),
        build_nonortho_mtj_channel(
            eps_l_dn,
            eps_r_dn,
            t,
            &barrier_u,
            &barrier_s_diag,
            barrier_s_nn,
        ),
    );
    let antiparallel = SpinResolved::new(
        build_nonortho_mtj_channel(
            eps_l_up,
            eps_r_dn,
            t,
            &barrier_u,
            &barrier_s_diag,
            barrier_s_nn,
        ),
        build_nonortho_mtj_channel(
            eps_l_dn,
            eps_r_up,
            t,
            &barrier_u,
            &barrier_s_diag,
            barrier_s_nn,
        ),
    );

    let biases = [-0.4, -0.2, 0.0, 0.2, 0.4];
    let mut cfg = single_spin_iv_config(0.1, 0.04);
    // Exact lead band edges so G7-K15 integrates smoothly without chasing sqrt(E - E_b) kinks.
    cfg.breakpoints = vec![-2.8, -2.6, -1.4, -1.2, 1.2, 1.4, 2.6, 2.8];

    let mtj = mtj_nonortho_tmr(
        &parallel,
        &antiparallel,
        &biases,
        &cfg,
        &settings,
        DEFAULT_POLARIZATION_TOL,
        DEFAULT_TMR_TOL,
    )
    .expect("Holdout P4AB-B nonortho MTJ");
    assert_eq!(mtj.model, COLLINEAR_SPIN_MODEL_TAG);

    // 1. Exact antisymmetry I_P(-V) = -I_P(V) and I_AP(-V) = -I_AP(V).
    let anti_p_04 = (mtj.points[0].i_parallel + mtj.points[4].i_parallel).abs();
    let anti_p_02 = (mtj.points[1].i_parallel + mtj.points[3].i_parallel).abs();
    let anti_ap_04 = (mtj.points[0].i_antiparallel + mtj.points[4].i_antiparallel).abs();
    let anti_ap_02 = (mtj.points[1].i_antiparallel + mtj.points[3].i_antiparallel).abs();
    let max_anti = anti_p_04.max(anti_p_02).max(anti_ap_04).max(anti_ap_02);
    assert!(
        max_anti <= 1e-12,
        "Holdout P4AB-B antisymmetry err = {max_anti:.3e}"
    );

    // 2. Passive sign V * I(V) >= 0, |P_I(V)| <= 1, positive TMR_opt(V), and exact Jullière identity.
    let mut max_id_err = 0.0_f64;
    for (pt, sp) in mtj.points.iter().zip(mtj.parallel.points.iter()) {
        assert!(
            pt.bias * pt.i_parallel >= -1e-15,
            "V*I_P < 0 at V={}",
            pt.bias
        );
        assert!(
            pt.bias * pt.i_antiparallel >= -1e-15,
            "V*I_AP < 0 at V={}",
            pt.bias
        );
        if let Some(pi) = sp.current_polarization {
            assert!(pi.abs() <= 1.0 + 1e-12, "|P_I| > 1: {pi}");
        }
        if pt.bias == 0.0 {
            assert!(pt.current_tmr.is_none());
        } else {
            let tmr = pt.current_tmr.expect("finite-bias current TMR");
            assert!(
                tmr.optimistic > 0.0,
                "expected positive TMR_opt at V={}, got {}",
                pt.bias,
                tmr.optimistic
            );
            let id_err = (tmr.pessimistic - tmr.optimistic / (2.0 + tmr.optimistic)).abs();
            max_id_err = max_id_err.max(id_err);
            assert!(
                id_err <= 1e-13,
                "Holdout P4AB-B TMR identity err = {id_err:.3e}"
            );
        }
    }

    // 3. Zero-bias limit: I(V)/V -> G(T) matching linear-response conductance TMR_opt(G) <= 1e-7.
    let lin_tmr = mtj.linear_conductance_tmr.expect("linear conductance TMR");
    assert!(lin_tmr.optimistic > 0.0);
    let v_tiny = 1e-4_f64;
    let mtj_tiny = mtj_nonortho_tmr(
        &parallel,
        &antiparallel,
        &[v_tiny],
        &cfg,
        &settings,
        DEFAULT_POLARIZATION_TOL,
        DEFAULT_TMR_TOL,
    )
    .expect("tiny-bias limit");
    let g_p_fd = mtj_tiny.points[0].i_parallel / v_tiny;
    let g_ap_fd = mtj_tiny.points[0].i_antiparallel / v_tiny;
    let g_p_lin = mtj
        .parallel
        .linear_conductance
        .as_ref()
        .unwrap()
        .conductance_total_e2_over_h;
    let g_ap_lin = mtj
        .antiparallel
        .linear_conductance
        .as_ref()
        .unwrap()
        .conductance_total_e2_over_h;
    let tmr_tiny = mtj_tiny.points[0].current_tmr.expect("tiny-bias TMR");
    let gp_err = (g_p_fd - g_p_lin).abs();
    let gap_err = (g_ap_fd - g_ap_lin).abs();
    let tmr_v0_err = (tmr_tiny.optimistic - lin_tmr.optimistic).abs();
    assert!(gp_err <= 1e-7, "I_P(V)/V -> G_P err = {gp_err:.3e}");
    assert!(gap_err <= 1e-7, "I_AP(V)/V -> G_AP err = {gap_err:.3e}");
    assert!(
        tmr_v0_err <= 1e-7,
        "TMR_opt(I(V->0)) -> TMR_opt(G) err = {tmr_v0_err:.3e}"
    );

    println!(
        "HOLDOUT_P4AB_B_RECEIPT: lin_tmr_opt={:.6} tmr_opt(0.2)={:.6} tmr_opt(0.4)={:.6} max_anti={max_anti:.3e} id_err={max_id_err:.3e} v0_tmr_err={tmr_v0_err:.3e}",
        lin_tmr.optimistic,
        mtj.points[3].current_tmr.unwrap().optimistic,
        mtj.points[4].current_tmr.unwrap().optimistic
    );
}
