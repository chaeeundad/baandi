//! Analytic, variational, limit, and fail-closed tests for
//! `dft_physics::kkr::cpa_electrostatics` (Workstream W2-4, Issue #221 —
//! abstract neutral mixtures only).

use std::f64::consts::SQRT_2;

use dft_physics::kkr::cpa_electrostatics::{
    CpaElectrostaticsModel, CpaSiteCharge, DEFAULT_NEUTRALITY_TOL, RUBAN_SKRIVER_FCC_BETA_SCR,
    apply_madelung_potential_shifts, evaluate_cpa_madelung, evaluate_fcc_nn_offlinear_asa,
};
use dft_physics::kkr::scf_contract::{KkrScfComponentState, KkrScfError};

#[test]
fn test_pure_endpoints_and_single_component_vanish_identically() {
    let model = CpaElectrostaticsModel::ScreenedImpurityAsa {
        beta_scr: RUBAN_SKRIVER_FCC_BETA_SCR,
    };
    let r_ws = 2.85;

    // 1. Single component (len == 1).
    let single = [CpaSiteCharge::new("M", 1.0, 10.0, 10.0).unwrap()];
    let res_single = evaluate_cpa_madelung(model, r_ws, &single, DEFAULT_NEUTRALITY_TOL).unwrap();
    assert_eq!(res_single.delta_q, vec![0.0]);
    assert_eq!(res_single.potential_shift_ha, vec![0.0]);
    assert_eq!(res_single.madelung_energy_ha, 0.0);
    assert_eq!(res_single.weighted_mean_shift_ha, 0.0);
    assert_eq!(res_single.global_neutrality_err, 0.0);

    // 2. Pure endpoints c = (1.0, 0.0) and c = (0.0, 1.0).
    for (c_a, c_b) in [(1.0, 0.0), (0.0, 1.0)] {
        let comps = [
            CpaSiteCharge::new("A", c_a, 10.0, 10.0).unwrap(),
            CpaSiteCharge::new("B", c_b, 12.0, 12.0).unwrap(),
        ];
        let res = evaluate_cpa_madelung(model, r_ws, &comps, DEFAULT_NEUTRALITY_TOL).unwrap();
        assert_eq!(res.delta_q, vec![0.0, 0.0]);
        assert_eq!(res.potential_shift_ha, vec![0.0, 0.0]);
        assert_eq!(res.madelung_energy_ha, 0.0);
        assert_eq!(res.weighted_mean_shift_ha, 0.0);
        assert_eq!(res.global_neutrality_err, 0.0);
    }

    // 3. Disabled model returns zero shifts & zero energy even with nonzero neutral transfer.
    let transferred = [
        CpaSiteCharge::new("A", 0.5, 10.0, 10.20).unwrap(),
        CpaSiteCharge::new("B", 0.5, 12.0, 11.80).unwrap(),
    ];
    let res_none = evaluate_cpa_madelung(
        CpaElectrostaticsModel::None,
        r_ws,
        &transferred,
        DEFAULT_NEUTRALITY_TOL,
    )
    .unwrap();
    assert!((res_none.delta_q[0] - 0.20).abs() < 1e-14);
    assert!((res_none.delta_q[1] + 0.20).abs() < 1e-14);
    assert_eq!(res_none.potential_shift_ha, vec![0.0, 0.0]);
    assert_eq!(res_none.madelung_energy_ha, 0.0);
    assert_eq!(res_none.weighted_mean_shift_ha, 0.0);
}

#[test]
fn test_identical_species_and_zero_charge_transfer_limit() {
    let model = CpaElectrostaticsModel::ScreenedImpurityWithOnSite {
        beta_scr: 0.7,
        alpha_onsite: 0.15,
    };
    let r_ws = 2.65;

    for (c0, c1) in [(0.3, 0.7), (0.5, 0.5)] {
        let identical = [
            CpaSiteCharge::new("S1", c0, 8.0, 8.0).unwrap(),
            CpaSiteCharge::new("S2", c1, 8.0, 8.0).unwrap(),
        ];
        let res = evaluate_cpa_madelung(model, r_ws, &identical, DEFAULT_NEUTRALITY_TOL).unwrap();
        assert_eq!(res.delta_q, vec![0.0, 0.0]);
        assert_eq!(res.potential_shift_ha, vec![0.0, 0.0]);
        assert_eq!(res.madelung_energy_ha, 0.0);
        assert_eq!(res.weighted_mean_shift_ha, 0.0);
        assert_eq!(res.global_neutrality_err, 0.0);
    }
}

#[test]
fn test_binary_and_ternary_neutral_mixtures_scaling_and_energy_identity() {
    let beta = 0.72;
    let model = CpaElectrostaticsModel::ScreenedImpurityAsa { beta_scr: beta };
    let r_ws = 2.50;

    // 1. Binary neutral mixture: 0.35 * (+0.26) + 0.65 * (-0.14) = 0.091 - 0.091 = 0.0.
    let bin = [
        CpaSiteCharge::new("A", 0.35, 10.0, 10.26).unwrap(),
        CpaSiteCharge::new("B", 0.65, 12.0, 11.86).unwrap(),
    ];
    let res_bin = evaluate_cpa_madelung(model, r_ws, &bin, DEFAULT_NEUTRALITY_TOL).unwrap();
    assert!(res_bin.global_neutrality_err < 1e-15);
    assert!(res_bin.weighted_mean_shift_ha.abs() < 1e-15);
    assert!(res_bin.madelung_energy_ha < 0.0);
    // Excess electrons on A (dq > 0) -> surrounding positive shell -> attractive shift V_M,A < 0.
    assert!(res_bin.potential_shift_ha[0] < 0.0);
    assert!(res_bin.potential_shift_ha[1] > 0.0);

    let e_check = 0.5
        * (bin[0].concentration * res_bin.delta_q[0] * res_bin.potential_shift_ha[0]
            + bin[1].concentration * res_bin.delta_q[1] * res_bin.potential_shift_ha[1]);
    assert!((res_bin.madelung_energy_ha - e_check).abs() < 1e-15);

    // Exact 1 / R_WS scaling when doubling R_WS.
    let res_2r = evaluate_cpa_madelung(model, 2.0 * r_ws, &bin, DEFAULT_NEUTRALITY_TOL).unwrap();
    assert!((res_2r.madelung_energy_ha - 0.5 * res_bin.madelung_energy_ha).abs() < 1e-15);
    for (s1, s2) in res_bin
        .potential_shift_ha
        .iter()
        .zip(res_2r.potential_shift_ha.iter())
    {
        assert!((*s2 - 0.5 * *s1).abs() < 1e-15);
    }

    // ScreenedImpurityWithOnSite reduces identically to ScreenedImpurityAsa at alpha_onsite = 0.
    let model_same = CpaElectrostaticsModel::ScreenedImpurityWithOnSite {
        beta_scr: beta,
        alpha_onsite: 0.0,
    };
    let res_same = evaluate_cpa_madelung(model_same, r_ws, &bin, DEFAULT_NEUTRALITY_TOL).unwrap();
    assert_eq!(res_same, res_bin);

    // 2. Ternary neutral mixture: 0.5 * (+0.18) + 0.3 * (-0.10) + 0.2 * (-0.30) = 0.0.
    let tern = [
        CpaSiteCharge::new("A", 0.5, 10.0, 10.18).unwrap(),
        CpaSiteCharge::new("B", 0.3, 12.0, 11.90).unwrap(),
        CpaSiteCharge::new("C", 0.2, 14.0, 13.70).unwrap(),
    ];
    let res_tern = evaluate_cpa_madelung(model, r_ws, &tern, DEFAULT_NEUTRALITY_TOL).unwrap();
    assert!(res_tern.global_neutrality_err < 1e-15);
    assert!(res_tern.weighted_mean_shift_ha.abs() < 1e-15);
    assert!(res_tern.madelung_energy_ha < 0.0);

    let e_tern_check: f64 = tern
        .iter()
        .zip(res_tern.delta_q.iter())
        .zip(res_tern.potential_shift_ha.iter())
        .map(|((c, &dq), &vm)| 0.5 * c.concentration * dq * vm)
        .sum();
    assert!((res_tern.madelung_energy_ha - e_tern_check).abs() < 1e-15);

    // Pure shift application preserves originals and keeps concentration-weighted potential mean invariant.
    let v_orig = vec![
        vec![-10.0, -2.5, -0.10],
        vec![-12.0, -3.0, -0.12],
        vec![-14.0, -3.5, -0.15],
    ];
    let v_orig_snapshot = v_orig.clone();
    let v_shifted = apply_madelung_potential_shifts(&v_orig, &res_tern).unwrap();
    assert_eq!(v_orig, v_orig_snapshot);

    for r_idx in 0..3 {
        let mean_orig: f64 = tern
            .iter()
            .zip(v_orig.iter())
            .map(|(c, v)| c.concentration * v[r_idx])
            .sum();
        let mean_shifted: f64 = tern
            .iter()
            .zip(v_shifted.iter())
            .map(|(c, v)| c.concentration * v[r_idx])
            .sum();
        assert!((mean_shifted - mean_orig).abs() < 1e-14);
    }
}

#[test]
fn test_exact_variational_derivative_neutral_perturbation() {
    let r_ws = 2.75;
    // E_M is exactly quadratic in Delta q, so central FD has zero truncation error;
    // eps = 1e-4 avoids floating-point cancellation in (Z + dq +/- eps/c) - Z.
    let eps = 1e-4;

    for model in [
        CpaElectrostaticsModel::ScreenedImpurityAsa { beta_scr: 0.68 },
        CpaElectrostaticsModel::ScreenedImpurityWithOnSite {
            beta_scr: 0.68,
            alpha_onsite: 0.22,
        },
    ] {
        // Binary neutral perturbation: (dq_A + eps/c_A, dq_B - eps/c_B) => dE_M/deps = V_M,A - V_M,B.
        let c_a = 0.35;
        let c_b = 0.65;
        let dq_a = 0.26;
        let dq_b = -0.14;

        let base = [
            CpaSiteCharge::new("A", c_a, 10.0, 10.0 + dq_a).unwrap(),
            CpaSiteCharge::new("B", c_b, 12.0, 12.0 + dq_b).unwrap(),
        ];
        let plus = [
            CpaSiteCharge::new("A", c_a, 10.0, 10.0 + dq_a + eps / c_a).unwrap(),
            CpaSiteCharge::new("B", c_b, 12.0, 12.0 + dq_b - eps / c_b).unwrap(),
        ];
        let minus = [
            CpaSiteCharge::new("A", c_a, 10.0, 10.0 + dq_a - eps / c_a).unwrap(),
            CpaSiteCharge::new("B", c_b, 12.0, 12.0 + dq_b + eps / c_b).unwrap(),
        ];

        let r0 = evaluate_cpa_madelung(model, r_ws, &base, DEFAULT_NEUTRALITY_TOL).unwrap();
        let rp = evaluate_cpa_madelung(model, r_ws, &plus, DEFAULT_NEUTRALITY_TOL).unwrap();
        let rm = evaluate_cpa_madelung(model, r_ws, &minus, DEFAULT_NEUTRALITY_TOL).unwrap();

        let fd_deriv = (rp.madelung_energy_ha - rm.madelung_energy_ha) / (2.0 * eps);
        let analytic_deriv = r0.potential_shift_ha[0] - r0.potential_shift_ha[1];
        let err = (fd_deriv - analytic_deriv).abs();
        assert!(
            err < 1e-11,
            "variational derivative mismatch for {model:?}: fd={fd_deriv:.12e}, analytic={analytic_deriv:.12e}, err={err:.3e}"
        );
    }

    // Verify KkrScfComponentState adapter computes Q_elec = core + valence cleanly.
    let comp_state = KkrScfComponentState {
        label: "A".into(),
        concentration: 1.0,
        atomic_number_z: 10.0,
        core_electrons: 2.0,
        r_bohr: vec![0.1, 1.0, 2.5],
        v_in_ha: vec![-100.0, -10.0, -4.0],
        v_out_ha: vec![-100.0, -10.0, -4.0],
        n_val_r: vec![0.1, 0.05, 0.01],
        n_core_r: vec![0.5, 0.02, 0.0],
        valence_electrons: 8.0,
    };
    let site_q = CpaSiteCharge::from_component_state(&comp_state).unwrap();
    assert_eq!(site_q.total_electrons, 10.0);
    assert_eq!(site_q.excess_electrons(), 0.0);
}

#[test]
fn test_fail_closed_invalid_inputs_and_non_neutrality() {
    let valid_model = CpaElectrostaticsModel::ScreenedImpurityAsa { beta_scr: 0.7 };
    let valid_charges = [
        CpaSiteCharge::new("A", 0.5, 10.0, 10.1).unwrap(),
        CpaSiteCharge::new("B", 0.5, 12.0, 11.9).unwrap(),
    ];

    // 1. Non-neutral charge transfer fails closed (even when model == None!).
    let non_neutral = [
        CpaSiteCharge::new("A", 0.5, 10.0, 10.25).unwrap(),
        CpaSiteCharge::new("B", 0.5, 12.0, 11.95).unwrap(),
    ];
    assert!(matches!(
        evaluate_cpa_madelung(valid_model, 2.6, &non_neutral, 1e-8),
        Err(KkrScfError::InvalidState(_))
    ));
    assert!(matches!(
        evaluate_cpa_madelung(CpaElectrostaticsModel::None, 2.6, &non_neutral, 1e-8),
        Err(KkrScfError::InvalidState(_))
    ));

    // 2. Negative or non-finite screening parameters fail closed.
    for bad_model in [
        CpaElectrostaticsModel::ScreenedImpurityAsa { beta_scr: -0.1 },
        CpaElectrostaticsModel::ScreenedImpurityAsa { beta_scr: f64::NAN },
        CpaElectrostaticsModel::ScreenedImpurityAsa {
            beta_scr: f64::INFINITY,
        },
        CpaElectrostaticsModel::ScreenedImpurityWithOnSite {
            beta_scr: 0.5,
            alpha_onsite: -0.01,
        },
        CpaElectrostaticsModel::ScreenedImpurityWithOnSite {
            beta_scr: 0.5,
            alpha_onsite: f64::NAN,
        },
    ] {
        assert!(matches!(
            evaluate_cpa_madelung(bad_model, 2.6, &valid_charges, 1e-8),
            Err(KkrScfError::InvalidConfig(_))
        ));
    }

    // 3. Invalid R_WS or neutrality_tol fail closed.
    for bad_r in [0.0, -2.5, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            evaluate_cpa_madelung(valid_model, bad_r, &valid_charges, 1e-8),
            Err(KkrScfError::InvalidConfig(_))
        ));
    }
    assert!(matches!(
        evaluate_cpa_madelung(valid_model, 2.6, &valid_charges, -1e-9),
        Err(KkrScfError::InvalidConfig(_))
    ));

    // 4. Empty slice, bad concentration sum, and NaN fields fail closed.
    assert!(matches!(
        evaluate_cpa_madelung(valid_model, 2.6, &[], 1e-8),
        Err(KkrScfError::InvalidState(_))
    ));
    let bad_sum = [
        CpaSiteCharge::new("A", 0.4, 10.0, 10.0).unwrap(),
        CpaSiteCharge::new("B", 0.4, 12.0, 12.0).unwrap(),
    ];
    assert!(matches!(
        evaluate_cpa_madelung(valid_model, 2.6, &bad_sum, 1e-8),
        Err(KkrScfError::InvalidState(_))
    ));
    assert!(matches!(
        CpaSiteCharge::new("Bad", 0.5, 10.0, f64::NAN),
        Err(KkrScfError::NonFiniteState(_))
    ));
    assert!(matches!(
        CpaSiteCharge::new("Bad", -0.1, 10.0, 10.0),
        Err(KkrScfError::InvalidState(_))
    ));

    // 5. apply_madelung_potential_shifts rejects length mismatch and NaN potentials.
    let res = evaluate_cpa_madelung(valid_model, 2.6, &valid_charges, 1e-8).unwrap();
    assert!(matches!(
        apply_madelung_potential_shifts(&[vec![-1.0]], &res),
        Err(KkrScfError::InvalidState(_))
    ));
    assert!(matches!(
        apply_madelung_potential_shifts(&[vec![f64::NAN], vec![-1.0]], &res),
        Err(KkrScfError::NonFiniteState(_))
    ));
}

/// Independent published-physics carry-forward verification for the one-site fcc
/// nearest-neighbor off-linear ASA model (`q = Z - N`, `R_1 = a / sqrt(2)`,
/// `V_alpha = +2 q_old,alpha / R_1` Ry, `E = -sum c_alpha q_new,alpha^2 / R_1` Ry/site).
///
/// NOTE: MuST parity is explicitly NOT claimed here; MuST's effective branch and
/// `q_old`/`q_new` evaluation timing remain unverified.
#[test]
fn test_published_physics_fcc_nn_offlinear_asa_exact_vectors_and_q_timing() {
    let a_bohr = 7.0;
    let concs = [0.9, 0.1];
    let q_old = [0.02, -0.18];

    // 1. Baseline split-state check with q_old == q_new = [0.02, -0.18].
    let res1 =
        evaluate_fcc_nn_offlinear_asa(a_bohr, &concs, &q_old, &q_old, DEFAULT_NEUTRALITY_TOL)
            .unwrap();

    let expected_r1 = 7.0 / SQRT_2;
    assert!(
        (res1.r1_bohr - expected_r1).abs() < 1e-14,
        "R_1 mismatch: got {}, expected {expected_r1}",
        res1.r1_bohr
    );
    assert!(res1.q_old_neutrality_err < 1e-15);
    assert!(res1.q_new_neutrality_err < 1e-15);

    let expected_v_ry = [0.008_081_220_356, -0.072_730_983_208];
    for (idx, (&got, &exp)) in res1
        .potential_shift_ry
        .iter()
        .zip(expected_v_ry.iter())
        .enumerate()
    {
        let err = (got - exp).abs();
        assert!(
            err < 1e-12,
            "V_ry[{idx}] mismatch: got {got:.15}, expected {exp:.15}, err={err:.3e}"
        );
    }

    let expected_e1_ry = -0.000_727_309_832;
    assert!(
        (res1.energy_ry - expected_e1_ry).abs() < 1e-12,
        "E_ry mismatch: got {:.15}, expected {expected_e1_ry:.15}",
        res1.energy_ry
    );

    // Exact 1 Ha = 2 Ry consistency and zero concentration-weighted potential mean.
    for (&v_ha, &v_ry) in res1
        .potential_shift_ha
        .iter()
        .zip(res1.potential_shift_ry.iter())
    {
        assert!((2.0 * v_ha - v_ry).abs() < 1e-15);
    }
    assert!((2.0 * res1.energy_ha - res1.energy_ry).abs() < 1e-15);
    let weighted_v_ry: f64 = concs
        .iter()
        .zip(res1.potential_shift_ry.iter())
        .map(|(&c, &v)| c * v)
        .sum();
    assert!(
        weighted_v_ry.abs() < 1e-15,
        "expected sum c_a V_a == 0, got {weighted_v_ry:.3e}"
    );

    // 2. Halve ONLY q_new: V_ry must remain IDENTICAL (0.0 diff) while E_ry scales by 1/4.
    let q_new_half = [0.01, -0.09];
    let res2 =
        evaluate_fcc_nn_offlinear_asa(a_bohr, &concs, &q_old, &q_new_half, DEFAULT_NEUTRALITY_TOL)
            .unwrap();
    assert_eq!(res2.potential_shift_ry, res1.potential_shift_ry);
    assert_eq!(res2.potential_shift_ha, res1.potential_shift_ha);

    let expected_e2_ry = -0.000_181_827_458;
    assert!(
        (res2.energy_ry - expected_e2_ry).abs() < 1e-12,
        "halved-q_new E_ry mismatch: got {:.15}, expected {expected_e2_ry:.15}",
        res2.energy_ry
    );
    assert!(
        (res2.energy_ry - 0.25 * res1.energy_ry).abs() < 1e-15,
        "expected exact 1/4 energy scaling"
    );

    // 3. Pure endpoint gives zero V and zero E; non-neutral q_old or q_new fails closed.
    let res_pure = evaluate_fcc_nn_offlinear_asa(
        a_bohr,
        &[1.0, 0.0],
        &[0.0, 0.0],
        &[0.0, 0.0],
        DEFAULT_NEUTRALITY_TOL,
    )
    .unwrap();
    assert_eq!(res_pure.potential_shift_ha, vec![0.0, 0.0]);
    assert_eq!(res_pure.potential_shift_ry, vec![0.0, 0.0]);
    assert_eq!(res_pure.energy_ha, 0.0);
    assert_eq!(res_pure.energy_ry, 0.0);

    assert!(matches!(
        evaluate_fcc_nn_offlinear_asa(
            a_bohr,
            &concs,
            &[0.05, -0.18],
            &q_old,
            DEFAULT_NEUTRALITY_TOL,
        ),
        Err(KkrScfError::InvalidState(_))
    ));
    assert!(matches!(
        evaluate_fcc_nn_offlinear_asa(
            a_bohr,
            &concs,
            &q_old,
            &[0.02, -0.10],
            DEFAULT_NEUTRALITY_TOL,
        ),
        Err(KkrScfError::InvalidState(_))
    ));
    assert!(matches!(
        evaluate_fcc_nn_offlinear_asa(0.0, &concs, &q_old, &q_old, DEFAULT_NEUTRALITY_TOL),
        Err(KkrScfError::InvalidConfig(_))
    ));
}
