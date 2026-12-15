//! Clean-room integration tests for reversible, fail-closed JuKKR ASA potential interchange
//! (`crates/dft-cli/src/kkr_jukkr_potential.rs`, Issue #221).
//!
//! Covers:
//! 1. Synthetic pure-metal export -> `4D20.12` Fortran ASCII serialize -> parse -> reconstruct
//!    round-trip (`< 1e-8 Ha`), exact `r(1) = 0` & `r(IRWS) = R_WS`, gauge shift reversibility,
//!    and exact `(n, kappa) -> (LCORE, ECORE_ry)` degeneracy-weighted collapse.
//! 2. Fail-closed negative controls (CPA alloy, `z_atom = 0` empty-lattice fixture, unconverged
//!    checkpoint, missing/incomplete core shells, truncated potential table, malformed `D`-exponent,
//!    and `NCORE`/`IRWS`/`RWS` header mismatches).
//! 3. Pure-`Ag`-shaped (`Z = 47`, `a = 7.5967 Bohr`, `501`-pt log mesh, `12` Dirac shells `1s..4p`
//!    -> `8` non-SO `(n, l)` cards `[0,0,1,0,1,2,0,1]` totaling `36 e-`) offline schema round-trip,
//!    plus optional real-checkpoint verification when `BAANDI_TEST_FROZEN_AG_CHECKPOINT` is set.

use std::f64::consts::PI;
use std::path::Path;

use dft_cli::kkr_jukkr_potential::{
    DEFAULT_JUKKR_IRWS, DEFAULT_JUKKR_MESH_A, JUKKR_EXPORT_VERIFICATION_STATUS,
    JUKKR_INTERCHANGE_FORMAT_VERSION, JukkrAsaExportOptions, JukkrPotentialError,
    collapse_dirac_core_shells_to_jukkr_cards, export_baandi_checkpoint_file_to_jukkr_asa,
    export_baandi_checkpoint_to_jukkr_asa, parse_fortran_f64, parse_jukkr_asa_potential,
    reconstruct_baandi_potential,
};
use dft_physics::kkr::conventions::ha_to_ry;
use dft_physics::kkr::scf_contract::{
    KKR_SCF_STATE_SCHEMA_VERSION, KkrScfAcceptedState, KkrScfComponentState, KkrScfResiduals,
};
use dft_physics::kkr::w2_contract::{CoreEigenvalueAudit, KkrCheckpointPhysicsFingerprint};

fn log_mesh(r_min: f64, r_max: f64, n: usize) -> Vec<f64> {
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

fn r_ws_for_fcc_a(a_bohr: f64) -> f64 {
    a_bohr * (3.0 / (16.0 * PI)).cbrt()
}

fn screened_coulomb_v_in(r_bohr: &[f64], z: f64, kappa: f64) -> Vec<f64> {
    let r_ws = *r_bohr.last().expect("non-empty radial mesh");
    let v_edge = -(z / r_ws) * (-kappa * r_ws).exp();
    r_bohr
        .iter()
        .map(|&r| -(z / r) * (-kappa * r).exp() - v_edge)
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn make_pure_state(
    label: &str,
    z: f64,
    core_e: f64,
    val_e: f64,
    r_bohr: Vec<f64>,
    v_in_ha: Vec<f64>,
    e_fermi_ha: f64,
    v_mtz_ha: f64,
    converged: bool,
) -> KkrScfAcceptedState {
    let m = r_bohr.len();
    KkrScfAcceptedState {
        schema_version: KKR_SCF_STATE_SCHEMA_VERSION,
        iteration: 18,
        e_fermi_ha,
        v_mtz_ha,
        total_energy_ha: -1000.0,
        residuals: KkrScfResiduals {
            energy_diff_ha: Some(1.0e-9),
            charge_neutrality_err: 1.0e-12,
            density_rms: 1.0e-9,
            potential_rms_ha: 1.0e-9,
            max_cpa_t_residual: 0.0,
            max_cpa_tau_residual: 0.0,
        },
        components: vec![KkrScfComponentState {
            label: label.to_string(),
            concentration: 1.0,
            atomic_number_z: z,
            core_electrons: core_e,
            r_bohr,
            v_in_ha: v_in_ha.clone(),
            v_out_ha: v_in_ha,
            n_val_r: vec![1.0e-2; m],
            n_core_r: vec![1.0e-3; m],
            valence_electrons: val_e,
        }],
        converged,
        lmax: Some(4),
        k_mesh: Some([20, 20, 20]),
    }
}

fn make_fingerprint(core_shells: Vec<(usize, isize)>) -> KkrCheckpointPhysicsFingerprint {
    KkrCheckpointPhysicsFingerprint {
        valence_relativity: "scalar_relativistic".to_string(),
        valence_speed_of_light_au: Some(137.035_999_084),
        xc_functional: "lda_vwn5".to_string(),
        core_mode: "dirac_live".to_string(),
        core_speed_of_light_au: Some(137.035_999_084),
        core_shell_specs: vec![core_shells],
        electrostatics_model: "none".to_string(),
        beta_scr: None,
        alpha_onsite: None,
    }
}

fn al_dirac_eigs_abs_ha() -> Vec<CoreEigenvalueAudit> {
    vec![
        CoreEigenvalueAudit {
            n: 1,
            kappa: -1,
            degeneracy: 2,
            eigenvalue_ha: -55.020,
        },
        CoreEigenvalueAudit {
            n: 2,
            kappa: -1,
            degeneracy: 2,
            eigenvalue_ha: -3.771,
        },
        CoreEigenvalueAudit {
            n: 2,
            kappa: 1,
            degeneracy: 2,
            eigenvalue_ha: -2.430,
        },
        CoreEigenvalueAudit {
            n: 2,
            kappa: -2,
            degeneracy: 4,
            eigenvalue_ha: -2.399,
        },
    ]
}

fn ag_12_dirac_eigs_abs_ha() -> Vec<CoreEigenvalueAudit> {
    // Representative Ag (Z=47, 36 core electrons = 12 Dirac shells 1s1/2..4p3/2) eigenvalues (abs_ha).
    vec![
        CoreEigenvalueAudit {
            n: 1,
            kappa: -1,
            degeneracy: 2,
            eigenvalue_ha: -931.48,
        },
        CoreEigenvalueAudit {
            n: 2,
            kappa: -1,
            degeneracy: 2,
            eigenvalue_ha: -139.25,
        },
        CoreEigenvalueAudit {
            n: 2,
            kappa: 1,
            degeneracy: 2,
            eigenvalue_ha: -129.65,
        },
        CoreEigenvalueAudit {
            n: 2,
            kappa: -2,
            degeneracy: 4,
            eigenvalue_ha: -123.22,
        },
        CoreEigenvalueAudit {
            n: 3,
            kappa: -1,
            degeneracy: 2,
            eigenvalue_ha: -27.33,
        },
        CoreEigenvalueAudit {
            n: 3,
            kappa: 1,
            degeneracy: 2,
            eigenvalue_ha: -23.51,
        },
        CoreEigenvalueAudit {
            n: 3,
            kappa: -2,
            degeneracy: 4,
            eigenvalue_ha: -22.37,
        },
        CoreEigenvalueAudit {
            n: 3,
            kappa: 2,
            degeneracy: 4,
            eigenvalue_ha: -15.61,
        },
        CoreEigenvalueAudit {
            n: 3,
            kappa: -3,
            degeneracy: 6,
            eigenvalue_ha: -15.38,
        },
        CoreEigenvalueAudit {
            n: 4,
            kappa: -1,
            degeneracy: 2,
            eigenvalue_ha: -3.25,
        },
        CoreEigenvalueAudit {
            n: 4,
            kappa: 1,
            degeneracy: 2,
            eigenvalue_ha: -2.18,
        },
        CoreEigenvalueAudit {
            n: 4,
            kappa: -2,
            degeneracy: 4,
            eigenvalue_ha: -2.04,
        },
    ]
}

#[test]
fn synthetic_pure_metal_export_parse_and_roundtrip_under_1e8_ha() {
    let alat = 7.6534_f64;
    let r_ws = r_ws_for_fcc_a(alat);
    let z = 13.0_f64;
    let e_fermi_rel = 0.3172_f64;
    let v_mtz = -0.3412_f64;

    // 1. Exact JuKKR-matched mesh (r_src == r_jk[1..]): full round-trip must be < 1e-10 Ha.
    let exp_span = (DEFAULT_JUKKR_MESH_A * ((DEFAULT_JUKKR_IRWS - 1) as f64)).exp() - 1.0;
    let mesh_b = r_ws / exp_span;
    let r_matched: Vec<f64> = (1..DEFAULT_JUKKR_IRWS)
        .map(|i| {
            if i + 1 == DEFAULT_JUKKR_IRWS {
                r_ws
            } else {
                mesh_b * ((DEFAULT_JUKKR_MESH_A * (i as f64)).exp() - 1.0)
            }
        })
        .collect();
    let v_matched = screened_coulomb_v_in(&r_matched, z, 1.35);
    let state_matched = make_pure_state(
        "Al",
        z,
        10.0,
        3.0,
        r_matched.clone(),
        v_matched.clone(),
        e_fermi_rel,
        v_mtz,
        true,
    );
    let fp_al = make_fingerprint(vec![(1, -1), (2, -1), (2, 1), (2, -2)]);
    let mut opts = JukkrAsaExportOptions::for_fcc_alat(alat);
    opts.v_gauge_shift_ha = 0.125;
    opts.core_eigenvalues_abs_ha = Some(al_dirac_eigs_abs_ha());

    let bundle = export_baandi_checkpoint_to_jukkr_asa(&state_matched, &fp_al, &opts)
        .expect("export matched-mesh synthetic Al");
    assert_eq!(
        bundle.receipt.format_version,
        JUKKR_INTERCHANGE_FORMAT_VERSION
    );
    assert_eq!(
        bundle.receipt.verification_status,
        JUKKR_EXPORT_VERIFICATION_STATUS
    );
    assert_eq!(bundle.potential.header.irws, DEFAULT_JUKKR_IRWS);
    assert_eq!(bundle.potential.header.ncore, 3);
    assert_eq!(
        bundle
            .potential
            .header
            .core_cards
            .iter()
            .map(|c| c.lcore)
            .collect::<Vec<_>>(),
        vec![0, 0, 1]
    );

    // Check exact degeneracy-weighted 2p spin-orbit collapse:
    // (2 * (-2.430) + 4 * (-2.399)) / 6 - v_mtz + v_gauge_shift, converted to Ry.
    let expected_2p_abs = (2.0 * (-2.430) + 4.0 * (-2.399)) / 6.0;
    let expected_2p_ry = ha_to_ry(expected_2p_abs - v_mtz + opts.v_gauge_shift_ha);
    assert!(
        (bundle.potential.header.core_cards[2].ecore_ry - expected_2p_ry).abs() < 1e-12,
        "2p degeneracy collapse mismatch: got {}, expected {expected_2p_ry}",
        bundle.potential.header.core_cards[2].ecore_ry
    );

    // Verify exact r(1) = 0 and r(IRWS) = R_WS.
    let r_jk = bundle.potential.radial_mesh_bohr();
    assert_eq!(r_jk.len(), DEFAULT_JUKKR_IRWS);
    assert_eq!(r_jk[0], 0.0);
    assert!((r_jk[DEFAULT_JUKKR_IRWS - 1] - r_ws).abs() < 1e-12);
    assert!(bundle.ascii.contains("D+"));

    // Parse serialized 4D20.12 ASCII back and reconstruct onto BAANDI r > 0 Hartree potential.
    let parsed = parse_jukkr_asa_potential(&bundle.ascii).expect("parse exported JuKKR ASCII");
    assert_eq!(parsed.header.irws, DEFAULT_JUKKR_IRWS);
    assert_eq!(parsed.header.ncore, 3);
    let recon = reconstruct_baandi_potential(
        &parsed,
        opts.v_gauge_shift_ha,
        Some((&r_matched, &v_matched)),
    )
    .expect("reconstruct BAANDI potential");
    assert_eq!(recon.r_bohr.len(), DEFAULT_JUKKR_IRWS - 1);
    assert!(recon.r_bohr[0] > 0.0);
    assert!(
        bundle.receipt.roundtrip_ascii_max_abs_err_ha < 1e-10,
        "4D20.12 ASCII round-trip error too large: {:.3e}",
        bundle.receipt.roundtrip_ascii_max_abs_err_ha
    );
    assert!(
        recon.max_abs_err_vs_source_ha.unwrap() < 1e-10,
        "matched-mesh full round-trip error too large: {:.3e}",
        recon.max_abs_err_vs_source_ha.unwrap()
    );

    // 2. Log-mesh (501 pts) -> 349 JuKKR mesh resampling round-trip.
    let r_log = log_mesh(1e-5, r_ws, 501);
    let v_log = screened_coulomb_v_in(&r_log, z, 1.35);
    let state_log = make_pure_state("Al", z, 10.0, 3.0, r_log, v_log, e_fermi_rel, v_mtz, true);
    let mut opts_log = JukkrAsaExportOptions::for_fcc_alat(alat);
    opts_log.core_eigenvalues_abs_ha = Some(al_dirac_eigs_abs_ha());
    let bundle_log = export_baandi_checkpoint_to_jukkr_asa(&state_log, &fp_al, &opts_log)
        .expect("export 501-pt log-mesh synthetic Al");
    assert!(
        bundle_log.receipt.roundtrip_ascii_max_abs_err_ha < 1e-9,
        "log-mesh 4D20.12 ASCII round-trip error too large: {:.3e}",
        bundle_log.receipt.roundtrip_ascii_max_abs_err_ha
    );
    assert!(
        bundle_log.receipt.roundtrip_resample_max_abs_err_ha < 1e-6,
        "smooth log-mesh resample error too large: {:.3e}",
        bundle_log.receipt.roundtrip_resample_max_abs_err_ha
    );
}

#[test]
fn fail_closed_negative_controls_reject_invalid_checkpoints_and_malformed_ascii() {
    let alat = 7.6534_f64;
    let r_ws = r_ws_for_fcc_a(alat);
    let r_log = log_mesh(1e-5, r_ws, 81);
    let v_log = screened_coulomb_v_in(&r_log, 13.0, 1.35);
    let fp_al = make_fingerprint(vec![(1, -1), (2, -1), (2, 1), (2, -2)]);
    let mut opts = JukkrAsaExportOptions::for_fcc_alat(alat);
    opts.core_eigenvalues_abs_ha = Some(al_dirac_eigs_abs_ha());

    // 1. Reject binary CPA alloy (components.len() == 2).
    let mut alloy = make_pure_state(
        "A",
        13.0,
        10.0,
        3.0,
        r_log.clone(),
        v_log.clone(),
        0.3,
        -0.34,
        true,
    );
    alloy.components[0].concentration = 0.5;
    let mut comp_b = alloy.components[0].clone();
    comp_b.label = "B".to_string();
    alloy.components.push(comp_b);
    let err_alloy = export_baandi_checkpoint_to_jukkr_asa(&alloy, &fp_al, &opts)
        .expect_err("alloy export must fail closed");
    assert!(matches!(
        err_alloy,
        JukkrPotentialError::InvalidCheckpoint(_)
    ));

    // 2. Reject z_atom = 0 (blocks W1 C0 empty-lattice zero-potential misuse).
    let c0_state = make_pure_state(
        "C0",
        0.0,
        0.0,
        3.0,
        r_log.clone(),
        vec![0.0; r_log.len()],
        0.428,
        0.0,
        true,
    );
    let err_z0 = export_baandi_checkpoint_to_jukkr_asa(&c0_state, &fp_al, &opts)
        .expect_err("z_atom=0 must fail closed");
    assert!(matches!(err_z0, JukkrPotentialError::InvalidCheckpoint(_)));

    // 3. Reject unconverged checkpoint (converged = false).
    let unconv = make_pure_state(
        "Al",
        13.0,
        10.0,
        3.0,
        r_log.clone(),
        v_log.clone(),
        0.3,
        -0.34,
        false,
    );
    let err_unconv = export_baandi_checkpoint_to_jukkr_asa(&unconv, &fp_al, &opts)
        .expect_err("unconverged checkpoint must fail closed");
    assert!(matches!(
        err_unconv,
        JukkrPotentialError::InvalidCheckpoint(_)
    ));

    // 4. Reject missing core shells.
    let good = make_pure_state("Al", 13.0, 10.0, 3.0, r_log, v_log, 0.3, -0.34, true);
    let fp_empty = make_fingerprint(vec![]);
    let opts_no_eigs = JukkrAsaExportOptions::for_fcc_alat(alat);
    let err_nocore = export_baandi_checkpoint_to_jukkr_asa(&good, &fp_empty, &opts_no_eigs)
        .expect_err("missing core shells must fail closed");
    assert!(matches!(
        err_nocore,
        JukkrPotentialError::InvalidCheckpoint(_)
    ));

    // 5. Reject incomplete spin-orbit pair (2p1/2 without 2p3/2).
    let incomplete_2p = vec![
        CoreEigenvalueAudit {
            n: 1,
            kappa: -1,
            degeneracy: 2,
            eigenvalue_ha: -55.0,
        },
        CoreEigenvalueAudit {
            n: 2,
            kappa: 1,
            degeneracy: 2,
            eigenvalue_ha: -2.4,
        },
    ];
    let err_inc = collapse_dirac_core_shells_to_jukkr_cards(&incomplete_2p, 4.0, -0.34, 0.0)
        .expect_err("incomplete 2p shell must fail closed");
    assert!(matches!(err_inc, JukkrPotentialError::InvalidCheckpoint(_)));

    // Build a valid ASCII card to mutate for strict parser failure controls.
    let valid_bundle =
        export_baandi_checkpoint_to_jukkr_asa(&good, &fp_al, &opts).expect("valid export");
    let valid_lines: Vec<&str> = valid_bundle.ascii.lines().collect();

    // 6. Reject truncated potential table (drop last data line).
    let truncated = valid_lines[..valid_lines.len() - 1].join("\n") + "\n";
    assert!(matches!(
        parse_jukkr_asa_potential(&truncated),
        Err(JukkrPotentialError::InvalidFormat(_))
    ));

    // 7. Reject malformed Fortran D-exponent and non-finite literals.
    assert!(parse_fortran_f64("1.234D+XX").is_err());
    assert!(parse_fortran_f64("1.234D+01E+02").is_err());
    assert!(parse_fortran_f64("NaN").is_err());
    let bad_d = valid_bundle.ascii.replacen("D+", "D+XX", 1);
    assert!(matches!(
        parse_jukkr_asa_potential(&bad_d),
        Err(JukkrPotentialError::InvalidFormat(_))
    ));

    // 8. Reject NCORE mismatch (declare NCORE=4 when only 3 cards exist).
    let mut bad_ncore = valid_lines.clone();
    bad_ncore[6] = "   4    1";
    assert!(matches!(
        parse_jukkr_asa_potential(&(bad_ncore.join("\n") + "\n")),
        Err(JukkrPotentialError::InvalidFormat(_))
    ));

    // 9. Reject IRWS mismatch (declare IRWS=350 with 349 values).
    let mut bad_irws = valid_lines.clone();
    bad_irws[4] = "  350";
    assert!(matches!(
        parse_jukkr_asa_potential(&(bad_irws.join("\n") + "\n")),
        Err(JukkrPotentialError::InvalidFormat(_))
    ));

    // 10. Reject RWS vs B*(exp(A*(IRWS-1))-1) mismatch.
    let mut bad_rws = valid_lines;
    bad_rws[3] = "   3.1000000      0.634400000000000      0.682400000000000";
    assert!(matches!(
        parse_jukkr_asa_potential(&(bad_rws.join("\n") + "\n")),
        Err(JukkrPotentialError::InvalidFormat(_))
    ));
}

#[test]
fn frozen_pure_ag_potential_schema_and_optional_env_file_roundtrip() {
    // 1. Offline pure-Ag-shaped checkpoint (Z=47, a=7.5967 Bohr, 501-pt log mesh, 12 Dirac shells
    //    1s1/2..4p3/2 -> exact 8 non-SO (n, l) cards [0,0,1,0,1,2,0,1] totaling 36 e-).
    let alat_ag = 7.5967_f64;
    let r_ws_ag = r_ws_for_fcc_a(alat_ag);
    let r_ag = log_mesh(1e-5, r_ws_ag, 501);
    let v_ag = screened_coulomb_v_in(&r_ag, 47.0, 1.85);
    let ag_state = make_pure_state(
        "Ag",
        47.0,
        36.0,
        11.0,
        r_ag.clone(),
        v_ag.clone(),
        0.268_768_022,
        -0.343_509_939,
        true,
    );
    let ag_shells = vec![
        (1, -1),
        (2, -1),
        (2, 1),
        (2, -2),
        (3, -1),
        (3, 1),
        (3, -2),
        (3, 2),
        (3, -3),
        (4, -1),
        (4, 1),
        (4, -2),
    ];
    let fp_ag = make_fingerprint(ag_shells);
    let mut opts = JukkrAsaExportOptions::for_fcc_alat(alat_ag);
    opts.core_eigenvalues_abs_ha = Some(ag_12_dirac_eigs_abs_ha());

    let bundle = export_baandi_checkpoint_to_jukkr_asa(&ag_state, &fp_ag, &opts)
        .expect("export offline pure-Ag-shaped checkpoint");
    assert_eq!(bundle.potential.header.z_atom, 47.0);
    assert_eq!(bundle.potential.header.ncore, 8);
    assert_eq!(
        bundle
            .potential
            .header
            .core_cards
            .iter()
            .map(|c| c.lcore)
            .collect::<Vec<_>>(),
        vec![0, 0, 1, 0, 1, 2, 0, 1]
    );
    assert!(
        bundle.receipt.roundtrip_ascii_max_abs_err_ha < 1e-8,
        "Ag 4D20.12 ASCII round-trip error exceeded 1e-8 Ha: {:.3e}",
        bundle.receipt.roundtrip_ascii_max_abs_err_ha
    );
    assert!(
        (bundle.receipt.exported_rmt_touch_bohr - alat_ag / (2.0 * std::f64::consts::SQRT_2)).abs()
            < 1e-12
    );
    assert_eq!(bundle.receipt.exported_potential_sha256.len(), 64);

    let parsed = parse_jukkr_asa_potential(&bundle.ascii).expect("parse Ag JuKKR ASCII");
    let recon = reconstruct_baandi_potential(&parsed, 0.0, Some((&r_ag, &v_ag)))
        .expect("reconstruct Ag BAANDI potential");
    assert_eq!(recon.r_bohr.len(), DEFAULT_JUKKR_IRWS - 1);
    assert!((recon.measured_nuclear_cusp_ha_bohr + 47.0).abs() < 1e-3);

    // 2. Optional live check against a converged pure Ag checkpoint
    //    when BAANDI_TEST_FROZEN_AG_CHECKPOINT is supplied during external verification.
    if let Ok(ckpt_env) = std::env::var("BAANDI_TEST_FROZEN_AG_CHECKPOINT") {
        let ckpt_path = Path::new(&ckpt_env);
        assert!(
            ckpt_path.is_file(),
            "BAANDI_TEST_FROZEN_AG_CHECKPOINT does not exist: {}",
            ckpt_path.display()
        );
        let live_opts = JukkrAsaExportOptions::for_fcc_alat(alat_ag);
        let live_bundle = export_baandi_checkpoint_file_to_jukkr_asa(ckpt_path, live_opts)
            .expect("export live frozen pure Ag checkpoint via solve_dirac_core_shells");
        assert_eq!(live_bundle.potential.header.z_atom, 47.0);
        assert_eq!(live_bundle.potential.header.ncore, 8);
        assert_eq!(
            live_bundle
                .potential
                .header
                .core_cards
                .iter()
                .map(|c| c.lcore)
                .collect::<Vec<_>>(),
            vec![0, 0, 1, 0, 1, 2, 0, 1]
        );
        assert!(live_bundle.receipt.source_checkpoint_sha256.is_some());
        assert!(live_bundle.receipt.source_payload_sha256.is_some());
        assert!(
            live_bundle
                .receipt
                .source_physics_fingerprint_sha256
                .is_some()
        );
        assert!(
            live_bundle.receipt.roundtrip_ascii_max_abs_err_ha < 1e-8,
            "live Ag 4D20.12 ASCII round-trip error exceeded 1e-8 Ha: {:.3e}",
            live_bundle.receipt.roundtrip_ascii_max_abs_err_ha
        );
        assert!(
            live_bundle.receipt.roundtrip_resample_rms_err_ha < 1e-4,
            "live Ag resample RMS error too large: {:.3e}",
            live_bundle.receipt.roundtrip_resample_rms_err_ha
        );
        let live_parsed =
            parse_jukkr_asa_potential(&live_bundle.ascii).expect("parse live Ag JuKKR ASCII");
        let live_recon =
            reconstruct_baandi_potential(&live_parsed, 0.0, None).expect("reconstruct live Ag");
        assert_eq!(live_recon.r_bohr.len(), DEFAULT_JUKKR_IRWS - 1);
        assert!((live_recon.measured_nuclear_cusp_ha_bohr + 47.0).abs() < 1e-3);
        println!(
            "LIVE_FROZEN_AG_JUKKR_ROUNDTRIP_PASS ckpt_sha={} pot_sha={} ncore={} ascii_err={:.3e} resample_rms={:.3e}",
            live_bundle
                .receipt
                .source_checkpoint_sha256
                .as_deref()
                .unwrap_or(""),
            live_bundle.receipt.exported_potential_sha256,
            live_bundle.receipt.exported_ncore,
            live_bundle.receipt.roundtrip_ascii_max_abs_err_ha,
            live_bundle.receipt.roundtrip_resample_rms_err_ha
        );
    }
}
