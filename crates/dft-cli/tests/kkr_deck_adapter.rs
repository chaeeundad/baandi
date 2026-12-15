//! Clean-room tests for Week-2 KKR deck & stock potential adapter (Issue #221, W2-3).
//!
//! All core assertions use synthetic analytic fixtures so CI runs with zero
//! external files and zero material solver execution.

use std::fmt::Write as _;

use dft_cli::kkr_deck_adapter::{
    CompatibilityGapCategory, CompatibilityGapCode, DeckAdapterError, RadialResamplingPolicy,
    StockSpinProjectionPolicy, parse_kkr_deck_preflight, parse_stock_mt_potential,
    project_stock_potential_nonmagnetic, resample_log_radial_grid,
};
use dft_physics::kkr::conventions::ha_to_ry;

/// Build a synthetic fixed-width Fortran ASCII `*_mt_v` byte buffer matching the
/// 4E20.13 / 4D20.13 stock layout (glued negative numbers, no spaces between negative fields).
#[allow(clippy::too_many_arguments)]
fn build_synthetic_stock_mt_bytes(
    z_atom: f64,
    x_start: f64,
    x_end: f64,
    jmt: usize,
    split_v_ha: f64,
    use_fortran_d: bool,
    label_trailing_nuls: usize,
    inject_numeric_nul: bool,
) -> Vec<u8> {
    let h = (x_end - x_start) / ((jmt - 1) as f64);
    let exp_char = if use_fortran_d { 'D' } else { 'E' };
    let fmt_val = |v: f64| -> String {
        let s = format!("{v:20.13E}");
        if use_fortran_d {
            s.replace('E', "D")
        } else {
            s
        }
    };

    let mut out = Vec::<u8>::new();
    let header = format!(
        " nspin   vdif :::::: Synthetic stock test potential\n    2   0.0000000000000{exp_char}+00\n"
    );
    out.extend_from_slice(header.as_bytes());

    for spin in 0..2 {
        let sign = if spin == 0 { 0.5 } else { -0.5 };
        let title = format!(
            " SYNTH: A z = {z_atom:.1} spin {}\n",
            if spin == 0 { "up" } else { "dn" }
        );
        out.extend_from_slice(title.as_bytes());
        let meta = format!("  {z_atom:5.1}  6.50000  10.  {}\n", fmt_val(0.75).trim());
        out.extend_from_slice(meta.as_bytes());
        let grid_hdr = if use_fortran_d {
            // Single jmt column (matching Ni_mt_v style).
            format!(
                "                 {} {} {jmt:5}\n",
                fmt_val(x_start).trim(),
                fmt_val(x_end).trim()
            )
        } else {
            // jmt + jws columns (matching Cr_mt_v style).
            format!(
                "                 {} {} {jmt:5} {jmt:5}\n",
                fmt_val(x_start).trim(),
                fmt_val(x_end).trim()
            )
        };
        out.extend_from_slice(grid_hdr.as_bytes());

        // r * V(r) in Ry * Bohr: smooth screened Coulomb V(r) = -(Z/r) * exp(-0.8 r) + sign * split_v_ha.
        let mut rv_vals = Vec::with_capacity(jmt);
        let mut rho_tot = Vec::with_capacity(jmt);
        let mut rho_core = Vec::with_capacity(jmt);
        for j in 0..jmt {
            let r = if j + 1 == jmt {
                x_end.exp()
            } else {
                (x_start + (j as f64) * h).exp()
            };
            let v_ha = -(z_atom / r) * (-0.8 * r).exp() + sign * split_v_ha;
            rv_vals.push(ha_to_ry(r * v_ha));
            rho_tot.push(0.5 * z_atom * r * r * (-2.0 * r).exp() + 0.01 * sign * split_v_ha.abs());
            rho_core.push(0.25 * z_atom * r * r * (-4.0 * r).exp());
        }

        for (chunk_idx, chunk) in rv_vals.chunks(4).enumerate() {
            let mut line = String::new();
            for &v in chunk {
                let _ = write!(line, "{}", fmt_val(v));
            }
            if inject_numeric_nul && spin == 0 && chunk_idx == 1 {
                let mut bytes = line.into_bytes();
                bytes[5] = 0u8;
                out.extend_from_slice(&bytes);
                out.push(b'\n');
            } else {
                out.extend_from_slice(line.as_bytes());
                out.push(b'\n');
            }
        }

        let mtz_line = format!(
            "                                    {}  muffin-tin zero\n",
            fmt_val(0.0).trim()
        );
        out.extend_from_slice(mtz_line.as_bytes());

        let rho1_hdr = format!(" {jmt:4} {}\n", fmt_val(5.0).trim());
        out.extend_from_slice(rho1_hdr.as_bytes());
        for chunk in rho_tot.chunks(4) {
            let mut line = String::new();
            for &v in chunk {
                let _ = write!(line, "{}", fmt_val(v));
            }
            out.extend_from_slice(line.as_bytes());
            out.push(b'\n');
        }

        let core_hdr = format!("    2 {jmt:4}\n");
        out.extend_from_slice(core_hdr.as_bytes());

        let core_lines = [
            "    1    0   -1  -420.50000  ",
            "    2    0   -1   -45.25000  ",
        ];
        for prefix in core_lines {
            out.extend_from_slice(prefix.as_bytes());
            if label_trailing_nuls > 0 {
                out.extend(std::iter::repeat_n(0u8, label_trailing_nuls));
            } else {
                out.extend_from_slice(b"core state");
            }
            out.push(b'\n');
        }

        for chunk in rho_core.chunks(4) {
            let mut line = String::new();
            for &v in chunk {
                let _ = write!(line, "{}", fmt_val(v));
            }
            out.extend_from_slice(line.as_bytes());
            out.push(b'\n');
        }
    }

    out
}

#[test]
fn stock_parser_zero_split_and_explicit_spin_projection_policies() {
    // 1. Zero-split nspin=2 passes under default RejectSplitChannels.
    let zero_bytes = build_synthetic_stock_mt_bytes(24.0, -10.5, 0.85, 101, 0.0, false, 0, false);
    let zero_stock = parse_stock_mt_potential(&zero_bytes).expect("parse zero-split stock");
    assert_eq!(zero_stock.nspin, 2);
    assert_eq!(zero_stock.sanitized_label_nul_bytes, 0);
    assert_eq!(zero_stock.channels[0].jmt, 101);
    assert!((zero_stock.channels[0].measured_cusp_ha_bohr + 24.0).abs() < 1e-4);
    assert!((zero_stock.channels[0].core_states[0].eigenvalue_ha - (-210.25)).abs() < 1e-12);

    let proj_zero =
        project_stock_potential_nonmagnetic(&zero_stock, StockSpinProjectionPolicy::default())
            .expect("zero-split passes default RejectSplitChannels");
    assert!(proj_zero.audit.zero_split);
    assert_eq!(proj_zero.audit.max_abs_v_diff_ha, 0.0);

    // 2. Split nspin=2 (1e-2 Ha) FAILS CLOSED under default RejectSplitChannels.
    let split_bytes = build_synthetic_stock_mt_bytes(28.0, -10.5, 0.90, 101, 1e-2, true, 5, false);
    let split_stock = parse_stock_mt_potential(&split_bytes).expect("parse split stock");
    assert_eq!(split_stock.sanitized_label_nul_bytes, 20); // 2 channels * 2 states * 5 NULs

    let err =
        project_stock_potential_nonmagnetic(&split_stock, StockSpinProjectionPolicy::default())
            .expect_err("split nspin=2 MUST fail closed under RejectSplitChannels");
    let expected_rv_diff = 0.90_f64.exp() * 1e-2;
    match err {
        DeckAdapterError::SplitSpinChannelRejected {
            max_abs_v_diff_ha,
            max_abs_rv_diff_ha_bohr,
            split_tol_ha,
        } => {
            // Fixed-width 20.13D on r*V ~ -56 rounds by ~1e-12, amplified by 1/r_0 ~ 4e4 at r_0=2.75e-5.
            assert!(
                (max_abs_v_diff_ha - 1e-2).abs() < 1e-6,
                "max_abs_v_diff_ha={max_abs_v_diff_ha}"
            );
            assert!(
                (max_abs_rv_diff_ha_bohr - expected_rv_diff).abs() < 1e-10,
                "max_abs_rv_diff_ha_bohr={max_abs_rv_diff_ha_bohr} vs {expected_rv_diff}"
            );
            assert!((split_tol_ha - 1e-12).abs() < 1e-15);
        }
        other => panic!("unexpected error variant: {other:?}"),
    }

    // 3. Explicit opt-in policies succeed and record exact audit metadata.
    let avg = project_stock_potential_nonmagnetic(
        &split_stock,
        StockSpinProjectionPolicy::ExplicitUnpolarizedAverage,
    )
    .expect("ExplicitUnpolarizedAverage succeeds");
    assert!(!avg.audit.zero_split);
    assert!((avg.audit.max_abs_v_diff_ha - 1e-2).abs() < 1e-6);
    assert!((avg.audit.max_abs_rv_diff_ha_bohr - expected_rv_diff).abs() < 1e-10);
    assert_eq!(
        avg.audit.policy_applied,
        StockSpinProjectionPolicy::ExplicitUnpolarizedAverage
    );

    let up =
        project_stock_potential_nonmagnetic(&split_stock, StockSpinProjectionPolicy::SelectSpinUp)
            .expect("SelectSpinUp succeeds");
    let dn = project_stock_potential_nonmagnetic(
        &split_stock,
        StockSpinProjectionPolicy::SelectSpinDown,
    )
    .expect("SelectSpinDown succeeds");
    for j in 0..up.v_total_ha.len() {
        let mid_rv = 0.5 * (up.r_times_v_ha[j] + dn.r_times_v_ha[j]);
        assert!((avg.r_times_v_ha[j] - mid_rv).abs() < 1e-14);
        let mid = 0.5 * (up.v_total_ha[j] + dn.v_total_ha[j]);
        assert!((avg.v_total_ha[j] - mid).abs() <= 1e-12 * (1.0 + mid.abs()));
        let rv_diff = up.r_times_v_ha[j] - dn.r_times_v_ha[j];
        assert!((rv_diff - up.r_bohr[j] * 1e-2).abs() < 1e-10);
        if up.r_bohr[j] >= 0.05 {
            assert!(((up.v_total_ha[j] - dn.v_total_ha[j]) - 1e-2).abs() < 1e-10);
        }
    }
}

#[test]
fn strict_nul_hygiene_rejects_numeric_nuls_and_audits_label_nuls() {
    // Trailing label NULs allowed and counted accurately.
    let ok_bytes = build_synthetic_stock_mt_bytes(28.0, -10.5, 0.90, 41, 0.0, true, 5, false);
    let parsed = parse_stock_mt_potential(&ok_bytes).expect("label trailing NULs allowed");
    assert_eq!(parsed.sanitized_label_nul_bytes, 20);

    // Embedded NUL inside numeric r*V data line FAILS CLOSED.
    let bad_bytes = build_synthetic_stock_mt_bytes(28.0, -10.5, 0.90, 41, 0.0, true, 0, true);
    let err = parse_stock_mt_potential(&bad_bytes).expect_err("numeric NUL MUST fail closed");
    assert!(matches!(
        err,
        DeckAdapterError::EmbeddedNulInNumericData { .. }
    ));

    // Embedded NUL inside numeric prefix of core-state line FAILS CLOSED.
    let mut bad_core = build_synthetic_stock_mt_bytes(28.0, -10.5, 0.90, 41, 0.0, true, 0, false);
    let needle = b"-420.50000";
    let pos = bad_core
        .windows(needle.len())
        .position(|w| w == needle)
        .expect("locate core eigenvalue");
    bad_core[pos + 3] = 0u8;
    let err2 = parse_stock_mt_potential(&bad_core).expect_err("core numeric NUL MUST fail closed");
    assert!(matches!(
        err2,
        DeckAdapterError::EmbeddedNulInNumericData { .. }
    ));
}

#[test]
fn cubic_log_grid_resampling_accuracy_and_radius_deficit_policy() {
    let z = 24.0;
    let x_start = -11.0;
    let r_src_max = 2.60_f64;
    let bytes =
        build_synthetic_stock_mt_bytes(z, x_start, r_src_max.ln(), 501, 0.0, false, 0, false);
    let stock = parse_stock_mt_potential(&bytes).unwrap();
    let proj =
        project_stock_potential_nonmagnetic(&stock, StockSpinProjectionPolicy::default()).unwrap();

    // 1. Resample strictly inside stock_r_max (501 -> 1001): cubic r*V(r) accuracy < 1e-10.
    let target_in = 2.50_f64;
    let resampled =
        resample_log_radial_grid(&proj, target_in, 1001, RadialResamplingPolicy::default())
            .expect("interior resampling passes RejectRadiusDeficit");
    assert_eq!(resampled.r_bohr.len(), 1001);
    assert!(!resampled.resampling_audit.extrapolation_applied);
    assert_eq!(resampled.resampling_audit.extended_points, 0);

    let mut max_rv_err = 0.0_f64;
    for (&r, &rv) in resampled.r_bohr.iter().zip(resampled.r_times_v_ha.iter()) {
        let exact_rv = -z * (-0.8 * r).exp();
        max_rv_err = max_rv_err.max((rv - exact_rv).abs());
    }
    assert!(
        max_rv_err < 1e-10,
        "cubic log-grid r*V(r) interpolation error too large: {max_rv_err:.3e}"
    );
    assert!((resampled.resampling_audit.preserved_cusp_ha_bohr + z).abs() < 1e-5);

    // Pathway A conversion validates cleanly.
    let common = resampled
        .to_common_muffin_tin(2)
        .expect("convert resampled potential to CommonMuffinTinPotential");
    assert!((common.r_mt_bohr() - target_in).abs() < 1e-12);

    // 2. Radius deficit (target R_WS = 2.80 > stock 2.60) FAILS CLOSED under RejectRadiusDeficit.
    let target_out = 2.80_f64;
    let err = resample_log_radial_grid(&proj, target_out, 1001, RadialResamplingPolicy::default())
        .expect_err("radius deficit MUST fail closed under RejectRadiusDeficit");
    match err {
        DeckAdapterError::RadiusDeficitRejected {
            stock_r_max_bohr,
            target_r_ws_bohr,
            ..
        } => {
            assert!((stock_r_max_bohr - r_src_max).abs() < 1e-12);
            assert!((target_r_ws_bohr - target_out).abs() < 1e-12);
        }
        other => panic!("unexpected error variant: {other:?}"),
    }

    // 3. Explicit opt-in constant boundary extension succeeds and flags provenance explicitly.
    let ext = resample_log_radial_grid(
        &proj,
        target_out,
        1001,
        RadialResamplingPolicy::ExplicitConstantBoundaryExtension,
    )
    .expect("ExplicitConstantBoundaryExtension succeeds");
    assert!(ext.resampling_audit.extrapolation_applied);
    assert!(ext.resampling_audit.extended_points > 0);
    assert!((ext.resampling_audit.radius_deficit_bohr - (target_out - r_src_max)).abs() < 1e-12);
    let v_end_src = *proj.v_total_ha.last().unwrap();
    assert!((*ext.v_total_ha.last().unwrap() - v_end_src).abs() < 1e-12);
    assert_eq!(*ext.n_core_r.last().unwrap(), 0.0);
}

#[test]
fn deck_preflight_separates_native_executable_from_upstream_equivalence() {
    let pos_text = r#"
6.6934
# Bravais lattice
  0.5 0.5 0.0
  0.0 0.5 0.5
  0.5 0.0 0.5
# Atomic position data
CPA 0.0 0.0 0.0 A 0.90 B 0.10
"#;

    // 1. Negative (policy missing): LDA Type=1 + scalar-rel + Dirac core + CPA charge corr + Broyden + 20^3 special-k.
    let policy_missing_deck = r#"
Text Identification        ::  SyntheticPolicyMissing
Default Potential Input File Name :: pot_a, pot_b
No. Iterations (> 0)       ::  300
Method of SCF Calculation  ::  3
Temperature Parameter (K)  ::  0.000
Val. Electron Rel (>= 0)   ::  1
Core Electron Rel (>= 0)   ::  1
Potential Type (>= 0)      ::  1
Exch-Corr. LDA Type (>= 0) ::  1
Read E-mesh from emeshs.inp :: 0
No. Energy Grids           ::  32
Real Axis Bottom, erbot    ::  -0.50
Spin Index Param (>= 1)    ::  1
Default Lmax-T matrix      ::  4
Default No. Rad Points ndivin :: 1001
Scheme to Generate K (>=0) ::  0
Kx, Ky, Kz Division (> 0)  ::  20  20  20
Symmetrize BZ Integration  ::  1
Include CPA/SRO Charge Correction :: 1
Mixing Algorithm           ::  2
Effective Medium Mixing Scheme :: 2
Effective Medium Mixing eSwitch Value :: 0.01
"#;

    let mut pf =
        parse_kkr_deck_preflight(policy_missing_deck, pos_text).expect("parse policy missing deck");
    assert!(!pf.native_executable);
    assert!(!pf.upstream_equivalence_confirmed);
    assert!(!pf.compatible);
    assert!(!pf.is_supported());
    assert!((pf.energy_origin.erbot_ha - (-0.25)).abs() < 1e-15);
    assert!((pf.r_ws_bohr - 2.615_756_1).abs() < 1e-5);
    assert!(pf.xc.vwn_variant_unspecified);

    // Only VwnVariantAmbiguous blocks native_executable before stock audit.
    assert_eq!(pf.native_blocking_gaps.len(), 1);
    assert_eq!(
        pf.native_blocking_gaps[0].code,
        CompatibilityGapCode::VwnVariantAmbiguous
    );
    assert_eq!(
        pf.native_blocking_gaps[0].category,
        CompatibilityGapCategory::PolicySelectionRequired
    );

    let upstream_codes: Vec<CompatibilityGapCode> = pf
        .upstream_equivalence_gaps
        .iter()
        .map(|g| g.code)
        .collect();
    assert!(
        upstream_codes
            .contains(&CompatibilityGapCode::ScalarRelativisticValenceUpstreamUnconfirmed)
    );
    assert!(
        upstream_codes.contains(&CompatibilityGapCode::DiracCoreConfinementUpstreamUnconfirmed)
    );
    assert!(
        upstream_codes.contains(&CompatibilityGapCode::CpaChargeCorrectionConventionUnconfirmed)
    );
    assert!(upstream_codes.contains(&CompatibilityGapCode::SpecialKMeshShiftUnspecified));
    assert!(upstream_codes.contains(&CompatibilityGapCode::ContourQuadratureUnconfirmed));
    assert!(upstream_codes.contains(&CompatibilityGapCode::BroydenMixingUpstreamUnconfirmed));
    assert!(
        pf.upstream_equivalence_gaps
            .iter()
            .all(|g| g.category == CompatibilityGapCategory::UpstreamEquivalenceUnconfirmed)
    );

    // Zero stale "*not_wired*" codes anywhere in serialized output.
    let serialized = serde_json::to_string(&pf).unwrap();
    assert!(
        !serialized.contains("not_wired"),
        "stale not_wired code found: {serialized}"
    );

    let err = pf
        .require_supported()
        .expect_err("blocked deck MUST fail closed");
    assert!(matches!(err, DeckAdapterError::UnsupportedDeck(_)));

    // Auditing a split stock potential records StockSpinChannelSplit (PolicySelectionRequired) and fails closed.
    let split_bytes = build_synthetic_stock_mt_bytes(28.0, -10.5, 0.90, 51, 2e-2, true, 5, false);
    let split_stock = parse_stock_mt_potential(&split_bytes).unwrap();
    let audit_err = pf
        .audit_stock_potentials(
            &[("A", &split_stock)],
            StockSpinProjectionPolicy::default(),
            RadialResamplingPolicy::default(),
        )
        .expect_err("split stock MUST fail closed in preflight audit");
    assert!(matches!(
        audit_err,
        DeckAdapterError::SplitSpinChannelRejected { .. }
    ));
    assert!(!pf.native_executable);
    assert!(pf.native_blocking_gaps.iter().any(|g| {
        g.code == CompatibilityGapCode::StockSpinChannelSplit
            && g.category == CompatibilityGapCategory::PolicySelectionRequired
    }));

    // 2. Mixed (natively executable with opt-in policies supplied, upstream equivalence still unconfirmed).
    let mixed_deck = policy_missing_deck.replace(
        "Exch-Corr. LDA Type (>= 0) ::  1",
        "Exch-Corr. LDA Type (>= 0) ::  lda_vwn5",
    );
    let mut mixed_pf = parse_kkr_deck_preflight(&mixed_deck, pos_text).expect("parse mixed deck");
    mixed_pf
        .audit_stock_potentials(
            &[("A", &split_stock)],
            StockSpinProjectionPolicy::ExplicitUnpolarizedAverage,
            RadialResamplingPolicy::ExplicitConstantBoundaryExtension,
        )
        .expect("explicit opt-in stock policies succeed");
    assert!(mixed_pf.native_executable);
    assert!(mixed_pf.is_native_executable());
    assert!(mixed_pf.native_blocking_gaps.is_empty());
    assert!(!mixed_pf.upstream_equivalence_confirmed);
    assert!(!mixed_pf.compatible);
    assert!(!mixed_pf.is_supported());
    assert!(!mixed_pf.upstream_equivalence_gaps.is_empty());
    assert!(mixed_pf.require_supported().is_err());

    // 3. Negative (truly unsupported native physics: Val. Rel=2, Spin Index=2, Potential Type=3).
    let native_unsupported_deck = r#"
Text Identification        ::  SyntheticNativeUnsupported
Method of SCF Calculation  ::  5
Temperature Parameter (K)  ::  300.0
Val. Electron Rel (>= 0)   ::  2
Core Electron Rel (>= 0)   ::  0
Potential Type (>= 0)      ::  3
Exch-Corr. LDA Type (>= 0) ::  pbe
Read E-mesh from emeshs.inp :: 0
No. Energy Grids           ::  16
Real Axis Bottom, erbot    ::  -0.40
Spin Index Param (>= 1)    ::  2
Default Lmax-T matrix      ::  2
Default No. Rad Points ndivin :: 101
Scheme to Generate K (>=0) ::  0
Kx, Ky, Kz Division (> 0)  ::  4 4 4
Symmetrize BZ Integration  ::  1
Explicit K-mesh Shift      ::  0.0 0.0 0.0
Explicit Contour Quadrature :: semicircle_gauss_legendre
Include CPA/SRO Charge Correction :: 0
"#;
    let bad_pf = parse_kkr_deck_preflight(native_unsupported_deck, pos_text)
        .expect("parse native unsupported deck");
    assert!(!bad_pf.native_executable);
    assert!(!bad_pf.upstream_equivalence_confirmed);
    assert!(!bad_pf.compatible);
    let native_codes: Vec<CompatibilityGapCode> =
        bad_pf.native_blocking_gaps.iter().map(|g| g.code).collect();
    assert!(native_codes.contains(&CompatibilityGapCode::UnsupportedScfMethod));
    assert!(native_codes.contains(&CompatibilityGapCode::UnsupportedPotentialType));
    assert!(native_codes.contains(&CompatibilityGapCode::UnsupportedSpinMode));
    assert!(native_codes.contains(&CompatibilityGapCode::FullyRelativisticValenceUnsupported));
    assert!(native_codes.contains(&CompatibilityGapCode::UnsupportedXcFunctional));
    assert!(native_codes.contains(&CompatibilityGapCode::FiniteTemperatureContourUnsupported));
    assert!(
        bad_pf
            .native_blocking_gaps
            .iter()
            .all(|g| g.category == CompatibilityGapCategory::NativeUnsupported)
    );

    // 4. Positive (clean non-relativistic PZ81 & VWN5 baseline decks with explicit known conventions).
    for xc_spec in ["2", "lda_vwn5"] {
        let clean_deck = format!(
            r#"
Text Identification        ::  CleanBaseline
No. Iterations (> 0)       ::  50
Method of SCF Calculation  ::  2
Temperature Parameter (K)  ::  0.000
Val. Electron Rel (>= 0)   ::  0
Core Electron Rel (>= 0)   ::  0
Potential Type (>= 0)      ::  1
Exch-Corr. LDA Type (>= 0) ::  {xc_spec}
Read E-mesh from emeshs.inp :: 0
No. Energy Grids           ::  16
Real Axis Bottom, erbot    ::  -0.40
Spin Index Param (>= 1)    ::  1
Default Lmax-T matrix      ::  2
Default No. Rad Points ndivin :: 201
Scheme to Generate K (>=0) ::  0
Kx, Ky, Kz Division (> 0)  ::  4 4 4
Symmetrize BZ Integration  ::  1
Explicit K-mesh Shift      ::  0.0 0.0 0.0
Explicit Contour Quadrature :: semicircle_gauss_legendre
Include CPA/SRO Charge Correction :: 0
"#
        );
        let clean_pf = parse_kkr_deck_preflight(&clean_deck, pos_text).expect("parse clean deck");
        assert!(
            clean_pf.native_executable
                && clean_pf.upstream_equivalence_confirmed
                && clean_pf.compatible
                && clean_pf.is_supported(),
            "expected 0 gaps for xc={xc_spec}, got: {:?}",
            clean_pf.blocking_gaps
        );
        assert!(clean_pf.native_blocking_gaps.is_empty());
        assert!(clean_pf.upstream_equivalence_gaps.is_empty());
        clean_pf.require_supported().expect("clean deck supported");
    }
}

#[allow(clippy::too_many_arguments)]
fn build_synthetic_stock_mt_bytes_custom(
    nspin: usize,
    z_atom: f64,
    x_start: f64,
    x_end: f64,
    jmt: usize,
    jws: usize,
    n_rho1: usize,
    n_rho2_per_spin: &[usize],
    split_v_ha: f64,
    truncate_rho2_by: usize,
    trailing_line: Option<&str>,
) -> Vec<u8> {
    assert_eq!(n_rho2_per_spin.len(), nspin);
    let h = (x_end - x_start) / ((jmt - 1) as f64);
    let fmt_val = |v: f64| -> String { format!("{v:20.13E}") };

    let mut out = Vec::<u8>::new();
    let header = format!(
        " nspin   vdif :::::: Synthetic n_rho2 test potential\n  {nspin:3}   0.0000000000000E+00\n"
    );
    out.extend_from_slice(header.as_bytes());

    for (spin, &n_rho2) in n_rho2_per_spin.iter().enumerate() {
        let sign = if nspin == 1 {
            0.0
        } else if spin == 0 {
            0.5
        } else {
            -0.5
        };
        let title = format!(" SYNTH: Z={z_atom:.1} spin {spin}\n");
        out.extend_from_slice(title.as_bytes());
        let meta = format!("  {z_atom:5.1}  2.75772  28.  {}\n", fmt_val(0.46).trim());
        out.extend_from_slice(meta.as_bytes());
        let grid_hdr = format!(
            "                 {} {} {jmt:5} {jws:5}\n",
            fmt_val(x_start).trim(),
            fmt_val(x_end).trim()
        );
        out.extend_from_slice(grid_hdr.as_bytes());

        let mut rv_vals = Vec::with_capacity(jmt);
        for j in 0..jmt {
            let r = if j + 1 == jmt {
                x_end.exp()
            } else {
                (x_start + (j as f64) * h).exp()
            };
            let v_ha = -(z_atom / r) * (-0.8 * r).exp() + sign * split_v_ha;
            rv_vals.push(ha_to_ry(r * v_ha));
        }
        for chunk in rv_vals.chunks(4) {
            let mut line = String::new();
            for &v in chunk {
                let _ = write!(line, "{}", fmt_val(v));
            }
            out.extend_from_slice(line.as_bytes());
            out.push(b'\n');
        }

        let mtz_line = format!(
            "                                    {}  muffin-tin zero\n",
            fmt_val(0.0).trim()
        );
        out.extend_from_slice(mtz_line.as_bytes());

        let rho1_hdr = format!(" {n_rho1:4} {}\n", fmt_val(11.0).trim());
        out.extend_from_slice(rho1_hdr.as_bytes());
        let rho1_vals: Vec<f64> = (0..n_rho1)
            .map(|j| {
                let r = (x_start + (j as f64) * h).exp();
                0.5 * z_atom * r * r * (-2.0 * r).exp()
            })
            .collect();
        for chunk in rho1_vals.chunks(4) {
            let mut line = String::new();
            for &v in chunk {
                let _ = write!(line, "{}", fmt_val(v));
            }
            out.extend_from_slice(line.as_bytes());
            out.push(b'\n');
        }

        let core_hdr = format!("    2 {n_rho2:4}\n");
        out.extend_from_slice(core_hdr.as_bytes());
        out.extend_from_slice(b"    1    0   -1  -1850.50000  core 1s\n");
        out.extend_from_slice(b"    2    0   -1   -275.25000  core 2s\n");

        if n_rho2 > 0 {
            let emit_count = n_rho2.saturating_sub(truncate_rho2_by);
            let rho2_vals: Vec<f64> = (0..emit_count)
                .map(|j| {
                    let r = (x_start + (j as f64) * h).exp();
                    0.25 * z_atom * r * r * (-4.0 * r).exp()
                })
                .collect();
            for chunk in rho2_vals.chunks(4) {
                let mut line = String::new();
                for &v in chunk {
                    let _ = write!(line, "{}", fmt_val(v));
                }
                out.extend_from_slice(line.as_bytes());
                out.push(b'\n');
            }
        }
    }

    if let Some(extra) = trailing_line {
        out.extend_from_slice(extra.as_bytes());
        out.push(b'\n');
    }
    out
}

#[test]
fn lawful_n_rho2_zero_synthetic_preflight_preserves_deck_rejections() {
    let r_mt = 2.75_f64;
    let bytes = build_synthetic_stock_mt_bytes_custom(
        1,
        47.0,
        -10.5,
        r_mt.ln(),
        51,
        60,
        60,
        &[0],
        0.0,
        0,
        None,
    );
    let stock = parse_stock_mt_potential(&bytes).expect("lawful n_rho2==0 potential must parse");
    assert_eq!(stock.nspin, 1);
    assert_eq!(stock.channels[0].jmt, 51);
    assert_eq!(stock.channels[0].jws, 60);
    assert_eq!(stock.channels[0].n_rho2, 0);
    assert!(!stock.channels[0].rho2_present);
    assert!(
        stock.channels[0].rho2_core_4pir2.is_empty(),
        "n_rho2==0 must never fabricate rho2_core_4pir2"
    );

    let proj = project_stock_potential_nonmagnetic(&stock, StockSpinProjectionPolicy::default())
        .expect("nspin=1 n_rho2==0 projects cleanly");
    assert_eq!(proj.n_rho2, 0);
    assert!(!proj.rho2_present);
    assert!(proj.rho_core_4pir2.is_empty());
    assert_eq!(proj.audit.n_rho2, 0);
    assert!(!proj.audit.rho2_present);

    // Radius deficit still fails closed under default RejectRadiusDeficit.
    let target_r_ws = 2.968_762_f64;
    let deficit_err =
        resample_log_radial_grid(&proj, target_r_ws, 101, RadialResamplingPolicy::default())
            .expect_err("radius deficit MUST still fail closed when n_rho2==0");
    assert!(matches!(
        deficit_err,
        DeckAdapterError::RadiusDeficitRejected { .. }
    ));

    // Explicit opt-in extension succeeds without fabricating n_core_r.
    let ext = resample_log_radial_grid(
        &proj,
        target_r_ws,
        101,
        RadialResamplingPolicy::ExplicitConstantBoundaryExtension,
    )
    .expect("explicit boundary extension succeeds");
    assert_eq!(ext.n_rho2, 0);
    assert!(!ext.rho2_present);
    assert!(
        ext.n_core_r.is_empty(),
        "resampling n_rho2==0 must not fabricate n_core_r"
    );

    // End-to-end CLI `baandi kkr-preflight` (stdout-only, zero output files) emits a full
    // structured report AND still fails closed with exit 2 and all genuine deck rejections.
    let unique = format!(
        "baandi-nrho2-preflight-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let dir = std::env::temp_dir().join(unique);
    std::fs::create_dir_all(&dir).expect("create temp deck dir");

    let pos_text = "7.5967\n  0.5 0.5 0.0\n  0.0 0.5 0.5\n  0.5 0.0 0.5\nAg 0.0 0.0 0.0\n";
    let i_new_text = r#"
Text Identification        ::  SyntheticAgNoRho2
Default Potential Input File Name :: Ag_mt_v
No. Iterations (> 0)       ::  300
Method of SCF Calculation  ::  3
Temperature Parameter (K)  ::  0.000
Val. Electron Rel (>= 0)   ::  1
Core Electron Rel (>= 0)   ::  1
Potential Type (>= 0)      ::  1
Exch-Corr. LDA Type (>= 0) ::  1
Read E-mesh from emeshs.inp :: 0
No. Energy Grids           ::  32
Real Axis Bottom, erbot    ::  -0.50
Spin Index Param (>= 1)    ::  1
Default Lmax-T matrix      ::  4
Default No. Rad Points ndivin :: 1001
Scheme to Generate K (>=0) ::  0
Kx, Ky, Kz Division (> 0)  ::  20  20  20
Symmetrize BZ Integration  ::  1
Include CPA/SRO Charge Correction :: 1
Mixing Algorithm           ::  2
Effective Medium Mixing Scheme :: 2
Effective Medium Mixing eSwitch Value :: 0.003
"#;
    std::fs::write(dir.join("position.dat"), pos_text).expect("write position.dat");
    std::fs::write(dir.join("i_new"), i_new_text).expect("write i_new");
    std::fs::write(dir.join("Ag_mt_v"), &bytes).expect("write synthetic Ag_mt_v");

    let output = std::process::Command::new(env!("CARGO_BIN_EXE_baandi"))
        .args(["kkr-preflight", "--no-progress", dir.to_str().unwrap()])
        .output()
        .expect("run baandi kkr-preflight");
    let _ = std::fs::remove_dir_all(&dir);

    assert_eq!(
        output.status.code(),
        Some(2),
        "preflight MUST still exit 2 on blocking gaps; stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("stdout must contain full JSON report");
    assert_eq!(report["native_executable"], false);
    assert_eq!(report["upstream_equivalence_confirmed"], false);
    assert_eq!(report["compatible"], false);
    assert_eq!(report["spin_audits"][0]["accepted"], true);
    assert_eq!(report["spin_audits"][0]["audit"]["n_rho2"], 0);
    assert_eq!(report["spin_audits"][0]["audit"]["rho2_present"], false);
    assert_eq!(report["radius_audits"][0]["accepted"], false);

    let native_codes: Vec<&str> = report["native_blocking_gaps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|g| g["code"].as_str().unwrap())
        .collect();
    assert_eq!(
        native_codes,
        vec!["vwn_variant_ambiguous", "stock_radius_deficit"]
    );
    let upstream_codes: Vec<&str> = report["upstream_equivalence_gaps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|g| g["code"].as_str().unwrap())
        .collect();
    assert_eq!(upstream_codes.len(), 6);
    for code in [
        "scalar_relativistic_valence_upstream_unconfirmed",
        "dirac_core_confinement_upstream_unconfirmed",
        "cpa_charge_correction_convention_unconfirmed",
        "contour_quadrature_unconfirmed",
        "special_k_mesh_shift_unspecified",
        "broyden_mixing_upstream_unconfirmed",
    ] {
        assert!(
            upstream_codes.contains(&code),
            "missing upstream gap code {code}"
        );
    }
}

#[test]
fn n_rho2_negative_controls_fail_closed() {
    // 1. 0 < n_rho2 < jmt fails closed.
    let partial_rho2 = build_synthetic_stock_mt_bytes_custom(
        1,
        47.0,
        -10.5,
        0.95,
        51,
        51,
        51,
        &[10],
        0.0,
        0,
        None,
    );
    let err =
        parse_stock_mt_potential(&partial_rho2).expect_err("0 < n_rho2 < jmt MUST fail closed");
    assert!(
        matches!(err, DeckAdapterError::InvalidFormat(ref m) if m.contains("n_rho2=10")),
        "unexpected error for partial n_rho2: {err:?}"
    );

    // 2. n_rho2 == 0 followed by unexpected trailing numeric/garbage line fails closed (nspin=1 & nspin=2).
    let trailing_nspin1 = build_synthetic_stock_mt_bytes_custom(
        1,
        47.0,
        -10.5,
        0.95,
        51,
        51,
        51,
        &[0],
        0.0,
        0,
        Some("  0.1234567890123E+01  0.2345678901234E+01"),
    );
    let err = parse_stock_mt_potential(&trailing_nspin1)
        .expect_err("n_rho2==0 with trailing numeric line MUST fail closed");
    assert!(
        matches!(err, DeckAdapterError::InvalidFormat(ref m) if m.contains("unexpected trailing")),
        "unexpected error for trailing data (nspin=1): {err:?}"
    );

    let trailing_nspin2 = build_synthetic_stock_mt_bytes_custom(
        2,
        28.0,
        -10.5,
        0.90,
        51,
        51,
        51,
        &[0, 0],
        0.0,
        0,
        Some("unexpected_garbage_after_channels"),
    );
    let err = parse_stock_mt_potential(&trailing_nspin2)
        .expect_err("nspin=2 n_rho2==0 with trailing garbage MUST fail closed");
    assert!(
        matches!(err, DeckAdapterError::InvalidFormat(ref m) if m.contains("unexpected trailing")),
        "unexpected error for trailing data (nspin=2): {err:?}"
    );

    // 3. n_rho2 >= jmt truncated rho2 block fails closed (both newline-terminated and raw EOF).
    let truncated_rho2 = build_synthetic_stock_mt_bytes_custom(
        1,
        46.0,
        -10.5,
        0.95,
        51,
        51,
        51,
        &[51],
        0.0,
        5,
        None,
    );
    let err = parse_stock_mt_potential(&truncated_rho2)
        .expect_err("truncated rho2 block (trailing newline) MUST fail closed");
    assert!(
        matches!(
            err,
            DeckAdapterError::InvalidFormat(ref m)
                if m.contains("rho2 core density") && m.contains("46/51")
        ),
        "unexpected error for truncated rho2 (trailing newline): {err:?}"
    );
    let truncated_rho2_eof = truncated_rho2
        .strip_suffix(b"\n")
        .unwrap_or(&truncated_rho2);
    let err_eof = parse_stock_mt_potential(truncated_rho2_eof)
        .expect_err("truncated rho2 block (raw EOF) MUST fail closed");
    assert!(
        matches!(
            err_eof,
            DeckAdapterError::InvalidFormat(ref m)
                if m.contains("unexpected EOF") && m.contains("rho2 core density")
        ),
        "unexpected error for truncated rho2 (raw EOF): {err_eof:?}"
    );

    // 4. n_rho2 == 0 with split nspin = 2 STILL fails closed under RejectSplitChannels.
    let split_no_rho2 = build_synthetic_stock_mt_bytes_custom(
        2,
        28.0,
        -10.5,
        0.90,
        51,
        51,
        51,
        &[0, 0],
        1e-2,
        0,
        None,
    );
    let parsed_split =
        parse_stock_mt_potential(&split_no_rho2).expect("split nspin=2 n_rho2==0 parses");
    assert_eq!(parsed_split.channels[0].n_rho2, 0);
    assert_eq!(parsed_split.channels[1].n_rho2, 0);
    let split_err =
        project_stock_potential_nonmagnetic(&parsed_split, StockSpinProjectionPolicy::default())
            .expect_err("split nspin=2 with n_rho2==0 MUST still fail closed");
    assert!(matches!(
        split_err,
        DeckAdapterError::SplitSpinChannelRejected { .. }
    ));

    // 5. Mismatched n_rho2 across nspin=2 channels fails closed.
    let mismatched_rho2 = build_synthetic_stock_mt_bytes_custom(
        2,
        28.0,
        -10.5,
        0.90,
        51,
        51,
        51,
        &[0, 51],
        0.0,
        0,
        None,
    );
    let parsed_mismatch =
        parse_stock_mt_potential(&mismatched_rho2).expect("channel blocks parse individually");
    let mismatch_err =
        project_stock_potential_nonmagnetic(&parsed_mismatch, StockSpinProjectionPolicy::default())
            .expect_err("mismatched n_rho2 across nspin=2 channels MUST fail closed");
    assert!(
        matches!(mismatch_err, DeckAdapterError::InvalidFormat(ref m) if m.contains("n_rho2")),
        "unexpected error for mismatched n_rho2: {mismatch_err:?}"
    );
}
