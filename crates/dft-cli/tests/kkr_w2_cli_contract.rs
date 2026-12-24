//! Contract, fail-closed, deck-preflight, and execution-audit provenance tests for
//! Week-2 KKR CLI opt-in knobs (Issue #221, W2W-2).
//!
//! Uses exclusively synthetic fixtures; zero real alloy runs.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use dft_cli::kkr::output::sha256_hex;
use dft_cli::kkr::{KkrScfBackend, KkrScfExecutionRequest, execute_kkr_with_scf_backend};
use dft_physics::kkr::conventions::ha_to_ry;
use dft_physics::kkr::scf_contract::{
    CpaContourSummary, KkrScfError, KkrScfHistoryEntry, KkrScfOutcome, KkrScfResiduals,
};
use dft_physics::kkr::vwn::VwnVariant;
use dft_physics::kkr::w2_contract::{
    CoreEigenvalueAudit, KkrEnergyBreakdownAudit, KkrPhysicsExecutionAudit,
};

static DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

fn fresh_temp_dir(tag: &str) -> PathBuf {
    let seq = DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "baandi-kkr-w2w-cli-{tag}-{}-{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn baandi_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_baandi"))
}

fn assert_no_artifacts(out_dir: &Path) {
    if !out_dir.exists() {
        return;
    }
    let entries: Vec<_> = fs::read_dir(out_dir)
        .expect("read out_dir")
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(
        entries.is_empty(),
        "expected ZERO artifacts in '{}', found {:?}",
        out_dir.display(),
        entries
    );
}

fn write_screened_coulomb_csv(path: &Path, z_atom: f64, r_mt_bohr: f64) {
    let n = 61usize;
    let x0 = -9.0_f64;
    let x1 = r_mt_bohr.ln();
    let h = (x1 - x0) / ((n - 1) as f64);
    let mut csv = String::new();
    let _ = writeln!(csv, "# unit=hartree");
    let _ = writeln!(csv, "# z_atom={z_atom:.12e}");
    let _ = writeln!(csv, "# r_mt_bohr={r_mt_bohr:.12e}");
    let _ = writeln!(csv, "# v_mtz_ha=0.0");
    let _ = writeln!(csv, "r_bohr,v_total_ha");
    for i in 0..n {
        let r = if i + 1 == n {
            r_mt_bohr
        } else {
            (x0 + (i as f64) * h).exp()
        };
        let v = -(z_atom / r) * (-0.7 * r).exp();
        let _ = writeln!(csv, "{r:.17e},{v:.17e}");
    }
    fs::write(path, csv).unwrap();
}

fn write_matching_core_csv(path: &Path, r_mt_bohr: f64) {
    let n = 61usize;
    let x0 = -9.0_f64;
    let x1 = r_mt_bohr.ln();
    let h = (x1 - x0) / ((n - 1) as f64);
    let mut csv = String::new();
    let _ = writeln!(csv, "r_bohr,n_core");
    for i in 0..n {
        let r = if i + 1 == n {
            r_mt_bohr
        } else {
            (x0 + (i as f64) * h).exp()
        };
        let _ = writeln!(csv, "{r:.17e},0.0");
    }
    fs::write(path, csv).unwrap();
}

fn write_synthetic_stock_mt_file(path: &Path, z_atom: f64, r_max: f64, split_v_ha: f64) {
    let jmt = 41usize;
    let x_start = -9.5_f64;
    let x_end = r_max.ln();
    let h = (x_end - x_start) / ((jmt - 1) as f64);
    let mut out = String::new();
    let _ = writeln!(out, " nspin   vdif :::::: Synthetic preflight potential");
    let _ = writeln!(out, "    2   0.0000000000000E+00");
    for spin in 0..2 {
        let sign = if spin == 0 { 0.5 } else { -0.5 };
        let _ = writeln!(out, " SYNTH: A z = {z_atom:.1}");
        let _ = writeln!(out, "  {z_atom:5.1}  6.50000  10.  0.7500000000000E+00");
        let _ = writeln!(out, "  {x_start:20.13E} {x_end:20.13E} {jmt:5} {jmt:5}");
        let mut rv = Vec::with_capacity(jmt);
        let mut rho = Vec::with_capacity(jmt);
        for j in 0..jmt {
            let r = if j + 1 == jmt {
                r_max
            } else {
                (x_start + (j as f64) * h).exp()
            };
            let v = -(z_atom / r) * (-0.8 * r).exp() + sign * split_v_ha;
            rv.push(ha_to_ry(r * v));
            rho.push(0.5 * z_atom * r * r * (-2.0 * r).exp());
        }
        for chunk in rv.chunks(4) {
            for &v in chunk {
                let _ = write!(out, "{v:20.13E}");
            }
            out.push('\n');
        }
        let _ = writeln!(out, "  0.0000000000000E+00  muffin-tin zero");
        let _ = writeln!(out, "  {jmt:4} 0.5000000000000E+01");
        for chunk in rho.chunks(4) {
            for &v in chunk {
                let _ = write!(out, "{v:20.13E}");
            }
            out.push('\n');
        }
        let _ = writeln!(out, "    1 {jmt:4}");
        let _ = writeln!(out, "    1    0   -1  -20.00000  1 s core state");
        for chunk in rho.chunks(4) {
            for &v in chunk {
                let _ = write!(out, "{v:20.13E}");
            }
            out.push('\n');
        }
    }
    fs::write(path, out).unwrap();
}

#[test]
fn opt_in_week2_toml_knobs_validate_only_and_cpa_dos_fail_closed() {
    let dir = fresh_temp_dir("opt-in-valid");
    write_screened_coulomb_csv(&dir.join("pot_a.csv"), 4.0, 2.5);
    write_matching_core_csv(&dir.join("core_a.csv"), 2.5);

    let input_path = dir.join("w2_scf.toml");
    fs::write(
        &input_path,
        r#"
schema_version = 1
mode = "experimental_scf"

[units]
length = "bohr"
energy = "hartree"

[lattice]
bravais = "fcc"
a = 7.4

[kkr]
lmax = 2
v_mtz = 0.0
eta = 0.03
spin = "nonmagnetic"
valence_relativity = "scalar_relativistic"
speed_of_light_au = 137.035999084
xc_functional = "lda_vwn5"

[k_mesh]
grid = [2, 2, 2]
symmetry = "fcc_oh"

[[components]]
label = "A"
concentration = 1.0
potential_csv = "pot_a.csv"
atomic_number = 4.0
core_electrons = 2.0
core_density_csv = "core_a.csv"
core_shells = ["1s1/2"]

[scf]
allow_experimental = true
max_iterations = 10
energy_tol = 1e-6
charge_tol = 1e-6
potential_rms_tol = 1e-6
cpa_tol = 1e-8
contour_e_bot = -0.5
contour_points = 12
contour_min_imag = 0.01
core_mode = "dirac_live"
core_speed_of_light_au = 137.035999084

[scf.mixing]
scheme = "anderson"
beta = 0.2
history = 4

[scf.electrostatics]
model = "screened_impurity_asa"
beta_scr = 0.72
"#,
    )
    .unwrap();

    // 1. --validate-only accepts valid opt-in Week-2 configuration and writes ZERO files.
    let out_val = dir.join("out_val");
    let val = Command::new(baandi_bin())
        .args([
            "kkr",
            input_path.to_str().unwrap(),
            "--output-dir",
            out_val.to_str().unwrap(),
            "--validate-only",
        ])
        .output()
        .expect("run validate-only");
    assert!(
        val.status.success(),
        "validate-only failed: {}",
        String::from_utf8_lossy(&val.stderr)
    );
    assert_no_artifacts(&out_val);

    // 2. Fixed-potential 2-component CPA DOS with scalar_relativistic now executes cleanly via ASA sphere CPA DOS.
    let cpa_sr_path = dir.join("cpa_sr_dos.toml");
    fs::write(
        &cpa_sr_path,
        r#"
schema_version = 1
mode = "fixed_potential_dos"
[units]
length = "bohr"
energy = "hartree"
[lattice]
bravais = "fcc"
a = 7.4
[kkr]
lmax = 1
v_mtz = 0.0
eta = 0.03
spin = "nonmagnetic"
valence_relativity = "scalar_relativistic"
[k_mesh]
grid = [2, 2, 2]
[energy_grid]
e_min = 0.1
e_max = 0.3
n_points = 3
[[components]]
label = "A"
concentration = 0.5
potential_csv = "pot_a.csv"
[[components]]
label = "B"
concentration = 0.5
potential_csv = "pot_a.csv"
[cpa]
allow_experimental = true
"#,
    )
    .unwrap();
    let out_cpa_sr = dir.join("out_cpa_sr");
    let run_cpa_sr = Command::new(baandi_bin())
        .args([
            "kkr",
            cpa_sr_path.to_str().unwrap(),
            "--output-dir",
            out_cpa_sr.to_str().unwrap(),
        ])
        .output()
        .expect("run scalar_rel cpa dos");
    assert!(
        run_cpa_sr.status.success(),
        "scalar-relativistic fixed-potential CPA DOS failed: {}",
        String::from_utf8_lossy(&run_cpa_sr.stderr)
    );
    assert!(out_cpa_sr.join("kkr_dos.csv").is_file());
    assert!(out_cpa_sr.join("kkr_provenance.json").is_file());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn opt_in_week2_invalid_and_ambiguous_knobs_fail_closed_zero_artifacts() {
    let dir = fresh_temp_dir("opt-in-errors");
    write_screened_coulomb_csv(&dir.join("pot_a.csv"), 4.0, 2.5);
    write_matching_core_csv(&dir.join("core_a.csv"), 2.5);

    let base_scf = r#"
schema_version = 1
mode = "experimental_scf"
[units]
length = "bohr"
energy = "hartree"
[lattice]
bravais = "sc"
a = 5.0
[kkr]
lmax = 1
v_mtz = 0.0
eta = 0.03
spin = "nonmagnetic"
EXTRA_KKR
[k_mesh]
grid = [2, 2, 2]
[[components]]
label = "A"
concentration = 1.0
potential_csv = "pot_a.csv"
atomic_number = 4.0
core_electrons = 2.0
core_density_csv = "core_a.csv"
EXTRA_COMP
[scf]
allow_experimental = true
max_iterations = 5
energy_tol = 1e-6
charge_tol = 1e-6
potential_rms_tol = 1e-6
cpa_tol = 1e-8
contour_e_bot = -0.5
contour_points = 8
contour_min_imag = 0.01
EXTRA_SCF
[scf.mixing]
scheme = "linear"
beta = 0.2
EXTRA_TAIL
"#;

    let cases: Vec<(&str, &str, &str, &str, &str, &str)> = vec![
        (
            "ambiguous_vwn",
            "xc_functional = \"vwn\"",
            "",
            "",
            "",
            "ambiguous between VWN5 and VWN-RPA",
        ),
        (
            "ambiguous_lda_vwn",
            "xc_functional = \"lda_vwn\"",
            "",
            "",
            "",
            "ambiguous between VWN5 and VWN-RPA",
        ),
        (
            "unsupported_pbe",
            "xc_functional = \"pbe\"",
            "",
            "",
            "",
            "not supported",
        ),
        (
            "fully_rel_valence",
            "valence_relativity = \"fully_relativistic\"",
            "",
            "",
            "",
            "not supported",
        ),
        (
            "speed_of_light_with_nr",
            "valence_relativity = \"non_relativistic\"\nspeed_of_light_au = 137.0",
            "",
            "",
            "",
            "only valid when kkr.valence_relativity = \"scalar_relativistic\"",
        ),
        (
            "missing_beta_scr",
            "",
            "",
            "",
            "[scf.electrostatics]\nmodel = \"screened_impurity_asa\"",
            "beta_scr is required",
        ),
        (
            "unexpected_alpha_onsite",
            "",
            "",
            "",
            "[scf.electrostatics]\nmodel = \"screened_impurity_asa\"\nbeta_scr = 0.7\nalpha_onsite = 0.2",
            "alpha_onsite is only valid",
        ),
        (
            "unknown_electrostatics_field",
            "",
            "",
            "",
            "[scf.electrostatics]\nmodel = \"none\"\nextra_key = 1.0",
            "unknown field",
        ),
        (
            "core_shells_with_frozen",
            "",
            "core_shells = [\"1s1/2\"]",
            "",
            "",
            "not allowed when core_mode = \"frozen\"",
        ),
        (
            "core_shells_degeneracy_mismatch",
            "",
            "core_shells = [\"1s1/2\", \"2s1/2\"]",
            "core_mode = \"dirac_live\"",
            "",
            "live core shell occupancy",
        ),
        (
            "core_c_with_nr_live",
            "",
            "core_shells = [\"1s1/2\"]",
            "core_mode = \"non_relativistic_live\"\ncore_speed_of_light_au = 137.0",
            "",
            "only valid when scf.core_mode = \"dirac_live\"",
        ),
    ];

    for (name, extra_kkr, extra_comp, extra_scf, extra_tail, expected_err) in cases {
        let toml = base_scf
            .replace("EXTRA_KKR", extra_kkr)
            .replace("EXTRA_COMP", extra_comp)
            .replace("EXTRA_SCF", extra_scf)
            .replace("EXTRA_TAIL", extra_tail);
        let in_path = dir.join(format!("{name}.toml"));
        let out_dir = dir.join(format!("out_{name}"));
        fs::write(&in_path, toml).unwrap();

        let out = Command::new(baandi_bin())
            .args([
                "kkr",
                in_path.to_str().unwrap(),
                "--output-dir",
                out_dir.to_str().unwrap(),
                "--validate-only",
            ])
            .output()
            .expect("run validate-only error case");
        assert!(
            !out.status.success(),
            "case '{name}' unexpectedly succeeded"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(expected_err),
            "case '{name}' stderr missing '{expected_err}': {stderr}"
        );
        assert_no_artifacts(&out_dir);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn kkr_preflight_cli_help_blocked_deck_and_clean_deck() {
    // 1. --help check
    let help = Command::new(baandi_bin())
        .args(["kkr-preflight", "--help"])
        .output()
        .expect("run kkr-preflight --help");
    assert!(help.status.success());
    let help_out = String::from_utf8_lossy(&help.stdout);
    assert!(help_out.contains("--spin-policy"));
    assert!(help_out.contains("--resampling-policy"));
    assert!(help_out.contains("--vwn-variant"));

    // 2. Negative (policy missing): split stock potential + radius deficit + VWN Type=1 + scalar-rel + Dirac core + Broyden
    let dir = fresh_temp_dir("preflight");
    let blocked_dir = dir.join("blocked_deck");
    fs::create_dir_all(&blocked_dir).unwrap();
    write_synthetic_stock_mt_file(&blocked_dir.join("A_mt_v"), 28.0, 2.50, 2e-2);
    write_synthetic_stock_mt_file(&blocked_dir.join("B_mt_v"), 24.0, 2.35, 0.0);
    fs::write(
        blocked_dir.join("position.dat"),
        "6.6934\n0.5 0.5 0.0\n0.0 0.5 0.5\n0.5 0.0 0.5\nCPA 0.0 0.0 0.0 A 0.90 B 0.10\n",
    )
    .unwrap();
    fs::write(
        blocked_dir.join("i_new"),
        r#"
Text Identification :: SyntheticBlocked
Default Potential Input File Name :: A_mt_v, B_mt_v
Method of SCF Calculation :: 3
Val. Electron Rel :: 1
Core Electron Rel :: 1
Potential Type :: 1
Exch-Corr. LDA Type :: 1
No. Energy Grids :: 32
Real Axis Bottom, erbot :: -0.50
Spin Index Param :: 1
Default Lmax-T matrix :: 4
Default No. Rad Points ndivin :: 1001
Scheme to Generate K :: 0
Kx, Ky, Kz Division :: 20 20 20
Symmetrize BZ Integration :: 1
Include CPA/SRO Charge Correction :: 1
Mixing Algorithm :: 2
Effective Medium Mixing Scheme :: 2
Effective Medium Mixing eSwitch Value :: 0.01
"#,
    )
    .unwrap();

    let report_path = dir.join("blocked_audit.json");
    let out = Command::new(baandi_bin())
        .args([
            "kkr-preflight",
            blocked_dir.to_str().unwrap(),
            "--output",
            report_path.to_str().unwrap(),
        ])
        .output()
        .expect("run kkr-preflight blocked");
    assert_eq!(out.status.code(), Some(2));
    let raw_blocked = fs::read_to_string(&report_path).unwrap();
    assert!(
        !raw_blocked.contains("not_wired"),
        "stale not_wired string in preflight JSON: {raw_blocked}"
    );
    let json: serde_json::Value = serde_json::from_str(&raw_blocked).unwrap();
    assert_eq!(json["native_executable"], false);
    assert_eq!(json["upstream_equivalence_confirmed"], false);
    assert_eq!(json["compatible"], false);
    let native_gap_codes: Vec<&str> = json["native_blocking_gaps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|g| g["code"].as_str().unwrap())
        .collect();
    assert!(native_gap_codes.contains(&"vwn_variant_ambiguous"));
    assert!(native_gap_codes.contains(&"stock_spin_channel_split"));
    assert!(native_gap_codes.contains(&"stock_radius_deficit"));
    assert!(
        json["native_blocking_gaps"]
            .as_array()
            .unwrap()
            .iter()
            .all(|g| g["category"] == "policy_selection_required")
    );
    let upstream_gap_codes: Vec<&str> = json["upstream_equivalence_gaps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|g| g["code"].as_str().unwrap())
        .collect();
    assert!(upstream_gap_codes.contains(&"scalar_relativistic_valence_upstream_unconfirmed"));
    assert!(upstream_gap_codes.contains(&"dirac_core_confinement_upstream_unconfirmed"));
    assert!(upstream_gap_codes.contains(&"cpa_charge_correction_convention_unconfirmed"));
    assert!(upstream_gap_codes.contains(&"special_k_mesh_shift_unspecified"));
    assert!(upstream_gap_codes.contains(&"contour_quadrature_unconfirmed"));
    assert!(upstream_gap_codes.contains(&"broyden_mixing_upstream_unconfirmed"));

    // Explicit --vwn-variant vwn5 alone resolves ONLY vwn_variant_ambiguous; stock policies still block native_executable.
    let report_vwn = dir.join("blocked_vwn5.json");
    let out_vwn = Command::new(baandi_bin())
        .args([
            "kkr-preflight",
            blocked_dir.to_str().unwrap(),
            "--vwn-variant",
            "vwn5",
            "--output",
            report_vwn.to_str().unwrap(),
        ])
        .output()
        .expect("run kkr-preflight with vwn5");
    assert_eq!(out_vwn.status.code(), Some(2));
    let json_vwn: serde_json::Value =
        serde_json::from_slice(&fs::read(&report_vwn).unwrap()).unwrap();
    assert_eq!(json_vwn["native_executable"], false);
    assert_eq!(json_vwn["upstream_equivalence_confirmed"], false);
    assert_eq!(json_vwn["compatible"], false);
    assert_eq!(json_vwn["policies"]["declared_vwn_variant"], "vwn5");
    let gap_codes_vwn: Vec<&str> = json_vwn["native_blocking_gaps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|g| g["code"].as_str().unwrap())
        .collect();
    assert!(!gap_codes_vwn.contains(&"vwn_variant_ambiguous"));
    assert!(gap_codes_vwn.contains(&"stock_spin_channel_split"));

    // 3. Mixed (natively executable with opt-in policies supplied, upstream equivalence unconfirmed -> exit 2).
    let report_mixed = dir.join("mixed_optin.json");
    let out_mixed = Command::new(baandi_bin())
        .args([
            "kkr-preflight",
            blocked_dir.to_str().unwrap(),
            "--vwn-variant",
            "vwn5",
            "--spin-policy",
            "average",
            "--resampling-policy",
            "constant_boundary",
            "--output",
            report_mixed.to_str().unwrap(),
        ])
        .output()
        .expect("run kkr-preflight mixed opt-in");
    assert_eq!(out_mixed.status.code(), Some(2));
    let raw_mixed = fs::read_to_string(&report_mixed).unwrap();
    assert!(
        !raw_mixed.contains("not_wired"),
        "stale not_wired string in mixed preflight JSON: {raw_mixed}"
    );
    let json_mixed: serde_json::Value = serde_json::from_str(&raw_mixed).unwrap();
    assert_eq!(json_mixed["native_executable"], true);
    assert_eq!(json_mixed["upstream_equivalence_confirmed"], false);
    assert_eq!(json_mixed["compatible"], false);
    assert!(
        json_mixed["native_blocking_gaps"]
            .as_array()
            .unwrap()
            .is_empty(),
        "expected empty native_blocking_gaps, got: {}",
        json_mixed["native_blocking_gaps"]
    );
    let mixed_upstream: Vec<&str> = json_mixed["upstream_equivalence_gaps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|g| g["code"].as_str().unwrap())
        .collect();
    assert!(mixed_upstream.contains(&"scalar_relativistic_valence_upstream_unconfirmed"));
    assert!(mixed_upstream.contains(&"dirac_core_confinement_upstream_unconfirmed"));
    assert!(mixed_upstream.contains(&"cpa_charge_correction_convention_unconfirmed"));
    assert!(mixed_upstream.contains(&"special_k_mesh_shift_unspecified"));
    assert!(mixed_upstream.contains(&"contour_quadrature_unconfirmed"));
    assert!(mixed_upstream.contains(&"broyden_mixing_upstream_unconfirmed"));
    assert!(
        json_mixed["upstream_equivalence_gaps"]
            .as_array()
            .unwrap()
            .iter()
            .all(|g| g["category"] == "upstream_equivalence_unconfirmed")
    );

    // 4. Negative (truly unsupported native physics: Val. Rel=2, Spin Index=2, Potential Type=3 -> exit 2).
    let unsupported_dir = dir.join("native_unsupported_deck");
    fs::create_dir_all(&unsupported_dir).unwrap();
    write_synthetic_stock_mt_file(&unsupported_dir.join("A_mt_v"), 13.0, 3.0, 0.0);
    fs::write(
        unsupported_dir.join("position.dat"),
        "7.6\n0.5 0.5 0.0\n0.0 0.5 0.5\n0.5 0.0 0.5\nA 0.0 0.0 0.0\n",
    )
    .unwrap();
    fs::write(
        unsupported_dir.join("i_new"),
        r#"
Text Identification :: SyntheticNativeUnsupported
Default Potential Input File Name :: A_mt_v
Method of SCF Calculation :: 2
Val. Electron Rel :: 2
Core Electron Rel :: 0
Potential Type :: 3
Exch-Corr. LDA Type :: 2
No. Energy Grids :: 16
Real Axis Bottom, erbot :: -0.40
Spin Index Param :: 2
Default Lmax-T matrix :: 2
Default No. Rad Points ndivin :: 101
Scheme to Generate K :: 0
Kx, Ky, Kz Division :: 4 4 4
Symmetrize BZ Integration :: 1
Explicit K-mesh Shift :: 0.0 0.0 0.0
Explicit Contour Quadrature :: semicircle_gauss_legendre
Include CPA/SRO Charge Correction :: 0
"#,
    )
    .unwrap();
    let report_unsup = dir.join("native_unsupported.json");
    let out_unsup = Command::new(baandi_bin())
        .args([
            "kkr-preflight",
            unsupported_dir.to_str().unwrap(),
            "--output",
            report_unsup.to_str().unwrap(),
        ])
        .output()
        .expect("run kkr-preflight native unsupported");
    assert_eq!(out_unsup.status.code(), Some(2));
    let json_unsup: serde_json::Value =
        serde_json::from_slice(&fs::read(&report_unsup).unwrap()).unwrap();
    assert_eq!(json_unsup["native_executable"], false);
    assert_eq!(json_unsup["upstream_equivalence_confirmed"], false);
    assert_eq!(json_unsup["compatible"], false);
    let unsup_codes: Vec<&str> = json_unsup["native_blocking_gaps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|g| g["code"].as_str().unwrap())
        .collect();
    assert!(unsup_codes.contains(&"fully_relativistic_valence_unsupported"));
    assert!(unsup_codes.contains(&"unsupported_spin_mode"));
    assert!(unsup_codes.contains(&"unsupported_potential_type"));
    assert!(
        json_unsup["native_blocking_gaps"]
            .as_array()
            .unwrap()
            .iter()
            .all(|g| g["category"] == "native_unsupported")
    );

    // 5. Positive (clean synthetic baseline deck with explicit known conventions -> exit 0).
    let clean_dir = dir.join("clean_deck");
    fs::create_dir_all(&clean_dir).unwrap();
    write_synthetic_stock_mt_file(&clean_dir.join("A_mt_v"), 13.0, 3.0, 0.0);
    fs::write(
        clean_dir.join("position.dat"),
        "7.6\n0.5 0.5 0.0\n0.0 0.5 0.5\n0.5 0.0 0.5\nA 0.0 0.0 0.0\n",
    )
    .unwrap();
    fs::write(
        clean_dir.join("i_new"),
        r#"
Text Identification :: SyntheticClean
Default Potential Input File Name :: A_mt_v
Method of SCF Calculation :: 2
Val. Electron Rel :: 0
Core Electron Rel :: 0
Potential Type :: 1
Exch-Corr. LDA Type :: 2
No. Energy Grids :: 16
Real Axis Bottom, erbot :: -0.40
Spin Index Param :: 1
Default Lmax-T matrix :: 2
Default No. Rad Points ndivin :: 101
Scheme to Generate K :: 0
Kx, Ky, Kz Division :: 4 4 4
Symmetrize BZ Integration :: 1
Explicit K-mesh Shift :: 0.0 0.0 0.0
Explicit Contour Quadrature :: semicircle_gauss_legendre
Include CPA/SRO Charge Correction :: 0
"#,
    )
    .unwrap();
    let clean_report = dir.join("clean_audit.json");
    let ok = Command::new(baandi_bin())
        .args([
            "kkr-preflight",
            clean_dir.to_str().unwrap(),
            "--output",
            clean_report.to_str().unwrap(),
        ])
        .output()
        .expect("run kkr-preflight clean");
    assert!(
        ok.status.success(),
        "clean preflight failed: {}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let clean_json: serde_json::Value =
        serde_json::from_slice(&fs::read(&clean_report).unwrap()).unwrap();
    assert_eq!(clean_json["native_executable"], true);
    assert_eq!(clean_json["upstream_equivalence_confirmed"], true);
    assert_eq!(clean_json["compatible"], true);
    assert!(clean_json["blocking_gaps"].as_array().unwrap().is_empty());
    assert!(
        clean_json["native_blocking_gaps"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    assert!(
        clean_json["upstream_equivalence_gaps"]
            .as_array()
            .unwrap()
            .is_empty()
    );

    let _ = fs::remove_dir_all(&dir);
}

struct MockAuditedWeek2Backend {
    audit: Option<KkrPhysicsExecutionAudit>,
}

impl KkrScfBackend for MockAuditedWeek2Backend {
    fn run_scf(
        &mut self,
        request: KkrScfExecutionRequest<'_>,
    ) -> Result<KkrScfOutcome, KkrScfError> {
        let mut final_state = request.initial_state;
        final_state.iteration = 3;
        final_state.e_fermi_ha = 0.18;
        final_state.total_energy_ha = -14.52;
        final_state.converged = true;
        final_state.residuals = KkrScfResiduals {
            energy_diff_ha: Some(1e-8),
            charge_neutrality_err: 1e-10,
            density_rms: 1e-8,
            potential_rms_ha: 1e-8,
            max_cpa_t_residual: 0.0,
            max_cpa_tau_residual: 0.0,
        };
        self.audit = Some(KkrPhysicsExecutionAudit {
            valence_relativity_executed: "scalar_relativistic".to_string(),
            speed_of_light_au: Some(137.035_999_084),
            xc_functional_executed: "lda_vwn5".to_string(),
            vwn_variant_executed: Some(VwnVariant::Vwn5),
            core_mode_executed: "dirac_live".to_string(),
            core_shells_solved: 1,
            component_core_eigenvalues: vec![vec![CoreEigenvalueAudit {
                n: 1,
                kappa: -1,
                degeneracy: 2,
                eigenvalue_ha: -4.85,
            }]],
            electrostatics_executed: "screened_impurity_asa".to_string(),
            madelung_energy_ha: -0.0025,
            component_madelung_shifts_ha: vec![0.0],
            component_delta_q: vec![0.0],
            total_energy_breakdown_ha: Some(KkrEnergyBreakdownAudit {
                band_energy_rel_ha: -1.1,
                potential_expectation_ha: -2.0,
                kinetic_valence_ha: 0.9,
                nuclear_energy_ha: -18.0,
                hartree_energy_ha: 4.5,
                xc_energy_ha: -1.9175,
                madelung_energy_ha: -0.0025,
                total_energy_ha: -14.52,
                core_band_energy_rel_ha: Some(-9.7),
                core_kinetic_energy_ha: Some(12.4),
                total_energy_all_electron_ha: Some(-2.12),
            }),
        });
        Ok(KkrScfOutcome {
            final_state: final_state.clone(),
            history: vec![KkrScfHistoryEntry {
                iteration: 3,
                e_fermi_ha: final_state.e_fermi_ha,
                total_energy_ha: final_state.total_energy_ha,
                residuals: final_state.residuals,
                cpa_summary: CpaContourSummary::pure_metal(),
                damping_retries: 0,
                effective_mixing_beta: None,
            }],
            resumed_from_iteration: None,
            total_damping_retries: 0,
        })
    }

    fn last_execution_audit(&self) -> Option<KkrPhysicsExecutionAudit> {
        self.audit.clone()
    }
}

#[test]
fn execution_audit_plumbing_records_full_week2_provenance() {
    let dir = fresh_temp_dir("exec-audit");
    write_screened_coulomb_csv(&dir.join("pot_a.csv"), 4.0, 2.5);
    write_matching_core_csv(&dir.join("core_a.csv"), 2.5);

    let input_path = dir.join("w2_audit.toml");
    fs::write(
        &input_path,
        r#"
schema_version = 1
mode = "experimental_scf"
[units]
length = "bohr"
energy = "hartree"
[lattice]
bravais = "sc"
a = 5.0
[kkr]
lmax = 1
v_mtz = 0.0
eta = 0.03
spin = "nonmagnetic"
valence_relativity = "scalar_relativistic"
xc_functional = "lda_vwn5"
[k_mesh]
grid = [2, 2, 2]
[[components]]
label = "A"
concentration = 1.0
potential_csv = "pot_a.csv"
atomic_number = 4.0
core_electrons = 2.0
core_density_csv = "core_a.csv"
core_shells = ["1s1/2"]
[scf]
allow_experimental = true
max_iterations = 10
energy_tol = 1e-6
charge_tol = 1e-6
potential_rms_tol = 1e-6
cpa_tol = 1e-8
contour_e_bot = -0.5
contour_points = 8
contour_min_imag = 0.01
core_mode = "dirac_live"
[scf.mixing]
scheme = "linear"
beta = 0.2
[scf.electrostatics]
model = "screened_impurity_asa"
beta_scr = 0.72
"#,
    )
    .unwrap();

    let out_dir = dir.join("out");
    let mut backend = MockAuditedWeek2Backend { audit: None };
    let summary =
        execute_kkr_with_scf_backend(&input_path, Some(&out_dir), false, &mut backend).unwrap();
    assert_eq!(summary.scf_iterations, Some(3));

    let scf_bytes = fs::read(out_dir.join("kkr_scf_summary.json")).unwrap();
    let scf_json: serde_json::Value = serde_json::from_slice(&scf_bytes).unwrap();
    let prov_json: serde_json::Value =
        serde_json::from_slice(&fs::read(out_dir.join("kkr_provenance.json")).unwrap()).unwrap();

    assert_eq!(
        prov_json["output_sha256s"]["kkr_scf_summary.json"]
            .as_str()
            .unwrap(),
        sha256_hex(&scf_bytes)
    );
    for doc in [&scf_json, &prov_json] {
        let audit = &doc["physics_execution_audit"];
        assert_eq!(audit["valence_relativity_executed"], "scalar_relativistic");
        assert_eq!(audit["xc_functional_executed"], "lda_vwn5");
        assert_eq!(audit["vwn_variant_executed"], "vwn5");
        assert_eq!(audit["core_mode_executed"], "dirac_live");
        assert_eq!(audit["core_shells_solved"], 1);
        assert_eq!(audit["electrostatics_executed"], "screened_impurity_asa");
        assert!((audit["madelung_energy_ha"].as_f64().unwrap() - (-0.0025)).abs() < 1e-15);
        assert!(
            (audit["total_energy_breakdown_ha"]["total_energy_ha"]
                .as_f64()
                .unwrap()
                - (-14.52))
                .abs()
                < 1e-15
        );
    }

    let _ = fs::remove_dir_all(&dir);
}
