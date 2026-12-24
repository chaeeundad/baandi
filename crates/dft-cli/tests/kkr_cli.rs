//! End-to-end CLI and contract tests for experimental `baandi kkr` (Issue #221, Workstream A).
//!
//! Uses only synthetic analytic / abstract A/B spherical muffin-tin potential fixtures.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use dft_cli::kkr::output::sha256_hex;
use dft_cli::kkr::{
    KkrCliError, KkrScfBackend, KkrScfExecutionRequest, UnwiredScfBackend,
    execute_kkr_with_scf_backend,
};
use dft_cli::kkr_checkpoint::FileTransactionalKkrStore;
use dft_physics::kkr::scf_contract::{
    CpaContourSummary, KkrScfError, KkrScfHistoryEntry, KkrScfOutcome, KkrScfResiduals,
};

static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

fn fresh_temp_dir(tag: &str) -> PathBuf {
    let seq = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("baandi-kkr-cli-{tag}-{}-{seq}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn baandi_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_baandi"))
}

/// Write a smooth synthetic spherical ASA potential CSV (`Z = 0`, constant well `-depth_ha`
/// with a tiny smooth radial quadratic modulation) in Hartree atomic units.
fn write_synthetic_well_csv(path: &Path, r_mt_bohr: f64, depth_ha: f64, v_mtz_ha: f64) {
    let n = 41usize;
    let mut csv = String::new();
    let _ = writeln!(csv, "# unit=hartree");
    let _ = writeln!(csv, "# z_atom=0.0");
    let _ = writeln!(csv, "# r_mt_bohr={r_mt_bohr:.12e}");
    let _ = writeln!(csv, "# v_mtz_ha={v_mtz_ha:.12e}");
    let _ = writeln!(csv, "r_bohr,v_total_ha");
    for i in 0..n {
        let frac = (i as f64) / ((n - 1) as f64);
        let r = if i + 1 == n {
            r_mt_bohr
        } else {
            r_mt_bohr * frac
        };
        let v = v_mtz_ha - depth_ha * (1.0 - 0.05 * frac * frac);
        let _ = writeln!(csv, "{r:.17e},{v:.17e}");
    }
    fs::write(path, csv).expect("write synthetic potential csv");
}

fn write_zero_core_density_csv(path: &Path, r_mt_bohr: f64) {
    let n = 41usize;
    let mut csv = String::new();
    let _ = writeln!(csv, "r_bohr,n_core");
    for i in 0..n {
        let frac = (i as f64) / ((n - 1) as f64);
        let r = if i + 1 == n {
            r_mt_bohr
        } else {
            r_mt_bohr * frac
        };
        let _ = writeln!(csv, "{r:.17e},0.0");
    }
    fs::write(path, csv).expect("write synthetic core density csv");
}

/// Write a synthetic screened-Coulomb potential CSV (`Z = 1.0`, log radial grid
/// `[1e-4, r_ws]`, 45 points) with `V_total(r) = -Z * exp(-kappa * r) / r` and
/// `v_mtz_ha = V_total(r_ws)` so `V_rel(r_ws) = 0.0` and nuclear cusp matches `-Z`.
fn write_synthetic_screened_coulomb_csv(
    pot_path: &Path,
    core_path: &Path,
    r_ws_bohr: f64,
    z_atom: f64,
    kappa_scr: f64,
) {
    let n = 45usize;
    let r_min = 1e-4_f64;
    let ratio = (r_ws_bohr / r_min).powf(1.0 / ((n - 1) as f64));
    let v_edge = -z_atom * (-kappa_scr * r_ws_bohr).exp() / r_ws_bohr;

    let mut pot_csv = String::new();
    let _ = writeln!(pot_csv, "# unit=hartree");
    let _ = writeln!(pot_csv, "# z_atom={z_atom:.12e}");
    let _ = writeln!(pot_csv, "# r_mt_bohr={r_ws_bohr:.12e}");
    let _ = writeln!(pot_csv, "# v_mtz_ha={v_edge:.12e}");
    let _ = writeln!(pot_csv, "r_bohr,v_total_ha");

    let mut core_csv = String::new();
    let _ = writeln!(core_csv, "r_bohr,n_core");

    for i in 0..n {
        let r = if i + 1 == n {
            r_ws_bohr
        } else {
            r_min * ratio.powi(i as i32)
        };
        let v_tot = -z_atom * (-kappa_scr * r).exp() / r;
        let _ = writeln!(pot_csv, "{r:.17e},{v_tot:.17e}");
        let _ = writeln!(core_csv, "{r:.17e},0.0");
    }
    fs::write(pot_path, pot_csv).expect("write screened Coulomb potential csv");
    fs::write(core_path, core_csv).expect("write log zero core density csv");
}

fn assert_dir_has_no_artifacts(out_dir: &Path) {
    if !out_dir.exists() {
        return;
    }
    let entries: Vec<_> = fs::read_dir(out_dir)
        .expect("read out_dir")
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(
        entries.is_empty(),
        "expected ZERO artifacts in '{}', found: {:?}",
        out_dir.display(),
        entries
    );
}

#[test]
fn kkr_help_lists_experimental_flags() {
    let output = Command::new(baandi_bin())
        .args(["kkr", "--help"])
        .output()
        .expect("run baandi kkr --help");
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Experimental"), "help stdout: {stdout}");
    assert!(stdout.contains("--output-dir"), "help stdout: {stdout}");
    assert!(stdout.contains("--validate-only"), "help stdout: {stdout}");
}

#[test]
fn pure_metal_fixed_potential_dos_e2e_and_provenance() {
    let dir = fresh_temp_dir("pure-dos");
    let out_dir = dir.join("out");
    write_synthetic_well_csv(&dir.join("pot_a.csv"), 2.5, 0.18, 0.0);

    let input_toml = r#"
schema_version = 1
mode = "fixed_potential_dos"

[units]
length = "bohr"
energy = "hartree"

[lattice]
bravais = "fcc"
a = 7.6

[kkr]
lmax = 2
v_mtz = 0.0
eta = 0.03
spin = "nonmagnetic"

[k_mesh]
grid = [2, 2, 2]
symmetry = "fcc_oh"

[energy_grid]
e_min = 0.05
e_max = 0.35
n_points = 5
e_fermi = 0.25

[[components]]
label = "A"
concentration = 1.0
potential_csv = "pot_a.csv"
"#;
    let input_path = dir.join("input.toml");
    fs::write(&input_path, input_toml).unwrap();

    // 1. --validate-only exits 0 and creates ZERO artifacts.
    let val_out = Command::new(baandi_bin())
        .args([
            "kkr",
            input_path.to_str().unwrap(),
            "--output-dir",
            out_dir.to_str().unwrap(),
            "--validate-only",
        ])
        .output()
        .expect("run validate-only");
    assert!(
        val_out.status.success(),
        "validate-only failed: {}",
        String::from_utf8_lossy(&val_out.stderr)
    );
    assert_dir_has_no_artifacts(&out_dir);

    // 2. Full fixed-potential pure-metal ASA DOS execution.
    let run_out = Command::new(baandi_bin())
        .args([
            "kkr",
            input_path.to_str().unwrap(),
            "--output-dir",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run pure-metal kkr dos");
    assert!(
        run_out.status.success(),
        "pure-metal DOS failed: {}",
        String::from_utf8_lossy(&run_out.stderr)
    );

    let dos_path = out_dir.join("kkr_dos.csv");
    let prov_path = out_dir.join("kkr_provenance.json");
    assert!(dos_path.is_file(), "kkr_dos.csv missing");
    assert!(prov_path.is_file(), "kkr_provenance.json missing");

    let dos_bytes = fs::read(&dos_path).unwrap();
    let dos_text = String::from_utf8(dos_bytes.clone()).unwrap();
    let data_lines: Vec<&str> = dos_text
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .collect();
    assert_eq!(data_lines.len(), 6, "header + 5 energy rows expected");
    assert!(data_lines[0].starts_with("energy_ha,energy_abs_ha,energy_ry,total_dos_per_ha"));
    for row in &data_lines[1..] {
        let cols: Vec<f64> = row.split(',').map(|c| c.parse::<f64>().unwrap()).collect();
        assert_eq!(cols.len(), 5 + 3, "5 scalar cols + l=0,1,2");
        assert!(cols.iter().all(|v| v.is_finite()), "non-finite DOS row");
        assert!(cols[3] > 0.0, "expected positive DOS, got {}", cols[3]);
    }

    let prov: serde_json::Value =
        serde_json::from_slice(&fs::read(&prov_path).unwrap()).expect("parse provenance json");
    assert_eq!(prov["schema_version"], 1);
    assert_eq!(prov["mode"], "fixed_potential_dos");
    assert_eq!(prov["scope"], "experimental_fixed_potential_pure_metal_dos");
    assert_eq!(prov["verification_status"], "experimental_unvalidated");
    assert_eq!(prov["lmax"], 2);
    assert_eq!(prov["lmmax"], 9);
    assert_eq!(prov["v_mtz_ha"], 0.0);
    assert!((prov["eta_ha"].as_f64().unwrap() - 0.03).abs() < 1e-15);
    assert_eq!(prov["units"]["internal_length"], "bohr");
    assert_eq!(prov["units"]["internal_energy"], "hartree");

    // SHA-256 self-consistency checks.
    assert_eq!(
        prov["input_sha256"].as_str().unwrap(),
        sha256_hex(&fs::read(&input_path).unwrap())
    );
    assert_eq!(
        prov["potential_sha256s"][0]["sha256"].as_str().unwrap(),
        sha256_hex(&fs::read(dir.join("pot_a.csv")).unwrap())
    );
    assert_eq!(
        prov["output_sha256s"]["kkr_dos.csv"].as_str().unwrap(),
        sha256_hex(&dos_bytes)
    );
    assert!(
        prov["convergence"]["integrated_dos_states_per_cell"]
            .as_f64()
            .unwrap()
            > 0.0
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn synthetic_two_component_cpa_fixed_potential_dos_e2e() {
    let dir = fresh_temp_dir("cpa-dos");
    let out_dir = dir.join("out");
    write_synthetic_well_csv(&dir.join("pot_a.csv"), 2.4, 0.16, 0.0);
    write_synthetic_well_csv(&dir.join("pot_b.csv"), 2.4, 0.24, 0.0);

    let input_toml = r#"
schema_version = 1
mode = "fixed_potential_dos"

[units]
length = "bohr"
energy = "hartree"

[lattice]
bravais = "fcc"
a = 7.6

[kkr]
lmax = 1
v_mtz = 0.0
eta = 0.04
spin = "nonmagnetic"

[k_mesh]
grid = [2, 2, 2]
symmetry = "fcc_oh"

[energy_grid]
e_min = 0.10
e_max = 0.30
n_points = 3

[[components]]
label = "A"
concentration = 0.6
potential_csv = "pot_a.csv"

[[components]]
label = "B"
concentration = 0.4
potential_csv = "pot_b.csv"

[cpa]
allow_experimental = true
max_iterations = 200
tolerance = 1e-10
mixing_alpha = 0.5
enforce_causality = true
"#;
    let input_path = dir.join("cpa.toml");
    fs::write(&input_path, input_toml).unwrap();

    let run_out = Command::new(baandi_bin())
        .args([
            "kkr",
            input_path.to_str().unwrap(),
            "--output-dir",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run synthetic CPA DOS");
    assert!(
        run_out.status.success(),
        "synthetic CPA DOS failed: {}",
        String::from_utf8_lossy(&run_out.stderr)
    );

    let dos_bytes = fs::read(out_dir.join("kkr_dos.csv")).unwrap();
    let dos_text = String::from_utf8(dos_bytes.clone()).unwrap();
    let data_lines: Vec<&str> = dos_text
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .collect();
    assert_eq!(data_lines.len(), 4, "header + 3 CPA rows expected");
    assert!(data_lines[0].contains("weight_A_per_ha,weight_B_per_ha"));
    for row in &data_lines[1..] {
        let cols: Vec<f64> = row.split(',').map(|c| c.parse::<f64>().unwrap()).collect();
        assert_eq!(cols.len(), 13);
        assert!(cols.iter().all(|v| v.is_finite()));
        assert!(cols[3] > 0.0, "expected positive CPA DOS, got {}", cols[3]);
        assert!(cols[7] > 0.0, "expected positive effective spectral weight");
        assert!(cols[11] > 0.0, "expected positive component A weight");
        assert!(cols[12] > 0.0, "expected positive component B weight");
        // Verify concentration average sum_alpha c_alpha w_alpha == w_eff within CPA tol.
        let avg_w = 0.6 * cols[11] + 0.4 * cols[12];
        assert!(
            (avg_w - cols[7]).abs() < 1e-8,
            "CPA spectral weight sum rule mismatch: {avg_w} vs {}",
            cols[7]
        );
    }

    let prov: serde_json::Value =
        serde_json::from_slice(&fs::read(out_dir.join("kkr_provenance.json")).unwrap()).unwrap();
    assert_eq!(prov["scope"], "experimental_fixed_potential_cpa_dos");
    assert_eq!(prov["verification_status"], "experimental_unvalidated");
    assert_eq!(
        prov["output_sha256s"]["kkr_dos.csv"].as_str().unwrap(),
        sha256_hex(&dos_bytes)
    );
    assert_eq!(prov["convergence"]["converged"], true);
    assert!(prov["convergence"]["max_cpa_t_residual"].as_f64().unwrap() <= 1e-10);
    assert!(
        prov["convergence"]["max_cpa_tau_residual"]
            .as_f64()
            .unwrap()
            <= 1e-10
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn error_paths_exit_nonzero_and_write_zero_artifacts() {
    let dir = fresh_temp_dir("error-paths");
    write_synthetic_well_csv(&dir.join("pot_a.csv"), 2.4, 0.16, 0.0);
    write_synthetic_well_csv(&dir.join("pot_b.csv"), 2.4, 0.32, 0.0);
    write_zero_core_density_csv(&dir.join("core_a.csv"), 2.4);
    let v_edge_z1 = -(-1.4 * 2.5_f64).exp() / 2.5_f64;
    write_synthetic_screened_coulomb_csv(
        &dir.join("pot_z1.csv"),
        &dir.join("core_z1.csv"),
        2.5,
        1.0,
        1.4,
    );

    let base_valid = r#"
schema_version = 1
mode = "fixed_potential_dos"
[units]
length = "bohr"
energy = "hartree"
[lattice]
bravais = "fcc"
a = 7.6
[kkr]
lmax = 1
v_mtz = 0.0
eta = 0.04
spin = "nonmagnetic"
[k_mesh]
grid = [2, 2, 2]
[energy_grid]
e_min = 0.10
e_max = 0.20
n_points = 2
[[components]]
label = "A"
concentration = 1.0
potential_csv = "pot_a.csv"
"#;

    let cases: Vec<(&str, String, &str)> = vec![
        (
            "unknown_field",
            format!("{base_valid}\nextra_unknown_key = 42\n"),
            "unknown field",
        ),
        (
            "collinear_spin",
            base_valid.replace("spin = \"nonmagnetic\"", "spin = \"collinear\""),
            "not supported",
        ),
        (
            "full_potential",
            base_valid.replace(
                "spin = \"nonmagnetic\"",
                "spin = \"nonmagnetic\"\nfull_potential = true",
            ),
            "full-potential",
        ),
        (
            "nonpositive_eta",
            base_valid.replace("eta = 0.04", "eta = 0.0"),
            "eta",
        ),
        (
            "bad_concentrations",
            base_valid.replace("concentration = 1.0", "concentration = 0.7"),
            "concentrations must sum to 1.0",
        ),
        (
            "missing_cpa_allow_experimental",
            r#"
schema_version = 1
mode = "fixed_potential_dos"
[units]
length = "bohr"
energy = "hartree"
[lattice]
bravais = "fcc"
a = 7.6
[kkr]
lmax = 1
v_mtz = 0.0
eta = 0.04
spin = "nonmagnetic"
[k_mesh]
grid = [2, 2, 2]
[energy_grid]
e_min = 0.10
e_max = 0.20
n_points = 2
[[components]]
label = "A"
concentration = 0.5
potential_csv = "pot_a.csv"
[[components]]
label = "B"
concentration = 0.5
potential_csv = "pot_b.csv"
[cpa]
max_iterations = 50
"#
            .to_string(),
            "allow_experimental = true",
        ),
        (
            "scf_table_in_dos_mode",
            format!(
                "{base_valid}\n[scf]\nallow_experimental = true\nmax_iterations = 5\nenergy_tol = 1e-6\ncharge_tol = 1e-6\npotential_rms_tol = 1e-6\ncpa_tol = 1e-8\ncontour_e_bot = -0.5\ncontour_points = 8\ncontour_min_imag = 0.01\n[scf.mixing]\nscheme = \"linear\"\nbeta = 0.2\n"
            ),
            "[scf] table is not allowed",
        ),
        (
            "cpa_not_converged_zero_outputs",
            r#"
schema_version = 1
mode = "fixed_potential_dos"
[units]
length = "bohr"
energy = "hartree"
[lattice]
bravais = "fcc"
a = 7.6
[kkr]
lmax = 1
v_mtz = 0.0
eta = 0.04
spin = "nonmagnetic"
[k_mesh]
grid = [2, 2, 2]
[energy_grid]
e_min = 0.10
e_max = 0.20
n_points = 2
[[components]]
label = "A"
concentration = 0.5
potential_csv = "pot_a.csv"
[[components]]
label = "B"
concentration = 0.5
potential_csv = "pot_b.csv"
[cpa]
allow_experimental = true
max_iterations = 1
tolerance = 1e-15
mixing_alpha = 0.2
enforce_causality = true
"#
            .to_string(),
            "CPA did not converge",
        ),
        (
            "experimental_scf_not_converged_zero_outputs",
            format!(
                r#"
schema_version = 1
mode = "experimental_scf"
[units]
length = "bohr"
energy = "hartree"
[lattice]
bravais = "fcc"
a = 6.397471982290944
[kkr]
lmax = 1
v_mtz = {v_edge_z1:.15}
eta = 0.04
spin = "nonmagnetic"
[k_mesh]
grid = [2, 2, 2]
symmetry = "fcc_oh"
[[components]]
label = "M"
concentration = 1.0
potential_csv = "pot_z1.csv"
atomic_number = 1.0
core_electrons = 0.0
core_density_csv = "core_z1.csv"
[scf]
allow_experimental = true
max_iterations = 1
energy_tol = 1e-12
charge_tol = 1e-8
potential_rms_tol = 1e-12
cpa_tol = 1e-8
contour_e_bot = -1.5
contour_points = 10
contour_min_imag = 0.01
[scf.mixing]
scheme = "linear"
beta = 0.2
"#
            ),
            "did not converge",
        ),
    ];

    for (name, toml_text, expected_substr) in cases {
        let in_path = dir.join(format!("{name}.toml"));
        let out_dir = dir.join(format!("out_{name}"));
        fs::write(&in_path, &toml_text).unwrap();

        let output = Command::new(baandi_bin())
            .args([
                "kkr",
                in_path.to_str().unwrap(),
                "--output-dir",
                out_dir.to_str().unwrap(),
            ])
            .output()
            .expect("run error-path case");

        assert!(
            !output.status.success(),
            "case '{name}' unexpectedly succeeded! stdout={}",
            String::from_utf8_lossy(&output.stdout)
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains(expected_substr),
            "case '{name}' stderr missing '{expected_substr}': {stderr}"
        );
        assert_dir_has_no_artifacts(&out_dir);
    }

    // Confirm valid experimental_scf TOML still passes --validate-only without writing files.
    let scf_in = dir.join("experimental_scf_not_converged_zero_outputs.toml");
    let scf_out = dir.join("out_scf_validate_only");
    let val_out = Command::new(baandi_bin())
        .args([
            "kkr",
            scf_in.to_str().unwrap(),
            "--output-dir",
            scf_out.to_str().unwrap(),
            "--validate-only",
        ])
        .output()
        .expect("run scf validate-only");
    assert!(
        val_out.status.success(),
        "scf --validate-only failed: {}",
        String::from_utf8_lossy(&val_out.stderr)
    );
    assert_dir_has_no_artifacts(&scf_out);

    let _ = fs::remove_dir_all(&dir);
}

struct MockScfBackend {
    converged: bool,
}

impl KkrScfBackend for MockScfBackend {
    fn run_scf(
        &mut self,
        request: KkrScfExecutionRequest<'_>,
    ) -> Result<KkrScfOutcome, KkrScfError> {
        let mut final_state = request.initial_state;
        final_state.iteration = 2;
        final_state.e_fermi_ha = 0.22;
        final_state.total_energy_ha = -1.25;
        final_state.converged = self.converged;
        final_state.residuals = KkrScfResiduals {
            energy_diff_ha: Some(if self.converged { 1e-8 } else { 1e-1 }),
            charge_neutrality_err: 1e-9,
            density_rms: 1e-8,
            potential_rms_ha: if self.converged { 1e-8 } else { 1e-1 },
            max_cpa_t_residual: 0.0,
            max_cpa_tau_residual: 0.0,
        };
        let history = vec![KkrScfHistoryEntry {
            iteration: 2,
            e_fermi_ha: final_state.e_fermi_ha,
            total_energy_ha: final_state.total_energy_ha,
            residuals: final_state.residuals,
            cpa_summary: CpaContourSummary::pure_metal(),
            damping_retries: 0,
            effective_mixing_beta: None,
        }];
        Ok(KkrScfOutcome {
            final_state,
            history,
            resumed_from_iteration: None,
            total_damping_retries: 0,
        })
    }
}

#[test]
fn pluggable_scf_backend_hook_commits_only_when_converged() {
    let dir = fresh_temp_dir("scf-hook");
    write_synthetic_well_csv(&dir.join("pot_a.csv"), 2.4, 0.16, 0.0);
    write_zero_core_density_csv(&dir.join("core_a.csv"), 2.4);

    let input_path = dir.join("scf.toml");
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
[k_mesh]
grid = [2, 2, 2]
[[components]]
label = "A"
concentration = 1.0
potential_csv = "pot_a.csv"
atomic_number = 0.0
core_electrons = 0.0
core_density_csv = "core_a.csv"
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
[scf.mixing]
scheme = "linear"
beta = 0.2
"#,
    )
    .unwrap();

    // Unwired backend must still fail closed with Unsupported and ZERO artifacts.
    let unwired_out = dir.join("out_unwired");
    let mut unwired_backend = UnwiredScfBackend;
    let unwired_err =
        execute_kkr_with_scf_backend(&input_path, Some(&unwired_out), false, &mut unwired_backend)
            .expect_err("unwired backend must fail closed");
    assert!(matches!(
        unwired_err,
        KkrCliError::Scf(KkrScfError::Unsupported(_))
    ));
    assert_dir_has_no_artifacts(&unwired_out);

    // Unconverged backend result must fail closed with ZERO files written.
    let bad_out = dir.join("out_unconverged");
    let mut bad_backend = MockScfBackend { converged: false };
    let err = execute_kkr_with_scf_backend(&input_path, Some(&bad_out), false, &mut bad_backend)
        .expect_err("unconverged backend must fail closed");
    assert!(matches!(
        err,
        KkrCliError::Scf(KkrScfError::NotConverged { .. })
    ));
    assert_dir_has_no_artifacts(&bad_out);

    // Converged backend result writes kkr_scf_summary.json + kkr_provenance.json with matching SHA-256.
    let ok_out = dir.join("out_converged");
    let mut ok_backend = MockScfBackend { converged: true };
    let summary = execute_kkr_with_scf_backend(&input_path, Some(&ok_out), false, &mut ok_backend)
        .expect("converged backend must succeed");
    assert_eq!(summary.scope, "experimental_asa_scf");
    assert_eq!(summary.scf_iterations, Some(2));

    let scf_bytes = fs::read(ok_out.join("kkr_scf_summary.json")).unwrap();
    let prov: serde_json::Value =
        serde_json::from_slice(&fs::read(ok_out.join("kkr_provenance.json")).unwrap()).unwrap();
    assert_eq!(
        prov["output_sha256s"]["kkr_scf_summary.json"]
            .as_str()
            .unwrap(),
        sha256_hex(&scf_bytes)
    );
    assert_eq!(prov["verification_status"], "experimental_unvalidated");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn experimental_scf_pure_metal_converges_and_resumes_transactionally() {
    let dir = fresh_temp_dir("integrated-scf-e2e");
    let r_ws = 2.5_f64;
    let a_bohr = ((16.0 * std::f64::consts::PI) / 3.0).cbrt() * r_ws;
    let v_edge = -(-1.4 * r_ws).exp() / r_ws;

    write_synthetic_screened_coulomb_csv(
        &dir.join("pot_m.csv"),
        &dir.join("core_m.csv"),
        r_ws,
        1.0,
        1.4,
    );

    let out_dir = dir.join("out_scf");
    let ckpt_path = out_dir.join("scf_ckpt.json");
    let input_path = dir.join("scf_pure.toml");
    fs::write(
        &input_path,
        format!(
            r#"
schema_version = 1
mode = "experimental_scf"

[units]
length = "bohr"
energy = "hartree"

[lattice]
bravais = "fcc"
a = {a_bohr:.15}

[kkr]
lmax = 1
v_mtz = {v_edge:.15}
eta = 0.02
spin = "nonmagnetic"

[k_mesh]
grid = [2, 2, 2]
symmetry = "fcc_oh"

[[components]]
label = "M"
concentration = 1.0
potential_csv = "pot_m.csv"
atomic_number = 1.0
core_electrons = 0.0
core_density_csv = "core_m.csv"

[scf]
allow_experimental = true
max_iterations = 25
energy_tol = 1e-6
charge_tol = 1e-8
potential_rms_tol = 1e-5
cpa_tol = 1e-10
contour_e_bot = -1.5
contour_points = 12
contour_min_imag = 0.01
checkpoint_file = "scf_ckpt.json"
resume = false

[scf.mixing]
scheme = "anderson"
beta = 0.35
history = 5
"#
        ),
    )
    .unwrap();

    // 1. Fresh integrated CLI SCF run (Workstream A -> Workstream C -> Workstream B).
    let output = Command::new(baandi_bin())
        .args([
            "kkr",
            input_path.to_str().unwrap(),
            "--output-dir",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run integrated baandi kkr experimental_scf");
    assert!(
        output.status.success(),
        "integrated baandi kkr experimental_scf failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let scf_bytes = fs::read(out_dir.join("kkr_scf_summary.json")).expect("read scf summary");
    let scf_json: serde_json::Value = serde_json::from_slice(&scf_bytes).expect("parse scf json");
    let prov_json: serde_json::Value =
        serde_json::from_slice(&fs::read(out_dir.join("kkr_provenance.json")).unwrap())
            .expect("parse provenance json");

    assert_eq!(prov_json["scope"], "experimental_asa_scf");
    assert_eq!(prov_json["verification_status"], "experimental_unvalidated");
    assert_eq!(
        prov_json["output_sha256s"]["kkr_scf_summary.json"]
            .as_str()
            .unwrap(),
        sha256_hex(&scf_bytes)
    );
    assert_eq!(scf_json["converged"], true);
    let e_tot = scf_json["total_energy_ha"].as_f64().unwrap();
    let e_fermi = scf_json["e_fermi_ha"].as_f64().unwrap();
    assert!(e_tot.is_finite());
    assert!(e_fermi.is_finite());
    let last_hist = scf_json["history"]
        .as_array()
        .expect("scf history array")
        .last()
        .expect("non-empty scf history");
    assert!(last_hist["charge_neutrality_err"].as_f64().unwrap() <= 1e-8);
    assert!(last_hist["potential_rms_ha"].as_f64().unwrap() <= 1e-5);

    // Verify transactional SHA-256 checkpoint committed on disk.
    let store = FileTransactionalKkrStore::new(&ckpt_path);
    let ckpt_sha = store
        .read_verified_payload_sha256()
        .expect("verify checkpoint sha256")
        .expect("checkpoint file must exist");
    assert_eq!(ckpt_sha.len(), 64);

    // 2. Transactional resume from the committed converged checkpoint into a fresh output dir.
    let resume_input = dir.join("scf_resume.toml");
    let resume_toml = fs::read_to_string(&input_path)
        .unwrap()
        .replace("resume = false", "resume = true")
        .replace(
            "checkpoint_file = \"scf_ckpt.json\"",
            &format!("checkpoint_file = \"{}\"", ckpt_path.display()),
        );
    fs::write(&resume_input, resume_toml).unwrap();
    let resume_out = dir.join("out_scf_resume");

    let resume_output = Command::new(baandi_bin())
        .args([
            "kkr",
            resume_input.to_str().unwrap(),
            "--output-dir",
            resume_out.to_str().unwrap(),
        ])
        .output()
        .expect("run resumed baandi kkr experimental_scf");
    assert!(
        resume_output.status.success(),
        "resumed baandi kkr experimental_scf failed:\nstderr={}",
        String::from_utf8_lossy(&resume_output.stderr)
    );
    let resume_scf: serde_json::Value =
        serde_json::from_slice(&fs::read(resume_out.join("kkr_scf_summary.json")).unwrap())
            .expect("parse resumed scf summary");
    assert_eq!(resume_scf["converged"], true);
    assert!((resume_scf["total_energy_ha"].as_f64().unwrap() - e_tot).abs() < 1e-14);
    assert!(resume_scf["resumed_from_iteration"].as_u64().is_some());

    let _ = fs::remove_dir_all(&dir);
}
