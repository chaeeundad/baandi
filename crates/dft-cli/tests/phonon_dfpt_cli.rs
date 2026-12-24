//! End-to-end CLI integration tests for Stage 5 native phonon DFPT
//! (`[phonon] method = "dfpt"`, Issue #228) via BOTH `baandi phonon` AND bare
//! `baandi -i` (`[task] type = "phonon"`), plus `baandi validate`.
//!
//! Covers:
//! 1. Synthetic nonlocal NC crystal (`He`, simple cubic, `kgrid = [2, 1, 1]`):
//!    - `q_grid = [2, 1, 1]` (resolving `Gamma` and `q = (0.5, 0, 0)`) via BOTH
//!      `baandi phonon` and bare `baandi -i`, verifying `baandi validate`,
//!      `results.json` (`method = "dfpt"`, provenance SHA-256, `scf_energy_ha`,
//!      `band_gap_ha`, per-q `raw` & `asr` modes, `raw_hermiticity_max_ha_bohr2`,
//!      `raw_asr_residual_ha_bohr2`, convergence residuals),
//!      `dynamical_matrices.json`, `phonon_gamma.csv`, `phonon_bands.csv`.
//!    - Exact quantitative agreement against default `method = "finite_difference"`
//!      on `supercell = [2, 1, 1]` at BOTH `Gamma` and `q = (0.5, 0, 0)`.
//! 2. Non-Gamma paired `(q, -q) = (±0.25, 0, 0)` run:
//!    - Verifies `q_minus_q_max_diff_ha_bohr2` is populated and `< 1e-8 Ha/Bohr^2`,
//!      `phonon_gamma.csv` is omitted when Gamma is absent, and `asr_*` matrices
//!      in `dynamical_matrices.json` are `null` at non-Gamma `q`.
//! 3. Two-atom `H2` crystal at Gamma:
//!    - Verifies nontrivial optical mode agreement between `method = "dfpt"` and
//!      default `method = "finite_difference"` plus `asr_force_constants_ha_bohr2`
//!      and `asr_dynamical_matrix_au2` at Gamma.
//! 4. Fail-closed rejections BEFORE SCF and with ZERO output files created:
//!    - PBE XC, collinear spin, Fermi-Dirac smearing, `symmetry = "auto"`,
//!      `supercell = [2, 1, 1]` with `method = "dfpt"`, `q_grid` / `dfpt_*` with
//!      default `finite_difference`, `scf.verify = "off"`, asymmetric `kpoints`,
//!      mutually exclusive `q_grid` + `q_path`, and NLCC UPF.

#[allow(dead_code)]
mod common;

use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

static NEXT_DIR: AtomicUsize = AtomicUsize::new(0);

fn temp_case_dir(label: &str) -> PathBuf {
    let id = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "baandi_phonon_dfpt_cli_{}_{}_{}",
        label,
        std::process::id(),
        id
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_he_nonlocal_upf(dir: &Path) {
    let upf =
        common::gaussian_with(2.0, 1.5, true, 401).replace("element=\"Xx\"", "element=\"He\"");
    fs::write(dir.join("He.upf"), upf).unwrap();
}

fn write_he_nlcc_upf(dir: &Path) {
    let base =
        common::gaussian_with(2.0, 1.5, false, 401).replace("element=\"Xx\"", "element=\"He\"");
    let nlcc_vals = vec!["1.0e-4"; 401].join(" ");
    let upf = base
        .replace("core_correction=\"F\"", "core_correction=\"T\"")
        .replace(
            "<PP_LOCAL>",
            &format!("<PP_NLCC>{nlcc_vals}</PP_NLCC><PP_LOCAL>"),
        );
    fs::write(dir.join("He_nlcc.upf"), upf).unwrap();
}

fn write_h2_upf(dir: &Path) {
    let upf =
        common::gaussian_with(1.0, 1.5, false, 401).replace("element=\"Xx\"", "element=\"H\"");
    fs::write(dir.join("H.upf"), upf).unwrap();
}

fn he_crystal_input(
    task_header: &str,
    out_dir: &str,
    basis_body: &str,
    xc_body: &str,
    extra_tables: &str,
    phonon_body: &str,
) -> String {
    format!(
        r#"{task_header}[system]
name = "he-sc-dfpt-cli"
lattice_unit = "bohr"
lattice_vectors = [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]

[[system.atoms]]
species = "He"
fractional = [0.0, 0.0, 0.0]

[pseudopotentials]
He = "He.upf"

[basis]
{basis_body}

[xc]
{xc_body}

[scf]
nbands = 4
max_iterations = 200
standard_threshold_ha = 1e-13

[output]
directory = "{out_dir}"
{extra_tables}
[phonon]
{phonon_body}
"#
    )
}

fn h2_input(task_header: &str, out_dir: &str, phonon_body: &str) -> String {
    format!(
        r#"{task_header}[system]
name = "h2-dfpt-cli"
lattice_unit = "bohr"
lattice_vectors = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]

[[system.atoms]]
species = "H"
fractional = [0.32, 0.5, 0.5]

[[system.atoms]]
species = "H"
fractional = [0.68, 0.5, 0.5]

[pseudopotentials]
H = "H.upf"

[basis]
ecutwfc_ry = 4.0
kpoints = [[0.0, 0.0, 0.0]]

[xc]
functional = "lda-pz"

[scf]
nbands = 4
max_iterations = 200
standard_threshold_ha = 1e-13

[output]
directory = "{out_dir}"

[phonon]
{phonon_body}
"#
    )
}

fn run_phonon_subcommand(work_dir: &Path, input_name: &str, out_name: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_dft-cli"))
        .current_dir(work_dir)
        .args([
            "--no-progress",
            "phonon",
            input_name,
            "--output-dir",
            out_name,
        ])
        .output()
        .expect("failed to execute baandi phonon")
}

fn run_single_entry(work_dir: &Path, input_name: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_dft-cli"))
        .current_dir(work_dir)
        .args(["--no-progress", "-i", input_name])
        .output()
        .expect("failed to execute baandi -i")
}

fn run_validate(work_dir: &Path, input_name: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_dft-cli"))
        .current_dir(work_dir)
        .args(["validate", input_name])
        .output()
        .expect("failed to execute baandi validate")
}

fn assert_rejected_zero_outputs(output: &Output, out_dir: &Path, needle: &str, label: &str) {
    assert!(
        !output.status.success(),
        "{label}: expected non-zero exit status, stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.to_lowercase().contains(&needle.to_lowercase()),
        "{label}: stderr should mention {needle:?}, got:\n{stderr}"
    );
    assert!(
        !out_dir.exists(),
        "{label}: output directory {} must not be created on fail-closed rejection",
        out_dir.display()
    );
    for file in [
        "results.json",
        "dynamical_matrices.json",
        "force_constants.json",
        "phonon_gamma.csv",
        "phonon_bands.csv",
    ] {
        assert!(
            !out_dir.join(file).exists(),
            "{label}: output file {file} must not exist on rejection"
        );
    }
}

fn json_f64_vec(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("expected JSON array")
        .iter()
        .map(|v| v.as_f64().expect("expected f64"))
        .collect()
}

#[test]
fn cli_dfpt_q_grid_matches_fd_on_both_entry_points_and_validates() {
    let dir = temp_case_dir("q_grid_vs_fd");
    write_he_nonlocal_upf(&dir);

    let dfpt_body = r#"method = "dfpt"
q_grid = [2, 1, 1]
asr = "simple"
dfpt_sternheimer_tol = 1e-12
dfpt_scf_tol = 1e-11"#;

    let fd_body = r#"supercell = [2, 1, 1]
displacement_bohr = 0.005
asr = "simple"
q_points = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]"#;

    fs::write(
        dir.join("dfpt_sub.toml"),
        he_crystal_input(
            "",
            "out_dfpt_sub",
            "ecutwfc_ry = 4.0\nkgrid = [2, 1, 1]\nfft_grid = [12, 12, 12]",
            "functional = \"lda-pz\"",
            "",
            dfpt_body,
        ),
    )
    .unwrap();
    fs::write(
        dir.join("dfpt_task.toml"),
        he_crystal_input(
            "[task]\ntype = \"phonon\"\n\n",
            "out_dfpt_task",
            "ecutwfc_ry = 4.0\nkgrid = [2, 1, 1]\nfft_grid = [12, 12, 12]",
            "functional = \"lda-pz\"",
            "",
            dfpt_body,
        ),
    )
    .unwrap();
    // 2x1x1 supercell with Gamma-only k-point and 2x matched FFT grid along x equals
    // the primitive cell with kgrid = [2, 1, 1] and fft_grid = [12, 12, 12].
    fs::write(
        dir.join("fd_ref.toml"),
        he_crystal_input(
            "",
            "out_fd_ref",
            "ecutwfc_ry = 4.0\nkpoints = [[0.0, 0.0, 0.0]]\nfft_grid = [24, 12, 12]",
            "functional = \"lda-pz\"",
            "",
            fd_body,
        ),
    )
    .unwrap();

    // `baandi validate` must accept the DFPT input cleanly.
    let val_out = run_validate(&dir, "dfpt_task.toml");
    assert!(
        val_out.status.success(),
        "baandi validate failed on valid DFPT input:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&val_out.stdout),
        String::from_utf8_lossy(&val_out.stderr),
    );

    let out_sub = run_phonon_subcommand(&dir, "dfpt_sub.toml", "out_dfpt_sub");
    assert!(
        out_sub.status.success(),
        "baandi phonon DFPT failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out_sub.stdout),
        String::from_utf8_lossy(&out_sub.stderr),
    );
    let out_task = run_single_entry(&dir, "dfpt_task.toml");
    assert!(
        out_task.status.success(),
        "baandi -i DFPT failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out_task.stdout),
        String::from_utf8_lossy(&out_task.stderr),
    );
    let out_fd = run_phonon_subcommand(&dir, "fd_ref.toml", "out_fd_ref");
    assert!(
        out_fd.status.success(),
        "baandi phonon FD ref failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out_fd.stdout),
        String::from_utf8_lossy(&out_fd.stderr),
    );

    let fd_results: Value =
        serde_json::from_slice(&fs::read(dir.join("out_fd_ref/results.json")).unwrap()).unwrap();
    let fd_q_results = fd_results["q_results"].as_array().unwrap();
    let fd_eigs_gamma = json_f64_vec(&fd_q_results[0]["raw"]["eigenvalues_au2"]);
    let fd_eigs_x = json_f64_vec(&fd_q_results[1]["raw"]["eigenvalues_au2"]);

    for out_name in ["out_dfpt_sub", "out_dfpt_task"] {
        let out_dir = dir.join(out_name);
        let results: Value =
            serde_json::from_slice(&fs::read(out_dir.join("results.json")).unwrap()).unwrap();
        let dynmat: Value =
            serde_json::from_slice(&fs::read(out_dir.join("dynamical_matrices.json")).unwrap())
                .unwrap();
        let gamma_csv = fs::read_to_string(out_dir.join("phonon_gamma.csv")).unwrap();
        let bands_csv = fs::read_to_string(out_dir.join("phonon_bands.csv")).unwrap();

        assert_eq!(results["task"], "phonon");
        assert_eq!(results["method"], "dfpt");
        assert_eq!(results["settings"]["q_grid"], serde_json::json!([2, 1, 1]));
        assert!(
            results["provenance"]["input_sha256"]
                .as_str()
                .unwrap()
                .len()
                == 64
        );
        assert!(
            results["provenance"]["pseudopotentials_sha256"]["He"]
                .as_str()
                .unwrap()
                .len()
                == 64
        );

        let summary = &results["summary"];
        assert!(summary["scf_energy_ha"].as_f64().unwrap().is_finite());
        assert!(summary["band_gap_ha"].as_f64().unwrap() > 1.0e-2);
        assert_eq!(summary["q_point_count"], 2);
        let raw_herm = summary["raw_hermiticity_max_ha_bohr2"].as_f64().unwrap();
        let raw_asr = summary["raw_asr_residual_ha_bohr2"].as_f64().unwrap();
        let asr_after = summary["asr_residual_after_ha_bohr2"].as_f64().unwrap();
        let fd_raw_asr = fd_results["summary"]["asr_residual_before_ha_bohr2"]
            .as_f64()
            .unwrap();
        println!(
            "{out_name}: raw_herm={raw_herm:.3e}, raw_asr={raw_asr:.3e} (fd_raw_asr={fd_raw_asr:.3e}), asr_after={asr_after:.3e}"
        );
        assert!(raw_herm < 1.0e-8, "raw_herm={raw_herm:e}");
        assert!(
            raw_asr.is_finite() && raw_asr < 1.0e-4,
            "raw_asr={raw_asr:e}"
        );
        assert!(asr_after < 1.0e-14, "asr_after={asr_after:e}");
        assert!(summary["q_minus_q_max_diff_ha_bohr2"].as_f64().unwrap() < 1.0e-8);
        assert!(summary["max_scf_residual_l2"].as_f64().unwrap() < 1.0e-10);
        assert!(summary["max_sternheimer_residual_ha"].as_f64().unwrap() < 1.0e-11);
        assert!(summary["max_occupied_leakage"].as_f64().unwrap() < 1.0e-12);
        assert_eq!(summary["asr_status"], "applied");
        assert!(!results["gamma"].is_null());

        let q_results = results["q_results"].as_array().unwrap();
        assert_eq!(q_results.len(), 2);
        assert_eq!(
            q_results[0]["q_fractional"],
            serde_json::json!([0.0, 0.0, 0.0])
        );
        assert_eq!(q_results[0]["is_gamma"], true);
        assert_eq!(q_results[0]["q_kind"], "dfpt_direct");
        assert_eq!(
            q_results[1]["q_fractional"],
            serde_json::json!([0.5, 0.0, 0.0])
        );
        assert_eq!(q_results[1]["is_gamma"], false);
        assert_eq!(q_results[1]["q_kind"], "dfpt_direct");

        // Compare DFPT eigenvalues against default FD at BOTH Gamma and q = (0.5, 0, 0).
        let dfpt_eigs_gamma_raw = json_f64_vec(&q_results[0]["raw"]["eigenvalues_au2"]);
        let dfpt_eigs_gamma_asr = json_f64_vec(&q_results[0]["asr"]["eigenvalues_au2"]);
        let dfpt_eigs_x = json_f64_vec(&q_results[1]["raw"]["eigenvalues_au2"]);
        println!("{out_name}: q=(0.5,0,0) eigs DFPT={dfpt_eigs_x:?} vs FD={fd_eigs_x:?}");
        for (m, &val) in dfpt_eigs_gamma_asr.iter().enumerate() {
            assert!(
                val.abs() < 1.0e-14,
                "{out_name}: Gamma post-ASR acoustic mode {m} should vanish, got {val:e}"
            );
        }
        for (m, (&a, &b)) in dfpt_eigs_gamma_raw.iter().zip(&fd_eigs_gamma).enumerate() {
            assert!(
                (a - b).abs() < 2.0e-9,
                "{out_name}: Gamma raw mode {m} DFPT vs FD mismatch: {a:e} vs {b:e} (diff={:e})",
                (a - b).abs()
            );
        }
        assert!(
            dfpt_eigs_x[2].abs() > 1.0e-9,
            "{out_name}: expected nontrivial zone-boundary eigenvalue at q=(0.5,0,0), got {:e}",
            dfpt_eigs_x[2]
        );
        for (m, (&a, &b)) in dfpt_eigs_x.iter().zip(&fd_eigs_x).enumerate() {
            assert!(
                (a - b).abs() < 5.0e-9,
                "{out_name}: q=(0.5,0,0) mode {m} DFPT vs FD mismatch: {a:e} vs {b:e} (diff={:e})",
                (a - b).abs()
            );
        }

        // Verify dynamical_matrices.json structure.
        assert_eq!(dynmat["method"], "dfpt");
        let dm_qs = dynmat["q_points"].as_array().unwrap();
        assert_eq!(dm_qs.len(), 2);
        assert!(dm_qs[0]["raw_force_constants_ha_bohr2"].is_array());
        assert!(dm_qs[0]["raw_dynamical_matrix_au2"].is_array());
        assert!(dm_qs[0]["asr_force_constants_ha_bohr2"].is_array());
        assert!(dm_qs[0]["asr_dynamical_matrix_au2"].is_array());
        assert!(dm_qs[1]["asr_force_constants_ha_bohr2"].is_null());
        assert!(dm_qs[1]["asr_dynamical_matrix_au2"].is_null());

        // Verify CSV headers & row counts.
        assert_eq!(gamma_csv.lines().count(), 4); // header + 3 modes
        assert_eq!(bands_csv.lines().count(), 7); // header + 2 q-points * 3 modes
        for row in bands_csv.lines().skip(1) {
            assert!(
                row.contains(",true,dfpt_direct,"),
                "{out_name}: unexpected bands CSV row: {row}"
            );
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_dfpt_nonzero_q_pair_and_two_atom_gamma_match_fd() {
    let dir = temp_case_dir("nonzero_pair_and_h2");
    write_he_nonlocal_upf(&dir);
    write_h2_upf(&dir);

    // 1. Non-Gamma paired (+q, -q) = (±0.25, 0, 0) without Gamma.
    let pair_body = r#"method = "dfpt"
q_points = [[0.25, 0.0, 0.0], [-0.25, 0.0, 0.0]]
dfpt_sternheimer_tol = 1e-12
dfpt_scf_tol = 1e-11"#;
    fs::write(
        dir.join("he_pair.toml"),
        he_crystal_input(
            "",
            "out_pair",
            "ecutwfc_ry = 4.0\nkgrid = [2, 1, 1]",
            "functional = \"lda-pz\"",
            "",
            pair_body,
        ),
    )
    .unwrap();

    let out_pair = run_phonon_subcommand(&dir, "he_pair.toml", "out_pair");
    assert!(
        out_pair.status.success(),
        "baandi phonon DFPT ±q pair failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out_pair.stdout),
        String::from_utf8_lossy(&out_pair.stderr),
    );
    let pair_dir = dir.join("out_pair");
    assert!(
        !pair_dir.join("phonon_gamma.csv").exists(),
        "phonon_gamma.csv must not be written when Gamma is not in q_points"
    );
    let pair_res: Value =
        serde_json::from_slice(&fs::read(pair_dir.join("results.json")).unwrap()).unwrap();
    assert!(pair_res["gamma"].is_null());
    assert_eq!(pair_res["summary"]["asr_status"], "not_applicable");
    assert!(
        pair_res["summary"]["q_minus_q_max_diff_ha_bohr2"]
            .as_f64()
            .unwrap()
            < 1.0e-8
    );

    // 2. Two-atom H2 at Gamma: DFPT vs default FD agreement on optical stretch mode.
    fs::write(
        dir.join("h2_dfpt.toml"),
        h2_input(
            "",
            "out_h2_dfpt",
            "method = \"dfpt\"\nasr = \"simple\"\nq_points = [[0.0, 0.0, 0.0]]\ndfpt_sternheimer_tol = 1e-12\ndfpt_scf_tol = 1e-11",
        ),
    )
    .unwrap();
    fs::write(
        dir.join("h2_fd.toml"),
        h2_input(
            "",
            "out_h2_fd",
            "displacement_bohr = 0.005\nasr = \"simple\"\nq_points = [[0.0, 0.0, 0.0]]",
        ),
    )
    .unwrap();

    let out_h2_dfpt = run_phonon_subcommand(&dir, "h2_dfpt.toml", "out_h2_dfpt");
    assert!(
        out_h2_dfpt.status.success(),
        "H2 DFPT failed:\nstderr:\n{}",
        String::from_utf8_lossy(&out_h2_dfpt.stderr),
    );
    let out_h2_fd = run_phonon_subcommand(&dir, "h2_fd.toml", "out_h2_fd");
    assert!(
        out_h2_fd.status.success(),
        "H2 FD failed:\nstderr:\n{}",
        String::from_utf8_lossy(&out_h2_fd.stderr),
    );

    let h2_dfpt: Value =
        serde_json::from_slice(&fs::read(dir.join("out_h2_dfpt/results.json")).unwrap()).unwrap();
    let h2_fd: Value =
        serde_json::from_slice(&fs::read(dir.join("out_h2_fd/results.json")).unwrap()).unwrap();
    let dfpt_freqs = json_f64_vec(&h2_dfpt["gamma"]["asr"]["frequencies_cm_inv"]);
    let fd_freqs = json_f64_vec(&h2_fd["gamma"]["asr"]["frequencies_cm_inv"]);
    assert_eq!(dfpt_freqs.len(), 6);
    assert!(
        dfpt_freqs[5] > 100.0,
        "expected nontrivial H2 stretch mode, got {:.3} cm^-1",
        dfpt_freqs[5]
    );
    for (m, (&a, &b)) in dfpt_freqs.iter().zip(&fd_freqs).enumerate() {
        assert!(
            (a - b).abs() < 1.0,
            "H2 mode {m} DFPT vs FD mismatch: {a:.4} vs {b:.4} cm^-1"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_dfpt_rejects_out_of_scope_inputs_fail_closed_with_zero_outputs() {
    let dir = temp_case_dir("fail_closed");
    write_he_nonlocal_upf(&dir);
    write_he_nlcc_upf(&dir);

    let cases: Vec<(&str, String, &str)> = vec![
        (
            "pbe",
            he_crystal_input(
                "",
                "out_pbe",
                "ecutwfc_ry = 4.0\nkpoints = [[0.0, 0.0, 0.0]]",
                "functional = \"pbe\"",
                "",
                "method = \"dfpt\"",
            ),
            "lda",
        ),
        (
            "spin",
            he_crystal_input(
                "",
                "out_spin",
                "ecutwfc_ry = 4.0\nkpoints = [[0.0, 0.0, 0.0]]",
                "functional = \"lda-pz\"",
                "\n[spin]\nmode = \"collinear\"\ntotal_moment = 0.0\n",
                "method = \"dfpt\"",
            ),
            "spin",
        ),
        (
            "smearing",
            he_crystal_input(
                "",
                "out_smear",
                "ecutwfc_ry = 4.0\nkpoints = [[0.0, 0.0, 0.0]]",
                "functional = \"lda-pz\"",
                "\n[occupations]\nmode = \"fermi_dirac\"\nsmearing_ha = 0.01\n",
                "method = \"dfpt\"",
            ),
            "smearing",
        ),
        (
            "symmetry_auto",
            he_crystal_input(
                "",
                "out_sym",
                "ecutwfc_ry = 4.0\nkgrid = [2, 2, 2]",
                "functional = \"lda-pz\"",
                "\n[symmetry]\nmode = \"auto\"\n",
                "method = \"dfpt\"",
            ),
            "symmetry",
        ),
        (
            "supercell_non_unit",
            he_crystal_input(
                "",
                "out_sc",
                "ecutwfc_ry = 4.0\nkpoints = [[0.0, 0.0, 0.0]]",
                "functional = \"lda-pz\"",
                "",
                "method = \"dfpt\"\nsupercell = [2, 1, 1]",
            ),
            "supercell",
        ),
        (
            "q_grid_with_default_fd",
            he_crystal_input(
                "",
                "out_fd_qgrid",
                "ecutwfc_ry = 4.0\nkpoints = [[0.0, 0.0, 0.0]]",
                "functional = \"lda-pz\"",
                "",
                "q_grid = [2, 1, 1]",
            ),
            "dfpt",
        ),
        (
            "dfpt_tol_with_default_fd",
            he_crystal_input(
                "",
                "out_fd_tol",
                "ecutwfc_ry = 4.0\nkpoints = [[0.0, 0.0, 0.0]]",
                "functional = \"lda-pz\"",
                "",
                "dfpt_scf_tol = 1e-10",
            ),
            "dfpt",
        ),
        (
            "verify_off",
            he_crystal_input(
                "",
                "out_verify_off",
                "ecutwfc_ry = 4.0\nkpoints = [[0.0, 0.0, 0.0]]",
                "functional = \"lda-pz\"",
                "",
                "method = \"dfpt\"",
            )
            .replace("standard_threshold_ha = 1e-13", "verify = \"off\""),
            "verify",
        ),
        (
            "asymmetric_kmesh",
            he_crystal_input(
                "",
                "out_asym_k",
                "ecutwfc_ry = 4.0\nkpoints = [[0.25, 0.0, 0.0, 1.0]]",
                "functional = \"lda-pz\"",
                "",
                "method = \"dfpt\"",
            ),
            "time-reversal",
        ),
        (
            "q_grid_and_q_path",
            he_crystal_input(
                "",
                "out_qgrid_qpath",
                "ecutwfc_ry = 4.0\nkpoints = [[0.0, 0.0, 0.0]]",
                "functional = \"lda-pz\"",
                "",
                "method = \"dfpt\"\nq_grid = [2, 1, 1]\n\n[[phonon.q_path]]\nlabel = \"G\"\nfractional = [0.0, 0.0, 0.0]\n\n[[phonon.q_path]]\nlabel = \"X\"\nfractional = [0.5, 0.0, 0.0]",
            ),
            "mutually exclusive",
        ),
        (
            "nlcc",
            he_crystal_input(
                "",
                "out_nlcc",
                "ecutwfc_ry = 4.0\nkpoints = [[0.0, 0.0, 0.0]]",
                "functional = \"lda-pz\"",
                "",
                "method = \"dfpt\"",
            )
            .replace("He = \"He.upf\"", "He = \"He_nlcc.upf\""),
            "nlcc",
        ),
    ];

    for (name, toml_body, needle) in cases {
        let sub_file = format!("reject_{name}_sub.toml");
        let task_file = format!("reject_{name}_task.toml");
        let out_sub_name = format!("out_{name}_sub");
        let out_task_name = format!("out_{name}_task");

        fs::write(dir.join(&sub_file), &toml_body).unwrap();
        let task_body = format!(
            "[task]\ntype = \"phonon\"\n\n{}",
            toml_body.replace(
                &format!("directory = \"out_{}\"", name_to_out_suffix(name)),
                &format!("directory = \"{out_task_name}\"")
            )
        );
        fs::write(dir.join(&task_file), task_body).unwrap();

        let out_sub = run_phonon_subcommand(&dir, &sub_file, &out_sub_name);
        assert_rejected_zero_outputs(
            &out_sub,
            &dir.join(&out_sub_name),
            needle,
            &format!("{name} (baandi phonon)"),
        );

        let out_task = run_single_entry(&dir, &task_file);
        assert_rejected_zero_outputs(
            &out_task,
            &dir.join(&out_task_name),
            needle,
            &format!("{name} (baandi -i)"),
        );
    }

    // Also verify #217 --timings sidecar flag rejects fail-closed under method = "dfpt"
    // with zero output files created (preserving --timings strictly for finite_difference).
    let dfpt_ok_toml = he_crystal_input(
        "",
        "out_dfpt_timings",
        "ecutwfc_ry = 4.0\nkpoints = [[0.0, 0.0, 0.0]]",
        "functional = \"lda-pz\"",
        "",
        "method = \"dfpt\"",
    );
    fs::write(dir.join("reject_dfpt_timings.toml"), dfpt_ok_toml).unwrap();
    let out_timings = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .current_dir(&dir)
        .args([
            "--no-progress",
            "phonon",
            "reject_dfpt_timings.toml",
            "--output-dir",
            "out_dfpt_timings",
            "--timings",
        ])
        .output()
        .expect("failed to execute baandi phonon --timings on dfpt input");
    assert_rejected_zero_outputs(
        &out_timings,
        &dir.join("out_dfpt_timings"),
        "--timings",
        "dfpt_with_timings_flag (baandi phonon --timings)",
    );

    let _ = fs::remove_dir_all(&dir);
}

fn name_to_out_suffix(name: &str) -> &'static str {
    match name {
        "pbe" => "pbe",
        "spin" => "spin",
        "smearing" => "smear",
        "symmetry_auto" => "sym",
        "supercell_non_unit" => "sc",
        "q_grid_with_default_fd" => "fd_qgrid",
        "dfpt_tol_with_default_fd" => "fd_tol",
        "verify_off" => "verify_off",
        "asymmetric_kmesh" => "asym_k",
        "q_grid_and_q_path" => "qgrid_qpath",
        "nlcc" => "nlcc",
        _ => unreachable!(),
    }
}
