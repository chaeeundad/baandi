//! End-to-end CLI integration tests for Phase 1B native central FD phonons
//! (`baandi phonon` AND bare `baandi -i` with `[task] type = "phonon"`).
//!
//! Covers:
//! (a) `supercell = [1, 1, 1]` with non-Gamma `q_points` -> fail-closed rejection
//!     before any SCF run and with ZERO output files created on BOTH entry points.
//! (b) `supercell = [1, 1, 1]` with non-Gamma `q_path` -> fail-closed rejection
//!     before any SCF run and with ZERO output files created on BOTH entry points.
//! (c) `supercell = [1, 1, 1]` with Gamma modulo integer reciprocal vectors
//!     (`[[0.0, 0.0, 0.0], [1.0, -1.0, 0.0]]`) -> accepted and executed cleanly on
//!     BOTH `baandi phonon` and bare `baandi -i`, emitting matching Gamma
//!     eigenvalues, `is_commensurate = true`, and `q_kind = "commensurate"`.
//! (d) `supercell = [2, 1, 1]` with mixed commensurate and Wigner-Seitz
//!     interpolated `q_points` -> verifies `results.json`, `force_constants.json`,
//!     and `phonon_bands.csv` emit `is_commensurate`/`q_kind`,
//!     `commensurate_q_count`/`interpolated_q_count`, `asr_converged`/`asr_status`/
//!     `asr_asymmetry_after_ha_bohr2`/`asr_warning`, and
//!     `electronic_k_mesh_basis = "supercell_reciprocal"`.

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
        "baandi_phonon_cli_{}_{}_{}",
        label,
        std::process::id(),
        id
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_h2_upf(dir: &Path) {
    let upf =
        common::gaussian_with(1.0, 1.5, false, 401).replace("element=\"Xx\"", "element=\"H\"");
    fs::write(dir.join("H.upf"), upf).unwrap();
}

fn write_he_upf(dir: &Path) {
    let upf =
        common::gaussian_with(2.0, 1.5, false, 401).replace("element=\"Xx\"", "element=\"He\"");
    fs::write(dir.join("He.upf"), upf).unwrap();
}

fn h2_input(task_header: &str, out_dir: &str, phonon_body: &str) -> String {
    format!(
        r#"{task_header}[system]
name = "h2-phonon-cli"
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
standard_threshold_ha = 1e-11

[output]
directory = "{out_dir}"

[phonon]
{phonon_body}
"#
    )
}

fn he_crystal_input(task_header: &str, out_dir: &str, phonon_body: &str) -> String {
    format!(
        r#"{task_header}[system]
name = "he-sc-phonon-cli"
lattice_unit = "bohr"
lattice_vectors = [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]

[[system.atoms]]
species = "He"
fractional = [0.0, 0.0, 0.0]

[pseudopotentials]
He = "He.upf"

[basis]
ecutwfc_ry = 4.0
kpoints = [[0.0, 0.0, 0.0]]

[xc]
functional = "lda-pz"

[scf]
nbands = 4
max_iterations = 200
standard_threshold_ha = 1e-11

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

fn assert_rejected_1x1x1_zero_outputs(output: &Output, out_dir: &Path, label: &str) {
    assert!(
        !output.status.success(),
        "{label}: expected non-zero exit status, stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("1x1x1") && stderr.contains("supercell"),
        "{label}: stderr must mention 1x1x1 and supercell, got:\n{stderr}"
    );
    assert!(
        !out_dir.exists(),
        "{label}: output directory {} must not be created when rejected fail-closed",
        out_dir.display()
    );
    for file in [
        "results.json",
        "force_constants.json",
        "phonon_timings.json",
        "phonon_gamma.csv",
        "phonon_bands.csv",
    ] {
        assert!(
            !out_dir.join(file).exists(),
            "{label}: output file {file} must not exist on rejection"
        );
    }
}

#[test]
fn cli_1x1x1_rejects_non_gamma_q_points_and_q_path_on_both_entry_points() {
    let dir = temp_case_dir("reject_1x1x1");
    write_h2_upf(&dir);

    // (a) Non-Gamma q_points with supercell = [1, 1, 1]
    let q_points_body = r#"supercell = [1, 1, 1]
q_points = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]"#;
    fs::write(
        dir.join("qpts_sub.toml"),
        h2_input("", "out_qpts_sub", q_points_body),
    )
    .unwrap();
    fs::write(
        dir.join("qpts_task.toml"),
        h2_input(
            "[task]\ntype = \"phonon\"\n\n",
            "out_qpts_task",
            q_points_body,
        ),
    )
    .unwrap();

    let out_a_sub = run_phonon_subcommand(&dir, "qpts_sub.toml", "out_qpts_sub");
    assert_rejected_1x1x1_zero_outputs(
        &out_a_sub,
        &dir.join("out_qpts_sub"),
        "q_points subcommand",
    );

    let out_a_task = run_single_entry(&dir, "qpts_task.toml");
    assert_rejected_1x1x1_zero_outputs(&out_a_task, &dir.join("out_qpts_task"), "q_points task");

    // (b) Non-Gamma q_path with supercell = [1, 1, 1]
    let q_path_body = r#"supercell = [1, 1, 1]
q_path_intervals = 4

[[phonon.q_path]]
label = "G"
fractional = [0.0, 0.0, 0.0]

[[phonon.q_path]]
label = "X"
fractional = [0.5, 0.0, 0.0]"#;
    fs::write(
        dir.join("qpath_sub.toml"),
        h2_input("", "out_qpath_sub", q_path_body),
    )
    .unwrap();
    fs::write(
        dir.join("qpath_task.toml"),
        h2_input(
            "[task]\ntype = \"phonon\"\n\n",
            "out_qpath_task",
            q_path_body,
        ),
    )
    .unwrap();

    let out_b_sub = run_phonon_subcommand(&dir, "qpath_sub.toml", "out_qpath_sub");
    assert_rejected_1x1x1_zero_outputs(&out_b_sub, &dir.join("out_qpath_sub"), "q_path subcommand");

    let out_b_task = run_single_entry(&dir, "qpath_task.toml");
    assert_rejected_1x1x1_zero_outputs(&out_b_task, &dir.join("out_qpath_task"), "q_path task");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_1x1x1_accepts_gamma_mod_z3_on_both_entry_points_and_emits_schema_metadata() {
    let dir = temp_case_dir("gamma_mod_z3");
    write_h2_upf(&dir);

    let phonon_body = r#"supercell = [1, 1, 1]
displacement_bohr = 0.01
asr = "simple"
q_points = [[0.0, 0.0, 0.0], [1.0, -1.0, 0.0]]"#;

    fs::write(
        dir.join("gamma_sub.toml"),
        h2_input("", "out_sub", phonon_body),
    )
    .unwrap();
    fs::write(
        dir.join("gamma_task.toml"),
        h2_input("[task]\ntype = \"phonon\"\n\n", "out_task", phonon_body),
    )
    .unwrap();

    let out_sub = run_phonon_subcommand(&dir, "gamma_sub.toml", "out_sub");
    assert!(
        out_sub.status.success(),
        "baandi phonon failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out_sub.stdout),
        String::from_utf8_lossy(&out_sub.stderr),
    );
    let out_task = run_single_entry(&dir, "gamma_task.toml");
    assert!(
        out_task.status.success(),
        "baandi -i (task.type=phonon) failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out_task.stdout),
        String::from_utf8_lossy(&out_task.stderr),
    );

    for out_name in ["out_sub", "out_task"] {
        let out_dir = dir.join(out_name);
        let results: Value =
            serde_json::from_slice(&fs::read(out_dir.join("results.json")).unwrap()).unwrap();
        let fc: Value =
            serde_json::from_slice(&fs::read(out_dir.join("force_constants.json")).unwrap())
                .unwrap();
        let bands_csv = fs::read_to_string(out_dir.join("phonon_bands.csv")).unwrap();

        assert_eq!(results["task"], "phonon");
        assert_eq!(
            results["conventions"]["electronic_k_mesh_basis"],
            "supercell_reciprocal"
        );
        assert_eq!(
            results["settings"]["electronic_k_mesh_basis"],
            "supercell_reciprocal"
        );
        assert_eq!(results["summary"]["commensurate_q_count"], 2);
        assert_eq!(results["summary"]["interpolated_q_count"], 0);
        assert_eq!(results["summary"]["asr_converged"], true);
        assert_eq!(results["summary"]["asr_status"], "applied");
        assert!(results["summary"]["asr_warning"].is_null());
        assert!(results["summary"]["asr_asymmetry_after_ha_bohr2"].is_number());

        assert_eq!(fc["asr_converged"], true);
        assert_eq!(fc["asr_status"], "applied");
        assert!(fc["asr_warning"].is_null());
        assert!(fc["asr_asymmetry_after_ha_bohr2"].is_number());

        let q_results = results["q_results"].as_array().unwrap();
        assert_eq!(q_results.len(), 2);
        for qr in q_results {
            assert_eq!(qr["is_commensurate"], true);
            assert_eq!(qr["q_kind"], "commensurate");
        }

        // Verify Gamma eigenvalues at [0,0,0] and [1,-1,0] match to machine precision
        // (including nontrivial optical stretch mode > 1e-8 au^-2).
        let eigs_0: Vec<f64> = q_results[0]["asr"]["eigenvalues_au2"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let eigs_1: Vec<f64> = q_results[1]["asr"]["eigenvalues_au2"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert_eq!(eigs_0.len(), 6);
        assert!(
            eigs_0[5] > 1.0e-8,
            "{out_name}: expected nontrivial optical stretch eigenvalue, got {:e}",
            eigs_0[5]
        );
        for (a, b) in eigs_0.iter().zip(&eigs_1) {
            assert!(
                (a - b).abs() < 1.0e-14,
                "{out_name}: [0,0,0] vs [1,-1,0] eigenvalue mismatch: {a:e} vs {b:e}"
            );
        }

        let header = bands_csv.lines().next().unwrap();
        assert!(
            header.contains(",is_commensurate,q_kind,"),
            "{out_name}: phonon_bands.csv missing is_commensurate,q_kind columns: {header}"
        );
        for line in bands_csv.lines().skip(1) {
            assert!(
                line.contains(",true,commensurate,"),
                "{out_name}: expected true,commensurate row in phonon_bands.csv: {line}"
            );
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_supercell_labels_commensurate_and_wigner_seitz_interpolated_q_points() {
    let dir = temp_case_dir("sc_2x1x1_labels");
    write_he_upf(&dir);

    let phonon_body = r#"supercell = [2, 1, 1]
displacement_bohr = 0.01
asr = "iterative"
asr_max_iterations = 50
asr_tolerance = 1e-12
q_points = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.25, 0.0, 0.0]]"#;

    fs::write(
        dir.join("he_sc.toml"),
        he_crystal_input("", "out_sc", phonon_body),
    )
    .unwrap();

    let out = run_phonon_subcommand(&dir, "he_sc.toml", "out_sc");
    assert!(
        out.status.success(),
        "baandi phonon 2x1x1 failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );

    let out_dir = dir.join("out_sc");
    let results: Value =
        serde_json::from_slice(&fs::read(out_dir.join("results.json")).unwrap()).unwrap();
    let fc: Value =
        serde_json::from_slice(&fs::read(out_dir.join("force_constants.json")).unwrap()).unwrap();
    let bands_csv = fs::read_to_string(out_dir.join("phonon_bands.csv")).unwrap();

    assert_eq!(
        results["conventions"]["electronic_k_mesh_basis"],
        "supercell_reciprocal"
    );
    assert_eq!(
        results["settings"]["electronic_k_mesh_basis"],
        "supercell_reciprocal"
    );
    assert_eq!(results["summary"]["commensurate_q_count"], 2);
    assert_eq!(results["summary"]["interpolated_q_count"], 1);
    assert_eq!(results["summary"]["asr_converged"], true);
    assert_eq!(results["summary"]["asr_status"], "converged");
    assert!(results["summary"]["asr_warning"].is_null());

    assert_eq!(fc["asr_converged"], true);
    assert_eq!(fc["asr_status"], "converged");
    assert!(fc["asr_warning"].is_null());

    let q_results = results["q_results"].as_array().unwrap();
    assert_eq!(q_results.len(), 3);
    assert_eq!(q_results[0]["is_commensurate"], true);
    assert_eq!(q_results[0]["q_kind"], "commensurate");
    assert_eq!(q_results[1]["is_commensurate"], true);
    assert_eq!(q_results[1]["q_kind"], "commensurate");
    assert_eq!(q_results[2]["is_commensurate"], false);
    assert_eq!(q_results[2]["q_kind"], "wigner_seitz_interpolated");

    let rows: Vec<&str> = bands_csv.lines().skip(1).collect();
    assert_eq!(rows.len(), 9); // 3 q-points * 3 modes
    assert!(rows[0].contains(",true,commensurate,"));
    assert!(rows[3].contains(",true,commensurate,"));
    assert!(rows[6].contains(",false,wigner_seitz_interpolated,"));

    // Public results.json stays deterministic and unchanged (no wall-clock timings).
    assert!(
        results.get("timings").is_none(),
        "public results.json must remain unchanged without wall-clock timings"
    );
    for d in results["displacements"].as_array().unwrap() {
        assert!(
            d.get("timings").is_none(),
            "public results.json displacement records must remain unchanged"
        );
    }

    // Verify observation-only Tier 0 timings sidecar phonon_timings.json.
    let timings: Value =
        serde_json::from_slice(&fs::read(out_dir.join("phonon_timings.json")).unwrap()).unwrap();
    assert_eq!(timings["schema"], "baandi-phonon-timings-1");
    assert!(timings["phonon_engine_s"].as_f64().unwrap() > 0.0);
    assert!(timings["supercell_setup_s"].as_f64().unwrap() >= 0.0);
    assert!(timings["equilibrium_eval_s"].as_f64().unwrap() > 0.0);
    assert!(timings["displacements_eval_s"].as_f64().unwrap() > 0.0);
    assert!(timings["force_constants_s"].as_f64().unwrap() >= 0.0);
    assert!(timings["dynamical_and_evd_s"].as_f64().unwrap() >= 0.0);
    assert!(timings["equilibrium"]["scf_maps_s"].as_f64().unwrap() > 0.0);
    assert!(timings["equilibrium"]["forces_s"].as_f64().unwrap() > 0.0);
    assert!(timings["equilibrium"]["setup_phases_s"].is_object());
    assert!(timings["equilibrium"]["force_stages_s"].is_object());
    assert_eq!(timings["displacements_sum"]["evaluation_count"], 6);
    assert_eq!(timings["all_evaluations_sum"]["evaluation_count"], 7);
    let disps = timings["displacements"].as_array().unwrap();
    assert_eq!(disps.len(), 6);
    for d in disps {
        assert!(d["timings"]["total_s"].as_f64().unwrap() > 0.0);
        assert!(d["timings"]["forces_s"].as_f64().unwrap() > 0.0);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_phonon_progress_stream_emits_per_evaluation_timings() {
    let dir = temp_case_dir("progress_timings");
    write_he_upf(&dir);

    let phonon_body = r#"supercell = [1, 1, 1]
displacement_bohr = 0.01
q_points = [[0.0, 0.0, 0.0]]"#;
    fs::write(
        dir.join("he_prog.toml"),
        he_crystal_input("", "out_prog", phonon_body),
    )
    .unwrap();

    // Run without --no-progress to verify per-evaluation boundaries in progress.jsonl.
    let out = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
        .current_dir(&dir)
        .args(["phonon", "he_prog.toml", "--output-dir", "out_prog"])
        .output()
        .expect("failed to execute baandi phonon");
    assert!(
        out.status.success(),
        "baandi phonon with progress failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );

    let progress_raw = fs::read_to_string(dir.join("out_prog/progress.jsonl")).unwrap();
    let events: Vec<Value> = progress_raw
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let eval_events: Vec<&Value> = events
        .iter()
        .filter(|e| e["event"] == "phonon_eval")
        .collect();
    assert_eq!(
        eval_events.len(),
        7,
        "expected 1 equilibrium + 6 displacements"
    );
    assert_eq!(eval_events[0]["kind"], "equilibrium");
    assert_eq!(eval_events[0]["index"], 1);
    assert_eq!(eval_events[0]["total"], 7);
    assert!(eval_events[0]["setup_s"].as_f64().unwrap() >= 0.0);
    assert!(eval_events[0]["scf_maps_s"].as_f64().unwrap() > 0.0);
    assert!(eval_events[0]["forces_s"].as_f64().unwrap() > 0.0);
    for (idx, ev) in eval_events.iter().enumerate().skip(1) {
        assert_eq!(ev["kind"], "displacement");
        assert_eq!(ev["index"], idx + 1);
        assert_eq!(ev["total"], 7);
        assert!(ev["wall_s"].as_f64().unwrap() > 0.0);
    }
    assert!(
        events
            .iter()
            .any(|e| e["event"] == "phase" && e["phase"] == "phonon")
    );
    assert!(
        events
            .iter()
            .any(|e| e["event"] == "phase" && e["phase"] == "output")
    );

    let _ = fs::remove_dir_all(&dir);
}
