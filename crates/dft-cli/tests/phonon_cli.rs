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

    // Default run keeps outputs deterministic and does not write supplemental phonon_timings.json.
    assert!(
        !out_dir.join("phonon_timings.json").exists(),
        "default baandi phonon must not write supplemental phonon_timings.json without --timings"
    );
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

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_phonon_default_and_opt_in_timings_preserve_outputs_and_progress_schema() {
    let dir = temp_case_dir("opt_in_timings_parity");
    write_he_upf(&dir);

    let phonon_body = r#"supercell = [1, 1, 1]
displacement_bohr = 0.01
q_points = [[0.0, 0.0, 0.0]]"#;
    fs::write(
        dir.join("he_opt.toml"),
        he_crystal_input("", "out_default", phonon_body),
    )
    .unwrap();

    // 1. Default run (with default progress stream active): no phonon_timings.json and no
    //    schema-changing progress events.
    let default_out = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
        .current_dir(&dir)
        .args(["phonon", "he_opt.toml", "--output-dir", "out_default"])
        .output()
        .expect("failed to execute default baandi phonon");
    assert!(
        default_out.status.success(),
        "default baandi phonon failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&default_out.stdout),
        String::from_utf8_lossy(&default_out.stderr),
    );
    let default_dir = dir.join("out_default");
    assert!(
        !default_dir.join("phonon_timings.json").exists(),
        "default run must not emit phonon_timings.json"
    );
    let default_progress = fs::read_to_string(default_dir.join("progress.jsonl")).unwrap();
    let default_events: Vec<Value> = default_progress
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert!(
        default_events.iter().all(|e| e["event"] != "phonon_eval"),
        "default progress.jsonl schema must remain unchanged"
    );

    // 2. Opt-in --timings run on the identical local fixture.
    let timed_out = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
        .current_dir(&dir)
        .args([
            "phonon",
            "he_opt.toml",
            "--output-dir",
            "out_timings",
            "--timings",
        ])
        .output()
        .expect("failed to execute baandi phonon --timings");
    assert!(
        timed_out.status.success(),
        "baandi phonon --timings failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&timed_out.stdout),
        String::from_utf8_lossy(&timed_out.stderr),
    );
    let timed_dir = dir.join("out_timings");

    // All four primary numerical outputs must be byte-identical between default and --timings.
    for name in [
        "results.json",
        "force_constants.json",
        "phonon_gamma.csv",
        "phonon_bands.csv",
    ] {
        let a = fs::read(default_dir.join(name)).unwrap();
        let b = fs::read(timed_dir.join(name)).unwrap();
        assert_eq!(
            a, b,
            "primary output {name} changed when --timings was enabled"
        );
    }

    // Progress stream schema remains unchanged even under --timings.
    let timed_progress = fs::read_to_string(timed_dir.join("progress.jsonl")).unwrap();
    let timed_events: Vec<Value> = timed_progress
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert!(
        timed_events.iter().all(|e| e["event"] != "phonon_eval"),
        "progress.jsonl schema must remain unchanged under --timings"
    );

    // Supplemental phonon_timings.json contains the full Tier 0 phase breakdown.
    let timings: Value =
        serde_json::from_slice(&fs::read(timed_dir.join("phonon_timings.json")).unwrap()).unwrap();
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
fn cli_phonon_supplemental_timings_write_failure_warns_preserves_primary_and_exits_zero() {
    let dir = temp_case_dir("timings_write_failure");
    write_he_upf(&dir);

    let phonon_body = r#"supercell = [1, 1, 1]
displacement_bohr = 0.01
q_points = [[0.0, 0.0, 0.0]]"#;
    fs::write(
        dir.join("he_fail.toml"),
        he_crystal_input("", "out_clean", phonon_body),
    )
    .unwrap();

    // Clean baseline for byte-for-byte primary output comparison.
    let clean = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
        .current_dir(&dir)
        .args([
            "--no-progress",
            "phonon",
            "he_fail.toml",
            "--output-dir",
            "out_clean",
        ])
        .output()
        .expect("failed to execute clean baseline baandi phonon");
    assert!(
        clean.status.success(),
        "clean baseline failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&clean.stdout),
        String::from_utf8_lossy(&clean.stderr),
    );

    // 1. Injected write failure: pre-create a directory at out_fail/phonon_timings.json.
    let fail_dir = dir.join("out_fail");
    let blocker = fail_dir.join("phonon_timings.json");
    fs::create_dir_all(&blocker).unwrap();

    let fail_run = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
        .current_dir(&dir)
        .args([
            "phonon",
            "he_fail.toml",
            "--output-dir",
            "out_fail",
            "--timings",
        ])
        .output()
        .expect("failed to execute baandi phonon --timings with blocked sidecar");
    let stderr = String::from_utf8_lossy(&fail_run.stderr);
    assert!(
        fail_run.status.success(),
        "supplemental phonon_timings.json write failure must still exit 0:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&fail_run.stdout),
        stderr,
    );
    assert!(
        stderr.contains("warning:") && stderr.contains("phonon_timings.json"),
        "expected stderr warning mentioning phonon_timings.json, got:\n{stderr}"
    );
    assert!(
        blocker.is_dir(),
        "blocked phonon_timings.json directory must remain untouched"
    );
    let prog_raw = fs::read_to_string(fail_dir.join("progress.jsonl")).unwrap();
    let prog_events: Vec<Value> = prog_raw
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert!(
        prog_events.iter().any(|e| {
            e["event"] == "warning"
                && e["source"] == "phonon"
                && e["message"]
                    .as_str()
                    .is_some_and(|m| m.contains("phonon_timings.json"))
        }),
        "expected advisory progress warning for failed phonon_timings.json write"
    );
    let clean_dir = dir.join("out_clean");
    for name in [
        "results.json",
        "force_constants.json",
        "phonon_gamma.csv",
        "phonon_bands.csv",
    ] {
        assert_eq!(
            fs::read(clean_dir.join(name)).unwrap(),
            fs::read(fail_dir.join(name)).unwrap(),
            "primary output {name} must remain intact and byte-identical after supplemental write failure"
        );
    }

    // 2. Injected input-path collision: input file itself is out_collide/phonon_timings.json.
    let collide_dir = dir.join("out_collide");
    fs::create_dir_all(&collide_dir).unwrap();
    let collide_input = collide_dir.join("phonon_timings.json");
    let collide_toml = he_crystal_input("", "out_collide", phonon_body)
        .replace("He = \"He.upf\"", "He = \"../He.upf\"");
    fs::write(&collide_input, &collide_toml).unwrap();

    let collide_run = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
        .current_dir(&dir)
        .args([
            "--no-progress",
            "phonon",
            "out_collide/phonon_timings.json",
            "--output-dir",
            "out_collide",
            "--timings",
        ])
        .output()
        .expect("failed to execute baandi phonon --timings with input collision");
    let collide_stderr = String::from_utf8_lossy(&collide_run.stderr);
    assert!(
        collide_run.status.success(),
        "supplemental phonon_timings.json collision must warn and exit 0:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&collide_run.stdout),
        collide_stderr,
    );
    assert!(
        collide_stderr.contains("warning:")
            && collide_stderr.contains("skipping supplemental phonon_timings.json"),
        "expected stderr collision warning, got:\n{collide_stderr}"
    );
    assert_eq!(
        fs::read_to_string(&collide_input).unwrap(),
        collide_toml,
        "input file colliding with phonon_timings.json must never be overwritten"
    );
    for name in [
        "results.json",
        "force_constants.json",
        "phonon_gamma.csv",
        "phonon_bands.csv",
    ] {
        assert!(
            collide_dir.join(name).is_file(),
            "primary output {name} must exist after supplemental collision"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

fn has_sidecar_temp_residue(dir: &Path) -> bool {
    fs::read_dir(dir).unwrap().filter_map(|e| e.ok()).any(|e| {
        e.file_name()
            .to_string_lossy()
            .starts_with(".phonon_timings.json.tmp.")
    })
}

#[test]
fn cli_phonon_timings_sidecar_exclusive_ownership_and_collision_safety() {
    let dir = temp_case_dir("timings_exclusive_ownership");
    write_he_upf(&dir);

    let phonon_body = r#"supercell = [1, 1, 1]
displacement_bohr = 0.01
q_points = [[0.0, 0.0, 0.0]]"#;
    fs::write(
        dir.join("he_sidecar.toml"),
        he_crystal_input("", "out_clean", phonon_body),
    )
    .unwrap();
    fs::write(
        dir.join("he_task.toml"),
        he_crystal_input(
            "[task]\ntype = \"phonon\"\n\n",
            "out_task_default",
            phonon_body,
        ),
    )
    .unwrap();

    // Baseline default run (timing off) for byte-identical scientific output checks.
    let clean = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .current_dir(&dir)
        .args([
            "--no-progress",
            "phonon",
            "he_sidecar.toml",
            "--output-dir",
            "out_clean",
        ])
        .output()
        .expect("failed to execute baseline baandi phonon");
    assert!(
        clean.status.success(),
        "baseline baandi phonon failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&clean.stdout),
        String::from_utf8_lossy(&clean.stderr),
    );
    let clean_dir = dir.join("out_clean");
    assert!(!clean_dir.join("phonon_timings.json").exists());

    // 1. Pre-existing regular file at phonon_timings.json is refused and never truncated.
    let existing_dir = dir.join("out_existing_file");
    fs::create_dir_all(&existing_dir).unwrap();
    let existing_sidecar = existing_dir.join("phonon_timings.json");
    let sentinel = b"{\"sentinel\":\"existing-sidecar-must-not-be-truncated\"}\n";
    fs::write(&existing_sidecar, sentinel).unwrap();

    let existing_run = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .current_dir(&dir)
        .args([
            "phonon",
            "he_sidecar.toml",
            "--output-dir",
            "out_existing_file",
            "--timings",
        ])
        .output()
        .expect("failed to execute baandi phonon --timings on existing sidecar");
    let existing_stderr = String::from_utf8_lossy(&existing_run.stderr);
    assert!(
        existing_run.status.success(),
        "existing sidecar collision must warn and exit 0:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&existing_run.stdout),
        existing_stderr,
    );
    assert!(
        existing_stderr.contains("warning:")
            && existing_stderr.contains("phonon_timings.json")
            && existing_stderr.contains("path collision"),
        "expected clear path-collision warning on stderr, got:\n{existing_stderr}"
    );
    assert_eq!(
        fs::read(&existing_sidecar).unwrap(),
        sentinel,
        "pre-existing phonon_timings.json must remain byte-for-byte unchanged"
    );
    assert!(
        !has_sidecar_temp_residue(&existing_dir),
        "no staging temp files may remain after collision"
    );
    let existing_progress = fs::read_to_string(existing_dir.join("progress.jsonl")).unwrap();
    let existing_events: Vec<Value> = existing_progress
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert!(
        existing_events.iter().any(|e| {
            e["event"] == "warning"
                && e["source"] == "phonon"
                && e["message"].as_str().is_some_and(|m| {
                    m.contains("phonon_timings.json") && m.contains("path collision")
                })
        }),
        "expected path-collision warning in progress.jsonl"
    );
    for name in [
        "results.json",
        "force_constants.json",
        "phonon_gamma.csv",
        "phonon_bands.csv",
    ] {
        assert_eq!(
            fs::read(clean_dir.join(name)).unwrap(),
            fs::read(existing_dir.join(name)).unwrap(),
            "primary output {name} changed on existing sidecar collision"
        );
    }

    // 2. Repeated --timings run in the same scratch directory creates the file on run 1,
    //    then refuses and preserves run 1's file unchanged on run 2.
    let repeat_dir = dir.join("out_repeat");
    let repeat_1 = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .current_dir(&dir)
        .args([
            "--no-progress",
            "phonon",
            "he_sidecar.toml",
            "--output-dir",
            "out_repeat",
            "--timings",
        ])
        .output()
        .expect("failed to execute first baandi phonon --timings");
    assert!(repeat_1.status.success());
    let first_sidecar_bytes = fs::read(repeat_dir.join("phonon_timings.json")).unwrap();
    let first_parsed: Value = serde_json::from_slice(&first_sidecar_bytes).unwrap();
    assert_eq!(first_parsed["schema"], "baandi-phonon-timings-1");
    assert!(!has_sidecar_temp_residue(&repeat_dir));

    let repeat_2 = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .current_dir(&dir)
        .args([
            "--no-progress",
            "phonon",
            "he_sidecar.toml",
            "--output-dir",
            "out_repeat",
            "--timings",
        ])
        .output()
        .expect("failed to execute second baandi phonon --timings");
    let repeat_2_stderr = String::from_utf8_lossy(&repeat_2.stderr);
    assert!(repeat_2.status.success());
    assert!(
        repeat_2_stderr.contains("warning:")
            && repeat_2_stderr.contains("phonon_timings.json")
            && repeat_2_stderr.contains("path collision"),
        "expected path-collision warning on repeated --timings run, got:\n{repeat_2_stderr}"
    );
    assert_eq!(
        fs::read(repeat_dir.join("phonon_timings.json")).unwrap(),
        first_sidecar_bytes,
        "repeated --timings run must preserve the original phonon_timings.json unchanged"
    );
    assert!(!has_sidecar_temp_residue(&repeat_dir));
    for name in [
        "results.json",
        "force_constants.json",
        "phonon_gamma.csv",
        "phonon_bands.csv",
    ] {
        assert_eq!(
            fs::read(clean_dir.join(name)).unwrap(),
            fs::read(repeat_dir.join(name)).unwrap(),
            "primary output {name} changed on repeated --timings run"
        );
    }

    // 3. Symlink at phonon_timings.json pointing to primary output results.json must never
    //    truncate or overwrite results.json.
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;

        let link_dir = dir.join("out_symlink_primary");
        fs::create_dir_all(&link_dir).unwrap();
        let link_path = link_dir.join("phonon_timings.json");
        symlink("results.json", &link_path).unwrap();

        let link_run = Command::new(env!("CARGO_BIN_EXE_baandi"))
            .current_dir(&dir)
            .args([
                "--no-progress",
                "phonon",
                "he_sidecar.toml",
                "--output-dir",
                "out_symlink_primary",
                "--timings",
            ])
            .output()
            .expect("failed to execute baandi phonon --timings with symlink to primary output");
        let link_stderr = String::from_utf8_lossy(&link_run.stderr);
        assert!(link_run.status.success());
        assert!(
            link_stderr.contains("warning:")
                && link_stderr.contains("phonon_timings.json")
                && link_stderr.contains("path collision"),
            "expected path-collision warning for symlink to results.json, got:\n{link_stderr}"
        );
        assert!(
            fs::symlink_metadata(&link_path)
                .unwrap()
                .file_type()
                .is_symlink(),
            "symlink at phonon_timings.json must remain untouched"
        );
        for name in [
            "results.json",
            "force_constants.json",
            "phonon_gamma.csv",
            "phonon_bands.csv",
        ] {
            assert_eq!(
                fs::read(clean_dir.join(name)).unwrap(),
                fs::read(link_dir.join(name)).unwrap(),
                "primary output {name} must not be truncated when phonon_timings.json symlinks to it"
            );
        }
        assert!(!has_sidecar_temp_residue(&link_dir));
    }

    // 4. Timing off works cleanly both when phonon_timings.json pre-exists (untouched, no
    //    warning) and via bare `baandi -i` (no sidecar emitted).
    let off_dir = dir.join("out_timing_off_existing");
    fs::create_dir_all(&off_dir).unwrap();
    let off_sidecar = off_dir.join("phonon_timings.json");
    fs::write(&off_sidecar, sentinel).unwrap();

    let off_run = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .current_dir(&dir)
        .args([
            "--no-progress",
            "phonon",
            "he_sidecar.toml",
            "--output-dir",
            "out_timing_off_existing",
        ])
        .output()
        .expect("failed to execute default baandi phonon with pre-existing sidecar");
    let off_stderr = String::from_utf8_lossy(&off_run.stderr);
    assert!(off_run.status.success());
    assert!(
        !off_stderr.contains("phonon_timings.json"),
        "default run without --timings must not warn about pre-existing phonon_timings.json:\n{off_stderr}"
    );
    assert_eq!(
        fs::read(&off_sidecar).unwrap(),
        sentinel,
        "default run without --timings must leave pre-existing phonon_timings.json untouched"
    );
    for name in [
        "results.json",
        "force_constants.json",
        "phonon_gamma.csv",
        "phonon_bands.csv",
    ] {
        assert_eq!(
            fs::read(clean_dir.join(name)).unwrap(),
            fs::read(off_dir.join(name)).unwrap(),
            "primary output {name} changed when timing was off"
        );
    }

    let task_run = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .current_dir(&dir)
        .args(["--no-progress", "-i", "he_task.toml"])
        .output()
        .expect("failed to execute baandi -i for [task] type = phonon");
    assert!(task_run.status.success());
    let task_dir = dir.join("out_task_default");
    assert!(!task_dir.join("phonon_timings.json").exists());
    for name in [
        "force_constants.json",
        "phonon_gamma.csv",
        "phonon_bands.csv",
    ] {
        assert_eq!(
            fs::read(clean_dir.join(name)).unwrap(),
            fs::read(task_dir.join(name)).unwrap(),
            "bare baandi -i output {name} diverged from baandi phonon"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}
