//! End-to-end CLI split-resume integration tests for `baandi md` (Phase 1A NVE).
//!
//! Exercises the real `baandi md` executable (`CARGO_BIN_EXE_dft-cli`) on a
//! self-contained norm-conserving pure-PW H2 system (`lda-pz`, `ecutwfc_ry = 4.0`,
//! `nbands = 4`, `dt_fs = 0.50`, `steps = 4`, split/resume at step 2) across four
//! explicit cases separating:
//! - Qualified cold-start (`warm_start = false`) bit-exact split-resume at
//!   `standard_threshold_ha = 1e-12` and `1e-9`;
//! - Default nuclear-only (`warm_start` omitted -> `true`) split-resume at
//!   `standard_threshold_ha = 1e-12` and `1e-9` (cold SCF on first resumed step 3,
//!   warm-start re-acquisition on step 4, bounded deltas within predeclared budgets).

#[allow(dead_code)]
mod common;

use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

struct FrameValues {
    step: usize,
    scf_iterations: usize,
    potential_energy_ha: f64,
    total_energy_ha: f64,
    unwrapped_positions_bohr: Vec<[f64; 3]>,
    velocities_bohr_per_au: Vec<[f64; 3]>,
    forces_ha_bohr: Vec<[f64; 3]>,
}

struct CaseSpec {
    label: &'static str,
    threshold_str: &'static str,
    warm_start_explicit: Option<bool>,
    budgets: Option<WarmBudgets>,
}

struct WarmBudgets {
    de_pot_3: f64,
    df_3: f64,
    de_tot_34: f64,
    dr_4: f64,
    dv_34: f64,
}

struct CaseReport {
    label: &'static str,
    full_iters: Vec<usize>,
    split_iters: Vec<usize>,
    de_pot_3: f64,
    df_3: f64,
    de_tot_34: f64,
    dr_4: f64,
    dv_34: f64,
    exact_outputs: bool,
}

fn decode_f64_bits(v: &Value) -> f64 {
    let bits = v["f64_bits"]
        .as_u64()
        .expect("restart payload float must be encoded as {f64_bits: u64}");
    f64::from_bits(bits)
}

fn decode_vec3_list(v: &Value) -> Vec<[f64; 3]> {
    v.as_array()
        .expect("vec3 array")
        .iter()
        .map(|row| {
            let arr = row.as_array().expect("vec3");
            [
                decode_f64_bits(&arr[0]),
                decode_f64_bits(&arr[1]),
                decode_f64_bits(&arr[2]),
            ]
        })
        .collect()
}

fn load_restart_payload_frames(restart_path: &Path) -> (String, String, Vec<FrameValues>) {
    let env: Value = serde_json::from_slice(&fs::read(restart_path).unwrap()).unwrap();
    let checksum = env["sha256"].as_str().unwrap().to_owned();
    let payload_str = env["payload"].as_str().unwrap().to_owned();
    let payload: Value = serde_json::from_str(&payload_str).unwrap();
    let frames = payload["frames"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| FrameValues {
            step: f["step"].as_u64().unwrap() as usize,
            scf_iterations: f["scf_iterations"].as_u64().unwrap() as usize,
            potential_energy_ha: decode_f64_bits(&f["potential_energy_ha"]),
            total_energy_ha: decode_f64_bits(&f["total_energy_ha"]),
            unwrapped_positions_bohr: decode_vec3_list(&f["unwrapped_positions_bohr"]),
            velocities_bohr_per_au: decode_vec3_list(&f["velocities_bohr_per_au"]),
            forces_ha_bohr: decode_vec3_list(&f["forces_ha_bohr"]),
        })
        .collect();
    (checksum, payload_str, frames)
}

/// Build an exact step-`split_step` nuclear-only `restart.json` from a full trajectory's
/// `restart.json` without re-encoding any `f64_bits` integers.
fn write_step_checkpoint(full_restart: &Path, split_restart: &Path, split_step: usize) {
    let env: Value = serde_json::from_slice(&fs::read(full_restart).unwrap()).unwrap();
    let payload_str = env["payload"].as_str().unwrap();
    let mut payload: Value = serde_json::from_str(payload_str).unwrap();

    let masses = payload["state"]["masses_amu"].clone();
    let frames = payload["frames"].as_array().unwrap();
    assert!(
        frames.len() > split_step,
        "full restart has {} frames, cannot split at step {split_step}",
        frames.len()
    );
    let truncated_frames: Vec<Value> = frames[..=split_step].to_vec();
    let mut state_obj = truncated_frames[split_step].as_object().unwrap().clone();
    state_obj.remove("time_fs");
    state_obj.remove("energy_drift_ha");
    state_obj.insert("masses_amu".to_string(), masses);

    payload["frames"] = Value::Array(truncated_frames);
    payload["frames_completed"] = json!(split_step + 1);
    payload["state"] = Value::Object(state_obj);
    payload["status"] = json!("running");

    let new_payload = serde_json::to_string(&payload).unwrap();
    let new_envelope = json!({
        "sha256": dft_cli::run::sha256(new_payload.as_bytes()),
        "payload": new_payload,
    });
    fs::write(split_restart, serde_json::to_vec(&new_envelope).unwrap()).unwrap();
}

fn max_vec3_diff(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .flat_map(|(u, v)| (0..3).map(move |k| (u[k] - v[k]).abs()))
        .fold(0.0_f64, f64::max)
}

fn build_h2_input(threshold_str: &str, warm_start_explicit: Option<bool>) -> String {
    let warm_line = match warm_start_explicit {
        Some(v) => format!("warm_start = {v}\n"),
        None => String::new(),
    };
    format!(
        r#"[system]
name = "h2-md-restart"
lattice_unit = "bohr"
lattice_vectors = [[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]]

[[system.atoms]]
species = "H"
fractional = [0.0, 0.0, 0.0]

[[system.atoms]]
species = "H"
fractional = [0.27, 0.23, 0.19]

[pseudopotentials]
H = "H.upf"

[basis]
ecutwfc_ry = 4.0
kpoints = [[0.0, 0.0, 0.0]]

[xc]
functional = "lda-pz"

[scf]
nbands = 4
max_iterations = 300
standard_threshold_ha = {threshold_str}

[md.bomd]
dt_fs = 0.50
steps = 4
{warm_line}"#
    )
}

fn run_baandi_md(work_dir: &Path, input_name: &str, out_name: &str, resume: bool) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_dft-cli"));
    cmd.current_dir(work_dir)
        .args(["md", input_name, "--output-dir", out_name]);
    if resume {
        cmd.arg("--resume");
    }
    let output = cmd.output().expect("failed to execute baandi md");
    assert!(
        output.status.success(),
        "baandi md ({out_name}, resume={resume}) failed with {:?}\nstdout:\n{}\nstderr:\n{}",
        output.status.code(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}

fn run_case(root: &Path, spec: &CaseSpec) -> CaseReport {
    let case_dir: PathBuf = root.join(spec.label);
    fs::create_dir_all(&case_dir).unwrap();
    let upf =
        common::gaussian_with(1.0, 1.5, false, 401).replace("element=\"Xx\"", "element=\"H\"");
    fs::write(case_dir.join("H.upf"), upf).unwrap();
    fs::write(
        case_dir.join("input.toml"),
        build_h2_input(spec.threshold_str, spec.warm_start_explicit),
    )
    .unwrap();

    // 1. Uninterrupted reference run (steps 0..=4).
    run_baandi_md(&case_dir, "input.toml", "full", false);

    // 2. Prepare exact step-2 checkpoint and resume in a fresh OS process (steps 3..=4).
    let full_dir = case_dir.join("full");
    let split_dir = case_dir.join("split");
    fs::create_dir_all(&split_dir).unwrap();
    write_step_checkpoint(
        &full_dir.join("restart.json"),
        &split_dir.join("restart.json"),
        2,
    );
    run_baandi_md(&case_dir, "input.toml", "split", true);

    // Confirm effective warm_start setting recorded in results.json.
    let full_results: Value =
        serde_json::from_slice(&fs::read(full_dir.join("results.json")).unwrap()).unwrap();
    let expected_warm = spec.warm_start_explicit.unwrap_or(true);
    assert_eq!(
        full_results["md"]["settings"]["warm_start"].as_bool(),
        Some(expected_warm),
        "{}: unexpected effective warm_start in results.json",
        spec.label
    );

    let (full_sha, full_payload, full_frames) =
        load_restart_payload_frames(&full_dir.join("restart.json"));
    let (split_sha, split_payload, split_frames) =
        load_restart_payload_frames(&split_dir.join("restart.json"));
    assert_eq!(
        full_frames.len(),
        5,
        "{}: expected 5 frames (0..=4)",
        spec.label
    );
    assert_eq!(
        split_frames.len(),
        5,
        "{}: expected 5 frames (0..=4)",
        spec.label
    );
    for step in 0..=4 {
        assert_eq!(full_frames[step].step, step);
        assert_eq!(split_frames[step].step, step);
    }

    let full_iters: Vec<usize> = full_frames.iter().map(|f| f.scf_iterations).collect();
    let split_iters: Vec<usize> = split_frames.iter().map(|f| f.scf_iterations).collect();

    // Pre-split frames (0..=2) must always be bit-identical.
    for step in 0..=2 {
        assert_eq!(full_iters[step], split_iters[step]);
        assert_eq!(
            full_frames[step].potential_energy_ha.to_bits(),
            split_frames[step].potential_energy_ha.to_bits()
        );
        assert_eq!(
            full_frames[step].total_energy_ha.to_bits(),
            split_frames[step].total_energy_ha.to_bits()
        );
    }

    let de_pot_3 = (split_frames[3].potential_energy_ha - full_frames[3].potential_energy_ha).abs();
    let df_3 = max_vec3_diff(
        &split_frames[3].forces_ha_bohr,
        &full_frames[3].forces_ha_bohr,
    );
    let de_tot_3 = (split_frames[3].total_energy_ha - full_frames[3].total_energy_ha).abs();
    let de_tot_4 = (split_frames[4].total_energy_ha - full_frames[4].total_energy_ha).abs();
    let de_tot_34 = de_tot_3.max(de_tot_4);
    let dr_4 = max_vec3_diff(
        &split_frames[4].unwrapped_positions_bohr,
        &full_frames[4].unwrapped_positions_bohr,
    );
    let dv_3 = max_vec3_diff(
        &split_frames[3].velocities_bohr_per_au,
        &full_frames[3].velocities_bohr_per_au,
    );
    let dv_4 = max_vec3_diff(
        &split_frames[4].velocities_bohr_per_au,
        &full_frames[4].velocities_bohr_per_au,
    );
    let dv_34 = dv_3.max(dv_4);

    let full_csv = fs::read(full_dir.join("md.csv")).unwrap();
    let split_csv = fs::read(split_dir.join("md.csv")).unwrap();
    let full_xyz = fs::read(full_dir.join("trajectory.extxyz")).unwrap();
    let split_xyz = fs::read(split_dir.join("trajectory.extxyz")).unwrap();
    let exact_outputs = full_sha == split_sha
        && full_payload == split_payload
        && full_csv == split_csv
        && full_xyz == split_xyz;

    match &spec.budgets {
        None => {
            // Qualified cold-start (`warm_start = false`): exact SCF iters + bit-exact outputs.
            assert_eq!(
                split_iters, full_iters,
                "{}: warm_start=false must reproduce exact SCF iterations",
                spec.label
            );
            assert_eq!(
                split_payload, full_payload,
                "{}: warm_start=false restart.json payload must be bit-exact",
                spec.label
            );
            assert_eq!(
                split_sha, full_sha,
                "{}: warm_start=false restart.json sha256 must match",
                spec.label
            );
            assert_eq!(
                split_csv, full_csv,
                "{}: warm_start=false md.csv must be bit-exact",
                spec.label
            );
            assert_eq!(
                split_xyz, full_xyz,
                "{}: warm_start=false trajectory.extxyz must be bit-exact",
                spec.label
            );
            assert!(exact_outputs);
        }
        Some(b) => {
            // Default nuclear-only (`warm_start` omitted -> `true`):
            // Step 3 runs cold SCF (+d_iter > 0); step 4 re-acquires electronic warm-start.
            assert!(
                split_iters[3] > full_iters[3],
                "{}: expected cold SCF on first resumed step 3 (split={} vs full={})",
                spec.label,
                split_iters[3],
                full_iters[3]
            );
            assert!(
                split_iters[4] < split_iters[3],
                "{}: expected warm-start re-acquisition on step 4 (step4={} vs cold step3={})",
                spec.label,
                split_iters[4],
                split_iters[3]
            );
            assert!(
                de_pot_3 < b.de_pot_3,
                "{}: |dE_pot(3)|={de_pot_3:.3e} >= {:.3e} Ha",
                spec.label,
                b.de_pot_3
            );
            assert!(
                df_3 < b.df_3,
                "{}: max|dF(3)|={df_3:.3e} >= {:.3e} Ha/Bohr",
                spec.label,
                b.df_3
            );
            assert!(
                de_tot_34 < b.de_tot_34,
                "{}: |dE_tot(3..4)|={de_tot_34:.3e} >= {:.3e} Ha",
                spec.label,
                b.de_tot_34
            );
            assert!(
                dr_4 < b.dr_4,
                "{}: max|dr(4)|={dr_4:.3e} >= {:.3e} Bohr",
                spec.label,
                b.dr_4
            );
            assert!(
                dv_34 < b.dv_34,
                "{}: max|dv(3..4)|={dv_34:.3e} >= {:.3e} Bohr/au",
                spec.label,
                b.dv_34
            );
        }
    }

    CaseReport {
        label: spec.label,
        full_iters,
        split_iters,
        de_pot_3,
        df_3,
        de_tot_34,
        dr_4,
        dv_34,
        exact_outputs,
    }
}

#[test]
fn baandi_md_split_resume_cold_bit_exact_and_default_warm_start_matrix() {
    let root =
        std::env::temp_dir().join(format!("baandi-md-restart-matrix-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();

    let specs = [
        CaseSpec {
            label: "cold_1e-12",
            threshold_str: "1e-12",
            warm_start_explicit: Some(false),
            budgets: None,
        },
        CaseSpec {
            label: "default_warm_1e-12",
            threshold_str: "1e-12",
            warm_start_explicit: None,
            budgets: Some(WarmBudgets {
                de_pot_3: 1.0e-12,
                df_3: 1.0e-7,
                de_tot_34: 2.0e-8,
                dr_4: 2.0e-8,
                dv_34: 1.0e-9,
            }),
        },
        CaseSpec {
            label: "cold_1e-9",
            threshold_str: "1e-9",
            warm_start_explicit: Some(false),
            budgets: None,
        },
        CaseSpec {
            label: "default_warm_1e-9",
            threshold_str: "1e-9",
            warm_start_explicit: None,
            budgets: Some(WarmBudgets {
                de_pot_3: 1.0e-9,
                df_3: 5.0e-6,
                de_tot_34: 1.0e-6,
                dr_4: 1.0e-6,
                dv_34: 5.0e-8,
            }),
        },
    ];

    let reports: Vec<CaseReport> = specs.iter().map(|s| run_case(&root, s)).collect();

    println!();
    println!(
        "=== Phase 1A baandi md split-resume matrix (NC pure-PW H2, dt=0.50 fs, steps=4, split@2) ==="
    );
    println!(
        "{:<20} | {:<19} | {:<19} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10} | bit_exact",
        "case",
        "full_iters[0..4]",
        "split_iters[0..4]",
        "|dE_pot3|",
        "max|dF3|",
        "|dEtot34|",
        "max|dr4|",
        "max|dv34|",
    );
    println!("{}", "-".repeat(134));
    for r in &reports {
        println!(
            "{:<20} | {:<19} | {:<19} | {:>10.3e} | {:>10.3e} | {:>10.3e} | {:>10.3e} | {:>10.3e} | {}",
            r.label,
            format!("{:?}", r.full_iters),
            format!("{:?}", r.split_iters),
            r.de_pot_3,
            r.df_3,
            r.de_tot_34,
            r.dr_4,
            r.dv_34,
            r.exact_outputs,
        );
    }

    let _ = fs::remove_dir_all(&root);
}
