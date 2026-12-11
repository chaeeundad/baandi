//! End-to-end CLI split-resume integration tests for `baandi md` (Stage A bounded `v2`
//! checkpoint + append-only `md.csv` / `trajectory.extxyz` streaming).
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

use dft_cli::md::MD_LOCK_FILE;
use dft_units::{BOHR_IN_ANGSTROM, HARTREE_IN_EV, dynamics::ang_per_fs_to_bohr_per_au};
use serde_json::{Value, json};
use std::{
    fs::{self, OpenOptions},
    io::Write as _,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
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

fn decode_f64_bits_hex(v: &Value) -> f64 {
    let hex = v
        .as_str()
        .expect("v2 restart payload float must be encoded as 16-char lowercase hex string");
    assert_eq!(hex.len(), 16, "invalid hex f64_bits length: {hex}");
    let bits = u64::from_str_radix(hex, 16).expect("valid hex u64");
    f64::from_bits(bits)
}

fn decode_vec3_list_hex(v: &Value) -> Vec<[f64; 3]> {
    v.as_array()
        .expect("vec3 array")
        .iter()
        .map(|row| {
            let arr = row.as_array().expect("vec3");
            [
                decode_f64_bits_hex(&arr[0]),
                decode_f64_bits_hex(&arr[1]),
                decode_f64_bits_hex(&arr[2]),
            ]
        })
        .collect()
}

fn load_v2_restart(restart_path: &Path) -> (String, String, Value) {
    let env: Value = serde_json::from_slice(&fs::read(restart_path).unwrap()).unwrap();
    let checksum = env["sha256"].as_str().unwrap().to_owned();
    let payload_str = env["payload"].as_str().unwrap().to_owned();
    assert_eq!(checksum, dft_cli::run::sha256(payload_str.as_bytes()));
    let payload: Value = serde_json::from_str(&payload_str).unwrap();
    assert_eq!(
        payload["version"].as_u64(),
        Some(2),
        "expected v2 restart.json"
    );
    assert!(
        payload.get("frames").is_none(),
        "v2 restart.json must not embed a frames array"
    );
    (checksum, payload_str, payload)
}

/// Retarget ONLY `identity_sha256` and `status = "running"` on a genuine step-2
/// `v2` `restart.json` so it can be resumed with the `steps = 4` input file without
/// touching any nuclear state floats, running stats, or stream watermarks.
fn retarget_step2_v2_checkpoint(full_restart: &Path, split_restart: &Path) {
    let (_, _, full_payload) = load_v2_restart(full_restart);
    let (_, _, mut split_payload) = load_v2_restart(split_restart);

    assert_eq!(split_payload["state"]["step"].as_u64(), Some(2));
    assert_eq!(split_payload["frames_completed"].as_u64(), Some(3));
    assert_eq!(split_payload["running_stats"]["count"].as_u64(), Some(3));

    split_payload["identity_sha256"] = full_payload["identity_sha256"].clone();
    split_payload["status"] = json!("running");

    let new_payload = serde_json::to_string(&split_payload).unwrap();
    let new_envelope = json!({
        "sha256": dft_cli::run::sha256(new_payload.as_bytes()),
        "payload": new_payload,
    });
    fs::write(split_restart, serde_json::to_vec(&new_envelope).unwrap()).unwrap();
}

/// Parse all trajectory frames from streamed `md.csv` + `trajectory.extxyz`.
fn load_streamed_frames(dir: &Path) -> Vec<FrameValues> {
    let csv_text = fs::read_to_string(dir.join("md.csv")).unwrap();
    let xyz_text = fs::read_to_string(dir.join("trajectory.extxyz")).unwrap();

    let mut csv_lines = csv_text.lines();
    let header = csv_lines.next().expect("md.csv header");
    assert!(header.starts_with("step,time_fs,time_au,"));

    let mut xyz_lines = xyz_text.lines();
    let mut frames = Vec::new();
    for csv_row in csv_lines {
        let cols: Vec<&str> = csv_row.split(',').collect();
        assert_eq!(cols.len(), 17, "unexpected md.csv column count: {csv_row}");
        let step: usize = cols[0].parse().unwrap();
        let potential_energy_ha: f64 = cols[3].parse().unwrap();
        let total_energy_ha: f64 = cols[5].parse().unwrap();
        let scf_iterations: usize = cols[15].parse().unwrap();

        let natoms: usize = xyz_lines
            .next()
            .expect("extxyz natoms line")
            .trim()
            .parse()
            .unwrap();
        let comment = xyz_lines.next().expect("extxyz comment line");
        assert!(
            comment.contains(&format!(" step={step} ")),
            "extxyz step mismatch for step {step}: {comment}"
        );

        let mut positions = Vec::with_capacity(natoms);
        let mut velocities = Vec::with_capacity(natoms);
        let mut forces = Vec::with_capacity(natoms);
        for _ in 0..natoms {
            let atom_line = xyz_lines.next().expect("extxyz atom line");
            let parts: Vec<&str> = atom_line.split_whitespace().collect();
            assert_eq!(parts.len(), 10, "unexpected extxyz atom line: {atom_line}");
            let pos = [
                parts[1].parse::<f64>().unwrap() / BOHR_IN_ANGSTROM,
                parts[2].parse::<f64>().unwrap() / BOHR_IN_ANGSTROM,
                parts[3].parse::<f64>().unwrap() / BOHR_IN_ANGSTROM,
            ];
            let vel = [
                ang_per_fs_to_bohr_per_au(parts[4].parse::<f64>().unwrap()),
                ang_per_fs_to_bohr_per_au(parts[5].parse::<f64>().unwrap()),
                ang_per_fs_to_bohr_per_au(parts[6].parse::<f64>().unwrap()),
            ];
            let force_scale = BOHR_IN_ANGSTROM / HARTREE_IN_EV;
            let force = [
                parts[7].parse::<f64>().unwrap() * force_scale,
                parts[8].parse::<f64>().unwrap() * force_scale,
                parts[9].parse::<f64>().unwrap() * force_scale,
            ];
            positions.push(pos);
            velocities.push(vel);
            forces.push(force);
        }

        frames.push(FrameValues {
            step,
            scf_iterations,
            potential_energy_ha,
            total_energy_ha,
            unwrapped_positions_bohr: positions,
            velocities_bohr_per_au: velocities,
            forces_ha_bohr: forces,
        });
    }
    assert!(
        xyz_lines.next().is_none(),
        "unexpected trailing lines in trajectory.extxyz"
    );
    frames
}

fn max_vec3_diff(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .flat_map(|(u, v)| (0..3).map(move |k| (u[k] - v[k]).abs()))
        .fold(0.0_f64, f64::max)
}

fn build_h2_input(threshold_str: &str, steps: usize, warm_start_explicit: Option<bool>) -> String {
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
steps = {steps}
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
        case_dir.join("input_full.toml"),
        build_h2_input(spec.threshold_str, 4, spec.warm_start_explicit),
    )
    .unwrap();
    fs::write(
        case_dir.join("input_split2.toml"),
        build_h2_input(spec.threshold_str, 2, spec.warm_start_explicit),
    )
    .unwrap();

    // 1. Uninterrupted reference run (steps 0..=4).
    run_baandi_md(&case_dir, "input_full.toml", "full", false);

    // 2. Run genuine steps = 2 to capture real v2 checkpoint + md.csv + trajectory.extxyz,
    //    retarget ONLY identity_sha256 & status = "running", then resume to steps = 4.
    run_baandi_md(&case_dir, "input_split2.toml", "split", false);
    let full_dir = case_dir.join("full");
    let split_dir = case_dir.join("split");
    retarget_step2_v2_checkpoint(
        &full_dir.join("restart.json"),
        &split_dir.join("restart.json"),
    );
    run_baandi_md(&case_dir, "input_full.toml", "split", true);

    // Confirm lightweight results.json v2 schema and effective warm_start setting.
    let full_results: Value =
        serde_json::from_slice(&fs::read(full_dir.join("results.json")).unwrap()).unwrap();
    let split_results: Value =
        serde_json::from_slice(&fs::read(split_dir.join("results.json")).unwrap()).unwrap();
    for (tag, res) in [("full", &full_results), ("split", &split_results)] {
        assert_eq!(
            res["schema_version"].as_u64(),
            Some(2),
            "{} ({tag}): expected results.json schema_version = 2",
            spec.label
        );
        assert!(
            res["md"].get("frames").is_none(),
            "{} ({tag}): results.json must not embed frames",
            spec.label
        );
        assert_eq!(res["md"]["latest_frame"]["step"].as_u64(), Some(4));
        assert_eq!(res["md"]["streams"]["md_csv"].as_str(), Some("md.csv"));
        assert_eq!(
            res["md"]["streams"]["trajectory_extxyz"].as_str(),
            Some("trajectory.extxyz")
        );
    }
    let expected_warm = spec.warm_start_explicit.unwrap_or(true);
    assert_eq!(
        full_results["md"]["settings"]["warm_start"].as_bool(),
        Some(expected_warm),
        "{}: unexpected effective warm_start in results.json",
        spec.label
    );

    let (full_sha, full_payload, full_restart_json) =
        load_v2_restart(&full_dir.join("restart.json"));
    let (split_sha, split_payload, split_restart_json) =
        load_v2_restart(&split_dir.join("restart.json"));
    assert_eq!(full_restart_json["state"]["step"].as_u64(), Some(4));
    assert_eq!(split_restart_json["state"]["step"].as_u64(), Some(4));
    assert_eq!(full_restart_json["frames_completed"].as_u64(), Some(5));
    assert_eq!(split_restart_json["frames_completed"].as_u64(), Some(5));

    let full_frames = load_streamed_frames(&full_dir);
    let split_frames = load_streamed_frames(&split_dir);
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
        assert_eq!(
            max_vec3_diff(
                &full_frames[step].unwrapped_positions_bohr,
                &split_frames[step].unwrapped_positions_bohr
            ),
            0.0
        );
    }

    // Final step-4 state from exact hex F64Bits in restart.json (and cross-checked vs extxyz).
    let full_r4 = decode_vec3_list_hex(&full_restart_json["state"]["unwrapped_positions_bohr"]);
    let split_r4 = decode_vec3_list_hex(&split_restart_json["state"]["unwrapped_positions_bohr"]);
    assert!(max_vec3_diff(&full_frames[4].unwrapped_positions_bohr, &full_r4) < 1.0e-14);
    assert!(max_vec3_diff(&split_frames[4].unwrapped_positions_bohr, &split_r4) < 1.0e-14);
    let full_v4 = decode_vec3_list_hex(&full_restart_json["state"]["velocities_bohr_per_au"]);
    let split_v4 = decode_vec3_list_hex(&split_restart_json["state"]["velocities_bohr_per_au"]);

    let de_pot_3 = (split_frames[3].potential_energy_ha - full_frames[3].potential_energy_ha).abs();
    let df_3 = max_vec3_diff(
        &split_frames[3].forces_ha_bohr,
        &full_frames[3].forces_ha_bohr,
    );
    let de_tot_3 = (split_frames[3].total_energy_ha - full_frames[3].total_energy_ha).abs();
    let de_tot_4 = (decode_f64_bits_hex(&split_restart_json["state"]["total_energy_ha"])
        - decode_f64_bits_hex(&full_restart_json["state"]["total_energy_ha"]))
    .abs();
    let de_tot_34 = de_tot_3.max(de_tot_4);
    let dr_4 = max_vec3_diff(&split_r4, &full_r4);
    let dv_3 = max_vec3_diff(
        &split_frames[3].velocities_bohr_per_au,
        &full_frames[3].velocities_bohr_per_au,
    );
    let dv_4 = max_vec3_diff(&split_v4, &full_v4);
    let dv_34 = dv_3.max(dv_4);

    let full_csv = fs::read(full_dir.join("md.csv")).unwrap();
    let split_csv = fs::read(split_dir.join("md.csv")).unwrap();
    let full_xyz = fs::read(full_dir.join("trajectory.extxyz")).unwrap();
    let split_xyz = fs::read(split_dir.join("trajectory.extxyz")).unwrap();
    let exact_outputs = full_sha == split_sha
        && full_payload == split_payload
        && full_csv == split_csv
        && full_xyz == split_xyz
        && full_results["md"]["summary"] == split_results["md"]["summary"];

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
                "{}: warm_start=false v2 restart.json payload must be bit-exact",
                spec.label
            );
            assert_eq!(
                split_sha, full_sha,
                "{}: warm_start=false v2 restart.json sha256 must match",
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
            assert_eq!(
                split_results["md"]["summary"], full_results["md"]["summary"],
                "{}: warm_start=false results.json summary must be bit-exact",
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
        "=== Stage A baandi md v2 split-resume matrix (NC pure-PW H2, dt=0.50 fs, steps=4, split@2) ==="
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

fn try_read_v2_restart_payload(restart_path: &Path) -> Option<Value> {
    let raw = fs::read(restart_path).ok()?;
    let env: Value = serde_json::from_slice(&raw).ok()?;
    let checksum = env.get("sha256")?.as_str()?;
    let payload_str = env.get("payload")?.as_str()?;
    if checksum != dft_cli::run::sha256(payload_str.as_bytes()) {
        return None;
    }
    let payload: Value = serde_json::from_str(payload_str).ok()?;
    if payload.get("version")?.as_u64() != Some(2) {
        return None;
    }
    Some(payload)
}

struct ChildKillGuard(Option<std::process::Child>);

impl ChildKillGuard {
    fn new(child: std::process::Child) -> Self {
        Self(Some(child))
    }

    fn try_wait(&mut self) -> std::io::Result<Option<std::process::ExitStatus>> {
        self.0.as_mut().expect("child already reaped").try_wait()
    }

    fn wait(&mut self) -> std::process::ExitStatus {
        let mut child = self.0.take().expect("child already reaped");
        child.wait().expect("failed to wait for child")
    }

    #[cfg(unix)]
    fn pause(&self) -> bool {
        let pid = self.0.as_ref().expect("child already reaped").id();
        Command::new("kill")
            .args(["-STOP", &pid.to_string()])
            .status()
            .is_ok_and(|s| s.success())
    }

    #[cfg(unix)]
    fn resume(&self) {
        let pid = self.0.as_ref().expect("child already reaped").id();
        let status = Command::new("kill")
            .args(["-CONT", &pid.to_string()])
            .status()
            .expect("failed to send SIGCONT to primary writer");
        assert!(status.success(), "kill -CONT {pid} failed");
    }

    fn kill_and_reap(&mut self) -> std::process::ExitStatus {
        let mut child = self.0.take().expect("child already reaped");
        let _ = child.kill();
        child.wait().expect("failed to reap child after SIGKILL")
    }
}

impl Drop for ChildKillGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.0.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn run_baandi_md_no_progress(
    work_dir: &Path,
    input_name: &str,
    out_name: &str,
    resume: bool,
) -> std::process::Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_dft-cli"));
    cmd.current_dir(work_dir)
        .args(["md", input_name, "--output-dir", out_name, "--no-progress"]);
    if resume {
        cmd.arg("--resume");
    }
    cmd.output().expect("failed to execute baandi md")
}

#[test]
fn baandi_md_two_process_writer_lock_no_progress_overlap_and_crash_recovery() {
    // End-to-end multi-process writer lock regression for #212:
    //   1. Deterministic lock-held check on an established checkpoint (with --no-progress,
    //      both fresh and --resume, plus a simulated torn tail in md.csv) proves a losing
    //      process fails closed (exit 5) BEFORE inspecting, truncating, or mutating any byte.
    //   2. Genuine two-process same-directory overlap (--no-progress, including a symlinked
    //      directory alias) proves an active `baandi md` writer blocks competing fresh and
    //      --resume processes while still alive and finishes bit-identically to reference.
    //   3. Genuine mid-run SIGKILL leaves `.baandi-md.lock` on disk, and an immediate
    //      `--no-progress --resume` acquires the kernel lock without any stale-lock error
    //      and completes bit-identically to the uninterrupted reference.
    let root = std::env::temp_dir().join(format!("baandi-md-two-proc-lock-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();

    let upf =
        common::gaussian_with(1.0, 1.5, false, 401).replace("element=\"Xx\"", "element=\"H\"");
    fs::write(root.join("H.upf"), upf).unwrap();

    let target_steps: u64 = 8;
    // Higher cutoff (8.0 Ry) and 8 steps give generous margin for observing an interior
    // running checkpoint before pausing (SIGSTOP) or crashing (SIGKILL) on busy CI runners.
    let input_full = build_h2_input("1e-9", target_steps as usize, Some(false))
        .replace("ecutwfc_ry = 4.0", "ecutwfc_ry = 8.0");
    let input_step2 = build_h2_input("1e-9", 2, Some(false));
    fs::write(root.join("input_full.toml"), &input_full).unwrap();
    fs::write(root.join("input_step2.toml"), &input_step2).unwrap();

    // Uninterrupted reference for steps 0..=6 (with --no-progress).
    let ref_out = run_baandi_md_no_progress(&root, "input_full.toml", "ref", false);
    assert!(
        ref_out.status.success(),
        "reference run failed:\n{}",
        String::from_utf8_lossy(&ref_out.stderr)
    );
    let ref_dir = root.join("ref");
    let ref_files: Vec<(&str, Vec<u8>)> = [
        "restart.json",
        "results.json",
        "md.csv",
        "trajectory.extxyz",
    ]
    .iter()
    .map(|&name| (name, fs::read(ref_dir.join(name)).unwrap()))
    .collect();

    // --- Part 1: Deterministic lock-held check on an established checkpoint + torn tail ---
    let est_out = run_baandi_md_no_progress(&root, "input_step2.toml", "established", false);
    assert!(
        est_out.status.success(),
        "established checkpoint run failed:\n{}",
        String::from_utf8_lossy(&est_out.stderr)
    );
    let est_dir = root.join("established");
    // Append an uncommitted torn tail to md.csv: a lock-blocked --resume contender must NOT truncate it.
    {
        let mut csv = OpenOptions::new()
            .append(true)
            .open(est_dir.join("md.csv"))
            .unwrap();
        csv.write_all(b"3,uncommitted-torn-tail-must-stay-untouched")
            .unwrap();
        csv.sync_all().unwrap();
    }
    let est_hashes_before: Vec<(&str, String)> = [
        "restart.json",
        "results.json",
        "md.csv",
        "trajectory.extxyz",
    ]
    .iter()
    .map(|&name| {
        (
            name,
            dft_cli::run::sha256(&fs::read(est_dir.join(name)).unwrap()),
        )
    })
    .collect();

    #[cfg(unix)]
    let est_alias = {
        let alias = root.join("established_alias");
        std::os::unix::fs::symlink(&est_dir, &alias).unwrap();
        alias
    };

    // Hold the kernel exclusive lock on `established/.baandi-md.lock` from this test process
    // while spawning real `baandi md --no-progress` child processes targeting the same directory.
    let lock_holder = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(est_dir.join(MD_LOCK_FILE))
        .unwrap();
    lock_holder.try_lock().unwrap();

    let mut contenders: Vec<(&str, &str, bool)> = vec![
        ("established_fresh_no_progress", "established", false),
        ("established_resume_no_progress", "established", true),
    ];
    #[cfg(unix)]
    {
        let _ = &est_alias;
        contenders.push((
            "established_alias_resume_no_progress",
            "established_alias",
            true,
        ));
    }
    for (label, out_name, resume) in contenders {
        let out = run_baandi_md_no_progress(&root, "input_step2.toml", out_name, resume);
        assert!(
            !out.status.success(),
            "{label}: expected lock rejection while lock is held"
        );
        assert_eq!(
            out.status.code(),
            Some(5),
            "{label}: expected exit code 5, got {:?}\nstderr:\n{}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("already locked by another active writer"),
            "{label}: unexpected lock error:\n{stderr}"
        );
        for (fname, expected_sha) in &est_hashes_before {
            let actual_sha = dft_cli::run::sha256(&fs::read(est_dir.join(fname)).unwrap());
            assert_eq!(
                &actual_sha, expected_sha,
                "{label}: {fname} was mutated (or torn tail truncated) while locked"
            );
        }
    }
    drop(lock_holder);

    // --- Part 2: Genuine two-process same-directory overlap (--no-progress) ---
    let mut overlap_verified = false;
    let mut overlap_notes: Vec<String> = Vec::new();
    for attempt in 0..5usize {
        let live_name = format!("live_{attempt}");
        let live_dir = root.join(&live_name);
        let restart_path = live_dir.join("restart.json");
        let stdout_log = root.join(format!("{live_name}.stdout.log"));
        let stderr_log = root.join(format!("{live_name}.stderr.log"));

        #[cfg(unix)]
        let alias_name = format!("live_alias_{attempt}");
        #[cfg(unix)]
        {
            fs::create_dir_all(&live_dir).unwrap();
            std::os::unix::fs::symlink(&live_dir, root.join(&alias_name)).unwrap();
        }

        let child = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
            .current_dir(&root)
            .args([
                "md",
                "input_full.toml",
                "--output-dir",
                &live_name,
                "--no-progress",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::from(fs::File::create(&stdout_log).unwrap()))
            .stderr(Stdio::from(fs::File::create(&stderr_log).unwrap()))
            .spawn()
            .expect("failed to spawn primary baandi md writer");
        let mut primary = ChildKillGuard::new(child);

        let deadline = Instant::now() + Duration::from_secs(60);
        let mut saw_active_step = false;
        while Instant::now() < deadline {
            if let Some(payload) = try_read_v2_restart_payload(&restart_path) {
                let step = payload["state"]["step"].as_u64().unwrap_or(0);
                let status = payload["status"].as_str().unwrap_or("");
                if step < target_steps && status == "running" {
                    saw_active_step = true;
                    break;
                }
            }
            if primary.try_wait().unwrap().is_some() {
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }

        if !saw_active_step {
            let status = primary.wait();
            assert!(
                status.success(),
                "attempt {attempt}: primary writer failed unexpectedly:\n{}",
                fs::read_to_string(&stderr_log).unwrap_or_default()
            );
            overlap_notes.push(format!(
                "attempt {attempt}: primary finished before step 0 observed"
            ));
            continue;
        }

        // On Unix, pause the active primary writer with SIGSTOP so the two-process overlap
        // is strictly deterministic regardless of contender binary-hashing latency on CI.
        #[cfg(unix)]
        {
            if !primary.pause() {
                let status = primary.wait();
                assert!(
                    status.success(),
                    "attempt {attempt}: primary writer failed before SIGSTOP:\n{}",
                    fs::read_to_string(&stderr_log).unwrap_or_default()
                );
                overlap_notes.push(format!(
                    "attempt {attempt}: primary exited before SIGSTOP landed"
                ));
                continue;
            }
            thread::sleep(Duration::from_millis(10));
            if primary.try_wait().unwrap().is_some() {
                let status = primary.wait();
                assert!(
                    status.success(),
                    "attempt {attempt}: primary writer failed around SIGSTOP:\n{}",
                    fs::read_to_string(&stderr_log).unwrap_or_default()
                );
                overlap_notes.push(format!(
                    "attempt {attempt}: primary finished before SIGSTOP took effect"
                ));
                continue;
            }
        }

        let mid_hashes_before: Vec<(&str, String)> =
            ["restart.json", "md.csv", "trajectory.extxyz"]
                .iter()
                .map(|&name| {
                    (
                        name,
                        dft_cli::run::sha256(&fs::read(live_dir.join(name)).unwrap()),
                    )
                })
                .collect();

        // Launch real competing `baandi md --no-progress` contenders concurrently while primary holds the lock.
        let contender_resume_child = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
            .current_dir(&root)
            .args([
                "md",
                "input_full.toml",
                "--output-dir",
                &live_name,
                "--no-progress",
                "--resume",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("failed to spawn competing --resume contender");
        #[cfg(unix)]
        let contender_alias_child = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
            .current_dir(&root)
            .args([
                "md",
                "input_full.toml",
                "--output-dir",
                &alias_name,
                "--no-progress",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("failed to spawn competing symlink fresh contender");

        let contender_resume = contender_resume_child
            .wait_with_output()
            .expect("failed to collect competing --resume output");
        #[cfg(unix)]
        let contender_alias_fresh = contender_alias_child
            .wait_with_output()
            .expect("failed to collect competing symlink fresh output");

        // Confirm primary is STILL alive after contenders returned (deterministic overlap)
        // and that no mid-run checkpoint or stream bytes changed while paused.
        let primary_still_alive = primary.try_wait().unwrap().is_none();
        #[cfg(unix)]
        if primary_still_alive {
            for (fname, expected_sha) in &mid_hashes_before {
                let actual_sha = dft_cli::run::sha256(&fs::read(live_dir.join(fname)).unwrap());
                assert_eq!(
                    &actual_sha, expected_sha,
                    "live mid-run {fname} was mutated while primary held the lock"
                );
            }
            primary.resume();
        }
        #[cfg(not(unix))]
        let _ = &mid_hashes_before;

        let primary_status = primary.wait();
        assert!(
            primary_status.success(),
            "attempt {attempt}: primary writer failed:\n{}",
            fs::read_to_string(&stderr_log).unwrap_or_default()
        );

        if !primary_still_alive {
            overlap_notes.push(format!(
                "attempt {attempt}: primary finished before contenders completed"
            ));
            continue;
        }

        assert_eq!(
            contender_resume.status.code(),
            Some(5),
            "competing --resume --no-progress must fail with exit 5, stderr:\n{}",
            String::from_utf8_lossy(&contender_resume.stderr)
        );
        assert!(
            String::from_utf8_lossy(&contender_resume.stderr)
                .contains("already locked by another active writer"),
            "unexpected competing --resume stderr:\n{}",
            String::from_utf8_lossy(&contender_resume.stderr)
        );

        #[cfg(unix)]
        {
            assert_eq!(
                contender_alias_fresh.status.code(),
                Some(5),
                "competing symlink fresh --no-progress must fail with exit 5, stderr:\n{}",
                String::from_utf8_lossy(&contender_alias_fresh.stderr)
            );
            assert!(
                String::from_utf8_lossy(&contender_alias_fresh.stderr)
                    .contains("already locked by another active writer"),
                "unexpected competing symlink fresh stderr:\n{}",
                String::from_utf8_lossy(&contender_alias_fresh.stderr)
            );
        }

        // Primary's outputs must match uninterrupted reference bit-for-bit.
        for (fname, expected_bytes) in &ref_files {
            assert_eq!(
                &fs::read(live_dir.join(fname)).unwrap(),
                expected_bytes,
                "live {fname} diverged after blocked competing writer"
            );
        }
        overlap_verified = true;
        break;
    }
    assert!(
        overlap_verified,
        "failed to observe deterministic two-process overlap across bounded retries: {overlap_notes:?}"
    );

    // --- Part 3: Real SIGKILL crash leaves `.baandi-md.lock` on disk; immediate --resume succeeds ---
    let mut crash_recovered = false;
    let mut crash_notes: Vec<String> = Vec::new();
    for attempt in 0..5usize {
        let crash_name = format!("crash_{attempt}");
        let crash_dir = root.join(&crash_name);
        let restart_path = crash_dir.join("restart.json");
        let stdout_log = root.join(format!("{crash_name}.stdout.log"));
        let stderr_log = root.join(format!("{crash_name}.stderr.log"));

        let child = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
            .current_dir(&root)
            .args([
                "md",
                "input_full.toml",
                "--output-dir",
                &crash_name,
                "--no-progress",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::from(fs::File::create(&stdout_log).unwrap()))
            .stderr(Stdio::from(fs::File::create(&stderr_log).unwrap()))
            .spawn()
            .expect("failed to spawn crash-test baandi md child");
        let mut guard = ChildKillGuard::new(child);

        let deadline = Instant::now() + Duration::from_secs(60);
        let mut saw_interior = false;
        while Instant::now() < deadline {
            if let Some(payload) = try_read_v2_restart_payload(&restart_path) {
                let step = payload["state"]["step"].as_u64().unwrap_or(0);
                let status = payload["status"].as_str().unwrap_or("");
                if step >= 1 && step < target_steps && status == "running" {
                    saw_interior = true;
                    break;
                }
            }
            if guard.try_wait().unwrap().is_some() {
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }

        if !saw_interior {
            let status = guard.wait();
            assert!(
                status.success(),
                "crash attempt {attempt} failed:\n{}",
                fs::read_to_string(&stderr_log).unwrap_or_default()
            );
            crash_notes.push(format!("attempt {attempt}: finished before interior step"));
            continue;
        }

        let kill_status = guard.kill_and_reap();
        if kill_status.success() {
            crash_notes.push(format!(
                "attempt {attempt}: raced to clean exit before SIGKILL"
            ));
            continue;
        }
        let Some(stopped) = try_read_v2_restart_payload(&restart_path) else {
            crash_notes.push(format!("attempt {attempt}: restart unreadable after kill"));
            continue;
        };
        let stopped_step = stopped["state"]["step"].as_u64().unwrap_or(target_steps);
        if stopped_step >= target_steps || stopped["status"].as_str() != Some("running") {
            crash_notes.push(format!(
                "attempt {attempt}: stopped after step {stopped_step}"
            ));
            continue;
        }

        // Lock file remains on disk, yet immediate --no-progress --resume must acquire it cleanly.
        assert!(
            crash_dir.join(MD_LOCK_FILE).exists(),
            ".baandi-md.lock should remain on disk after SIGKILL"
        );
        let resumed = run_baandi_md_no_progress(&root, "input_full.toml", &crash_name, true);
        assert!(
            resumed.status.success(),
            "post-SIGKILL --resume --no-progress failed (stale lock?):\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&resumed.stdout),
            String::from_utf8_lossy(&resumed.stderr)
        );
        for (fname, expected_bytes) in &ref_files {
            assert_eq!(
                &fs::read(crash_dir.join(fname)).unwrap(),
                expected_bytes,
                "post-SIGKILL resumed {fname} diverged from reference"
            );
        }
        crash_recovered = true;
        break;
    }
    assert!(
        crash_recovered,
        "failed to verify post-SIGKILL lock recovery across bounded retries: {crash_notes:?}"
    );

    let _ = fs::remove_dir_all(&root);
}
