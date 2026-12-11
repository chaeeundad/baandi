//! Predeclared Stage B CLI verification gates for fixed-cell canonical NVT
//! Bussi-Donadio-Parrinello CSVR dynamics (`ensemble = "nvt_csvr"`, NO NPT / barostats):
//!
//! - **Gate B1 (CLI `v3` checkpoint & transactional SCF safety):**
//!   Analytic NVT CSVR split/resume via `execute_with_evaluator` (`v3` `restart.json`),
//!   including forced stop (`max_steps_this_run`), mid-step SCF failure rollback (leaving
//!   `thermostat_rng_state`, `thermostat_heat_ha`, `conserved_quantity_ha`, and streams
//!   bit-identical), and bit-identical recovery of `restart.json`, `md.csv`,
//!   `trajectory.extxyz`, and `results.json`.
//! - **Gate B2 (CLI fail-closed validation):**
//!   Real `baandi md` binary rejects `"npt"`, missing `thermostat_temperature_k` /
//!   `thermostat_tau_fs` for `"nvt_csvr"`, non-positive `thermostat_tau_fs` /
//!   `thermostat_temperature_k`, and bath parameters supplied under `"nve"`.
//! - **Gate B5 (Small real-system NC pure-PW NVT CSVR sanity case):**
//!   Self-contained norm-conserving pure-PW H2 (`T = 300 K`, `tau_fs = 10.0`, `dt_fs = 0.25`,
//!   `steps = 6`, `warm_start = false`) via real `baandi md` CLI: every step SCF-verified,
//!   `max |P_com| < 1e-13 au`, bounded Bussi `H_tilde` drift, AND uninterrupted vs split
//!   `--resume` is 100% bit-exact across `restart.json` (including `thermostat_rng_state`),
//!   `md.csv`, `trajectory.extxyz`, and `results.json`.
//!
//! Note: Gate B5 is a small self-contained numerical/integration sanity check only;
//! no claim of physical validation from synthetic tests alone is made.

#[allow(dead_code)]
mod common;

use dft_cli::md::{
    BomdConfig, Ensemble, InitialVelocityMode, MAX_RESTART_BYTES, MD_CLI_RESTART_VERSION,
    MD_LOCK_FILE, execute_with_evaluator, format_md_csv_header,
};
use dft_engine::{
    ionic::{ForceEvaluator, IonicEvaluation},
    model::ScfError,
    refscf::delivered::IonicSeed,
};
use dft_geometry::{Atom, Cell};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

struct AnharmonicDiatomicEvaluator {
    k_ha_bohr2: f64,
    r0_bohr: f64,
    g4_ha_bohr4: f64,
    fail_on_call: Option<usize>,
    calls: usize,
}

impl AnharmonicDiatomicEvaluator {
    fn new(fail_on_call: Option<usize>) -> Self {
        Self {
            k_ha_bohr2: 0.08,
            r0_bohr: 2.4,
            g4_ha_bohr4: 0.25,
            fail_on_call,
            calls: 0,
        }
    }
}

impl ForceEvaluator for AnharmonicDiatomicEvaluator {
    fn evaluate(
        &mut self,
        cell: &Cell,
        atoms: &[Atom],
        _seed: Option<&IonicSeed>,
    ) -> Result<IonicEvaluation, ScfError> {
        let idx = self.calls;
        self.calls += 1;
        if self.fail_on_call == Some(idx) {
            return Err(ScfError::NotConverged {
                history: Vec::new(),
            });
        }
        assert_eq!(atoms.len(), 2);
        let df = std::array::from_fn(|a| {
            let d = atoms[1].fractional_position[a] - atoms[0].fractional_position[a];
            d - d.round()
        });
        let dr = cell.fractional_to_cartesian_bohr(df);
        let dist = (dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]).sqrt();
        let u = dist - self.r0_bohr;
        let energy = 0.5 * self.k_ha_bohr2 * u * u + 0.25 * self.g4_ha_bohr4 * u * u * u * u;
        let f_coeff = -(self.k_ha_bohr2 * u + self.g4_ha_bohr4 * u * u * u) / dist;
        let f1 = [f_coeff * dr[0], f_coeff * dr[1], f_coeff * dr[2]];
        let f0 = [-f1[0], -f1[1], -f1[2]];
        Ok(IonicEvaluation {
            potential_energy_ha: energy,
            forces_ha_bohr: vec![f0, f1],
            scf_iterations: 4,
            verified: true,
            verification_coulomb_error_ha: Some(1.0e-13),
            density_residual: 0.0,
            seed: None,
        })
    }
}

fn load_v3_restart(restart_path: &Path) -> (String, String, Value) {
    let env: Value = serde_json::from_slice(&fs::read(restart_path).unwrap()).unwrap();
    let checksum = env["sha256"].as_str().unwrap().to_owned();
    let payload_str = env["payload"].as_str().unwrap().to_owned();
    assert_eq!(checksum, dft_cli::run::sha256(payload_str.as_bytes()));
    let payload: Value = serde_json::from_str(&payload_str).unwrap();
    assert_eq!(
        payload["version"].as_u64(),
        Some(MD_CLI_RESTART_VERSION as u64)
    );
    assert!(payload.get("frames").is_none());
    (checksum, payload_str, payload)
}

fn retarget_v3_checkpoint(full_restart: &Path, split_restart: &Path, expected_step: u64) {
    let (_, _, full_payload) = load_v3_restart(full_restart);
    let (_, _, mut split_payload) = load_v3_restart(split_restart);
    assert_eq!(split_payload["state"]["step"].as_u64(), Some(expected_step));
    assert_eq!(
        split_payload["frames_completed"].as_u64(),
        Some(expected_step + 1)
    );
    assert!(
        split_payload["state"]["thermostat_rng_state"]
            .as_u64()
            .is_some(),
        "NVT CSVR checkpoint must persist thermostat_rng_state"
    );

    split_payload["identity_sha256"] = full_payload["identity_sha256"].clone();
    split_payload["status"] = json!("running");

    let new_payload = serde_json::to_string(&split_payload).unwrap();
    let new_envelope = json!({
        "sha256": dft_cli::run::sha256(new_payload.as_bytes()),
        "payload": new_payload,
    });
    fs::write(split_restart, serde_json::to_vec(&new_envelope).unwrap()).unwrap();
}

#[test]
fn gate_b1_cli_v2_checkpoint_nvt_csvr_split_resume_and_scf_failure_rollback() {
    let root = std::env::temp_dir().join(format!("baandi-md-nvt-csvr-b1-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();

    let cell =
        Cell::from_user_rows_bohr([[14.0, 0.0, 0.0], [0.0, 14.0, 0.0], [0.0, 0.0, 14.0]]).unwrap();
    let atoms = [
        Atom::new("C", cell.cartesian_bohr_to_fractional([5.6, 7.0, 7.0])),
        Atom::new("O", cell.cartesian_bohr_to_fractional([8.2, 7.0, 7.0])),
    ];
    let elements = ["C", "O"];
    let cfg = BomdConfig {
        ensemble: Ensemble::NvtCsvr,
        dt_fs: 0.4,
        steps: 12,
        initial_velocities: InitialVelocityMode::MaxwellBoltzmann,
        temperature_k: Some(300.0),
        seed: Some(123),
        remove_com_momentum: true,
        thermostat_temperature_k: Some(300.0),
        thermostat_tau_fs: Some(10.0),
        thermostat_seed: Some(98765),
        warm_start: false,
        ..BomdConfig::default()
    };
    let provenance = json!({"gate": "stage-b-b1-cli"});
    let id = "stage-b-b1-cli-id";

    // 1. Uninterrupted reference 0..=12.
    let ref_dir = root.join("ref");
    let mut eval_ref = AnharmonicDiatomicEvaluator::new(None);
    execute_with_evaluator(
        cell.clone(),
        &atoms,
        &elements,
        &[],
        &cfg,
        &mut eval_ref,
        &ref_dir,
        id,
        &provenance,
        false,
        None,
        MAX_RESTART_BYTES,
        true,
    )
    .unwrap();

    // 2. Forced stop at step 5 via max_steps_this_run -> resume to 12.
    let split_dir = root.join("split");
    let mut eval_s1 = AnharmonicDiatomicEvaluator::new(None);
    execute_with_evaluator(
        cell.clone(),
        &atoms,
        &elements,
        &[],
        &cfg,
        &mut eval_s1,
        &split_dir,
        id,
        &provenance,
        false,
        Some(5),
        MAX_RESTART_BYTES,
        true,
    )
    .unwrap();
    let (_, _, split5_payload) = load_v3_restart(&split_dir.join("restart.json"));
    assert_eq!(split5_payload["state"]["step"].as_u64(), Some(5));
    assert!(
        split5_payload["state"]["thermostat_rng_state"]
            .as_u64()
            .is_some()
    );

    let mut eval_s2 = AnharmonicDiatomicEvaluator::new(None);
    execute_with_evaluator(
        cell.clone(),
        &atoms,
        &elements,
        &[],
        &cfg,
        &mut eval_s2,
        &split_dir,
        id,
        &provenance,
        true,
        None,
        MAX_RESTART_BYTES,
        true,
    )
    .unwrap();

    // 3. Mid-run SCF failure on call 6 (step 6) -> verify state/RNG/heat/streams match step 5
    //    bit-identically, then resume to step 12 and verify bit-identity with uninterrupted ref!
    let fail_dir = root.join("fail");
    let mut eval_f1 = AnharmonicDiatomicEvaluator::new(Some(6));
    let err = execute_with_evaluator(
        cell.clone(),
        &atoms,
        &elements,
        &[],
        &cfg,
        &mut eval_f1,
        &fail_dir,
        id,
        &provenance,
        false,
        None,
        MAX_RESTART_BYTES,
        true,
    )
    .unwrap_err();
    assert_eq!(err.code, 3);
    let (_, _, fail5_payload) = load_v3_restart(&fail_dir.join("restart.json"));
    assert_eq!(fail5_payload["status"].as_str(), Some("failed"));
    assert_eq!(fail5_payload["state"], split5_payload["state"]);

    let mut eval_f2 = AnharmonicDiatomicEvaluator::new(None);
    execute_with_evaluator(
        cell,
        &atoms,
        &elements,
        &[],
        &cfg,
        &mut eval_f2,
        &fail_dir,
        id,
        &provenance,
        true,
        None,
        MAX_RESTART_BYTES,
        true,
    )
    .unwrap();

    let ref_restart = fs::read(ref_dir.join("restart.json")).unwrap();
    let ref_csv = fs::read(ref_dir.join("md.csv")).unwrap();
    let ref_xyz = fs::read(ref_dir.join("trajectory.extxyz")).unwrap();
    let ref_results: Value =
        serde_json::from_slice(&fs::read(ref_dir.join("results.json")).unwrap()).unwrap();
    assert_eq!(ref_results["md"]["ensemble"].as_str(), Some("nvt_csvr"));
    assert_eq!(ref_results["md"]["integrator"].as_str(), Some("obabo_csvr"));
    assert_eq!(
        ref_results["md"]["thermostat"]["kind"].as_str(),
        Some("csvr")
    );
    assert_eq!(
        ref_results["md"]["thermostat"]["splitting"].as_str(),
        Some("obabo")
    );
    assert!(
        ref_results["md"]["thermostat"]["rng_state"]
            .as_u64()
            .is_some()
    );

    for (label, dir) in [("split", &split_dir), ("fail_resume", &fail_dir)] {
        assert_eq!(
            fs::read(dir.join("restart.json")).unwrap(),
            ref_restart,
            "{label}: restart.json mismatch"
        );
        assert_eq!(
            fs::read(dir.join("md.csv")).unwrap(),
            ref_csv,
            "{label}: md.csv mismatch"
        );
        assert_eq!(
            fs::read(dir.join("trajectory.extxyz")).unwrap(),
            ref_xyz,
            "{label}: trajectory.extxyz mismatch"
        );
        let res: Value =
            serde_json::from_slice(&fs::read(dir.join("results.json")).unwrap()).unwrap();
        assert_eq!(res["md"]["summary"], ref_results["md"]["summary"]);
        assert_eq!(res["md"]["thermostat"], ref_results["md"]["thermostat"]);
    }

    let _ = fs::remove_dir_all(&root);
}

fn build_h2_nvt_input(steps: usize, extra_bomd: &str) -> String {
    format!(
        r#"[system]
name = "h2-md-nvt-csvr"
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
standard_threshold_ha = 1e-12

[md.bomd]
dt_fs = 0.25
steps = {steps}
warm_start = false
{extra_bomd}"#
    )
}

fn run_baandi_md(
    work_dir: &Path,
    input_name: &str,
    out_name: &str,
    resume: bool,
) -> std::process::Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_dft-cli"));
    cmd.current_dir(work_dir)
        .args(["md", input_name, "--output-dir", out_name]);
    if resume {
        cmd.arg("--resume");
    }
    cmd.output().expect("failed to execute baandi md")
}

#[test]
fn gate_b2_cli_rejects_npt_and_invalid_thermostat_configs_fail_closed() {
    let root = std::env::temp_dir().join(format!("baandi-md-nvt-csvr-b2-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();
    let upf =
        common::gaussian_with(1.0, 1.5, false, 401).replace("element=\"Xx\"", "element=\"H\"");
    fs::write(root.join("H.upf"), upf).unwrap();

    let bad_cases = [
        ("npt_rejected", "ensemble = \"npt\"\n"),
        (
            "nvt_missing_temp",
            "ensemble = \"nvt_csvr\"\nthermostat_tau_fs = 10.0\n",
        ),
        (
            "nvt_missing_tau",
            "ensemble = \"nvt_csvr\"\nthermostat_temperature_k = 300.0\n",
        ),
        (
            "nvt_zero_tau",
            "ensemble = \"nvt_csvr\"\nthermostat_temperature_k = 300.0\nthermostat_tau_fs = 0.0\n",
        ),
        (
            "nvt_neg_temp",
            "ensemble = \"nvt_csvr\"\nthermostat_temperature_k = -10.0\nthermostat_tau_fs = 10.0\n",
        ),
        (
            "nve_with_bath_temp",
            "ensemble = \"nve\"\nthermostat_temperature_k = 300.0\n",
        ),
        (
            "nve_with_bath_tau",
            "ensemble = \"nve\"\nthermostat_tau_fs = 10.0\n",
        ),
        (
            "nve_with_bath_seed",
            "ensemble = \"nve\"\nthermostat_seed = 7\n",
        ),
    ];

    for (label, extra) in bad_cases {
        let input_name = format!("{label}.toml");
        fs::write(root.join(&input_name), build_h2_nvt_input(2, extra)).unwrap();
        let out = run_baandi_md(&root, &input_name, &format!("out_{label}"), false);
        assert!(
            !out.status.success(),
            "{label}: expected baandi md to fail closed, but it succeeded"
        );
        assert_eq!(
            out.status.code(),
            Some(1),
            "{label}: expected exit code 1, got {:?}\nstderr: {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn gate_b5_nc_pure_pw_h2_cli_nvt_csvr_sanity_and_bit_exact_split_resume() {
    // Self-contained NC pure-PW H2 fixed-cell NVT CSVR CLI sanity check:
    // T = 300 K, tau_fs = 10.0, dt_fs = 0.25, steps = 6, warm_start = false, split/resume at step 3.
    // Note: sanity check only; no claim of physical validation from synthetic tests alone.
    let root: PathBuf =
        std::env::temp_dir().join(format!("baandi-md-nvt-csvr-b5-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();

    let upf =
        common::gaussian_with(1.0, 1.5, false, 401).replace("element=\"Xx\"", "element=\"H\"");
    fs::write(root.join("H.upf"), upf).unwrap();

    let bomd_extra = concat!(
        "ensemble = \"nvt_csvr\"\n",
        "initial_velocities = \"maxwell_boltzmann\"\n",
        "temperature_k = 300.0\n",
        "seed = 42\n",
        "remove_com_momentum = true\n",
        "thermostat_temperature_k = 300.0\n",
        "thermostat_tau_fs = 10.0\n",
        "thermostat_seed = 20261209\n",
    );
    fs::write(
        root.join("input_full.toml"),
        build_h2_nvt_input(6, bomd_extra),
    )
    .unwrap();
    fs::write(
        root.join("input_split3.toml"),
        build_h2_nvt_input(3, bomd_extra),
    )
    .unwrap();

    // 1. Uninterrupted 6-step run.
    let out_full = run_baandi_md(&root, "input_full.toml", "full", false);
    assert!(
        out_full.status.success(),
        "full NVT CSVR run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out_full.stdout),
        String::from_utf8_lossy(&out_full.stderr)
    );

    // 2. Split run: 0..=3 -> retarget identity_sha256 & status="running" -> --resume to 6.
    let out_s1 = run_baandi_md(&root, "input_split3.toml", "split", false);
    assert!(
        out_s1.status.success(),
        "split leg 1 failed:\nstderr:\n{}",
        String::from_utf8_lossy(&out_s1.stderr)
    );
    let full_dir = root.join("full");
    let split_dir = root.join("split");
    retarget_v3_checkpoint(
        &full_dir.join("restart.json"),
        &split_dir.join("restart.json"),
        3,
    );
    let out_s2 = run_baandi_md(&root, "input_full.toml", "split", true);
    assert!(
        out_s2.status.success(),
        "split leg 2 (--resume) failed:\nstderr:\n{}",
        String::from_utf8_lossy(&out_s2.stderr)
    );

    // 3. Verify 100% bit-exact split-resume across restart.json, md.csv, trajectory.extxyz, results.json.
    let (full_sha, full_payload, full_restart) = load_v3_restart(&full_dir.join("restart.json"));
    let (split_sha, split_payload, split_restart) =
        load_v3_restart(&split_dir.join("restart.json"));
    assert_eq!(full_sha, split_sha, "restart.json sha256 mismatch");
    assert_eq!(full_payload, split_payload, "restart.json payload mismatch");
    assert_eq!(
        full_restart["state"]["thermostat_rng_state"],
        split_restart["state"]["thermostat_rng_state"]
    );
    assert!(
        full_restart["state"]["thermostat_rng_state"]
            .as_u64()
            .is_some()
    );

    let full_csv = fs::read_to_string(full_dir.join("md.csv")).unwrap();
    let split_csv = fs::read_to_string(split_dir.join("md.csv")).unwrap();
    assert_eq!(
        full_csv, split_csv,
        "md.csv mismatch between full and split --resume"
    );

    let full_xyz = fs::read_to_string(full_dir.join("trajectory.extxyz")).unwrap();
    let split_xyz = fs::read_to_string(split_dir.join("trajectory.extxyz")).unwrap();
    assert_eq!(
        full_xyz, split_xyz,
        "trajectory.extxyz mismatch between full and split --resume"
    );

    let full_results: Value =
        serde_json::from_slice(&fs::read(full_dir.join("results.json")).unwrap()).unwrap();
    let split_results: Value =
        serde_json::from_slice(&fs::read(split_dir.join("results.json")).unwrap()).unwrap();
    assert_eq!(
        full_results["md"]["summary"],
        split_results["md"]["summary"]
    );
    assert_eq!(
        full_results["md"]["latest_frame"],
        split_results["md"]["latest_frame"]
    );
    assert_eq!(
        full_results["md"]["thermostat"],
        split_results["md"]["thermostat"]
    );

    // 4. Verify physical/numerical sanity invariants on every step (0..=6):
    //    SCF-verified, max |P_com| < 1e-13 au, non-zero thermostat heat, bounded H_tilde drift.
    let mut csv_lines = full_csv.lines();
    assert_eq!(
        format!("{}\n", csv_lines.next().unwrap()),
        format_md_csv_header()
    );
    let mut rows = 0usize;
    let mut max_pcom = 0.0_f64;
    let mut last_heat = 0.0_f64;
    let mut h0 = 0.0_f64;
    let mut max_dh = 0.0_f64;
    for row in csv_lines {
        let cols: Vec<&str> = row.split(',').collect();
        assert_eq!(cols.len(), 19);
        let step: usize = cols[0].parse().unwrap();
        assert_eq!(step, rows);
        let p_norm: f64 = cols[14].parse().unwrap();
        let verified: bool = cols[16].parse().unwrap();
        let heat_ha: f64 = cols[17].parse().unwrap();
        let conserved_ha: f64 = cols[18].parse().unwrap();
        assert!(verified, "step {step} was not SCF-verified");
        max_pcom = max_pcom.max(p_norm);
        if rows == 0 {
            h0 = conserved_ha;
            assert_eq!(heat_ha, 0.0);
        }
        max_dh = max_dh.max((conserved_ha - h0).abs());
        last_heat = heat_ha;
        rows += 1;
    }
    assert_eq!(rows, 7, "expected 7 frames (steps 0..=6)");
    assert!(
        max_pcom < 1.0e-13,
        "NC pure-PW H2 NVT CSVR max |P_com| = {max_pcom:e} >= 1e-13 au"
    );
    assert!(
        last_heat.abs() > 0.0,
        "expected non-zero thermostat heat transfer"
    );
    assert!(
        max_dh < 1.0e-3,
        "unexpectedly large Bussi H_tilde drift on H2 sanity run: {max_dh:e} Ha"
    );

    // Check extxyz comment lines carry thermostat_heat and conserved_quantity in eV.
    assert!(full_xyz.contains("thermostat_heat="));
    assert!(full_xyz.contains("conserved_quantity="));

    println!(
        "Gate B5 PASS (NC pure-PW H2 NVT CSVR sanity, T=300 K, tau=10 fs, dt=0.25 fs, steps=6): all 7 frames SCF-verified, max|P_com|={max_pcom:.3e} au, Q_thermostat={last_heat:.4e} Ha, max|dH_tilde|={max_dh:.4e} Ha, split@3 --resume bit_exact=true"
    );

    let _ = fs::remove_dir_all(&root);
}

fn compute_cli_identity_sha256(
    input_bytes: &[u8],
    md_config: &BomdConfig,
    upf_bytes: &[u8],
) -> String {
    let exe_sha = dft_cli::run::sha256(&fs::read(env!("CARGO_BIN_EXE_dft-cli")).unwrap());
    let mut identity_bytes = input_bytes.to_vec();
    identity_bytes.extend(exe_sha.as_bytes());
    identity_bytes.extend(std::env::consts::ARCH.as_bytes());
    identity_bytes.extend(std::env::consts::OS.as_bytes());
    identity_bytes.extend(serde_json::to_vec(md_config).unwrap());
    identity_bytes.extend(dft_cli::run::sha256(upf_bytes).as_bytes());
    dft_cli::run::sha256(&identity_bytes)
}

#[test]
fn cli_rejects_v2_restart_preserving_hashes_and_17col_csv_and_verifies_same_binary_v3_resume() {
    let root = std::env::temp_dir().join(format!(
        "baandi-md-v2-vs-v3-cli-regression-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();

    let upf =
        common::gaussian_with(1.0, 1.5, false, 401).replace("element=\"Xx\"", "element=\"H\"");
    let upf_bytes = upf.as_bytes();
    fs::write(root.join("H.upf"), upf_bytes).unwrap();

    let nve_extra =
        "ensemble = \"nve\"\ninitial_velocities = \"zero\"\nremove_com_momentum = false\n";
    let nvt_extra = concat!(
        "ensemble = \"nvt_csvr\"\n",
        "initial_velocities = \"zero\"\n",
        "remove_com_momentum = false\n",
        "thermostat_temperature_k = 300.0\n",
        "thermostat_tau_fs = 10.0\n",
        "thermostat_seed = 7\n",
    );
    let nve_toml = build_h2_nvt_input(3, nve_extra);
    let nvt_toml = build_h2_nvt_input(3, nvt_extra);
    fs::write(root.join("nve.toml"), &nve_toml).unwrap();
    fs::write(root.join("nvt.toml"), &nvt_toml).unwrap();

    let nve_cfg = BomdConfig {
        ensemble: Ensemble::Nve,
        dt_fs: 0.25,
        steps: 3,
        initial_velocities: InitialVelocityMode::Zero,
        remove_com_momentum: false,
        warm_start: false,
        ..BomdConfig::default()
    };

    // --- Part A: Authentic Stage A (#212) v2 output dir (17-column CSV, pre-NVT payload) ---
    let v2_dir = root.join("v2_out");
    fs::create_dir_all(&v2_dir).unwrap();

    let csv_17col = concat!(
        "step,time_fs,time_au,potential_energy_ha,kinetic_energy_ha,total_energy_ha,energy_drift_ha,potential_energy_ev,kinetic_energy_ev,total_energy_ev,temperature_k,com_px_au,com_py_au,com_pz_au,com_p_norm_au,scf_iterations,verified\n",
        "0,0.00000000000000000e0,0.00000000000000000e0,-1.00000000000000000e0,0.00000000000000000e0,-1.00000000000000000e0,0.00000000000000000e0,-2.72113862459880008e1,0.00000000000000000e0,-2.72113862459880008e1,0.00000000000000000e0,0.00000000000000000e0,0.00000000000000000e0,0.00000000000000000e0,0.00000000000000000e0,4,true\n",
        "1,2.50000000000000000e-1,1.03353433364102750e1,-1.00000000000000000e0,0.00000000000000000e0,-1.00000000000000000e0,0.00000000000000000e0,-2.72113862459880008e1,0.00000000000000000e0,-2.72113862459880008e1,0.00000000000000000e0,0.00000000000000000e0,0.00000000000000000e0,0.00000000000000000e0,0.00000000000000000e0,4,true\n",
    );
    let xyz_v2 = concat!(
        "2\n",
        "Lattice=\"4.23341772000000000e0 0.0 0.0 0.0 4.23341772000000000e0 0.0 0.0 0.0 4.23341772000000000e0\" Properties=species:S:1:pos:R:3:vel:R:3:forces:R:3 energy=-2.72113862459880008e1 kinetic_energy=0.0 total_energy=-2.72113862459880008e1 temperature=0.0 time=0.0 step=0 pbc=\"T T T\"\n",
        "H 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0\n",
        "H 1.14302278440000000e0 9.73686075600000000e-1 8.04349366800000000e-1 0.0 0.0 0.0 0.0 0.0 0.0\n",
        "2\n",
        "Lattice=\"4.23341772000000000e0 0.0 0.0 0.0 4.23341772000000000e0 0.0 0.0 0.0 4.23341772000000000e0\" Properties=species:S:1:pos:R:3:vel:R:3:forces:R:3 energy=-2.72113862459880008e1 kinetic_energy=0.0 total_energy=-2.72113862459880008e1 temperature=0.0 time=2.5e-1 step=1 pbc=\"T T T\"\n",
        "H 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0\n",
        "H 1.14302278440000000e0 9.73686075600000000e-1 8.04349366800000000e-1 0.0 0.0 0.0 0.0 0.0 0.0\n",
    );
    fs::write(v2_dir.join("md.csv"), csv_17col).unwrap();
    fs::write(v2_dir.join("trajectory.extxyz"), xyz_v2).unwrap();

    // Even if identity_sha256 matched, version 2 MUST be rejected BEFORE strict v3 payload decode.
    let nve_identity = compute_cli_identity_sha256(nve_toml.as_bytes(), &nve_cfg, upf_bytes);
    let v2_payload = json!({
        "version": 2,
        "identity_sha256": nve_identity,
        "dt_au": "4024abb245f8c398",
        "state": {
            "step": 1,
            "time_au": "4024abb245f8c398",
            "unwrapped_positions_bohr": [
                ["0000000000000000", "0000000000000000", "0000000000000000"],
                ["400147ae147ae148", "3ffd70a3d70a3d71", "3ff851eb851eb852"]
            ],
            "fractional_positions": [
                ["0000000000000000", "0000000000000000", "0000000000000000"],
                ["3fd147ae147ae148", "3fcd70a3d70a3d71", "3fc851eb851eb852"]
            ],
            "velocities_bohr_per_au": [
                ["0000000000000000", "0000000000000000", "0000000000000000"],
                ["0000000000000000", "0000000000000000", "0000000000000000"]
            ],
            "forces_ha_bohr": [
                ["0000000000000000", "0000000000000000", "0000000000000000"],
                ["0000000000000000", "0000000000000000", "0000000000000000"]
            ],
            "masses_amu": ["3ff020c49ba5e354", "3ff020c49ba5e354"],
            "potential_energy_ha": "bff0000000000000",
            "kinetic_energy_ha": "0000000000000000",
            "total_energy_ha": "bff0000000000000",
            "temperature_k": "0000000000000000",
            "com_momentum_au": ["0000000000000000", "0000000000000000", "0000000000000000"],
            "scf_iterations": 4,
            "verified": true,
            "verification_coulomb_error_ha": "3d3c25c268497682"
        },
        "initial_total_energy_ha": "bff0000000000000",
        "frames_completed": 2,
        "running_stats": {
            "count": 2,
            "initial_total_energy_ha": "bff0000000000000",
            "final_total_energy_ha": "bff0000000000000",
            "max_abs_energy_drift_ha": "0000000000000000",
            "sum_sq_energy_drift_ha": "0000000000000000",
            "sum_temperature_k": "0000000000000000",
            "max_com_momentum_norm_au": "0000000000000000"
        },
        "streams": {
            "md_csv_bytes": csv_17col.len() as u64,
            "md_csv_sha256": dft_cli::run::sha256(csv_17col.as_bytes()),
            "extxyz_bytes": xyz_v2.len() as u64,
            "extxyz_sha256": dft_cli::run::sha256(xyz_v2.as_bytes())
        },
        "status": "running"
    })
    .to_string();
    let v2_envelope = json!({
        "sha256": dft_cli::run::sha256(v2_payload.as_bytes()),
        "payload": v2_payload,
    });
    fs::write(
        v2_dir.join("restart.json"),
        serde_json::to_vec(&v2_envelope).unwrap(),
    )
    .unwrap();

    let before_restart = fs::read(v2_dir.join("restart.json")).unwrap();
    let before_csv = fs::read(v2_dir.join("md.csv")).unwrap();
    let before_xyz = fs::read(v2_dir.join("trajectory.extxyz")).unwrap();
    let before_restart_sha = dft_cli::run::sha256(&before_restart);
    let before_csv_sha = dft_cli::run::sha256(&before_csv);
    let before_xyz_sha = dft_cli::run::sha256(&before_xyz);

    for (label, input_name) in [
        ("v2_resume_as_nve", "nve.toml"),
        ("v2_resume_as_nvt", "nvt.toml"),
    ] {
        let out = run_baandi_md(&root, input_name, "v2_out", true);
        assert!(
            !out.status.success(),
            "{label}: expected fail-closed rejection of v2 checkpoint"
        );
        assert_eq!(
            out.status.code(),
            Some(1),
            "{label}: expected exit code 1, got {:?}",
            out.status.code()
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("version 2")
                && stderr.contains("version 3")
                && stderr.contains("17-column")
                && stderr.contains("19-column")
                && stderr.contains("original version 2 binary")
                && stderr.contains("fresh output directory"),
            "{label}: expected actionable v2 vs v3 diagnostic (not raw serde decode error), got:\n{stderr}"
        );
        assert!(
            !stderr.contains("missing field"),
            "{label}: version check must precede strict serde payload decode, got:\n{stderr}"
        );

        // Verify restart.json, md.csv, and trajectory.extxyz hashes AND 17-column row widths are untouched.
        let after_restart = fs::read(v2_dir.join("restart.json")).unwrap();
        let after_csv = fs::read(v2_dir.join("md.csv")).unwrap();
        let after_xyz = fs::read(v2_dir.join("trajectory.extxyz")).unwrap();
        assert_eq!(
            dft_cli::run::sha256(&after_restart),
            before_restart_sha,
            "{label}: restart.json hash mutated"
        );
        assert_eq!(
            dft_cli::run::sha256(&after_csv),
            before_csv_sha,
            "{label}: md.csv hash mutated"
        );
        assert_eq!(
            dft_cli::run::sha256(&after_xyz),
            before_xyz_sha,
            "{label}: trajectory.extxyz hash mutated"
        );
        let csv_text = std::str::from_utf8(&after_csv).unwrap();
        let lines: Vec<&str> = csv_text.lines().collect();
        assert_eq!(lines.len(), 3, "{label}: expected 1 header + 2 data rows");
        for (idx, row) in lines.iter().enumerate() {
            assert_eq!(
                row.split(',').count(),
                17,
                "{label}: md.csv line {idx} row width mutated from 17 columns"
            );
        }
    }

    // --- Part B: Same-binary v3 resume via real `baandi md` binary (zero DFT SCF) + strict identity hash ---
    let v3_nve_toml = build_h2_nvt_input(1, nve_extra);
    fs::write(root.join("nve_v3_1step.toml"), &v3_nve_toml).unwrap();
    let v3_cfg = BomdConfig {
        ensemble: Ensemble::Nve,
        dt_fs: 0.25,
        steps: 1,
        initial_velocities: InitialVelocityMode::Zero,
        remove_com_momentum: false,
        warm_start: false,
        ..BomdConfig::default()
    };
    let v3_identity = compute_cli_identity_sha256(v3_nve_toml.as_bytes(), &v3_cfg, upf_bytes);

    let cell =
        Cell::from_user_rows_bohr([[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]]).unwrap();
    let atoms = [
        Atom::new("H", [0.0, 0.0, 0.0]),
        Atom::new("H", [0.27, 0.23, 0.19]),
    ];
    let v3_dir = root.join("v3_out");
    let mut eval = AnharmonicDiatomicEvaluator::new(None);
    execute_with_evaluator(
        cell,
        &atoms,
        &["H", "H"],
        &[],
        &v3_cfg,
        &mut eval,
        &v3_dir,
        &v3_identity,
        &json!({"synthetic": true}),
        false,
        None,
        MAX_RESTART_BYTES,
        true,
    )
    .unwrap();

    // Mark status = "running" while keeping exact v3 payload/watermarks and verify same-binary CLI --resume succeeds.
    let (_, _, mut v3_payload) = load_v3_restart(&v3_dir.join("restart.json"));
    assert_eq!(v3_payload["version"].as_u64(), Some(3));
    assert_eq!(v3_payload["state"]["step"].as_u64(), Some(1));
    v3_payload["status"] = json!("running");
    let v3_payload_str = serde_json::to_string(&v3_payload).unwrap();
    fs::write(
        v3_dir.join("restart.json"),
        serde_json::to_vec(&json!({
            "sha256": dft_cli::run::sha256(v3_payload_str.as_bytes()),
            "payload": v3_payload_str,
        }))
        .unwrap(),
    )
    .unwrap();

    let v3_csv_before = fs::read(v3_dir.join("md.csv")).unwrap();
    let v3_xyz_before = fs::read(v3_dir.join("trajectory.extxyz")).unwrap();
    for (idx, row) in std::str::from_utf8(&v3_csv_before)
        .unwrap()
        .lines()
        .enumerate()
    {
        assert_eq!(
            row.split(',').count(),
            19,
            "v3 NVE md.csv line {idx} must have 19 columns"
        );
    }

    let out_v3 = run_baandi_md(&root, "nve_v3_1step.toml", "v3_out", true);
    assert!(
        out_v3.status.success(),
        "same-binary v3 --resume failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out_v3.stdout),
        String::from_utf8_lossy(&out_v3.stderr)
    );
    let (_, _, resumed_payload) = load_v3_restart(&v3_dir.join("restart.json"));
    assert_eq!(resumed_payload["version"].as_u64(), Some(3));
    assert_eq!(resumed_payload["status"].as_str(), Some("completed"));
    assert_eq!(fs::read(v3_dir.join("md.csv")).unwrap(), v3_csv_before);
    assert_eq!(
        fs::read(v3_dir.join("trajectory.extxyz")).unwrap(),
        v3_xyz_before
    );

    // Strict input/executable identity hash check: changing 1 comment line in input must fail closed without mutation.
    let modified_toml = format!("{v3_nve_toml}\n# altered input\n");
    fs::write(root.join("nve_v3_modified.toml"), &modified_toml).unwrap();
    let v3_restart_after = fs::read(v3_dir.join("restart.json")).unwrap();
    let out_mismatch = run_baandi_md(&root, "nve_v3_modified.toml", "v3_out", true);
    assert!(!out_mismatch.status.success());
    assert_eq!(out_mismatch.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&out_mismatch.stderr).contains("identity SHA-256 mismatch"),
        "expected strict identity SHA-256 mismatch, got:\n{}",
        String::from_utf8_lossy(&out_mismatch.stderr)
    );
    assert_eq!(
        fs::read(v3_dir.join("restart.json")).unwrap(),
        v3_restart_after
    );
    assert_eq!(fs::read(v3_dir.join("md.csv")).unwrap(), v3_csv_before);
    assert_eq!(
        fs::read(v3_dir.join("trajectory.extxyz")).unwrap(),
        v3_xyz_before
    );

    let _ = fs::remove_dir_all(&root);
}

fn try_read_v3_restart_payload(restart_path: &Path) -> Option<Value> {
    let raw = fs::read(restart_path).ok()?;
    let env: Value = serde_json::from_slice(&raw).ok()?;
    let checksum = env.get("sha256")?.as_str()?;
    let payload_str = env.get("payload")?.as_str()?;
    if checksum != dft_cli::run::sha256(payload_str.as_bytes()) {
        return None;
    }
    let payload: Value = serde_json::from_str(payload_str).ok()?;
    if payload.get("version")?.as_u64() != Some(MD_CLI_RESTART_VERSION as u64) {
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

    fn kill_and_reap(&mut self) -> std::process::ExitStatus {
        let mut child = self.0.take().expect("child already reaped");
        let _ = child.kill();
        child.wait().expect("failed to reap child after SIGKILL")
    }

    fn reap_exited(&mut self) -> std::process::ExitStatus {
        let mut child = self.0.take().expect("child already reaped");
        child.wait().expect("failed to reap exited child")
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

#[test]
fn cli_genuine_interior_stop_and_untouched_same_binary_resume_nvt_csvr() {
    // End-to-end #213 regression using the exact same `baandi md` binary and a single
    // unchanged `input.toml` on a small local NC pure-PW H2 NVT-CSVR fixture:
    //   1. Run continuously to step 6.
    //   2. Spawn the same binary on the same unchanged input with stdout/stderr
    //      redirected to log files (no undrained pipes), interrupt it in the
    //      interior (1 <= step < 6, status = "running") via real SIGKILL with
    //      guaranteed kill/reap on deadline and bounded retry if the child races
    //      to completion before SIGKILL takes effect, and resume directly with
    //      `--resume` WITHOUT modifying or retargeting any file.
    //   3. Assert bit-exact parity across the full `trajectory.extxyz`, 19-column
    //      `md.csv`, final `restart.json` (nuclear state + `thermostat_rng_state`),
    //      and `results.json`.
    //
    // Scope note: `warm_start = false` tests qualified cold-start bit-exact continuity
    // only and does NOT imply bit-exact `warm_start = true` parity across restarts.
    let root: PathBuf = std::env::temp_dir().join(format!(
        "baandi-md-nvt-interior-stop-resume-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();

    let upf =
        common::gaussian_with(1.0, 1.5, false, 401).replace("element=\"Xx\"", "element=\"H\"");
    fs::write(root.join("H.upf"), upf).unwrap();

    let target_steps: u64 = 6;
    let bomd_extra = concat!(
        "ensemble = \"nvt_csvr\"\n",
        "initial_velocities = \"maxwell_boltzmann\"\n",
        "temperature_k = 300.0\n",
        "seed = 42\n",
        "remove_com_momentum = true\n",
        "thermostat_temperature_k = 300.0\n",
        "thermostat_tau_fs = 10.0\n",
        "thermostat_seed = 20261210\n",
    );
    // Slightly higher cutoff (5.0 Ry vs 4.0 Ry) keeps each SCF step comfortably above
    // the 2 ms watcher cadence while keeping the full 6-step run under ~2 seconds.
    let input_text = build_h2_nvt_input(target_steps as usize, bomd_extra)
        .replace("ecutwfc_ry = 4.0", "ecutwfc_ry = 5.0");
    let input_path = root.join("input.toml");
    fs::write(&input_path, &input_text).unwrap();
    let input_sha = dft_cli::run::sha256(&fs::read(&input_path).unwrap());

    // 1. Continuous reference run (steps 0..=6).
    let out_full = run_baandi_md(&root, "input.toml", "full", false);
    assert!(
        out_full.status.success(),
        "continuous NVT CSVR run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out_full.stdout),
        String::from_utf8_lossy(&out_full.stderr)
    );
    let full_dir = root.join("full");

    // 2. Genuine interior stop using the EXACT same binary and unchanged `input.toml`.
    //    Trigger kill as soon as step >= 1 (leaving 5 full SCF steps of margin), redirect
    //    stdout/stderr to files so pipes can never block, guarantee kill+reap on deadline,
    //    and treat a finished-before-SIGKILL race as a retryable miss (bounded at 5 tries).
    let mut captured: Option<(String, u64, u64, String)> = None;
    let mut attempt_notes: Vec<String> = Vec::new();
    for attempt in 0..5usize {
        let split_name = format!("split_{attempt}");
        let split_dir = root.join(&split_name);
        let restart_path = split_dir.join("restart.json");
        let stdout_log = root.join(format!("{split_name}.stdout.log"));
        let stderr_log = root.join(format!("{split_name}.stderr.log"));

        let child = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
            .current_dir(&root)
            .args(["md", "input.toml", "--output-dir", &split_name])
            .stdin(Stdio::null())
            .stdout(Stdio::from(fs::File::create(&stdout_log).unwrap()))
            .stderr(Stdio::from(fs::File::create(&stderr_log).unwrap()))
            .spawn()
            .expect("failed to spawn baandi md child");
        let mut guard = ChildKillGuard::new(child);

        let deadline = Instant::now() + Duration::from_secs(60);
        let mut saw_interior = false;
        let mut natural_exit: Option<std::process::ExitStatus> = None;
        while Instant::now() < deadline {
            if let Some(payload) = try_read_v3_restart_payload(&restart_path) {
                let step = payload["state"]["step"].as_u64().unwrap_or(0);
                let status = payload["status"].as_str().unwrap_or("");
                if step >= 1 && step < target_steps && status == "running" {
                    saw_interior = true;
                    break;
                }
            }
            if let Some(exit) = guard.try_wait().expect("try_wait failed") {
                natural_exit = Some(exit);
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }

        if let Some(exit) = natural_exit {
            let status = guard.reap_exited();
            if !exit.success() {
                let stderr = fs::read_to_string(&stderr_log).unwrap_or_default();
                panic!(
                    "attempt {attempt}: child exited unexpectedly with {status:?} before interior stop:\nstderr:\n{stderr}"
                );
            }
            attempt_notes.push(format!(
                "attempt {attempt}: child completed cleanly before interior checkpoint was observed"
            ));
            continue;
        }

        if !saw_interior {
            let status = guard.kill_and_reap();
            let stderr = fs::read_to_string(&stderr_log).unwrap_or_default();
            panic!(
                "attempt {attempt}: timed out waiting for interior checkpoint (killed & reaped with {status:?}):\nstderr:\n{stderr}"
            );
        }

        let kill_status = guard.kill_and_reap();
        if kill_status.success() {
            // Child raced to clean exit in the window between reading restart.json and SIGKILL.
            attempt_notes.push(format!(
                "attempt {attempt}: child raced to clean exit before SIGKILL took effect"
            ));
            continue;
        }

        let (stopped_sha, _, stopped_payload) = load_v3_restart(&restart_path);
        let stopped_step = stopped_payload["state"]["step"].as_u64().unwrap();
        let stopped_status = stopped_payload["status"].as_str().unwrap();
        if stopped_step >= 1 && stopped_step < target_steps && stopped_status == "running" {
            let stopped_rng = stopped_payload["state"]["thermostat_rng_state"]
                .as_u64()
                .expect("interior checkpoint must persist thermostat_rng_state");
            captured = Some((split_name, stopped_step, stopped_rng, stopped_sha));
            break;
        }
        attempt_notes.push(format!(
            "attempt {attempt}: SIGKILL landed after step {stopped_step} (status={stopped_status:?})"
        ));
    }

    let (split_name, stopped_step, stopped_rng, stopped_restart_sha) = captured.unwrap_or_else(
        || {
            panic!(
                "failed to capture a genuine interior stop before step {target_steps} across bounded retries: {attempt_notes:?}"
            )
        },
    );
    let split_dir = root.join(&split_name);

    // Confirm input.toml and split restart.json are completely untouched (no retargeting).
    assert_eq!(
        dft_cli::run::sha256(&fs::read(&input_path).unwrap()),
        input_sha,
        "input.toml must remain unchanged"
    );
    let (pre_resume_sha, _, _) = load_v3_restart(&split_dir.join("restart.json"));
    assert_eq!(
        pre_resume_sha, stopped_restart_sha,
        "restart.json must not be modified or retargeted before --resume"
    );

    // 3. Untouched same-binary `--resume` with the unchanged `input.toml`.
    let out_resume = run_baandi_md(&root, "input.toml", &split_name, true);
    assert!(
        out_resume.status.success(),
        "untouched same-binary --resume from step {stopped_step} failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out_resume.stdout),
        String::from_utf8_lossy(&out_resume.stderr)
    );
    assert_eq!(
        dft_cli::run::sha256(&fs::read(&input_path).unwrap()),
        input_sha,
        "input.toml must remain unchanged after --resume"
    );

    // 4. Compare complete trajectory, md.csv, final nuclear/RNG state, and results.json.
    let full_xyz = fs::read_to_string(full_dir.join("trajectory.extxyz")).unwrap();
    let split_xyz = fs::read_to_string(split_dir.join("trajectory.extxyz")).unwrap();
    assert_eq!(
        split_xyz, full_xyz,
        "trajectory.extxyz mismatch after untouched resume from step {stopped_step}"
    );

    let full_csv = fs::read_to_string(full_dir.join("md.csv")).unwrap();
    let split_csv = fs::read_to_string(split_dir.join("md.csv")).unwrap();
    assert_eq!(
        split_csv, full_csv,
        "md.csv mismatch after untouched resume from step {stopped_step}"
    );
    let csv_lines: Vec<&str> = split_csv.lines().collect();
    assert_eq!(csv_lines.len(), (target_steps + 2) as usize);
    for (idx, line) in csv_lines.iter().enumerate() {
        assert_eq!(
            line.split(',').count(),
            19,
            "md.csv line {idx} must have 19 columns"
        );
    }

    let (full_sha, full_payload, full_restart) = load_v3_restart(&full_dir.join("restart.json"));
    let (split_sha, split_payload, split_restart) =
        load_v3_restart(&split_dir.join("restart.json"));
    assert_eq!(split_sha, full_sha, "final restart.json sha256 mismatch");
    assert_eq!(
        split_payload, full_payload,
        "final restart.json payload mismatch"
    );
    assert_eq!(split_restart["version"].as_u64(), Some(3));
    assert_eq!(split_restart["status"].as_str(), Some("completed"));
    assert_eq!(split_restart["state"]["step"].as_u64(), Some(target_steps));
    for field in [
        "unwrapped_positions_bohr",
        "fractional_positions",
        "velocities_bohr_per_au",
        "forces_ha_bohr",
        "potential_energy_ha",
        "kinetic_energy_ha",
        "total_energy_ha",
        "thermostat_heat_ha",
        "conserved_quantity_ha",
        "thermostat_rng_state",
    ] {
        assert_eq!(
            split_restart["state"][field], full_restart["state"][field],
            "final nuclear/RNG state field `{field}` mismatch"
        );
    }
    let final_rng = split_restart["state"]["thermostat_rng_state"]
        .as_u64()
        .unwrap();
    assert_ne!(
        final_rng, stopped_rng,
        "thermostat_rng_state must advance across resumed steps ({stopped_step} -> {target_steps})"
    );

    let full_results: Value =
        serde_json::from_slice(&fs::read(full_dir.join("results.json")).unwrap()).unwrap();
    let split_results: Value =
        serde_json::from_slice(&fs::read(split_dir.join("results.json")).unwrap()).unwrap();
    assert_eq!(
        split_results, full_results,
        "results.json mismatch after untouched resume from step {stopped_step}"
    );

    println!(
        "Interior-stop untouched-resume PASS (NVT CSVR H2, warm_start=false, ecut=5.0 Ry, steps={target_steps}, genuine SIGKILL stop at step={stopped_step}, rng {stopped_rng} -> {final_rng}): trajectory.extxyz, 19-col md.csv, final nuclear/RNG restart.json, and results.json bit-exact"
    );

    let _ = fs::remove_dir_all(&root);
}

fn copy_md_outputs(src: &Path, dst: &Path) {
    let _ = fs::remove_dir_all(dst);
    fs::create_dir_all(dst).unwrap();
    for name in [
        "restart.json",
        "results.json",
        "md.csv",
        "trajectory.extxyz",
    ] {
        let from = src.join(name);
        if from.exists() {
            fs::copy(from, dst.join(name)).unwrap();
        }
    }
}

#[test]
fn nvt_csvr_checkpoint_rng_state_invariants_and_torn_tail_recovery() {
    // Lightweight local Stage B (#213) coverage (analytic evaluator, warm_start = false;
    // does NOT claim warm_start = true electronic-seed parity):
    //   1. NVT-CSVR / NVE checkpoint RNG & conserved-quantity schema invariants fail closed
    //      without mutating any stream or checkpoint file.
    //   2. NVT-CSVR torn-tail recovery (uncommitted step-6 bytes on both 19-col md.csv and
    //      thermostat-annotated trajectory.extxyz + missing results.json) preserves the exact
    //      persisted `thermostat_rng_state` and completes bit-identically to uninterrupted ref.
    //   3. Multi-stop NVT-CSVR resume chain (0 -> 3 -> 7 -> 12) advances `thermostat_rng_state`
    //      strictly at each leg and reproduces the continuous 0..=12 trajectory bit-for-bit.
    use std::io::Write as _;

    let root = std::env::temp_dir().join(format!(
        "baandi-md-nvt-rng-invariants-torn-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();

    let cell =
        Cell::from_user_rows_bohr([[14.0, 0.0, 0.0], [0.0, 14.0, 0.0], [0.0, 0.0, 14.0]]).unwrap();
    let atoms = [
        Atom::new("C", cell.cartesian_bohr_to_fractional([5.6, 7.0, 7.0])),
        Atom::new("O", cell.cartesian_bohr_to_fractional([8.2, 7.0, 7.0])),
    ];
    let elements = ["C", "O"];
    let nvt_cfg = BomdConfig {
        ensemble: Ensemble::NvtCsvr,
        dt_fs: 0.4,
        steps: 12,
        initial_velocities: InitialVelocityMode::MaxwellBoltzmann,
        temperature_k: Some(300.0),
        seed: Some(123),
        remove_com_momentum: true,
        thermostat_temperature_k: Some(300.0),
        thermostat_tau_fs: Some(10.0),
        thermostat_seed: Some(424242),
        warm_start: false,
        ..BomdConfig::default()
    };
    let nve_cfg = BomdConfig {
        ensemble: Ensemble::Nve,
        dt_fs: 0.4,
        steps: 12,
        initial_velocities: InitialVelocityMode::MaxwellBoltzmann,
        temperature_k: Some(300.0),
        seed: Some(123),
        remove_com_momentum: true,
        warm_start: false,
        ..BomdConfig::default()
    };
    let provenance = json!({"gate": "nvt-rng-invariants-and-torn-tail"});
    let id = "nvt-rng-invariants-id";

    // Continuous 0..=12 NVT reference.
    let ref_dir = root.join("ref");
    let mut ref_eval = AnharmonicDiatomicEvaluator::new(None);
    execute_with_evaluator(
        cell.clone(),
        &atoms,
        &elements,
        &[],
        &nvt_cfg,
        &mut ref_eval,
        &ref_dir,
        id,
        &provenance,
        false,
        None,
        MAX_RESTART_BYTES,
        true,
    )
    .unwrap();

    // Base NVT checkpoint at step 5.
    let step5_dir = root.join("step5_nvt");
    let mut s5_eval = AnharmonicDiatomicEvaluator::new(None);
    execute_with_evaluator(
        cell.clone(),
        &atoms,
        &elements,
        &[],
        &nvt_cfg,
        &mut s5_eval,
        &step5_dir,
        id,
        &provenance,
        false,
        Some(5),
        MAX_RESTART_BYTES,
        true,
    )
    .unwrap();
    let (_, _, step5_payload) = load_v3_restart(&step5_dir.join("restart.json"));
    let rng_step5 = step5_payload["state"]["thermostat_rng_state"]
        .as_u64()
        .expect("step-5 NVT checkpoint must persist thermostat_rng_state");

    // Base NVE checkpoint at step 5 (for cross-ensemble thermostatted-state rejection checks).
    let step5_nve_dir = root.join("step5_nve");
    let mut s5_nve_eval = AnharmonicDiatomicEvaluator::new(None);
    execute_with_evaluator(
        cell.clone(),
        &atoms,
        &elements,
        &[],
        &nve_cfg,
        &mut s5_nve_eval,
        &step5_nve_dir,
        id,
        &provenance,
        false,
        Some(5),
        MAX_RESTART_BYTES,
        true,
    )
    .unwrap();

    // --- 1. Fail-closed NVT/NVE RNG & conserved-quantity checkpoint invariant checks ---
    type PayloadMutator = fn(&mut Value);
    let invariant_cases: [(&str, bool, PayloadMutator, &str); 6] = [
        (
            "nvt_missing_rng_state",
            true,
            |p| p["state"]["thermostat_rng_state"] = Value::Null,
            "require persisted thermostat_rng_state",
        ),
        (
            "nvt_running_stats_heat_mismatch",
            true,
            |p| p["running_stats"]["thermostat_heat_ha"] = json!("3ff0000000000000"),
            "running_stats.thermostat_heat_ha does not match",
        ),
        (
            "nvt_running_stats_conserved_mismatch",
            true,
            |p| p["running_stats"]["final_conserved_quantity_ha"] = json!("3ff0000000000000"),
            "running_stats.final_conserved_quantity_ha does not match",
        ),
        (
            "nvt_conserved_identity_mismatch",
            true,
            |p| {
                p["state"]["conserved_quantity_ha"] = json!("3ff0000000000000");
                p["running_stats"]["initial_conserved_quantity_ha"] = json!("3ff0000000000000");
                p["running_stats"]["final_conserved_quantity_ha"] = json!("3ff0000000000000");
            },
            "conserved_quantity_ha is inconsistent",
        ),
        (
            "nve_with_thermostat_rng_state",
            false,
            |p| p["state"]["thermostat_rng_state"] = json!(99u64),
            "NVE settings cannot resume a thermostatted checkpoint",
        ),
        (
            "nve_with_nonzero_thermostat_heat",
            false,
            |p| {
                p["state"]["thermostat_heat_ha"] = json!("3f847ae147ae147b");
                p["running_stats"]["thermostat_heat_ha"] = json!("3f847ae147ae147b");
            },
            "NVE settings cannot resume a thermostatted checkpoint",
        ),
    ];

    for (name, use_nvt, mutate, needle) in invariant_cases {
        let dir = root.join(name);
        let (base_dir, cfg) = if use_nvt {
            (&step5_dir, &nvt_cfg)
        } else {
            (&step5_nve_dir, &nve_cfg)
        };
        copy_md_outputs(base_dir, &dir);
        let restart_path = dir.join("restart.json");
        let env: Value = serde_json::from_slice(&fs::read(&restart_path).unwrap()).unwrap();
        let mut payload: Value = serde_json::from_str(env["payload"].as_str().unwrap()).unwrap();
        mutate(&mut payload);
        let payload_str = serde_json::to_string(&payload).unwrap();
        fs::write(
            &restart_path,
            serde_json::to_vec(&json!({
                "sha256": dft_cli::run::sha256(payload_str.as_bytes()),
                "payload": payload_str,
            }))
            .unwrap(),
        )
        .unwrap();

        let before: Vec<(&str, Vec<u8>)> = [
            "restart.json",
            "results.json",
            "md.csv",
            "trajectory.extxyz",
        ]
        .iter()
        .map(|&f| (f, fs::read(dir.join(f)).unwrap()))
        .collect();

        let mut eval = AnharmonicDiatomicEvaluator::new(None);
        let err = execute_with_evaluator(
            cell.clone(),
            &atoms,
            &elements,
            &[],
            cfg,
            &mut eval,
            &dir,
            id,
            &provenance,
            true,
            None,
            MAX_RESTART_BYTES,
            true,
        )
        .expect_err(&format!("{name}: expected fail-closed rejection"));
        assert_eq!(err.code, 1, "{name}: expected exit code 1, got {err:?}");
        assert!(
            err.cause.contains(needle),
            "{name}: error {:?} did not contain {:?}",
            err.cause,
            needle
        );
        for (fname, expected) in before {
            assert_eq!(
                fs::read(dir.join(fname)).unwrap(),
                expected,
                "{name}: {fname} mutated on fail-closed error"
            );
        }
    }

    // --- 2. NVT-CSVR torn-tail recovery preserving exact persisted RNG state ---
    let torn_dir = root.join("nvt_torn_tail");
    copy_md_outputs(&step5_dir, &torn_dir);
    fs::OpenOptions::new()
        .append(true)
        .open(torn_dir.join("md.csv"))
        .unwrap()
        .write_all(b"6,2.40000000000000000e0,torn-nvt-row")
        .unwrap();
    fs::OpenOptions::new()
        .append(true)
        .open(torn_dir.join("trajectory.extxyz"))
        .unwrap()
        .write_all(b"2\nLattice=\"torn-nvt-xyz\" thermostat_heat=0.0")
        .unwrap();
    fs::remove_file(torn_dir.join("results.json")).unwrap();

    let mut torn_eval = AnharmonicDiatomicEvaluator::new(None);
    execute_with_evaluator(
        cell.clone(),
        &atoms,
        &elements,
        &[],
        &nvt_cfg,
        &mut torn_eval,
        &torn_dir,
        id,
        &provenance,
        true,
        None,
        MAX_RESTART_BYTES,
        true,
    )
    .unwrap();

    // --- 3. Multi-stop NVT-CSVR chain (0 -> 3 -> 7 -> 12) verifying strict RNG progression ---
    let chain_dir = root.join("nvt_chain");
    let mut leg_rngs = Vec::new();
    for (leg_idx, (resume, max_steps, expected_step)) in [
        (false, Some(3), 3u64),
        (true, Some(4), 7u64),
        (true, None, 12u64),
    ]
    .into_iter()
    .enumerate()
    {
        let mut leg_eval = AnharmonicDiatomicEvaluator::new(None);
        execute_with_evaluator(
            cell.clone(),
            &atoms,
            &elements,
            &[],
            &nvt_cfg,
            &mut leg_eval,
            &chain_dir,
            id,
            &provenance,
            resume,
            max_steps,
            MAX_RESTART_BYTES,
            true,
        )
        .unwrap_or_else(|e| panic!("NVT chain leg {leg_idx} failed: {e:?}"));
        let (_, _, leg_payload) = load_v3_restart(&chain_dir.join("restart.json"));
        assert_eq!(leg_payload["state"]["step"].as_u64(), Some(expected_step));
        let rng_now = leg_payload["state"]["thermostat_rng_state"]
            .as_u64()
            .unwrap();
        if let Some(&prev_rng) = leg_rngs.last() {
            assert_ne!(
                rng_now, prev_rng,
                "NVT chain leg {leg_idx}: thermostat_rng_state failed to advance"
            );
        }
        leg_rngs.push(rng_now);
    }

    let ref_restart = fs::read(ref_dir.join("restart.json")).unwrap();
    let ref_csv = fs::read(ref_dir.join("md.csv")).unwrap();
    let ref_xyz = fs::read(ref_dir.join("trajectory.extxyz")).unwrap();
    let ref_results: Value =
        serde_json::from_slice(&fs::read(ref_dir.join("results.json")).unwrap()).unwrap();
    let (_, _, ref_payload) = load_v3_restart(&ref_dir.join("restart.json"));
    let final_rng = ref_payload["state"]["thermostat_rng_state"]
        .as_u64()
        .unwrap();
    assert_ne!(final_rng, rng_step5);

    for (label, dir) in [
        ("nvt_torn_tail", &torn_dir),
        ("nvt_chain_0_3_7_12", &chain_dir),
    ] {
        assert_eq!(
            fs::read(dir.join("restart.json")).unwrap(),
            ref_restart,
            "{label}: restart.json mismatch"
        );
        assert_eq!(
            fs::read(dir.join("md.csv")).unwrap(),
            ref_csv,
            "{label}: md.csv mismatch"
        );
        assert_eq!(
            fs::read(dir.join("trajectory.extxyz")).unwrap(),
            ref_xyz,
            "{label}: trajectory.extxyz mismatch"
        );
        let res: Value =
            serde_json::from_slice(&fs::read(dir.join("results.json")).unwrap()).unwrap();
        assert_eq!(res, ref_results, "{label}: results.json mismatch");
    }

    println!(
        "NVT-CSVR RNG checkpoint & torn-tail PASS (warm_start=false): 6/6 fail-closed RNG/conserved invariants, torn-tail recovery (rng {rng_step5} -> {final_rng}), and 3-leg chain (0->3->7->12, rngs={leg_rngs:?}) bit-exact"
    );

    let _ = fs::remove_dir_all(&root);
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
fn cli_nvt_csvr_domain_separated_default_and_equal_seeds_and_split_resume() {
    // End-to-end #213 regression using the real `baandi md --no-progress` binary on H2
    // (warm_start = false; does not claim warm_start = true parity):
    //   1. Default omitted seeds (`seed` omitted, `thermostat_seed` omitted -> both 0):
    //      deterministic across repeated runs, domain-derived thermostat RNG state, and
    //      split/resume at step 2 restores persisted thermostat_rng_state without reseeding.
    //   2. Explicit identical seeds (`seed = 42`, `thermostat_seed = 42`):
    //      step-0 MB velocities match `(seed = 42, thermostat_seed = 99)` bit-for-bit while
    //      step-1 thermostat dynamics diverge, and split/resume at step 2 is 100% bit-exact.
    let root = std::env::temp_dir().join(format!(
        "baandi-md-nvt-domain-sep-cli-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();

    let upf =
        common::gaussian_with(1.0, 1.5, false, 401).replace("element=\"Xx\"", "element=\"H\"");
    fs::write(root.join("H.upf"), upf).unwrap();

    let cases = [
        (
            "default_omitted_seeds",
            concat!(
                "ensemble = \"nvt_csvr\"\n",
                "initial_velocities = \"maxwell_boltzmann\"\n",
                "temperature_k = 300.0\n",
                "remove_com_momentum = true\n",
                "thermostat_temperature_k = 300.0\n",
                "thermostat_tau_fs = 10.0\n",
            ),
            0u64,
        ),
        (
            "explicit_equal_seeds_42",
            concat!(
                "ensemble = \"nvt_csvr\"\n",
                "initial_velocities = \"maxwell_boltzmann\"\n",
                "temperature_k = 300.0\n",
                "seed = 42\n",
                "remove_com_momentum = true\n",
                "thermostat_temperature_k = 300.0\n",
                "thermostat_tau_fs = 10.0\n",
                "thermostat_seed = 42\n",
            ),
            42u64,
        ),
    ];

    for (label, extra, raw_seed) in cases {
        let full_toml = format!("{label}_full.toml");
        let step2_toml = format!("{label}_step2.toml");
        fs::write(root.join(&full_toml), build_h2_nvt_input(4, extra)).unwrap();
        fs::write(root.join(&step2_toml), build_h2_nvt_input(2, extra)).unwrap();

        let full_name = format!("{label}_full");
        let repeat_name = format!("{label}_repeat");
        let split_name = format!("{label}_split");

        let out_full = run_baandi_md_no_progress(&root, &full_toml, &full_name, false);
        assert!(
            out_full.status.success(),
            "{label} full failed:\n{}",
            String::from_utf8_lossy(&out_full.stderr)
        );
        let out_repeat = run_baandi_md_no_progress(&root, &full_toml, &repeat_name, false);
        assert!(
            out_repeat.status.success(),
            "{label} repeat failed:\n{}",
            String::from_utf8_lossy(&out_repeat.stderr)
        );

        let full_dir = root.join(&full_name);
        let repeat_dir = root.join(&repeat_name);
        for fname in [
            "restart.json",
            "results.json",
            "md.csv",
            "trajectory.extxyz",
        ] {
            assert_eq!(
                fs::read(full_dir.join(fname)).unwrap(),
                fs::read(repeat_dir.join(fname)).unwrap(),
                "{label}: repeated run {fname} not deterministic"
            );
        }

        // Split at step 2 and resume to step 4 (warm_start = false) without reseeding RNG.
        let out_s2 = run_baandi_md_no_progress(&root, &step2_toml, &split_name, false);
        assert!(
            out_s2.status.success(),
            "{label} step2 failed:\n{}",
            String::from_utf8_lossy(&out_s2.stderr)
        );
        let split_dir = root.join(&split_name);
        let (_, _, step2_payload) = load_v3_restart(&split_dir.join("restart.json"));
        let step2_rng = step2_payload["state"]["thermostat_rng_state"]
            .as_u64()
            .unwrap();
        assert_ne!(step2_rng, raw_seed);

        retarget_v3_checkpoint(
            &full_dir.join("restart.json"),
            &split_dir.join("restart.json"),
            2,
        );
        let out_res = run_baandi_md_no_progress(&root, &full_toml, &split_name, true);
        assert!(
            out_res.status.success(),
            "{label} resume failed:\n{}",
            String::from_utf8_lossy(&out_res.stderr)
        );

        for fname in [
            "restart.json",
            "results.json",
            "md.csv",
            "trajectory.extxyz",
        ] {
            assert_eq!(
                fs::read(split_dir.join(fname)).unwrap(),
                fs::read(full_dir.join(fname)).unwrap(),
                "{label}: split/resume {fname} mismatch (warm_start = false)"
            );
        }
        let (_, _, final_payload) = load_v3_restart(&split_dir.join("restart.json"));
        let final_rng = final_payload["state"]["thermostat_rng_state"]
            .as_u64()
            .unwrap();
        assert_ne!(final_rng, step2_rng);
    }

    // Decoupling check on CLI: seed = 42, thermostat_seed = 99 has identical step-0 CSV row
    // (MB init) to seed = 42, thermostat_seed = 42, and diverges on step 1.
    let alt_extra = concat!(
        "ensemble = \"nvt_csvr\"\n",
        "initial_velocities = \"maxwell_boltzmann\"\n",
        "temperature_k = 300.0\n",
        "seed = 42\n",
        "remove_com_momentum = true\n",
        "thermostat_temperature_k = 300.0\n",
        "thermostat_tau_fs = 10.0\n",
        "thermostat_seed = 99\n",
    );
    fs::write(root.join("alt_seed.toml"), build_h2_nvt_input(2, alt_extra)).unwrap();
    let out_alt = run_baandi_md_no_progress(&root, "alt_seed.toml", "alt_seed", false);
    assert!(
        out_alt.status.success(),
        "alt_seed failed:\n{}",
        String::from_utf8_lossy(&out_alt.stderr)
    );
    let eq_csv = fs::read_to_string(root.join("explicit_equal_seeds_42_full/md.csv")).unwrap();
    let alt_csv = fs::read_to_string(root.join("alt_seed/md.csv")).unwrap();
    let eq_lines: Vec<&str> = eq_csv.lines().collect();
    let alt_lines: Vec<&str> = alt_csv.lines().collect();
    assert_eq!(
        eq_lines[1], alt_lines[1],
        "step-0 MB initialization row must match when only thermostat_seed changes"
    );
    assert_ne!(
        eq_lines[2], alt_lines[2],
        "step-1 thermostat row must diverge when thermostat_seed changes"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn cli_nvt_csvr_weak_coupling_boundary_and_inherited_writer_lock_no_progress() {
    use std::io::Write as _;

    let root = std::env::temp_dir().join(format!(
        "baandi-md-nvt-weak-and-lock-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();

    let upf =
        common::gaussian_with(1.0, 1.5, false, 401).replace("element=\"Xx\"", "element=\"H\"");
    fs::write(root.join("H.upf"), upf).unwrap();

    // 1. Weak-coupling exp(-dt/(2*tau)) rounding boundary via real CLI:
    //    - dt_fs = 0.25, thermostat_tau_fs = 1e16 => exp(-0.125/1e16) == 1.0 in f64 => fail closed (exit 1)
    //      BEFORE step 0 or stream creation.
    let bad_extra = concat!(
        "ensemble = \"nvt_csvr\"\n",
        "initial_velocities = \"maxwell_boltzmann\"\n",
        "temperature_k = 300.0\n",
        "seed = 7\n",
        "remove_com_momentum = true\n",
        "thermostat_temperature_k = 300.0\n",
        "thermostat_tau_fs = 1e16\n",
        "thermostat_seed = 7\n",
    );
    fs::write(root.join("weak_bad.toml"), build_h2_nvt_input(2, bad_extra)).unwrap();
    let out_bad = run_baandi_md_no_progress(&root, "weak_bad.toml", "weak_bad_out", false);
    assert!(!out_bad.status.success());
    assert_eq!(out_bad.status.code(), Some(1));
    let stderr_bad = String::from_utf8_lossy(&out_bad.stderr);
    assert!(
        stderr_bad.contains("rounds to 1.0"),
        "expected weak-coupling rounding diagnostic, got:\n{stderr_bad}"
    );
    assert!(!root.join("weak_bad_out/restart.json").exists());
    assert!(!root.join("weak_bad_out/md.csv").exists());

    //    - dt_fs = 0.25, thermostat_tau_fs = 1e15 => exp(-0.125/1e15) < 1.0 in f64 => succeeds cleanly.
    let ok_extra = bad_extra.replace("thermostat_tau_fs = 1e16", "thermostat_tau_fs = 1e15");
    fs::write(root.join("weak_ok.toml"), build_h2_nvt_input(2, &ok_extra)).unwrap();
    let out_ok = run_baandi_md_no_progress(&root, "weak_ok.toml", "weak_ok_out", false);
    assert!(
        out_ok.status.success(),
        "weak_ok failed:\n{}",
        String::from_utf8_lossy(&out_ok.stderr)
    );
    let (_, _, ok_payload) = load_v3_restart(&root.join("weak_ok_out/restart.json"));
    assert_eq!(ok_payload["state"]["step"].as_u64(), Some(2));
    assert_eq!(ok_payload["status"].as_str(), Some("completed"));

    // 2. Verify inherited #212 per-directory writer lock on NVT-CSVR (`--no-progress`):
    //    Append a torn tail to established 19-col `md.csv`, hold `.baandi-md.lock` from this
    //    process, and prove competing fresh & --resume `--no-progress` contenders (including a
    //    Unix symlink alias) fail with exit 5 without mutating v3 `restart.json`, `thermostat_rng_state`,
    //    `results.json`, 19-col `md.csv` (torn tail intact), or `trajectory.extxyz`.
    let est_dir = root.join("weak_ok_out");
    {
        let mut csv = fs::OpenOptions::new()
            .append(true)
            .open(est_dir.join("md.csv"))
            .unwrap();
        csv.write_all(b"3,uncommitted-nvt-torn-tail-must-stay-untouched")
            .unwrap();
        csv.sync_all().unwrap();
    }
    let before_hashes: Vec<(&str, String)> = [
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
        let alias = root.join("weak_ok_alias");
        std::os::unix::fs::symlink(&est_dir, &alias).unwrap();
        alias
    };

    let lock_holder = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(est_dir.join(MD_LOCK_FILE))
        .unwrap();
    lock_holder.try_lock().unwrap();

    let mut cases: Vec<(&str, &str, bool)> = vec![
        ("nvt_fresh_no_progress", "weak_ok_out", false),
        ("nvt_resume_no_progress", "weak_ok_out", true),
    ];
    #[cfg(unix)]
    {
        let _ = &est_alias;
        cases.push(("nvt_alias_resume_no_progress", "weak_ok_alias", true));
    }
    for (label, out_name, resume) in cases {
        let out = run_baandi_md_no_progress(&root, "weak_ok.toml", out_name, resume);
        assert!(!out.status.success(), "{label}: expected lock rejection");
        assert_eq!(out.status.code(), Some(5), "{label}: expected exit code 5");
        assert!(
            String::from_utf8_lossy(&out.stderr)
                .contains("already locked by another active writer"),
            "{label}: unexpected stderr:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        for (fname, expected_sha) in &before_hashes {
            let actual = dft_cli::run::sha256(&fs::read(est_dir.join(fname)).unwrap());
            assert_eq!(
                &actual, expected_sha,
                "{label}: {fname} mutated while locked"
            );
        }
    }
    drop(lock_holder);

    // After releasing the lock (leaving `.baandi-md.lock` on disk), `--resume --no-progress`
    // acquires the lock cleanly and recovers the torn tail without stale-lock error.
    let out_after = run_baandi_md_no_progress(&root, "weak_ok.toml", "weak_ok_out", true);
    assert!(
        out_after.status.success(),
        "NVT --resume --no-progress failed after lock release:\n{}",
        String::from_utf8_lossy(&out_after.stderr)
    );
    let cleaned_csv = fs::read_to_string(est_dir.join("md.csv")).unwrap();
    assert!(!cleaned_csv.contains("uncommitted-nvt-torn-tail"));
    assert_eq!(cleaned_csv.lines().count(), 4); // header + steps 0..=2

    let _ = fs::remove_dir_all(&root);
}
