//! Stage A verification gates for bounded `O(N_atoms)` `v2` MD checkpointing and
//! crash-safe append-only `md.csv` / `trajectory.extxyz` streaming.
//!
//! Gates covered:
//! 1. 10,000-step 32-atom harmonic lattice gate (with optional `BAANDI_TEST_MD_STEPS`
//!    env override for `1_000` vs `10_000` peak RSS measurement via `/usr/bin/time -l`):
//!    - Flat `restart.json` (`< 32 KiB`, `max - min <= 64 B`) and `results.json` (`< 32 KiB`).
//!    - Streaming `O(1)`-RAM verification of ALL `steps + 1` rows of `md.csv` and ALL
//!      `steps + 1` frames of `trajectory.extxyz` (exact monotonic `0..=steps`, zero
//!      duplicates, zero missing frames).
//!    - Exact `< 1e-13` relative agreement between CSV-recomputed `MdSummary` and
//!      `results.json["md"]["summary"]`.
//! 2. Forced-stop (`max_steps_this_run` and mid-run evaluator SCF failure) + resume
//!    bit-identical continuity (`sync_every_step = true`).
//! 3. Torn-append crash recovery matrix (partial & complete trailing bytes in `md.csv`
//!    only, `trajectory.extxyz` only, and both; `sync_every_step = true`).
//! 4. Fail-closed corruption, truncation, missing-file, checksum/payload/identity
//!    mismatch, oversize rollback, and legacy `v1` rejection matrix preserving all
//!    existing stream files without mutation.

use dft_cli::md::{
    BomdConfig, InitialVelocityMode, MAX_RESTART_BYTES, MD_CLI_RESTART_VERSION,
    execute_with_evaluator, format_md_csv_header,
};
use dft_engine::{
    ionic::{ForceEvaluator, IonicEvaluation},
    model::ScfError,
    refscf::delivered::IonicSeed,
};
use dft_geometry::{Atom, Cell};
use serde_json::{Value, json};
use std::{
    fs::{self, File, OpenOptions},
    io::{BufRead as _, BufReader, Write as _},
    path::{Path, PathBuf},
    time::Instant,
};

struct HarmonicLatticeEvaluator {
    eq_frac: Vec<[f64; 3]>,
    k_ha_bohr2: f64,
    fail_on_call: Option<usize>,
    calls: usize,
    observe_dir: Option<PathBuf>,
    min_restart_bytes: u64,
    max_restart_bytes: u64,
    min_results_bytes: u64,
    max_results_bytes: u64,
    observed_samples: usize,
}

impl HarmonicLatticeEvaluator {
    fn new(eq_frac: Vec<[f64; 3]>, k_ha_bohr2: f64) -> Self {
        Self {
            eq_frac,
            k_ha_bohr2,
            fail_on_call: None,
            calls: 0,
            observe_dir: None,
            min_restart_bytes: u64::MAX,
            max_restart_bytes: 0,
            min_results_bytes: u64::MAX,
            max_results_bytes: 0,
            observed_samples: 0,
        }
    }

    fn with_fail_on_call(mut self, call_index: usize) -> Self {
        self.fail_on_call = Some(call_index);
        self
    }

    fn with_size_observer(mut self, out_dir: PathBuf) -> Self {
        self.observe_dir = Some(out_dir);
        self
    }

    fn observe_sizes(&mut self) {
        let Some(dir) = self.observe_dir.as_ref() else {
            return;
        };
        if let (Ok(rm), Ok(resm)) = (
            fs::metadata(dir.join("restart.json")),
            fs::metadata(dir.join("results.json")),
        ) {
            let rlen = rm.len();
            let reslen = resm.len();
            self.min_restart_bytes = self.min_restart_bytes.min(rlen);
            self.max_restart_bytes = self.max_restart_bytes.max(rlen);
            self.min_results_bytes = self.min_results_bytes.min(reslen);
            self.max_results_bytes = self.max_results_bytes.max(reslen);
            self.observed_samples += 1;
        }
    }
}

impl ForceEvaluator for HarmonicLatticeEvaluator {
    fn evaluate(
        &mut self,
        cell: &Cell,
        atoms: &[Atom],
        _seed: Option<&IonicSeed>,
    ) -> Result<IonicEvaluation, ScfError> {
        self.observe_sizes();
        let call_idx = self.calls;
        self.calls += 1;
        if self.fail_on_call == Some(call_idx) {
            return Err(ScfError::NotConverged {
                history: Vec::new(),
            });
        }
        let mut energy = 0.0;
        let mut forces = Vec::with_capacity(atoms.len());
        for (atom, eq) in atoms.iter().zip(self.eq_frac.iter()) {
            let mut df = [
                atom.fractional_position[0] - eq[0],
                atom.fractional_position[1] - eq[1],
                atom.fractional_position[2] - eq[2],
            ];
            for c in &mut df {
                *c -= c.round();
            }
            let dr = cell.fractional_to_cartesian_bohr(df);
            energy += 0.5 * self.k_ha_bohr2 * (dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]);
            forces.push([
                -self.k_ha_bohr2 * dr[0],
                -self.k_ha_bohr2 * dr[1],
                -self.k_ha_bohr2 * dr[2],
            ]);
        }
        Ok(IonicEvaluation {
            potential_energy_ha: energy,
            forces_ha_bohr: forces,
            scf_iterations: 4,
            verified: true,
            verification_coulomb_error_ha: Some(1.0e-13),
            density_residual: 0.0,
            seed: None,
        })
    }
}

fn build_32_atom_lattice() -> (Cell, Vec<Atom>, Vec<[f64; 3]>, Vec<&'static str>) {
    let cell =
        Cell::from_user_rows_bohr([[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]]).unwrap();
    // 4x4x2 = 32 equilibrium sites in [0, 1)^3 with small deterministic initial displacements.
    let mut eq_frac = Vec::with_capacity(32);
    let mut atoms = Vec::with_capacity(32);
    let mut idx = 0usize;
    for ix in 0..4 {
        for iy in 0..4 {
            for iz in 0..2 {
                let eq = [
                    (ix as f64 + 0.5) / 4.0,
                    (iy as f64 + 0.5) / 4.0,
                    (iz as f64 + 0.5) / 2.0,
                ];
                let sign = if idx.is_multiple_of(2) { 1.0 } else { -1.0 };
                let disp = [
                    sign * 0.003 * ((idx % 3) as f64 + 1.0),
                    -sign * 0.002 * ((idx % 5) as f64 + 1.0),
                    sign * 0.0015 * ((idx % 4) as f64 + 1.0),
                ];
                eq_frac.push(eq);
                atoms.push(Atom::new(
                    "Si",
                    [eq[0] + disp[0], eq[1] + disp[1], eq[2] + disp[2]],
                ));
                idx += 1;
            }
        }
    }
    let elements = vec!["Si"; 32];
    (cell, atoms, eq_frac, elements)
}

fn build_4_atom_fixture() -> (
    Cell,
    Vec<Atom>,
    Vec<[f64; 3]>,
    Vec<&'static str>,
    BomdConfig,
) {
    let cell =
        Cell::from_user_rows_bohr([[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]]).unwrap();
    let eq_frac = vec![
        [0.25, 0.25, 0.25],
        [0.75, 0.25, 0.25],
        [0.25, 0.75, 0.75],
        [0.75, 0.75, 0.75],
    ];
    let atoms = vec![
        Atom::new("Si", [0.26, 0.24, 0.255]),
        Atom::new("Si", [0.74, 0.26, 0.245]),
        Atom::new("Si", [0.255, 0.74, 0.76]),
        Atom::new("Si", [0.745, 0.76, 0.74]),
    ];
    let elements = vec!["Si"; 4];
    let cfg = BomdConfig {
        dt_fs: 0.5,
        steps: 10,
        initial_velocities: InitialVelocityMode::MaxwellBoltzmann,
        temperature_k: Some(300.0),
        seed: Some(42),
        remove_com_momentum: true,
        warm_start: false,
        ..BomdConfig::default()
    };
    (cell, atoms, eq_frac, elements, cfg)
}

fn verify_stream_monotonic_and_summary(
    dir: &Path,
    expected_steps: usize,
    expected_atoms: usize,
    expected_element: &str,
) {
    let expected_frames = expected_steps + 1;

    // 1. Streaming O(1)-RAM parse of md.csv + exact summary recomputation.
    let csv_file = File::open(dir.join("md.csv")).unwrap();
    let mut csv_reader = BufReader::with_capacity(64 * 1024, csv_file);
    let mut line = String::with_capacity(512);
    line.clear();
    let n = csv_reader.read_line(&mut line).unwrap();
    assert!(n > 0, "empty md.csv");
    assert_eq!(line, format_md_csv_header(), "md.csv header mismatch");

    let mut count = 0usize;
    let mut e0 = 0.0_f64;
    let mut e_last = 0.0_f64;
    let mut max_abs_drift = 0.0_f64;
    let mut sum_sq_drift = 0.0_f64;
    let mut sum_temp = 0.0_f64;
    let mut max_pcom = 0.0_f64;

    loop {
        line.clear();
        let bytes = csv_reader.read_line(&mut line).unwrap();
        if bytes == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        let mut cols = trimmed.split(',');
        let step: usize = cols.next().unwrap().parse().unwrap();
        assert_eq!(
            step, count,
            "md.csv non-monotonic/duplicate/missing step (got {step}, expected {count})"
        );
        let _time_fs = cols.next().unwrap();
        let _time_au = cols.next().unwrap();
        let _epot_ha = cols.next().unwrap();
        let _ekin_ha = cols.next().unwrap();
        let etot_ha: f64 = cols.next().unwrap().parse().unwrap();
        let _edrift_ha = cols.next().unwrap();
        let _epot_ev = cols.next().unwrap();
        let _ekin_ev = cols.next().unwrap();
        let _etot_ev = cols.next().unwrap();
        let temp_k: f64 = cols.next().unwrap().parse().unwrap();
        let _px = cols.next().unwrap();
        let _py = cols.next().unwrap();
        let _pz = cols.next().unwrap();
        let p_norm: f64 = cols.next().unwrap().parse().unwrap();
        let _scf_iters = cols.next().unwrap();
        let _verified = cols.next().unwrap();
        let thermostat_heat_ha: f64 = cols.next().unwrap().parse().unwrap();
        let conserved_quantity_ha: f64 = cols.next().unwrap().parse().unwrap();
        assert!(cols.next().is_none(), "unexpected extra column in md.csv");
        assert_eq!(thermostat_heat_ha, 0.0, "NVE thermostat_heat_ha must be 0");
        assert!(
            (conserved_quantity_ha - etot_ha).abs() <= 1.0e-15,
            "NVE conserved_quantity_ha must match total_energy_ha"
        );

        if count == 0 {
            e0 = etot_ha;
        }
        e_last = etot_ha;
        let drift = etot_ha - e0;
        max_abs_drift = max_abs_drift.max(drift.abs());
        sum_sq_drift += drift * drift;
        sum_temp += temp_k;
        max_pcom = max_pcom.max(p_norm);
        count += 1;
    }
    assert_eq!(
        count, expected_frames,
        "md.csv frame count mismatch: got {count}, expected {expected_frames}"
    );

    let rms_drift = (sum_sq_drift / (count as f64)).sqrt();
    let mean_temp = sum_temp / (count as f64);

    // Compare recomputed summary against results.json["md"]["summary"] (< 1e-13 rel).
    let results: Value =
        serde_json::from_slice(&fs::read(dir.join("results.json")).unwrap()).unwrap();
    assert_eq!(results["schema_version"].as_u64(), Some(2));
    assert!(results["md"].get("frames").is_none());
    assert_eq!(
        results["md"]["steps_completed"].as_u64(),
        Some(expected_steps as u64)
    );
    assert_eq!(
        results["md"]["frames_completed"].as_u64(),
        Some(expected_frames as u64)
    );
    assert_eq!(
        results["md"]["latest_frame"]["step"].as_u64(),
        Some(expected_steps as u64)
    );

    let summary = &results["md"]["summary"];
    let assert_rel = |name: &str, recomputed: f64, reported: f64| {
        let denom = recomputed.abs().max(reported.abs()).max(1.0e-30);
        let rel = (recomputed - reported).abs() / denom;
        assert!(
            rel < 1.0e-13 || (recomputed - reported).abs() < 1.0e-15,
            "summary.{name} mismatch: recomputed={recomputed:.17e}, reported={reported:.17e}, rel={rel:.3e}"
        );
    };
    assert_rel(
        "initial_total_energy_ha",
        e0,
        summary["initial_total_energy_ha"].as_f64().unwrap(),
    );
    assert_rel(
        "final_total_energy_ha",
        e_last,
        summary["final_total_energy_ha"].as_f64().unwrap(),
    );
    assert_rel(
        "max_abs_energy_drift_ha",
        max_abs_drift,
        summary["max_abs_energy_drift_ha"].as_f64().unwrap(),
    );
    assert_rel(
        "rms_energy_drift_ha",
        rms_drift,
        summary["rms_energy_drift_ha"].as_f64().unwrap(),
    );
    assert_rel(
        "mean_temperature_k",
        mean_temp,
        summary["mean_temperature_k"].as_f64().unwrap(),
    );
    assert_rel(
        "max_com_momentum_norm_au",
        max_pcom,
        summary["max_com_momentum_norm_au"].as_f64().unwrap(),
    );

    // 2. Streaming O(1)-RAM parse of trajectory.extxyz.
    let xyz_file = File::open(dir.join("trajectory.extxyz")).unwrap();
    let mut xyz_reader = BufReader::with_capacity(64 * 1024, xyz_file);
    let mut xyz_frames = 0usize;
    let atom_prefix = format!("{expected_element} ");
    let expected_natoms_str = expected_atoms.to_string();

    loop {
        line.clear();
        let bytes = xyz_reader.read_line(&mut line).unwrap();
        if bytes == 0 {
            break;
        }
        assert_eq!(
            line.trim(),
            expected_natoms_str,
            "extxyz frame {xyz_frames}: wrong atom count line: {line:?}"
        );

        line.clear();
        let cbytes = xyz_reader.read_line(&mut line).unwrap();
        assert!(cbytes > 0, "extxyz truncated at comment line {xyz_frames}");
        let step_needle = format!(" step={xyz_frames} ");
        assert!(
            line.contains(&step_needle),
            "extxyz frame {xyz_frames}: missing '{step_needle}' in {line:?}"
        );

        for a in 0..expected_atoms {
            line.clear();
            let abytes = xyz_reader.read_line(&mut line).unwrap();
            assert!(
                abytes > 0,
                "extxyz truncated at frame {xyz_frames} atom {a}"
            );
            assert!(
                line.starts_with(&atom_prefix),
                "extxyz frame {xyz_frames} atom {a}: unexpected line {line:?}"
            );
        }
        xyz_frames += 1;
    }
    assert_eq!(
        xyz_frames, expected_frames,
        "trajectory.extxyz frame count mismatch: got {xyz_frames}, expected {expected_frames}"
    );
}

fn copy_dir_files(src: &Path, dst: &Path) {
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

fn append_bytes(path: &Path, bytes: &[u8]) {
    let mut f = OpenOptions::new().append(true).open(path).unwrap();
    f.write_all(bytes).unwrap();
    f.sync_all().unwrap();
}

#[test]
fn bounded_checkpoint_32_atom_10k_step_harmonic_lattice_gate() {
    let steps: usize = std::env::var("BAANDI_TEST_MD_STEPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(10_000);

    let root = std::env::temp_dir().join(format!(
        "baandi-md-streaming-32atom-{}-{}",
        steps,
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();

    let (cell, atoms, eq_frac, elements) = build_32_atom_lattice();
    let cfg = BomdConfig {
        dt_fs: 0.5,
        steps,
        initial_velocities: InitialVelocityMode::MaxwellBoltzmann,
        temperature_k: Some(300.0),
        seed: Some(2026),
        remove_com_momentum: true,
        warm_start: false,
        ..BomdConfig::default()
    };
    let provenance = json!({"gate": "stage-a-32atom-10k"});
    let mut eval = HarmonicLatticeEvaluator::new(eq_frac, 0.05).with_size_observer(root.clone());

    let t0 = Instant::now();
    execute_with_evaluator(
        cell,
        &atoms,
        &elements,
        &[],
        &cfg,
        &mut eval,
        &root,
        "stage-a-32atom-identity",
        &provenance,
        false,
        None,
        MAX_RESTART_BYTES,
        false,
    )
    .unwrap();
    eval.observe_sizes();
    let elapsed = t0.elapsed();

    // Assert bounded O(N_atoms) restart.json & results.json sizes across the entire run.
    assert!(
        eval.observed_samples >= steps,
        "expected >= {steps} size samples, got {}",
        eval.observed_samples
    );
    assert!(
        eval.max_restart_bytes < 32 * 1024,
        "restart.json exceeded 32 KiB: max={} B",
        eval.max_restart_bytes
    );
    assert!(
        eval.max_restart_bytes - eval.min_restart_bytes <= 64,
        "restart.json size drifted by {} B (> 64 B): min={}, max={}",
        eval.max_restart_bytes - eval.min_restart_bytes,
        eval.min_restart_bytes,
        eval.max_restart_bytes
    );
    assert!(
        eval.max_results_bytes < 32 * 1024,
        "results.json exceeded 32 KiB: max={} B",
        eval.max_results_bytes
    );

    // Check restart.json v2 schema has no frames array.
    let env: Value = serde_json::from_slice(&fs::read(root.join("restart.json")).unwrap()).unwrap();
    let payload: Value = serde_json::from_str(env["payload"].as_str().unwrap()).unwrap();
    assert_eq!(
        payload["version"].as_u64(),
        Some(MD_CLI_RESTART_VERSION as u64)
    );
    assert!(payload.get("frames").is_none());
    assert_eq!(
        payload["frames_completed"].as_u64(),
        Some((steps + 1) as u64)
    );
    assert_eq!(payload["status"].as_str(), Some("completed"));

    // Verify ALL (steps + 1) rows of md.csv, ALL frames of trajectory.extxyz, and summary agreement.
    verify_stream_monotonic_and_summary(&root, steps, 32, "Si");

    let csv_bytes = fs::metadata(root.join("md.csv")).unwrap().len();
    let xyz_bytes = fs::metadata(root.join("trajectory.extxyz")).unwrap().len();
    println!(
        "Stage A 32-atom gate ({steps} steps, {} frames): elapsed={:.2}s, restart={}..{} B (delta={} B), results={}..{} B, md.csv={} B, trajectory.extxyz={} B",
        steps + 1,
        elapsed.as_secs_f64(),
        eval.min_restart_bytes,
        eval.max_restart_bytes,
        eval.max_restart_bytes - eval.min_restart_bytes,
        eval.min_results_bytes,
        eval.max_results_bytes,
        csv_bytes,
        xyz_bytes,
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn forced_stop_evaluator_failure_and_max_steps_resume_bit_identical() {
    let root = std::env::temp_dir().join(format!("baandi-md-forced-stop-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();

    let (cell, atoms, eq_frac, elements, cfg) = build_4_atom_fixture();
    let provenance = json!({"gate": "forced-stop"});
    let id = "forced-stop-id";

    // Uninterrupted reference 0..=10 (sync_every_step = true).
    let ref_dir = root.join("ref");
    let mut ref_eval = HarmonicLatticeEvaluator::new(eq_frac.clone(), 0.05);
    execute_with_evaluator(
        cell.clone(),
        &atoms,
        &elements,
        &[],
        &cfg,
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
    verify_stream_monotonic_and_summary(&ref_dir, 10, 4, "Si");

    // Case A: forced stop via max_steps_this_run = Some(5), then resume to 10.
    let stop_dir = root.join("stop_max_steps");
    let mut eval_a1 = HarmonicLatticeEvaluator::new(eq_frac.clone(), 0.05);
    execute_with_evaluator(
        cell.clone(),
        &atoms,
        &elements,
        &[],
        &cfg,
        &mut eval_a1,
        &stop_dir,
        id,
        &provenance,
        false,
        Some(5),
        MAX_RESTART_BYTES,
        true,
    )
    .unwrap();
    verify_stream_monotonic_and_summary(&stop_dir, 5, 4, "Si");

    let mut eval_a2 = HarmonicLatticeEvaluator::new(eq_frac.clone(), 0.05);
    execute_with_evaluator(
        cell.clone(),
        &atoms,
        &elements,
        &[],
        &cfg,
        &mut eval_a2,
        &stop_dir,
        id,
        &provenance,
        true,
        None,
        MAX_RESTART_BYTES,
        true,
    )
    .unwrap();
    verify_stream_monotonic_and_summary(&stop_dir, 10, 4, "Si");

    // Case B: evaluator fails on step 5 (call 5 = step 5 after initial call 0 + steps 1..=4),
    // leaving step 4 intact with status = "failed" and zero corrupted stream bytes; then resume to 10.
    let fail_dir = root.join("stop_eval_fail");
    let mut eval_b1 = HarmonicLatticeEvaluator::new(eq_frac.clone(), 0.05).with_fail_on_call(5);
    let err = execute_with_evaluator(
        cell.clone(),
        &atoms,
        &elements,
        &[],
        &cfg,
        &mut eval_b1,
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
    let fail_results: Value =
        serde_json::from_slice(&fs::read(fail_dir.join("results.json")).unwrap()).unwrap();
    assert_eq!(fail_results["md"]["status"].as_str(), Some("failed"));
    assert_eq!(fail_results["md"]["steps_completed"].as_u64(), Some(4));
    verify_stream_monotonic_and_summary(&fail_dir, 4, 4, "Si");

    let mut eval_b2 = HarmonicLatticeEvaluator::new(eq_frac, 0.05);
    execute_with_evaluator(
        cell,
        &atoms,
        &elements,
        &[],
        &cfg,
        &mut eval_b2,
        &fail_dir,
        id,
        &provenance,
        true,
        None,
        MAX_RESTART_BYTES,
        true,
    )
    .unwrap();
    verify_stream_monotonic_and_summary(&fail_dir, 10, 4, "Si");

    // Both resumed runs must be bit-identical to uninterrupted reference!
    let ref_csv = fs::read(ref_dir.join("md.csv")).unwrap();
    let ref_xyz = fs::read(ref_dir.join("trajectory.extxyz")).unwrap();
    let ref_restart = fs::read(ref_dir.join("restart.json")).unwrap();
    let ref_results: Value =
        serde_json::from_slice(&fs::read(ref_dir.join("results.json")).unwrap()).unwrap();

    for (label, dir) in [("max_steps", &stop_dir), ("eval_fail", &fail_dir)] {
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
        assert_eq!(
            fs::read(dir.join("restart.json")).unwrap(),
            ref_restart,
            "{label}: restart.json mismatch"
        );
        let res: Value =
            serde_json::from_slice(&fs::read(dir.join("results.json")).unwrap()).unwrap();
        assert_eq!(
            res["md"]["summary"], ref_results["md"]["summary"],
            "{label}: results.json summary mismatch"
        );
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn torn_append_recovery_matrix_bit_identical() {
    let root = std::env::temp_dir().join(format!("baandi-md-torn-append-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();

    let (cell, atoms, eq_frac, elements, cfg) = build_4_atom_fixture();
    let provenance = json!({"gate": "torn-append"});
    let id = "torn-append-id";

    // Reference uninterrupted 0..=10.
    let ref_dir = root.join("ref");
    let mut ref_eval = HarmonicLatticeEvaluator::new(eq_frac.clone(), 0.05);
    execute_with_evaluator(
        cell.clone(),
        &atoms,
        &elements,
        &[],
        &cfg,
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

    // Base clean checkpoint at step 5.
    let step5_dir = root.join("step5");
    let mut step5_eval = HarmonicLatticeEvaluator::new(eq_frac.clone(), 0.05);
    execute_with_evaluator(
        cell.clone(),
        &atoms,
        &elements,
        &[],
        &cfg,
        &mut step5_eval,
        &step5_dir,
        id,
        &provenance,
        false,
        Some(5),
        MAX_RESTART_BYTES,
        true,
    )
    .unwrap();

    let ref_csv = fs::read(ref_dir.join("md.csv")).unwrap();
    let ref_xyz = fs::read(ref_dir.join("trajectory.extxyz")).unwrap();
    let ref_restart = fs::read(ref_dir.join("restart.json")).unwrap();
    let ref_results: Value =
        serde_json::from_slice(&fs::read(ref_dir.join("results.json")).unwrap()).unwrap();

    // Extract genuine uncommitted step-6 bytes from reference streams to simulate a crash
    // right between Phase 1 (stream append) and Phase 2 (restart.json atomic rename).
    let step5_csv_len = fs::metadata(step5_dir.join("md.csv")).unwrap().len() as usize;
    let step5_xyz_len = fs::metadata(step5_dir.join("trajectory.extxyz"))
        .unwrap()
        .len() as usize;
    let ref_csv_str = String::from_utf8(ref_csv.clone()).unwrap();
    let step6_csv_row = format!("{}\n", ref_csv_str.lines().nth(7).unwrap());
    let step6_xyz_slice = &ref_xyz[step5_xyz_len..(step5_xyz_len + 600).min(ref_xyz.len())];
    assert!(ref_csv.len() > step5_csv_len);

    let scenarios: Vec<(&str, &[u8], &[u8])> = vec![
        ("torn_csv_partial", b"6,3.00000000000000000e0,1.240", b""),
        ("torn_csv_complete", step6_csv_row.as_bytes(), b""),
        ("torn_xyz_partial", b"", b"4\nLattice=\"partial-crash"),
        ("torn_xyz_complete", b"", step6_xyz_slice),
        (
            "torn_both",
            step6_csv_row.as_bytes(),
            b"4\nLattice=\"both-streams-torn\"\nSi 0 0 0 0 0 0 0 0 0\n",
        ),
    ];

    for (name, extra_csv, extra_xyz) in scenarios {
        let case_dir = root.join(name);
        copy_dir_files(&step5_dir, &case_dir);
        if !extra_csv.is_empty() {
            append_bytes(&case_dir.join("md.csv"), extra_csv);
        }
        if !extra_xyz.is_empty() {
            append_bytes(&case_dir.join("trajectory.extxyz"), extra_xyz);
        }

        let mut eval = HarmonicLatticeEvaluator::new(eq_frac.clone(), 0.05);
        execute_with_evaluator(
            cell.clone(),
            &atoms,
            &elements,
            &[],
            &cfg,
            &mut eval,
            &case_dir,
            id,
            &provenance,
            true,
            None,
            MAX_RESTART_BYTES,
            true,
        )
        .unwrap_or_else(|e| panic!("{name}: resume failed: {e:?}"));

        verify_stream_monotonic_and_summary(&case_dir, 10, 4, "Si");
        assert_eq!(
            fs::read(case_dir.join("md.csv")).unwrap(),
            ref_csv,
            "{name}: md.csv must be bit-identical after torn-append recovery"
        );
        assert_eq!(
            fs::read(case_dir.join("trajectory.extxyz")).unwrap(),
            ref_xyz,
            "{name}: trajectory.extxyz must be bit-identical after torn-append recovery"
        );
        assert_eq!(
            fs::read(case_dir.join("restart.json")).unwrap(),
            ref_restart,
            "{name}: restart.json must be bit-identical after torn-append recovery"
        );
        let res: Value =
            serde_json::from_slice(&fs::read(case_dir.join("results.json")).unwrap()).unwrap();
        assert_eq!(
            res["md"]["summary"], ref_results["md"]["summary"],
            "{name}: results.json summary mismatch"
        );
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn corruption_and_fail_closed_matrix_preserves_existing_streams() {
    let root = std::env::temp_dir().join(format!(
        "baandi-md-corruption-matrix-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();

    let (cell, atoms, eq_frac, elements, cfg) = build_4_atom_fixture();
    let provenance = json!({"gate": "corruption-matrix"});
    let id = "corruption-id";

    // Clean step-5 base directory.
    let step5_dir = root.join("step5");
    let mut step5_eval = HarmonicLatticeEvaluator::new(eq_frac.clone(), 0.05);
    execute_with_evaluator(
        cell.clone(),
        &atoms,
        &elements,
        &[],
        &cfg,
        &mut step5_eval,
        &step5_dir,
        id,
        &provenance,
        false,
        Some(5),
        MAX_RESTART_BYTES,
        true,
    )
    .unwrap();

    // Measure exact step-6 restart.json size for the oversize test (use steps = 6 so
    // status transitions "running" -> "completed", guaranteeing step6_len > step5_len).
    let mut cfg_step6 = cfg.clone();
    cfg_step6.steps = 6;
    let probe_dir = root.join("probe_step6");
    copy_dir_files(&step5_dir, &probe_dir);
    let mut probe_eval = HarmonicLatticeEvaluator::new(eq_frac.clone(), 0.05);
    execute_with_evaluator(
        cell.clone(),
        &atoms,
        &elements,
        &[],
        &cfg_step6,
        &mut probe_eval,
        &probe_dir,
        id,
        &provenance,
        true,
        None,
        MAX_RESTART_BYTES,
        true,
    )
    .unwrap();
    let step6_restart_len = fs::metadata(probe_dir.join("restart.json")).unwrap().len();

    let run_fail_closed = |name: &str,
                           case_cfg: &BomdConfig,
                           case_id: &str,
                           max_bytes: u64,
                           mutate: &dyn Fn(&Path),
                           expected_needle: &str| {
        let dir = root.join(name);
        copy_dir_files(&step5_dir, &dir);
        mutate(&dir);

        // Snapshot all existing files BEFORE resume attempt.
        let before: Vec<(&str, Option<Vec<u8>>)> = [
            "restart.json",
            "results.json",
            "md.csv",
            "trajectory.extxyz",
        ]
        .iter()
        .map(|&f| {
            let p = dir.join(f);
            (f, p.exists().then(|| fs::read(p).unwrap()))
        })
        .collect();

        let mut eval = HarmonicLatticeEvaluator::new(eq_frac.clone(), 0.05);
        let err = execute_with_evaluator(
            cell.clone(),
            &atoms,
            &elements,
            &[],
            case_cfg,
            &mut eval,
            &dir,
            case_id,
            &provenance,
            true,
            None,
            max_bytes,
            true,
        )
        .expect_err(&format!("{name}: expected fail-closed error, got Ok"));
        assert!(
            err.cause.contains(expected_needle),
            "{name}: error {:?} did not contain {:?}",
            err.cause,
            expected_needle
        );

        // Assert ZERO mutation of any existing file (including torn bytes when prefix hash fails!).
        for (fname, expected_opt) in before {
            let p = dir.join(fname);
            match expected_opt {
                Some(expected_bytes) => {
                    assert_eq!(
                        fs::read(&p).unwrap(),
                        expected_bytes,
                        "{name}: {fname} was mutated on fail-closed error"
                    );
                }
                None => {
                    assert!(
                        !p.exists(),
                        "{name}: missing {fname} was unexpectedly created"
                    );
                }
            }
        }
    };

    // 1. Corrupted byte inside [0..watermark] of md.csv (with torn trailing bytes on extxyz too:
    //    must NOT truncate extxyz because md.csv prefix hash failed!).
    run_fail_closed(
        "corrupt_csv_prefix",
        &cfg,
        id,
        MAX_RESTART_BYTES,
        &|dir| {
            let mut data = fs::read(dir.join("md.csv")).unwrap();
            data[10] ^= 0x01;
            fs::write(dir.join("md.csv"), data).unwrap();
            append_bytes(&dir.join("trajectory.extxyz"), b"torn-must-not-truncate");
        },
        "prefix SHA-256 mismatch",
    );

    // 2. Corrupted byte inside [0..watermark] of trajectory.extxyz (with torn trailing bytes on md.csv too:
    //    must NOT truncate md.csv because extxyz prefix hash failed!).
    run_fail_closed(
        "corrupt_xyz_prefix",
        &cfg,
        id,
        MAX_RESTART_BYTES,
        &|dir| {
            let mut data = fs::read(dir.join("trajectory.extxyz")).unwrap();
            data[20] ^= 0x01;
            fs::write(dir.join("trajectory.extxyz"), data).unwrap();
            append_bytes(&dir.join("md.csv"), b"torn-must-not-truncate");
        },
        "prefix SHA-256 mismatch",
    );

    // 3. Truncated md.csv (< watermark).
    run_fail_closed(
        "truncated_csv",
        &cfg,
        id,
        MAX_RESTART_BYTES,
        &|dir| {
            let p = dir.join("md.csv");
            let len = fs::metadata(&p).unwrap().len();
            OpenOptions::new()
                .write(true)
                .open(&p)
                .unwrap()
                .set_len(len - 5)
                .unwrap();
        },
        "truncated",
    );

    // 4. Truncated trajectory.extxyz (< watermark).
    run_fail_closed(
        "truncated_xyz",
        &cfg,
        id,
        MAX_RESTART_BYTES,
        &|dir| {
            let p = dir.join("trajectory.extxyz");
            let len = fs::metadata(&p).unwrap().len();
            OpenOptions::new()
                .write(true)
                .open(&p)
                .unwrap()
                .set_len(len - 5)
                .unwrap();
        },
        "truncated",
    );

    // 5. Missing md.csv.
    run_fail_closed(
        "missing_csv",
        &cfg,
        id,
        MAX_RESTART_BYTES,
        &|dir| {
            fs::remove_file(dir.join("md.csv")).unwrap();
        },
        "missing or unreadable",
    );

    // 6. Missing trajectory.extxyz.
    run_fail_closed(
        "missing_xyz",
        &cfg,
        id,
        MAX_RESTART_BYTES,
        &|dir| {
            fs::remove_file(dir.join("trajectory.extxyz")).unwrap();
        },
        "missing or unreadable",
    );

    // 7. Corrupted restart.json checksum.
    run_fail_closed(
        "corrupt_restart_checksum",
        &cfg,
        id,
        MAX_RESTART_BYTES,
        &|dir| {
            let p = dir.join("restart.json");
            let mut env: Value = serde_json::from_slice(&fs::read(&p).unwrap()).unwrap();
            env["sha256"] = json!("0".repeat(64));
            fs::write(&p, serde_json::to_vec(&env).unwrap()).unwrap();
        },
        "checksum mismatch",
    );

    // 8. Corrupted restart.json payload (valid checksum, invalid JSON schema).
    run_fail_closed(
        "corrupt_restart_payload",
        &cfg,
        id,
        MAX_RESTART_BYTES,
        &|dir| {
            let p = dir.join("restart.json");
            let bad_payload = format!("{{\"version\":{MD_CLI_RESTART_VERSION},\"corrupt\":true}}");
            let env = json!({
                "sha256": dft_cli::run::sha256(bad_payload.as_bytes()),
                "payload": bad_payload,
            });
            fs::write(&p, serde_json::to_vec(&env).unwrap()).unwrap();
        },
        "unknown field",
    );

    // 9. Identity mismatch.
    run_fail_closed(
        "identity_mismatch",
        &cfg,
        "different-identity-sha256",
        MAX_RESTART_BYTES,
        &|_| {},
        "identity SHA-256 mismatch",
    );

    // 10. Oversized restart limit on step 6 (`step6_restart_len - 1`): rolls back step-6
    //     stream append and preserves step-5 restart.json, results.json, md.csv, trajectory.extxyz.
    run_fail_closed(
        "oversized_restart_preserves_streams",
        &cfg_step6,
        id,
        step6_restart_len - 1,
        &|_| {},
        "previous checkpoint preserved",
    );

    // 11. Legacy version 1 full-history restart.json rejection without mutating anything.
    run_fail_closed(
        "legacy_v1_rejection",
        &cfg,
        id,
        MAX_RESTART_BYTES,
        &|dir| {
            let p = dir.join("restart.json");
            let legacy_payload = json!({
                "version": 1,
                "identity_sha256": id,
                "dt_au": {"f64_bits": 4626520105397321728u64},
                "state": {},
                "initial_total_energy_ha": {"f64_bits": 0u64},
                "frames_completed": 6,
                "frames": [{}],
                "status": "running",
            })
            .to_string();
            let env = json!({
                "sha256": dft_cli::run::sha256(legacy_payload.as_bytes()),
                "payload": legacy_payload,
            });
            fs::write(&p, serde_json::to_vec(&env).unwrap()).unwrap();
        },
        "version 1",
    );

    // 12. Legacy version 2 (Stage A 17-column NVE CSV / pre-NVT) restart.json rejection
    //     before strict payload decoding without mutating anything.
    run_fail_closed(
        "legacy_v2_rejection",
        &cfg,
        id,
        MAX_RESTART_BYTES,
        &|dir| {
            let p = dir.join("restart.json");
            let v2_payload = json!({
                "version": 2,
                "identity_sha256": id,
                "dt_au": "4034abb245f8c398",
                "state": {},
                "initial_total_energy_ha": "0000000000000000",
                "frames_completed": 6,
                "running_stats": {},
                "streams": {
                    "md_csv_bytes": 1,
                    "md_csv_sha256": dft_cli::run::sha256(b"x"),
                    "extxyz_bytes": 1,
                    "extxyz_sha256": dft_cli::run::sha256(b"y"),
                },
                "status": "running",
            })
            .to_string();
            let env = json!({
                "sha256": dft_cli::run::sha256(v2_payload.as_bytes()),
                "payload": v2_payload,
            });
            fs::write(&p, serde_json::to_vec(&env).unwrap()).unwrap();
        },
        "version 2",
    );

    let _ = fs::remove_dir_all(&root);
}
