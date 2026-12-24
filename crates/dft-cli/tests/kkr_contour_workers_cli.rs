//! Fast synthetic CLI integration tests for opt-in `[scf] contour_workers`
//! (Issue #221 — pure-metal and multicomponent nonmagnetic CPA bounded contour workers).
//!
//! Uses strictly small synthetic fixtures (< 10 s debug); zero real Al/alloy runs.

use std::f64::consts::PI;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use dft_cli::kkr::output::sha256_hex;
use dft_cli::kkr::{IntegratedAsaScfBackend, execute_kkr_with_scf_backend};
use dft_physics::kkr::scf_contract::KkrScfError;

static DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

fn fresh_temp_dir(tag: &str) -> PathBuf {
    let seq = DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "baandi-kkr-cw-cli-{tag}-{}-{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn baandi_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_baandi"))
}

fn fcc_a_for_r_ws(r_ws: f64) -> f64 {
    ((16.0 * PI) / 3.0).cbrt() * r_ws
}

fn assert_dir_empty(dir: &Path) {
    if !dir.exists() {
        return;
    }
    let entries: Vec<_> = fs::read_dir(dir)
        .expect("read dir")
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(
        entries.is_empty(),
        "expected ZERO artifacts in '{}', found {:?}",
        dir.display(),
        entries
    );
}

fn log_mesh(r_min: f64, r_max: f64, n: usize) -> Vec<f64> {
    let ratio = (r_max / r_min).powf(1.0 / ((n - 1) as f64));
    (0..n)
        .map(|i| {
            if i + 1 == n {
                r_max
            } else {
                r_min * ratio.powi(i as i32)
            }
        })
        .collect()
}

fn write_screened_coulomb_potential(
    path: &Path,
    r_bohr: &[f64],
    z_atom: f64,
    kappa_scr: f64,
    e_fermi_ha: f64,
) {
    let r_ws = *r_bohr.last().expect("non-empty radial mesh");
    let v_edge = -(z_atom / r_ws) * (-kappa_scr * r_ws).exp();
    let mut csv = String::new();
    let _ = writeln!(csv, "# unit=hartree");
    let _ = writeln!(csv, "# z_atom={z_atom:.12e}");
    let _ = writeln!(csv, "# r_mt_bohr={r_ws:.12e}");
    let _ = writeln!(csv, "# v_mtz_ha=0.0");
    let _ = writeln!(csv, "# e_fermi_pot_ha={e_fermi_ha:.12e}");
    let _ = writeln!(csv, "r_bohr,v_total_ha");
    for &r in r_bohr {
        let v = -(z_atom / r) * (-kappa_scr * r).exp() - v_edge;
        let _ = writeln!(csv, "{r:.17e},{v:.17e}");
    }
    fs::write(path, csv).expect("write potential csv");
}

fn write_zero_core_density(path: &Path, r_bohr: &[f64]) {
    let mut csv = String::new();
    let _ = writeln!(csv, "r_bohr,n_core");
    for &r in r_bohr {
        let _ = writeln!(csv, "{r:.17e},0.0");
    }
    fs::write(path, csv).expect("write core density csv");
}

#[allow(clippy::too_many_arguments)]
fn build_pure_scf_toml(
    a_bohr: f64,
    contour_workers_line: &str,
    max_iterations: usize,
    potential_rms_tol: f64,
    ckpt_path: &str,
    resume: bool,
) -> String {
    format!(
        r#"
schema_version = 1
mode = "experimental_scf"

[units]
length = "bohr"
energy = "hartree"

[lattice]
bravais = "fcc"
a = {a_bohr:.12}

[kkr]
lmax = 1
v_mtz = 0.0
eta = 0.03
spin = "nonmagnetic"
valence_relativity = "non_relativistic"
xc_functional = "lda_vwn5"

[k_mesh]
grid = [2, 2, 2]
symmetry = "fcc_oh"

[[components]]
label = "M4"
concentration = 1.0
potential_csv = "pot_m4.csv"
atomic_number = 4.0
core_electrons = 2.0
core_density_csv = "core_m4.csv"
core_shells = ["1s1/2"]

[scf]
allow_experimental = true
max_iterations = {max_iterations}
energy_tol = 1e-6
charge_tol = 1e-8
potential_rms_tol = {potential_rms_tol:.3e}
cpa_tol = 1e-10
contour_e_bot = -1.2
contour_points = 8
contour_min_imag = 0.005
{contour_workers_line}
core_mode = "non_relativistic_live"
checkpoint_file = "{ckpt_path}"
resume = {resume}

[scf.mixing]
scheme = "anderson"
beta = 0.25
history = 5
"#
    )
}

#[test]
fn cli_contour_workers_1_2_8_bit_exact_parity() {
    let dir = fresh_temp_dir("parity");
    let r_ws = 2.4_f64;
    let a = fcc_a_for_r_ws(r_ws);
    let r_bohr = log_mesh(1e-5, r_ws, 81);
    write_screened_coulomb_potential(&dir.join("pot_m4.csv"), &r_bohr, 4.0, 1.8, 0.15);
    write_zero_core_density(&dir.join("core_m4.csv"), &r_bohr);

    let mut ref_ckpt_sha: Option<String> = None;
    let mut ref_final_state_sha: Option<String> = None;

    for (tag, workers_line, expected_w) in [
        ("default", "", 1usize),
        ("w1", "contour_workers = 1", 1usize),
        ("w2", "contour_workers = 2", 2usize),
        ("w8", "contour_workers = 8", 8usize),
    ] {
        let in_path = dir.join(format!("scf_{tag}.toml"));
        let out_dir = dir.join(format!("out_{tag}"));
        fs::write(
            &in_path,
            build_pure_scf_toml(a, workers_line, 25, 1e-5, "ckpt.json", false),
        )
        .unwrap();

        let res = Command::new(baandi_bin())
            .args([
                "kkr",
                in_path.to_str().unwrap(),
                "--output-dir",
                out_dir.to_str().unwrap(),
            ])
            .output()
            .expect("run baandi kkr");
        assert!(
            res.status.success(),
            "run '{tag}' failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );

        let ckpt_bytes = fs::read(out_dir.join("ckpt.json")).unwrap();
        let ckpt_sha = sha256_hex(&ckpt_bytes);

        let final_state_bytes = fs::read(out_dir.join("kkr_scf_final_state.json")).unwrap();
        let mut final_state_val: serde_json::Value =
            serde_json::from_slice(&final_state_bytes).unwrap();
        // input_sha256 hashes the TOML file (which differs by contour_workers line);
        // normalize ONLY input_sha256 to verify every physics/checkpoint/residual field
        // of kkr_scf_final_state.json is bit-for-bit identical across w = 1, 2, 8.
        final_state_val["input_sha256"] = serde_json::Value::String("NORMALIZED".into());
        let final_state_norm_sha = sha256_hex(&serde_json::to_vec(&final_state_val).unwrap());

        let prov: serde_json::Value =
            serde_json::from_slice(&fs::read(out_dir.join("kkr_provenance.json")).unwrap())
                .unwrap();
        let summary: serde_json::Value =
            serde_json::from_slice(&fs::read(out_dir.join("kkr_scf_summary.json")).unwrap())
                .unwrap();

        assert_eq!(prov["convergence"]["contour_workers"], expected_w);
        assert_eq!(prov["convergence"]["contour_workers_executed"], expected_w);
        assert_eq!(summary["contour_workers"], expected_w);
        assert_eq!(summary["contour_workers_executed"], expected_w);
        assert_eq!(
            final_state_val["checkpoint_sha256"].as_str().unwrap(),
            ckpt_sha
        );

        match (&ref_ckpt_sha, &ref_final_state_sha) {
            (None, None) => {
                ref_ckpt_sha = Some(ckpt_sha);
                ref_final_state_sha = Some(final_state_norm_sha);
            }
            (Some(exp_ckpt), Some(exp_fs)) => {
                assert_eq!(
                    &ckpt_sha, exp_ckpt,
                    "checkpoint file SHA-256 diverged for '{tag}' (expected bit-exact parity)"
                );
                assert_eq!(
                    &final_state_norm_sha, exp_fs,
                    "kkr_scf_final_state.json physics payload SHA-256 diverged for '{tag}'"
                );
            }
            _ => unreachable!(),
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_forced_contour_failure_preserves_last_good_checkpoint_and_zero_artifacts() {
    let dir = fresh_temp_dir("forced-fail");
    let r_ws = 2.4_f64;
    let a = fcc_a_for_r_ws(r_ws);
    let r_bohr = log_mesh(1e-5, r_ws, 81);
    write_screened_coulomb_potential(&dir.join("pot_m4.csv"), &r_bohr, 4.0, 1.8, 0.15);
    write_zero_core_density(&dir.join("core_m4.csv"), &r_bohr);

    let ckpt_path = dir.join("last_good_ckpt.json");
    let step1_in = dir.join("step1.toml");
    let step1_out = dir.join("out_step1");
    fs::write(
        &step1_in,
        build_pure_scf_toml(
            a,
            "contour_workers = 4",
            1,
            1e-12,
            ckpt_path.to_str().unwrap(),
            false,
        ),
    )
    .unwrap();

    // 1. Run 1 accepted iteration to commit last-good checkpoint H_0 (exits NotConverged).
    let mut backend1 = IntegratedAsaScfBackend::default();
    let err1 = execute_kkr_with_scf_backend(&step1_in, Some(&step1_out), false, &mut backend1)
        .expect_err("max_iterations=1 tight SCF must return NotConverged");
    assert_eq!(err1.exit_code(), 3);
    assert_dir_empty(&step1_out);
    assert!(ckpt_path.is_file(), "iteration-1 checkpoint must exist");

    let ckpt_bytes_before = fs::read(&ckpt_path).unwrap();
    let h0 = sha256_hex(&ckpt_bytes_before);
    let ckpt_json: serde_json::Value = serde_json::from_slice(&ckpt_bytes_before).unwrap();
    assert_eq!(ckpt_json["state"]["iteration"], 1);

    // 2. Resume with contour_workers = 4 and forced deterministic error at contour index k = 5.
    let resume_in = dir.join("resume_fail.toml");
    let resume_out = dir.join("out_resume_fail");
    fs::write(
        &resume_in,
        build_pure_scf_toml(
            a,
            "contour_workers = 4",
            5,
            1e-5,
            ckpt_path.to_str().unwrap(),
            true,
        ),
    )
    .unwrap();

    let per_node_calls: Arc<Vec<AtomicUsize>> =
        Arc::new((0..8).map(|_| AtomicUsize::new(0)).collect());
    let calls_ref = Arc::clone(&per_node_calls);
    let hook = Arc::new(move |idx: usize| -> Result<(), KkrScfError> {
        calls_ref[idx].fetch_add(1, Ordering::SeqCst);
        if idx == 5 {
            return Err(KkrScfError::NonFiniteState(
                "forced contour failure at index 5".into(),
            ));
        }
        Ok(())
    });

    let mut backend2 = IntegratedAsaScfBackend::default().with_contour_node_test_hook(hook);
    let err2 = execute_kkr_with_scf_backend(&resume_in, Some(&resume_out), false, &mut backend2)
        .expect_err("forced contour failure must fail closed");
    let err_msg = err2.to_string();
    assert!(
        err_msg.contains("forced contour failure at index 5"),
        "unexpected error message: {err_msg}"
    );

    // Last-good checkpoint SHA-256 MUST be bit-for-bit unchanged (== H_0).
    let ckpt_bytes_after = fs::read(&ckpt_path).unwrap();
    let h1 = sha256_hex(&ckpt_bytes_after);
    assert_eq!(h1, h0, "last-good checkpoint digest changed after failure!");
    assert_eq!(ckpt_bytes_after, ckpt_bytes_before);

    // Zero partial/corrupted success artifacts emitted.
    assert_dir_empty(&resume_out);

    // Zero silent retry: failing node called exactly once, every node called <= 1 time.
    assert_eq!(per_node_calls[5].load(Ordering::SeqCst), 1);
    for (idx, counter) in per_node_calls.iter().enumerate() {
        let count = counter.load(Ordering::SeqCst);
        assert!(
            count <= 1,
            "contour node {idx} called {count} times (silent retry detected)"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_contour_workers_fail_closed_validation() {
    let dir = fresh_temp_dir("validation");
    let r_ws = 2.4_f64;
    let a = fcc_a_for_r_ws(r_ws);
    let r_bohr = log_mesh(1e-5, r_ws, 61);
    write_screened_coulomb_potential(&dir.join("pot_m4.csv"), &r_bohr, 4.0, 1.8, 0.15);
    write_zero_core_density(&dir.join("core_m4.csv"), &r_bohr);

    // 1. contour_workers = 0 rejected fail-closed with zero artifacts.
    let zero_in = dir.join("cw_zero.toml");
    let zero_out = dir.join("out_zero");
    fs::write(
        &zero_in,
        build_pure_scf_toml(a, "contour_workers = 0", 5, 1e-5, "ckpt.json", false),
    )
    .unwrap();
    let out0 = Command::new(baandi_bin())
        .args([
            "kkr",
            zero_in.to_str().unwrap(),
            "--output-dir",
            zero_out.to_str().unwrap(),
            "--validate-only",
        ])
        .output()
        .expect("run contour_workers=0");
    assert_eq!(out0.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&out0.stderr).contains("scf.contour_workers must be >= 1"),
        "unexpected stderr: {}",
        String::from_utf8_lossy(&out0.stderr)
    );
    assert_dir_empty(&zero_out);

    // 2. Binary CPA with contour_workers = 2 and default (1) BOTH pass validate-only cleanly.
    let make_cpa_scf = |cw_line: &str| {
        format!(
            r#"
schema_version = 1
mode = "experimental_scf"

[units]
length = "bohr"
energy = "hartree"

[lattice]
bravais = "fcc"
a = {a:.12}

[kkr]
lmax = 1
v_mtz = 0.0
eta = 0.03
spin = "nonmagnetic"

[k_mesh]
grid = [2, 2, 2]
symmetry = "fcc_oh"

[[components]]
label = "A"
concentration = 0.5
potential_csv = "pot_m4.csv"
atomic_number = 4.0
core_electrons = 2.0
core_density_csv = "core_m4.csv"

[[components]]
label = "B"
concentration = 0.5
potential_csv = "pot_m4.csv"
atomic_number = 4.0
core_electrons = 2.0
core_density_csv = "core_m4.csv"

[cpa]
allow_experimental = true

[scf]
allow_experimental = true
max_iterations = 5
energy_tol = 1e-6
charge_tol = 1e-8
potential_rms_tol = 1e-5
cpa_tol = 1e-10
contour_e_bot = -1.2
contour_points = 8
contour_min_imag = 0.005
{cw_line}

[scf.mixing]
scheme = "linear"
beta = 0.2
"#
        )
    };

    let cpa_w2_in = dir.join("cpa_cw2.toml");
    let cpa_w2_out = dir.join("out_cpa_cw2");
    fs::write(&cpa_w2_in, make_cpa_scf("contour_workers = 2")).unwrap();
    let out_cpa_w2 = Command::new(baandi_bin())
        .args([
            "kkr",
            cpa_w2_in.to_str().unwrap(),
            "--output-dir",
            cpa_w2_out.to_str().unwrap(),
            "--validate-only",
        ])
        .output()
        .expect("run cpa contour_workers=2");
    assert!(
        out_cpa_w2.status.success(),
        "binary CPA contour_workers=2 validate-only must succeed: {}",
        String::from_utf8_lossy(&out_cpa_w2.stderr)
    );
    assert_dir_empty(&cpa_w2_out);

    let cpa_ok_in = dir.join("cpa_cw_default.toml");
    let cpa_ok_out = dir.join("out_cpa_default");
    fs::write(&cpa_ok_in, make_cpa_scf("")).unwrap();
    let out_cpa_ok = Command::new(baandi_bin())
        .args([
            "kkr",
            cpa_ok_in.to_str().unwrap(),
            "--output-dir",
            cpa_ok_out.to_str().unwrap(),
            "--validate-only",
        ])
        .output()
        .expect("run cpa default contour_workers");
    assert!(
        out_cpa_ok.status.success(),
        "binary CPA default (contour_workers=1) validate-only failed: {}",
        String::from_utf8_lossy(&out_cpa_ok.stderr)
    );
    assert_dir_empty(&cpa_ok_out);

    let _ = fs::remove_dir_all(&dir);
}

#[allow(clippy::too_many_arguments)]
fn build_binary_cpa_scf_toml(
    a_bohr: f64,
    comp0: (&str, f64, &str),
    comp1: (&str, f64, &str),
    cpa_max_iterations: usize,
    cpa_tol: f64,
    max_iterations: usize,
    potential_rms_tol: f64,
    contour_workers_line: &str,
    extra_scf_lines: &str,
) -> String {
    format!(
        r#"
schema_version = 1
mode = "experimental_scf"

[units]
length = "bohr"
energy = "hartree"

[lattice]
bravais = "fcc"
a = {a_bohr:.12}

[kkr]
lmax = 1
v_mtz = 0.0
eta = 0.03
spin = "nonmagnetic"
valence_relativity = "non_relativistic"
xc_functional = "lda_vwn5"

[k_mesh]
grid = [2, 2, 2]
symmetry = "fcc_oh"

[[components]]
label = "{l0}"
concentration = {c0:.8}
potential_csv = "{p0}"
atomic_number = 4.0
core_electrons = 2.0
core_density_csv = "core_zero.csv"

[[components]]
label = "{l1}"
concentration = {c1:.8}
potential_csv = "{p1}"
atomic_number = 4.0
core_electrons = 2.0
core_density_csv = "core_zero.csv"

[cpa]
allow_experimental = true
max_iterations = {cpa_max_iterations}
tolerance = {cpa_tol:.3e}
mixing_alpha = 0.5
enforce_causality = true

[scf]
allow_experimental = true
max_iterations = {max_iterations}
energy_tol = 1e-6
charge_tol = 1e-8
potential_rms_tol = {potential_rms_tol:.3e}
cpa_tol = {cpa_tol:.3e}
contour_e_bot = -1.0
contour_points = 8
contour_min_imag = 0.01
cpa_dual_start_check = true
{contour_workers_line}
{extra_scf_lines}

[scf.mixing]
scheme = "anderson"
beta = 0.25
history = 5
"#,
        l0 = comp0.0,
        c0 = comp0.1,
        p0 = comp0.2,
        l1 = comp1.0,
        c1 = comp1.1,
        p1 = comp1.2,
    )
}

fn build_pure_frozen_scf_toml(a_bohr: f64, pot_csv: &str, contour_workers_line: &str) -> String {
    format!(
        r#"
schema_version = 1
mode = "experimental_scf"

[units]
length = "bohr"
energy = "hartree"

[lattice]
bravais = "fcc"
a = {a_bohr:.12}

[kkr]
lmax = 1
v_mtz = 0.0
eta = 0.03
spin = "nonmagnetic"
valence_relativity = "non_relativistic"
xc_functional = "lda_vwn5"

[k_mesh]
grid = [2, 2, 2]
symmetry = "fcc_oh"

[[components]]
label = "A"
concentration = 1.0
potential_csv = "{pot_csv}"
atomic_number = 4.0
core_electrons = 2.0
core_density_csv = "core_zero.csv"

[scf]
allow_experimental = true
max_iterations = 25
energy_tol = 1e-6
charge_tol = 1e-8
potential_rms_tol = 1e-5
cpa_tol = 1e-9
contour_e_bot = -1.0
contour_points = 8
contour_min_imag = 0.01
{contour_workers_line}
checkpoint_file = "ckpt.json"

[scf.mixing]
scheme = "anderson"
beta = 0.25
history = 5
"#
    )
}

fn normalized_final_state_sha(path: &Path) -> (String, serde_json::Value) {
    let bytes = fs::read(path).expect("read kkr_scf_final_state.json");
    let mut val: serde_json::Value = serde_json::from_slice(&bytes).expect("parse final state");
    val["input_sha256"] = serde_json::Value::String("NORMALIZED".into());
    let sha = sha256_hex(&serde_json::to_vec(&val).expect("serialize normalized final state"));
    (sha, val)
}

#[test]
fn cli_binary_cpa_contour_workers_1_2_8_parity_and_restart() {
    let dir = fresh_temp_dir("cpa-parity-restart");
    let r_ws = 2.4_f64;
    let a = fcc_a_for_r_ws(r_ws);
    let r_bohr = log_mesh(1e-5, r_ws, 61);
    write_screened_coulomb_potential(&dir.join("pot_a.csv"), &r_bohr, 4.0, 1.65, 0.15);
    write_screened_coulomb_potential(&dir.join("pot_b.csv"), &r_bohr, 4.0, 1.95, 0.15);
    write_zero_core_density(&dir.join("core_zero.csv"), &r_bohr);

    // 1. Fresh binary CPA SCF parity across default (1), w=1, w=2, w=8.
    let mut ref_ckpt_sha: Option<String> = None;
    let mut ref_fs_sha: Option<String> = None;

    for (tag, cw_line, expected_w) in [
        ("default", "", 1usize),
        ("w1", "contour_workers = 1", 1usize),
        ("w2", "contour_workers = 2", 2usize),
        ("w8", "contour_workers = 8", 8usize),
    ] {
        let in_path = dir.join(format!("cpa_{tag}.toml"));
        let out_dir = dir.join(format!("out_cpa_{tag}"));
        fs::write(
            &in_path,
            build_binary_cpa_scf_toml(
                a,
                ("A", 0.6, "pot_a.csv"),
                ("B", 0.4, "pot_b.csv"),
                200,
                1e-9,
                25,
                1e-5,
                cw_line,
                "checkpoint_file = \"ckpt.json\"",
            ),
        )
        .unwrap();

        let res = Command::new(baandi_bin())
            .args([
                "kkr",
                in_path.to_str().unwrap(),
                "--output-dir",
                out_dir.to_str().unwrap(),
            ])
            .output()
            .expect("run binary CPA SCF");
        assert!(
            res.status.success(),
            "binary CPA SCF '{tag}' failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );

        let ckpt_sha = sha256_hex(&fs::read(out_dir.join("ckpt.json")).unwrap());
        let (fs_sha, fs_val) =
            normalized_final_state_sha(&out_dir.join("kkr_scf_final_state.json"));
        let prov: serde_json::Value =
            serde_json::from_slice(&fs::read(out_dir.join("kkr_provenance.json")).unwrap())
                .unwrap();
        let summary: serde_json::Value =
            serde_json::from_slice(&fs::read(out_dir.join("kkr_scf_summary.json")).unwrap())
                .unwrap();

        assert_eq!(prov["convergence"]["contour_workers"], expected_w);
        assert_eq!(prov["convergence"]["contour_workers_executed"], expected_w);
        assert_eq!(summary["contour_workers"], expected_w);
        assert_eq!(summary["contour_workers_executed"], expected_w);
        assert_eq!(fs_val["checkpoint_sha256"].as_str().unwrap(), ckpt_sha);

        match (&ref_ckpt_sha, &ref_fs_sha) {
            (None, None) => {
                ref_ckpt_sha = Some(ckpt_sha);
                ref_fs_sha = Some(fs_sha);
            }
            (Some(exp_ckpt), Some(exp_fs)) => {
                assert_eq!(
                    &ckpt_sha, exp_ckpt,
                    "binary CPA checkpoint SHA-256 diverged for '{tag}'"
                );
                assert_eq!(
                    &fs_sha, exp_fs,
                    "binary CPA final-state SHA-256 diverged for '{tag}'"
                );
            }
            _ => unreachable!(),
        }
    }

    // 2. Restart parity: run iter 1 with w=1, then resume_checkpoint with w=1, w=2, w=8.
    let iter1_ckpt = dir.join("cpa_iter1_ckpt.json");
    let iter1_in = dir.join("cpa_iter1.toml");
    let iter1_out = dir.join("out_cpa_iter1");
    fs::write(
        &iter1_in,
        build_binary_cpa_scf_toml(
            a,
            ("A", 0.6, "pot_a.csv"),
            ("B", 0.4, "pot_b.csv"),
            200,
            1e-9,
            1,
            1e-14,
            "contour_workers = 1",
            &format!("checkpoint_file = \"{}\"", iter1_ckpt.display()),
        ),
    )
    .unwrap();
    let run_iter1 = Command::new(baandi_bin())
        .args([
            "kkr",
            iter1_in.to_str().unwrap(),
            "--output-dir",
            iter1_out.to_str().unwrap(),
        ])
        .output()
        .expect("run binary CPA iter 1");
    assert_eq!(run_iter1.status.code(), Some(3));
    assert_dir_empty(&iter1_out);
    assert!(iter1_ckpt.is_file());

    let mut ref_res_ckpt_sha: Option<String> = None;
    let mut ref_res_fs_sha: Option<String> = None;

    for (tag, cw) in [("w1", 1usize), ("w2", 2usize), ("w8", 8usize)] {
        let resume_ckpt = dir.join(format!("cpa_resume_{tag}_ckpt.json"));
        fs::copy(&iter1_ckpt, &resume_ckpt).unwrap();
        let res_in = dir.join(format!("cpa_resume_{tag}.toml"));
        let res_out = dir.join(format!("out_cpa_resume_{tag}"));
        fs::write(
            &res_in,
            build_binary_cpa_scf_toml(
                a,
                ("A", 0.6, "pot_a.csv"),
                ("B", 0.4, "pot_b.csv"),
                200,
                1e-9,
                25,
                1e-5,
                &format!("contour_workers = {cw}"),
                &format!("resume_checkpoint = \"{}\"", resume_ckpt.display()),
            ),
        )
        .unwrap();
        let run_res = Command::new(baandi_bin())
            .args([
                "kkr",
                res_in.to_str().unwrap(),
                "--output-dir",
                res_out.to_str().unwrap(),
            ])
            .output()
            .expect("run binary CPA resume_checkpoint");
        assert!(
            run_res.status.success(),
            "binary CPA resume '{tag}' failed: {}",
            String::from_utf8_lossy(&run_res.stderr)
        );

        let ckpt_sha = sha256_hex(&fs::read(&resume_ckpt).unwrap());
        let (fs_sha, _) = normalized_final_state_sha(&res_out.join("kkr_scf_final_state.json"));
        let prov: serde_json::Value =
            serde_json::from_slice(&fs::read(res_out.join("kkr_provenance.json")).unwrap())
                .unwrap();
        assert_eq!(prov["convergence"]["contour_workers_executed"], cw);

        match (&ref_res_ckpt_sha, &ref_res_fs_sha) {
            (None, None) => {
                ref_res_ckpt_sha = Some(ckpt_sha);
                ref_res_fs_sha = Some(fs_sha);
            }
            (Some(exp_ckpt), Some(exp_fs)) => {
                assert_eq!(
                    &ckpt_sha, exp_ckpt,
                    "restarted binary CPA checkpoint SHA-256 diverged for '{tag}'"
                );
                assert_eq!(
                    &fs_sha, exp_fs,
                    "restarted binary CPA final-state SHA-256 diverged for '{tag}'"
                );
            }
            _ => unreachable!(),
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_binary_cpa_w8_identical_endpoint_and_swap_controls() {
    let dir = fresh_temp_dir("cpa-w8-physics-controls");
    let r_ws = 2.4_f64;
    let a = fcc_a_for_r_ws(r_ws);
    let r_bohr = log_mesh(1e-5, r_ws, 61);
    write_screened_coulomb_potential(&dir.join("pot_a.csv"), &r_bohr, 4.0, 1.65, 0.15);
    write_screened_coulomb_potential(&dir.join("pot_b.csv"), &r_bohr, 4.0, 1.95, 0.15);
    write_zero_core_density(&dir.join("core_zero.csv"), &r_bohr);

    // Pure-metal A reference under w=8.
    let pure_in = dir.join("pure_a_w8.toml");
    let pure_out = dir.join("out_pure_a_w8");
    fs::write(
        &pure_in,
        build_pure_frozen_scf_toml(a, "pot_a.csv", "contour_workers = 8"),
    )
    .unwrap();
    let run_pure = Command::new(baandi_bin())
        .args([
            "kkr",
            pure_in.to_str().unwrap(),
            "--output-dir",
            pure_out.to_str().unwrap(),
        ])
        .output()
        .expect("run pure A w=8");
    assert!(
        run_pure.status.success(),
        "pure A w=8 failed: {}",
        String::from_utf8_lossy(&run_pure.stderr)
    );
    let (_, pure_fs) = normalized_final_state_sha(&pure_out.join("kkr_scf_final_state.json"));
    let pure_ef = pure_fs["o1_fermi_and_gauge"]["e_fermi_ha"]
        .as_f64()
        .unwrap();
    let pure_etot = pure_fs["o6_energies_ha"]["total_energy_ha"]
        .as_f64()
        .unwrap();

    // 1. Identical-species binary CPA (A==B, c=0.5/0.5) under w=8 matches pure A.
    let ident_in = dir.join("cpa_ident_w8.toml");
    let ident_out = dir.join("out_cpa_ident_w8");
    fs::write(
        &ident_in,
        build_binary_cpa_scf_toml(
            a,
            ("A", 0.5, "pot_a.csv"),
            ("B", 0.5, "pot_a.csv"),
            200,
            1e-9,
            25,
            1e-5,
            "contour_workers = 8",
            "checkpoint_file = \"ckpt.json\"",
        ),
    )
    .unwrap();
    let run_ident = Command::new(baandi_bin())
        .args([
            "kkr",
            ident_in.to_str().unwrap(),
            "--output-dir",
            ident_out.to_str().unwrap(),
        ])
        .output()
        .expect("run identical-species CPA w=8");
    assert!(
        run_ident.status.success(),
        "identical-species CPA w=8 failed: {}",
        String::from_utf8_lossy(&run_ident.stderr)
    );
    let (_, ident_fs) = normalized_final_state_sha(&ident_out.join("kkr_scf_final_state.json"));
    let ident_ef = ident_fs["o1_fermi_and_gauge"]["e_fermi_ha"]
        .as_f64()
        .unwrap();
    let ident_etot = ident_fs["o6_energies_ha"]["total_energy_ha"]
        .as_f64()
        .unwrap();
    assert!(
        (ident_ef - pure_ef).abs() < 1e-9,
        "identical-species E_F mismatch: {ident_ef} vs {pure_ef}"
    );
    assert!(
        (ident_etot - pure_etot).abs() < 1e-9,
        "identical-species E_tot mismatch: {ident_etot} vs {pure_etot}"
    );

    // 2. Pure-endpoint binary CPA (c = 0.9999 / 0.0001) under w=8 matches pure A closely.
    let end_in = dir.join("cpa_endpoint_w8.toml");
    let end_out = dir.join("out_cpa_endpoint_w8");
    fs::write(
        &end_in,
        build_binary_cpa_scf_toml(
            a,
            ("A", 0.9999, "pot_a.csv"),
            ("B", 0.0001, "pot_b.csv"),
            200,
            1e-9,
            25,
            1e-5,
            "contour_workers = 8",
            "checkpoint_file = \"ckpt.json\"",
        ),
    )
    .unwrap();
    let run_end = Command::new(baandi_bin())
        .args([
            "kkr",
            end_in.to_str().unwrap(),
            "--output-dir",
            end_out.to_str().unwrap(),
        ])
        .output()
        .expect("run pure-endpoint CPA w=8");
    assert!(
        run_end.status.success(),
        "pure-endpoint CPA w=8 failed: {}",
        String::from_utf8_lossy(&run_end.stderr)
    );
    let (_, end_fs) = normalized_final_state_sha(&end_out.join("kkr_scf_final_state.json"));
    let end_ef = end_fs["o1_fermi_and_gauge"]["e_fermi_ha"].as_f64().unwrap();
    let end_etot = end_fs["o6_energies_ha"]["total_energy_ha"]
        .as_f64()
        .unwrap();
    assert!(
        (end_ef - pure_ef).abs() < 1e-2,
        "pure-endpoint E_F too far from pure A: {end_ef} vs {pure_ef}"
    );
    assert!(
        (end_etot - pure_etot).abs() < 2e-2,
        "pure-endpoint E_tot too far from pure A: {end_etot} vs {pure_etot}"
    );

    // 3. Component swap symmetry under w=8: [(A,0.6),(B,0.4)] vs [(B,0.4),(A,0.6)].
    let ab_in = dir.join("cpa_ab_w8.toml");
    let ab_out = dir.join("out_cpa_ab_w8");
    fs::write(
        &ab_in,
        build_binary_cpa_scf_toml(
            a,
            ("A", 0.6, "pot_a.csv"),
            ("B", 0.4, "pot_b.csv"),
            200,
            1e-9,
            25,
            1e-5,
            "contour_workers = 8",
            "checkpoint_file = \"ckpt.json\"",
        ),
    )
    .unwrap();
    let ba_in = dir.join("cpa_ba_w8.toml");
    let ba_out = dir.join("out_cpa_ba_w8");
    fs::write(
        &ba_in,
        build_binary_cpa_scf_toml(
            a,
            ("B", 0.4, "pot_b.csv"),
            ("A", 0.6, "pot_a.csv"),
            200,
            1e-9,
            25,
            1e-5,
            "contour_workers = 8",
            "checkpoint_file = \"ckpt.json\"",
        ),
    )
    .unwrap();

    for (tag, inp, outd) in [("ab", &ab_in, &ab_out), ("ba", &ba_in, &ba_out)] {
        let r = Command::new(baandi_bin())
            .args([
                "kkr",
                inp.to_str().unwrap(),
                "--output-dir",
                outd.to_str().unwrap(),
            ])
            .output()
            .expect("run swap control");
        assert!(
            r.status.success(),
            "swap control '{tag}' failed: {}",
            String::from_utf8_lossy(&r.stderr)
        );
    }

    let (_, ab_fs) = normalized_final_state_sha(&ab_out.join("kkr_scf_final_state.json"));
    let (_, ba_fs) = normalized_final_state_sha(&ba_out.join("kkr_scf_final_state.json"));
    let ab_ef = ab_fs["o1_fermi_and_gauge"]["e_fermi_ha"].as_f64().unwrap();
    let ba_ef = ba_fs["o1_fermi_and_gauge"]["e_fermi_ha"].as_f64().unwrap();
    let ab_etot = ab_fs["o6_energies_ha"]["total_energy_ha"].as_f64().unwrap();
    let ba_etot = ba_fs["o6_energies_ha"]["total_energy_ha"].as_f64().unwrap();
    assert!(
        (ab_ef - ba_ef).abs() < 1e-11,
        "swap E_F mismatch: {ab_ef} vs {ba_ef}"
    );
    assert!(
        (ab_etot - ba_etot).abs() < 1e-11,
        "swap E_tot mismatch: {ab_etot} vs {ba_etot}"
    );

    let ab_ckpt: serde_json::Value =
        serde_json::from_slice(&fs::read(ab_out.join("ckpt.json")).unwrap()).unwrap();
    let ba_ckpt: serde_json::Value =
        serde_json::from_slice(&fs::read(ba_out.join("ckpt.json")).unwrap()).unwrap();
    let ab_na = ab_ckpt["state"]["components"][0]["valence_electrons"]
        .as_f64()
        .unwrap();
    let ab_nb = ab_ckpt["state"]["components"][1]["valence_electrons"]
        .as_f64()
        .unwrap();
    let ba_nb = ba_ckpt["state"]["components"][0]["valence_electrons"]
        .as_f64()
        .unwrap();
    let ba_na = ba_ckpt["state"]["components"][1]["valence_electrons"]
        .as_f64()
        .unwrap();
    assert!((ab_na - ba_na).abs() < 1e-11, "swap N_val(A) mismatch");
    assert!((ab_nb - ba_nb).abs() < 1e-11, "swap N_val(B) mismatch");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_binary_cpa_w8_forced_and_bad_contour_failure_preserves_checkpoint() {
    let dir = fresh_temp_dir("cpa-w8-fail-closed");
    let r_ws = 2.4_f64;
    let a = fcc_a_for_r_ws(r_ws);
    let r_bohr = log_mesh(1e-5, r_ws, 61);
    write_screened_coulomb_potential(&dir.join("pot_a.csv"), &r_bohr, 4.0, 1.65, 0.15);
    write_screened_coulomb_potential(&dir.join("pot_b.csv"), &r_bohr, 4.0, 1.95, 0.15);
    write_zero_core_density(&dir.join("core_zero.csv"), &r_bohr);

    // 1. Commit iteration-1 last-good checkpoint H_0.
    let ckpt_path = dir.join("cpa_last_good_ckpt.json");
    let step1_in = dir.join("cpa_step1.toml");
    let step1_out = dir.join("out_cpa_step1");
    fs::write(
        &step1_in,
        build_binary_cpa_scf_toml(
            a,
            ("A", 0.6, "pot_a.csv"),
            ("B", 0.4, "pot_b.csv"),
            200,
            1e-9,
            1,
            1e-14,
            "contour_workers = 1",
            &format!("checkpoint_file = \"{}\"", ckpt_path.display()),
        ),
    )
    .unwrap();
    let mut backend1 = IntegratedAsaScfBackend::default();
    let err1 = execute_kkr_with_scf_backend(&step1_in, Some(&step1_out), false, &mut backend1)
        .expect_err("max_iterations=1 tight binary CPA SCF must return NotConverged");
    assert_eq!(err1.exit_code(), 3);
    assert_dir_empty(&step1_out);
    assert!(ckpt_path.is_file());

    let ckpt_bytes_before = fs::read(&ckpt_path).unwrap();
    let h0 = sha256_hex(&ckpt_bytes_before);

    // 2. Forced indexed contour failure at node k = 5 under w = 8 on binary CPA resume.
    let resume_fail_in = dir.join("cpa_resume_forced_fail.toml");
    let resume_fail_out = dir.join("out_cpa_resume_forced_fail");
    fs::write(
        &resume_fail_in,
        build_binary_cpa_scf_toml(
            a,
            ("A", 0.6, "pot_a.csv"),
            ("B", 0.4, "pot_b.csv"),
            200,
            1e-9,
            5,
            1e-5,
            "contour_workers = 8",
            &format!(
                "checkpoint_file = \"{}\"\nresume = true",
                ckpt_path.display()
            ),
        ),
    )
    .unwrap();

    let per_node_calls: Arc<Vec<AtomicUsize>> =
        Arc::new((0..8).map(|_| AtomicUsize::new(0)).collect());
    let calls_ref = Arc::clone(&per_node_calls);
    let hook = Arc::new(move |idx: usize| -> Result<(), KkrScfError> {
        calls_ref[idx].fetch_add(1, Ordering::SeqCst);
        if idx == 5 {
            return Err(KkrScfError::NonFiniteState(
                "forced binary CPA contour failure at index 5".into(),
            ));
        }
        Ok(())
    });

    let mut backend2 = IntegratedAsaScfBackend::default().with_contour_node_test_hook(hook);
    let err2 = execute_kkr_with_scf_backend(
        &resume_fail_in,
        Some(&resume_fail_out),
        false,
        &mut backend2,
    )
    .expect_err("forced binary CPA contour failure must fail closed");
    assert!(
        err2.to_string()
            .contains("forced binary CPA contour failure at index 5"),
        "unexpected error: {err2}"
    );
    assert_eq!(
        sha256_hex(&fs::read(&ckpt_path).unwrap()),
        h0,
        "last-good binary checkpoint SHA-256 changed after forced contour failure"
    );
    assert_eq!(fs::read(&ckpt_path).unwrap(), ckpt_bytes_before);
    assert_dir_empty(&resume_fail_out);
    assert_eq!(per_node_calls[5].load(Ordering::SeqCst), 1);
    for (idx, counter) in per_node_calls.iter().enumerate() {
        let count = counter.load(Ordering::SeqCst);
        assert!(
            count <= 1,
            "binary CPA contour node {idx} called {count} times (silent retry detected)"
        );
    }

    // 3. Bad-contour / capped CPA non-convergence failure under w = 8 via CLI binary.
    let bad_cpa_in = dir.join("cpa_resume_bad_cpa.toml");
    let bad_cpa_out = dir.join("out_cpa_resume_bad_cpa");
    fs::write(
        &bad_cpa_in,
        build_binary_cpa_scf_toml(
            a,
            ("A", 0.6, "pot_a.csv"),
            ("B", 0.4, "pot_b.csv"),
            1,
            1e-14,
            5,
            1e-5,
            "contour_workers = 8",
            &format!(
                "checkpoint_file = \"{}\"\nresume = true",
                ckpt_path.display()
            ),
        ),
    )
    .unwrap();
    let run_bad_cpa = Command::new(baandi_bin())
        .args([
            "kkr",
            bad_cpa_in.to_str().unwrap(),
            "--output-dir",
            bad_cpa_out.to_str().unwrap(),
        ])
        .output()
        .expect("run capped CPA w=8");
    assert!(
        !run_bad_cpa.status.success(),
        "capped CPA under w=8 must fail closed"
    );
    assert_eq!(
        sha256_hex(&fs::read(&ckpt_path).unwrap()),
        h0,
        "last-good binary checkpoint SHA-256 changed after capped CPA failure"
    );
    assert_eq!(fs::read(&ckpt_path).unwrap(), ckpt_bytes_before);
    assert_dir_empty(&bad_cpa_out);

    let _ = fs::remove_dir_all(&dir);
}
