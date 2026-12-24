//! Fast synthetic CLI end-to-end tests for nonmagnetic KKR-CPA P2 robustness (Issue #221):
//! 1. Persisted `lmax` and `k_mesh` in saved SCF checkpoints (covered by `payload_sha256`),
//!    tamper detection, strict grid-mismatch rejection on `continuation_checkpoint`, and
//!    legacy v1 checkpoint backwards compatibility (`resume` & `post_scf_dos` succeed;
//!    `continuation_checkpoint` fails closed with exit 2 unless
//!    `allow_legacy_continuation_metadata = true`, which records
//!    `legacy_continuation_grid_metadata_bypassed = true` in `kkr_provenance.json`).
//! 2. Unchanged default parity (`max_damping_retries = 0`), fail-closed outer-SCF `ΔE_F`
//!    anomaly guard (exit 3, bit-identical last-good checkpoint, zero output artifacts),
//!    bounded retry exhaustion & deterministic recovery via `KkrScfDriver` +
//!    `FileTransactionalKkrStore`, and strict `[scf]` P2 config validation (exit 2).
//!
//! Uses strictly small synthetic fixtures (< 10 s debug); zero real material/alloy runs.

use std::f64::consts::PI;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use dft_cli::kkr::config::load_and_validate;
use dft_cli::kkr::output::sha256_hex;
use dft_cli::kkr::{KkrScfBackend, KkrScfExecutionRequest, execute_kkr_with_scf_backend};
use dft_cli::kkr_checkpoint::FileTransactionalKkrStore;
use dft_physics::kkr::scf_contract::{
    CpaContourSummary, KkrScfAcceptedState, KkrScfCheckpointStore, KkrScfError, KkrScfOutcome,
    KkrScfResiduals, KkrScfStepEvaluator, KkrScfStepProposal,
};
use dft_physics::kkr::scf_control::KkrScfDriver;

static DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

fn fresh_temp_dir(tag: &str) -> PathBuf {
    let seq = DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "baandi-kkr-p2-robust-cli-{tag}-{}-{seq}",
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
fn build_binary_scf_toml(
    a_bohr: f64,
    lmax: usize,
    k_grid: [usize; 3],
    c_a: f64,
    c_b: f64,
    max_iterations: usize,
    potential_rms_tol: f64,
    beta: f64,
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
lmax = {lmax}
v_mtz = 0.0
eta = 0.03
spin = "nonmagnetic"
valence_relativity = "non_relativistic"
xc_functional = "lda_vwn5"

[k_mesh]
grid = [{k0}, {k1}, {k2}]
symmetry = "fcc_oh"

[[components]]
label = "A"
concentration = {c_a:.6}
potential_csv = "pot_a.csv"
atomic_number = 4.0
core_electrons = 2.0
core_density_csv = "core_zero.csv"

[[components]]
label = "B"
concentration = {c_b:.6}
potential_csv = "pot_b.csv"
atomic_number = 4.0
core_electrons = 2.0
core_density_csv = "core_zero.csv"

[cpa]
allow_experimental = true
max_iterations = 200
tolerance = 1e-9
mixing_alpha = 0.5
enforce_causality = true

[scf]
allow_experimental = true
max_iterations = {max_iterations}
energy_tol = 1e-6
charge_tol = 1e-8
potential_rms_tol = {potential_rms_tol:.3e}
cpa_tol = 1e-8
contour_e_bot = -1.0
contour_points = 8
contour_min_imag = 0.01
{extra_scf_lines}

[scf.mixing]
scheme = "anderson"
beta = {beta:.6}
history = 5
"#,
        k0 = k_grid[0],
        k1 = k_grid[1],
        k2 = k_grid[2],
    )
}

fn build_binary_post_scf_dos_toml(a_bohr: f64, c_a: f64, c_b: f64, ckpt_path: &Path) -> String {
    let ckpt_str = ckpt_path.to_str().expect("utf8 ckpt path");
    format!(
        r#"
schema_version = 1
mode = "post_scf_dos"

[units]
length = "bohr"
energy = "hartree"

[lattice]
bravais = "fcc"
a = {a_bohr:.12}

[kkr]
lmax = 1
eta = 0.03
spin = "nonmagnetic"
valence_relativity = "non_relativistic"
xc_functional = "lda_vwn5"

[k_mesh]
grid = [2, 2, 2]
symmetry = "fcc_oh"

[energy_grid]
e_min = -0.4
e_max = 0.4
n_points = 5

[[components]]
label = "A"
concentration = {c_a:.6}
atomic_number = 4.0
core_electrons = 2.0

[[components]]
label = "B"
concentration = {c_b:.6}
atomic_number = 4.0
core_electrons = 2.0

[cpa]
allow_experimental = true
max_iterations = 200
tolerance = 1e-9
mixing_alpha = 0.5
enforce_causality = true

[post_scf_dos]
allow_experimental = true
checkpoint_file = "{ckpt_str}"
"#
    )
}

#[test]
fn p2_persisted_lmax_kmesh_tamper_mismatch_and_legacy_v1_controls() {
    let dir = fresh_temp_dir("grid-legacy");
    let r_ws = 2.4_f64;
    let a = fcc_a_for_r_ws(r_ws);
    let r_bohr = log_mesh(1e-5, r_ws, 61);
    write_screened_coulomb_potential(&dir.join("pot_a.csv"), &r_bohr, 4.0, 1.65, 0.15);
    write_screened_coulomb_potential(&dir.join("pot_b.csv"), &r_bohr, 4.0, 1.95, 0.15);
    write_zero_core_density(&dir.join("core_zero.csv"), &r_bohr);

    // 1. Converged binary alloy SCF persists `lmax = 1` and `k_mesh = [2, 2, 2]` into checkpoint.
    let scf_in = dir.join("scf_base.toml");
    let scf_out = dir.join("out_scf_base");
    let ckpt_name = "alloy_p2_ckpt.json";
    fs::write(
        &scf_in,
        build_binary_scf_toml(
            a,
            1,
            [2, 2, 2],
            0.6,
            0.4,
            25,
            1e-5,
            0.25,
            &format!("checkpoint_file = \"{ckpt_name}\""),
        ),
    )
    .unwrap();

    let run_base = Command::new(baandi_bin())
        .args([
            "kkr",
            scf_in.to_str().unwrap(),
            "--output-dir",
            scf_out.to_str().unwrap(),
        ])
        .output()
        .expect("run base binary alloy SCF");
    assert!(
        run_base.status.success(),
        "base binary SCF failed: {}",
        String::from_utf8_lossy(&run_base.stderr)
    );

    let ckpt_path = scf_out.join(ckpt_name);
    let ckpt_json: serde_json::Value =
        serde_json::from_slice(&fs::read(&ckpt_path).unwrap()).expect("parse saved checkpoint");
    assert_eq!(ckpt_json["state"]["lmax"], 1);
    assert_eq!(ckpt_json["state"]["k_mesh"], serde_json::json!([2, 2, 2]));

    let summary_json: serde_json::Value =
        serde_json::from_slice(&fs::read(scf_out.join("kkr_scf_summary.json")).unwrap()).unwrap();
    assert_eq!(summary_json["total_damping_retries"], 0);

    let prov_json: serde_json::Value =
        serde_json::from_slice(&fs::read(scf_out.join("kkr_provenance.json")).unwrap()).unwrap();
    assert_eq!(prov_json["convergence"]["total_damping_retries"], 0);
    assert!(
        prov_json["convergence"]
            .get("legacy_continuation_grid_metadata_bypassed")
            .is_none()
    );

    // 2. Tampering `lmax` or `k_mesh` inside checkpoint JSON triggers `CheckpointCorrupt`
    //    because `payload_sha256` cryptographically covers both fields.
    let mut tampered_lmax = ckpt_json.clone();
    tampered_lmax["state"]["lmax"] = serde_json::json!(2);
    let tampered_lmax_path = dir.join("tampered_lmax_ckpt.json");
    fs::write(
        &tampered_lmax_path,
        serde_json::to_vec_pretty(&tampered_lmax).unwrap(),
    )
    .unwrap();

    let tamper_dos_in = dir.join("tamper_dos.toml");
    let tamper_dos_out = dir.join("out_tamper_dos");
    fs::write(
        &tamper_dos_in,
        build_binary_post_scf_dos_toml(a, 0.6, 0.4, &tampered_lmax_path),
    )
    .unwrap();
    let run_tamper_dos = Command::new(baandi_bin())
        .args([
            "kkr",
            tamper_dos_in.to_str().unwrap(),
            "--output-dir",
            tamper_dos_out.to_str().unwrap(),
        ])
        .output()
        .expect("run post_scf_dos on tampered lmax checkpoint");
    assert!(
        !run_tamper_dos.status.success(),
        "tampered lmax checkpoint must fail closed"
    );
    let tamper_dos_err = String::from_utf8_lossy(&run_tamper_dos.stderr);
    assert!(
        tamper_dos_err.contains("SHA-256") || tamper_dos_err.contains("corrupt"),
        "expected SHA-256/corrupt error, got: {tamper_dos_err}"
    );
    assert_dir_empty(&tamper_dos_out);

    let mut tampered_kmesh = ckpt_json.clone();
    tampered_kmesh["state"]["k_mesh"] = serde_json::json!([4, 4, 4]);
    let tampered_kmesh_path = dir.join("tampered_kmesh_ckpt.json");
    fs::write(
        &tampered_kmesh_path,
        serde_json::to_vec_pretty(&tampered_kmesh).unwrap(),
    )
    .unwrap();
    let tamper_cont_in = dir.join("tamper_cont.toml");
    let tamper_cont_out = dir.join("out_tamper_cont");
    fs::write(
        &tamper_cont_in,
        build_binary_scf_toml(
            a,
            1,
            [2, 2, 2],
            0.7,
            0.3,
            25,
            1e-5,
            0.25,
            &format!(
                "continuation_checkpoint = \"{}\"",
                tampered_kmesh_path.display()
            ),
        ),
    )
    .unwrap();
    let run_tamper_cont = Command::new(baandi_bin())
        .args([
            "kkr",
            tamper_cont_in.to_str().unwrap(),
            "--output-dir",
            tamper_cont_out.to_str().unwrap(),
        ])
        .output()
        .expect("run continuation on tampered k_mesh checkpoint");
    assert!(
        !run_tamper_cont.status.success(),
        "tampered k_mesh checkpoint must fail closed"
    );
    assert_dir_empty(&tamper_cont_out);

    // 3. Persisted `lmax` or `k_mesh` mismatch on `continuation_checkpoint` ALWAYS fails closed,
    //    even when `allow_legacy_continuation_metadata = true`.
    let mismatch_lmax_in = dir.join("cont_mismatch_lmax.toml");
    let mismatch_lmax_out = dir.join("out_cont_mismatch_lmax");
    fs::write(
        &mismatch_lmax_in,
        build_binary_scf_toml(
            a,
            2,
            [2, 2, 2],
            0.7,
            0.3,
            25,
            1e-5,
            0.25,
            &format!(
                "continuation_checkpoint = \"{}\"\nallow_legacy_continuation_metadata = true",
                ckpt_path.display()
            ),
        ),
    )
    .unwrap();
    let run_mismatch_lmax = Command::new(baandi_bin())
        .args([
            "kkr",
            mismatch_lmax_in.to_str().unwrap(),
            "--output-dir",
            mismatch_lmax_out.to_str().unwrap(),
        ])
        .output()
        .expect("run continuation with lmax mismatch");
    assert!(
        !run_mismatch_lmax.status.success(),
        "continuation lmax mismatch must fail closed even with legacy bypass enabled"
    );
    let lmax_err = String::from_utf8_lossy(&run_mismatch_lmax.stderr);
    assert!(
        lmax_err.contains("lmax mismatch"),
        "expected lmax mismatch diagnostic, got: {lmax_err}"
    );
    assert_dir_empty(&mismatch_lmax_out);

    let mismatch_kmesh_in = dir.join("cont_mismatch_kmesh.toml");
    let mismatch_kmesh_out = dir.join("out_cont_mismatch_kmesh");
    fs::write(
        &mismatch_kmesh_in,
        build_binary_scf_toml(
            a,
            1,
            [4, 4, 4],
            0.7,
            0.3,
            25,
            1e-5,
            0.25,
            &format!(
                "continuation_checkpoint = \"{}\"\nallow_legacy_continuation_metadata = true",
                ckpt_path.display()
            ),
        ),
    )
    .unwrap();
    let run_mismatch_kmesh = Command::new(baandi_bin())
        .args([
            "kkr",
            mismatch_kmesh_in.to_str().unwrap(),
            "--output-dir",
            mismatch_kmesh_out.to_str().unwrap(),
        ])
        .output()
        .expect("run continuation with k_mesh mismatch");
    assert!(
        !run_mismatch_kmesh.status.success(),
        "continuation k_mesh mismatch must fail closed even with legacy bypass enabled"
    );
    let kmesh_err = String::from_utf8_lossy(&run_mismatch_kmesh.stderr);
    assert!(
        kmesh_err.contains("k_mesh mismatch"),
        "expected k_mesh mismatch diagnostic, got: {kmesh_err}"
    );
    assert_dir_empty(&mismatch_kmesh_out);

    // 4. Craft a genuine legacy v1 checkpoint (identical physics fingerprint + valid SHA-256,
    //    omitting `lmax` and `k_mesh` from `state`).
    let prepared = load_and_validate(&scf_in, Some(&scf_out)).expect("load base prepared input");
    let fp = prepared.week2_options.checkpoint_fingerprint();
    let base_store = FileTransactionalKkrStore::with_expected_fingerprint(&ckpt_path, fp.clone());
    let mut legacy_state = base_store
        .load_last_accepted()
        .expect("load converged base state")
        .expect("base checkpoint exists");
    legacy_state.lmax = None;
    legacy_state.k_mesh = None;

    let legacy_ckpt_path = dir.join("legacy_v1_ckpt.json");
    let mut legacy_store =
        FileTransactionalKkrStore::with_expected_fingerprint(&legacy_ckpt_path, fp);
    legacy_store
        .commit_accepted(&legacy_state)
        .expect("commit genuine legacy v1 checkpoint");

    let legacy_json: serde_json::Value =
        serde_json::from_slice(&fs::read(&legacy_ckpt_path).unwrap()).unwrap();
    assert!(
        legacy_json["state"].get("lmax").is_none(),
        "legacy v1 checkpoint must omit state.lmax"
    );
    assert!(
        legacy_json["state"].get("k_mesh").is_none(),
        "legacy v1 checkpoint must omit state.k_mesh"
    );

    // 4a. Legacy v1 checkpoint `resume` succeeds.
    let legacy_resume_in = dir.join("legacy_resume.toml");
    let legacy_resume_out = dir.join("out_legacy_resume");
    let legacy_resume_ckpt = dir.join("legacy_v1_resume_copy.json");
    fs::copy(&legacy_ckpt_path, &legacy_resume_ckpt).unwrap();
    fs::write(
        &legacy_resume_in,
        build_binary_scf_toml(
            a,
            1,
            [2, 2, 2],
            0.6,
            0.4,
            25,
            1e-5,
            0.25,
            &format!(
                "checkpoint_file = \"{}\"\nresume = true",
                legacy_resume_ckpt.display()
            ),
        ),
    )
    .unwrap();
    let run_legacy_resume = Command::new(baandi_bin())
        .args([
            "kkr",
            legacy_resume_in.to_str().unwrap(),
            "--output-dir",
            legacy_resume_out.to_str().unwrap(),
        ])
        .output()
        .expect("run resume on legacy v1 checkpoint");
    assert!(
        run_legacy_resume.status.success(),
        "legacy v1 checkpoint resume must remain backwards-compatible: {}",
        String::from_utf8_lossy(&run_legacy_resume.stderr)
    );

    // 4b. Legacy v1 checkpoint `mode = "post_scf_dos"` succeeds.
    let legacy_dos_in = dir.join("legacy_post_dos.toml");
    let legacy_dos_out = dir.join("out_legacy_post_dos");
    fs::write(
        &legacy_dos_in,
        build_binary_post_scf_dos_toml(a, 0.6, 0.4, &legacy_ckpt_path),
    )
    .unwrap();
    let run_legacy_dos = Command::new(baandi_bin())
        .args([
            "kkr",
            legacy_dos_in.to_str().unwrap(),
            "--output-dir",
            legacy_dos_out.to_str().unwrap(),
        ])
        .output()
        .expect("run post_scf_dos on legacy v1 checkpoint");
    assert!(
        run_legacy_dos.status.success(),
        "legacy v1 checkpoint post_scf_dos must remain backwards-compatible: {}",
        String::from_utf8_lossy(&run_legacy_dos.stderr)
    );
    assert!(legacy_dos_out.join("kkr_dos.csv").is_file());

    // 4c. Legacy v1 checkpoint `continuation_checkpoint` FAILS CLOSED by default (exit 2).
    let legacy_cont_strict_in = dir.join("legacy_cont_strict.toml");
    let legacy_cont_strict_out = dir.join("out_legacy_cont_strict");
    fs::write(
        &legacy_cont_strict_in,
        build_binary_scf_toml(
            a,
            1,
            [2, 2, 2],
            0.7,
            0.3,
            25,
            1e-5,
            0.25,
            &format!(
                "continuation_checkpoint = \"{}\"",
                legacy_ckpt_path.display()
            ),
        ),
    )
    .unwrap();
    let run_legacy_strict = Command::new(baandi_bin())
        .args([
            "kkr",
            legacy_cont_strict_in.to_str().unwrap(),
            "--output-dir",
            legacy_cont_strict_out.to_str().unwrap(),
        ])
        .output()
        .expect("run strict continuation on legacy v1 checkpoint");
    assert_eq!(
        run_legacy_strict.status.code(),
        Some(2),
        "strict continuation on legacy v1 checkpoint must exit 2; stderr: {}",
        String::from_utf8_lossy(&run_legacy_strict.stderr)
    );
    assert_dir_empty(&legacy_cont_strict_out);

    // 4d. Legacy v1 checkpoint `continuation_checkpoint` with explicit opt-in succeeds and
    //     records `legacy_continuation_grid_metadata_bypassed = true` in provenance.
    let legacy_cont_optin_in = dir.join("legacy_cont_optin.toml");
    let legacy_cont_optin_out = dir.join("out_legacy_cont_optin");
    let next_ckpt_name = "continued_from_legacy_ckpt.json";
    fs::write(
        &legacy_cont_optin_in,
        build_binary_scf_toml(
            a,
            1,
            [2, 2, 2],
            0.7,
            0.3,
            25,
            1e-5,
            0.25,
            &format!(
                "checkpoint_file = \"{next_ckpt_name}\"\ncontinuation_checkpoint = \"{}\"\nallow_legacy_continuation_metadata = true",
                legacy_ckpt_path.display()
            ),
        ),
    )
    .unwrap();
    let run_legacy_optin = Command::new(baandi_bin())
        .args([
            "kkr",
            legacy_cont_optin_in.to_str().unwrap(),
            "--output-dir",
            legacy_cont_optin_out.to_str().unwrap(),
        ])
        .output()
        .expect("run opt-in legacy continuation");
    assert!(
        run_legacy_optin.status.success(),
        "opt-in legacy continuation must succeed: {}",
        String::from_utf8_lossy(&run_legacy_optin.stderr)
    );
    let optin_prov: serde_json::Value = serde_json::from_slice(
        &fs::read(legacy_cont_optin_out.join("kkr_provenance.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        optin_prov["convergence"]["legacy_continuation_grid_metadata_bypassed"],
        true
    );
    let next_ckpt_json: serde_json::Value =
        serde_json::from_slice(&fs::read(legacy_cont_optin_out.join(next_ckpt_name)).unwrap())
            .unwrap();
    assert_eq!(next_ckpt_json["state"]["lmax"], 1);
    assert_eq!(
        next_ckpt_json["state"]["k_mesh"],
        serde_json::json!([2, 2, 2])
    );

    let _ = fs::remove_dir_all(&dir);
}

struct SpikeThenRecoverEvaluator {
    base_beta: f64,
    active_beta: f64,
    rollbacks: usize,
}

impl KkrScfStepEvaluator for SpikeThenRecoverEvaluator {
    fn evaluate_step(
        &mut self,
        iteration: usize,
        current: &KkrScfAcceptedState,
    ) -> Result<KkrScfStepProposal, KkrScfError> {
        let mut next = current.clone();
        next.iteration = iteration;
        next.lmax = current.lmax;
        next.k_mesh = current.k_mesh;
        if self.active_beta > 0.3 {
            // Trigger fail-closed FermiLevelSpike (> 2.0 Ha) on undamped trial.
            next.e_fermi_ha = current.e_fermi_ha + 5.0;
            next.total_energy_ha = current.total_energy_ha - 1.0;
            next.residuals = KkrScfResiduals {
                energy_diff_ha: Some(1.0),
                charge_neutrality_err: 0.0,
                density_rms: 1e-2,
                potential_rms_ha: 1e-2,
                max_cpa_t_residual: 0.0,
                max_cpa_tau_residual: 0.0,
            };
            next.converged = false;
        } else {
            // Damped trial converges cleanly with tiny ΔE_F.
            next.e_fermi_ha = current.e_fermi_ha + 1e-5;
            next.total_energy_ha = current.total_energy_ha - 1e-8;
            for comp in &mut next.components {
                comp.v_out_ha = comp.v_in_ha.clone();
                comp.valence_electrons = comp.atomic_number_z - comp.core_electrons;
            }
            next.residuals = KkrScfResiduals {
                energy_diff_ha: Some(1e-8),
                charge_neutrality_err: 0.0,
                density_rms: 1e-9,
                potential_rms_ha: 1e-9,
                max_cpa_t_residual: 0.0,
                max_cpa_tau_residual: 0.0,
            };
            next.converged = true;
        }
        Ok(KkrScfStepProposal {
            next_state: next,
            cpa_summary: CpaContourSummary::pure_metal(),
        })
    }

    fn rollback_to_accepted(&mut self, _accepted: &KkrScfAcceptedState) {
        self.rollbacks += 1;
    }

    fn set_mixing_beta_override(&mut self, beta: Option<f64>) -> Result<(), KkrScfError> {
        self.active_beta = beta.unwrap_or(self.base_beta);
        Ok(())
    }

    fn current_mixing_beta(&self) -> Option<f64> {
        Some(self.active_beta)
    }
}

struct MockDriverRecoveryBackend {
    base_beta: f64,
    rollbacks: usize,
}

impl KkrScfBackend for MockDriverRecoveryBackend {
    fn run_scf(
        &mut self,
        request: KkrScfExecutionRequest<'_>,
    ) -> Result<KkrScfOutcome, KkrScfError> {
        let driver = KkrScfDriver::new(request.scf.tolerances, request.scf.resume)?
            .with_anomaly_config(request.scf.anomaly_config)?
            .with_damping_retry_config(request.scf.damping_retry)?;
        let fp = request.prepared.week2_options.checkpoint_fingerprint();
        let ckpt_path = request
            .scf
            .checkpoint_file
            .clone()
            .unwrap_or_else(|| request.output_dir.join("kkr_scf_checkpoint.json"));
        let mut store = FileTransactionalKkrStore::with_expected_fingerprint(ckpt_path, fp);
        let mut eval = SpikeThenRecoverEvaluator {
            base_beta: self.base_beta,
            active_beta: self.base_beta,
            rollbacks: 0,
        };
        let outcome = driver.run(request.initial_state, &mut eval, &mut store)?;
        self.rollbacks = eval.rollbacks;
        Ok(outcome)
    }
}

#[test]
fn p2_default_parity_anomaly_guards_and_damping_retry_controls() {
    let dir = fresh_temp_dir("anomaly-retry");
    let r_ws = 2.4_f64;
    let a = fcc_a_for_r_ws(r_ws);
    let r_bohr = log_mesh(1e-5, r_ws, 61);
    write_screened_coulomb_potential(&dir.join("pot_a.csv"), &r_bohr, 4.0, 1.65, 0.15);
    write_screened_coulomb_potential(&dir.join("pot_b.csv"), &r_bohr, 4.0, 1.95, 0.15);
    write_zero_core_density(&dir.join("core_zero.csv"), &r_bohr);

    // 1. Default (`max_damping_retries` omitted) vs explicit `max_damping_retries = 0`:
    //    bit-identical checkpoint SHA-256 and final-state SHA-256.
    let def_in = dir.join("scf_default.toml");
    let def_out = dir.join("out_default");
    fs::write(
        &def_in,
        build_binary_scf_toml(
            a,
            1,
            [2, 2, 2],
            0.6,
            0.4,
            25,
            1e-5,
            0.25,
            "checkpoint_file = \"ckpt.json\"",
        ),
    )
    .unwrap();
    let run_def = Command::new(baandi_bin())
        .args([
            "kkr",
            def_in.to_str().unwrap(),
            "--output-dir",
            def_out.to_str().unwrap(),
        ])
        .output()
        .expect("run default binary SCF");
    assert!(
        run_def.status.success(),
        "default SCF failed: {}",
        String::from_utf8_lossy(&run_def.stderr)
    );

    let zero_in = dir.join("scf_zero_retries.toml");
    let zero_out = dir.join("out_zero_retries");
    fs::write(
        &zero_in,
        build_binary_scf_toml(
            a,
            1,
            [2, 2, 2],
            0.6,
            0.4,
            25,
            1e-5,
            0.25,
            "checkpoint_file = \"ckpt.json\"\nmax_damping_retries = 0",
        ),
    )
    .unwrap();
    let run_zero = Command::new(baandi_bin())
        .args([
            "kkr",
            zero_in.to_str().unwrap(),
            "--output-dir",
            zero_out.to_str().unwrap(),
        ])
        .output()
        .expect("run zero-retry binary SCF");
    assert!(
        run_zero.status.success(),
        "explicit zero-retry SCF failed: {}",
        String::from_utf8_lossy(&run_zero.stderr)
    );

    assert_eq!(
        sha256_hex(&fs::read(def_out.join("ckpt.json")).unwrap()),
        sha256_hex(&fs::read(zero_out.join("ckpt.json")).unwrap()),
        "default and explicit max_damping_retries=0 checkpoints must be bit-identical"
    );
    let mut def_final_state: serde_json::Value =
        serde_json::from_slice(&fs::read(def_out.join("kkr_scf_final_state.json")).unwrap())
            .unwrap();
    let mut zero_final_state: serde_json::Value =
        serde_json::from_slice(&fs::read(zero_out.join("kkr_scf_final_state.json")).unwrap())
            .unwrap();
    // Normalize ONLY `input_sha256` (which hashes the input TOML differing by the explicit
    // `max_damping_retries = 0` line) to verify every physics/checkpoint/residual field is
    // bit-for-bit identical.
    def_final_state["input_sha256"] = serde_json::Value::String("NORMALIZED".into());
    zero_final_state["input_sha256"] = serde_json::Value::String("NORMALIZED".into());
    assert_eq!(
        sha256_hex(&serde_json::to_vec(&def_final_state).unwrap()),
        sha256_hex(&serde_json::to_vec(&zero_final_state).unwrap()),
        "default and explicit max_damping_retries=0 final-state physics payloads must be bit-identical"
    );

    // 2. Commit a valid last-good iteration-1 checkpoint (`NotConverged` at max_iterations=1),
    //    then trigger fail-closed `FermiLevelSpike` on resume (both `max_damping_retries = 0`
    //    and exhausted `max_damping_retries = 2`): must exit 3, leave checkpoint SHA-256
    //    bit-identical, and write ZERO final output artifacts.
    let step1_ckpt = dir.join("step1_ckpt.json");
    let step1_in = dir.join("scf_step1.toml");
    let step1_out = dir.join("out_step1");
    fs::write(
        &step1_in,
        build_binary_scf_toml(
            a,
            1,
            [2, 2, 2],
            0.6,
            0.4,
            1,
            1e-14,
            0.25,
            &format!("checkpoint_file = \"{}\"", step1_ckpt.display()),
        ),
    )
    .unwrap();
    let run_step1 = Command::new(baandi_bin())
        .args([
            "kkr",
            step1_in.to_str().unwrap(),
            "--output-dir",
            step1_out.to_str().unwrap(),
        ])
        .output()
        .expect("run 1-step SCF");
    assert_eq!(run_step1.status.code(), Some(3), "1-step SCF hits iter cap");
    assert!(step1_ckpt.is_file(), "step 1 accepted checkpoint committed");
    let step1_sha = sha256_hex(&fs::read(&step1_ckpt).unwrap());

    for (tag, retry_budget) in [("no_retry", 0usize), ("exhaust_retry", 2usize)] {
        let abort_in = dir.join(format!("scf_spike_{tag}.toml"));
        let abort_out = dir.join(format!("out_spike_{tag}"));
        fs::write(
            &abort_in,
            build_binary_scf_toml(
                a,
                1,
                [2, 2, 2],
                0.6,
                0.4,
                5,
                1e-14,
                0.25,
                &format!(
                    "checkpoint_file = \"{}\"\nresume = true\nmax_e_fermi_step_ha = 1e-12\nmax_damping_retries = {retry_budget}\ndamping_retry_factor = 0.5\nmin_mixing_beta = 1e-3",
                    step1_ckpt.display()
                ),
            ),
        )
        .unwrap();
        let run_abort = Command::new(baandi_bin())
            .args([
                "kkr",
                abort_in.to_str().unwrap(),
                "--output-dir",
                abort_out.to_str().unwrap(),
            ])
            .output()
            .expect("run tight ΔE_F guard");
        assert_eq!(
            run_abort.status.code(),
            Some(3),
            "ΔE_F guard ({tag}) must exit 3; stderr: {}",
            String::from_utf8_lossy(&run_abort.stderr)
        );
        let abort_err = String::from_utf8_lossy(&run_abort.stderr);
        assert!(
            abort_err.contains("Fermi-level spike"),
            "expected FermiLevelSpike message ({tag}), got: {abort_err}"
        );
        assert_eq!(
            sha256_hex(&fs::read(&step1_ckpt).unwrap()),
            step1_sha,
            "last-good checkpoint SHA-256 must remain bit-identical after aborted step ({tag})"
        );
        assert_dir_empty(&abort_out);
    }

    // 3. Invalid P2 `[scf]` knob values fail closed with exit 2 and ZERO output artifacts.
    for (tag, bad_line) in [
        ("bad_factor_one", "damping_retry_factor = 1.0"),
        ("bad_min_beta_zero", "min_mixing_beta = 0.0"),
        ("bad_ef_step_zero", "max_e_fermi_step_ha = 0.0"),
        ("bad_val_jump_neg", "max_species_valence_jump = -0.1"),
    ] {
        let bad_in = dir.join(format!("scf_{tag}.toml"));
        let bad_out = dir.join(format!("out_{tag}"));
        fs::write(
            &bad_in,
            build_binary_scf_toml(a, 1, [2, 2, 2], 0.6, 0.4, 5, 1e-5, 0.25, bad_line),
        )
        .unwrap();
        let run_bad = Command::new(baandi_bin())
            .args([
                "kkr",
                bad_in.to_str().unwrap(),
                "--output-dir",
                bad_out.to_str().unwrap(),
            ])
            .output()
            .expect("run invalid P2 config");
        assert_eq!(
            run_bad.status.code(),
            Some(2),
            "invalid P2 config '{tag}' must exit 2; stderr: {}",
            String::from_utf8_lossy(&run_bad.stderr)
        );
        assert_dir_empty(&bad_out);
    }

    // 4. Deterministic bounded retry recovery through `execute_kkr_with_scf_backend` +
    //    `KkrScfDriver` + `FileTransactionalKkrStore`: initial beta=0.5 spikes ΔE_F,
    //    driver rolls back and retries at damped beta=0.25, converges cleanly, commits
    //    checkpoint with persisted lmax/k_mesh, and records retry telemetry in summary & provenance.
    let recover_in = dir.join("scf_recover.toml");
    let recover_out = dir.join("out_recover");
    fs::write(
        &recover_in,
        build_binary_scf_toml(
            a,
            1,
            [2, 2, 2],
            0.6,
            0.4,
            5,
            1e-5,
            0.5,
            "checkpoint_file = \"recover_ckpt.json\"\nmax_damping_retries = 2\ndamping_retry_factor = 0.5\nmin_mixing_beta = 1e-3\nmax_e_fermi_step_ha = 2.0",
        ),
    )
    .unwrap();
    let mut mock_backend = MockDriverRecoveryBackend {
        base_beta: 0.5,
        rollbacks: 0,
    };
    let summary =
        execute_kkr_with_scf_backend(&recover_in, Some(&recover_out), false, &mut mock_backend)
            .expect("bounded damping retry should recover deterministically");
    assert_eq!(summary.scf_iterations, Some(1));
    assert_eq!(mock_backend.rollbacks, 1);

    let rec_summary: serde_json::Value =
        serde_json::from_slice(&fs::read(recover_out.join("kkr_scf_summary.json")).unwrap())
            .unwrap();
    assert_eq!(rec_summary["total_damping_retries"], 1);
    assert_eq!(rec_summary["history"][0]["damping_retries"], 1);
    assert!(
        (rec_summary["history"][0]["effective_mixing_beta"]
            .as_f64()
            .unwrap()
            - 0.25)
            .abs()
            < 1e-12
    );

    let rec_prov: serde_json::Value =
        serde_json::from_slice(&fs::read(recover_out.join("kkr_provenance.json")).unwrap())
            .unwrap();
    assert_eq!(rec_prov["convergence"]["total_damping_retries"], 1);

    let rec_ckpt: serde_json::Value =
        serde_json::from_slice(&fs::read(recover_out.join("recover_ckpt.json")).unwrap()).unwrap();
    assert_eq!(rec_ckpt["state"]["lmax"], 1);
    assert_eq!(rec_ckpt["state"]["k_mesh"], serde_json::json!([2, 2, 2]));
    assert_eq!(rec_ckpt["state"]["converged"], true);

    let _ = fs::remove_dir_all(&dir);
}
