//! Targeted CLI wiring audit tests for `exp/kkr-w2-audit-cli` (Issue #221).
//!
//! Invokes the real `baandi kkr` binary on synthetic fixtures only (zero real alloys)
//! to establish positive CLI evidence for:
//! 1. All-disabled Week-1 CLI bit-exact parity (`to_bits()`),
//! 2. One-switch CLI XC delta (`lda_pz81` vs `lda_vwn5` vs `lda_vwn_rpa`),
//! 3. All-on synthetic binary CLI convergence (`scalar_relativistic` + `dirac_live` +
//!    `lda_vwn5` + `screened_impurity_asa`) with checkpoint SHA-256 & `physics_fingerprint`
//!    verification and fail-closed `beta_scr` mismatch guard.

use std::f64::consts::PI;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use dft_cli::kkr::output::sha256_hex;
use dft_cli::kkr_checkpoint::FileTransactionalKkrStore;
use dft_physics::kkr::cpa_electrostatics::CpaElectrostaticsModel;
use dft_physics::kkr::dirac_core::{DiracCoreSolverConfig, DiracCoreStateSpec};
use dft_physics::kkr::scalar_rel::ValenceRelativityMode;
use dft_physics::kkr::scf_contract::KkrScfCheckpointStore;
use dft_physics::kkr::vwn::KkrXcFunctional;
use dft_physics::kkr::w2_contract::{KkrCoreUpdateMode, KkrWeek2PhysicsOptions};

static AUDIT_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

fn fresh_temp_dir(tag: &str) -> PathBuf {
    let seq = AUDIT_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "baandi-kkr-w2-cli-audit-{tag}-{}-{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp audit dir");
    dir
}

fn baandi_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_baandi"))
}

fn fcc_a_for_r_ws(r_ws: f64) -> f64 {
    ((16.0 * PI) / 3.0).cbrt() * r_ws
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
    let r_ws = *r_bohr.last().expect("non-empty mesh");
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
    fs::write(path, csv).expect("write core csv");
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

fn assert_f64_bits_eq(lhs: f64, rhs: f64, label: &str) {
    assert_eq!(
        lhs.to_bits(),
        rhs.to_bits(),
        "bit-exact mismatch on {label}: {lhs:.17e} (0x{:016x}) vs {rhs:.17e} (0x{:016x})",
        lhs.to_bits(),
        rhs.to_bits()
    );
}

#[test]
fn audit_all_disabled_week1_cli_bit_exact_parity() {
    let dir = fresh_temp_dir("week1-bit-parity");
    let r_ws = 2.5_f64;
    let a = fcc_a_for_r_ws(r_ws);
    let r_bohr = log_mesh(1e-4, r_ws, 45);
    write_screened_coulomb_potential(&dir.join("pot.csv"), &r_bohr, 1.0, 1.4, 0.10);
    write_zero_core_density(&dir.join("core.csv"), &r_bohr);

    let make_toml = |extra_kkr: &str, extra_scf: &str, extra_tail: &str| {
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
{extra_kkr}

[k_mesh]
grid = [2, 2, 2]
symmetry = "fcc_oh"

[[components]]
label = "M1"
concentration = 1.0
potential_csv = "pot.csv"
atomic_number = 1.0
core_electrons = 0.0
core_density_csv = "core.csv"

[scf]
allow_experimental = true
max_iterations = 25
energy_tol = 1e-6
charge_tol = 1e-8
potential_rms_tol = 1e-5
cpa_tol = 1e-10
contour_e_bot = -1.5
contour_points = 10
contour_min_imag = 0.005
{extra_scf}

[scf.mixing]
scheme = "anderson"
beta = 0.25
history = 5

{extra_tail}
"#
        )
    };

    let in_omitted = dir.join("omitted.toml");
    let in_explicit = dir.join("explicit_defaults.toml");
    let out_omitted = dir.join("out_omitted");
    let out_explicit = dir.join("out_explicit");

    fs::write(&in_omitted, make_toml("", "", "")).unwrap();
    fs::write(
        &in_explicit,
        make_toml(
            "valence_relativity = \"non_relativistic\"\nxc_functional = \"lda_pz81\"",
            "core_mode = \"frozen\"",
            "[scf.electrostatics]\nmodel = \"none\"",
        ),
    )
    .unwrap();

    for (in_p, out_p, tag) in [
        (&in_omitted, &out_omitted, "omitted"),
        (&in_explicit, &out_explicit, "explicit_defaults"),
    ] {
        let out = Command::new(baandi_bin())
            .args([
                "kkr",
                in_p.to_str().unwrap(),
                "--output-dir",
                out_p.to_str().unwrap(),
            ])
            .output()
            .expect("run week1 parity");
        assert!(
            out.status.success(),
            "{tag} run failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let s_a: serde_json::Value =
        serde_json::from_slice(&fs::read(out_omitted.join("kkr_scf_summary.json")).unwrap())
            .unwrap();
    let s_b: serde_json::Value =
        serde_json::from_slice(&fs::read(out_explicit.join("kkr_scf_summary.json")).unwrap())
            .unwrap();

    assert_eq!(s_a["converged"], true);
    assert_eq!(s_b["converged"], true);
    assert_eq!(s_a["iteration"], s_b["iteration"]);
    assert_f64_bits_eq(
        s_a["total_energy_ha"].as_f64().unwrap(),
        s_b["total_energy_ha"].as_f64().unwrap(),
        "total_energy_ha",
    );
    assert_f64_bits_eq(
        s_a["e_fermi_ha"].as_f64().unwrap(),
        s_b["e_fermi_ha"].as_f64().unwrap(),
        "e_fermi_ha",
    );
    assert_f64_bits_eq(
        s_a["v_mtz_ha"].as_f64().unwrap(),
        s_b["v_mtz_ha"].as_f64().unwrap(),
        "v_mtz_ha",
    );

    let h_a = s_a["history"].as_array().unwrap();
    let h_b = s_b["history"].as_array().unwrap();
    assert_eq!(h_a.len(), h_b.len());
    for (idx, (ra, rb)) in h_a.iter().zip(h_b.iter()).enumerate() {
        assert_eq!(ra["iteration"], rb["iteration"]);
        for key in [
            "e_fermi_ha",
            "total_energy_ha",
            "charge_neutrality_err",
            "density_rms",
            "potential_rms_ha",
            "max_cpa_t_residual",
            "max_cpa_tau_residual",
        ] {
            assert_f64_bits_eq(
                ra[key].as_f64().unwrap(),
                rb[key].as_f64().unwrap(),
                &format!("history[{idx}].{key}"),
            );
        }
        assert_eq!(
            ra["energy_diff_ha"].as_f64().map(f64::to_bits),
            rb["energy_diff_ha"].as_f64().map(f64::to_bits),
            "bit mismatch on history[{idx}].energy_diff_ha"
        );
    }

    assert_eq!(
        s_a["physics_execution_audit"],
        s_b["physics_execution_audit"]
    );
    println!(
        "CLI_WEEK1_BIT_PARITY_PASS iters={} E_tot={:.12} E_F={:.12}",
        s_a["iteration"],
        s_a["total_energy_ha"].as_f64().unwrap(),
        s_a["e_fermi_ha"].as_f64().unwrap()
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn audit_one_switch_cli_xc_delta_pz81_vwn5_vwn_rpa() {
    let dir = fresh_temp_dir("xc-one-switch");
    let r_ws = 2.5_f64;
    let a = fcc_a_for_r_ws(r_ws);
    let r_bohr = log_mesh(1e-4, r_ws, 45);
    write_screened_coulomb_potential(&dir.join("pot.csv"), &r_bohr, 1.0, 1.4, 0.10);
    write_zero_core_density(&dir.join("core.csv"), &r_bohr);

    let run_xc = |xc: &str| -> (f64, serde_json::Value) {
        let in_p = dir.join(format!("in_{xc}.toml"));
        let out_p = dir.join(format!("out_{xc}"));
        fs::write(
            &in_p,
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
xc_functional = "{xc}"
[k_mesh]
grid = [2, 2, 2]
symmetry = "fcc_oh"
[[components]]
label = "M1"
concentration = 1.0
potential_csv = "pot.csv"
atomic_number = 1.0
core_electrons = 0.0
core_density_csv = "core.csv"
[scf]
allow_experimental = true
max_iterations = 25
energy_tol = 1e-6
charge_tol = 1e-8
potential_rms_tol = 1e-5
cpa_tol = 1e-10
contour_e_bot = -1.5
contour_points = 10
contour_min_imag = 0.005
[scf.mixing]
scheme = "anderson"
beta = 0.25
history = 5
"#
            ),
        )
        .unwrap();

        let out = Command::new(baandi_bin())
            .args([
                "kkr",
                in_p.to_str().unwrap(),
                "--output-dir",
                out_p.to_str().unwrap(),
            ])
            .output()
            .expect("run xc switch");
        assert!(
            out.status.success(),
            "XC={xc} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let prov: serde_json::Value =
            serde_json::from_slice(&fs::read(out_p.join("kkr_provenance.json")).unwrap()).unwrap();
        assert_eq!(prov["convergence"]["converged"], true);
        assert_eq!(
            prov["physics_execution_audit"]["xc_functional_executed"],
            xc
        );
        let e = prov["convergence"]["total_energy_ha"].as_f64().unwrap();
        (e, prov)
    };

    let (e_pz, p_pz) = run_xc("lda_pz81");
    let (e_vwn5, p_vwn5) = run_xc("lda_vwn5");
    let (e_rpa, p_rpa) = run_xc("lda_vwn_rpa");

    assert!(p_pz["physics_execution_audit"]["vwn_variant_executed"].is_null());
    assert_eq!(
        p_vwn5["physics_execution_audit"]["vwn_variant_executed"],
        "vwn5"
    );
    assert_eq!(
        p_rpa["physics_execution_audit"]["vwn_variant_executed"],
        "vwn_rpa"
    );
    assert!(
        e_rpa < e_pz,
        "expected E_VWN_RPA ({e_rpa}) < E_PZ81 ({e_pz})"
    );
    assert!(
        (e_vwn5 - e_pz).abs() > 1e-5,
        "expected distinct E_VWN5 ({e_vwn5}) vs E_PZ81 ({e_pz})"
    );
    assert!(
        (e_rpa - e_vwn5).abs() > 1e-3,
        "expected distinct E_VWN_RPA ({e_rpa}) vs E_VWN5 ({e_vwn5})"
    );
    println!("CLI_XC_ONE_SWITCH_PASS E_PZ81={e_pz:.8} E_VWN5={e_vwn5:.8} E_VWN_RPA={e_rpa:.8}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn audit_all_on_synthetic_binary_cli_convergence_and_checkpoint_integrity() {
    let dir = fresh_temp_dir("all-on-binary");
    let r_ws = 2.4_f64;
    let a = fcc_a_for_r_ws(r_ws);
    let r_bohr = log_mesh(1e-5, r_ws, 101);
    write_screened_coulomb_potential(&dir.join("pot_a.csv"), &r_bohr, 4.0, 1.8, 0.15);
    write_screened_coulomb_potential(&dir.join("pot_b.csv"), &r_bohr, 4.25, 1.9, 0.15);
    write_zero_core_density(&dir.join("core_zero.csv"), &r_bohr);

    let make_toml = |beta_scr: f64, ckpt: &str, resume: bool| {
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
valence_relativity = "scalar_relativistic"
xc_functional = "lda_vwn5"

[k_mesh]
grid = [2, 2, 2]
symmetry = "fcc_oh"

[[components]]
label = "A"
concentration = 0.6
potential_csv = "pot_a.csv"
atomic_number = 4.0
core_electrons = 2.0
core_density_csv = "core_zero.csv"
core_shells = ["1s1/2"]

[[components]]
label = "B"
concentration = 0.4
potential_csv = "pot_b.csv"
atomic_number = 4.25
core_electrons = 2.0
core_density_csv = "core_zero.csv"
core_shells = ["1s1/2"]

[cpa]
allow_experimental = true
max_iterations = 200
tolerance = 1e-10
mixing_alpha = 0.5
enforce_causality = true

[scf]
allow_experimental = true
max_iterations = 30
energy_tol = 1e-6
charge_tol = 1e-8
potential_rms_tol = 1e-5
cpa_tol = 1e-8
contour_e_bot = -1.2
contour_points = 10
contour_min_imag = 0.005
core_mode = "dirac_live"
checkpoint_file = "{ckpt}"
resume = {resume}

[scf.mixing]
scheme = "anderson"
beta = 0.25
history = 5

[scf.electrostatics]
model = "screened_impurity_asa"
beta_scr = {beta_scr}
"#
        )
    };

    // 1. Fresh all-on synthetic binary SCF run.
    let in_fresh = dir.join("all_on_fresh.toml");
    let out_fresh = dir.join("out_fresh");
    fs::write(&in_fresh, make_toml(0.7, "all_on_ckpt.json", false)).unwrap();

    let run1 = Command::new(baandi_bin())
        .args([
            "kkr",
            in_fresh.to_str().unwrap(),
            "--output-dir",
            out_fresh.to_str().unwrap(),
        ])
        .output()
        .expect("run all-on binary SCF");
    assert!(
        run1.status.success(),
        "all-on binary SCF failed: {}",
        String::from_utf8_lossy(&run1.stderr)
    );

    let scf_bytes = fs::read(out_fresh.join("kkr_scf_summary.json")).unwrap();
    let scf_json: serde_json::Value = serde_json::from_slice(&scf_bytes).unwrap();
    let prov_json: serde_json::Value =
        serde_json::from_slice(&fs::read(out_fresh.join("kkr_provenance.json")).unwrap()).unwrap();

    assert_eq!(scf_json["converged"], true);
    assert_eq!(prov_json["convergence"]["converged"], true);
    let dq_global = prov_json["convergence"]["charge_neutrality_err"]
        .as_f64()
        .unwrap();
    assert!(
        dq_global < 1e-8,
        "global neutrality error too large: {dq_global:.3e}"
    );

    // SHA-256 provenance verification.
    assert_eq!(
        prov_json["input_sha256"].as_str().unwrap(),
        sha256_hex(&fs::read(&in_fresh).unwrap())
    );
    assert_eq!(
        prov_json["output_sha256s"]["kkr_scf_summary.json"]
            .as_str()
            .unwrap(),
        sha256_hex(&scf_bytes)
    );
    assert_eq!(
        prov_json["potential_sha256s"][0]["sha256"]
            .as_str()
            .unwrap(),
        sha256_hex(&fs::read(dir.join("pot_a.csv")).unwrap())
    );
    assert_eq!(
        prov_json["potential_sha256s"][1]["sha256"]
            .as_str()
            .unwrap(),
        sha256_hex(&fs::read(dir.join("pot_b.csv")).unwrap())
    );

    // Verify ALL 4 physics execution audit flags simultaneously in both JSON artifacts.
    let mut e1s_a = 0.0;
    let mut e1s_b = 0.0;
    let mut e_m = 0.0;
    let mut dq_a = 0.0;
    let mut dq_b = 0.0;
    for doc in [&scf_json, &prov_json] {
        let audit = &doc["physics_execution_audit"];
        assert_eq!(audit["valence_relativity_executed"], "scalar_relativistic");
        assert_eq!(audit["xc_functional_executed"], "lda_vwn5");
        assert_eq!(audit["vwn_variant_executed"], "vwn5");
        assert_eq!(audit["core_mode_executed"], "dirac_live");
        assert_eq!(audit["core_shells_solved"], 2);
        e1s_a = audit["component_core_eigenvalues"][0][0]["eigenvalue_ha"]
            .as_f64()
            .unwrap();
        e1s_b = audit["component_core_eigenvalues"][1][0]["eigenvalue_ha"]
            .as_f64()
            .unwrap();
        assert!(e1s_a.is_finite() && e1s_a < -3.0);
        assert!(e1s_b.is_finite() && e1s_b < e1s_a);
        assert_eq!(audit["electrostatics_executed"], "screened_impurity_asa");
        e_m = audit["madelung_energy_ha"].as_f64().unwrap();
        assert!(
            e_m < -1e-5,
            "expected stabilizing Madelung energy < -1e-5 Ha, got {e_m:.6e}"
        );
        let dqs = audit["component_delta_q"].as_array().unwrap();
        dq_a = dqs[0].as_f64().unwrap();
        dq_b = dqs[1].as_f64().unwrap();
        assert!(
            dq_a * dq_b < 0.0,
            "expected opposing component charges, got ({dq_a:.6e}, {dq_b:.6e})"
        );
        let shifts = audit["component_madelung_shifts_ha"].as_array().unwrap();
        let mean_shift = 0.6 * shifts[0].as_f64().unwrap() + 0.4 * shifts[1].as_f64().unwrap();
        assert!(
            mean_shift.abs() < 1e-11,
            "weighted mean Madelung shift must vanish, got {mean_shift:.3e}"
        );
    }

    // Verify on-disk checkpoint SHA-256 + physics_fingerprint via FileTransactionalKkrStore.
    let ckpt_path = out_fresh.join("all_on_ckpt.json");
    assert!(ckpt_path.is_file());
    let ckpt_sha = sha256_hex(&fs::read(&ckpt_path).unwrap());
    let ckpt_raw: serde_json::Value =
        serde_json::from_slice(&fs::read(&ckpt_path).unwrap()).unwrap();
    assert!(ckpt_raw["payload_sha256"].is_string());
    assert!(ckpt_raw["physics_fingerprint_sha256"].is_string());
    assert_eq!(ckpt_raw["physics_fingerprint"]["beta_scr"], 0.7);

    let spec_1s = DiracCoreStateSpec::new(1, -1).unwrap();
    let expected_w2 = KkrWeek2PhysicsOptions {
        valence_relativity: ValenceRelativityMode::scalar_relativistic_codata(),
        xc_functional: KkrXcFunctional::LdaVwn5,
        core_update: KkrCoreUpdateMode::LiveCore {
            solver: DiracCoreSolverConfig::fully_relativistic(),
            component_shells: vec![vec![spec_1s], vec![spec_1s]],
        },
        electrostatics: CpaElectrostaticsModel::ScreenedImpurityAsa { beta_scr: 0.7 },
        ..KkrWeek2PhysicsOptions::week1_default()
    };
    let store = FileTransactionalKkrStore::with_expected_fingerprint(
        &ckpt_path,
        expected_w2.checkpoint_fingerprint(),
    );
    let loaded_state = store
        .load_last_accepted()
        .expect("verified checkpoint load")
        .expect("state present");
    assert!(loaded_state.converged);
    let fresh_iter = scf_json["iteration"].as_u64().unwrap();
    assert_eq!(loaded_state.iteration as u64, fresh_iter);

    // 2. Compatible resume (beta_scr = 0.7) succeeds.
    let in_resume_ok = dir.join("all_on_resume_ok.toml");
    let out_resume_ok = dir.join("out_resume_ok");
    fs::write(
        &in_resume_ok,
        make_toml(0.7, ckpt_path.to_str().unwrap(), true),
    )
    .unwrap();
    let run2 = Command::new(baandi_bin())
        .args([
            "kkr",
            in_resume_ok.to_str().unwrap(),
            "--output-dir",
            out_resume_ok.to_str().unwrap(),
        ])
        .output()
        .expect("run compatible resume");
    assert!(
        run2.status.success(),
        "compatible resume failed: {}",
        String::from_utf8_lossy(&run2.stderr)
    );
    let res_json: serde_json::Value =
        serde_json::from_slice(&fs::read(out_resume_ok.join("kkr_scf_summary.json")).unwrap())
            .unwrap();
    assert_eq!(res_json["converged"], true);
    assert_eq!(res_json["resumed_from_iteration"], fresh_iter);

    // 3. Mismatched beta_scr = 0.5 resume FAILS CLOSED with zero good-result artifacts & intact checkpoint.
    let in_resume_bad = dir.join("all_on_resume_bad_beta.toml");
    let out_resume_bad = dir.join("out_resume_bad_beta");
    fs::write(
        &in_resume_bad,
        make_toml(0.5, ckpt_path.to_str().unwrap(), true),
    )
    .unwrap();
    let run3 = Command::new(baandi_bin())
        .args([
            "kkr",
            in_resume_bad.to_str().unwrap(),
            "--output-dir",
            out_resume_bad.to_str().unwrap(),
        ])
        .output()
        .expect("run mismatched beta_scr resume");
    assert!(
        !run3.status.success(),
        "mismatched beta_scr resume unexpectedly succeeded"
    );
    let stderr = String::from_utf8_lossy(&run3.stderr);
    assert!(
        stderr.contains("checkpoint corrupt or incompatible"),
        "expected CheckpointCorrupt stderr, got: {stderr}"
    );
    assert_dir_empty(&out_resume_bad);
    assert_eq!(
        sha256_hex(&fs::read(&ckpt_path).unwrap()),
        ckpt_sha,
        "checkpoint file must stay bit-for-bit intact after failed resume"
    );

    println!(
        "CLI_ALL_ON_BINARY_PASS iters={fresh_iter} E_tot={:.8} E_1s_A={e1s_a:.6} E_1s_B={e1s_b:.6} E_M={e_m:.6e} dQ=({dq_a:.5}, {dq_b:.5})",
        scf_json["total_energy_ha"].as_f64().unwrap()
    );

    let _ = fs::remove_dir_all(&dir);
}
