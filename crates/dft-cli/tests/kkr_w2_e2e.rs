//! End-to-end live binary (`baandi kkr`) tests for Week-2 opt-in physics wiring
//! (Issue #221, `exp/kkr-w2-wired`).
//!
//! Invokes the REAL compiled `baandi` CLI binary on synthetic/abstract fixtures only.
//! Zero real material alloys; zero external comparator files.

use std::f64::consts::PI;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use dft_cli::kkr::output::sha256_hex;

static E2E_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

fn fresh_temp_dir(tag: &str) -> PathBuf {
    let seq = E2E_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "baandi-kkr-w2-e2e-{tag}-{}-{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp e2e dir");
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

/// Write a Pathway A screened-Coulomb potential CSV (`V(r_ws) = 0`, exact `-Z/r` cusp).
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

fn parse_dos_column(dos_csv_path: &Path) -> Vec<f64> {
    let text = fs::read_to_string(dos_csv_path).expect("read kkr_dos.csv");
    text.lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .skip(1)
        .map(|row| {
            row.split(',')
                .nth(3)
                .expect("total_dos_per_ha col")
                .parse::<f64>()
                .expect("finite f64")
        })
        .collect()
}

#[test]
fn e2e_opt_in_scalar_relativistic_fixed_potential_pure_metal_dos() {
    let dir = fresh_temp_dir("sr-dos");
    let r_ws = 2.5_f64;
    let a = fcc_a_for_r_ws(r_ws);
    let r_bohr = log_mesh(1e-4, r_ws, 61);
    write_screened_coulomb_potential(&dir.join("pot.csv"), &r_bohr, 2.0, 1.3, 0.20);

    let make_toml = |rel_block: &str| {
        format!(
            r#"
schema_version = 1
mode = "fixed_potential_dos"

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
{rel_block}

[k_mesh]
grid = [2, 2, 2]
symmetry = "fcc_oh"

[energy_grid]
e_min = 0.05
e_max = 0.35
n_points = 5

[[components]]
label = "M2"
concentration = 1.0
potential_csv = "pot.csv"
"#
        )
    };

    let nr_in = dir.join("nr.toml");
    let sr_in = dir.join("sr.toml");
    let nr_out = dir.join("out_nr");
    let sr_out = dir.join("out_sr");
    fs::write(
        &nr_in,
        make_toml("valence_relativity = \"non_relativistic\""),
    )
    .unwrap();
    fs::write(
        &sr_in,
        make_toml("valence_relativity = \"scalar_relativistic\"\nspeed_of_light_au = 20.0"),
    )
    .unwrap();

    for (in_p, out_p, tag) in [(&nr_in, &nr_out, "NR"), (&sr_in, &sr_out, "SR")] {
        let out = Command::new(baandi_bin())
            .args([
                "kkr",
                in_p.to_str().unwrap(),
                "--output-dir",
                out_p.to_str().unwrap(),
            ])
            .output()
            .expect("run baandi kkr dos");
        assert!(
            out.status.success(),
            "{tag} DOS failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let sr_prov: serde_json::Value =
        serde_json::from_slice(&fs::read(sr_out.join("kkr_provenance.json")).unwrap()).unwrap();
    assert_eq!(
        sr_prov["physics_execution_audit"]["valence_relativity_executed"],
        "scalar_relativistic"
    );
    assert_eq!(
        sr_prov["physics_execution_audit"]["speed_of_light_au"],
        20.0
    );
    assert_eq!(
        sr_prov["output_sha256s"]["kkr_dos.csv"].as_str().unwrap(),
        sha256_hex(&fs::read(sr_out.join("kkr_dos.csv")).unwrap())
    );

    let dos_nr = parse_dos_column(&nr_out.join("kkr_dos.csv"));
    let dos_sr = parse_dos_column(&sr_out.join("kkr_dos.csv"));
    assert_eq!(dos_nr.len(), 5);
    assert_eq!(dos_sr.len(), 5);
    assert!(dos_sr.iter().all(|&v| v.is_finite() && v > 0.0));
    let max_diff = dos_nr
        .iter()
        .zip(dos_sr.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff > 1e-4,
        "expected measurable relativistic DOS shift at c=20 vs NR, got {max_diff:.3e}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn e2e_opt_in_live_dirac_core_scalar_rel_vwn5_scf_checkpoint_resume_and_guard() {
    let dir = fresh_temp_dir("dirac-scf");
    let r_ws = 2.4_f64;
    let a = fcc_a_for_r_ws(r_ws);
    let r_bohr = log_mesh(1e-5, r_ws, 121);
    write_screened_coulomb_potential(&dir.join("pot_m4.csv"), &r_bohr, 4.0, 1.8, 0.15);
    write_zero_core_density(&dir.join("core_m4.csv"), &r_bohr);

    let make_scf_toml =
        |xc: &str, core_mode: &str, core_shells_line: &str, ckpt: &str, resume: bool| {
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
xc_functional = "{xc}"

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
{core_shells_line}

[scf]
allow_experimental = true
max_iterations = 25
energy_tol = 1e-6
charge_tol = 1e-8
potential_rms_tol = 1e-5
cpa_tol = 1e-10
contour_e_bot = -1.2
contour_points = 10
contour_min_imag = 0.005
core_mode = "{core_mode}"
checkpoint_file = "{ckpt}"
resume = {resume}

[scf.mixing]
scheme = "anderson"
beta = 0.25
history = 5
"#
            )
        };

    // 1. Fresh opt-in SCF run (scalar_relativistic + lda_vwn5 + dirac_live 1s1/2).
    let in_fresh = dir.join("fresh.toml");
    let out_fresh = dir.join("out_fresh");
    fs::write(
        &in_fresh,
        make_scf_toml(
            "lda_vwn5",
            "dirac_live",
            "core_shells = [\"1s1/2\"]",
            "w2_ckpt.json",
            false,
        ),
    )
    .unwrap();

    let run1 = Command::new(baandi_bin())
        .args([
            "kkr",
            in_fresh.to_str().unwrap(),
            "--output-dir",
            out_fresh.to_str().unwrap(),
        ])
        .output()
        .expect("run live dirac core scf");
    assert!(
        run1.status.success(),
        "live Dirac core SCF failed: {}",
        String::from_utf8_lossy(&run1.stderr)
    );

    let scf_bytes = fs::read(out_fresh.join("kkr_scf_summary.json")).unwrap();
    let scf_json: serde_json::Value = serde_json::from_slice(&scf_bytes).unwrap();
    let prov_json: serde_json::Value =
        serde_json::from_slice(&fs::read(out_fresh.join("kkr_provenance.json")).unwrap()).unwrap();
    assert_eq!(scf_json["converged"], true);
    assert_eq!(
        prov_json["output_sha256s"]["kkr_scf_summary.json"]
            .as_str()
            .unwrap(),
        sha256_hex(&scf_bytes)
    );

    for doc in [&scf_json, &prov_json] {
        let audit = &doc["physics_execution_audit"];
        assert_eq!(audit["valence_relativity_executed"], "scalar_relativistic");
        assert_eq!(audit["xc_functional_executed"], "lda_vwn5");
        assert_eq!(audit["vwn_variant_executed"], "vwn5");
        assert_eq!(audit["core_mode_executed"], "dirac_live");
        assert_eq!(audit["core_shells_solved"], 1);
        let e1s = audit["component_core_eigenvalues"][0][0]["eigenvalue_ha"]
            .as_f64()
            .unwrap();
        assert!(
            e1s.is_finite() && e1s < -3.0,
            "expected bound 1s1/2 eigenvalue < -3 Ha, got {e1s}"
        );
        assert!(
            audit["total_energy_breakdown_ha"]["total_energy_ha"]
                .as_f64()
                .unwrap()
                .is_finite()
        );
    }

    let ckpt_path = out_fresh.join("w2_ckpt.json");
    assert!(ckpt_path.is_file(), "w2_ckpt.json must exist");
    let ckpt_sha_before = sha256_hex(&fs::read(&ckpt_path).unwrap());
    let fresh_iter = scf_json["iteration"].as_u64().unwrap();

    // 2. Compatible resume with identical opt-in TOML succeeds.
    let in_resume = dir.join("resume_ok.toml");
    let out_resume = dir.join("out_resume_ok");
    fs::write(
        &in_resume,
        make_scf_toml(
            "lda_vwn5",
            "dirac_live",
            "core_shells = [\"1s1/2\"]",
            ckpt_path.to_str().unwrap(),
            true,
        ),
    )
    .unwrap();
    let run2 = Command::new(baandi_bin())
        .args([
            "kkr",
            in_resume.to_str().unwrap(),
            "--output-dir",
            out_resume.to_str().unwrap(),
        ])
        .output()
        .expect("run compatible resume");
    assert!(
        run2.status.success(),
        "compatible resume failed: {}",
        String::from_utf8_lossy(&run2.stderr)
    );
    let resume_json: serde_json::Value =
        serde_json::from_slice(&fs::read(out_resume.join("kkr_scf_summary.json")).unwrap())
            .unwrap();
    assert_eq!(resume_json["converged"], true);
    assert_eq!(resume_json["resumed_from_iteration"], fresh_iter);

    // 3. Incompatible resume (changed XC to lda_pz81 OR changed core_mode to frozen) MUST FAIL CLOSED.
    for (tag, bad_xc, bad_core, bad_shells) in [
        (
            "bad_xc",
            "lda_pz81",
            "dirac_live",
            "core_shells = [\"1s1/2\"]",
        ),
        ("bad_core", "lda_vwn5", "frozen", ""),
    ] {
        let in_bad = dir.join(format!("resume_{tag}.toml"));
        let out_bad = dir.join(format!("out_resume_{tag}"));
        fs::write(
            &in_bad,
            make_scf_toml(
                bad_xc,
                bad_core,
                bad_shells,
                ckpt_path.to_str().unwrap(),
                true,
            ),
        )
        .unwrap();
        let run_bad = Command::new(baandi_bin())
            .args([
                "kkr",
                in_bad.to_str().unwrap(),
                "--output-dir",
                out_bad.to_str().unwrap(),
            ])
            .output()
            .expect("run incompatible resume");
        assert!(
            !run_bad.status.success(),
            "incompatible resume ({tag}) unexpectedly succeeded!"
        );
        let stderr = String::from_utf8_lossy(&run_bad.stderr);
        assert!(
            stderr.contains("checkpoint corrupt or incompatible"),
            "incompatible resume ({tag}) unexpected stderr: {stderr}"
        );
        assert_dir_empty(&out_bad);
        assert_eq!(
            sha256_hex(&fs::read(&ckpt_path).unwrap()),
            ckpt_sha_before,
            "on-disk checkpoint must stay intact on failed incompatible resume"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn e2e_opt_in_binary_cpa_scf_electrostatics_and_identical_species_parity() {
    let dir = fresh_temp_dir("cpa-sim-scf");
    let r_ws = 2.5_f64;
    let a = fcc_a_for_r_ws(r_ws);
    let r_bohr = log_mesh(1e-4, r_ws, 45);
    write_screened_coulomb_potential(&dir.join("pot_a.csv"), &r_bohr, 1.0, 1.1, 0.15);
    write_screened_coulomb_potential(&dir.join("pot_b.csv"), &r_bohr, 1.25, 1.3, 0.15);
    write_zero_core_density(&dir.join("core_zero.csv"), &r_bohr);

    let make_ab_toml = |elec_block: &str| {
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
atomic_number = 1.0
core_electrons = 0.0
core_density_csv = "core_zero.csv"

[[components]]
label = "B"
concentration = 0.4
potential_csv = "pot_b.csv"
atomic_number = 1.25
core_electrons = 0.0
core_density_csv = "core_zero.csv"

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
contour_e_bot = -1.5
contour_points = 10
contour_min_imag = 0.005

[scf.mixing]
scheme = "anderson"
beta = 0.25
history = 5

{elec_block}
"#
        )
    };

    let in_sim = dir.join("ab_sim.toml");
    let in_none = dir.join("ab_none.toml");
    let out_sim = dir.join("out_ab_sim");
    let out_none = dir.join("out_ab_none");
    fs::write(
        &in_sim,
        make_ab_toml("[scf.electrostatics]\nmodel = \"screened_impurity_asa\"\nbeta_scr = 0.7"),
    )
    .unwrap();
    fs::write(
        &in_none,
        make_ab_toml("[scf.electrostatics]\nmodel = \"none\""),
    )
    .unwrap();

    for (in_p, out_p, tag) in [
        (&in_sim, &out_sim, "AB-SIM"),
        (&in_none, &out_none, "AB-NONE"),
    ] {
        let out = Command::new(baandi_bin())
            .args([
                "kkr",
                in_p.to_str().unwrap(),
                "--output-dir",
                out_p.to_str().unwrap(),
            ])
            .output()
            .expect("run AB CPA SCF");
        assert!(
            out.status.success(),
            "{tag} CPA SCF failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let sim_prov: serde_json::Value =
        serde_json::from_slice(&fs::read(out_sim.join("kkr_provenance.json")).unwrap()).unwrap();
    let none_prov: serde_json::Value =
        serde_json::from_slice(&fs::read(out_none.join("kkr_provenance.json")).unwrap()).unwrap();

    let sim_audit = &sim_prov["physics_execution_audit"];
    assert_eq!(
        sim_audit["valence_relativity_executed"],
        "scalar_relativistic"
    );
    assert_eq!(sim_audit["xc_functional_executed"], "lda_vwn5");
    assert_eq!(
        sim_audit["electrostatics_executed"],
        "screened_impurity_asa"
    );
    let e_m = sim_audit["madelung_energy_ha"].as_f64().unwrap();
    assert!(
        e_m < -1e-5,
        "expected stabilizing Madelung energy < -1e-5 Ha, got {e_m:.6e}"
    );
    let shifts = sim_audit["component_madelung_shifts_ha"]
        .as_array()
        .unwrap();
    let weighted_shift = 0.6 * shifts[0].as_f64().unwrap() + 0.4 * shifts[1].as_f64().unwrap();
    assert!(
        weighted_shift.abs() < 1e-11,
        "expected zero concentration-weighted Madelung shift, got {weighted_shift:.3e}"
    );
    let dq_err = sim_prov["convergence"]["charge_neutrality_err"]
        .as_f64()
        .unwrap();
    assert!(
        dq_err < 1e-8,
        "expected global neutrality < 1e-8, got {dq_err:.3e}"
    );
    let e_sim = sim_prov["convergence"]["total_energy_ha"].as_f64().unwrap();
    let e_none = none_prov["convergence"]["total_energy_ha"]
        .as_f64()
        .unwrap();
    assert!(
        (e_sim - e_none).abs() > 1e-4,
        "expected measurable SIM vs None SCF energy difference > 1e-4 Ha: {e_sim} vs {e_none}"
    );

    // Identical-species 0.5/0.5 CPA vs single-component pure endpoint parity under SIM beta_scr=0.7.
    let in_pure = dir.join("pure_a.toml");
    let in_ident = dir.join("ident_aa.toml");
    let out_pure = dir.join("out_pure_a");
    let out_ident = dir.join("out_ident_aa");

    fs::write(
        &in_pure,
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
concentration = 1.0
potential_csv = "pot_a.csv"
atomic_number = 1.0
core_electrons = 0.0
core_density_csv = "core_zero.csv"
[scf]
allow_experimental = true
max_iterations = 30
energy_tol = 1e-6
charge_tol = 1e-8
potential_rms_tol = 1e-5
cpa_tol = 1e-8
contour_e_bot = -1.5
contour_points = 10
contour_min_imag = 0.005
[scf.mixing]
scheme = "anderson"
beta = 0.25
history = 5
[scf.electrostatics]
model = "screened_impurity_asa"
beta_scr = 0.7
"#
        ),
    )
    .unwrap();

    fs::write(
        &in_ident,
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
label = "A1"
concentration = 0.5
potential_csv = "pot_a.csv"
atomic_number = 1.0
core_electrons = 0.0
core_density_csv = "core_zero.csv"
[[components]]
label = "A2"
concentration = 0.5
potential_csv = "pot_a.csv"
atomic_number = 1.0
core_electrons = 0.0
core_density_csv = "core_zero.csv"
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
contour_e_bot = -1.5
contour_points = 10
contour_min_imag = 0.005
[scf.mixing]
scheme = "anderson"
beta = 0.25
history = 5
[scf.electrostatics]
model = "screened_impurity_asa"
beta_scr = 0.7
"#
        ),
    )
    .unwrap();

    for (in_p, out_p, tag) in [
        (&in_pure, &out_pure, "PURE-A"),
        (&in_ident, &out_ident, "IDENT-AA"),
    ] {
        let out = Command::new(baandi_bin())
            .args([
                "kkr",
                in_p.to_str().unwrap(),
                "--output-dir",
                out_p.to_str().unwrap(),
            ])
            .output()
            .expect("run parity scf");
        assert!(
            out.status.success(),
            "{tag} SCF failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let pure_prov: serde_json::Value =
        serde_json::from_slice(&fs::read(out_pure.join("kkr_provenance.json")).unwrap()).unwrap();
    let ident_prov: serde_json::Value =
        serde_json::from_slice(&fs::read(out_ident.join("kkr_provenance.json")).unwrap()).unwrap();
    let e_pure = pure_prov["convergence"]["total_energy_ha"]
        .as_f64()
        .unwrap();
    let e_ident = ident_prov["convergence"]["total_energy_ha"]
        .as_f64()
        .unwrap();
    let e_m_ident = ident_prov["physics_execution_audit"]["madelung_energy_ha"]
        .as_f64()
        .unwrap();
    assert!(
        (e_ident - e_pure).abs() < 1e-7,
        "identical-species CPA vs pure parity mismatch: {e_ident} vs {e_pure}"
    );
    assert!(
        e_m_ident.abs() < 1e-12,
        "identical-species Madelung energy must vanish, got {e_m_ident:.3e}"
    );

    let _ = fs::remove_dir_all(&dir);
}
