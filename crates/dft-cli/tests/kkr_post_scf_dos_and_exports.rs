//! End-to-end tests for BAANDI KKR pre-run CLI machinery (Issue #221):
//! 1. Live core enum acceptance (`non_relativistic_live` and `dirac_live`),
//! 2. Converged SCF `kkr_scf_final_state.json` O1-O6 export & provenance SHA-256,
//! 3. `mode = "post_scf_dos"` from the exact converged checkpoint (positive NR & SR),
//! 4. All fail-closed `post_scf_dos` negative controls with ZERO output artifacts.
//!
//! Uses strictly synthetic/abstract fixtures; zero physical Al/alloy runs.

use std::f64::consts::PI;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use dft_cli::kkr::output::sha256_hex;

static DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

fn fresh_temp_dir(tag: &str) -> PathBuf {
    let seq = DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "baandi-kkr-prerun-cli-{tag}-{}-{seq}",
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

#[allow(clippy::too_many_arguments)]
fn build_scf_toml(
    a_bohr: f64,
    valence_rel: &str,
    xc: &str,
    core_mode: &str,
    max_iterations: usize,
    potential_rms_tol: f64,
    ckpt_name: &str,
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
valence_relativity = "{valence_rel}"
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
core_shells = ["1s1/2"]

[scf]
allow_experimental = true
max_iterations = {max_iterations}
energy_tol = 1e-6
charge_tol = 1e-8
potential_rms_tol = {potential_rms_tol:.3e}
cpa_tol = 1e-10
contour_e_bot = -1.2
contour_points = 10
contour_min_imag = 0.005
core_mode = "{core_mode}"
checkpoint_file = "{ckpt_name}"
resume = false

[scf.mixing]
scheme = "anderson"
beta = 0.25
history = 5
"#
    )
}

#[allow(clippy::too_many_arguments)]
fn build_post_scf_dos_toml(
    a_bohr: f64,
    valence_rel: &str,
    xc: &str,
    core_mode: &str,
    comp_label: &str,
    atomic_number: f64,
    ckpt_path: &Path,
    extra_tail: &str,
) -> String {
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
eta = 0.02
spin = "nonmagnetic"
valence_relativity = "{valence_rel}"
xc_functional = "{xc}"

[k_mesh]
grid = [2, 2, 2]
symmetry = "fcc_oh"

[energy_grid]
e_min = -1.2
e_max = 0.8
n_points = 41

[[components]]
label = "{comp_label}"
concentration = 1.0
atomic_number = {atomic_number}
core_electrons = 2.0
core_shells = ["1s1/2"]

[post_scf_dos]
allow_experimental = true
checkpoint_file = "{ckpt_str}"
core_mode = "{core_mode}"
{extra_tail}
"#
    )
}

#[test]
fn live_core_modes_export_o1_to_o6_final_state_and_post_scf_dos() {
    let dir = fresh_temp_dir("o1-o6-and-post-dos");
    let r_ws = 2.4_f64;
    let a = fcc_a_for_r_ws(r_ws);
    let r_bohr = log_mesh(1e-5, r_ws, 121);
    write_screened_coulomb_potential(&dir.join("pot_m4.csv"), &r_bohr, 4.0, 1.8, 0.15);
    write_zero_core_density(&dir.join("core_m4.csv"), &r_bohr);

    for (tag, valence_rel, core_mode) in [
        ("nr_live", "non_relativistic", "non_relativistic_live"),
        ("sr_dirac", "scalar_relativistic", "dirac_live"),
    ] {
        let scf_in = dir.join(format!("scf_{tag}.toml"));
        let scf_out = dir.join(format!("out_scf_{tag}"));
        let ckpt_name = format!("ckpt_{tag}.json");
        fs::write(
            &scf_in,
            build_scf_toml(a, valence_rel, "lda_vwn5", core_mode, 25, 1e-5, &ckpt_name),
        )
        .unwrap();

        let run_scf = Command::new(baandi_bin())
            .args([
                "kkr",
                scf_in.to_str().unwrap(),
                "--output-dir",
                scf_out.to_str().unwrap(),
            ])
            .output()
            .expect("run live-core SCF");
        assert!(
            run_scf.status.success(),
            "SCF '{tag}' failed: {}",
            String::from_utf8_lossy(&run_scf.stderr)
        );

        let ckpt_path = scf_out.join(&ckpt_name);
        assert!(ckpt_path.is_file(), "checkpoint missing for '{tag}'");
        let ckpt_bytes = fs::read(&ckpt_path).unwrap();
        let ckpt_sha = sha256_hex(&ckpt_bytes);

        let final_state_bytes = fs::read(scf_out.join("kkr_scf_final_state.json")).unwrap();
        let final_state_sha = sha256_hex(&final_state_bytes);
        let final_state: serde_json::Value = serde_json::from_slice(&final_state_bytes).unwrap();
        let prov: serde_json::Value =
            serde_json::from_slice(&fs::read(scf_out.join("kkr_provenance.json")).unwrap())
                .unwrap();

        // Provenance SHA-256 self-consistency for kkr_scf_final_state.json
        assert_eq!(
            prov["output_sha256s"]["kkr_scf_final_state.json"]
                .as_str()
                .unwrap(),
            final_state_sha
        );

        // Top-level schema, units, fingerprint, checkpoint SHA-256
        assert_eq!(final_state["schema_version"], 1);
        assert_eq!(final_state["units"]["length"], "bohr");
        assert_eq!(final_state["units"]["energy"], "hartree");
        assert_eq!(final_state["units"]["density"], "bohr^-3");
        assert_eq!(final_state["converged"], true);
        assert!(final_state["iteration"].as_u64().unwrap() >= 1);
        assert_eq!(final_state["checkpoint_sha256"].as_str().unwrap(), ckpt_sha);
        assert_eq!(
            final_state["physics_fingerprint"]["core_mode"]
                .as_str()
                .unwrap(),
            core_mode
        );
        assert_eq!(
            final_state["physics_fingerprint"]["valence_relativity"]
                .as_str()
                .unwrap(),
            valence_rel
        );

        // O1: Fermi & gauge
        let o1 = &final_state["o1_fermi_and_gauge"];
        let ef_ha = o1["e_fermi_ha"].as_f64().unwrap();
        let v_mtz_ha = o1["v_mtz_ha"].as_f64().unwrap();
        let v_eff_rws = o1["v_eff_at_rws_ha"].as_f64().unwrap();
        let ef_minus_vrws = o1["e_fermi_minus_v_rws_ha"].as_f64().unwrap();
        assert!(
            (ef_minus_vrws - (ef_ha - (v_eff_rws - v_mtz_ha))).abs() < 1e-14,
            "O1 gauge identity mismatch for '{tag}'"
        );

        // O2: radial potentials
        let o2 = final_state["o2_radial_potentials"].as_array().unwrap();
        assert_eq!(o2.len(), 1);
        assert_eq!(o2[0]["label"], "M4");
        assert_eq!(o2[0]["r_bohr"].as_array().unwrap().len(), 121);
        let v_rel_rws = o2[0]["v_eff_minus_v_rws_ha"].as_array().unwrap();
        assert_eq!(v_rel_rws.len(), 121);
        assert!(v_rel_rws.last().unwrap().as_f64().unwrap().abs() < 1e-15);

        // O3: radial densities + neutrality
        let o3_comps = final_state["o3_radial_densities"].as_array().unwrap();
        assert_eq!(o3_comps.len(), 1);
        assert!((o3_comps[0]["atomic_number_z"].as_f64().unwrap() - 4.0).abs() < 1e-12);
        assert!((o3_comps[0]["core_electrons"].as_f64().unwrap() - 2.0).abs() < 1e-12);
        let val_e = o3_comps[0]["valence_electrons"].as_f64().unwrap();
        assert!((val_e - 2.0).abs() < 1e-6, "valence_electrons={val_e}");
        assert_eq!(o3_comps[0]["n_val_r"].as_array().unwrap().len(), 121);
        assert_eq!(o3_comps[0]["n_core_r"].as_array().unwrap().len(), 121);
        let neut_err = final_state["residuals"]["charge_neutrality_err"]
            .as_f64()
            .unwrap();
        assert!(neut_err < 1e-7);

        // O4: live core eigenvalues (1s1/2)
        let o4 = final_state["o4_core_eigenvalues"].as_array().unwrap();
        assert_eq!(o4.len(), 1);
        let shells = o4[0].as_array().unwrap();
        assert_eq!(shells.len(), 1);
        assert_eq!(shells[0]["n"], 1);
        assert_eq!(shells[0]["kappa"], -1);
        assert_eq!(shells[0]["degeneracy"], 2);
        let eps_abs = shells[0]["eigenvalue_ha"].as_f64().unwrap();
        let eps_rel = shells[0]["eigenvalue_minus_v_rws_ha"].as_f64().unwrap();
        assert!(eps_abs < -3.0 && eps_rel < -3.0);

        // O6: energy breakdown keys (including core_band_energy_rel_ha, core_kinetic_energy_ha, total_energy_all_electron_ha)
        let o6 = final_state["o6_energies_ha"].as_object().unwrap();
        for key in [
            "band_energy_rel_ha",
            "potential_expectation_ha",
            "kinetic_valence_ha",
            "nuclear_energy_ha",
            "hartree_energy_ha",
            "xc_energy_ha",
            "madelung_energy_ha",
            "total_energy_ha",
            "core_band_energy_rel_ha",
            "core_kinetic_energy_ha",
            "total_energy_all_electron_ha",
        ] {
            assert!(o6.contains_key(key), "o6_energies_ha missing key '{key}'");
        }
        if let Some(t_core) = o6["core_kinetic_energy_ha"].as_f64() {
            let e_tot = o6["total_energy_ha"].as_f64().unwrap();
            let e_ae = o6["total_energy_all_electron_ha"].as_f64().unwrap();
            assert!(t_core > 0.0 && (e_ae - (e_tot + t_core)).abs() < 1e-12);
        }

        // Positive mode = "post_scf_dos" from the EXACT converged checkpoint
        let dos_in = dir.join(format!("post_dos_{tag}.toml"));
        let dos_val_out = dir.join(format!("out_post_dos_val_{tag}"));
        let dos_out = dir.join(format!("out_post_dos_{tag}"));
        fs::write(
            &dos_in,
            build_post_scf_dos_toml(
                a,
                valence_rel,
                "lda_vwn5",
                core_mode,
                "M4",
                4.0,
                &ckpt_path,
                "",
            ),
        )
        .unwrap();

        // --validate-only succeeds with ZERO files written
        let val = Command::new(baandi_bin())
            .args([
                "kkr",
                dos_in.to_str().unwrap(),
                "--output-dir",
                dos_val_out.to_str().unwrap(),
                "--validate-only",
            ])
            .output()
            .expect("validate-only post_scf_dos");
        assert!(
            val.status.success(),
            "post_scf_dos validate-only failed: {}",
            String::from_utf8_lossy(&val.stderr)
        );
        assert_dir_empty(&dos_val_out);

        // Real post_scf_dos execution
        let run_dos = Command::new(baandi_bin())
            .args([
                "kkr",
                dos_in.to_str().unwrap(),
                "--output-dir",
                dos_out.to_str().unwrap(),
            ])
            .output()
            .expect("run post_scf_dos");
        assert!(
            run_dos.status.success(),
            "post_scf_dos '{tag}' failed: {}",
            String::from_utf8_lossy(&run_dos.stderr)
        );

        let dos_bytes = fs::read(dos_out.join("kkr_dos.csv")).unwrap();
        let dos_sha = sha256_hex(&dos_bytes);
        let dos_prov: serde_json::Value =
            serde_json::from_slice(&fs::read(dos_out.join("kkr_provenance.json")).unwrap())
                .unwrap();

        assert_eq!(dos_prov["mode"], "post_scf_dos");
        assert_eq!(dos_prov["scope"], "experimental_post_scf_pure_metal_dos");
        assert_eq!(
            dos_prov["output_sha256s"]["kkr_dos.csv"].as_str().unwrap(),
            dos_sha
        );
        let conv = &dos_prov["convergence"];
        assert_eq!(conv["kind"], "post_scf_dos");
        assert_eq!(conv["converged"], true);
        assert_eq!(conv["source_checkpoint_sha256"].as_str().unwrap(), ckpt_sha);
        assert_eq!(
            conv["source_scf_iteration"].as_u64().unwrap(),
            final_state["iteration"].as_u64().unwrap()
        );
        assert!((conv["source_e_fermi_ha"].as_f64().unwrap() - ef_ha).abs() < 1e-14);
        assert!((conv["source_v_mtz_ha"].as_f64().unwrap() - v_mtz_ha).abs() < 1e-14);
        assert!(
            (conv["source_potential_rms_ha"].as_f64().unwrap()
                - final_state["residuals"]["potential_rms_ha"]
                    .as_f64()
                    .unwrap())
            .abs()
                < 1e-15
        );

        let dos_vals = parse_dos_column(&dos_out.join("kkr_dos.csv"));
        assert_eq!(dos_vals.len(), 41);
        assert!(dos_vals.iter().all(|&d| d.is_finite() && d > 0.0));
        let int_at_ef = conv["integrated_dos_at_ef"].as_f64().unwrap();
        assert!(
            int_at_ef.is_finite() && (int_at_ef - val_e).abs() < 0.35,
            "post_scf_dos '{tag}': integrated_dos_at_ef={int_at_ef:.6} inconsistent with valence_electrons={val_e:.6}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn post_scf_dos_fail_closed_controls_produce_zero_artifacts() {
    let dir = fresh_temp_dir("post-dos-negatives");
    let r_ws = 2.4_f64;
    let a = fcc_a_for_r_ws(r_ws);
    let r_bohr = log_mesh(1e-5, r_ws, 121);
    write_screened_coulomb_potential(&dir.join("pot_m4.csv"), &r_bohr, 4.0, 1.8, 0.15);
    write_zero_core_density(&dir.join("core_m4.csv"), &r_bohr);

    // 1. Produce a converged checkpoint.
    let scf_ok_in = dir.join("scf_ok.toml");
    let scf_ok_out = dir.join("out_scf_ok");
    fs::write(
        &scf_ok_in,
        build_scf_toml(
            a,
            "non_relativistic",
            "lda_vwn5",
            "non_relativistic_live",
            25,
            1e-5,
            "converged_ckpt.json",
        ),
    )
    .unwrap();
    let run_ok = Command::new(baandi_bin())
        .args([
            "kkr",
            scf_ok_in.to_str().unwrap(),
            "--output-dir",
            scf_ok_out.to_str().unwrap(),
        ])
        .output()
        .expect("run converged scf");
    assert!(run_ok.status.success());
    let converged_ckpt = scf_ok_out.join("converged_ckpt.json");

    // 2. Produce an unconverged checkpoint (max_iterations = 1 with tight tolerance).
    let scf_unconv_in = dir.join("scf_unconv.toml");
    let scf_unconv_out = dir.join("out_scf_unconv");
    let unconv_ckpt = dir.join("unconverged_ckpt.json");
    fs::write(
        &scf_unconv_in,
        build_scf_toml(
            a,
            "non_relativistic",
            "lda_vwn5",
            "non_relativistic_live",
            1,
            1e-12,
            unconv_ckpt.to_str().unwrap(),
        ),
    )
    .unwrap();
    let run_unconv = Command::new(baandi_bin())
        .args([
            "kkr",
            scf_unconv_in.to_str().unwrap(),
            "--output-dir",
            scf_unconv_out.to_str().unwrap(),
        ])
        .output()
        .expect("run unconverged scf");
    assert!(
        !run_unconv.status.success(),
        "max_iterations=1 tight SCF must fail closed"
    );
    assert_dir_empty(&scf_unconv_out);
    assert!(
        unconv_ckpt.is_file(),
        "driver should have committed iteration-1 converged=false checkpoint"
    );

    // 3. Create tampered checkpoint (mutating e_fermi_ha without updating payload_sha256).
    let tampered_ckpt = dir.join("tampered_ckpt.json");
    let mut tampered_json: serde_json::Value =
        serde_json::from_slice(&fs::read(&converged_ckpt).unwrap()).unwrap();
    let orig_ef = tampered_json["state"]["e_fermi_ha"].as_f64().unwrap();
    tampered_json["state"]["e_fermi_ha"] = serde_json::json!(orig_ef + 0.12345);
    fs::write(
        &tampered_ckpt,
        serde_json::to_vec_pretty(&tampered_json).unwrap(),
    )
    .unwrap();

    // 4. Create corrupt JSON checkpoint.
    let corrupt_ckpt = dir.join("corrupt_ckpt.json");
    fs::write(&corrupt_ckpt, b"{ not valid json").unwrap();

    let missing_ckpt = dir.join("does_not_exist_ckpt.json");

    let cases: Vec<(&str, String, &str)> = vec![
        (
            "missing_checkpoint",
            build_post_scf_dos_toml(
                a,
                "non_relativistic",
                "lda_vwn5",
                "non_relativistic_live",
                "M4",
                4.0,
                &missing_ckpt,
                "",
            ),
            "does not exist",
        ),
        (
            "tampered_sha256",
            build_post_scf_dos_toml(
                a,
                "non_relativistic",
                "lda_vwn5",
                "non_relativistic_live",
                "M4",
                4.0,
                &tampered_ckpt,
                "",
            ),
            "SHA-256 mismatch",
        ),
        (
            "corrupt_json",
            build_post_scf_dos_toml(
                a,
                "non_relativistic",
                "lda_vwn5",
                "non_relativistic_live",
                "M4",
                4.0,
                &corrupt_ckpt,
                "",
            ),
            "parse checkpoint JSON",
        ),
        (
            "unconverged_checkpoint",
            build_post_scf_dos_toml(
                a,
                "non_relativistic",
                "lda_vwn5",
                "non_relativistic_live",
                "M4",
                4.0,
                &unconv_ckpt,
                "",
            ),
            "post_scf_dos requires a converged checkpoint",
        ),
        (
            "incompatible_xc_fingerprint",
            build_post_scf_dos_toml(
                a,
                "non_relativistic",
                "lda_pz81",
                "non_relativistic_live",
                "M4",
                4.0,
                &converged_ckpt,
                "",
            ),
            "fingerprint incompatible",
        ),
        (
            "incompatible_core_mode_fingerprint",
            build_post_scf_dos_toml(
                a,
                "non_relativistic",
                "lda_vwn5",
                "dirac_live",
                "M4",
                4.0,
                &converged_ckpt,
                "",
            ),
            "fingerprint incompatible",
        ),
        (
            "mismatched_component_label",
            build_post_scf_dos_toml(
                a,
                "non_relativistic",
                "lda_vwn5",
                "non_relativistic_live",
                "WRONG",
                4.0,
                &converged_ckpt,
                "",
            ),
            "does not match checkpoint component label",
        ),
        (
            "forbidden_scf_table",
            build_post_scf_dos_toml(
                a,
                "non_relativistic",
                "lda_vwn5",
                "non_relativistic_live",
                "M4",
                4.0,
                &converged_ckpt,
                r#"
[scf]
allow_experimental = true
max_iterations = 5
energy_tol = 1e-6
charge_tol = 1e-6
potential_rms_tol = 1e-6
cpa_tol = 1e-8
contour_e_bot = -0.5
contour_points = 8
contour_min_imag = 0.01
[scf.mixing]
scheme = "linear"
beta = 0.2
"#,
            ),
            "[scf] table is not allowed when mode = \"post_scf_dos\"",
        ),
    ];

    for (name, toml_text, expected_err) in cases {
        let in_path = dir.join(format!("neg_{name}.toml"));
        let out_dir = dir.join(format!("out_neg_{name}"));
        fs::write(&in_path, toml_text).unwrap();

        let res = Command::new(baandi_bin())
            .args([
                "kkr",
                in_path.to_str().unwrap(),
                "--output-dir",
                out_dir.to_str().unwrap(),
            ])
            .output()
            .expect("run negative post_scf_dos case");
        assert!(
            !res.status.success(),
            "negative case '{name}' unexpectedly succeeded"
        );
        let stderr = String::from_utf8_lossy(&res.stderr);
        assert!(
            stderr.contains(expected_err),
            "negative case '{name}' stderr missing '{expected_err}': {stderr}"
        );
        assert_dir_empty(&out_dir);
    }

    let _ = fs::remove_dir_all(&dir);
}
