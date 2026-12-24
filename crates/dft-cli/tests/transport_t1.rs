//! Transport T1 CLI adapter tests (`baandi transport` on synthetic NC UPF):
//! - End-to-end CSV + JSON output with required provenance metadata (mu
//!   reference, units, k-mesh, band count, input/UPF SHA-256, NSCF residuals).
//! - Insufficient bands writes explicit reason and null/empty fields instead of numbers.
//! - Rejects band-plot k-paths, explicit k-lists without uniform full-BZ k_mesh,
//!   and collinear spin.
//! - Aborts with diagnostic on transport-significant (near-)degeneracies.

#[allow(dead_code)]
mod common;

use serde_json::Value;
use std::{fs, path::Path, path::PathBuf, process::Command};

fn synthetic_metal_upf() -> String {
    let points = 401usize;
    let end = 10.0_f64;
    let r0 = 0.01_f64;
    let dx = (1.0 + end / r0).ln() / (points - 1) as f64;
    let r: Vec<f64> = (0..points).map(|i| r0 * (i as f64 * dx).exp_m1()).collect();
    let rab: Vec<f64> = r.iter().map(|rv| dx * (rv + r0)).collect();
    let vloc: Vec<f64> = r.iter().map(|&rv| -2.0 / rv.hypot(1.2)).collect();
    let beta0: Vec<f64> = r.iter().map(|&rv| rv * (-rv * rv / 1.2).exp()).collect();
    let beta1: Vec<f64> = r
        .iter()
        .map(|&rv| rv * rv * (-rv * rv / 1.5).exp())
        .collect();
    let dij = [0.6_f64, 0.0, 0.0, -0.5];
    let rhoatom: Vec<f64> = r
        .iter()
        .map(|&rv| {
            let a = 1.5_f64;
            let norm = 4.0 / (a * a * a * std::f64::consts::PI.sqrt());
            norm * rv * rv * (-rv * rv / (a * a)).exp()
        })
        .collect();
    let fmt = |v: &[f64]| {
        v.iter()
            .map(|x| format!("{x:.16e}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    format!(
        r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC metal test fixture.</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="Xx" pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PW" z_valence="1" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="1" l_max_rho="0" l_local="-1" mesh_size="{points}" number_of_wfc="0" number_of_proj="2" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="{end}" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH>
<PP_LOCAL>{}</PP_LOCAL>
<PP_NONLOCAL>
<PP_BETA.1 index="1" angular_momentum="0" cutoff_radius="{end}" cutoff_radius_index="{points}">{}</PP_BETA.1>
<PP_BETA.2 index="2" angular_momentum="1" cutoff_radius="{end}" cutoff_radius_index="{points}">{}</PP_BETA.2>
<PP_DIJ>{}</PP_DIJ>
</PP_NONLOCAL>
<PP_RHOATOM>{}</PP_RHOATOM></UPF>"#,
        fmt(&r),
        fmt(&rab),
        fmt(&vloc),
        fmt(&beta0),
        fmt(&beta1),
        fmt(&dij),
        fmt(&rhoatom),
    )
}

struct Case(PathBuf);
impl Drop for Case {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
impl Case {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("t1-transport-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("metal.upf"), synthetic_metal_upf()).unwrap();
        Self(dir)
    }
    fn write_input(&self, name: &str, body: &str) -> PathBuf {
        let path = self.0.join(format!("{name}.toml"));
        fs::write(&path, body).unwrap();
        path
    }
    fn run(&self, input: &Path, out: &str, extra_args: &[&str]) -> std::process::Output {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_dft-cli"));
        for (key, _) in std::env::vars().filter(|(k, _)| k.starts_with("BAANDI_")) {
            cmd.env_remove(key);
        }
        cmd.arg("--no-progress")
            .arg("transport")
            .arg(input)
            .arg("--output-dir")
            .arg(self.0.join(out))
            .args(extra_args);
        cmd.output().unwrap()
    }
}

const BASE_METAL: &str = r#"
[system]
name = "T1 synthetic cubic metal"
lattice_unit = "bohr"
lattice_vectors = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]

[[system.atoms]]
species = "Xx"
fractional = [0.0, 0.0, 0.0]

[pseudopotentials]
Xx = "metal.upf"

[basis]
ecutwfc_ry = 8.0
kgrid = [2, 2, 2]
kshift = [0.5, 0.5, 0.5]

[xc]
functional = "lda-pw"

[occupations]
mode = "fermi_dirac"
smearing_ev = 0.25
band_cap = 8

[scf]
max_iterations = 100
"#;

#[test]
fn cli_transport_writes_csv_json_and_handles_unavailable_reasons() {
    let case = Case::new("ok");
    let input = case.write_input(
        "ok",
        &format!(
            "{BASE_METAL}
[transport]
k_mesh = [3, 3, 3]
k_shift = [0.5, 0.5, 0.5]
bands = 6
band_solver = \"dense\"
eigen_tolerance_ha = 1e-10
temperatures_k = [300.0]
mu_ev = [0.0, 500.0]
mu_reference = \"fermi\"
"
        ),
    );
    let out = case.run(&input, "out_ok", &[]);
    assert!(
        out.status.success(),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let out_dir = case.0.join("out_ok");
    let json_text = fs::read_to_string(out_dir.join("transport.json")).unwrap();
    let results_text = fs::read_to_string(out_dir.join("results.json")).unwrap();
    assert_eq!(json_text, results_text);
    let doc: Value = serde_json::from_str(&json_text).unwrap();

    // Check required provenance fields: default mode is qualified tricubic_hermite (subgrid=12)
    // for tested fixed-mu 3D non-magnetic NC pure-PW bcc Na and n-type MgO only.
    assert_eq!(doc["kind"], "baandi_transport_crta_t1");
    assert_eq!(doc["mu_reference"]["mode"], "fermi");
    assert_eq!(doc["mu_reference"]["quadrature"], "tricubic_hermite");
    assert_eq!(doc["sampling"]["k_mesh"], serde_json::json!([3, 3, 3]));
    assert_eq!(doc["sampling"]["k_points"], 27);
    assert_eq!(doc["sampling"]["bands"], 6);
    assert_eq!(doc["sampling"]["quadrature"], "tricubic_hermite");
    assert_eq!(doc["sampling"]["subgrid"], 12);
    assert_eq!(
        doc["sampling"]["quadrature_qualification"],
        "tricubic_hermite_qualified_tested_na_ntype_mgo_only"
    );
    assert_eq!(
        doc["sampling"]["qualified_scope"],
        "tested_fixed_mu_3d_nonmagnetic_nc_pw_na_and_ntype_mgo_only"
    );
    assert_eq!(doc["sampling"]["diagnostic_only"], false);
    assert!(
        doc["sampling"]["quadrature_qualification_note"]
            .as_str()
            .is_some_and(|s| s.contains("Na") && s.contains("MgO"))
    );
    assert_eq!(doc["applied_options"]["quadrature"], "tricubic_hermite");
    assert_eq!(doc["applied_options"]["subgrid"], 12);
    assert_eq!(doc["guards"]["local_mesh"], "baandi");
    assert_eq!(doc["guards"]["radial_even_rule"], "simpson_3_8");
    assert_eq!(
        doc["guards"]["degeneracy_guard"],
        "fail_closed_nodal_and_subgrid_active_window"
    );
    let st_ok: Value = serde_json::from_str(
        &fs::read_to_string(out_dir.join("transport_run_status.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(st_ok["status"], "completed");
    assert_eq!(
        st_ok["quadrature_qualification"],
        "tricubic_hermite_qualified_tested_na_ntype_mgo_only"
    );
    assert_eq!(st_ok["diagnostic_only"], false);
    assert_eq!(st_ok["applied_options"]["quadrature"], "tricubic_hermite");
    assert_eq!(st_ok["applied_options"]["subgrid"], 12);
    assert_eq!(doc["units"]["sigma_over_tau_s_per_m_s"], "S/(m*s)");
    assert_eq!(doc["units"]["seebeck_v_per_k"], "V/K");
    assert_eq!(doc["units"]["kappa_e_over_tau_w_per_m_k_s"], "W/(m*K*s)");
    assert!(doc["input_sha256"].as_str().is_some_and(|s| s.len() == 64));
    assert!(
        doc["pseudopotentials"][0]["sha256"]
            .as_str()
            .is_some_and(|s| s.len() == 64)
    );
    assert!(
        doc["nscf"]["max_residual_hartree"]
            .as_f64()
            .is_some_and(|r| r <= 1e-10)
    );

    let pts = doc["points"].as_array().unwrap();
    assert_eq!(pts.len(), 2);
    // Point 0 (mu = 0.0 relative to Fermi): valid tensors.
    assert_eq!(pts[0]["status"], "ok");
    assert!(pts[0]["reason"].is_null());
    let sxx = pts[0]["sigma_over_tau_s_per_m_s"][0][0].as_f64().unwrap();
    assert!(sxx > 0.0);
    assert!(
        pts[0]["seebeck_v_per_k"][0][0]
            .as_f64()
            .unwrap()
            .is_finite()
    );
    assert!(
        pts[0]["kappa_e_over_tau_w_per_m_k_s"][0][0]
            .as_f64()
            .unwrap()
            > 0.0
    );

    // Point 1 (mu = +500 eV): insufficient bands -> reason instead of numbers.
    assert_eq!(pts[1]["status"], "insufficient_bands");
    assert!(
        pts[1]["reason"]
            .as_str()
            .is_some_and(|r| r.contains("insufficient bands"))
    );
    assert!(pts[1]["sigma_over_tau_s_per_m_s"].is_null());
    assert!(pts[1]["seebeck_v_per_k"].is_null());
    assert!(pts[1]["kappa_e_over_tau_w_per_m_k_s"].is_null());

    // Check CSV header metadata and rows.
    let csv_text = fs::read_to_string(out_dir.join("transport.csv")).unwrap();
    assert!(csv_text.contains("# mu_reference: fermi"));
    assert!(csv_text.contains(
        "quadrature: tricubic_hermite, subgrid: Some(12), quadrature_qualification: tricubic_hermite_qualified_tested_na_ntype_mgo_only, diagnostic_only: false"
    ));
    assert!(
        csv_text.contains(
            "# qualified_scope: tested_fixed_mu_3d_nonmagnetic_nc_pw_na_and_ntype_mgo_only"
        )
    );
    assert!(csv_text.contains("# input_sha256:"));
    assert!(csv_text.contains("upf_sha256:"));
    assert!(csv_text.contains("max_nscf_residual_ha:"));
    let data_lines: Vec<&str> = csv_text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .collect();
    assert_eq!(data_lines.len(), 3); // header + 2 data rows
    let row0: Vec<&str> = data_lines[1].split(',').collect();
    assert_eq!(row0.len(), 33); // 6 metadata + 27 tensor entries
    assert_eq!(row0[4], "ok");
    let csv_sxx: f64 = row0[6].parse().unwrap();
    assert!(((csv_sxx - sxx) / sxx).abs() < 1e-12);
    // Row 1 must contain insufficient_bands and empty tensor fields.
    assert!(data_lines[2].contains(",insufficient_bands,"));
    assert!(data_lines[2].ends_with(&",".repeat(27)));
}

#[test]
fn cli_transport_rejects_kpath_spin_and_aborts_on_degeneracy() {
    let case = Case::new("guards");

    // 1. Reject band-plot [bands] k-path without uniform full-BZ [transport].k_mesh.
    let kpath_in = case.write_input(
        "kpath",
        &format!(
            "{BASE_METAL}
[bands]
points_per_segment = 4
points = [
  {{ label = \"G\", fractional = [0.0, 0.0, 0.0] }},
  {{ label = \"X\", fractional = [0.5, 0.0, 0.0] }},
]
"
        ),
    );
    let out = case.run(&kpath_in, "out_kpath", &[]);
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("k-path") || stderr.contains("k_mesh"),
        "stderr: {stderr}"
    );

    // 2. Reject collinear spin.
    let spin_in = case.write_input(
        "spin",
        &format!(
            "{BASE_METAL}
[spin]
mode = \"collinear\"
[transport]
k_mesh = [2, 2, 2]
"
        ),
    );
    let out = case.run(&spin_in, "out_spin", &[]);
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("non-magnetic") || stderr.contains("spin-unpolarized"),
        "stderr: {stderr}"
    );

    // 3. Abort with diagnostic on transport-significant degeneracy (forced via large tol)
    //    under BOTH default tricubic_hermite and explicit diagnostic direct.
    let deg_in = case.write_input(
        "deg",
        &format!(
            "{BASE_METAL}
[transport]
k_mesh = [2, 2, 2]
k_shift = [0.5, 0.5, 0.5]
bands = 6
degeneracy_tolerance_ha = 10.0
"
        ),
    );
    for (tag, extra) in [
        ("out_deg_default_hermite", &[][..]),
        ("out_deg_direct", &["--quadrature", "direct"][..]),
    ] {
        let out = case.run(&deg_in, tag, extra);
        assert!(!out.status.success(), "{tag}: degeneracy must abort");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("degeneracy") && stderr.contains("out of scope"),
            "{tag} stderr: {stderr}"
        );
        assert!(!case.0.join(tag).join("transport.json").exists());
        let st: Value = serde_json::from_str(
            &fs::read_to_string(case.0.join(tag).join("transport_run_status.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(st["status"], "failed");
        assert!(
            st["error"]
                .as_str()
                .is_some_and(|e| e.contains("degeneracy"))
        );
    }
}

#[test]
fn cli_transport_export_bands_protects_inputs_outputs_links_and_valid_export() {
    let case = Case::new("export-guards");
    let input = case.write_input(
        "metal",
        &format!(
            "{BASE_METAL}
[transport]
k_mesh = [2, 2, 2]
k_shift = [0.5, 0.5, 0.5]
bands = 6
band_solver = \"dense\"
temperatures_k = [300.0]
mu_ev = [0.0]
"
        ),
    );
    let upf_path = case.0.join("metal.upf");
    let input_orig = fs::read(&input).unwrap();
    let upf_orig = fs::read(&upf_path).unwrap();

    let assert_refused_before_scf = |label: &str, out_name: &str, export_arg: &Path| {
        let export_str = export_arg.to_str().unwrap();
        let out = case.run(&input, out_name, &["--export-bands", export_str]);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success(),
            "{label}: expected failure, got success\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        assert!(
            !stdout.contains("SCF converged:"),
            "{label}: SCF must not be entered on path collision!\nstdout:\n{stdout}"
        );
        assert_eq!(
            fs::read(&input).unwrap(),
            input_orig,
            "{label}: input TOML modified!"
        );
        assert_eq!(
            fs::read(&upf_path).unwrap(),
            upf_orig,
            "{label}: UPF modified!"
        );
    };

    // 1. Direct collision with input TOML (absolute & relative-with-dotdot).
    assert_refused_before_scf("input_toml_abs", "out_c1", &input);
    let rel_input = case.0.join("out_c2/../metal.toml");
    assert_refused_before_scf("input_toml_dotdot", "out_c2", &rel_input);

    // 2. Collision with read UPF.
    assert_refused_before_scf("upf_collision", "out_c3", &upf_path);

    // 3. Collision with planned outputs (transport.json, transport.csv, results.json, transport_run_status.json).
    for name in [
        "transport.json",
        "transport.csv",
        "results.json",
        "transport_run_status.json",
    ] {
        let out_name = format!("out_alias_{name}");
        let dest = case.0.join(&out_name).join(name);
        assert_refused_before_scf(name, &out_name, &dest);
    }

    // 4. Symlink and hardlink collisions (Unix).
    #[cfg(unix)]
    {
        let sym_target = case.0.join("sym_target.txt");
        fs::write(&sym_target, b"keep-sym").unwrap();
        let sym_path = case.0.join("bands_sym.json");
        std::os::unix::fs::symlink(&sym_target, &sym_path).unwrap();
        assert_refused_before_scf("symlink_export", "out_sym", &sym_path);
        assert_eq!(fs::read(&sym_target).unwrap(), b"keep-sym");

        let hl_a = case.0.join("hl_a.json");
        let hl_b = case.0.join("hl_b.json");
        fs::write(&hl_a, b"keep-hl").unwrap();
        fs::hard_link(&hl_a, &hl_b).unwrap();
        assert_refused_before_scf("hardlink_export", "out_hl", &hl_b);
        assert_eq!(fs::read(&hl_a).unwrap(), b"keep-hl");

        // Symlinked directory pointing to input dir -> alias to input TOML.
        let dir_sym = case.0.join("dir_alias");
        std::os::unix::fs::symlink(&case.0, &dir_sym).unwrap();
        assert_refused_before_scf(
            "dir_symlink_to_input",
            "out_dirsym",
            &dir_sym.join("metal.toml"),
        );
    }

    // 5. Normal non-colliding path succeeds and writes valid `baandi_transport_bands_v1` schema.
    let valid_export = case.0.join("exports/bands_ok.json");
    let out = case.run(
        &input,
        "out_valid_exp",
        &["--export-bands", valid_export.to_str().unwrap()],
    );
    assert!(
        out.status.success(),
        "valid export failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let band_doc: Value =
        serde_json::from_str(&fs::read_to_string(&valid_export).unwrap()).unwrap();
    assert_eq!(band_doc["kind"], "baandi_transport_bands_v1");
    assert_eq!(band_doc["k_mesh"], serde_json::json!([2, 2, 2]));
    assert_eq!(band_doc["kpoints"].as_array().unwrap().len(), 8);
    let tr_doc: Value = serde_json::from_str(
        &fs::read_to_string(case.0.join("out_valid_exp/transport.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(tr_doc["kind"], "baandi_transport_crta_t1");
    assert_eq!(band_doc["run_id"], tr_doc["run_id"]);
}

#[test]
fn cli_transport_stale_output_distinguished_after_cli_override_failure_and_radial_guard() {
    let case = Case::new("stale-and-radial");
    let input = case.write_input(
        "metal",
        &format!(
            "{BASE_METAL}
[transport]
k_mesh = [2, 2, 2]
k_shift = [0.5, 0.5, 0.5]
bands = 6
band_solver = \"dense\"
temperatures_k = [300.0]
mu_ev = [0.0]
"
        ),
    );

    // 1. Succeed at 500 K via CLI override into `out_shared`.
    let ok = case.run(&input, "out_shared", &["--temperature", "500.0"]);
    assert!(
        ok.status.success(),
        "500 K run failed:\n{}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let out_dir = case.0.join("out_shared");
    let csv_500 = fs::read(out_dir.join("transport.csv")).unwrap();
    let json_500 = fs::read(out_dir.join("transport.json")).unwrap();
    let res_500 = fs::read(out_dir.join("results.json")).unwrap();
    let tr_500: Value = serde_json::from_slice(&json_500).unwrap();
    let st_500: Value = serde_json::from_str(
        &fs::read_to_string(out_dir.join("transport_run_status.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(tr_500["run_status"], "completed");
    assert_eq!(st_500["status"], "completed");
    assert_eq!(st_500["run_id"], tr_500["run_id"]);
    assert_eq!(
        tr_500["applied_options"]["temperatures_k"],
        serde_json::json!([500.0])
    );

    // 2. Fail on the SAME TOML into the SAME `out_shared` with only a CLI override (`--temp 0.0`).
    let fail = case.run(&input, "out_shared", &["--temperature", "0.0"]);
    assert!(!fail.status.success());
    let fail_stdout = String::from_utf8_lossy(&fail.stdout);
    assert!(
        !fail_stdout.contains("SCF converged:"),
        "T=0 must fail before SCF!\nstdout:\n{fail_stdout}"
    );
    // Previous 500 K success outputs must NOT be deleted or modified.
    assert_eq!(fs::read(out_dir.join("transport.csv")).unwrap(), csv_500);
    assert_eq!(fs::read(out_dir.join("transport.json")).unwrap(), json_500);
    assert_eq!(fs::read(out_dir.join("results.json")).unwrap(), res_500);

    // Even though input_sha256 is identical, run status receipt distinguishes the failed run
    // via run_id, status == "failed", and applied_options.
    let st_fail: Value = serde_json::from_str(
        &fs::read_to_string(out_dir.join("transport_run_status.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(st_fail["input_sha256"], tr_500["input_sha256"]);
    assert_eq!(st_fail["status"], "failed");
    assert_ne!(st_fail["run_id"], tr_500["run_id"]);
    assert_eq!(
        st_fail["applied_options"]["temperatures_k"],
        serde_json::json!([0.0])
    );
    assert_eq!(st_fail["previous_results_preserved"], true);

    // 3. Reject non-default `pseudo.radial_even_rule = "simpson_quadratic_end"` early before SCF.
    let rad_in = case.write_input(
        "radial_nondefault",
        &format!(
            "{BASE_METAL}
[pseudo]
radial_even_rule = \"simpson_quadratic_end\"
[transport]
k_mesh = [2, 2, 2]
k_shift = [0.5, 0.5, 0.5]
bands = 6
"
        ),
    );
    let rad_out = case.run(&rad_in, "out_radial", &[]);
    assert!(!rad_out.status.success());
    let rad_stdout = String::from_utf8_lossy(&rad_out.stdout);
    let rad_stderr = String::from_utf8_lossy(&rad_out.stderr);
    assert!(
        !rad_stdout.contains("SCF converged:"),
        "non-default radial_even_rule must fail before SCF!\nstdout:\n{rad_stdout}"
    );
    assert!(
        rad_stderr.contains("radial_even_rule"),
        "stderr:\n{rad_stderr}"
    );
    assert!(!case.0.join("out_radial/transport.json").exists());
}

#[test]
fn cli_transport_tricubic_hermite_quadrature_and_guard() {
    let case = Case::new("tricubic-hermite");
    let input = case.write_input(
        "metal_h",
        &format!(
            "{BASE_METAL}
[transport]
k_mesh = [2, 2, 2]
k_shift = [0.5, 0.5, 0.5]
bands = 6
band_solver = \"dense\"
temperatures_k = [300.0]
mu_ev = [0.0]
"
        ),
    );

    // 1. Invalid quadrature / invalid subgrid fail before SCF.
    for (name, args) in [
        ("bad_quad", &["--quadrature", "tetrahedron"][..]),
        (
            "subgrid_with_direct",
            &["--quadrature", "direct", "--subgrid", "4"][..],
        ),
        (
            "zero_subgrid",
            &["--quadrature", "tricubic_hermite", "--subgrid", "0"][..],
        ),
    ] {
        let out = case.run(&input, name, args);
        assert!(!out.status.success(), "{name} should fail");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            !stdout.contains("SCF converged:"),
            "{name} must fail before SCF!\nstdout:\n{stdout}"
        );
    }

    // 2. Valid tricubic_hermite CLI run succeeds and records quadrature/subgrid provenance.
    let ok = case.run(
        &input,
        "out_hermite",
        &["--quadrature", "tricubic_hermite", "--subgrid", "4"],
    );
    assert!(
        ok.status.success(),
        "tricubic_hermite CLI failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&ok.stdout),
        String::from_utf8_lossy(&ok.stderr)
    );
    let doc: Value = serde_json::from_str(
        &fs::read_to_string(case.0.join("out_hermite/transport.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(doc["sampling"]["quadrature"], "tricubic_hermite");
    assert_eq!(doc["sampling"]["subgrid"], 4);
    assert_eq!(
        doc["sampling"]["quadrature_qualification"],
        "tricubic_hermite_qualified_tested_na_ntype_mgo_only"
    );
    assert_eq!(
        doc["sampling"]["qualified_scope"],
        "tested_fixed_mu_3d_nonmagnetic_nc_pw_na_and_ntype_mgo_only"
    );
    assert_eq!(doc["sampling"]["diagnostic_only"], false);
    assert!(
        doc["sampling"]["quadrature_qualification_note"]
            .as_str()
            .is_some_and(|s| s.contains("fixed-mu") && s.contains("Na") && s.contains("MgO"))
    );
    assert_eq!(doc["mu_reference"]["mode"], "fermi");
    assert_eq!(doc["mu_reference"]["quadrature"], "tricubic_hermite");
    assert_eq!(doc["applied_options"]["quadrature"], "tricubic_hermite");
    assert_eq!(doc["applied_options"]["subgrid"], 4);
    assert_eq!(doc["points"][0]["status"], "ok");
    let target_ne = doc["sampling"]["electrons"].as_f64().unwrap();
    let got_ne = doc["points"][0]["electron_count"].as_f64().unwrap();
    assert!(
        (got_ne - target_ne).abs() <= 1e-10,
        "Hermite mu_reference=fermi at offset 0 must close charge neutrality: got {got_ne}, target {target_ne}"
    );
    assert!(
        doc["points"][0]["diagnostics"]["schur_min_eigenvalue_au"]
            .as_f64()
            .unwrap()
            >= 0.0
    );
    let csv = fs::read_to_string(case.0.join("out_hermite/transport.csv")).unwrap();
    assert!(csv.contains(
        "quadrature: tricubic_hermite, subgrid: Some(4), quadrature_qualification: tricubic_hermite_qualified_tested_na_ntype_mgo_only, diagnostic_only: false"
    ));

    // 3. Explicit diagnostic opt-in (`--quadrature direct`) on 3^3 metal succeeds with
    //    unmistakable diagnostic/unconverged provenance and stderr warning (never production).
    let input_3 = case.write_input(
        "metal_direct_diag",
        &format!(
            "{BASE_METAL}
[transport]
k_mesh = [3, 3, 3]
k_shift = [0.5, 0.5, 0.5]
bands = 6
band_solver = \"dense\"
temperatures_k = [300.0]
mu_ev = [0.0]
"
        ),
    );
    let diag = case.run(&input_3, "out_direct_diag", &["--quadrature", "direct"]);
    assert!(
        diag.status.success(),
        "explicit diagnostic direct failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&diag.stdout),
        String::from_utf8_lossy(&diag.stderr)
    );
    let diag_stderr = String::from_utf8_lossy(&diag.stderr);
    assert!(
        diag_stderr.contains("diagnostic/unconverged")
            && diag_stderr.contains("NOT supported production accuracy"),
        "explicit direct must emit diagnostic warning on stderr:\n{diag_stderr}"
    );
    let diag_doc: Value = serde_json::from_str(
        &fs::read_to_string(case.0.join("out_direct_diag/transport.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(diag_doc["sampling"]["quadrature"], "direct");
    assert!(diag_doc["sampling"]["subgrid"].is_null());
    assert_eq!(
        diag_doc["sampling"]["quadrature_qualification"],
        "direct_diagnostic_unconverged_unqualified"
    );
    assert_eq!(
        diag_doc["sampling"]["qualified_scope"],
        "diagnostic_unconverged_formula_and_same_grid_only_not_for_production"
    );
    assert_eq!(diag_doc["sampling"]["diagnostic_only"], true);
    assert_eq!(diag_doc["applied_options"]["quadrature"], "direct");
    assert!(diag_doc["applied_options"]["subgrid"].is_null());
    assert_eq!(diag_doc["points"][0]["status"], "ok");
    let diag_st: Value = serde_json::from_str(
        &fs::read_to_string(case.0.join("out_direct_diag/transport_run_status.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(diag_st["status"], "completed");
    assert_eq!(
        diag_st["quadrature_qualification"],
        "direct_diagnostic_unconverged_unqualified"
    );
    assert_eq!(diag_st["diagnostic_only"], true);
    let diag_csv = fs::read_to_string(case.0.join("out_direct_diag/transport.csv")).unwrap();
    assert!(diag_csv.contains(
        "quadrature: direct, subgrid: None, quadrature_qualification: direct_diagnostic_unconverged_unqualified, diagnostic_only: true"
    ));
    assert!(diag_csv.contains(
        "# qualified_scope: diagnostic_unconverged_formula_and_same_grid_only_not_for_production"
    ));

    // 4. Default tricubic_hermite rejects k_mesh with dimension < 2 before SCF and in `validate`.
    let mesh1_in = case.write_input(
        "mesh_1x2x2",
        &format!(
            "{BASE_METAL}
[transport]
k_mesh = [1, 2, 2]
bands = 6
"
        ),
    );
    let mesh1_out = case.run(&mesh1_in, "out_mesh1", &[]);
    assert!(!mesh1_out.status.success());
    assert!(!String::from_utf8_lossy(&mesh1_out.stdout).contains("SCF converged:"));
    let mesh1_err = String::from_utf8_lossy(&mesh1_out.stderr);
    assert!(
        mesh1_err.contains("k_mesh dimensions >= 2"),
        "expected k_mesh >= 2 error:\n{mesh1_err}"
    );

    // 5. `baandi validate` rejects invalid [transport] quadrature/subgrid/k_mesh combinations up front.
    for (tag, extra) in [
        (
            "val_bad_quad",
            "[transport]\nquadrature = \"tetrahedron\"\n",
        ),
        (
            "val_direct_subgrid",
            "[transport]\nquadrature = \"direct\"\nsubgrid = 4\n",
        ),
        ("val_zero_subgrid", "[transport]\nsubgrid = 0\n"),
        ("val_mesh1", "[transport]\nk_mesh = [1, 2, 2]\n"),
    ] {
        let p = case.write_input(tag, &format!("{BASE_METAL}{extra}"));
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_dft-cli"));
        cmd.current_dir(&case.0)
            .args(["validate", p.to_str().unwrap()]);
        let out = cmd.output().unwrap();
        assert!(
            !out.status.success(),
            "validate {tag} should fail!\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // 6. `baandi transport --help` explicitly documents default tricubic_hermite (tested Na/n-type MgO only)
    //    and diagnostic/unconverged direct opt-in.
    let help = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
        .args(["transport", "--help"])
        .output()
        .unwrap();
    assert!(help.status.success());
    let help_txt = String::from_utf8_lossy(&help.stdout);
    assert!(
        help_txt.contains("tricubic_hermite")
            && help_txt.contains("Na")
            && help_txt.contains("MgO")
            && help_txt.contains("diagnostic/unconverged")
            && help_txt.contains("default 12"),
        "transport --help missing explicit scope/defaults:\n{help_txt}"
    );
}

#[test]
fn cli_transport_rejects_nondefault_radial_rule_across_preflight_compat_and_single_entry() {
    let case = Case::new("radial-guard-all-paths");
    fs::write(
        case.0.join("metal_si.upf"),
        synthetic_metal_upf().replace("element=\"Xx\"", "element=\"Si\""),
    )
    .unwrap();
    let base_si = BASE_METAL
        .replace("species = \"Xx\"", "species = \"Si\"")
        .replace("Xx = \"metal.upf\"", "Si = \"metal_si.upf\"");

    let run_subcmd = |args: &[&str]| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_dft-cli"));
        for (key, _) in std::env::vars().filter(|(k, _)| k.starts_with("BAANDI_")) {
            cmd.env_remove(key);
        }
        cmd.current_dir(&case.0);
        cmd.args(args);
        cmd.output().unwrap()
    };

    // 1. `baandi validate` with `[transport]` + explicit `pseudo.radial_even_rule = "simpson_quadratic_end"`
    //    must reject up front so it never appears supported.
    let explicit_rad = case.write_input(
        "explicit_radial",
        &format!(
            "{base_si}
[pseudo]
radial_even_rule = \"simpson_quadratic_end\"
[transport]
k_mesh = [2, 2, 2]
k_shift = [0.5, 0.5, 0.5]
bands = 6
"
        ),
    );
    let pre_rad = run_subcmd(&["validate", explicit_rad.to_str().unwrap()]);
    assert!(
        !pre_rad.status.success(),
        "validate must reject [transport] + non-default radial_even_rule!\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&pre_rad.stdout),
        String::from_utf8_lossy(&pre_rad.stderr)
    );
    let pre_rad_err = format!(
        "{}{}",
        String::from_utf8_lossy(&pre_rad.stdout),
        String::from_utf8_lossy(&pre_rad.stderr)
    );
    assert!(
        pre_rad_err.contains("radial_even_rule") || pre_rad_err.contains("simpson_3_8"),
        "expected radial_even_rule reason in validate output:\n{pre_rad_err}"
    );

    // 2. `[compat] mode = "reference"` (which implies `radial_even_rule = "simpson_quadratic_end"`)
    //    must be rejected by both `validate` and `baandi transport` before SCF.
    let compat_ref = case.write_input(
        "compat_reference",
        &format!(
            "{}
[compat]
mode = \"reference\"
[transport]
k_mesh = [2, 2, 2]
k_shift = [0.5, 0.5, 0.5]
bands = 6
",
            base_si.replace("functional = \"lda\"", "functional = \"pbe\"")
        ),
    );
    let pre_compat = run_subcmd(&["validate", compat_ref.to_str().unwrap()]);
    assert!(
        !pre_compat.status.success(),
        "validate must reject [transport] + compat.mode=reference!\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&pre_compat.stdout),
        String::from_utf8_lossy(&pre_compat.stderr)
    );
    let tr_compat = case.run(&compat_ref, "out_compat", &[]);
    assert!(!tr_compat.status.success());
    assert!(!String::from_utf8_lossy(&tr_compat.stdout).contains("SCF converged:"));

    // 3. Single-entry `baandi -i <file>` with `[task] type = "transport"` + non-default radial rule
    //    must fail before SCF without writing transport.json.
    let single_entry = case.write_input(
        "single_entry_radial",
        &format!(
            "{base_si}
[task]
type = \"transport\"
[pseudo]
radial_even_rule = \"simpson_quadratic_end\"
[output]
directory = \"out_single_entry\"
[transport]
k_mesh = [2, 2, 2]
k_shift = [0.5, 0.5, 0.5]
bands = 6
"
        ),
    );
    let se_out = run_subcmd(&["-i", single_entry.to_str().unwrap()]);
    assert!(!se_out.status.success());
    assert!(!String::from_utf8_lossy(&se_out.stdout).contains("SCF converged:"));
    assert!(!case.0.join("out_single_entry/transport.json").exists());

    // 4. `baandi transport` on a TOML WITHOUT `[transport]` table + non-default radial rule
    //    must still fail before SCF (under both default tricubic_hermite and explicit direct).
    let no_table_rad = case.write_input(
        "no_table_radial",
        &format!(
            "{base_si}
[pseudo]
radial_even_rule = \"simpson_quadratic_end\"
"
        ),
    );
    for (tag, extra) in [
        ("out_no_table", &[][..]),
        ("out_no_table_direct", &["--quadrature", "direct"][..]),
    ] {
        let nt_out = case.run(&no_table_rad, tag, extra);
        assert!(!nt_out.status.success());
        assert!(!String::from_utf8_lossy(&nt_out.stdout).contains("SCF converged:"));
    }

    // 5. Unverified `pseudo.local_mesh` (`qe_like` / `qe_like_g0`) must also fail closed across
    //    `baandi validate`, single-entry `baandi -i`, and `baandi transport` before SCF.
    for local_mesh in ["qe_like", "qe_like_g0"] {
        let lm_in = case.write_input(
            &format!("local_mesh_{local_mesh}"),
            &format!(
                "{base_si}
[task]
type = \"transport\"
[pseudo]
local_mesh = \"{local_mesh}\"
[output]
directory = \"out_lm_{local_mesh}\"
[transport]
k_mesh = [2, 2, 2]
k_shift = [0.5, 0.5, 0.5]
bands = 6
"
            ),
        );
        let pre_lm = run_subcmd(&["validate", lm_in.to_str().unwrap()]);
        assert!(
            !pre_lm.status.success(),
            "validate must reject [transport] + pseudo.local_mesh={local_mesh}"
        );
        let se_lm = run_subcmd(&["-i", lm_in.to_str().unwrap()]);
        assert!(!se_lm.status.success());
        assert!(!String::from_utf8_lossy(&se_lm.stdout).contains("SCF converged:"));
        assert!(
            !case
                .0
                .join(format!("out_lm_{local_mesh}/transport.json"))
                .exists()
        );
        let tr_lm = case.run(&lm_in, &format!("out_tr_lm_{local_mesh}"), &[]);
        assert!(!tr_lm.status.success());
        assert!(!String::from_utf8_lossy(&tr_lm.stdout).contains("SCF converged:"));
    }
}

fn synthetic_insulator_upf() -> String {
    let points = 401usize;
    let end = 10.0_f64;
    let r0 = 0.01_f64;
    let dx = (1.0 + end / r0).ln() / (points - 1) as f64;
    let r: Vec<f64> = (0..points).map(|i| r0 * (i as f64 * dx).exp_m1()).collect();
    let rab: Vec<f64> = r.iter().map(|rv| dx * (rv + r0)).collect();
    let vloc: Vec<f64> = r.iter().map(|&rv| -4.0 / rv.hypot(1.0)).collect();
    let beta0: Vec<f64> = r.iter().map(|&rv| rv * (-rv * rv / 1.2).exp()).collect();
    let beta1: Vec<f64> = r
        .iter()
        .map(|&rv| rv * rv * (-rv * rv / 1.5).exp())
        .collect();
    let dij = [0.6_f64, 0.0, 0.0, -0.5];
    let rhoatom: Vec<f64> = r
        .iter()
        .map(|&rv| {
            let a = 1.3_f64;
            let norm = 8.0 / (a * a * a * std::f64::consts::PI.sqrt());
            norm * rv * rv * (-rv * rv / (a * a)).exp()
        })
        .collect();
    let fmt = |v: &[f64]| {
        v.iter()
            .map(|x| format!("{x:.16e}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    format!(
        r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC wide-gap insulator test fixture.</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="He" pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PW" z_valence="2" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="1" l_max_rho="0" l_local="-1" mesh_size="{points}" number_of_wfc="0" number_of_proj="2" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="{end}" zmesh="2"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH>
<PP_LOCAL>{}</PP_LOCAL>
<PP_NONLOCAL>
<PP_BETA.1 index="1" angular_momentum="0" cutoff_radius="{end}" cutoff_radius_index="{points}">{}</PP_BETA.1>
<PP_BETA.2 index="2" angular_momentum="1" cutoff_radius="{end}" cutoff_radius_index="{points}">{}</PP_BETA.2>
<PP_DIJ>{}</PP_DIJ>
</PP_NONLOCAL>
<PP_RHOATOM>{}</PP_RHOATOM></UPF>"#,
        fmt(&r),
        fmt(&rab),
        fmt(&vloc),
        fmt(&beta0),
        fmt(&beta1),
        fmt(&dij),
        fmt(&rhoatom),
    )
}

#[test]
fn cli_transport_rejects_wide_gap_fermi_plateau_with_vbm_absolute_guidance() {
    let case = Case::new("wide-gap-fermi");
    fs::write(case.0.join("insulator.upf"), synthetic_insulator_upf()).unwrap();
    let input = case.write_input(
        "insulator",
        r#"
[system]
name = "T1 synthetic wide-gap cubic insulator"
lattice_unit = "bohr"
lattice_vectors = [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]

[[system.atoms]]
species = "He"
fractional = [0.0, 0.0, 0.0]

[pseudopotentials]
He = "insulator.upf"

[basis]
ecutwfc_ry = 10.0
kgrid = [2, 2, 2]
kshift = [0.5, 0.5, 0.5]

[xc]
functional = "lda-pw"

[occupations]
mode = "fixed"

[scf]
max_iterations = 100

[transport]
k_mesh = [2, 2, 2]
k_shift = [0.5, 0.5, 0.5]
bands = 6
band_solver = "dense"
eigen_tolerance_ha = 1e-10
temperatures_k = [300.0]
mu_ev = [0.0]
mu_reference = "fermi"
"#,
    );

    // 1. Default tricubic_hermite (omitting --quadrature), explicit tricubic_hermite, and
    //    explicit diagnostic direct must all reject wide-gap automatic mu_reference="fermi"
    //    fail-closed (even though rounded N matches 2.0) and guide callers to vbm/absolute.
    for (tag, args) in [
        ("fermi_default_hermite", &[][..]),
        ("fermi_direct", &["--quadrature", "direct"][..]),
        (
            "fermi_hermite",
            &["--quadrature", "tricubic_hermite", "--subgrid", "4"][..],
        ),
    ] {
        let out = case.run(&input, tag, args);
        assert!(
            !out.status.success(),
            "{tag}: wide-gap automatic fermi must fail-closed!\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("unresolved automatic Fermi level")
                && stderr.contains("vbm")
                && stderr.contains("absolute"),
            "{tag}: expected wide-gap plateau guidance in stderr:\n{stderr}"
        );
        assert!(!case.0.join(tag).join("transport.json").exists());
        let st: Value = serde_json::from_str(
            &fs::read_to_string(case.0.join(tag).join("transport_run_status.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(st["status"], "failed");
        assert!(st["error"].as_str().is_some_and(
            |e| e.contains("unresolved automatic Fermi level")
                && e.contains("vbm")
                && e.contains("absolute")
        ));
    }

    // 2. Explicit mu_reference="vbm" and "absolute" succeed cleanly on the same wide-gap insulator
    //    under tricubic_hermite (tested fixed-mu path) without spurious Fermi failure.
    for (tag, extra) in [
        (
            "vbm_hermite",
            &[
                "--quadrature",
                "tricubic_hermite",
                "--subgrid",
                "4",
                "--mu-reference",
                "vbm",
                "--mu",
                "0.0",
            ][..],
        ),
        (
            "abs_hermite",
            &[
                "--quadrature",
                "tricubic_hermite",
                "--subgrid",
                "4",
                "--mu-reference",
                "absolute",
                "--mu",
                "0.0",
            ][..],
        ),
    ] {
        let out = case.run(&input, tag, extra);
        assert!(
            out.status.success(),
            "{tag}: explicit fixed-mu reference should succeed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let doc: Value = serde_json::from_str(
            &fs::read_to_string(case.0.join(tag).join("transport.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            doc["sampling"]["quadrature_qualification"],
            "tricubic_hermite_qualified_tested_na_ntype_mgo_only"
        );
        assert_eq!(doc["sampling"]["diagnostic_only"], false);
        assert!(doc["mu_reference"]["mode"].as_str().is_some());
    }
}
