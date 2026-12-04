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

    // Check required provenance fields.
    assert_eq!(doc["kind"], "baandi_transport_crta_t1");
    assert_eq!(doc["mu_reference"]["mode"], "fermi");
    assert_eq!(doc["sampling"]["k_mesh"], serde_json::json!([3, 3, 3]));
    assert_eq!(doc["sampling"]["k_points"], 27);
    assert_eq!(doc["sampling"]["bands"], 6);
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

    // 3. Abort with diagnostic on transport-significant degeneracy (forced via large tol).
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
    let out = case.run(&deg_in, "out_deg", &[]);
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("degeneracy") && stderr.contains("out of scope"),
        "stderr: {stderr}"
    );
    assert!(!case.0.join("out_deg/transport.json").exists());
}
