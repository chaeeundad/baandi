//! S5 CLI Integration Tests: `[mixed_basis]` analytic stress (`results.json` schema,
//! `per_term.pulay`, `derivative_ledger`) and variable-cell relaxation (`baandi relax`
//! with `mode = "cell"`).

use dft_physics::data::erf;
use serde_json::Value;
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "baandi-mixed-basis-stress-cli-{}-{name}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn fmt_arr(v: &[f64]) -> String {
    v.iter()
        .map(|x| format!("{x:.17e}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn write_synthetic_upf(dir: &Path, filename: &str) -> PathBuf {
    let path = dir.join(filename);
    let points = 161usize;
    let z = 2.0;
    let rc = 0.75;
    let end = 12.0;
    let r0 = 0.02;
    let dx = (1.0_f64 + end / r0).ln() / (points - 1) as f64;
    let r: Vec<f64> = (0..points).map(|i| r0 * (i as f64 * dx).exp_m1()).collect();
    let rab: Vec<f64> = r.iter().map(|rv| dx * (rv + r0)).collect();
    let local: Vec<f64> = r
        .iter()
        .map(|&rv| {
            if rv == 0.0 {
                -4.0 * z / (rc * PI.sqrt())
            } else {
                -2.0 * z * erf(rv / rc) / rv
            }
        })
        .collect();
    let beta_s: Vec<f64> = r.iter().map(|&rv| rv * (-1.4 * rv * rv).exp()).collect();
    let beta_p: Vec<f64> = r
        .iter()
        .map(|&rv| rv * rv * (-1.1 * rv * rv).exp())
        .collect();
    let chi_s: Vec<f64> = r.iter().map(|&rv| rv * (-1.2 * rv * rv).exp()).collect();
    let chi_p: Vec<f64> = r
        .iter()
        .map(|&rv| rv * rv * (-0.9 * rv * rv).exp())
        .collect();
    let rho_atom: Vec<f64> = r
        .iter()
        .map(|&rv| {
            4.0 * PI
                * rv
                * rv
                * (z / (PI.powf(1.5) * 0.85_f64.powi(3)))
                * (-(rv / 0.85).powi(2)).exp()
        })
        .collect();
    let xml = format!(
        r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC MIXED BASIS STRESS CLI TEST</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="He"
pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F"
has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PZ"
z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="1" l_max_rho="0"
l_local="-1" mesh_size="{points}" number_of_wfc="2" number_of_proj="2" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH>
<PP_LOCAL>{}</PP_LOCAL>
<PP_NONLOCAL>
<PP_BETA.1 index="1" angular_momentum="0" cutoff_radius="12" cutoff_radius_index="{points}">{}</PP_BETA.1>
<PP_BETA.2 index="2" angular_momentum="1" cutoff_radius="12" cutoff_radius_index="{points}">{}</PP_BETA.2>
<PP_DIJ>1.8 0.0 0.0 2.4</PP_DIJ>
</PP_NONLOCAL>
<PP_RHOATOM>{}</PP_RHOATOM>
<PP_PSWFC>
<PP_CHI.1 l="0" label="1s" occupation="2">{}</PP_CHI.1>
<PP_CHI.2 l="1" label="2p" occupation="0">{}</PP_CHI.2>
</PP_PSWFC></UPF>"#,
        fmt_arr(&r),
        fmt_arr(&rab),
        fmt_arr(&local),
        fmt_arr(&beta_s),
        fmt_arr(&beta_p),
        fmt_arr(&rho_atom),
        fmt_arr(&chi_s),
        fmt_arr(&chi_p),
    );
    fs::write(&path, xml).unwrap();
    path
}

fn run_baandi(subcommand: &str, input: &Path, out: Option<&Path>) -> std::process::Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_dft-cli"));
    cmd.arg(subcommand)
        .arg(input)
        .env("BAANDI_XC_SCREEN_NEGATIVE", "off");
    if let Some(dir) = out {
        cmd.arg("--output-dir").arg(dir);
    }
    cmd.output().unwrap()
}

fn max_abs_tensor(t: &Value) -> f64 {
    t.as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row.as_array().unwrap().iter())
        .map(|v| v.as_f64().unwrap().abs())
        .fold(0.0_f64, f64::max)
}

#[test]
fn cli_mixed_basis_stress_json_schema_and_pulay_term() {
    let dir = temp_dir("stress-run");
    write_synthetic_upf(&dir, "he.xml");
    let input = dir.join("input.toml");
    let out = dir.join("out");
    fs::write(
        &input,
        r#"[system]
name = "skewed_he2_stress"
lattice_unit = "bohr"
lattice_vectors = [[6.2, 0.35, -0.15], [0.20, 6.5, 0.25], [-0.10, 0.18, 6.0]]
[[system.atoms]]
species = "He"
fractional = [0.18, 0.22, 0.27]
[[system.atoms]]
species = "He"
fractional = [0.56, 0.61, 0.59]

[pseudopotentials]
He = "he.xml"

[basis]
ecutwfc_ry = 3.2
kpoints = [[0.15, -0.20, 0.25, 1.0]]

[xc]
functional = "lda-pz"

[scf]
max_iterations = 60
standard_threshold_ha = 1e-10
nbands = 4

[symmetry]
mode = "off"

[mixed_basis]
ecutaug_ry = 6.4
enrichment = "pswfc_radial_deriv"

[output]
forces = true
stress = true
"#,
    )
    .unwrap();

    let val = run_baandi("validate", &input, None);
    assert!(
        val.status.success(),
        "validate failed: {}",
        String::from_utf8_lossy(&val.stderr)
    );

    let run = run_baandi("run", &input, Some(&out));
    assert!(
        run.status.success(),
        "run failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );

    let results: Value =
        serde_json::from_slice(&fs::read(out.join("results.json")).unwrap()).unwrap();
    let stress = &results["stress"];
    assert_eq!(stress["status"], "available");
    assert_eq!(stress["basis_protocol"], "frozen_miller_set");
    assert!(
        stress["antisymmetric_norm_ha_bohr3"].as_f64().unwrap() < 1e-10,
        "antisymmetric_norm too large: {}",
        stress["antisymmetric_norm_ha_bohr3"]
    );
    assert!(
        max_abs_tensor(&stress["per_term"]["pulay"]) > 1e-6,
        "expected non-trivial Pulay stress term in results.json: {}",
        stress["per_term"]["pulay"]
    );
    let ledger = stress["derivative_ledger"]
        .as_array()
        .expect("derivative_ledger array");
    assert!(
        ledger.iter().any(|e| {
            e["term_id"] == "pulay"
                && e["active"] == true
                && e["stress_capability"] == "available"
                && e["owner"] == "physics::mixed_basis"
        }),
        "pulay stress ledger entry missing or unavailable: {ledger:?}"
    );
}

#[test]
fn cli_mixed_basis_vc_relax_reduces_energy_and_stress() {
    let dir = temp_dir("vc-relax");
    write_synthetic_upf(&dir, "he.xml");
    let input = dir.join("input.toml");
    let out = dir.join("out");
    // Compressed cell (high positive pressure -> cell expands to lower energy and stress).
    fs::write(
        &input,
        r#"[system]
name = "he2_vc_relax_mixed"
lattice_unit = "bohr"
lattice_vectors = [[5.2, 0.0, 0.0], [0.0, 5.2, 0.0], [0.0, 0.0, 5.2]]
[[system.atoms]]
species = "He"
fractional = [0.0, 0.0, 0.0]
[[system.atoms]]
species = "He"
fractional = [0.5, 0.5, 0.5]

[pseudopotentials]
He = "he.xml"

[basis]
ecutwfc_ry = 3.2
kpoints = [[0.0, 0.0, 0.0]]

[xc]
functional = "lda-pz"

[scf]
max_iterations = 60
standard_threshold_ha = 1e-9
nbands = 4

[symmetry]
mode = "off"

[mixed_basis]
ecutaug_ry = 6.4
enrichment = "pswfc"

[relax]
mode = "cell"
method = "bfgs"
max_steps = 15
force_tol_ha_bohr = 1e-4
stress_tol_ha_bohr3 = 1e-4
"#,
    )
    .unwrap();

    let run = run_baandi("relax", &input, Some(&out));
    assert!(
        run.status.success(),
        "vc-relax failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );

    let results: Value =
        serde_json::from_slice(&fs::read(out.join("results.json")).unwrap()).unwrap();
    let relax = &results["relaxation"];
    assert_eq!(
        relax["status"].as_str().unwrap(),
        "converged",
        "vc-relax must converge, failures={}",
        relax["failures"]
    );
    let accepted = relax["steps"].as_u64().expect("accepted step count");
    assert!(
        accepted >= 2,
        "expected >= 2 accepted vc-relax steps, got {accepted}"
    );
    let enthalpies = relax["enthalpy_history_ha"]
        .as_array()
        .expect("enthalpy_history_ha array");
    assert!(enthalpies.len() >= 3);
    let e0 = enthalpies[0].as_f64().unwrap();
    let e_last = enthalpies.last().unwrap().as_f64().unwrap();
    assert!(
        e_last < e0 - 1e-3,
        "vc-relax must lower enthalpy significantly: e0={e0:.10} e_last={e_last:.10}"
    );
    let s_frozen = max_abs_tensor(&relax["frozen_final"]["frame"]["stress_ha_bohr3"]);
    assert!(
        s_frozen < 1e-4,
        "converged frozen-basis stress must meet tolerance: {s_frozen:.6e}"
    );
    assert_eq!(
        relax["rebuilt_final"]["basis_protocol"].as_str(),
        Some("nominal_cutoff_rebuilt"),
        "vc-relax must populate final nominal-cutoff rebuilt frame"
    );
    assert!(
        relax["rebuilt_final"]["frame"]["stress_ha_bohr3"].is_array(),
        "rebuilt_final must include stress tensor"
    );
    eprintln!(
        "PR175-VCRELAX-CLI converged steps={accepted} e0={e0:.10} e_last={e_last:.10} s_frozen={s_frozen:.3e} rebuilt=nominal_cutoff_rebuilt"
    );
}

#[test]
fn cli_mixed_basis_active_hubbard_stress_and_vc_relax_rejected() {
    let dir = temp_dir("hubbard-stress-reject");
    let upf_path = write_synthetic_upf(&dir, "he.xml");
    let upf_sha = dft_cli::run::sha256(&fs::read(&upf_path).unwrap());

    let hubbard_base = r#"[system]
name = "hubbard_mb_stress_reject"
lattice_unit = "bohr"
lattice_vectors = [[6.5, 0.0, 0.0], [0.0, 6.5, 0.0], [0.0, 0.0, 6.5]]
[[system.atoms]]
species = "He"
fractional = [0.0, 0.0, 0.0]

[pseudopotentials]
He = "he.xml"

[basis]
ecutwfc_ry = 4.0
kpoints = [[0.0, 0.0, 0.0]]

[xc]
functional = "lda-pz"

[occupations]
mode = "fermi_dirac"
smearing_ha = 0.01
band_cap = 6

[scf]
nbands = 6
max_iterations = 40

[mixed_basis]
ecutaug_ry = 8.0

[hubbard]
[[hubbard.site]]
species = "He"
shell = "1s"
u_ha = 0.05
"#;

    // 1. Active Hubbard + [mixed_basis] + output.stress = true must be rejected.
    let stress_in = dir.join("u_stress.toml");
    fs::write(
        &stress_in,
        format!("{hubbard_base}\n[output]\nstress = true\n"),
    )
    .unwrap();
    let out_stress = run_baandi("run", &stress_in, Some(&dir.join("out_u_stress")));
    assert!(
        !out_stress.status.success(),
        "active Hubbard + mixed_basis + stress must fail closed"
    );
    let err_stress = format!(
        "{}{}",
        String::from_utf8_lossy(&out_stress.stdout),
        String::from_utf8_lossy(&out_stress.stderr)
    );
    assert!(
        err_stress.contains("hubbard") || err_stress.contains("stress"),
        "unexpected error for active Hubbard + stress: {err_stress}"
    );

    // 2. Active Hubbard + [mixed_basis] + vc-relax (`mode = "cell"`) must be rejected.
    let vcrelax_in = dir.join("u_vcrelax.toml");
    fs::write(
        &vcrelax_in,
        format!("{hubbard_base}\n[relax]\nmode = \"cell\"\nmax_steps = 2\n"),
    )
    .unwrap();
    let out_vcrelax = run_baandi("relax", &vcrelax_in, Some(&dir.join("out_u_vcrelax")));
    assert!(
        !out_vcrelax.status.success(),
        "active Hubbard + mixed_basis + vc-relax must fail closed"
    );
    let err_vcrelax = format!(
        "{}{}",
        String::from_utf8_lossy(&out_vcrelax.stdout),
        String::from_utf8_lossy(&out_vcrelax.stderr)
    );
    assert!(
        err_vcrelax.contains("hubbard") || err_vcrelax.contains("stress"),
        "unexpected error for active Hubbard + vc-relax: {err_vcrelax}"
    );

    eprintln!("PR175-HUBBARD-REJECT upf_sha256={upf_sha} rejected=stress,vc-relax:PASS");
}
