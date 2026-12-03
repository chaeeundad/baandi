//! S4c CLI integration test: `symmetry.mode = "auto"` with `[mixed_basis]`
//! (fixed-occupation and Fermi-Dirac, automatic symmetry-compatible augmentation grid
//! and analytic forces including Pulay term).

use serde_json::Value;
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "baandi-mixed-basis-sym-cli-{}-{name}",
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

fn write_synthetic_pbe_upf(dir: &Path, filename: &str) -> PathBuf {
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
            let s = (rv / rc).tanh();
            if rv < 1e-12 {
                -2.0 * z / rc
            } else {
                -2.0 * z * s / rv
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
    let rhoatom: Vec<f64> = r
        .iter()
        .map(|&rv| 4.0 * PI * rv * rv * 0.25 * (-1.1 * rv * rv).exp())
        .collect();
    let xml = format!(
        r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC S4C CLI SYMMETRY TEST</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="He"
pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F"
has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="PBE"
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
</PP_PSWFC>
</UPF>"#,
        fmt_arr(&r),
        fmt_arr(&rab),
        fmt_arr(&local),
        fmt_arr(&beta_s),
        fmt_arr(&beta_p),
        fmt_arr(&rhoatom),
        fmt_arr(&chi_s),
        fmt_arr(&chi_p),
    );
    fs::write(&path, xml).unwrap();
    path
}

fn run_baandi(input: &Path, out: &Path) -> Value {
    let res = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
        .arg("run")
        .arg(input)
        .arg("--output-dir")
        .arg(out)
        .env("BAANDI_XC_SCREEN_NEGATIVE", "off")
        .output()
        .unwrap();
    assert!(
        res.status.success(),
        "baandi run failed for {}:\nstdout:\n{}\nstderr:\n{}",
        input.display(),
        String::from_utf8_lossy(&res.stdout),
        String::from_utf8_lossy(&res.stderr)
    );
    serde_json::from_str(&fs::read_to_string(out.join("results.json")).unwrap()).unwrap()
}

fn sym_toml(upf_name: &str, sym_mode: &str, extra: &str) -> String {
    format!(
        r#"[system]
name = "mixed_basis_sym_cli"
lattice_unit = "bohr"
lattice_vectors = [[6.5, 0.0, 0.0], [0.0, 6.5, 0.0], [0.0, 0.0, 6.5]]

[[system.atoms]]
species = "He"
fractional = [0.21, 0.21, 0.21]

[[system.atoms]]
species = "He"
fractional = [0.79, 0.79, 0.79]

[pseudopotentials]
He = "{upf_name}"

[basis]
ecutwfc_ry = 4.0
kgrid = [2, 2, 2]
kshift = [0.5, 0.5, 0.5]

[symmetry]
mode = "{sym_mode}"

[xc]
functional = "pbe"

[scf]
max_iterations = 80
standard_threshold_ha = 1e-11
mixing_beta = 0.4

[mixed_basis]
ecutaug_ry = 9.0
enrichment = "pswfc"
dense_solver_max_dim = 768

[output]
forces = true
{extra}
"#
    )
}

fn max_json_force_diff(a: &Value, b: &Value) -> f64 {
    let va = a.as_array().unwrap();
    let vb = b.as_array().unwrap();
    assert_eq!(va.len(), vb.len());
    va.iter()
        .zip(vb)
        .flat_map(|(fa, fb)| {
            let ca = fa.as_array().unwrap();
            let cb = fb.as_array().unwrap();
            (0..3).map(move |i| (ca[i].as_f64().unwrap() - cb[i].as_f64().unwrap()).abs())
        })
        .fold(0.0_f64, f64::max)
}

#[test]
fn cli_mixed_basis_symmetry_auto_matches_off_fixed_and_fermi_dirac() {
    let root = temp_dir("fixed_and_fd");
    write_synthetic_pbe_upf(&root, "he_pbe.xml");

    // 1. Fixed occupations (automatic FFT grid promotion on 4 * ecutaug_ry).
    let off_in = root.join("fixed_off.toml");
    let auto_in = root.join("fixed_auto.toml");
    fs::write(&off_in, sym_toml("he_pbe.xml", "off", "")).unwrap();
    fs::write(&auto_in, sym_toml("he_pbe.xml", "auto", "")).unwrap();

    let j_off = run_baandi(&off_in, &root.join("out_fixed_off"));
    let j_auto = run_baandi(&auto_in, &root.join("out_fixed_auto"));

    assert_eq!(j_off["convergence"]["converged"], serde_json::json!(true));
    assert_eq!(j_auto["convergence"]["converged"], serde_json::json!(true));
    assert!(
        j_auto["reference_scf"]["symmetry"]["group_order"]
            .as_u64()
            .unwrap()
            >= 6
    );
    assert!(
        j_auto["reference_scf"]["symmetry"]["irreducible_k_count"]
            .as_u64()
            .unwrap()
            < 8
    );

    let e_off = j_off["total_energy"]["ha"].as_f64().unwrap();
    let e_auto = j_auto["total_energy"]["ha"].as_f64().unwrap();
    assert!(
        (e_auto - e_off).abs() < 1e-9,
        "CLI fixed symmetry energy mismatch: auto={e_auto:.12}, off={e_off:.12}"
    );
    let f_diff = max_json_force_diff(&j_auto["forces"]["values"], &j_off["forces"]["values"]);
    assert!(
        f_diff < 1e-7,
        "CLI fixed symmetry total force mismatch: {f_diff:.3e} Ha/Bohr"
    );
    let pulay_diff = max_json_force_diff(
        &j_auto["forces"]["per_term"]["pulay"],
        &j_off["forces"]["per_term"]["pulay"],
    );
    assert!(
        pulay_diff < 1e-7,
        "CLI fixed symmetry Pulay force mismatch: {pulay_diff:.3e} Ha/Bohr"
    );

    // 2. Fermi-Dirac occupations with symmetry.mode = "auto".
    let fd_extra = "\n[occupations]\nmode = \"fermi_dirac\"\nsmearing_ev = 0.25\nband_cap = 6\n";
    let fd_off_in = root.join("fd_off.toml");
    let fd_auto_in = root.join("fd_auto.toml");
    fs::write(&fd_off_in, sym_toml("he_pbe.xml", "off", fd_extra)).unwrap();
    fs::write(&fd_auto_in, sym_toml("he_pbe.xml", "auto", fd_extra)).unwrap();

    let j_fd_off = run_baandi(&fd_off_in, &root.join("out_fd_off"));
    let j_fd_auto = run_baandi(&fd_auto_in, &root.join("out_fd_auto"));

    assert_eq!(
        j_fd_off["convergence"]["converged"],
        serde_json::json!(true)
    );
    assert_eq!(
        j_fd_auto["convergence"]["converged"],
        serde_json::json!(true)
    );
    assert!(
        j_fd_auto["reference_scf"]["symmetry"]["irreducible_k_count"]
            .as_u64()
            .unwrap()
            < 8
    );

    let fe_off = j_fd_off["thermodynamics"]["free_energy_ha"]
        .as_f64()
        .unwrap();
    let fe_auto = j_fd_auto["thermodynamics"]["free_energy_ha"]
        .as_f64()
        .unwrap();
    assert!(
        (fe_auto - fe_off).abs() < 1e-9,
        "CLI FD symmetry free energy mismatch: auto={fe_auto:.12}, off={fe_off:.12}"
    );
    let fd_f_diff = max_json_force_diff(
        &j_fd_auto["forces"]["values"],
        &j_fd_off["forces"]["values"],
    );
    assert!(
        fd_f_diff < 1e-7,
        "CLI FD symmetry force mismatch: {fd_f_diff:.3e} Ha/Bohr"
    );

    fs::remove_dir_all(&root).unwrap();
}
