//! Track A CLI integration tests: `[mixed_basis]` TOML schema, additive
//! `results.json` schema (`mixed-basis-1`), variational energy ordering,
//! `per_term.pulay` & `derivative_ledger` forces, Newton's 3rd law,
//! `pswfc` / `pswfc_radial_deriv` / `contracted_gaussian` enrichments,
//! and fail-closed preflight/command guards (ADR 0065).

#[allow(dead_code)]
mod common;

use dft_physics::data::erf;
use serde_json::Value;
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "baandi-mixed-basis-cli-{}-{name}",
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

/// Write a synthetic norm-conserving UPF (element = He, z_valence = 2) with
/// optional `PP_PSWFC` s (`l=0`) and p (`l=1`) atomic wavefunction channels.
fn write_synthetic_upf(dir: &Path, filename: &str, with_pswfc: bool) -> PathBuf {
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
    let (nwfc, wfc_block) = if with_pswfc {
        let chi_s: Vec<f64> = r.iter().map(|&rv| rv * (-1.2 * rv * rv).exp()).collect();
        let chi_p: Vec<f64> = r
            .iter()
            .map(|&rv| rv * rv * (-0.9 * rv * rv).exp())
            .collect();
        (
            2,
            format!(
                "<PP_PSWFC><PP_CHI.1 l=\"0\" label=\"1s\" occupation=\"2\">{}</PP_CHI.1><PP_CHI.2 l=\"1\" label=\"2p\" occupation=\"0\">{}</PP_CHI.2></PP_PSWFC>",
                fmt_arr(&chi_s),
                fmt_arr(&chi_p)
            ),
        )
    } else {
        (0, String::new())
    };
    let xml = format!(
        r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC MIXED BASIS CLI TEST ONLY</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="He"
pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F"
has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PZ"
z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="1" l_max_rho="0"
l_local="-1" mesh_size="{points}" number_of_wfc="{nwfc}" number_of_proj="2" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH>
<PP_LOCAL>{}</PP_LOCAL>
<PP_NONLOCAL>
<PP_BETA.1 index="1" angular_momentum="0" cutoff_radius="12" cutoff_radius_index="{points}">{}</PP_BETA.1>
<PP_BETA.2 index="2" angular_momentum="1" cutoff_radius="12" cutoff_radius_index="{points}">{}</PP_BETA.2>
<PP_DIJ>1.8 0.0 0.0 2.4</PP_DIJ>
</PP_NONLOCAL>
<PP_RHOATOM>{}</PP_RHOATOM>{wfc_block}</UPF>"#,
        fmt_arr(&r),
        fmt_arr(&rab),
        fmt_arr(&local),
        fmt_arr(&beta_s),
        fmt_arr(&beta_p),
        fmt_arr(&vec![0.0; points])
    );
    fs::write(&path, xml).unwrap();
    path
}

fn run_baandi_cmd(
    subcommand: &str,
    input: &Path,
    out: Option<&Path>,
    extra_env: &[(&str, &str)],
) -> std::process::Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_dft-cli"));
    cmd.arg(subcommand)
        .arg(input)
        .env("BAANDI_XC_SCREEN_NEGATIVE", "off");
    if let Some(dir) = out {
        cmd.arg("--output-dir").arg(dir);
    }
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    cmd.output().unwrap()
}

fn dimer_toml(upf_name: &str, ecutwfc_ry: f64, fft_grid: [usize; 3], extra: &str) -> String {
    format!(
        r#"[system]
name = "mixed_basis_dimer"
lattice_unit = "bohr"
lattice_vectors = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]

[[system.atoms]]
species = "He"
fractional = [0.33, 0.47, 0.49]

[[system.atoms]]
species = "He"
fractional = [0.58, 0.52, 0.51]

[pseudopotentials]
He = "{upf_name}"

[basis]
ecutwfc_ry = {ecutwfc_ry}
fft_grid = [{}, {}, {}]
kpoints = [[0.0, 0.0, 0.0]]

[xc]
functional = "lda-pz"

[scf]
max_iterations = 80
standard_threshold_ha = 1e-10
mixing_beta = 0.4
{extra}
"#,
        fft_grid[0], fft_grid[1], fft_grid[2]
    )
}

#[test]
fn pure_pw_zero_mixed_basis_keys_and_zero_regression() {
    let root = temp_dir("pure_pw_zero_keys");
    write_synthetic_upf(&root, "he_nopswfc.xml", false);

    let input = root.join("pure.toml");
    let out = root.join("out_pure");
    fs::write(
        &input,
        dimer_toml(
            "he_nopswfc.xml",
            4.0,
            [16, 16, 16],
            "[output]\nforces = true\n",
        ),
    )
    .unwrap();

    let res = run_baandi_cmd("run", &input, Some(&out), &[]);
    assert!(
        res.status.success(),
        "pure-PW run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&res.stdout),
        String::from_utf8_lossy(&res.stderr)
    );

    let json: Value =
        serde_json::from_str(&fs::read_to_string(out.join("results.json")).unwrap()).unwrap();

    assert_eq!(json["convergence"]["converged"], serde_json::json!(true));
    assert!(
        json.get("mixed_basis").is_none(),
        "pure-PW results.json must omit top-level mixed_basis key"
    );
    assert!(
        json.get("pulay").is_none(),
        "pure-PW results.json must omit top-level pulay key"
    );
    assert!(
        json["forces"]["per_term"].get("pulay").is_none(),
        "pure-PW forces.per_term must omit pulay key"
    );
    assert!(
        json["forces"]["derivative_ledger"]
            .as_array()
            .unwrap()
            .iter()
            .all(|e| e["term_id"] != "pulay"),
        "pure-PW derivative_ledger must omit pulay entry"
    );

    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn contracted_gaussian_mixed_basis_monotonicity_forces_and_json_schema() {
    let root = temp_dir("contracted_gaussian");
    write_synthetic_upf(&root, "he_nopswfc.xml", false);

    // 1. Pure PW at ecutwfc_ry = 4.0 on the shared augmentation FFT grid [16, 16, 16].
    let pw_in = root.join("pw.toml");
    let pw_out = root.join("out_pw");
    fs::write(&pw_in, dimer_toml("he_nopswfc.xml", 4.0, [16, 16, 16], "")).unwrap();
    let pw_res = run_baandi_cmd("run", &pw_in, Some(&pw_out), &[]);
    assert!(
        pw_res.status.success(),
        "pure-PW run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&pw_res.stdout),
        String::from_utf8_lossy(&pw_res.stderr)
    );
    let pw_json: Value =
        serde_json::from_str(&fs::read_to_string(pw_out.join("results.json")).unwrap()).unwrap();
    let e_pw = pw_json["total_energy"]["ha"].as_f64().unwrap();

    // 2. Mixed basis (ecutwfc_ry = 4.0, ecutaug_ry = 9.0, contracted_gaussian) with forces.
    let mb_in = root.join("mixed.toml");
    let mb_out = root.join("out_mixed");
    let mb_extra = r#"[output]
forces = true

[mixed_basis]
ecutaug_ry = 9.0
enrichment = "contracted_gaussian"
overlap_threshold = 1e-10
truncation_force_policy = "fail_closed"
dense_solver_max_dim = 768
gaussian_shells = [
  { species = "He", l = 0, alpha_bohr_inv2 = 1.2 },
  { species = "He", l = 1, alpha_bohr_inv2 = 1.0 }
]
"#;
    fs::write(
        &mb_in,
        dimer_toml("he_nopswfc.xml", 4.0, [16, 16, 16], mb_extra),
    )
    .unwrap();
    let mb_res = run_baandi_cmd("run", &mb_in, Some(&mb_out), &[]);
    assert!(
        mb_res.status.success(),
        "mixed-basis run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&mb_res.stdout),
        String::from_utf8_lossy(&mb_res.stderr)
    );
    let mb_json: Value =
        serde_json::from_str(&fs::read_to_string(mb_out.join("results.json")).unwrap()).unwrap();
    let e_mixed = mb_json["total_energy"]["ha"].as_f64().unwrap();

    // 3. Full augmentation PW at ecutwfc_ry = 9.0 on the same [16, 16, 16] grid.
    let aug_in = root.join("aug.toml");
    let aug_out = root.join("out_aug");
    fs::write(&aug_in, dimer_toml("he_nopswfc.xml", 9.0, [16, 16, 16], "")).unwrap();
    let aug_res = run_baandi_cmd("run", &aug_in, Some(&aug_out), &[]);
    assert!(
        aug_res.status.success(),
        "full-aug PW run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&aug_res.stdout),
        String::from_utf8_lossy(&aug_res.stderr)
    );
    let aug_json: Value =
        serde_json::from_str(&fs::read_to_string(aug_out.join("results.json")).unwrap()).unwrap();
    let e_aug = aug_json["total_energy"]["ha"].as_f64().unwrap();

    // Strict variational ordering: E_aug <= E_mixed <= E_pw (and AO enrichment strictly lowers energy).
    assert!(
        e_aug <= e_mixed + 1e-8 && e_mixed < e_pw - 1e-6,
        "expected variational ordering E_aug ({e_aug:.10}) <= E_mixed ({e_mixed:.10}) < E_pw ({e_pw:.10})"
    );

    // Additive mixed_basis telemetry schema.
    let mb = &mb_json["mixed_basis"];
    assert_eq!(mb["schema"], serde_json::json!("mixed-basis-1"));
    assert!((mb["ecutwfc_ry"].as_f64().unwrap() - 4.0).abs() < 1e-12);
    assert!((mb["ecutaug_ry"].as_f64().unwrap() - 9.0).abs() < 1e-12);
    assert_eq!(mb["enrichment"], serde_json::json!("contracted_gaussian"));
    let n_pw = mb["n_pw_per_k"].as_array().unwrap()[0].as_u64().unwrap();
    let n_aug = mb["n_aug_per_k"].as_array().unwrap()[0].as_u64().unwrap();
    assert!(n_aug > n_pw, "expected n_aug ({n_aug}) > n_pw ({n_pw})");
    // 2 atoms * (1 s-orbital + 3 p-orbitals) = 8 raw AO complement channels.
    assert_eq!(mb["n_ao_raw"].as_u64().unwrap(), 8);
    assert_eq!(
        mb["n_ao_kept_per_k"].as_array().unwrap()[0]
            .as_u64()
            .unwrap(),
        8
    );
    assert_eq!(
        mb["dropped_modes_per_k"].as_array().unwrap()[0]
            .as_u64()
            .unwrap(),
        0
    );
    assert!(mb["min_kept_schur_eig"].as_f64().unwrap() > 0.0);
    assert!(mb["max_dropped_schur_eig"].is_null());

    // Forces: per_term.pulay present, derivative_ledger has pulay, Newton's 3rd law < 1e-5 Ha/Bohr.
    let pulay = mb_json["forces"]["per_term"]["pulay"]
        .as_array()
        .expect("forces.per_term.pulay must be present");
    assert_eq!(pulay.len(), 2);
    let mut pulay_norm = 0.0_f64;
    for atom_f in pulay {
        for comp in atom_f.as_array().unwrap() {
            let v = comp.as_f64().unwrap();
            assert!(v.is_finite());
            pulay_norm += v * v;
        }
    }
    assert!(
        pulay_norm.sqrt() > 1e-7,
        "expected non-trivial Pulay force on asymmetric dimer, got {pulay_norm:e}"
    );

    let ledger = mb_json["forces"]["derivative_ledger"].as_array().unwrap();
    let pulay_entry = ledger
        .iter()
        .find(|e| e["term_id"] == "pulay")
        .expect("derivative_ledger must contain pulay entry");
    assert_eq!(pulay_entry["active"], serde_json::json!(true));
    assert_eq!(
        pulay_entry["force_capability"],
        serde_json::json!("available")
    );

    let total_forces = mb_json["forces"]["values"].as_array().unwrap();
    assert_eq!(total_forces.len(), 2);
    for axis in 0..3 {
        let net: f64 = total_forces.iter().map(|f| f[axis].as_f64().unwrap()).sum();
        assert!(
            net.abs() < 1e-5,
            "Newton's 3rd law violated on axis {axis}: net force = {net:.6e} Ha/Bohr"
        );
    }

    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn pswfc_and_radial_deriv_enrichment_via_cli() {
    let root = temp_dir("pswfc_and_deriv");
    write_synthetic_upf(&root, "he_pswfc.xml", true);

    // Pure PW baseline on the augmentation FFT grid [16, 16, 16].
    let pw_in = root.join("pw.toml");
    let pw_out = root.join("out_pw");
    fs::write(&pw_in, dimer_toml("he_pswfc.xml", 4.0, [16, 16, 16], "")).unwrap();
    let pw_res = run_baandi_cmd("run", &pw_in, Some(&pw_out), &[]);
    assert!(
        pw_res.status.success(),
        "pure-PW baseline failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&pw_res.stdout),
        String::from_utf8_lossy(&pw_res.stderr)
    );
    let pw_json: Value =
        serde_json::from_str(&fs::read_to_string(pw_out.join("results.json")).unwrap()).unwrap();
    let e_pw = pw_json["total_energy"]["ha"].as_f64().unwrap();

    // enrichment = "pswfc" (s + p per atom => 8 raw AOs)
    let pswfc_in = root.join("pswfc.toml");
    let pswfc_out = root.join("out_pswfc");
    fs::write(
        &pswfc_in,
        dimer_toml(
            "he_pswfc.xml",
            4.0,
            [16, 16, 16],
            "[mixed_basis]\necutaug_ry = 9.0\nenrichment = \"pswfc\"\n",
        ),
    )
    .unwrap();
    let pswfc_res = run_baandi_cmd("run", &pswfc_in, Some(&pswfc_out), &[]);
    assert!(
        pswfc_res.status.success(),
        "pswfc run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&pswfc_res.stdout),
        String::from_utf8_lossy(&pswfc_res.stderr)
    );
    let pswfc_json: Value =
        serde_json::from_str(&fs::read_to_string(pswfc_out.join("results.json")).unwrap()).unwrap();
    let e_pswfc = pswfc_json["total_energy"]["ha"].as_f64().unwrap();
    assert_eq!(
        pswfc_json["mixed_basis"]["enrichment"],
        serde_json::json!("pswfc")
    );
    assert_eq!(pswfc_json["mixed_basis"]["n_ao_raw"].as_u64().unwrap(), 8);

    // enrichment = "pswfc_radial_deriv" (s + p + radial derivatives => 16 raw AOs)
    let deriv_in = root.join("deriv.toml");
    let deriv_out = root.join("out_deriv");
    fs::write(
        &deriv_in,
        dimer_toml(
            "he_pswfc.xml",
            4.0,
            [16, 16, 16],
            "[mixed_basis]\necutaug_ry = 9.0\nenrichment = \"pswfc_radial_deriv\"\n",
        ),
    )
    .unwrap();
    let deriv_res = run_baandi_cmd("run", &deriv_in, Some(&deriv_out), &[]);
    assert!(
        deriv_res.status.success(),
        "pswfc_radial_deriv run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&deriv_res.stdout),
        String::from_utf8_lossy(&deriv_res.stderr)
    );
    let deriv_json: Value =
        serde_json::from_str(&fs::read_to_string(deriv_out.join("results.json")).unwrap()).unwrap();
    let e_deriv = deriv_json["total_energy"]["ha"].as_f64().unwrap();
    assert_eq!(
        deriv_json["mixed_basis"]["enrichment"],
        serde_json::json!("pswfc_radial_deriv")
    );
    assert_eq!(deriv_json["mixed_basis"]["n_ao_raw"].as_u64().unwrap(), 16);

    assert!(
        e_deriv <= e_pswfc + 1e-8 && e_pswfc <= e_pw + 1e-8 && e_deriv < e_pw - 1e-6,
        "expected variational ordering E_deriv ({e_deriv:.10}) <= E_pswfc ({e_pswfc:.10}) <= E_pw ({e_pw:.10})"
    );

    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn fail_closed_preflight_guards() {
    let root = temp_dir("fail_closed_guards");
    write_synthetic_upf(&root, "he_pswfc.xml", true);
    write_synthetic_upf(&root, "he_nopswfc.xml", false);

    let mb_valid = "[mixed_basis]\necutaug_ry = 9.0\nenrichment = \"pswfc\"\n";

    struct GuardCase {
        name: &'static str,
        subcmd: &'static str,
        toml_text: String,
        env: Vec<(&'static str, &'static str)>,
        expected_substr: &'static str,
    }

    let cases = vec![
        GuardCase {
            name: "ecutaug_le_ecutwfc",
            subcmd: "validate",
            toml_text: dimer_toml(
                "he_pswfc.xml",
                4.0,
                [16, 16, 16],
                "[mixed_basis]\necutaug_ry = 4.0\nenrichment = \"pswfc\"\n",
            ),
            env: vec![],
            expected_substr: "ecutaug_ry",
        },
        GuardCase {
            name: "with_solvation",
            subcmd: "validate",
            toml_text: dimer_toml(
                "he_pswfc.xml",
                4.0,
                [16, 16, 16],
                &format!("{mb_valid}\n[solvation]\n"),
            ),
            env: vec![],
            expected_substr: "solvation",
        },
        GuardCase {
            name: "with_embedding",
            subcmd: "validate",
            toml_text: dimer_toml(
                "he_pswfc.xml",
                4.0,
                [16, 16, 16],
                &format!(
                    "{mb_valid}\n[embedding]\nmm_charges = [{{ charge_e = 0.1, fractional = [0.8, 0.2, 0.2], sigma_bohr = 0.5 }}]\n"
                ),
            ),
            env: vec![],
            expected_substr: "embedding",
        },
        GuardCase {
            name: "with_symmetry_auto",
            subcmd: "validate",
            toml_text: dimer_toml(
                "he_pswfc.xml",
                4.0,
                [16, 16, 16],
                &format!("{mb_valid}\n[symmetry]\nmode = \"auto\"\n"),
            ),
            env: vec![],
            expected_substr: "symmetry.mode",
        },
        GuardCase {
            name: "with_stress",
            subcmd: "validate",
            toml_text: dimer_toml(
                "he_pswfc.xml",
                4.0,
                [16, 16, 16],
                &format!("{mb_valid}\n[output]\nstress = true\n"),
            ),
            env: vec![],
            expected_substr: "stress",
        },
        GuardCase {
            name: "with_collinear_spin",
            subcmd: "validate",
            toml_text: dimer_toml(
                "he_pswfc.xml",
                4.0,
                [16, 16, 16],
                &format!("{mb_valid}\n[spin]\nmode = \"collinear\"\nn_up = 2\nn_down = 2\n"),
            ),
            env: vec![],
            expected_substr: "collinear",
        },
        GuardCase {
            name: "with_strict_oracle",
            subcmd: "validate",
            toml_text: dimer_toml("he_pswfc.xml", 4.0, [16, 16, 16], mb_valid),
            env: vec![("BAANDI_REFERENCE_STRICT", "on")],
            expected_substr: "strict_oracle",
        },
        GuardCase {
            name: "with_bands_command",
            subcmd: "bands",
            toml_text: dimer_toml(
                "he_pswfc.xml",
                4.0,
                [16, 16, 16],
                &format!("{mb_valid}\n[bands]\npreset = \"sc\"\npoints_per_segment = 2\n"),
            ),
            env: vec![],
            expected_substr: "mixed_basis",
        },
        GuardCase {
            name: "pswfc_missing_in_upf",
            subcmd: "validate",
            toml_text: dimer_toml("he_nopswfc.xml", 4.0, [16, 16, 16], mb_valid),
            env: vec![],
            expected_substr: "PP_PSWFC",
        },
        GuardCase {
            name: "gaussian_shells_forbidden_on_pswfc",
            subcmd: "validate",
            toml_text: dimer_toml(
                "he_pswfc.xml",
                4.0,
                [16, 16, 16],
                "[mixed_basis]\necutaug_ry = 9.0\nenrichment = \"pswfc\"\ngaussian_shells = [{ species = \"He\", l = 0, alpha_bohr_inv2 = 1.0 }]\n",
            ),
            env: vec![],
            expected_substr: "gaussian_shells",
        },
    ];

    for GuardCase {
        name,
        subcmd,
        toml_text,
        env,
        expected_substr,
    } in cases
    {
        let input = root.join(format!("{name}.toml"));
        fs::write(&input, toml_text).unwrap();
        let out_dir = root.join(format!("out_{name}"));
        let out_opt = (subcmd == "bands").then_some(out_dir.as_path());
        let res = run_baandi_cmd(subcmd, &input, out_opt, &env);
        let stderr = String::from_utf8_lossy(&res.stderr);
        let stdout = String::from_utf8_lossy(&res.stdout);
        let combined = format!("{stdout}\n{stderr}");
        assert!(
            !res.status.success(),
            "guard {name} unexpectedly succeeded!\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        assert!(
            combined.contains(expected_substr),
            "guard {name} exited non-zero as expected, but output lacked {expected_substr:?}:\n{combined}"
        );
    }

    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn fermi_dirac_mixed_basis_reports_consistent_nonzero_iterations() {
    let root = temp_dir("fd_history");
    write_synthetic_upf(&root, "he_pswfc.xml", true);

    let nbands = 6usize;
    let toml_text = dimer_toml(
        "he_pswfc.xml",
        4.0,
        [16, 16, 16],
        r#"[occupations]
mode = "fermi_dirac"
smearing_ev = 0.25
band_cap = 6

[mixed_basis]
ecutaug_ry = 9.0
enrichment = "pswfc"
dense_solver_max_dim = 768

[output]
forces = true
"#,
    );
    let input = root.join("fd_mb.toml");
    let out = root.join("out_fd_mb");
    fs::write(&input, toml_text).unwrap();

    let res = run_baandi_cmd("run", &input, Some(&out), &[]);
    assert!(
        res.status.success(),
        "Fermi-Dirac mixed_basis run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&res.stdout),
        String::from_utf8_lossy(&res.stderr)
    );

    let json: Value =
        serde_json::from_str(&fs::read_to_string(out.join("results.json")).unwrap()).unwrap();
    assert_eq!(json["convergence"]["converged"], serde_json::json!(true));
    let conv_iters = json["convergence"]["iterations"].as_u64().unwrap();
    let ref_iters = json["reference_scf"]["iterations"].as_array().unwrap();
    assert!(
        conv_iters >= 1,
        "expected nonzero convergence.iterations for FD mixed_basis run, got {conv_iters}"
    );
    assert_eq!(
        conv_iters as usize,
        ref_iters.len(),
        "convergence.iterations ({conv_iters}) must match reference_scf.iterations.len() ({})",
        ref_iters.len()
    );
    assert_eq!(ref_iters[0]["iteration"].as_u64().unwrap(), 1);
    assert_eq!(
        ref_iters.last().unwrap()["iteration"].as_u64().unwrap(),
        conv_iters
    );
    assert!(
        ref_iters.last().unwrap()["free_energy_ha"]
            .as_f64()
            .unwrap()
            .is_finite()
    );
    assert_eq!(
        json["mixed_basis"]["schema"],
        serde_json::json!("mixed-basis-1")
    );
    assert!(json["forces"]["per_term"].get("pulay").is_some());

    // Forced-dense regression with n_mixed > nbands: every solve applies H to
    // n_mixed assembly columns plus nbands residual columns.
    let n_pw = json["mixed_basis"]["n_pw_per_k"][0].as_u64().unwrap() as usize;
    let n_ao = json["mixed_basis"]["n_ao_kept_per_k"][0].as_u64().unwrap() as usize;
    let n_mixed = n_pw + n_ao;
    assert!(
        n_mixed > nbands,
        "expected n_mixed ({n_mixed}) > nbands ({nbands}) for forced-dense h_columns check"
    );
    let expected_dense_h_cols = (n_mixed + nbands) as u64;
    for row in ref_iters {
        let calls = row["calls"].as_array().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0]["h_columns"].as_u64().unwrap(),
            expected_dense_h_cols,
            "forced-dense FD solve must report h_columns == n_mixed + nbands ({expected_dense_h_cols})"
        );
        assert_eq!(calls[0]["restarts"].as_u64().unwrap(), 0);
    }
    let ver_calls = json["reference_scf"]["verification_calls"]
        .as_array()
        .unwrap();
    assert_eq!(ver_calls.len(), 1);
    assert_eq!(
        ver_calls[0]["h_columns"].as_u64().unwrap(),
        expected_dense_h_cols,
        "forced-dense FD verification solve must report h_columns == n_mixed + nbands"
    );

    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn forced_dense_and_davidson_h_columns_telemetry() {
    let root = temp_dir("h_columns_telemetry");
    write_synthetic_upf(&root, "he_pswfc.xml", true);

    // 1. Fixed-occupation forced-dense run (n_mixed > nbands): check per-iteration,
    //    verification, and aggregate H-column work counters.
    let fixed_in = root.join("fixed_dense.toml");
    let fixed_out = root.join("out_fixed_dense");
    fs::write(
        &fixed_in,
        dimer_toml(
            "he_pswfc.xml",
            4.0,
            [16, 16, 16],
            "[mixed_basis]\necutaug_ry = 9.0\nenrichment = \"pswfc\"\ndense_solver_max_dim = 768\n",
        ),
    )
    .unwrap();
    let fixed_res = run_baandi_cmd("run", &fixed_in, Some(&fixed_out), &[]);
    assert!(
        fixed_res.status.success(),
        "fixed forced-dense run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&fixed_res.stdout),
        String::from_utf8_lossy(&fixed_res.stderr)
    );
    let fixed_json: Value =
        serde_json::from_str(&fs::read_to_string(fixed_out.join("results.json")).unwrap()).unwrap();
    let n_pw = fixed_json["mixed_basis"]["n_pw_per_k"][0].as_u64().unwrap() as usize;
    let n_ao = fixed_json["mixed_basis"]["n_ao_kept_per_k"][0]
        .as_u64()
        .unwrap() as usize;
    let n_mixed = n_pw + n_ao;
    let nbands_fixed = fixed_json["eigenvalues"]["ha"].as_array().unwrap().len();
    assert!(
        n_mixed > nbands_fixed,
        "expected n_mixed ({n_mixed}) > nbands ({nbands_fixed})"
    );
    let expected_fixed_cols = (n_mixed + nbands_fixed) as u64;
    let history = fixed_json["convergence"]["history"].as_array().unwrap();
    assert!(!history.is_empty());
    for row in history {
        assert_eq!(
            row["operator_applications"].as_u64().unwrap(),
            expected_fixed_cols,
            "fixed forced-dense iteration must report operator_applications == n_mixed + nbands"
        );
        assert_eq!(
            row["operator_applications_per_k"][0].as_u64().unwrap(),
            expected_fixed_cols
        );
    }
    assert_eq!(
        fixed_json["verification"]["attempts"][0]["h_vectors"]
            .as_u64()
            .unwrap(),
        expected_fixed_cols,
        "verification attempt must report h_vectors == n_mixed + nbands"
    );
    assert_eq!(
        fixed_json["convergence"]["work"]["h_vectors_recorded"]
            .as_u64()
            .unwrap(),
        expected_fixed_cols * history.len() as u64,
        "aggregate convergence.work.h_vectors_recorded must equal sum of per-iteration operator_applications"
    );
    assert_eq!(
        fixed_json["work"]["h_vectors"].as_u64().unwrap(),
        expected_fixed_cols * history.len() as u64,
        "aggregate work.h_vectors must equal sum of per-iteration operator_applications"
    );

    // 2. Fermi-Dirac forced-Davidson run (dense_solver_max_dim = 0): verify exact
    //    cold-start / multi-iteration h_columns counting and energy agreement with dense.
    let nbands_fd = 6usize;
    let fd_dense_in = root.join("fd_dense.toml");
    let fd_dense_out = root.join("out_fd_dense");
    fs::write(
        &fd_dense_in,
        dimer_toml(
            "he_pswfc.xml",
            4.0,
            [16, 16, 16],
            "[occupations]\nmode = \"fermi_dirac\"\nsmearing_ev = 0.25\nband_cap = 6\n\n[mixed_basis]\necutaug_ry = 9.0\nenrichment = \"pswfc\"\ndense_solver_max_dim = 768\n",
        ),
    )
    .unwrap();
    let fd_dav_in = root.join("fd_dav.toml");
    let fd_dav_out = root.join("out_fd_dav");
    fs::write(
        &fd_dav_in,
        dimer_toml(
            "he_pswfc.xml",
            4.0,
            [16, 16, 16],
            "[occupations]\nmode = \"fermi_dirac\"\nsmearing_ev = 0.25\nband_cap = 6\n\n[mixed_basis]\necutaug_ry = 9.0\nenrichment = \"pswfc\"\ndense_solver_max_dim = 0\n",
        ),
    )
    .unwrap();
    let r_dense = run_baandi_cmd("run", &fd_dense_in, Some(&fd_dense_out), &[]);
    let r_dav = run_baandi_cmd("run", &fd_dav_in, Some(&fd_dav_out), &[]);
    assert!(r_dense.status.success());
    assert!(
        r_dav.status.success(),
        "FD forced-Davidson run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&r_dav.stdout),
        String::from_utf8_lossy(&r_dav.stderr)
    );
    let j_dense: Value =
        serde_json::from_str(&fs::read_to_string(fd_dense_out.join("results.json")).unwrap())
            .unwrap();
    let j_dav: Value =
        serde_json::from_str(&fs::read_to_string(fd_dav_out.join("results.json")).unwrap())
            .unwrap();
    let f_dense = j_dense["thermodynamics"]["free_energy_ha"]
        .as_f64()
        .unwrap();
    let f_dav = j_dav["thermodynamics"]["free_energy_ha"].as_f64().unwrap();
    assert!(
        (f_dense - f_dav).abs() < 1e-8,
        "FD dense ({f_dense:.10}) vs Davidson ({f_dav:.10}) free energy mismatch"
    );

    let dav_iters = j_dav["reference_scf"]["iterations"].as_array().unwrap();
    assert!(!dav_iters.is_empty());
    let first_call = &dav_iters[0]["calls"][0];
    let first_h_cols = first_call["h_columns"].as_u64().unwrap() as usize;
    let first_dav_iters = first_call["davidson_iterations"].as_u64().unwrap() as usize;
    let init_cols = (2 * nbands_fd).min(n_mixed).max(nbands_fd);
    assert!(
        first_h_cols >= init_cols,
        "cold-start Davidson h_columns ({first_h_cols}) must include at least initial basis ({init_cols})"
    );
    if first_dav_iters > 1 {
        assert!(
            first_h_cols > init_cols,
            "multi-iteration Davidson h_columns ({first_h_cols}) must exceed initial basis ({init_cols})"
        );
    }
    for row in dav_iters {
        let call = &row["calls"][0];
        assert!(call["h_columns"].as_u64().unwrap() >= nbands_fd as u64);
    }
    let dav_ver_calls = j_dav["reference_scf"]["verification_calls"]
        .as_array()
        .unwrap();
    assert_eq!(dav_ver_calls.len(), 1);
    assert!(dav_ver_calls[0]["h_columns"].as_u64().unwrap() >= nbands_fd as u64);

    fs::remove_dir_all(&root).unwrap();
}
