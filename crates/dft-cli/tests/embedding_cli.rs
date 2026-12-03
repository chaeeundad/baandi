//! Track C CLI integration tests: `[embedding]` TOML schema, Gaussian `.cube`
//! reader/writer, `"electrostatic_potential"` volumetric export, additive
//! `results.json` schema, Newton's third law, and fail-closed preflight guards
//! (ADR 0064).

#[allow(dead_code)]
mod common;

use dft_cli::run::volumetric_out;
use dft_geometry::Cell;
use dft_physics::data::Array3;
use serde_json::Value;
use std::f64::consts::TAU;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "baandi-embedding-cli-{}-{name}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_synthetic_upf(dir: &Path) -> PathBuf {
    let path = dir.join("synthetic.xml");
    // Smooth local Gaussian pseudopotential (z_valence = 2, element = He) for
    // fast, well-conditioned SCF convergence in debug mode.
    let xml = common::gaussian_with(2.0, 0.95, false, 161).replace("Xx", "He");
    fs::write(&path, xml).unwrap();
    path
}

fn run_baandi(input: &Path, out: &Path, extra_env: &[(&str, &str)]) -> std::process::Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_dft-cli"));
    cmd.arg("run")
        .arg(input)
        .arg("--output-dir")
        .arg(out)
        .env("BAANDI_XC_SCREEN_NEGATIVE", "off");
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    cmd.output().unwrap()
}

fn base_dimer_toml(extra: &str) -> String {
    format!(
        r#"[system]
name = "embedding_dimer"
lattice_unit = "bohr"
lattice_vectors = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]

[[system.atoms]]
species = "He"
fractional = [0.34, 0.48, 0.49]

[[system.atoms]]
species = "He"
fractional = [0.56, 0.52, 0.51]

[pseudopotentials]
He = "synthetic.xml"

[basis]
ecutwfc_ry = 4.0
fft_grid = [12, 12, 12]
kpoints = [[0.0, 0.0, 0.0]]

[xc]
functional = "lda-pz"

[scf]
max_iterations = 60
standard_threshold_ha = 1e-10
mixing_beta = 0.4
{extra}
"#
    )
}

#[test]
fn pure_pw_zero_diff_and_zero_charge_embedding_parity() {
    let root = temp_dir("zero_charge_parity");
    write_synthetic_upf(&root);

    let pure_input = root.join("pure.toml");
    let pure_out = root.join("out_pure");
    fs::write(&pure_input, base_dimer_toml("[output]\nforces = true\n")).unwrap();

    let pure_res = run_baandi(&pure_input, &pure_out, &[]);
    assert!(
        pure_res.status.success(),
        "pure-PW run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&pure_res.stdout),
        String::from_utf8_lossy(&pure_res.stderr)
    );
    let pure_json: Value =
        serde_json::from_str(&fs::read_to_string(pure_out.join("results.json")).unwrap()).unwrap();

    // Pure-PW results.json must have ZERO embedding / mm_forces keys.
    assert!(pure_json.get("embedding").is_none());
    assert!(pure_json["energies"].get("embedding").is_none());
    assert!(pure_json["forces"].get("mm_forces").is_none());
    assert!(pure_json["forces"]["per_term"].get("embedding").is_none());
    assert!(
        pure_json["forces"]["derivative_ledger"]
            .as_array()
            .unwrap()
            .iter()
            .all(|e| e["term_id"] != "embedding")
    );

    // Zero-charge [embedding] must match pure-PW energy and forces identically.
    let zero_input = root.join("zero_emb.toml");
    let zero_out = root.join("out_zero");
    let zero_extra = r#"[output]
forces = true

[embedding]
mm_charges = [
  { charge_e = 0.0, fractional = [0.75, 0.25, 0.50], sigma_bohr = 0.5 }
]
"#;
    fs::write(&zero_input, base_dimer_toml(zero_extra)).unwrap();

    let zero_res = run_baandi(&zero_input, &zero_out, &[]);
    assert!(
        zero_res.status.success(),
        "zero-charge embedding run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&zero_res.stdout),
        String::from_utf8_lossy(&zero_res.stderr)
    );
    let zero_json: Value =
        serde_json::from_str(&fs::read_to_string(zero_out.join("results.json")).unwrap()).unwrap();

    let e_pure = pure_json["total_energy"]["ha"].as_f64().unwrap();
    let e_zero = zero_json["total_energy"]["ha"].as_f64().unwrap();
    assert!(
        (e_pure - e_zero).abs() < 1.0e-10,
        "zero-charge energy mismatch: pure={e_pure:.12e}, zero_emb={e_zero:.12e}"
    );
    assert_eq!(
        zero_json["embedding"]["schema"],
        serde_json::json!("embedding-1")
    );
    assert_eq!(
        zero_json["embedding"]["mm_charge_count"],
        serde_json::json!(1)
    );
    assert!(
        zero_json["energies"]["embedding"]["total_ha"]
            .as_f64()
            .unwrap()
            .abs()
            < 1.0e-14
    );
    let f_pure = pure_json["forces"]["values"].as_array().unwrap();
    let f_zero = zero_json["forces"]["values"].as_array().unwrap();
    for (a, b) in f_pure.iter().zip(f_zero) {
        for axis in 0..3 {
            let da = a[axis].as_f64().unwrap();
            let db = b[axis].as_f64().unwrap();
            assert!(
                (da - db).abs() < 1.0e-10,
                "zero-charge force mismatch: {da:.12e} vs {db:.12e}"
            );
        }
    }
    let mm_f = zero_json["forces"]["mm_forces"].as_array().unwrap();
    assert_eq!(mm_f.len(), 1);
    for comp in mm_f[0].as_array().unwrap() {
        assert!(comp.as_f64().unwrap().abs() < 1.0e-14);
    }

    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn gaussian_mm_charges_fractional_and_cartesian_forces_and_newton3() {
    let root = temp_dir("gaussian_mm_charges");
    write_synthetic_upf(&root);

    let input = root.join("qmmm.toml");
    let out = root.join("out");
    let extra = r#"[output]
forces = true

[embedding]
mm_charges = [
  { charge_e = 0.40, fractional = [0.80, 0.22, 0.30], sigma_bohr = 0.60 },
  { charge_e = -0.35, cartesian_bohr = [1.05, 4.35, 4.65], sigma_bohr = 0.55 }
]
"#;
    let qmmm_toml = base_dimer_toml(extra)
        .replace("ecutwfc_ry = 4.0", "ecutwfc_ry = 8.0")
        .replace("fft_grid = [12, 12, 12]", "fft_grid = [16, 16, 16]");
    fs::write(&input, qmmm_toml).unwrap();

    let res = run_baandi(&input, &out, &[]);
    assert!(
        res.status.success(),
        "Gaussian QM/MM run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&res.stdout),
        String::from_utf8_lossy(&res.stderr)
    );

    let json: Value =
        serde_json::from_str(&fs::read_to_string(out.join("results.json")).unwrap()).unwrap();

    // Top-level embedding telemetry.
    assert_eq!(
        json["embedding"]["schema"],
        serde_json::json!("embedding-1")
    );
    assert_eq!(json["embedding"]["mm_charge_count"], serde_json::json!(2));
    assert_eq!(
        json["embedding"]["has_rho_mm_cube"],
        serde_json::json!(false)
    );
    assert_eq!(
        json["embedding"]["has_v_pauli_cube"],
        serde_json::json!(false)
    );

    // Energy ledger under energies.embedding.
    let emb_e = &json["energies"]["embedding"];
    let el_mm = emb_e["el_mm_ha"].as_f64().unwrap();
    let ion_mm = emb_e["ion_mm_ha"].as_f64().unwrap();
    let pauli = emb_e["pauli_ha"].as_f64().unwrap();
    let total = emb_e["total_ha"].as_f64().unwrap();
    assert!(el_mm.is_finite() && ion_mm.is_finite());
    assert!(pauli.abs() < 1.0e-15);
    assert!((total - (el_mm + ion_mm + pauli)).abs() < 1.0e-14);
    assert!(el_mm.abs() > 1.0e-4 && ion_mm.abs() > 1.0e-4);

    // Forces: per_term.embedding, mm_forces, derivative_ledger.
    let qm_emb = json["forces"]["per_term"]["embedding"].as_array().unwrap();
    assert_eq!(qm_emb.len(), 2);
    let qm_emb_max = qm_emb
        .iter()
        .flat_map(|v| (0..3).map(|c| v[c].as_f64().unwrap().abs()))
        .fold(0.0_f64, f64::max);
    assert!(qm_emb_max > 1.0e-4, "expected nonzero QM embedding force");

    let mm_forces = json["forces"]["mm_forces"].as_array().unwrap();
    assert_eq!(mm_forces.len(), 2);
    let mm_max = mm_forces
        .iter()
        .flat_map(|v| (0..3).map(|c| v[c].as_f64().unwrap().abs()))
        .fold(0.0_f64, f64::max);
    assert!(mm_max > 1.0e-4, "expected nonzero MM reaction force");

    let ledger = json["forces"]["derivative_ledger"].as_array().unwrap();
    assert!(
        ledger
            .iter()
            .any(|e| e["term_id"] == "embedding" && e["active"] == serde_json::json!(true)),
        "missing active embedding entry in derivative_ledger"
    );

    // Global Newton's 3rd law: sum_I F_I^QM + sum_a F_a^MM = 0.
    let qm_total = json["forces"]["values"].as_array().unwrap();
    let mut net = [0.0_f64; 3];
    for f in qm_total.iter().chain(mm_forces.iter()) {
        for axis in 0..3 {
            net[axis] += f[axis].as_f64().unwrap();
        }
    }
    let net_norm = (net[0] * net[0] + net[1] * net[1] + net[2] * net[2]).sqrt();
    assert!(
        net_norm < 1.0e-5,
        "Newton's 3rd law violated: net force = {net:?} (norm {net_norm:e})"
    );

    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn dft_ces_cubes_and_electrostatic_potential_volumetric_export() {
    let root = temp_dir("dft_ces_cubes");
    write_synthetic_upf(&root);

    let cell =
        Cell::from_user_rows_bohr([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]).unwrap();
    let dims = [12, 12, 12];

    // Smooth zero-mean MM charge density and strictly positive Pauli potential.
    let rho_mm = Array3::from_shape_fn(dims, |(i, j, k)| {
        let fx = i as f64 / dims[0] as f64;
        let fy = j as f64 / dims[1] as f64;
        let fz = k as f64 / dims[2] as f64;
        0.02 * (TAU * fx).cos() * (TAU * fy).sin() + 0.01 * (TAU * fz).cos()
    });
    let v_pauli = Array3::from_shape_fn(dims, |(i, j, k)| {
        let fx = i as f64 / dims[0] as f64;
        let fy = j as f64 / dims[1] as f64;
        let fz = k as f64 / dims[2] as f64;
        0.05 + 0.03 * (TAU * (fx - 0.15)).cos() * (TAU * fy).cos() * (TAU * fz).cos()
    });

    let mut rho_bytes = Vec::new();
    volumetric_out::write_cube(&mut rho_bytes, &cell, &[], &rho_mm, "rho_mm").unwrap();
    fs::write(root.join("rho_mm.cube"), &rho_bytes).unwrap();

    let mut pauli_bytes = Vec::new();
    volumetric_out::write_cube(&mut pauli_bytes, &cell, &[], &v_pauli, "v_pauli").unwrap();
    fs::write(root.join("v_pauli.cube"), &pauli_bytes).unwrap();

    let input = root.join("ces.toml");
    let out = root.join("out_gamma");
    let extra = r#"[embedding]
rho_mm_cube = "rho_mm.cube"
v_pauli_cube = "v_pauli.cube"

[output]
forces = true

[output.volumetric]
quantities = ["density", "local_potential", "electrostatic_potential"]
formats = ["cube"]
"#;
    fs::write(&input, base_dimer_toml(extra)).unwrap();

    let res = run_baandi(&input, &out, &[]);
    assert!(
        res.status.success(),
        "DFT-CES Gamma run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&res.stdout),
        String::from_utf8_lossy(&res.stderr)
    );

    let json: Value =
        serde_json::from_str(&fs::read_to_string(out.join("results.json")).unwrap()).unwrap();
    assert_eq!(
        json["embedding"]["schema"],
        serde_json::json!("embedding-1")
    );
    assert_eq!(json["embedding"]["mm_charge_count"], serde_json::json!(0));
    assert_eq!(
        json["embedding"]["has_rho_mm_cube"],
        serde_json::json!(true)
    );
    assert_eq!(
        json["embedding"]["has_v_pauli_cube"],
        serde_json::json!(true)
    );
    let pauli_ha = json["energies"]["embedding"]["pauli_ha"].as_f64().unwrap();
    assert!(
        pauli_ha.abs() > 1.0e-3,
        "expected nonzero pauli_ha, got {pauli_ha:e}"
    );
    // Pure CES grid has no MM sites so forces.mm_forces is absent.
    assert!(json["forces"].get("mm_forces").is_none());
    assert!(json["forces"]["per_term"].get("embedding").is_some());

    // Read exported density and electrostatic_potential cubes via strict reader.
    let density_vals = volumetric_out::read_cube(&out.join("density.cube"), &cell, dims).unwrap();
    let phi_qm_vals =
        volumetric_out::read_cube(&out.join("electrostatic_potential.cube"), &cell, dims).unwrap();
    let v_loc_vals =
        volumetric_out::read_cube(&out.join("local_potential.cube"), &cell, dims).unwrap();

    // Electron density integrates to 4.0 electrons (two z_valence=2 atoms).
    let dvol = cell.volume_bohr3() / density_vals.len() as f64;
    let n_el: f64 = density_vals.iter().sum::<f64>() * dvol;
    assert!(
        (n_el - 4.0).abs() < 1.0e-8,
        "density cube integral {n_el:.10} != 4.0"
    );

    // Electrostatic potential phi_QM must have exact zero mean (G=0 removed).
    let phi_mean: f64 = phi_qm_vals.iter().sum::<f64>() / phi_qm_vals.len() as f64;
    assert!(
        phi_mean.abs() < 1.0e-12,
        "electrostatic_potential mean {phi_mean:e} is not zero"
    );

    // Strictly excludes V_xc: phi_QM must differ from -(V_loc - mean(V_loc))
    // because V_loc includes V_xc while phi_QM = -(V_H + V_ion - mean(V_ion)).
    let v_loc_mean: f64 = v_loc_vals.iter().sum::<f64>() / v_loc_vals.len() as f64;
    let max_xc_diff = phi_qm_vals
        .iter()
        .zip(&v_loc_vals)
        .map(|(&phi, &vloc)| (phi - (-(vloc - v_loc_mean))).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_xc_diff > 1.0e-2,
        "electrostatic_potential appears to include V_xc (diff vs -zero_mean(V_loc) = {max_xc_diff:e})"
    );

    // Also verify electrostatic_potential export works cleanly on a k-grid reference run.
    let k_input = root.join("ces_kgrid.toml");
    let k_out = root.join("out_kgrid");
    let k_toml = base_dimer_toml(
        r#"[embedding]
v_pauli_cube = "v_pauli.cube"

[output.volumetric]
quantities = ["density", "electrostatic_potential"]
formats = ["cube"]
"#,
    )
    .replace("kpoints = [[0.0, 0.0, 0.0]]", "kgrid = [2, 1, 1]");
    fs::write(&k_input, k_toml).unwrap();

    let k_res = run_baandi(&k_input, &k_out, &[]);
    assert!(
        k_res.status.success(),
        "DFT-CES k-grid run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&k_res.stdout),
        String::from_utf8_lossy(&k_res.stderr)
    );
    let k_phi = volumetric_out::read_cube(&k_out.join("electrostatic_potential.cube"), &cell, dims)
        .unwrap();
    let k_phi_mean = k_phi.iter().sum::<f64>() / k_phi.len() as f64;
    assert!(
        k_phi_mean.abs() < 1.0e-12,
        "k-grid electrostatic_potential mean {k_phi_mean:e} is not zero"
    );

    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn embedding_preflight_fail_closed_guards() {
    let root = temp_dir("preflight_guards");
    write_synthetic_upf(&root);

    let cell =
        Cell::from_user_rows_bohr([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]).unwrap();
    let bad_grid = Array3::<f64>::zeros([10, 10, 10]);
    let mut bad_bytes = Vec::new();
    volumetric_out::write_cube(&mut bad_bytes, &cell, &[], &bad_grid, "wrong_dims").unwrap();
    fs::write(root.join("wrong_dims.cube"), &bad_bytes).unwrap();

    let mm_block = r#"[embedding]
mm_charges = [{ charge_e = 0.2, fractional = [0.8, 0.2, 0.2], sigma_bohr = 0.5 }]
"#;

    struct GuardCase {
        tag: &'static str,
        toml_text: String,
        env: &'static [(&'static str, &'static str)],
        expected_substr: &'static str,
    }

    let cases = [
        GuardCase {
            tag: "embedding_plus_solvation",
            toml_text: base_dimer_toml(&format!("{mm_block}\n[solvation]\nepsilon_bulk = 78.4\n")),
            env: &[],
            expected_substr: "solvation",
        },
        GuardCase {
            tag: "embedding_plus_symmetry_auto",
            toml_text: base_dimer_toml(&format!("{mm_block}\n[symmetry]\nmode = \"auto\"\n")),
            env: &[],
            expected_substr: "symmetry",
        },
        GuardCase {
            tag: "embedding_plus_stress",
            toml_text: base_dimer_toml(&format!("{mm_block}\n[output]\nstress = true\n")),
            env: &[],
            expected_substr: "stress",
        },
        GuardCase {
            tag: "embedding_empty_table",
            toml_text: base_dimer_toml("[embedding]\n"),
            env: &[],
            expected_substr: "empty",
        },
        GuardCase {
            tag: "embedding_mismatched_cube_grid",
            toml_text: base_dimer_toml("[embedding]\nrho_mm_cube = \"wrong_dims.cube\"\n"),
            env: &[],
            expected_substr: "grid dimensions",
        },
        GuardCase {
            tag: "embedding_strict_oracle",
            toml_text: base_dimer_toml(mm_block),
            env: &[("BAANDI_REFERENCE_STRICT", "on")],
            expected_substr: "strict_oracle",
        },
    ];

    for case in &cases {
        let input = root.join(format!("{}.toml", case.tag));
        let out = root.join(format!("out_{}", case.tag));
        fs::write(&input, &case.toml_text).unwrap();
        let res = run_baandi(&input, &out, case.env);
        assert!(
            !res.status.success(),
            "case {} unexpectedly succeeded:\nstdout:\n{}",
            case.tag,
            String::from_utf8_lossy(&res.stdout)
        );
        let stderr = String::from_utf8_lossy(&res.stderr);
        assert!(
            stderr
                .to_lowercase()
                .contains(&case.expected_substr.to_lowercase()),
            "case {}: stderr did not mention {:?}:\n{stderr}",
            case.tag,
            case.expected_substr
        );
    }

    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn finite_temperature_embedding_and_density_volumetric_export_succeeds() {
    let root = temp_dir("finite_t_ces_volumetric");
    write_synthetic_upf(&root);

    let cell =
        Cell::from_user_rows_bohr([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]).unwrap();
    let dims = [12, 12, 12];
    let rho_mm = Array3::from_shape_fn(dims, |(i, j, k)| {
        let fx = i as f64 / dims[0] as f64;
        let fy = j as f64 / dims[1] as f64;
        let fz = k as f64 / dims[2] as f64;
        0.015 * (TAU * fx).cos() * (TAU * fy).sin() + 0.01 * (TAU * fz).cos()
    });
    let mut rho_bytes = Vec::new();
    volumetric_out::write_cube(&mut rho_bytes, &cell, &[], &rho_mm, "rho_mm").unwrap();
    fs::write(root.join("rho_mm.cube"), &rho_bytes).unwrap();

    // 1. Finite-T Fermi-Dirac + embedding + density/electrostatic_potential volumetric export
    //    must succeed (required by `baandi ces` on metallic/smeared slabs).
    let input = root.join("fd_ces.toml");
    let out = root.join("out_fd");
    let toml_text = base_dimer_toml(
        r#"[occupations]
mode = "fermi_dirac"
smearing_ha = 0.005
band_cap = 8

[embedding]
rho_mm_cube = "rho_mm.cube"

[output.volumetric]
quantities = ["density", "electrostatic_potential"]
formats = ["cube"]
"#,
    )
    .replace("nbands = 4", "nbands = 8");
    fs::write(&input, &toml_text).unwrap();

    let res = run_baandi(&input, &out, &[]);
    assert!(
        res.status.success(),
        "finite-T embedding + volumetric run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&res.stdout),
        String::from_utf8_lossy(&res.stderr)
    );
    let density_vals = volumetric_out::read_cube(&out.join("density.cube"), &cell, dims).unwrap();
    let phi_vals =
        volumetric_out::read_cube(&out.join("electrostatic_potential.cube"), &cell, dims).unwrap();
    let dvol = cell.volume_bohr3() / density_vals.len() as f64;
    let n_el: f64 = density_vals.iter().sum::<f64>() * dvol;
    assert!(
        (n_el - 4.0).abs() < 1.0e-7,
        "finite-T density cube integral {n_el:.10} != 4.0"
    );
    let phi_mean: f64 = phi_vals.iter().sum::<f64>() / phi_vals.len() as f64;
    assert!(
        phi_mean.abs() < 1.0e-12,
        "finite-T electrostatic_potential mean {phi_mean:e} != 0"
    );

    // 2. Orbital-resolved volumetric quantities (`elf`) remain rejected under finite-T.
    let bad_input = root.join("fd_elf.toml");
    let bad_out = root.join("out_fd_elf");
    let bad_toml = toml_text.replace(
        r#"quantities = ["density", "electrostatic_potential"]"#,
        r#"quantities = ["density", "elf"]"#,
    );
    fs::write(&bad_input, &bad_toml).unwrap();
    let bad_res = run_baandi(&bad_input, &bad_out, &[]);
    assert!(
        !bad_res.status.success(),
        "finite-T ELF request should still be rejected"
    );

    fs::remove_dir_all(&root).unwrap();
}
