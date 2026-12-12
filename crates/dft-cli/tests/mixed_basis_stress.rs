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

/// Synthetic norm-conserving UPF with `PP_CHI` radial channels explicitly normalized
/// under `dft_physics::hubbard::projectors::radial_norm_squared`.
///
/// Distinct from `write_synthetic_upf` above (an unnormalized `SLA PZ` helium fixture
/// retained for non-Hubbard tests and `lda-pz` fail-closed preflight): qualified
/// active-`U` PW+AO stress and relaxation runs require normalized `PP_CHI` projectors
/// and a qualified functional header (`"SLA PW"` or `"PBE"`).
#[allow(clippy::too_many_arguments)]
fn write_normalized_hubbard_upf(
    dir: &Path,
    filename: &str,
    functional_header: &str,
    element: &str,
    z: f64,
    rc: f64,
    betas: &[(usize, f64, f64)],
    chis: &[(&str, usize, f64, f64)],
) -> PathBuf {
    let path = dir.join(filename);
    let points = 301usize;
    let (end, r0) = (12.0_f64, 0.02);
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
    let alpha = 1.0 / (rc * rc);
    let rho: Vec<f64> = r
        .iter()
        .map(|&rv| z * 4.0 * PI * rv * rv * (alpha / PI).powf(1.5) * (-alpha * rv * rv).exp())
        .collect();
    let mut beta = String::new();
    let mut dij = vec![0.0; betas.len() * betas.len()];
    for (i, (l, w, d)) in betas.iter().enumerate() {
        let v: Vec<f64> = r
            .iter()
            .map(|&rv| rv.powi(*l as i32 + 1) * (-rv * rv / (w * w)).exp())
            .collect();
        beta.push_str(&format!(
            "<PP_BETA.{n} index=\"{n}\" angular_momentum=\"{l}\" cutoff_radius=\"12\" cutoff_radius_index=\"{points}\">{}</PP_BETA.{n}>",
            fmt_arr(&v),
            n = i + 1
        ));
        dij[i * betas.len() + i] = *d;
    }
    let render = |w: &[Vec<f64>]| {
        let mut wfc = String::new();
        for (i, ((label, l, occ, _), v)) in chis.iter().zip(w).enumerate() {
            wfc.push_str(&format!(
                "<PP_CHI.{n} l=\"{l}\" label=\"{label}\" occupation=\"{occ}\">{}</PP_CHI.{n}>",
                fmt_arr(v),
                n = i + 1
            ));
        }
        format!(
            r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC NORMALIZED PW+AO HUBBARD STRESS CLI TEST</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="{element}" pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="{functional_header}" z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="2" l_max_rho="0" l_local="-1" mesh_size="{points}" number_of_wfc="{}" number_of_proj="{}" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH><PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL>{beta}<PP_DIJ>{}</PP_DIJ></PP_NONLOCAL><PP_RHOATOM>{}</PP_RHOATOM><PP_PSWFC>{wfc}</PP_PSWFC></UPF>"#,
            chis.len(),
            betas.len(),
            fmt_arr(&r),
            fmt_arr(&rab),
            fmt_arr(&local),
            fmt_arr(&dij),
            fmt_arr(&rho),
        )
    };
    let raw: Vec<Vec<f64>> = chis
        .iter()
        .map(|(_, l, _, a)| {
            r.iter()
                .map(|&rv| rv.powi(*l as i32 + 1) * (-a * rv * rv).exp())
                .collect()
        })
        .collect();
    let pp0 = dft_upf::parse_upf(&render(&raw)).unwrap();
    let normalized: Vec<Vec<f64>> = raw
        .iter()
        .enumerate()
        .map(|(c, v)| {
            let norm_sq = dft_physics::hubbard::projectors::radial_norm_squared(&pp0, c).unwrap();
            v.iter().map(|x| x / norm_sq.sqrt()).collect()
        })
        .collect();
    fs::write(&path, render(&normalized)).unwrap();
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

fn cell_volume_from_rows(rows: &Value) -> f64 {
    let r = rows.as_array().expect("lattice rows");
    let v = |i: usize| -> [f64; 3] {
        let row = r[i].as_array().unwrap();
        [
            row[0].as_f64().unwrap(),
            row[1].as_f64().unwrap(),
            row[2].as_f64().unwrap(),
        ]
    };
    let a = v(0);
    let b = v(1);
    let c = v(2);
    let cross = [
        b[1] * c[2] - b[2] * c[1],
        b[2] * c[0] - b[0] * c[2],
        b[0] * c[1] - b[1] * c[0],
    ];
    (a[0] * cross[0] + a[1] * cross[1] + a[2] * cross[2]).abs()
}

#[test]
fn cli_mixed_basis_auto_symmetry_vc_relax() {
    let dir = temp_dir("vc-relax-auto-sym");
    let upf_path = write_synthetic_upf(&dir, "he.xml");
    let upf_sha = dft_cli::run::sha256(&fs::read(&upf_path).unwrap());
    let input = dir.join("input.toml");
    let out = dir.join("out");
    // Compressed diamond-FCC primitive cell (Fd-3m, 48 ops):
    // symmetry=auto reduces 2x2x2 Gamma-centered k-mesh (8 -> 3 IBZ k-points),
    // promotes the augmentation FFT grid to a symmetry-compatible mesh,
    // updates the cell isotropically while preserving cubic symmetry,
    // and performs the final nominal-cutoff basis rebuild.
    let toml_text = r#"[system]
name = "diamond_fcc_vc_relax_auto_sym_mixed"
lattice_unit = "bohr"
lattice_vectors = [[0.0, 4.55, 4.55], [4.55, 0.0, 4.55], [4.55, 4.55, 0.0]]
[[system.atoms]]
species = "He"
fractional = [0.0, 0.0, 0.0]
[[system.atoms]]
species = "He"
fractional = [0.25, 0.25, 0.25]

[pseudopotentials]
He = "he.xml"

[basis]
ecutwfc_ry = 4.0
kgrid = [2, 2, 2]
kshift = [0.0, 0.0, 0.0]

[xc]
functional = "lda-pz"

[scf]
max_iterations = 80
standard_threshold_ha = 1e-10
nbands = 6
mixing_beta = 0.4

[symmetry]
mode = "auto"

[mixed_basis]
ecutaug_ry = 9.0
enrichment = "pswfc"
dense_solver_max_dim = 0

[relax]
mode = "cell"
method = "bfgs"
max_steps = 12
force_tol_ha_bohr = 1e-4
stress_tol_ha_bohr3 = 1e-4
"#;
    let in_sha = dft_cli::run::sha256(toml_text.as_bytes());
    fs::write(&input, toml_text).unwrap();

    // First verify auto-symmetry actually applies (8 -> 3 IBZ k-points, 48 ops, compatible grid).
    let single_out = dir.join("single_check");
    let single_in = dir.join("single.toml");
    fs::write(
        &single_in,
        format!("{toml_text}\n[output]\nstress = true\n"),
    )
    .unwrap();
    let single = run_baandi("run", &single_in, Some(&single_out));
    assert!(
        single.status.success(),
        "single-point auto-sym check failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&single.stdout),
        String::from_utf8_lossy(&single.stderr)
    );
    let single_json: Value =
        serde_json::from_slice(&fs::read(single_out.join("results.json")).unwrap()).unwrap();
    let group_order = single_json["reference_scf"]["symmetry"]["group_order"]
        .as_u64()
        .expect("group_order");
    let ibz_k = single_json["reference_scf"]["symmetry"]["irreducible_k_count"]
        .as_u64()
        .expect("irreducible_k_count");
    let init_grid = &single_json["basis"]["fft_grid"];
    assert_eq!(group_order, 48, "expected Fd-3m 48 ops, got {group_order}");
    assert_eq!(ibz_k, 3, "expected 8 -> 3 IBZ k-points, got {ibz_k}");
    assert_eq!(
        single_json["kpoints"]["count"].as_u64(),
        Some(3),
        "expected 3 active k-points"
    );

    // Run real CLI vc-relax with symmetry.mode = "auto".
    let run = run_baandi("relax", &input, Some(&out));
    assert!(
        run.status.success(),
        "auto-sym vc-relax failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );

    let results: Value =
        serde_json::from_slice(&fs::read(out.join("results.json")).unwrap()).unwrap();
    let restart_wrap: Value =
        serde_json::from_slice(&fs::read(out.join("restart.json")).unwrap()).unwrap();
    let restart: Value =
        serde_json::from_str(restart_wrap["payload"].as_str().expect("restart payload")).unwrap();
    let relax = &results["relaxation"];
    assert_eq!(
        relax["status"].as_str().unwrap(),
        "converged",
        "auto-sym vc-relax must converge, failures={}",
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
    let e0 = enthalpies[0].as_f64().unwrap();
    let e_last = enthalpies.last().unwrap().as_f64().unwrap();
    assert!(
        e_last < e0 - 1e-4,
        "auto-sym vc-relax must lower enthalpy: e0={e0:.10} e_last={e_last:.10}"
    );

    // Inspect initial frame, final frozen frame, and rebuilt final frame.
    let frames = results["relaxation"]["frames"]
        .as_array()
        .expect("relaxation.frames array");
    let f0 = &frames[0];
    let v0 = cell_volume_from_rows(&f0["cell_columns_bohr"]);
    let s0 = max_abs_tensor(&f0["stress_ha_bohr3"]);
    assert!(
        s0 > 1e-4,
        "initial stress must start above stress_tol_ha_bohr3=1e-4, got {s0:.3e}"
    );
    let f_frozen = &relax["frozen_final"]["frame"];
    let v_frozen = cell_volume_from_rows(&f_frozen["cell_columns_bohr"]);
    let s_frozen = max_abs_tensor(&f_frozen["stress_ha_bohr3"]);
    assert!(
        (v_frozen - v0).abs() > 1.0,
        "cell volume must actually update during auto-sym vc-relax: v0={v0:.4} -> v_frozen={v_frozen:.4}"
    );
    assert!(
        s_frozen < 1e-4 && s_frozen < s0 * 0.1,
        "frozen stress must drop below tolerance: s0={s0:.3e} -> s_frozen={s_frozen:.3e}"
    );
    // Cubic symmetry preservation check on frozen final stress.
    let sf = f_frozen["stress_ha_bohr3"].as_array().unwrap();
    let sxx = sf[0].as_array().unwrap()[0].as_f64().unwrap();
    let syy = sf[1].as_array().unwrap()[1].as_f64().unwrap();
    let szz = sf[2].as_array().unwrap()[2].as_f64().unwrap();
    let sxy = sf[0].as_array().unwrap()[1].as_f64().unwrap();
    assert!((sxx - syy).abs() < 1e-10 && (sxx - szz).abs() < 1e-10);
    assert!(sxy.abs() < 1e-10);

    // Final nominal-cutoff basis rebuild must occur and return finite isotropic stress.
    assert_eq!(
        relax["rebuilt_final"]["basis_protocol"].as_str(),
        Some("nominal_cutoff_rebuilt")
    );
    let f_rebuilt = &relax["rebuilt_final"]["frame"];
    let v_rebuilt = cell_volume_from_rows(&f_rebuilt["cell_columns_bohr"]);
    let s_rebuilt = max_abs_tensor(&f_rebuilt["stress_ha_bohr3"]);
    let e_rebuilt = f_rebuilt["energy_ha"].as_f64().unwrap();
    assert!((v_rebuilt - v_frozen).abs() < 1e-10);
    assert!(s_rebuilt.is_finite() && s_rebuilt < s0);

    // Also verify symmetry is actually preserved on the relaxed final.toml cell
    // and check rebuilt nominal-cutoff FFT grid & basis telemetry.
    let final_toml_path = out.join("final.toml");
    assert!(final_toml_path.exists(), "final.toml must be written");
    let rebuilt_check_out = dir.join("rebuilt_check");
    let rebuilt_check_in = dir.join("rebuilt_check.toml");
    let final_toml_text = fs::read_to_string(&final_toml_path).unwrap();
    let tail_sections = &toml_text[toml_text.find("[pseudopotentials]").unwrap()..];
    fs::write(
        &rebuilt_check_in,
        format!("{final_toml_text}\n{tail_sections}\n[output]\nstress = true\n"),
    )
    .unwrap();
    let rebuilt_single = run_baandi("run", &rebuilt_check_in, Some(&rebuilt_check_out));
    assert!(
        rebuilt_single.status.success(),
        "final.toml auto-sym check failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&rebuilt_single.stdout),
        String::from_utf8_lossy(&rebuilt_single.stderr)
    );
    let rebuilt_json: Value =
        serde_json::from_slice(&fs::read(rebuilt_check_out.join("results.json")).unwrap()).unwrap();
    let final_group_order = rebuilt_json["reference_scf"]["symmetry"]["group_order"]
        .as_u64()
        .unwrap();
    let final_ibz_k = rebuilt_json["reference_scf"]["symmetry"]["irreducible_k_count"]
        .as_u64()
        .unwrap();
    let final_grid = &rebuilt_json["basis"]["fft_grid"];
    let init_npw = &single_json["mixed_basis"]["n_pw_per_k"];
    let final_npw = &rebuilt_json["mixed_basis"]["n_pw_per_k"];
    assert_eq!(final_group_order, 48);
    assert_eq!(final_ibz_k, 3);
    assert!(
        (rebuilt_json["total_energy"]["ha"].as_f64().unwrap() - e_rebuilt).abs() < 1e-10,
        "rebuilt_final energy must match standalone nominal-cutoff SCF on final.toml"
    );
    assert_ne!(
        init_npw, final_npw,
        "nominal-cutoff basis rebuild must actually update PW counts for the relaxed cell"
    );

    for (idx, fr) in frames.iter().enumerate() {
        let vf = cell_volume_from_rows(&fr["cell_columns_bohr"]);
        let ef = fr["energy_ha"].as_f64().unwrap();
        let sf_max = max_abs_tensor(&fr["stress_ha_bohr3"]);
        eprintln!(
            "PR175-VCRELAX-AUTOSYM-FRAME[{idx}] V={vf:.6} E={ef:.10} max|S|={sf_max:.3e} prov={}",
            fr["provenance"]
        );
    }
    eprintln!(
        "PR175-VCRELAX-AUTOSYM upf_sha256={upf_sha} in_sha256={in_sha} ops={group_order}->{final_group_order} ibz_k={ibz_k}->{final_ibz_k} init_grid={init_grid} relax_grid={} rebuilt_grid={final_grid} n_pw={init_npw}->{final_npw} steps={accepted} V0={v0:.6} V_final={v_rebuilt:.6} E0={e0:.10} E_frozen={e_last:.10} E_rebuilt={e_rebuilt:.10} S0={s0:.3e} S_frozen={s_frozen:.3e} S_rebuilt={s_rebuilt:.3e} rebuilt=nominal_cutoff_rebuilt",
        restart["grid"]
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

    // 0. Base active-U + [mixed_basis] (without stress or relax) must pass `baandi validate`,
    //    proving the rejections below are specifically for the unsupported stress / vc-relax combination.
    let base_in = dir.join("u_base.toml");
    fs::write(&base_in, hubbard_base).unwrap();
    let val_base = run_baandi("validate", &base_in, None);
    assert!(
        val_base.status.success(),
        "base active-U + mixed_basis input must validate cleanly:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&val_base.stdout),
        String::from_utf8_lossy(&val_base.stderr)
    );

    // 1. Active Hubbard + [mixed_basis] + lda-pz + forces/stress/vc-relax must fail closed,
    //    explicitly naming both hubbard and lda-pz.
    let forces_in = dir.join("u_forces.toml");
    fs::write(
        &forces_in,
        format!("{hubbard_base}\n[output]\nforces = true\n"),
    )
    .unwrap();
    let out_forces = run_baandi("run", &forces_in, Some(&dir.join("out_u_forces")));
    assert!(
        !out_forces.status.success(),
        "lda-pz active Hubbard + mixed_basis + forces must fail closed"
    );
    let err_forces = format!(
        "{}{}",
        String::from_utf8_lossy(&out_forces.stdout),
        String::from_utf8_lossy(&out_forces.stderr)
    );
    assert!(
        err_forces.contains("hubbard")
            && err_forces.contains("lda-pz")
            && err_forces.contains("forces"),
        "expected explicit hubbard+lda-pz+forces rejection, got: {err_forces}"
    );

    let stress_in = dir.join("u_stress.toml");
    fs::write(
        &stress_in,
        format!("{hubbard_base}\n[output]\nstress = true\n"),
    )
    .unwrap();
    let out_stress = run_baandi("run", &stress_in, Some(&dir.join("out_u_stress")));
    assert!(
        !out_stress.status.success(),
        "lda-pz active Hubbard + mixed_basis + stress must fail closed"
    );
    let err_stress = format!(
        "{}{}",
        String::from_utf8_lossy(&out_stress.stdout),
        String::from_utf8_lossy(&out_stress.stderr)
    );
    assert!(
        err_stress.contains("hubbard")
            && err_stress.contains("lda-pz")
            && err_stress.contains("stress"),
        "expected explicit hubbard+lda-pz+stress rejection, got: {err_stress}"
    );

    let vcrelax_in = dir.join("u_vcrelax.toml");
    fs::write(
        &vcrelax_in,
        format!("{hubbard_base}\n[relax]\nmode = \"cell\"\nmax_steps = 2\n"),
    )
    .unwrap();
    let out_vcrelax = run_baandi("relax", &vcrelax_in, Some(&dir.join("out_u_vcrelax")));
    assert!(
        !out_vcrelax.status.success(),
        "lda-pz active Hubbard + mixed_basis + vc-relax must fail closed"
    );
    let err_vcrelax = format!(
        "{}{}",
        String::from_utf8_lossy(&out_vcrelax.stdout),
        String::from_utf8_lossy(&out_vcrelax.stderr)
    );
    assert!(
        err_vcrelax.contains("hubbard")
            && err_vcrelax.contains("lda-pz")
            && err_vcrelax.contains("relax"),
        "expected explicit hubbard+lda-pz+relax rejection, got: {err_vcrelax}"
    );

    // 2. Normalized NC fixtures (distinct from the unnormalized SLA PZ helium UPF above)
    //    for both lda-pw ("SLA PW") and pbe ("PBE") to test unqualified negative controls
    //    AND qualified positive stress + ions_cell relaxation controls.
    write_normalized_hubbard_upf(
        &dir,
        "metal_pw.upf",
        "SLA PW",
        "H",
        4.0,
        1.08,
        &[(0, 1.05, 1.8), (2, 1.25, -5.5)],
        &[("4S", 0, 0.0, 0.55), ("3D", 2, 4.0, 1.05)],
    );
    write_normalized_hubbard_upf(
        &dir,
        "anion_pw.upf",
        "SLA PW",
        "H",
        2.0,
        0.98,
        &[(0, 0.95, -9.0)],
        &[("2S", 0, 2.0, 0.85), ("2P", 1, 0.0, 0.78)],
    );
    write_normalized_hubbard_upf(
        &dir,
        "metal_pbe.upf",
        "PBE",
        "H",
        4.0,
        1.08,
        &[(0, 1.05, 1.8), (2, 1.25, -5.5)],
        &[("4S", 0, 0.0, 0.55), ("3D", 2, 4.0, 1.05)],
    );
    write_normalized_hubbard_upf(
        &dir,
        "anion_pbe.upf",
        "PBE",
        "H",
        2.0,
        0.98,
        &[(0, 0.95, -9.0)],
        &[("2S", 0, 2.0, 0.85), ("2P", 1, 0.0, 0.78)],
    );

    let qualified_toml = |xc_func: &str, m_upf: &str, o_upf: &str, with_mb: bool, extra: &str| {
        let mb = if with_mb {
            "[mixed_basis]\necutaug_ry = 9.0\nenrichment = \"pswfc\"\n"
        } else {
            ""
        };
        format!(
            "[system]\nname = \"hubbard_mb_stress_{xc_func}\"\nlattice_unit = \"bohr\"\n\
lattice_vectors = [[6.3, 0.25, -0.10], [0.15, 6.1, 0.20], [-0.08, 0.12, 6.4]]\n\
[[system.atoms]]\nspecies = \"M\"\nfractional = [0.08, 0.10, 0.06]\n\
[[system.atoms]]\nspecies = \"O\"\nfractional = [0.56, 0.46, 0.52]\n\
[pseudopotentials]\nM = {{ path = \"{m_upf}\", element = \"H\" }}\n\
O = {{ path = \"{o_upf}\", element = \"H\" }}\n\
[basis]\necutwfc_ry = 4.0\nkpoints = [[0.125, -0.175, 0.075, 1.0]]\n\
[xc]\nfunctional = \"{xc_func}\"\n\
[occupations]\nmode = \"fermi_dirac\"\nsmearing_ha = 0.015\nband_cap = 8\n\
[scf]\nmax_iterations = 200\nstandard_threshold_ha = 1e-10\nmixing_beta = 0.35\n\
[hubbard]\nprojector = \"ortho-atomic\"\n\
[[hubbard.site]]\nspecies = \"M\"\nshell = \"3D\"\nu_ev = 4.0\n\
{mb}{extra}\n"
        )
    };

    // 2a. Unqualified active-U stress/relax combinations on lda-pw MUST still fail closed.
    let neg_cases: [(&str, &str, String, &[&str]); 6] = [
        (
            "purepw_stress",
            "run",
            qualified_toml(
                "lda-pw",
                "metal_pw.upf",
                "anion_pw.upf",
                false,
                "[output]\nstress = true\n",
            ),
            &["hubbard"],
        ),
        (
            "purepw_relax",
            "relax",
            qualified_toml(
                "lda-pw",
                "metal_pw.upf",
                "anion_pw.upf",
                false,
                "[relax]\nmode = \"ions_cell\"\nmax_steps = 1\n",
            ),
            &["hubbard"],
        ),
        (
            "spin_stress",
            "run",
            qualified_toml(
                "lda-pw",
                "metal_pw.upf",
                "anion_pw.upf",
                true,
                "[spin]\nmode = \"collinear\"\ntotal_moment = 0.0\n[output]\nstress = true\n",
            ),
            &["hubbard", "spin"],
        ),
        (
            "sym_auto_stress",
            "run",
            qualified_toml(
                "lda-pw",
                "metal_pw.upf",
                "anion_pw.upf",
                true,
                "[symmetry]\nmode = \"auto\"\n[output]\nstress = true\n",
            ),
            &["hubbard", "symmetry"],
        ),
        (
            "verify_off_stress",
            "run",
            qualified_toml(
                "lda-pw",
                "metal_pw.upf",
                "anion_pw.upf",
                true,
                "[output]\nstress = true\n",
            )
            .replace("[scf]\n", "[scf]\nverify = \"off\"\n"),
            &["hubbard", "verify"],
        ),
        (
            "pulay_scan_stress",
            "run",
            qualified_toml(
                "lda-pw",
                "metal_pw.upf",
                "anion_pw.upf",
                true,
                "[output]\nstress = true\nstress_pulay_assessment = true\n",
            ),
            &["hubbard", "stress_pulay_assessment"],
        ),
    ];
    for (tag, subcmd, content, expected_any) in neg_cases {
        let in_path = dir.join(format!("neg_{tag}.toml"));
        fs::write(&in_path, content).unwrap();
        let out = run_baandi(subcmd, &in_path, Some(&dir.join(format!("out_neg_{tag}"))));
        assert!(
            !out.status.success(),
            "negative control {tag} must fail closed"
        );
        let msg = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        )
        .to_lowercase();
        assert!(
            expected_any.iter().any(|k| msg.contains(k)),
            "negative control {tag} expected one of {expected_any:?}, got: {msg}"
        );
    }

    // 3. Qualified positive controls: BOTH lda-pw and pbe nonmagnetic NC FD symmetry=off
    //    PW+AO active-U `stress = true` run AND `mode = "ions_cell"` relax succeed with
    //    verified Hubbard + Pulay derivatives.
    for (tag, xc_func, m_upf, o_upf) in [
        ("ldapw", "lda-pw", "metal_pw.upf", "anion_pw.upf"),
        ("pbe", "pbe", "metal_pbe.upf", "anion_pbe.upf"),
    ] {
        let run_in = dir.join(format!("pos_run_{tag}.toml"));
        fs::write(
            &run_in,
            qualified_toml(
                xc_func,
                m_upf,
                o_upf,
                true,
                "[output]\nforces = true\nstress = true\n",
            ),
        )
        .unwrap();
        let run_out_dir = dir.join(format!("out_pos_run_{tag}"));
        let run_out = run_baandi("run", &run_in, Some(&run_out_dir));
        assert!(
            run_out.status.success(),
            "qualified {tag} active-U run failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&run_out.stdout),
            String::from_utf8_lossy(&run_out.stderr)
        );
        let res: Value =
            serde_json::from_slice(&fs::read(run_out_dir.join("results.json")).unwrap()).unwrap();
        assert_eq!(res["forces"]["status"], "available", "{tag} forces");
        assert!(res["forces"]["per_term"].get("pulay").is_some());
        assert!(res["forces"]["per_term"].get("hubbard").is_some());
        let stress = &res["stress"];
        assert_eq!(stress["status"], "available", "{tag} stress");
        assert_eq!(stress["basis_protocol"], "frozen_miller_set");
        assert!(
            stress["antisymmetric_norm_ha_bohr3"].as_f64().unwrap() < 1e-8,
            "{tag} antisymmetric_norm too large: {}",
            stress["antisymmetric_norm_ha_bohr3"]
        );
        assert!(stress["per_term"].get("pulay").is_some());
        assert!(stress["per_term"].get("hubbard").is_some());
        assert_eq!(res["hubbard"]["verification"]["per_site_passed"], true);
        assert_eq!(res["hubbard"]["verification"]["budget_passed"], true);
        let ledger = stress["derivative_ledger"]
            .as_array()
            .expect("derivative_ledger array");
        assert!(
            ledger.iter().any(|e| {
                e["term_id"] == "hubbard"
                    && e["active"] == true
                    && e["stress_capability"] == "available"
            }),
            "{tag}: hubbard stress ledger entry missing or unavailable: {ledger:?}"
        );

        let relax_in = dir.join(format!("pos_relax_{tag}.toml"));
        fs::write(
            &relax_in,
            qualified_toml(
                xc_func,
                m_upf,
                o_upf,
                true,
                "[relax]\nmode = \"ions_cell\"\nmax_steps = 2\nforce_tol_ha_bohr = 1e-8\nstress_tol_ha_bohr3 = 1e-8\n",
            ),
        )
        .unwrap();
        let relax_out_dir = dir.join(format!("out_pos_relax_{tag}"));
        let relax_out = run_baandi("relax", &relax_in, Some(&relax_out_dir));
        assert!(
            matches!(relax_out.status.code(), Some(0) | Some(3)),
            "qualified {tag} ions_cell relax failed ({:?}): {}",
            relax_out.status.code(),
            String::from_utf8_lossy(&relax_out.stderr)
        );
        let relax_json_path = relax_out_dir.join("results.json");
        let relax_res: Value =
            serde_json::from_slice(&fs::read(&relax_json_path).unwrap()).unwrap();
        let frames = relax_res["relaxation"]["frames"].as_array().unwrap();
        assert!(frames.len() >= 2, "{tag}: expected >= 2 relaxation frames");
        for (idx, frame) in frames.iter().enumerate() {
            assert!(
                frame["stress_ha_bohr3"].is_array(),
                "{tag} step {idx} missing stress_ha_bohr3"
            );
            assert!(
                frame["cell_columns_bohr"].is_array(),
                "{tag} step {idx} missing cell_columns_bohr"
            );
            assert_eq!(frame["verification"]["passed"], true);
            assert_eq!(frame["verification"]["hubbard_active"], true);
            assert_eq!(frame["verification"]["hubbard_passed"], true);
        }
        let e0 = frames[0]["energy_ha"].as_f64().unwrap();
        let e_last = frames.last().unwrap()["energy_ha"].as_f64().unwrap();
        assert!(
            e_last < e0,
            "{tag} ions_cell relax: expected free-energy/enthalpy descent (e0={e0:.12e}, e_last={e_last:.12e})"
        );
    }

    eprintln!(
        "PR175-HUBBARD-GATE upf_sha256={upf_sha} base_validate=PASS lda_pz_rejected=forces,stress,vc-relax:PASS qualified_pos=lda-pw,pbe:PASS"
    );
}
