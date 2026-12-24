//! Lane C7 CLI integration tests for qualified S2 free-moment collinear spin
//! (`Constraint::Total`) PW+AO (`U = 0` and `+U`) `baandi run`:
//! 1. Positive `baandi run` for free-moment `U = 0` (PBE + `starting_magnetization`)
//!    and free-moment active `+U` (`Atomic` & `OrthoAtomic`, multi-k non-Gamma,
//!    `starting_magnetization`, plus spin-flip `mu -> -mu` parity), validating full
//!    `results.json` schema (`spin.constraint.kind == "none"`,
//!    `occupations.chemical_potential_kind == "common"`, `thermodynamics.free_energy_ha`,
//!    `spin.moment_mu_b`, per-spin `hubbard` matrices, site moments, `E_U`,
//!    `verification.passed` + `hubbard.verification.passed`, `mixed_basis`) and
//!    `hubbard_occupations.csv` via `tests/read_hubbard_outputs.py`.
//! 2. `U = 0` `[hubbard]` bit-identical parity against `[hubbard]` absent under
//!    free-moment `Constraint::Total` (`Atomic` & `OrthoAtomic`).
//! 3. Exhaustive negative fail-closed rejection matrix across both `U = 0` and `+U`:
//!    `forces`, `stress`, `relax`, `md.bomd`, `phonon`, `bands`, `dos`, `nscf`,
//!    `symmetry = "auto"`, `checkpoint`, `xc.pw92_prefactor = "original"`,
//!    `xc.functional = "lda-pz"`, `scf.verify = "off"`,
//!    `scf.reference_preconditioning = "tf"`, `BAANDI_REFERENCE_STRICT=on`, and USPP.

use dft_physics::data::erf;
use dft_upf::parse_upf;
use serde_json::Value;
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "baandi-pwao-free-spin-cli-{}-{name}",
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

fn write_normalized_nc_upf(dir: &Path, filename: &str, functional: &str) -> PathBuf {
    let path = dir.join(filename);
    let points = 241usize;
    let z = 2.0_f64;
    let rc = 1.05_f64;
    let (end, r0) = (12.0_f64, 0.02_f64);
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
    let betas: &[(usize, f64, f64)] = &[(0, 1.0, 0.25), (1, 1.05, 0.18)];
    let chis: &[(&str, usize, f64, f64)] = &[("1S", 0, 1.5, 0.75), ("2P", 1, 0.5, 0.55)];

    let mut beta_xml = String::new();
    let mut dij = vec![0.0_f64; betas.len() * betas.len()];
    for (i, &(l, w, d)) in betas.iter().enumerate() {
        let v: Vec<f64> = r
            .iter()
            .map(|&rv| rv.powi(l as i32 + 1) * (-rv * rv / (w * w)).exp())
            .collect();
        beta_xml.push_str(&format!(
            "<PP_BETA.{n} index=\"{n}\" angular_momentum=\"{l}\" cutoff_radius=\"12\" cutoff_radius_index=\"{points}\">{}</PP_BETA.{n}>",
            fmt_arr(&v),
            n = i + 1
        ));
        dij[i * betas.len() + i] = d;
    }

    let build = |w: &[Vec<f64>]| -> String {
        let mut wfc = String::new();
        for (i, ((label, l, occ, _), v)) in chis.iter().zip(w).enumerate() {
            wfc.push_str(&format!(
                "<PP_CHI.{n} l=\"{l}\" label=\"{label}\" occupation=\"{occ}\">{}</PP_CHI.{n}>",
                fmt_arr(v),
                n = i + 1
            ));
        }
        format!(
            r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC LANE C7 FREE SPIN CLI TEST</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="He"
pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F"
has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="{functional}"
z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="1" l_max_rho="0"
l_local="-1" mesh_size="{points}" number_of_wfc="{}" number_of_proj="{}" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH>
<PP_LOCAL>{}</PP_LOCAL>
<PP_NONLOCAL>{beta_xml}<PP_DIJ>{}</PP_DIJ></PP_NONLOCAL>
<PP_RHOATOM>{}</PP_RHOATOM>
<PP_PSWFC>{wfc}</PP_PSWFC>
</UPF>"#,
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
    let pp0 = parse_upf(&build(&raw)).unwrap();
    let normalized: Vec<Vec<f64>> = raw
        .iter()
        .enumerate()
        .map(|(c, v)| {
            let n = dft_physics::hubbard::projectors::radial_norm_squared(&pp0, c).unwrap();
            v.iter().map(|x| x / n.sqrt()).collect()
        })
        .collect();
    fs::write(&path, build(&normalized)).unwrap();
    path
}

fn write_synthetic_uspp_upf(dir: &Path, filename: &str) -> PathBuf {
    let path = dir.join(filename);
    let points = 81usize;
    let (rmin, rmax) = (0.01_f64, 10.0_f64);
    let dx = (rmax / rmin).ln() / (points - 1) as f64;
    let r: Vec<f64> = (0..points).map(|i| rmin * (i as f64 * dx).exp()).collect();
    let rab: Vec<f64> = r.iter().map(|&rv| dx * rv).collect();
    let z = 2.0_f64;
    let rc = 1.0_f64;
    let local: Vec<f64> = r.iter().map(|&rv| -2.0 * z * erf(rv / rc) / rv).collect();
    let beta: Vec<f64> = r.iter().map(|&rv| rv * (-rv * rv).exp()).collect();
    let q_r: Vec<f64> = vec![0.0; points];
    let chi_s: Vec<f64> = r.iter().map(|&rv| rv * (-0.8 * rv * rv).exp()).collect();
    let chi_p: Vec<f64> = r
        .iter()
        .map(|&rv| rv * rv * (-0.7 * rv * rv).exp())
        .collect();
    let rho: Vec<f64> = r
        .iter()
        .map(|&rv| z * 4.0 * PI * rv * rv * (1.0 / PI).powf(1.5) * (-rv * rv).exp())
        .collect();
    let xml = format!(
        r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC USPP TEST</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="He"
pseudo_type="US" relativistic="scalar" is_ultrasoft="T" is_paw="F" is_coulomb="F"
has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PW"
z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="0" l_max_rho="0"
l_local="-1" mesh_size="{points}" number_of_wfc="2" number_of_proj="1" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="{xmin}" rmax="{rmax}" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH>
<PP_LOCAL>{}</PP_LOCAL>
<PP_NONLOCAL><PP_BETA.1 index="1" angular_momentum="0" cutoff_radius="{rmax}" cutoff_radius_index="{points}" ultrasoft_cutoff_radius="2.0">{}</PP_BETA.1><PP_DIJ>1.0</PP_DIJ>
<PP_AUGMENTATION q_with_l="T" nqf="0" nqlc="1"><PP_Q>0.0</PP_Q><PP_QIJL.1.1.0 first_index="1" second_index="1" angular_momentum="0">{}</PP_QIJL.1.1.0></PP_AUGMENTATION></PP_NONLOCAL>
<PP_PSWFC><PP_CHI.1 l="0" label="1S" occupation="1.5">{}</PP_CHI.1><PP_CHI.2 l="1" label="2P" occupation="0.5">{}</PP_CHI.2></PP_PSWFC>
<PP_RHOATOM>{}</PP_RHOATOM></UPF>"#,
        fmt_arr(&r),
        fmt_arr(&rab),
        fmt_arr(&local),
        fmt_arr(&beta),
        fmt_arr(&q_r),
        fmt_arr(&chi_s),
        fmt_arr(&chi_p),
        fmt_arr(&rho),
        xmin = rmin.ln(),
    );
    fs::write(&path, xml).unwrap();
    path
}

fn baandi_clean() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_baandi"));
    for (key, _) in
        std::env::vars().filter(|(k, _)| k.starts_with("BAANDI_") && k != "BAANDI_TEST_TMP")
    {
        cmd.env_remove(key);
    }
    cmd.env("BAANDI_BINARY_HASH_CACHE", "off");
    cmd
}

fn run_ok(dir: &Path, name: &str, toml_text: &str) -> (PathBuf, Value) {
    let inp = dir.join(format!("{name}.toml"));
    let out = dir.join(format!("out_{name}"));
    fs::write(&inp, toml_text).unwrap();
    let output = baandi_clean()
        .current_dir(dir)
        .args(["run", &format!("{name}.toml"), "--output-dir"])
        .arg(&out)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "baandi run {name} failed (code {:?}):\nstdout:\n{}\nstderr:\n{}",
        output.status.code(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let text = fs::read_to_string(out.join("results.json")).unwrap();
    (out, serde_json::from_str(&text).unwrap())
}

fn assert_hubbard_csv_valid(out_dir: &Path) {
    assert!(
        out_dir.join("hubbard_occupations.csv").exists(),
        "missing hubbard_occupations.csv in {}",
        out_dir.display()
    );
    let reader = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/read_hubbard_outputs.py");
    let check = Command::new("python3")
        .arg("-I")
        .arg(&reader)
        .arg(out_dir)
        .output()
        .unwrap();
    assert!(
        check.status.success(),
        "read_hubbard_outputs.py failed on {}:\n{}{}",
        out_dir.display(),
        String::from_utf8_lossy(&check.stdout),
        String::from_utf8_lossy(&check.stderr)
    );
}

fn free_spin_toml(upf: &str, xc: &str, k_block: &str, smearing_ha: f64, extra: &str) -> String {
    format!(
        r#"[system]
name = "pwao_free_spin_cli"
lattice_unit = "bohr"
lattice_vectors = [[7.2, 0.15, 0.0], [0.0, 7.4, 0.10], [0.08, 0.0, 7.6]]
atoms = [
  {{ species = "M", fractional = [0.22, 0.30, 0.35] }},
  {{ species = "M", fractional = [0.60, 0.32, 0.37] }},
]

[pseudopotentials]
M = {{ path = "{upf}", element = "He" }}

[basis]
ecutwfc_ry = 7.0
{k_block}

[xc]
functional = "{xc}"

[occupations]
mode = "fermi_dirac"
smearing_ha = {smearing_ha}
band_cap = 10

[scf]
nbands = 10
max_iterations = 300
mixing_beta = 0.4
standard_threshold_ha = 1e-9
verify = "fixed_point"

[mixed_basis]
ecutaug_ry = 10.0
enrichment = "pswfc"

[output]
forces = false
{extra}
"#
    )
}

#[test]
fn pwao_free_moment_collinear_spin_u0_and_hubbard_cli_e2e() {
    let dir = temp_dir("positive");
    write_normalized_nc_upf(&dir, "m_pbe.upf", "SLA PW PBX PBC");

    // 1. Free-moment non-Hubbard (U = 0) with PBE and starting_magnetization (no G4D fallback!).
    let free_no_u = r#"[spin]
mode = "collinear"
[spin.starting_magnetization]
M = 0.35
"#;
    let (_out_no_u, res_no_u) = run_ok(
        &dir,
        "free_pbe_no_u",
        &free_spin_toml("m_pbe.upf", "pbe", "kgrid = [1, 1, 1]", 0.01, free_no_u),
    );
    assert_eq!(res_no_u["convergence"]["converged"], Value::Bool(true));
    assert_eq!(res_no_u["verified"], Value::Bool(true));
    assert_eq!(res_no_u["verification"]["passed"], Value::Bool(true));
    assert_eq!(res_no_u["spin"]["mode"], "collinear");
    assert_eq!(res_no_u["spin"]["constraint"]["kind"], "none");
    assert_eq!(res_no_u["occupations"]["chemical_potential_kind"], "common");
    assert_eq!(res_no_u["hubbard_model"], "none");
    assert!(
        res_no_u["thermodynamics"]["free_energy_ha"]
            .as_f64()
            .unwrap()
            .is_finite()
    );
    assert!(
        res_no_u["mixed_basis"]["n_ao_kept_per_k"][0]
            .as_u64()
            .unwrap()
            > 0
    );

    // 2. Free-moment active +U (Atomic & OrthoAtomic) on multi-k non-Gamma mesh with starting_magnetization.
    let multik_block = "ktime_reversal = false\nkpoints = [\n  [0.13, 0.27, -0.19, 0.5],\n  [-0.13, -0.27, 0.19, 0.5],\n]";
    let mut ortho_pos: Option<(f64, f64)> = None;
    for proj in ["atomic", "ortho-atomic"] {
        let extra = format!(
            r#"[spin]
mode = "collinear"
[spin.starting_magnetization]
M = 0.5

[hubbard]
projector = "{proj}"
mixing = "joint"
[[hubbard.site]]
species = "M"
shell = "2P"
u_ha = 0.20
"#
        );
        let (out, res) = run_ok(
            &dir,
            &format!("free_multik_{proj}"),
            &free_spin_toml("m_pbe.upf", "pbe", multik_block, 0.005, &extra),
        );
        assert_eq!(res["convergence"]["converged"], Value::Bool(true));
        assert_eq!(res["verified"], Value::Bool(true));
        assert_eq!(res["verification"]["passed"], Value::Bool(true));
        assert_eq!(res["spin"]["mode"], "collinear");
        assert_eq!(res["spin"]["constraint"]["kind"], "none");
        assert_eq!(res["occupations"]["chemical_potential_kind"], "common");
        assert!((res["spin"]["starting_magnetization"]["M"].as_f64().unwrap() - 0.5).abs() < 1e-12);
        let n_ao = res["mixed_basis"]["n_ao_kept_per_k"].as_array().unwrap();
        assert_eq!(n_ao.len(), 2);
        assert!(n_ao.iter().all(|v| v.as_u64().unwrap() > 0));
        assert_eq!(res["hubbard_model"]["active"], Value::Bool(true));
        assert_eq!(res["hubbard_model"]["projector"], proj);
        assert_eq!(res["hubbard"]["in_total_energy"], Value::Bool(true));
        assert!(res["hubbard"]["energy_ha"].as_f64().unwrap().abs() > 1e-4);
        assert_eq!(res["hubbard"]["verification"]["passed"], Value::Bool(true));
        assert_eq!(
            res["hubbard"]["verification"]["per_site_passed"],
            Value::Bool(true)
        );
        assert_eq!(
            res["hubbard"]["verification"]["budget_passed"],
            Value::Bool(true)
        );
        let per_site = res["hubbard"]["per_site"].as_array().unwrap();
        assert_eq!(per_site.len(), 4, "2 sites x 2 spins");
        assert_eq!(per_site[0]["spin"], "up");
        assert_eq!(per_site[1]["spin"], "down");
        assert_eq!(
            res["hubbard"]["site_moments_mu_b"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        assert_hubbard_csv_valid(&out);
        if proj == "ortho-atomic" {
            ortho_pos = Some((
                res["thermodynamics"]["free_energy_ha"].as_f64().unwrap(),
                res["spin"]["moment_mu_b"].as_f64().unwrap(),
            ));
        }
    }

    // 3. Spin-flip symmetry under free-moment +U: seed M = -0.5 gives identical F and negated M_z.
    let extra_neg = r#"[spin]
mode = "collinear"
[spin.starting_magnetization]
M = -0.5

[hubbard]
projector = "ortho-atomic"
mixing = "joint"
[[hubbard.site]]
species = "M"
shell = "2P"
u_ha = 0.20
"#;
    let (out_neg, res_neg) = run_ok(
        &dir,
        "free_multik_ortho_neg",
        &free_spin_toml("m_pbe.upf", "pbe", multik_block, 0.005, extra_neg),
    );
    assert_hubbard_csv_valid(&out_neg);
    let (f_pos, m_pos) = ortho_pos.unwrap();
    let f_neg = res_neg["thermodynamics"]["free_energy_ha"]
        .as_f64()
        .unwrap();
    let m_neg = res_neg["spin"]["moment_mu_b"].as_f64().unwrap();
    assert!(
        (f_pos - f_neg).abs() <= 1e-9,
        "free-moment spin-flip free energy mismatch: |{f_pos} - {f_neg}| = {:.3e}",
        (f_pos - f_neg).abs()
    );
    assert!(
        (m_pos + m_neg).abs() <= 1e-6,
        "free-moment spin-flip moment mismatch: m_pos={m_pos}, m_neg={m_neg}"
    );
}

#[test]
fn pwao_free_moment_u0_hubbard_bit_identical_vs_hubbard_absent() {
    let dir = temp_dir("u0-parity");
    write_normalized_nc_upf(&dir, "m_lda.upf", "SLA PW");

    let spin_free = "[spin]\nmode = \"collinear\"\n[spin.starting_magnetization]\nM = 0.3\n";
    let (_out_plain, res_plain) = run_ok(
        &dir,
        "free_plain",
        &free_spin_toml("m_lda.upf", "lda-pw", "kgrid = [1, 1, 1]", 0.01, spin_free),
    );
    assert_eq!(res_plain["hubbard_model"], "none");
    let e_plain = res_plain["energies"]["total"]["ha"].as_f64().unwrap();
    let f_plain = res_plain["thermodynamics"]["free_energy_ha"]
        .as_f64()
        .unwrap();
    let m_plain = res_plain["spin"]["moment_mu_b"].as_f64().unwrap();
    let eigs_plain: Vec<u64> = res_plain["band_data"]["eigenvalues_ha"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap().to_bits())
        .collect();

    for proj in ["atomic", "ortho-atomic"] {
        let u0_extra = format!(
            "{spin_free}\n[hubbard]\nprojector = \"{proj}\"\n[[hubbard.site]]\nspecies = \"M\"\nshell = \"2P\"\nu_ha = 0.0\n"
        );
        let (out_u0, res_u0) = run_ok(
            &dir,
            &format!("free_u0_{proj}"),
            &free_spin_toml("m_lda.upf", "lda-pw", "kgrid = [1, 1, 1]", 0.01, &u0_extra),
        );
        assert_eq!(res_u0["hubbard_model"]["active"], Value::Bool(false));
        assert_eq!(res_u0["hubbard"]["in_total_energy"], Value::Bool(false));
        assert_eq!(res_u0["hubbard"]["energy_ha"].as_f64().unwrap(), 0.0);
        assert_eq!(
            res_u0["energies"]["total"]["ha"]
                .as_f64()
                .unwrap()
                .to_bits(),
            e_plain.to_bits(),
            "free-moment U=0 ({proj}) total energy must be bit-identical"
        );
        assert_eq!(
            res_u0["thermodynamics"]["free_energy_ha"]
                .as_f64()
                .unwrap()
                .to_bits(),
            f_plain.to_bits(),
            "free-moment U=0 ({proj}) free energy must be bit-identical"
        );
        assert_eq!(
            res_u0["spin"]["moment_mu_b"].as_f64().unwrap().to_bits(),
            m_plain.to_bits(),
            "free-moment U=0 ({proj}) relaxed moment must be bit-identical"
        );
        let eigs_u0: Vec<u64> = res_u0["band_data"]["eigenvalues_ha"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap().to_bits())
            .collect();
        assert_eq!(
            eigs_u0, eigs_plain,
            "free-moment U=0 ({proj}) eigenvalues must be bit-identical"
        );
        assert_hubbard_csv_valid(&out_u0);
    }
}

#[test]
fn pwao_free_moment_collinear_spin_cli_fail_closed_matrix() {
    let dir = temp_dir("fail-closed");
    write_normalized_nc_upf(&dir, "m_lda.upf", "SLA PW");
    write_normalized_nc_upf(&dir, "m_pbe.upf", "SLA PW PBX PBC");
    write_synthetic_uspp_upf(&dir, "m_uspp.upf");

    let spin_free = "[spin]\nmode = \"collinear\"\n";
    let hub = "[hubbard]\nprojector = \"ortho-atomic\"\n[[hubbard.site]]\nspecies = \"M\"\nshell = \"2P\"\nu_ha = 0.15\n";

    let assert_rejected = |name: &str,
                           subcmd: &[&str],
                           toml_text: &str,
                           extra_env: Option<(&str, &str)>,
                           needles: &[&str]| {
        let inp = dir.join(format!("{name}.toml"));
        fs::write(&inp, toml_text).unwrap();
        let mut cmd = baandi_clean();
        if let Some((k, v)) = extra_env {
            cmd.env(k, v);
        }
        let out = cmd.current_dir(&dir).args(subcmd).output().unwrap();
        let combined = format!(
            "{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success(),
            "case {name} ({subcmd:?}) unexpectedly succeeded:\n{combined}"
        );
        assert!(
            needles.iter().any(|n| combined.contains(n)),
            "case {name} expected one of {needles:?} in:\n{combined}"
        );
    };

    // 1. forces (both U=0 and +U)
    for (tag, extra) in [
        ("u0", spin_free.to_string()),
        ("u", format!("{spin_free}\n{hub}")),
    ] {
        let t = free_spin_toml("m_pbe.upf", "pbe", "kgrid = [1, 1, 1]", 0.01, &extra)
            .replace("forces = false", "forces = true");
        let name = format!("forces_{tag}");
        assert_rejected(
            &name,
            &["validate", &format!("{name}.toml")],
            &t,
            None,
            &["forces", "hubbard"],
        );
    }

    // 2. stress (both U=0 and +U)
    for (tag, extra) in [
        ("u0", spin_free.to_string()),
        ("u", format!("{spin_free}\n{hub}")),
    ] {
        let t = free_spin_toml("m_pbe.upf", "pbe", "kgrid = [1, 1, 1]", 0.01, &extra)
            .replace("forces = false", "forces = false\nstress = true");
        let name = format!("stress_{tag}");
        assert_rejected(
            &name,
            &["validate", &format!("{name}.toml")],
            &t,
            None,
            &["stress", "hubbard"],
        );
    }

    // 3. relax (both U=0 and +U)
    for (tag, extra) in [
        ("u0", spin_free.to_string()),
        ("u", format!("{spin_free}\n{hub}")),
    ] {
        let t = free_spin_toml(
            "m_pbe.upf",
            "pbe",
            "kgrid = [1, 1, 1]",
            0.01,
            &format!("{extra}\n[relax]\nmax_steps = 2\n"),
        );
        let name = format!("relax_{tag}");
        assert_rejected(
            &name,
            &["validate", &format!("{name}.toml")],
            &t,
            None,
            &["relax", "hubbard"],
        );
    }

    // 4. md.bomd (both U=0 and +U)
    for (tag, extra) in [
        ("u0", spin_free.to_string()),
        ("u", format!("{spin_free}\n{hub}")),
    ] {
        let t = free_spin_toml(
            "m_pbe.upf",
            "pbe",
            "kgrid = [1, 1, 1]",
            0.01,
            &format!("{extra}\n[md.bomd]\n"),
        );
        let name = format!("md_{tag}");
        assert_rejected(
            &name,
            &["validate", &format!("{name}.toml")],
            &t,
            None,
            &["md", "hubbard"],
        );
    }

    // 5. phonon (both U=0 and +U)
    for (tag, extra) in [
        ("u0", spin_free.to_string()),
        ("u", format!("{spin_free}\n{hub}")),
    ] {
        let t = free_spin_toml(
            "m_pbe.upf",
            "pbe",
            "kgrid = [1, 1, 1]",
            0.01,
            &format!("{extra}\n[phonon]\nsupercell = [1, 1, 1]\n"),
        );
        let name = format!("phonon_{tag}");
        assert_rejected(
            &name,
            &["validate", &format!("{name}.toml")],
            &t,
            None,
            &["phonon", "hubbard"],
        );
    }

    // 6. bands, dos, nscf without [hubbard] (non-Hubbard collinear mixed_basis post-SCF stays rejected;
    //    qualified collinear +U bands/dos/nscf is enabled and tested in pwao_collinear_hubbard_bands_dos.rs)
    {
        let (tag, extra) = ("u0", spin_free);
        let bands = free_spin_toml(
            "m_pbe.upf",
            "pbe",
            "kgrid = [1, 1, 1]",
            0.01,
            &format!(
                "{extra}\n[bands]\npoints=[['G',[0.0,0.0,0.0]],['X',[0.5,0.0,0.0]]]\npoints_per_segment=2\nnbands=8\n"
            ),
        );
        let bname = format!("bands_{tag}");
        assert_rejected(
            &bname,
            &[
                "bands",
                &format!("{bname}.toml"),
                "--output-dir",
                &format!("o_{bname}"),
            ],
            &bands,
            None,
            &["bands", "hubbard", "collinear"],
        );

        let dos = free_spin_toml(
            "m_pbe.upf",
            "pbe",
            "kgrid = [1, 1, 1]",
            0.01,
            &format!("{extra}\n[dos]\ndos_kgrid=[2,2,2]\nnbands=8\n"),
        );
        let dname = format!("dos_{tag}");
        assert_rejected(
            &dname,
            &[
                "dos",
                &format!("{dname}.toml"),
                "--output-dir",
                &format!("o_{dname}"),
            ],
            &dos,
            None,
            &["dos", "hubbard", "collinear"],
        );

        let nscf = free_spin_toml(
            "m_pbe.upf",
            "pbe",
            "kgrid = [1, 1, 1]",
            0.01,
            &format!("{extra}\n[nscf]\nk_mesh=[1,1,1]\nbands=8\n"),
        );
        let nname = format!("nscf_{tag}");
        assert_rejected(
            &nname,
            &[
                "nscf",
                &format!("{nname}.toml"),
                "--output-dir",
                &format!("o_{nname}"),
            ],
            &nscf,
            None,
            &["nscf", "hubbard", "collinear"],
        );
    }

    // 7. symmetry = "auto" (both U=0 and +U)
    for (tag, extra) in [
        ("u0", spin_free.to_string()),
        ("u", format!("{spin_free}\n{hub}")),
    ] {
        let t = free_spin_toml(
            "m_pbe.upf",
            "pbe",
            "kgrid = [1, 1, 1]",
            0.01,
            &format!("{extra}\n[symmetry]\nmode = \"auto\"\n"),
        );
        let name = format!("sym_{tag}");
        assert_rejected(
            &name,
            &["validate", &format!("{name}.toml")],
            &t,
            None,
            &["symmetry"],
        );
    }

    // 8. checkpoint (both U=0 and +U)
    for (tag, extra) in [
        ("u0", spin_free.to_string()),
        ("u", format!("{spin_free}\n{hub}")),
    ] {
        let t = free_spin_toml("m_pbe.upf", "pbe", "kgrid = [1, 1, 1]", 0.01, &extra);
        let name = format!("ckpt_{tag}");
        assert_rejected(
            &name,
            &[
                "checkpoint",
                &format!("{name}.toml"),
                &format!("{name}.ckpt"),
                "--kind",
                "result",
            ],
            &t,
            None,
            &["checkpoint.hubbard", "checkpoint.mixed_basis_spin"],
        );
    }

    // 9. xc.pw92_prefactor = "original"
    let pw92_orig = free_spin_toml(
        "m_pbe.upf",
        "pbe",
        "kgrid = [1, 1, 1]",
        0.01,
        &format!("{spin_free}\n{hub}"),
    )
    .replace(
        "functional = \"pbe\"",
        "functional = \"pbe\"\npw92_prefactor = \"original\"",
    );
    assert_rejected(
        "pw92_original",
        &["validate", "pw92_original.toml"],
        &pw92_orig,
        None,
        &["pw92_prefactor", "original"],
    );

    // 10. xc.functional = "lda-pz"
    let lda_pz = free_spin_toml(
        "m_lda.upf",
        "lda-pz",
        "kgrid = [1, 1, 1]",
        0.01,
        &format!("{spin_free}\n{hub}"),
    )
    .replace(
        "functional = \"lda-pz\"",
        "functional = \"lda-pz\"\nallow_functional_override = true",
    );
    assert_rejected(
        "lda_pz",
        &["validate", "lda_pz.toml"],
        &lda_pz,
        None,
        &["lda-pw and pbe", "xc.functional", "PZ"],
    );

    // 11. scf.verify = "off" (both U=0 and +U)
    for (tag, extra) in [
        ("u0", spin_free.to_string()),
        ("u", format!("{spin_free}\n{hub}")),
    ] {
        let t = free_spin_toml("m_pbe.upf", "pbe", "kgrid = [1, 1, 1]", 0.01, &extra)
            .replace("verify = \"fixed_point\"", "verify = \"off\"");
        let name = format!("verify_off_{tag}");
        assert_rejected(
            &name,
            &["validate", &format!("{name}.toml")],
            &t,
            None,
            &["scf.verify", "fixed_point"],
        );
    }

    // 12. scf.reference_preconditioning = "tf" (both U=0 and +U)
    for (tag, extra) in [
        ("u0", spin_free.to_string()),
        ("u", format!("{spin_free}\n{hub}")),
    ] {
        let t = free_spin_toml("m_pbe.upf", "pbe", "kgrid = [1, 1, 1]", 0.01, &extra).replace(
            "verify = \"fixed_point\"",
            "verify = \"fixed_point\"\nreference_preconditioning = \"tf\"",
        );
        let name = format!("tf_precond_{tag}");
        assert_rejected(
            &name,
            &["validate", &format!("{name}.toml")],
            &t,
            None,
            &["reference_preconditioning", "Thomas-Fermi"],
        );
    }

    // 13. BAANDI_REFERENCE_STRICT=on
    let strict_t = free_spin_toml(
        "m_pbe.upf",
        "pbe",
        "kgrid = [1, 1, 1]",
        0.01,
        &format!("{spin_free}\n{hub}"),
    );
    assert_rejected(
        "strict_oracle",
        &["validate", "strict_oracle.toml"],
        &strict_t,
        Some(("BAANDI_REFERENCE_STRICT", "on")),
        &["strict_oracle", "BAANDI_REFERENCE_STRICT"],
    );

    // 14. USPP pseudopotential rejected at run (both U=0 and +U)
    for (tag, extra) in [
        ("u0", spin_free.to_string()),
        ("u", format!("{spin_free}\n{hub}")),
    ] {
        let uspp_t = free_spin_toml("m_uspp.upf", "lda-pw", "kgrid = [1, 1, 1]", 0.01, &extra);
        let name = format!("uspp_{tag}");
        assert_rejected(
            &name,
            &[
                "run",
                &format!("{name}.toml"),
                "--output-dir",
                &format!("o_{name}"),
            ],
            &uspp_t,
            None,
            &["USPP", "ultrasoft", "norm-conserving", "mixed_basis"],
        );
    }
}
