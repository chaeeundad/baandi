//! S1b CLI integration tests for public Γ·NC·collinear constrained-spin PW+AO SCF.
//!
//! Verifies separately:
//! 1. Fixed-occupation constrained spin (`n_up` / `n_down`) — both enriched PW+AO and
//!    zero-AO parity against pure PW at equal cutoff (`M = 2` and `M = 0`).
//! 2. Fermi-Dirac fixed `total_moment` — fractional moment (`total_moment = 0.4`) and
//!    zero-AO parity against pure PW at equal cutoff.
//! 3. Fail-closed rejections of all out-of-scope S1b combinations (free-moment,
//!    starting_magnetization, forces, stress, non-Γ / multi-k, symmetry=auto, hubbard,
//!    checkpoint, bands).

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
        "baandi-mixed-basis-spin-{}-{name}",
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

/// Synthetic norm-conserving PBE-compatible UPF (He, z_valence = 2) with 1s/2p PP_PSWFC.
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
    let xml = format!(
        r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC MIXED BASIS SPIN TEST ONLY</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="He"
pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F"
has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PW PBX PBC"
z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="1" l_max_rho="0"
l_local="-1" mesh_size="{points}" number_of_wfc="2" number_of_proj="2" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH>
<PP_LOCAL>{}</PP_LOCAL>
<PP_NONLOCAL>
<PP_BETA.1 index="1" angular_momentum="0" cutoff_radius="12" cutoff_radius_index="{points}">{}</PP_BETA.1>
<PP_BETA.2 index="2" angular_momentum="1" cutoff_radius="12" cutoff_radius_index="{points}">{}</PP_BETA.2>
<PP_DIJ>1.8 0.0 0.0 2.4</PP_DIJ>
</PP_NONLOCAL>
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
        fmt_arr(&chi_s),
        fmt_arr(&chi_p),
    );
    fs::write(&path, xml).unwrap();
    path
}

fn baandi() -> Command {
    Command::new(env!("CARGO_BIN_EXE_baandi"))
}

fn run_json(dir: &Path, name: &str, toml_text: &str) -> Value {
    let inp = dir.join(format!("{name}.toml"));
    let out = dir.join(format!("out_{name}"));
    fs::write(&inp, toml_text).unwrap();
    let output = baandi()
        .arg("run")
        .arg(&inp)
        .arg("--output-dir")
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
    serde_json::from_str(&text).unwrap()
}

fn dimer_base_toml(upf: &str, ecut_ry: f64, fft_grid: [usize; 3], xc: &str, extra: &str) -> String {
    format!(
        r#"[system]
name = "he_dimer_spin"
lattice_unit = "bohr"
lattice_vectors = [[7.0, 0.0, 0.0], [0.0, 7.0, 0.0], [0.0, 0.0, 7.0]]
atoms = [
  {{ species = "He", fractional = [0.22, 0.30, 0.35] }},
  {{ species = "He", fractional = [0.58, 0.30, 0.35] }},
]

[pseudopotentials]
He = "{upf}"

[basis]
ecutwfc_ry = {ecut_ry}
kgrid = [1, 1, 1]
fft_grid = [{}, {}, {}]

[xc]
functional = "{xc}"
allow_functional_override = true

[scf]
nbands = 5
max_iterations = 120
mixing_beta = 0.5
standard_threshold_ha = 1e-9

[output]
forces = false
{extra}
"#,
        fft_grid[0], fft_grid[1], fft_grid[2]
    )
}

#[test]
fn fixed_occupation_constrained_spin_cli_and_zero_ao_parity() {
    let dir = temp_dir("fixed-spin");
    write_synthetic_upf(&dir, "he.xml");

    // 1. Fixed spin M = 2 (n_up = 3, n_down = 1): PW+AO enriched vs zero-AO vs pure PW
    let spin_m2 = "[spin]\nmode = \"collinear\"\nn_up = 3\nn_down = 1\n";
    let pw_m2 = run_json(
        &dir,
        "pw_m2",
        &dimer_base_toml("he.xml", 4.0, [16, 16, 16], "lda-pw", spin_m2),
    );
    let mb_zero_m2 = run_json(
        &dir,
        "mb_zero_m2",
        &dimer_base_toml(
            "he.xml",
            4.0,
            [16, 16, 16],
            "lda-pw",
            &format!(
                "{spin_m2}\n[mixed_basis]\necutaug_ry = 6.0\nenrichment = \"pswfc\"\nspecies = []\n"
            ),
        ),
    );
    let mb_enr_m2 = run_json(
        &dir,
        "mb_enr_m2",
        &dimer_base_toml(
            "he.xml",
            4.0,
            [16, 16, 16],
            "lda-pw",
            &format!("{spin_m2}\n[mixed_basis]\necutaug_ry = 6.0\nenrichment = \"pswfc\"\n"),
        ),
    );

    for (label, res) in [
        ("pw_m2", &pw_m2),
        ("mb_zero_m2", &mb_zero_m2),
        ("mb_enr_m2", &mb_enr_m2),
    ] {
        assert_eq!(
            res["convergence"]["converged"],
            Value::Bool(true),
            "{label}"
        );
        assert_eq!(res["spin"]["mode"], "collinear", "{label}");
        assert_eq!(res["occupations"]["policy"], "fixed_insulator", "{label}");
        let ch = res["spin"]["channel_electrons"].as_array().unwrap();
        assert!((ch[0].as_f64().unwrap() - 3.0).abs() < 1e-9, "{label} n_up");
        assert!(
            (ch[1].as_f64().unwrap() - 1.0).abs() < 1e-9,
            "{label} n_down"
        );
        assert!(
            (res["spin"]["moment_mu_b"].as_f64().unwrap() - 2.0).abs() < 1e-9,
            "{label} moment"
        );
    }

    // Zero-AO PW+AO must match pure PW at equal cutoff.
    let e_pw = pw_m2["energies"]["total"]["ha"].as_f64().unwrap();
    let e_zero = mb_zero_m2["energies"]["total"]["ha"].as_f64().unwrap();
    let e_enr = mb_enr_m2["energies"]["total"]["ha"].as_f64().unwrap();
    assert!(
        (e_zero - e_pw).abs() < 1e-8,
        "zero-AO fixed spin M=2 energy mismatch: |{e_zero} - {e_pw}| = {:.3e}",
        (e_zero - e_pw).abs()
    );
    assert!(
        mb_enr_m2["mixed_basis"]["n_ao_kept_per_k"][0]
            .as_u64()
            .unwrap()
            > 0,
        "enriched PW+AO must retain AO functions"
    );
    assert!(
        mb_enr_m2["verification"]["attempts"][0]["spin_density_residual"]
            .as_f64()
            .unwrap()
            <= 1e-8,
        "channel verification spin_density_residual must be recorded and <= 1e-8"
    );
    assert!(
        e_enr <= e_zero + 1e-7,
        "enriched PW+AO energy ({e_enr}) should not exceed zero-AO energy ({e_zero})"
    );

    // 2. Fixed spin M = 0 (n_up = 2, n_down = 2) with PBE
    let spin_m0 = "[spin]\nmode = \"collinear\"\nn_up = 2\nn_down = 2\n";
    let mb_enr_m0 = run_json(
        &dir,
        "mb_enr_m0_pbe",
        &dimer_base_toml(
            "he.xml",
            4.0,
            [16, 16, 16],
            "pbe",
            &format!("{spin_m0}\n[mixed_basis]\necutaug_ry = 6.0\nenrichment = \"pswfc\"\n"),
        ),
    );
    assert_eq!(mb_enr_m0["convergence"]["converged"], Value::Bool(true));
    assert!(mb_enr_m0["spin"]["moment_mu_b"].as_f64().unwrap().abs() < 1e-9);
    let ch0 = mb_enr_m0["spin"]["channel_electrons"].as_array().unwrap();
    assert!((ch0[0].as_f64().unwrap() - 2.0).abs() < 1e-9);
    assert!((ch0[1].as_f64().unwrap() - 2.0).abs() < 1e-9);
}

#[test]
fn fermi_dirac_fixed_total_moment_cli_and_zero_ao_parity() {
    let dir = temp_dir("fd-fixed-moment");
    write_synthetic_upf(&dir, "he.xml");

    let fd_m04 = "[occupations]\nmode = \"fermi_dirac\"\nsmearing_ha = 0.005\n[spin]\nmode = \"collinear\"\ntotal_moment = 0.4\n";
    let pw = run_json(
        &dir,
        "pw_fd_m04",
        &dimer_base_toml("he.xml", 4.0, [16, 16, 16], "pbe", fd_m04),
    );
    let mb_zero = run_json(
        &dir,
        "mb_zero_fd_m04",
        &dimer_base_toml(
            "he.xml",
            4.0,
            [16, 16, 16],
            "pbe",
            &format!(
                "{fd_m04}\n[mixed_basis]\necutaug_ry = 6.0\nenrichment = \"pswfc\"\nspecies = []\n"
            ),
        ),
    );
    let mb_enr = run_json(
        &dir,
        "mb_enr_fd_m04",
        &dimer_base_toml(
            "he.xml",
            4.0,
            [16, 16, 16],
            "pbe",
            &format!("{fd_m04}\n[mixed_basis]\necutaug_ry = 6.0\nenrichment = \"pswfc\"\n"),
        ),
    );

    for (label, res) in [("pw", &pw), ("mb_zero", &mb_zero), ("mb_enr", &mb_enr)] {
        assert_eq!(
            res["convergence"]["converged"],
            Value::Bool(true),
            "{label}"
        );
        assert_eq!(res["occupations"]["policy"], "fermi_dirac", "{label}");
        assert_eq!(
            res["occupations"]["chemical_potential_kind"], "per_spin",
            "{label}"
        );
        assert_eq!(
            res["spin"]["constraint"]["kind"], "fixed_total_moment",
            "{label}"
        );
        let ch = res["spin"]["channel_electrons"].as_array().unwrap();
        assert!((ch[0].as_f64().unwrap() - 2.2).abs() < 1e-9, "{label} n_up");
        assert!(
            (ch[1].as_f64().unwrap() - 1.8).abs() < 1e-9,
            "{label} n_down"
        );
        assert!(
            (res["spin"]["moment_mu_b"].as_f64().unwrap() - 0.4).abs() < 1e-9,
            "{label} moment"
        );
    }

    let f_pw = pw["thermodynamics"]["free_energy_ha"].as_f64().unwrap();
    let f_zero = mb_zero["thermodynamics"]["free_energy_ha"]
        .as_f64()
        .unwrap();
    assert!(
        (f_zero - f_pw).abs() < 1e-8,
        "zero-AO FD fixed total_moment free energy mismatch: |{f_zero} - {f_pw}| = {:.3e}",
        (f_zero - f_pw).abs()
    );
    assert!(
        mb_enr["verification"]["attempts"][0]["spin_density_residual"]
            .as_f64()
            .unwrap()
            <= 1e-8
    );
}

#[test]
fn s1b_cli_fail_closed_rejections() {
    let dir = temp_dir("fail-closed");
    write_synthetic_upf(&dir, "he.xml");
    let mb = "[mixed_basis]\necutaug_ry = 6.0\nenrichment = \"pswfc\"\n";
    let fixed_spin = "[spin]\nmode = \"collinear\"\nn_up = 2\nn_down = 2\n";

    let cases: Vec<(&str, &str, String, &str)> = vec![
        (
            "free_moment_fd_forces",
            "validate",
            dimer_base_toml(
                "he.xml",
                4.0,
                [16, 16, 16],
                "pbe",
                &format!(
                    "{mb}\n[occupations]\nmode = \"fermi_dirac\"\nsmearing_ha = 0.01\n[spin]\nmode = \"collinear\"\n"
                ),
            )
            .replace("forces = false", "forces = true"),
            "forces",
        ),
        (
            "starting_magnetization",
            "validate",
            dimer_base_toml(
                "he.xml",
                4.0,
                [16, 16, 16],
                "pbe",
                &format!(
                    "{mb}\n[spin]\nmode = \"collinear\"\nn_up = 2\nn_down = 2\n[spin.starting_magnetization]\nHe = 0.2\n"
                ),
            ),
            "starting_magnetization",
        ),
        (
            "forces_enabled",
            "validate",
            dimer_base_toml(
                "he.xml",
                4.0,
                [16, 16, 16],
                "pbe",
                &format!("{mb}\n{fixed_spin}"),
            )
            .replace("forces = false", "forces = true"),
            "forces",
        ),
        (
            "stress_enabled",
            "validate",
            dimer_base_toml(
                "he.xml",
                4.0,
                [16, 16, 16],
                "pbe",
                &format!("{mb}\n{fixed_spin}"),
            )
            .replace("forces = false", "forces = false\nstress = true"),
            "stress",
        ),
        (
            "non_gamma_kmesh",
            "validate",
            dimer_base_toml(
                "he.xml",
                4.0,
                [16, 16, 16],
                "pbe",
                &format!("{mb}\n{fixed_spin}"),
            )
            .replace("kgrid = [1, 1, 1]", "kgrid = [2, 1, 1]"),
            "Gamma-only",
        ),
        (
            "symmetry_auto",
            "validate",
            dimer_base_toml(
                "he.xml",
                4.0,
                [16, 16, 16],
                "pbe",
                &format!("{mb}\n{fixed_spin}\n[symmetry]\nmode = \"auto\"\n"),
            ),
            "symmetry",
        ),
        (
            "hubbard_coupled",
            "validate",
            dimer_base_toml(
                "he.xml",
                4.0,
                [16, 16, 16],
                "pbe",
                &format!(
                    "{mb}\n{fixed_spin}\n[hubbard]\nmanifold = [{{ species = \"He\", l = 1, u_ev = 2.0 }}]\n"
                ),
            ),
            "hubbard",
        ),
        (
            "bands_postscf",
            "bands",
            dimer_base_toml(
                "he.xml",
                4.0,
                [16, 16, 16],
                "pbe",
                &format!(
                    "{mb}\n{fixed_spin}\n[bands]\nnbands = 5\npreset = \"sc\"\npoints_per_segment = 2\n"
                ),
            ),
            "collinear spin post-processing",
        ),
    ];

    for (name, subcmd, toml_text, expected) in cases {
        let inp = dir.join(format!("{name}.toml"));
        fs::write(&inp, &toml_text).unwrap();
        let output = baandi().arg(subcmd).arg(&inp).output().unwrap();
        assert!(
            !output.status.success(),
            "case {name} unexpectedly succeeded"
        );
        let combined = format!(
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            combined.contains(expected),
            "case {name} expected substring {expected:?} in output:\n{combined}"
        );
    }

    // Checkpoint save on collinear mixed_basis must fail with checkpoint.mixed_basis_spin.
    let cp_inp = dir.join("cp_spin.toml");
    let cp_out = dir.join("cp_spin.ckpt");
    fs::write(
        &cp_inp,
        dimer_base_toml(
            "he.xml",
            4.0,
            [16, 16, 16],
            "pbe",
            &format!("{mb}\n{fixed_spin}"),
        ),
    )
    .unwrap();
    let cp_run = baandi()
        .arg("checkpoint")
        .arg(&cp_inp)
        .arg(&cp_out)
        .output()
        .unwrap();
    assert!(!cp_run.status.success(), "collinear checkpoint must fail");
    let cp_err = format!(
        "{}\n{}",
        String::from_utf8_lossy(&cp_run.stdout),
        String::from_utf8_lossy(&cp_run.stderr)
    );
    assert!(
        cp_err.contains("checkpoint.mixed_basis_spin"),
        "expected checkpoint.mixed_basis_spin, got:\n{cp_err}"
    );
}
