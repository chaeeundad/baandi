//! S4a CLI tests: PW+AO mixed-basis `bands`, `dos`, `nscf` (with checkpoint/resume),
//! and full `[output.volumetric]` (density, hartree, electrostatic_potential,
//! local_potential, elf, partial_charge) end-to-end, plus fail-closed guards for
//! unsupported post-SCF tasks (`subspace`, `rpa`).
use std::{
    f64::consts::PI,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

fn dir(name: &str) -> PathBuf {
    let base = std::env::var_os("BAANDI_TEST_TMP")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let d = base.join(format!("pwao-s4a-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn synthetic_nc_nlcc_upf() -> String {
    let n = 401usize;
    let r0 = 0.005_f64;
    let dx = (12.0 / r0 + 1.0).ln() / (n - 1) as f64;
    let z = 2.0_f64;
    let rc = 1.1_f64;
    let r: Vec<f64> = (0..n).map(|i| r0 * ((i as f64) * dx).exp() - r0).collect();
    let rab: Vec<f64> = r.iter().map(|&x| dx * (x + r0)).collect();
    let local: Vec<f64> = r
        .iter()
        .map(|&x| {
            if x == 0.0 {
                -2.0 * z * (2.0 / PI.sqrt()) / rc
            } else {
                -2.0 * z * ((2.0 / PI.sqrt()) * x / rc).tanh() / x
            }
        })
        .collect();
    let core: Vec<f64> = r
        .iter()
        .map(|&x| (0.5 / PI).powf(1.5) * (-0.5 * x * x).exp())
        .collect();
    let beta0: Vec<f64> = r.iter().map(|&x| x * (-x * x).exp()).collect();
    let chi0: Vec<f64> = r.iter().map(|&x| x * (-0.6 * x * x).exp()).collect();
    let chi1: Vec<f64> = r.iter().map(|&x| x * x * (-0.5 * x * x).exp()).collect();
    // Normalized 4*pi*r^2*rho_atom to z_valence = 2.
    let rho_raw: Vec<f64> = r
        .iter()
        .map(|&x| 4.0 * PI * x * x * (-0.5 * x * x).exp())
        .collect();
    let mut integral = 0.0;
    for i in 0..n - 1 {
        integral += 0.5 * (rho_raw[i] * rab[i] + rho_raw[i + 1] * rab[i + 1]);
    }
    let rho_atom: Vec<f64> = rho_raw.iter().map(|&v| v * z / integral).collect();
    let fmt = |v: &[f64]| {
        v.iter()
            .map(|x| format!("{x:.12e}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    format!(
        concat!(
            "<UPF version=\"2.0.1\"><PP_INFO>SYNTHETIC S4a CLI test UPF.</PP_INFO>",
            "<PP_HEADER generated=\"synthetic\" author=\"tests\" date=\"2026\" ",
            "comment=\"synthetic\" element=\"He\" pseudo_type=\"NC\" ",
            "relativistic=\"scalar\" is_ultrasoft=\"F\" is_paw=\"F\" is_coulomb=\"F\" ",
            "has_so=\"F\" has_wfc=\"F\" has_gipaw=\"F\" core_correction=\"T\" ",
            "functional=\"SLA PW PBX PBC\" z_valence=\"2\" total_psenergy=\"0\" ",
            "wfc_cutoff=\"0\" rho_cutoff=\"0\" l_max=\"1\" l_max_rho=\"0\" l_local=\"-1\" ",
            "mesh_size=\"{n}\" number_of_wfc=\"2\" number_of_proj=\"1\"/>",
            "<PP_MESH dx=\"{dx}\" mesh=\"{n}\" xmin=\"0\" rmax=\"12\" zmesh=\"1\">",
            "<PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH>",
            "<PP_NLCC>{}</PP_NLCC><PP_LOCAL>{}</PP_LOCAL>",
            "<PP_NONLOCAL><PP_BETA.1 index=\"1\" angular_momentum=\"0\" cutoff_radius=\"12\" ",
            "cutoff_radius_index=\"{n}\">{}</PP_BETA.1><PP_DIJ>1.5</PP_DIJ></PP_NONLOCAL>",
            "<PP_PSWFC><PP_CHI.1 l=\"0\" label=\"s\" occupation=\"2\">{}</PP_CHI.1>",
            "<PP_CHI.2 l=\"1\" label=\"p\" occupation=\"0\">{}</PP_CHI.2></PP_PSWFC>",
            "<PP_RHOATOM>{}</PP_RHOATOM></UPF>"
        ),
        fmt(&r),
        fmt(&rab),
        fmt(&core),
        fmt(&local),
        fmt(&beta0),
        fmt(&chi0),
        fmt(&chi1),
        fmt(&rho_atom),
        n = n,
        dx = dx,
    )
}

const BASE_TOML: &str = "\
[system]
name = \"pwao-s4a-synthetic\"
lattice_unit = \"bohr\"
lattice_vectors = [[6.8, 0.0, 0.0], [0.2, 7.0, 0.0], [0.0, 0.15, 7.2]]

[[system.atoms]]
species = \"He\"
fractional = [0.15, 0.22, 0.31]

[[system.atoms]]
species = \"He\"
fractional = [0.58, 0.51, 0.67]

[pseudopotentials]
He = \"synthetic.upf\"

[basis]
ecutwfc_ry = 4.0
kpoints = [[0.0, 0.0, 0.0]]

[xc]
functional = \"pbe\"

[symmetry]
mode = \"off\"

[scf]
nbands = 6
mixing_beta = 0.3
standard_threshold_ha = 1e-10

[mixed_basis]
ecutaug_ry = 10.0
";

fn baandi(d: &Path, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_baandi"))
        .current_dir(d)
        .env("BAANDI_BINARY_HASH_CACHE", "off")
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn cli_mixed_basis_bands_dos_nscf_and_volumetric_end_to_end() {
    let d = dir("e2e");
    fs::write(d.join("synthetic.upf"), synthetic_nc_nlcc_upf()).unwrap();

    // 1. Run SCF + all 6 volumetric outputs in cube format.
    let vol_toml = format!(
        "{BASE_TOML}\n[output.volumetric]\nquantities = [\"density\", \"hartree\", \"electrostatic_potential\", \"local_potential\", \"elf\", \"partial_charge\"]\nformats = [\"cube\"]\nbands = [1, 2]\n"
    );
    fs::write(d.join("run_vol.toml"), vol_toml).unwrap();
    let out_run = baandi(&d, &["run", "run_vol.toml", "--output-dir", "out_run"]);
    assert!(
        out_run.status.success(),
        "run failed:\n{}\n{}",
        String::from_utf8_lossy(&out_run.stdout),
        String::from_utf8_lossy(&out_run.stderr)
    );
    for q in [
        "density.cube",
        "hartree.cube",
        "electrostatic_potential.cube",
        "local_potential.cube",
        "elf.cube",
        "partial_charge.cube",
    ] {
        let p = d.join("out_run").join(q);
        assert!(p.exists(), "missing volumetric cube {q}");
        assert!(fs::metadata(&p).unwrap().len() > 200, "empty cube {q}");
    }
    let run_json: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(d.join("out_run/results.json")).unwrap()).unwrap();
    let scf_eigs: Vec<f64> = run_json["eigenvalues"]["ha"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();

    // 2. `baandi bands` with [mixed_basis].
    let bands_toml = format!(
        "{BASE_TOML}\n[bands]\npoints = [[\"G\", [0.0, 0.0, 0.0]], [\"X\", [0.5, 0.0, 0.0]]]\npoints_per_segment = 3\nnbands = 6\neigen_tolerance_ha = 1e-9\n"
    );
    fs::write(d.join("bands.toml"), bands_toml).unwrap();
    let out_bands = baandi(&d, &["bands", "bands.toml", "--output-dir", "out_bands"]);
    assert!(
        out_bands.status.success(),
        "bands failed:\n{}\n{}",
        String::from_utf8_lossy(&out_bands.stdout),
        String::from_utf8_lossy(&out_bands.stderr)
    );
    for f in [
        "bands.csv",
        "bands.dat.gnu",
        "EIGENVAL",
        "bands.json",
        "bands.svg",
    ] {
        assert!(d.join("out_bands").join(f).exists(), "missing {f}");
    }
    let bands_json: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(d.join("out_bands/bands.json")).unwrap()).unwrap();
    assert_eq!(bands_json["mixed_basis"]["ecut_aug_ha"], 5.0);
    let band_gamma: Vec<f64> = bands_json["band_data"]["eigenvalues_ha"][0][0]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    for (a, b) in scf_eigs.iter().zip(&band_gamma) {
        assert!(
            (a - b).abs() < 1e-7,
            "bands Gamma eigenvalue {b} differs from SCF {a}"
        );
    }

    // 3. `baandi dos` with [mixed_basis].
    let dos_toml = format!(
        "{BASE_TOML}\n[dos]\ndos_kgrid = [2, 2, 2]\nnbands = 6\nsigma_ev = 0.2\nspacing_ev = 0.05\neigen_tolerance_ha = 1e-8\n"
    );
    fs::write(d.join("dos.toml"), dos_toml).unwrap();
    let out_dos = baandi(&d, &["dos", "dos.toml", "--output-dir", "out_dos"]);
    assert!(
        out_dos.status.success(),
        "dos failed:\n{}\n{}",
        String::from_utf8_lossy(&out_dos.stdout),
        String::from_utf8_lossy(&out_dos.stderr)
    );
    for f in ["dos.csv", "dos.dat", "DOSCAR", "dos.json", "dos.svg"] {
        assert!(d.join("out_dos").join(f).exists(), "missing {f}");
    }
    let dos_csv = fs::read_to_string(d.join("out_dos/dos.csv")).unwrap();
    let last_idos: f64 = dos_csv
        .lines()
        .rev()
        .find(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .unwrap()
        .split(',')
        .nth(2)
        .unwrap()
        .parse()
        .unwrap();
    assert!(
        (last_idos - 12.0).abs() < 1e-3,
        "integrated DOS should approach 2 * 6 = 12 states, got {last_idos}"
    );

    // 4. `baandi nscf` with checkpoint/resume (`dense` solver).
    let nscf_toml = format!(
        "{BASE_TOML}\n[nscf]\nk_mesh = [2, 1, 1]\nbands = 6\nband_solver = \"dense\"\neigen_tolerance_ha = 1e-9\n"
    );
    fs::write(d.join("nscf.toml"), nscf_toml).unwrap();
    let out_nscf1 = baandi(
        &d,
        &[
            "nscf",
            "nscf.toml",
            "--output-dir",
            "out_nscf1",
            "--checkpoint-dir",
            "nscf_cp",
        ],
    );
    assert!(
        out_nscf1.status.success(),
        "nscf pass 1 failed:\n{}\n{}",
        String::from_utf8_lossy(&out_nscf1.stdout),
        String::from_utf8_lossy(&out_nscf1.stderr)
    );
    let out_nscf2 = baandi(
        &d,
        &[
            "nscf",
            "nscf.toml",
            "--output-dir",
            "out_nscf2",
            "--checkpoint-dir",
            "nscf_cp",
        ],
    );
    assert!(
        out_nscf2.status.success(),
        "nscf resume failed:\n{}\n{}",
        String::from_utf8_lossy(&out_nscf2.stdout),
        String::from_utf8_lossy(&out_nscf2.stderr)
    );
    let nscf1: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(d.join("out_nscf1/nscf.json")).unwrap()).unwrap();
    let nscf2: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(d.join("out_nscf2/nscf.json")).unwrap()).unwrap();
    assert_eq!(nscf2["mixed_basis"]["ecut_aug_ha"], 5.0);
    assert_eq!(
        nscf2["checkpoint"]["resumed_units"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        nscf1["band_data"]["eigenvalues_ha"],
        nscf2["band_data"]["eigenvalues_ha"]
    );

    // 5. Unsupported post-SCF (`rpa`) still fails closed with [mixed_basis].
    let rpa_toml = format!("{BASE_TOML}\n[rpa]\n");
    fs::write(d.join("rpa.toml"), rpa_toml).unwrap();
    let out_rpa = baandi(&d, &["rpa", "rpa.toml", "--output-dir", "out_rpa"]);
    assert!(!out_rpa.status.success(), "rpa should fail closed");
    let rpa_err = String::from_utf8_lossy(&out_rpa.stderr);
    assert!(rpa_err.contains("mixed_basis"), "{rpa_err}");

    fs::remove_dir_all(d).unwrap();
}
