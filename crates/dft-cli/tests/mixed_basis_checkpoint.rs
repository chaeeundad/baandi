//! S4b CLI tests: `baandi checkpoint` and `baandi restart` (v2 exact continuation
//! and result export) for `[mixed_basis]` fixed-occupation and Fermi-Dirac runs,
//! plus v1 strict-oracle rejection check.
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
    let d = base.join(format!("pwao-s4b-{}-{name}", std::process::id()));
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
            "<UPF version=\"2.0.1\"><PP_INFO>SYNTHETIC S4b CLI checkpoint UPF.</PP_INFO>",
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

const INPUT_TOML: &str = "\
[system]
name = \"pwao-s4b-checkpoint\"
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
standard_threshold_ha = 1e-9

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
fn cli_mixed_basis_v2_checkpoint_and_restart_match_direct_bit_for_bit() {
    let d = dir("cli-exact");
    fs::write(d.join("synthetic.upf"), synthetic_nc_nlcc_upf()).unwrap();
    fs::write(d.join("input.toml"), INPUT_TOML).unwrap();

    // 1. Direct result export.
    let direct = baandi(
        &d,
        &[
            "checkpoint",
            "input.toml",
            "direct.ckpt",
            "--kind",
            "result",
        ],
    );
    assert!(
        direct.status.success(),
        "direct checkpoint failed:\n{}\n{}",
        String::from_utf8_lossy(&direct.stdout),
        String::from_utf8_lossy(&direct.stderr)
    );

    // 2. Exact continuation at iteration 3 -> restart to convergence.
    let mid = baandi(
        &d,
        &[
            "checkpoint",
            "input.toml",
            "mid.ckpt",
            "--kind",
            "exact",
            "--iteration",
            "3",
        ],
    );
    assert!(
        mid.status.success(),
        "mid checkpoint failed:\n{}\n{}",
        String::from_utf8_lossy(&mid.stdout),
        String::from_utf8_lossy(&mid.stderr)
    );
    let resumed = baandi(&d, &["restart", "input.toml", "mid.ckpt", "resumed.ckpt"]);
    assert!(
        resumed.status.success(),
        "restart failed:\n{}\n{}",
        String::from_utf8_lossy(&resumed.stdout),
        String::from_utf8_lossy(&resumed.stderr)
    );

    // Inspect both final v2 checkpoints and verify bit-exact equality.
    let direct_file = dft_cli::checkpoint_io::read_reference(&d.join("direct.ckpt")).unwrap();
    let resumed_file = dft_cli::checkpoint_io::read_reference(&d.join("resumed.ckpt")).unwrap();
    let rd = direct_file.result.as_ref().expect("direct result");
    let rr = resumed_file.result.as_ref().expect("resumed result");
    assert!(rd.converged, "direct did not converge");
    assert!(rr.converged, "resumed did not converge");
    assert_eq!(rd.energy_ha_bits, rr.energy_ha_bits);
    assert_eq!(rd.density_sha256, rr.density_sha256);
    assert_eq!(rd.orbitals_sha256, rr.orbitals_sha256);
    assert_eq!(rd.iterations, rr.iterations);

    // 3. Strict oracle v1 checkpoint still rejects [mixed_basis].
    let strict = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .current_dir(&d)
        .env("BAANDI_BINARY_HASH_CACHE", "off")
        .env("BAANDI_REFERENCE_STRICT", "on")
        .args([
            "checkpoint",
            "input.toml",
            "strict.ckpt",
            "--kind",
            "result",
        ])
        .output()
        .unwrap();
    assert!(!strict.status.success());
    let err = String::from_utf8_lossy(&strict.stderr);
    assert!(err.contains("mixed_basis"), "{err}");

    fs::remove_dir_all(d).unwrap();
}
