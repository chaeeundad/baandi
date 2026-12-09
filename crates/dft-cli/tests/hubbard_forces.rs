//! DFTU-2 public force admission and process-boundary numerical gate.
//! External NC data gate (slow): DFTU208_NC_DIR=/path/to/pinned/upfs
//! cargo test --release -p dft-cli --test hubbard_forces -- --ignored --nocapture
use dft_cli::config::Config;

const INPUT: &str = include_str!("../../../tests/reference/hubbard/cli-force-checkpoint/zno.toml");

#[test]
fn force_admission_keeps_stress_relax_and_other_routes_gated() {
    for kind in ["atomic", "ortho-atomic"] {
        let input = INPUT
            .replace(" = ", "=")
            .replace("projector=\"atomic\"", &format!("projector=\"{kind}\""));
        Config::parse(&input).expect("serial pure PW force configuration");
        for (suffix, key) in [
            ("\n[symmetry]\nmode='auto'\n", "symmetry"),
            ("\n[relax]\n", "relax"),
            ("\n[mixed_basis]\necutaug_ry=100.0\n", "mixed_basis"),
            ("\n[solvation]\n", "solvation"),
            (
                "\n[embedding]\nmm_charges=[{charge_e=0.1,fractional=[0.1,0.2,0.3]}]\n",
                "embedding",
            ),
        ] {
            let error = Config::parse(&format!("{input}{suffix}"))
                .unwrap_err()
                .to_string();
            assert!(error.contains(key), "{error}");
        }
        let finite = format!("{input}\n[occupations]\nmode='fermi_dirac'\nsmearing_ha=0.01\n");
        let error = Config::parse(&finite).unwrap_err().to_string();
        assert!(error.contains("finite-temperature CLI"), "{error}");
        Config::parse(&finite.replace("forces=true", "forces=false"))
            .expect("finite-temperature Hubbard energies remain available");
        let stress = input.replace("forces=true", "forces=true\nstress=true");
        assert!(
            Config::parse(&stress)
                .unwrap_err()
                .to_string()
                .contains("stress")
        );
        let unverified = input.replace("verify=\"fixed_point\"", "verify=\"off\"");
        assert!(Config::parse(&unverified).is_err());
    }
}

#[test]
#[ignore = "real NC UPFs; bounded reconverged CLI finite differences, no remote jobs"]
fn real_nc_zno_cli_force_central_differences() {
    let data = std::env::var("DFTU208_NC_DIR").expect("DFTU208_NC_DIR is required");
    let output =
        std::env::var("DFTU208_CLI_OUTPUT").expect("set a fresh DFTU208_CLI_OUTPUT directory");
    for (atom, active_only) in [(1, false), (0, true)] {
        let destination = format!("{output}-atom{atom}");
        let mut command = std::process::Command::new("python3");
        command.args([
            "tests/hubbard_force_fd.py",
            "--binary",
            env!("CARGO_BIN_EXE_baandi"),
            "--upfs",
            &data,
            "--output",
            &destination,
            "--atom",
            &atom.to_string(),
        ]);
        if active_only {
            command.arg("--active-only");
        }
        let status = command.status().unwrap();
        assert!(status.success(), "CLI force FD process failed: {status}");
    }
}

#[test]
fn qe_force_reader_keeps_total_and_hubbard_terms_separate() {
    let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../scripts/tests/test_qe_hubbard_forces.py");
    let status = std::process::Command::new("python3")
        .arg("-I")
        .arg(script)
        .status()
        .unwrap();
    assert!(status.success(), "independent QE force reader tests failed");
}
