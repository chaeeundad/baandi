//! USPP-S2a CLI boundary: `[basis] ecutrho_ry` and `[basis] smooth_fft_grid`
//! (ADR 0067 owner decision 1). One key, same meaning for NC/USPP/PAW: absent
//! means 4 * ecutwfc_ry (single grid, unchanged); below 4x is a named error;
//! a dual grid prepares the dense grid for the field layer and fails closed
//! where S2a does not support it; `validate` reports
//! PF_ECUTRHO_BELOW_AUGMENTED for USPP/PAW species below 8 * ecutwfc_ry.
//! Synthetic header-only UPF files written at run time (never real data).
use dft_cli::config::Config;
use std::path::{Path, PathBuf};
use std::process::Command;

const EXAMPLE: &str = include_str!("../../../examples/si_lda.toml");

fn with_basis(extra: &str) -> String {
    EXAMPLE.replace("ecutwfc_ry = 30.0", &format!("ecutwfc_ry = 30.0\n{extra}"))
}

#[test]
fn ecutrho_key_contract() {
    let absent = Config::parse(EXAMPLE).unwrap();
    assert!(!absent.dual_density_grid());
    let four = Config::parse(&with_basis("ecutrho_ry = 120.0")).unwrap();
    assert!(!four.dual_density_grid(), "4x is the single grid");
    let a = absent.prepare().unwrap();
    let b = four.prepare().unwrap();
    assert_eq!(a.grid.dims(), b.grid.dims());
    assert!(a.dual.is_none() && b.dual.is_none());
    let low = Config::parse(&with_basis("ecutrho_ry = 119.0")).unwrap_err();
    assert!(
        low.to_string()
            .contains("basis.ecutrho_ry must be >= 4 * basis.ecutwfc_ry"),
        "{low}"
    );
    let dual = Config::parse(&with_basis("ecutrho_ry = 240.0")).unwrap();
    assert!(dual.dual_density_grid());
    let p = dual.prepare().unwrap();
    let d = p.dual.expect("dual descriptor");
    assert_eq!(d.dense_dims, p.grid.dims(), "field layer is the dense grid");
    assert_eq!(
        d.smooth_dims,
        a.grid.dims(),
        "smooth grid is the legacy 4x grid"
    );
    assert!((0..3).all(|i| d.smooth_dims[i] < d.dense_dims[i]));
    // An explicit smooth grid activates the dual grid even at 4x; above the
    // dense grid it is rejected.
    let smooth = Config::parse(&with_basis(&format!(
        "smooth_fft_grid = {:?}",
        a.grid.dims()
    )))
    .unwrap();
    assert!(smooth.dual_density_grid());
    let big = Config::parse(&with_basis(
        "ecutrho_ry = 240.0\nsmooth_fft_grid = [90, 90, 90]",
    ))
    .unwrap()
    .prepare()
    .map(|_| ())
    .expect_err("smooth grid above dense grid");
    assert!(big.to_string().contains("smooth"), "{big}");
}

#[test]
fn dual_grid_fails_closed_where_unsupported() {
    for (extra, needle) in [
        ("[symmetry]\nmode = \"auto\"\n", "symmetry.mode"),
        ("[output]\nforces = true\n", "forces and stress"),
        ("[dos]\n", "dos"),
    ] {
        let text = format!("{}\n{extra}", with_basis("ecutrho_ry = 240.0"));
        let message = match Config::parse(&text) {
            Err(e) => e.to_string(),
            Ok(c) => c
                .validate()
                .err()
                .map(|e| e.to_string())
                .unwrap_or_default(),
        };
        assert!(
            message.contains(needle) || message.contains("dual density grid"),
            "{extra}: {message}"
        );
    }
}

fn dir(name: &str) -> PathBuf {
    let base = std::env::var_os("BAANDI_TEST_TMP")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let d = base.join(format!("uspp-cli-s2a-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Header-only synthetic USPP file: enough for the class reader, rejected by
/// the NC reader (so validate also reports the S2 blocker).
const USPP_HEADER: &str = r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC CLI TEST ONLY</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="Si"
 pseudo_type="US" relativistic="scalar" is_ultrasoft="T" is_paw="F" is_coulomb="F"
 has_so="F" has_wfc="F" has_gipaw="F" paw_as_gipaw="F" core_correction="F" functional="SLA PZ"
 z_valence="4" total_psenergy="0" wfc_cutoff="30" rho_cutoff="240" l_max="1" l_max_rho="2"
 l_local="-1" mesh_size="2" number_of_wfc="0" number_of_proj="0"/>
<PP_NONLOCAL><PP_AUGMENTATION q_with_l="T" nqf="0" nqlc="3"></PP_AUGMENTATION></PP_NONLOCAL></UPF>"#;

fn validate(d: &Path, extra: &str) -> serde_json::Value {
    let input = with_basis(extra).replace("/absolute/path/to/Si.UPF", "synthetic.upf");
    std::fs::write(d.join("input.toml"), input).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
        .current_dir(d)
        .args(["validate", "input.toml", "--json"])
        .output()
        .unwrap();
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!(
            "{e}: {}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        )
    })
}

#[test]
fn validate_reports_augmented_density_cutoff_finding() {
    let d = dir("finding");
    std::fs::write(d.join("synthetic.upf"), USPP_HEADER).unwrap();
    let codes = |r: &serde_json::Value| -> Vec<String> {
        r["findings"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f["code"].as_str().unwrap().to_owned())
            .collect()
    };
    for (extra, expect, ecutrho) in [
        ("", true, 120.0),
        ("ecutrho_ry = 180.0", true, 180.0),
        ("ecutrho_ry = 240.0", false, 240.0),
        ("ecutrho_ry = 360.0", false, 360.0),
    ] {
        let report = validate(&d, extra);
        assert_eq!(report["valid"], false, "USPP SCF stays blocked until S2c");
        let c = codes(&report);
        assert_eq!(
            c.iter().any(|x| x == "PF_ECUTRHO_BELOW_AUGMENTED"),
            expect,
            "{extra}: {report:#}"
        );
        if expect {
            let f = report["findings"]
                .as_array()
                .unwrap()
                .iter()
                .find(|f| f["code"] == "PF_ECUTRHO_BELOW_AUGMENTED")
                .unwrap();
            assert_eq!(f["severity"], "warning");
            assert_eq!(f["key_path"], "basis.ecutrho_ry");
            assert_eq!(f["evidence"]["class"], "USPP");
            assert_eq!(f["evidence"]["ecutrho_ry"], ecutrho);
            assert_eq!(f["evidence"]["minimum_ry"], 240.0);
        }
    }
    std::fs::remove_dir_all(d).unwrap();
}
