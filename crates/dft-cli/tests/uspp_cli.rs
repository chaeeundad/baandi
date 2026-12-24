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
    // USPP-S4b: stress and relaxation on a dual grid are released for USPP/PAW;
    // the norm-conserving-only rejection needs the species classes and is
    // checked at preflight (`nc_and_uspp_dual_grid_forces_run_end_to_end_and_nc_dual_grid_stress_stays_rejected`).
    for (extra, needle) in [
        ("[symmetry]\nmode = \"auto\"\n", "symmetry.mode"),
        ("[rpa]\n", "rpa"),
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

// ---------------------------------------------------------------------------
// USPP-S2c: ultrasoft SCF through the CLI (S2 scope) on a synthetic dataset
// written at run time (SYNTHETIC; never real data, never committed as a file).

fn array(v: &[f64]) -> String {
    v.iter()
        .map(|v| format!("{v:.17e}"))
        .collect::<Vec<_>>()
        .join(" ")
}
/// Synthetic "Si"-labelled dataset (Gaussian ion z = 4, projectors l = 0, 0,
/// 1, s/p orbitals, Gaussian atomic charge); ultrasoft with smooth Q^L(r)
/// when `ultrasoft`, otherwise the same data as NC.
fn synthetic_upf(ultrasoft: bool) -> String {
    use std::f64::consts::PI;
    let (z, rc, points) = (4.0_f64, 1.6_f64, 401usize);
    let (end, r0) = (12.0_f64, 0.02_f64);
    let dx = (1.0 + end / r0).ln() / (points - 1) as f64;
    let r: Vec<f64> = (0..points).map(|i| r0 * (i as f64 * dx).exp_m1()).collect();
    let rab: Vec<f64> = r.iter().map(|r| dx * (r + r0)).collect();
    let local: Vec<f64> = r
        .iter()
        .map(|&r| {
            if r == 0. {
                -4. * z / (rc * PI.sqrt())
            } else {
                -2. * z * dft_physics::data::erf(r / rc) / r
            }
        })
        .collect();
    let ls = [0usize, 0, 1];
    let mut betas = String::new();
    for (i, &l) in ls.iter().enumerate() {
        let v: Vec<f64> = r
            .iter()
            .map(|r| r.powi(l as i32 + 1) * (-r * r / (i + 1) as f64).exp())
            .collect();
        betas.push_str(&format!(
            "<PP_BETA.{k} index=\"{k}\" angular_momentum=\"{l}\" cutoff_radius=\"12\" cutoff_radius_index=\"{points}\">{}</PP_BETA.{k}>",
            array(&v),
            k = i + 1
        ));
    }
    let mut aug = String::new();
    if ultrasoft {
        let w = 1.2_f64;
        let amp = |i: usize, j: usize| 0.25 + 0.05 * i as f64 + 0.04 * j as f64;
        let mut q = vec![0.; 9];
        let mut body = String::new();
        for i in 0..3 {
            for j in i..3 {
                if ls[i] == ls[j] {
                    let v = amp(i, j) * PI.sqrt() * w.powi(3) / 4.;
                    q[i * 3 + j] = v;
                    q[j * 3 + i] = v;
                }
                for l in (ls[i].abs_diff(ls[j])..=ls[i] + ls[j]).step_by(2) {
                    let v: Vec<f64> = r
                        .iter()
                        .map(|&r| {
                            amp(i, j)
                                * (1. + 0.2 * l as f64)
                                * r.powi(l as i32 + 2)
                                * (-r * r / (w * w)).exp()
                        })
                        .collect();
                    body.push_str(&format!(
                        "<PP_QIJL.{a}.{b}.{l} first_index=\"{a}\" second_index=\"{b}\" angular_momentum=\"{l}\">{}</PP_QIJL.{a}.{b}.{l}>",
                        array(&v),
                        a = i + 1,
                        b = j + 1
                    ));
                }
            }
        }
        aug = format!(
            "<PP_AUGMENTATION q_with_l=\"T\" nqf=\"0\" nqlc=\"3\"><PP_Q>{}</PP_Q>{body}</PP_AUGMENTATION>",
            array(&q)
        );
    }
    let (kind, us) = if ultrasoft { ("US", "T") } else { ("NC", "F") };
    let chi = |l: i32, a: f64| {
        array(
            &r.iter()
                .map(|r| r.powi(l + 1) * (-a * r * r).exp())
                .collect::<Vec<_>>(),
        )
    };
    let alpha = 1. / (rc * rc);
    let rho: Vec<f64> = r
        .iter()
        .map(|r| z * 4. * PI * r * r * (alpha / PI).powf(1.5) * (-alpha * r * r).exp())
        .collect();
    format!(
        r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC CLI TEST ONLY, not a real pseudopotential.</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="Si" pseudo_type="{kind}" relativistic="scalar" is_ultrasoft="{us}" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PZ" z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="1" l_max_rho="2" l_local="-1" mesh_size="{points}" number_of_wfc="2" number_of_proj="3" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH><PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL>{betas}<PP_DIJ>2 0.4 0 0.4 4 0 0 0 6</PP_DIJ>{aug}</PP_NONLOCAL><PP_PSWFC><PP_CHI.1 l="0" label="s" occupation="2">{}</PP_CHI.1><PP_CHI.2 l="1" label="p" occupation="2">{}</PP_CHI.2></PP_PSWFC><PP_RHOATOM>{}</PP_RHOATOM></UPF>"#,
        array(&r),
        array(&rab),
        array(&local),
        chi(0, 0.6),
        chi(1, 0.5),
        array(&rho),
    )
}
const SKEWED: &str = "[system]\nname='synthetic'\nlattice_unit='bohr'\nlattice_vectors=[[6.5,0.0,0.0],[0.4,6.8,0.0],[0.0,0.3,7.1]]\n[[system.atoms]]\nspecies='Si'\nfractional=[0.13,0.21,0.32]\n[[system.atoms]]\nspecies='Si'\nfractional=[0.61,0.55,0.71]\n[pseudopotentials]\nSi='synthetic.upf'\n[basis]\necutwfc_ry=3.0\necutrho_ry=24.0\nkpoints=[[0.0,0.0,0.0,0.25],[0.25,-0.125,0.0,0.75]]\n[xc]\nfunctional='lda-pz'\n[scf]\nnbands=6\n";

fn cli(d: &Path, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_dft-cli"))
        .current_dir(d)
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn uspp_scf_runs_end_to_end_and_reports_the_uspp_record() {
    for ultrasoft in [true, false] {
        let d = dir(if ultrasoft { "run-us" } else { "run-nc" });
        std::fs::write(d.join("synthetic.upf"), synthetic_upf(ultrasoft)).unwrap();
        std::fs::write(d.join("input.toml"), SKEWED).unwrap();
        let out = cli(&d, &["run", "input.toml"]);
        assert!(
            out.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let text = std::fs::read_to_string(d.join("results").join("results.json")).unwrap();
        let r: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(r["convergence"]["converged"], true, "{r:#}");
        let u = &r["uspp"];
        if ultrasoft {
            println!("S2c CLI uspp record: {u:#}");
            assert_eq!(u["ecutrho_ry"], 24.0);
            assert!(u["min_overlap_eigenvalue"].as_f64().unwrap() > 1e-8);
            assert!(u["max_s_orthonormality_defect"].as_f64().unwrap() <= 1e-12);
            assert!(u["augmentation_charge_e"].as_f64().unwrap() > 1e-3);
            assert_eq!(u["kept_hx"], "disabled: uspp_paw");
            assert_eq!(u["smooth_grid"], r["dual_density_grid"]["smooth_fft_grid"]);
            assert_eq!(u["dense_grid"], r["dual_density_grid"]["dense_fft_grid"]);
        } else {
            assert!(u.is_null(), "NC results carry no uspp key");
        }
        std::fs::remove_dir_all(d).unwrap();
    }
}

#[test]
fn uspp_outside_the_s2_scope_fails_closed_by_name() {
    let d = dir("scope");
    std::fs::write(d.join("synthetic.upf"), synthetic_upf(true)).unwrap();
    for (extra, needle) in [
        // Spec section 11: symmetry is released for unpolarized fixed
        // occupations on a single grid; Fermi-Dirac stays rejected by name.
        (
            "[symmetry]\nmode='auto'\n[occupations]\nmode='fermi_dirac'\nsmearing_ha=0.01\n",
            "symmetry.mode",
        ),
        // USPP-S4a/S4b: forces and stress are available.
        ("[rpa]\n", "rpa"),
    ] {
        // Single grid (ecutrho absent): the USPP scope check itself answers
        // (with a dual grid the S2a dual-grid checks answer first).
        let single = SKEWED.replace("ecutrho_ry=24.0\n", "").replace(
            "kpoints=[[0.0,0.0,0.0,0.25],[0.25,-0.125,0.0,0.75]]",
            "kpoints=[[0.0,0.0,0.0]]",
        );
        std::fs::write(d.join("input.toml"), format!("{single}{extra}")).unwrap();
        let out = cli(&d, &["validate", "input.toml"]);
        let all = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        println!(
            "S2c CLI rejection [{extra:?}]: {}",
            all.lines().find(|l| l.contains(needle)).unwrap_or("")
        );
        assert!(
            !out.status.success() || all.contains("\"valid\": false"),
            "{extra}: {all}"
        );
        assert!(all.contains(needle), "{extra}: {all}");
    }
    std::fs::remove_dir_all(d).unwrap();
}

/// ADR 0046 amendment (2026-12-02): `[xc] negative_density` reaches the XC
/// path through the run configuration; `screen` (explicit) gives the default
/// run's bits; `abs` is recorded and changes the energy when the density has
/// negative points; unsupported combinations are rejected by name.
#[test]
fn negative_density_option_reaches_the_xc_path() {
    let d = dir("negative-density");
    std::fs::write(d.join("synthetic.upf"), synthetic_upf(true)).unwrap();
    // The compact skewed dual-grid cell with PBE. The option's physics (the
    // |n| branch at negative points) is checked against an independent sum in
    // dft-physics tests/all/xc_negative_density.rs; this test checks only the
    // input plumbing, so it must not depend on whether the band-limited
    // density of a synthetic case happens to ring negative within the
    // screened-charge budget (that window differs between BLAS builds: a
    // vacuum cell passed on OpenBLAS and failed the budget on MKL, dev08
    // 2026-12-02).
    let pbe = SKEWED.replace(
        "functional='lda-pz'",
        "functional='pbe'\nallow_functional_override=true",
    );
    let run = |name: &str, extra: &str| -> serde_json::Value {
        let input = pbe.replace(
            "allow_functional_override=true",
            &format!("allow_functional_override=true\n{extra}"),
        );
        std::fs::write(d.join(format!("{name}.toml")), input).unwrap();
        let out = cli(&d, &["run", &format!("{name}.toml"), "--output-dir", name]);
        assert!(
            out.status.success(),
            "{name}: {}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let text = std::fs::read_to_string(d.join(name).join("results.json")).unwrap();
        serde_json::from_str(&text).unwrap()
    };
    let total = |r: &serde_json::Value| r["energies"]["total"]["ha"].as_f64().unwrap();
    let default = run("default", "");
    let screen = run("screen", "negative_density='screen'");
    let abs = run("abs", "negative_density='abs'");
    assert_eq!(total(&default).to_bits(), total(&screen).to_bits());
    assert!(default["negative_density"].is_null() && screen["negative_density"].is_null());
    assert_eq!(abs["negative_density"], "abs");
    let switch = &abs["scf"]["switches"]["BAANDI_XC_NEGATIVE"];
    assert_eq!(switch["value"], "abs", "{switch:#}");
    assert_eq!(switch["source"], "input", "{switch:#}");
    let negative = default["xc_screening"]["records"]
        .as_array()
        .map(|records| {
            records
                .iter()
                .any(|r| r["minimum_density_bohr_minus3"].as_f64().unwrap_or(0.0) < -1e-10)
        })
        .unwrap_or(false);
    println!(
        "negative points in the default run: {negative}; E(abs) - E(screen) = {:e} Ha",
        total(&abs) - total(&default)
    );
    if !negative {
        // Without negative points the two rules are the same computation.
        assert_eq!(total(&abs).to_bits(), total(&default).to_bits());
    }
    for (extra, functional) in [
        ("negative_density='abs'", "lda-pz"),
        ("negative_density='bad'", "pbe"),
    ] {
        let input = SKEWED.replace(
            "functional='lda-pz'",
            &format!("functional='{functional}'\nallow_functional_override=true\n{extra}"),
        );
        std::fs::write(d.join("bad.toml"), input).unwrap();
        let out = cli(&d, &["run", "bad.toml", "--output-dir", "bad"]);
        assert!(!out.status.success());
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(text.contains("xc.negative_density"), "{text}");
    }
    std::fs::remove_dir_all(d).unwrap();
}

/// The `abs` scope (unpolarized PBE, energy only) is checked on the EFFECTIVE
/// `XC_NEGATIVE` value, whichever layer sets it: `[xc] negative_density`,
/// `[performance] xc_negative` or the environment `BAANDI_XC_NEGATIVE`. The
/// environment layer is exercised through an injected lookup (no process
/// variable is set, so no other test can race it); the CLI subprocess test
/// below covers the real variable.
#[test]
fn negative_density_scope_holds_for_every_entry_point() {
    let input = |functional: &str, xc_extra: &str, tail: &str| -> String {
        let mut text = EXAMPLE.replace(
            "functional = \"lda-pz\"",
            &format!("functional = \"{functional}\"\n{xc_extra}"),
        );
        text.push('\n');
        text.push_str(tail);
        text
    };
    let env_abs = |name: &str| (name == "BAANDI_XC_NEGATIVE").then(|| "abs".into());
    let no_env = |_: &str| None;
    // (functional, extra tables, name of the unsupported feature)
    let cases = [
        ("lda-pz", "", "functional lda-pz"),
        ("lda-pw", "", "functional lda-pw"),
        (
            "pbe",
            "[spin]\nmode = 'collinear'\nn_up = 4\nn_down = 4\n",
            "collinear spin",
        ),
        ("pbe", "[output]\nforces = true\n", "forces"),
        ("pbe", "[output]\nstress = true\n", "stress"),
        (
            "pbe",
            "[relax]\nmax_steps = 2\nforce_tol_ha_bohr = 1e-3\n",
            "relaxation",
        ),
        ("pbe", "[md]\n", "[md]"),
    ];
    for (functional, tail, what) in cases {
        // Control: without abs the input is valid.
        let plain = Config::parse(&input(functional, "", tail))
            .unwrap_or_else(|e| panic!("control {what}: {e}"));
        let expect = |r: Result<(), String>, layer: &str| {
            let e = r.expect_err(&format!("{layer} abs with {what} must be rejected"));
            assert!(
                e.contains("xc.negative_density=abs") && e.contains(what),
                "{layer} / {what}: {e}"
            );
        };
        expect(
            Config::parse(&input(functional, "negative_density = \"abs\"", tail))
                .map(|_| ())
                .map_err(|e| e.to_string()),
            "[xc]",
        );
        expect(
            Config::parse(&input(
                functional,
                "",
                &format!("{tail}[performance]\nxc_negative = \"abs\"\n"),
            ))
            .map(|_| ())
            .map_err(|e| e.to_string()),
            "[performance]",
        );
        expect(
            plain
                .check_negative_density(env_abs)
                .map_err(|e| e.to_string()),
            "environment",
        );
        // The effective value decides: screen in every layer, or an invalid
        // environment value (falls back to the default), passes.
        plain.check_negative_density(no_env).unwrap();
        plain
            .check_negative_density(|n: &str| (n == "BAANDI_XC_NEGATIVE").then(|| "bogus".into()))
            .unwrap();
        plain
            .check_negative_density(|n: &str| (n == "BAANDI_XC_NEGATIVE").then(|| "screen".into()))
            .unwrap();
    }
    // The supported control: unpolarized PBE, energy only, from every layer.
    let xc = Config::parse(&input("pbe", "negative_density = \"abs\"", "")).unwrap();
    xc.check_negative_density(no_env).unwrap();
    let performance =
        Config::parse(&input("pbe", "", "[performance]\nxc_negative = \"abs\"\n")).unwrap();
    performance.check_negative_density(no_env).unwrap();
    let plain = Config::parse(&input("pbe", "", "")).unwrap();
    plain.check_negative_density(env_abs).unwrap();
    // An explicit unpolarized [spin] table is the same scope.
    Config::parse(&input(
        "pbe",
        "negative_density = \"abs\"",
        "[spin]\nmode = 'unpolarized'\n",
    ))
    .unwrap();
    // The environment overrides an input screen, so the scope check follows
    // it; an LDA input that says screen is still rejected under env abs.
    let screen_lda = Config::parse(&input("lda-pz", "negative_density = \"screen\"", "")).unwrap();
    assert!(screen_lda.check_negative_density(env_abs).is_err());
    // Setting both input layers stays an error.
    let both = Config::parse(&input(
        "pbe",
        "negative_density = \"abs\"",
        "[performance]\nxc_negative = \"abs\"\n",
    ))
    .unwrap_err();
    assert!(both.to_string().contains("not both"), "{both}");
    // Default: screen.
    assert_eq!(
        dft_cli::run_config::effective_xc_negative(&plain, no_env).unwrap(),
        "screen"
    );
}

/// The real environment variable: `BAANDI_XC_NEGATIVE=abs` on an LDA input
/// stops the run before any SCF work, with the scope message. The variable is
/// set on the child process only.
#[test]
fn negative_density_environment_layer_is_checked_by_the_cli() {
    let d = dir("negative-density-env");
    std::fs::write(d.join("synthetic.upf"), synthetic_upf(true)).unwrap();
    std::fs::write(d.join("lda.toml"), SKEWED).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
        .current_dir(&d)
        .env("BAANDI_XC_NEGATIVE", "abs")
        .args(["run", "lda.toml", "--output-dir", "lda"])
        .output()
        .unwrap();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(!out.status.success(), "{text}");
    assert!(
        text.contains("xc.negative_density=abs") && text.contains("functional lda-pz"),
        "{text}"
    );
    assert!(!d.join("lda").join("results.json").exists());
    std::fs::remove_dir_all(d).unwrap();
}

#[test]
fn nc_and_uspp_dual_grid_forces_run_end_to_end_and_nc_dual_grid_stress_stays_rejected() {
    // 1. NC dual-grid run with output.forces = true succeeds and writes verified forces.
    let d_nc = dir("dual-nc-forces");
    std::fs::write(d_nc.join("synthetic.upf"), synthetic_upf(false)).unwrap();
    std::fs::write(
        d_nc.join("input.toml"),
        format!("{SKEWED}[output]\nforces = true\n"),
    )
    .unwrap();
    let out = cli(&d_nc, &["run", "input.toml"]);
    assert!(
        out.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let text = std::fs::read_to_string(d_nc.join("results").join("results.json")).unwrap();
    let r: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(r["convergence"]["converged"], true, "{r:#}");
    assert_eq!(r["forces"]["status"], "available", "{r:#}");
    let vals = r["forces"]["values"].as_array().unwrap();
    assert_eq!(vals.len(), 2);
    let net_max = r["forces"]["net_force"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap().abs())
        .fold(0.0_f64, f64::max);
    assert!(net_max < 1e-4, "unexpected net force: {net_max:e}");
    std::fs::remove_dir_all(d_nc).unwrap();

    // 2. USPP-S4a: USPP dual-grid with output.forces = true runs end to end;
    // the additive augmentation term is reported and enters the total.
    let d_us = dir("dual-us-forces");
    std::fs::write(d_us.join("synthetic.upf"), synthetic_upf(true)).unwrap();
    std::fs::write(
        d_us.join("input.toml"),
        format!("{SKEWED}[output]\nforces = true\n"),
    )
    .unwrap();
    let out_us = cli(&d_us, &["run", "input.toml"]);
    assert!(
        out_us.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&out_us.stdout),
        String::from_utf8_lossy(&out_us.stderr)
    );
    let text = std::fs::read_to_string(d_us.join("results").join("results.json")).unwrap();
    let r: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(r["forces"]["status"], "available", "{r:#}");
    let f = &r["forces"];
    let term = |name: &str, i: usize, a: usize| f["per_term"][name][i][a].as_f64().unwrap();
    for i in 0..2 {
        for a in 0..3 {
            let sum: f64 = ["ewald", "local", "nonlocal", "core", "augmentation"]
                .iter()
                .map(|n| term(n, i, a))
                .sum();
            let v = f["values"][i][a].as_f64().unwrap();
            assert!((sum - v).abs() <= 1e-12 * (1. + v.abs()), "{f:#}");
        }
    }
    assert!(
        f["per_term"]["augmentation"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|v| v.as_array().unwrap())
            .any(|x| x.as_f64().unwrap().abs() > 1e-8),
        "{f:#}"
    );
    let ids: Vec<_> = f["derivative_ledger"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["term_id"].as_str().unwrap().to_string())
        .collect();
    assert!(
        ids.iter().any(|t| t == "uspp_overlap") && ids.iter().any(|t| t == "uspp_augmentation")
    );
    let net_max = f["net_force"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap().abs())
        .fold(0.0_f64, f64::max);
    println!(
        "S4a CLI USPP dual-grid forces: {} net max {net_max:.3e}",
        f["values"]
    );
    std::fs::remove_dir_all(d_us).unwrap();

    // 3. USPP-S4b: a norm-conserving dual-grid stress stays rejected (the
    // USPP/PAW stress is tested in tests/uspp_paw_derivatives_cli.rs).
    let d_st = dir("dual-nc-stress");
    std::fs::write(d_st.join("synthetic.upf"), synthetic_upf(false)).unwrap();
    std::fs::write(
        d_st.join("input.toml"),
        format!("{SKEWED}[output]\nforces = true\nstress = true\n"),
    )
    .unwrap();
    let out_st = cli(&d_st, &["validate", "input.toml"]);
    let all = format!(
        "{}{}",
        String::from_utf8_lossy(&out_st.stdout),
        String::from_utf8_lossy(&out_st.stderr)
    );
    assert!(
        !out_st.status.success() || all.contains("\"valid\": false"),
        "{all}"
    );
    assert!(
        all.contains("stress") && all.contains("norm-conserving"),
        "{all}"
    );
    std::fs::remove_dir_all(d_st).unwrap();
}

/// Spec `docs/roadmap/uspp-paw-symmetry-spec.md` section 11: with an
/// ultrasoft or PAW species, `symmetry.mode = "auto"` is accepted for an
/// unpolarized fixed-occupation single-grid input and rejected by name for
/// collinear spin, Fermi-Dirac occupations, a dual density grid, relaxation
/// and the Pulay cutoff scan (`Config::validate_uspp_scope`, the check every
/// command runs after reading an augmented file).
#[test]
fn augmented_symmetry_scope_is_named() {
    let auto = "[symmetry]\nmode = \"auto\"\n";
    let base = EXAMPLE.replace("kpoints = [[0.0, 0.0, 0.0]]", "kgrid = [2, 2, 2]\n");
    let parse = |extra: &str, basis: &str| {
        let text = format!(
            "{}\n{extra}",
            base.replace("ecutwfc_ry = 30.0", &format!("ecutwfc_ry = 30.0\n{basis}"))
        );
        Config::parse_unvalidated(&text).unwrap_or_else(|e| panic!("{extra}: {e}"))
    };
    // In scope: accepted (single grid, unpolarized, fixed occupations), also
    // with forces and stress, and with an explicit 4x density cutoff.
    for (extra, basis) in [
        (auto.to_string(), ""),
        (
            format!("{auto}[output]\nforces = true\nstress = true\n"),
            "",
        ),
        (auto.to_string(), "ecutrho_ry = 120.0"),
        (format!("{auto}[spin]\nmode = \"unpolarized\"\n"), ""),
    ] {
        parse(&extra, basis)
            .validate_uspp_scope()
            .unwrap_or_else(|e| panic!("{extra} {basis}: {e}"));
    }
    // Symmetry off: none of the combinations below is refused for symmetry.
    for (extra, basis, needle) in [
        ("[spin]\nmode = \"collinear\"\n", "", "collinear spin"),
        (
            "[occupations]\nmode = \"fermi_dirac\"\nsmearing_ha = 0.01\n",
            "",
            "Fermi-Dirac occupations",
        ),
        ("", "ecutrho_ry = 240.0", "a dual density grid"),
        ("", "smooth_fft_grid = [20, 20, 20]", "a dual density grid"),
        ("[relax]\nmax_steps = 2\n", "", "relaxation"),
        (
            "[output]\nstress = true\nstress_pulay_assessment = true\n",
            "",
            "Pulay cutoff scan",
        ),
    ] {
        let message = parse(&format!("{auto}{extra}"), basis)
            .validate_uspp_scope()
            .expect_err(needle)
            .to_string();
        println!("augmented symmetry scope [{needle}]: {message}");
        assert!(
            message.contains("symmetry.mode") && message.contains(needle),
            "{needle}: {message}"
        );
        if let Err(e) = parse(extra, basis).validate_uspp_scope() {
            assert!(!e.to_string().contains("symmetry.mode"), "{needle}: {e}");
        }
    }
}
