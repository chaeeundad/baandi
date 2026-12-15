//! USPP-RELAX-WARM CLI boundary (ticket `tickets/USPP-PAW-RELAX-WARM.md`):
//! `baandi relax` with a TOML `[relax]` input on ultrasoft and PAW synthetic
//! datasets (SYNTHETIC "Si"-labelled data written at run time, never a real
//! pseudopotential; generators copied from `paw_cli.rs` and
//! `uspp_paw_derivatives_cli.rs`), warm start off (default: every step cold,
//! provenance `fresh`) and on (`relax.augmented_warm_start = true`: every
//! later step `warm_transfer`, no fallback), fixed and variable cell, and the
//! named rejections of the key. The relaxation runs take minutes in debug
//! and are `#[ignore]`d (ADR 0004); release command:
//! `cargo test --release -p dft-cli --test uspp_paw_relax_warm_cli -- --ignored --nocapture`.
use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::process::Command;

const LS: [usize; 3] = [0, 0, 1];
/// Partial-wave matching radius and compensation-function radius (Bohr).
const RA: f64 = 1.5;

fn array(v: &[f64]) -> String {
    v.iter()
        .map(|v| format!("{v:.17e}"))
        .collect::<Vec<_>>()
        .join(" ")
}
fn ps_wave(i: usize, r: f64) -> f64 {
    r.powi(LS[i] as i32 + 1) * (-r * r / 2.).exp() * (1. + 0.1 * i as f64)
}
fn ae_wave(i: usize, r: f64) -> f64 {
    let d = if r >= RA {
        0.
    } else {
        (0.04 + 0.01 * i as f64) * r.powi(LS[i] as i32 + 1) * (RA * RA - r * r).powi(3)
    };
    ps_wave(i, r) + d
}
/// Compensation shape `g_L(r) = r^(L+2) (RA^2 - r^2)^4` (C^3, compact).
fn shape(l: usize, r: f64) -> f64 {
    if r >= RA {
        0.
    } else {
        r.powi(l as i32 + 2) * (RA * RA - r * r).powi(4)
    }
}
/// Composite Simpson on [0, RA] of an analytic function (mesh independent).
fn simpson(f: impl Fn(f64) -> f64) -> f64 {
    let m = 20_000;
    let h = RA / m as f64;
    let mut s = f(0.) + f(RA);
    for k in 1..m {
        s += f(k as f64 * h) * if k % 2 == 1 { 4. } else { 2. };
    }
    s * h / 3.
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    /// Genuine PAW: multipole-matched compensation charges, distinct cores.
    Paw,
    /// The limit file read as ultrasoft (no PP_PAW / PP_FULL_WFC).
    UsLimit,
}

/// Synthetic dataset text. Gaussian ion of charge `z`, projectors l = 0, 0, 1
/// with `D^0 = [[2, 0.4, 0], [0.4, 4, 0], [0, 0, 6]] Ry + shift`, PS partial
/// waves `r^(l+1) exp(-r^2/2)`, AE = PS + a compact `(RA^2 - r^2)^3` term.
fn text(kind: Kind, z: f64, functional: &str, shift: Option<(usize, usize, f64)>) -> String {
    let (rmin, dx, rmax) = (2e-4_f64, 0.02_f64, 12.0_f64);
    let points = ((rmax / rmin).ln() / dx) as usize + 1;
    let r: Vec<f64> = (0..points).map(|i| rmin * (i as f64 * dx).exp()).collect();
    let rab: Vec<f64> = r.iter().map(|r| r * dx).collect();
    let iraug = r.iter().position(|&x| x >= RA).unwrap() + 1;
    let rc = 1.6;
    let local: Vec<f64> = r
        .iter()
        .map(|&r| -2. * z * dft_physics::data::erf(r / rc) / r)
        .collect();
    let np = LS.len();
    let mut betas = String::new();
    for (i, &l) in LS.iter().enumerate() {
        let v: Vec<f64> = r
            .iter()
            .map(|r| r.powi(l as i32 + 1) * (-r * r / (i + 1) as f64).exp())
            .collect();
        betas.push_str(&format!(
            "<PP_BETA.{k} index=\"{k}\" angular_momentum=\"{l}\" cutoff_radius=\"12\" cutoff_radius_index=\"{points}\" ultrasoft_cutoff_radius=\"{RA}\">{}</PP_BETA.{k}>",
            array(&v),
            k = i + 1
        ));
    }
    let mut dij = vec![0.; np * np];
    for (i, j, v) in [(0, 0, 2.), (0, 1, 0.4), (1, 1, 4.), (2, 2, 6.)] {
        dij[i * np + j] = v;
        dij[j * np + i] = v;
    }
    if let Some((i, j, h)) = shift {
        dij[i * np + j] += h;
        if i != j {
            dij[j * np + i] += h;
        }
    }
    // Multipoles m_ij^L = int r^L (AE AE - PS PS) dr and the shape norms.
    let moment = |i: usize, j: usize, l: usize| {
        simpson(|x| {
            x.powi(l as i32) * (ae_wave(i, x) * ae_wave(j, x) - ps_wave(i, x) * ps_wave(j, x))
        })
    };
    let mut q = vec![0.; np * np];
    let mut body = String::new();
    for i in 0..np {
        for j in i..np {
            if LS[i] == LS[j] {
                let v = moment(i, j, 0);
                q[i * np + j] = v;
                q[j * np + i] = v;
            }
            for l in (LS[i].abs_diff(LS[j])..=LS[i] + LS[j]).step_by(2) {
                let v: Vec<f64> = match kind {
                    Kind::Paw => {
                        let norm = simpson(|x| x.powi(l as i32) * shape(l, x));
                        let m = moment(i, j, l);
                        r.iter().map(|&x| m * shape(l, x) / norm).collect()
                    }
                    Kind::UsLimit => r
                        .iter()
                        .map(|&x| ae_wave(i, x) * ae_wave(j, x) - ps_wave(i, x) * ps_wave(j, x))
                        .collect(),
                };
                body.push_str(&format!(
                    "<PP_QIJL.{a}.{b}.{l} first_index=\"{a}\" second_index=\"{b}\" angular_momentum=\"{l}\">{}</PP_QIJL.{a}.{b}.{l}>",
                    array(&v),
                    a = i + 1,
                    b = j + 1
                ));
            }
        }
    }
    let paw = kind != Kind::UsLimit;
    let aug_attrs = if paw {
        format!(
            "q_with_l=\"T\" nqf=\"0\" nqlc=\"3\" shape=\"PSQ\" cutoff_r=\"{RA}\" cutoff_r_index=\"{iraug}\" l_max_aug=\"2\""
        )
    } else {
        "q_with_l=\"T\" nqf=\"0\" nqlc=\"3\"".to_string()
    };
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
    // Cores: AE 2 electrons in a tight Gaussian; PS a smooth partial core.
    let ae_core: Vec<f64> = r
        .iter()
        .map(|&x| 2. * (0.6 / PI).powf(1.5) * (-0.6 * x * x).exp())
        .collect();
    let ps_core: Vec<f64> = match kind {
        Kind::Paw => r.iter().map(|&x| 0.05 * (-x * x / 0.8).exp()).collect(),
        _ => ae_core.clone(),
    };
    let (pseudo_type, is_paw) = if paw { ("PAW", "T") } else { ("US", "F") };
    let mut paw_sections = String::new();
    if paw {
        let mut full = String::new();
        for (i, &l) in LS.iter().enumerate() {
            let ae: Vec<f64> = r.iter().map(|&x| ae_wave(i, x)).collect();
            let ps: Vec<f64> = r.iter().map(|&x| ps_wave(i, x)).collect();
            full.push_str(&format!(
                "<PP_AEWFC.{k} index=\"{k}\" label=\"W{k}\" l=\"{l}\">{}</PP_AEWFC.{k}><PP_PSWFC.{k} index=\"{k}\" label=\"W{k}\" l=\"{l}\">{}</PP_PSWFC.{k}>",
                array(&ae),
                array(&ps),
                k = i + 1
            ));
        }
        paw_sections = format!(
            "<PP_FULL_WFC number_of_wfc=\"{np}\">{full}</PP_FULL_WFC><PP_PAW paw_data_format=\"2\" core_energy=\"-3.5\"><PP_OCCUPATIONS size=\"{np}\">2 0 2</PP_OCCUPATIONS><PP_AE_NLCC>{}</PP_AE_NLCC></PP_PAW>",
            array(&ae_core)
        );
    }
    format!(
        r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC test data, no real element.</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="Si" pseudo_type="{pseudo_type}" relativistic="scalar" is_ultrasoft="T" is_paw="{is_paw}" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="T" functional="{functional}" z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="1" l_max_rho="2" l_local="-1" mesh_size="{points}" number_of_wfc="2" number_of_proj="{np}" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="{xmin}" rmax="{rmax}" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH><PP_NLCC>{}</PP_NLCC><PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL>{betas}<PP_DIJ>{}</PP_DIJ><PP_AUGMENTATION {aug_attrs}><PP_Q>{}</PP_Q>{body}</PP_AUGMENTATION></PP_NONLOCAL><PP_PSWFC><PP_CHI.1 l="0" label="s" occupation="2">{}</PP_CHI.1><PP_CHI.2 l="1" label="p" occupation="2">{}</PP_CHI.2></PP_PSWFC>{paw_sections}<PP_RHOATOM>{}</PP_RHOATOM></UPF>"#,
        array(&r),
        array(&rab),
        array(&ps_core),
        array(&local),
        array(&dij),
        array(&q),
        chi(0, 0.6),
        chi(1, 0.5),
        array(&rho),
        xmin = rmin.ln(),
    )
}

/// (copy) Synthetic "Si"-labelled dataset (Gaussian ion z = 4, projectors l = 0, 0,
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

fn dir(name: &str) -> PathBuf {
    let base = std::env::var_os("BAANDI_TEST_TMP")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let d = base.join(format!("relax-warm-cli-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}
fn cli(d: &Path, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_dft-cli"))
        .current_dir(d)
        .args(args)
        .output()
        .unwrap()
}
const SKEWED: &str = "[system]\nname='synthetic'\nlattice_unit='bohr'\nlattice_vectors=[[6.5,0.0,0.0],[0.4,6.8,0.0],[0.0,0.3,7.1]]\n[[system.atoms]]\nspecies='Si'\nfractional=[0.13,0.21,0.32]\n[[system.atoms]]\nspecies='Si'\nfractional=[0.61,0.55,0.71]\n[pseudopotentials]\nSi='synthetic.upf'\n[basis]\necutwfc_ry=3.0\necutrho_ry=24.0\nkpoints=[[0.0,0.0,0.0,0.25],[0.25,-0.125,0.0,0.75]]\n[xc]\nfunctional='lda-pz'\n[scf]\nnbands=6\n";

/// `baandi relax` (task from the input) in a fresh directory; returns the
/// results.json value (a 3-step smoke run ends at `max_steps reached`).
fn relax(name: &str, upf: &str, relax: &str) -> serde_json::Value {
    let d = dir(name);
    std::fs::write(d.join("synthetic.upf"), upf).unwrap();
    std::fs::write(d.join("input.toml"), format!("{SKEWED}{relax}")).unwrap();
    let out = cli(&d, &["relax", "input.toml", "--output-dir", "out"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() || stderr.contains("max_steps reached"),
        "{}\n{stderr}",
        String::from_utf8_lossy(&out.stdout)
    );
    let text = std::fs::read_to_string(d.join("out").join("results.json")).unwrap();
    let r: serde_json::Value = serde_json::from_str(&text).unwrap();
    std::fs::remove_dir_all(d).unwrap();
    r
}

fn frames(r: &serde_json::Value) -> Vec<serde_json::Value> {
    r["relaxation"]["frames"]
        .as_array()
        .or_else(|| r["relaxation"]["trajectory"].as_array())
        .cloned()
        .unwrap_or_default()
}

/// Off and on along the same input: off is every step cold; on is every
/// later step warm without fallback; the first (cold) step is the same in
/// both, and the arms agree along the path.
fn warm_on_off(label: &str, kind: Kind, mode: &str) {
    let upf = text(kind, 4., "SLA PZ", None);
    let base = format!("[relax]\nmode = \"{mode}\"\nmax_steps = 3\nforce_tol_ha_bohr = 1e-6\n");
    let off = relax(&format!("{label}-off"), &upf, &base);
    let on = relax(
        &format!("{label}-on"),
        &upf,
        &format!("{base}augmented_warm_start = true\n"),
    );
    let (fo, fw) = (frames(&off), frames(&on));
    assert!(
        fo.len() >= 2 && fw.len() == fo.len(),
        "{label}: {off:#}\n{on:#}"
    );
    let mut worst = 0_f64;
    for (i, (a, b)) in fo.iter().zip(&fw).enumerate() {
        let (ea, eb) = (
            a["energy_ha"].as_f64().unwrap(),
            b["energy_ha"].as_f64().unwrap(),
        );
        worst = worst.max((ea - eb).abs());
        println!(
            "WARM CLI {label} frame {i}: off {} E {ea:.12} Ha SCF {} | on {} E {eb:.12} Ha SCF {} | |dE| {:.2e} Ha; fallback {}",
            a["provenance"],
            a["scf_iterations"],
            b["provenance"],
            b["scf_iterations"],
            (ea - eb).abs(),
            b["start_fallback"]
        );
        assert_eq!(a["provenance"], "fresh", "{label} off frame {i}");
        assert!(a["start_fallback"].is_null(), "{label} off frame {i}");
        assert!(b["start_fallback"].is_null(), "{label} on frame {i}: {b:#}");
        if i == 0 {
            assert_eq!(b["provenance"], "fresh");
            assert_eq!(ea.to_bits(), eb.to_bits(), "{label}: first step differs");
        } else {
            assert_eq!(b["provenance"], "warm_transfer", "{label} on frame {i}");
        }
    }
    // Frame 1 is the same geometry in both arms (frame 0 is bit-identical,
    // so is the first step): the G2 energy gate applies there. Later frames
    // follow optimizer paths that separate at the force-noise level; their
    // differences are printed only (the same-path gates are the engine tests).
    let same_geometry = fo[1]["positions"] == fw[1]["positions"];
    let de1 = (fo[1]["energy_ha"].as_f64().unwrap() - fw[1]["energy_ha"].as_f64().unwrap()).abs();
    println!(
        "WARM CLI {label}: frame 1 same geometry {same_geometry}, |dE| {de1:.2e} Ha; worst |dE| over the path {worst:.2e} Ha"
    );
    assert!(same_geometry, "{label}: frame 1 geometries differ");
    assert!(de1 <= 1e-10, "{label}: frame 1 |dE| {de1:e}");
    assert!(
        on["relaxation"]["settings"]["augmented_warm_start"] == true
            || on.to_string().contains("augmented_warm_start"),
        "{label}: setting not recorded"
    );
    assert!(
        !off.to_string().contains("augmented_warm_start"),
        "{label}: default output gained the key"
    );
}

#[test]
#[ignore = "relaxation runs (minutes in debug); release: cargo test --release -p dft-cli --test uspp_paw_relax_warm_cli -- --ignored --nocapture"]
fn uspp_fixed_cell_warm_on_off() {
    warm_on_off("uspp-ions", Kind::UsLimit, "ions");
}

#[test]
#[ignore = "relaxation runs (minutes in debug); release: cargo test --release -p dft-cli --test uspp_paw_relax_warm_cli -- --ignored --nocapture"]
fn paw_fixed_cell_warm_on_off() {
    warm_on_off("paw-ions", Kind::Paw, "ions");
}

#[test]
#[ignore = "relaxation runs (minutes in debug); release: cargo test --release -p dft-cli --test uspp_paw_relax_warm_cli -- --ignored --nocapture"]
fn uspp_variable_cell_warm_on_off() {
    warm_on_off("uspp-cell", Kind::UsLimit, "ions_cell");
}

#[test]
#[ignore = "relaxation runs (minutes in debug); release: cargo test --release -p dft-cli --test uspp_paw_relax_warm_cli -- --ignored --nocapture"]
fn paw_variable_cell_warm_on_off() {
    warm_on_off("paw-cell", Kind::Paw, "ions_cell");
}

/// The key is refused by name before any SCF where it cannot apply.
#[test]
fn augmented_warm_start_rejections_are_named() {
    for (name, upf, relax, message) in [
        (
            "nc",
            synthetic_upf(false),
            "[relax]\naugmented_warm_start = true\n",
            "relax.augmented_warm_start applies to USPP/PAW runs only",
        ),
        (
            "no-warm",
            text(Kind::UsLimit, 4., "SLA PZ", None),
            "[relax]\nwarm_start = false\naugmented_warm_start = true\n",
            "relax.augmented_warm_start requires relax.warm_start = true",
        ),
        (
            "extrapolation",
            text(Kind::Paw, 4., "SLA PZ", None),
            "[relax]\nstart_extrapolation = \"first_order\"\naugmented_warm_start = true\n",
            "start_extrapolation is not supported with USPP/PAW",
        ),
    ] {
        let d = dir(&format!("reject-{name}"));
        std::fs::write(d.join("synthetic.upf"), upf).unwrap();
        // The norm-conserving case needs a single density grid: NC
        // relaxation with a dual grid is refused earlier, by its own guard
        // (`[relax] is not supported with a dual density grid ...`), which
        // would hide the key's rejection.
        let system = if name == "nc" {
            SKEWED.replace("ecutrho_ry=24.0", "ecutrho_ry=12.0")
        } else {
            SKEWED.to_string()
        };
        std::fs::write(d.join("input.toml"), format!("{system}{relax}")).unwrap();
        let out = cli(&d, &["relax", "input.toml", "--output-dir", "out"]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        println!("WARM CLI rejection {name}: {}", stderr.trim());
        assert!(!out.status.success(), "{name}: accepted");
        assert!(stderr.contains(message), "{name}: {stderr}");
        std::fs::remove_dir_all(d).unwrap();
    }
}
