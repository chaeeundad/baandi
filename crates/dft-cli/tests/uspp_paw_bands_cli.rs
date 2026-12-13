//! USPP-PAW-NSCF-BANDS: the user-facing fixed-density entry points with
//! ultrasoft and PAW datasets (`baandi bands`, `baandi dos`, `baandi nscf`
//! from TOML `[bands]`, `[dos]`, `[nscf]`). The outputs carry the augmented
//! record (`augmented` in bands.json, dos.json, nscf.json, results.json) with
//! the S-metric and electron-count checks; unsupported combinations fail
//! closed by name. Synthetic "Si"-labelled datasets written at run time
//! (SYNTHETIC; never real data, never committed, never QE evidence).
use dft_physics::data::erf;
use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::process::Command;

fn dir(name: &str) -> PathBuf {
    let base = std::env::var_os("BAANDI_TEST_TMP")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let d = base.join(format!("uspp-paw-bands-{}-{name}", std::process::id()));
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
fn text(out: &std::process::Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

fn array(v: &[f64]) -> String {
    v.iter()
        .map(|v| format!("{v:.17e}"))
        .collect::<Vec<_>>()
        .join(" ")
}
/// Synthetic "Si"-labelled dataset (Gaussian ion z = 2, projectors l = 0, 0,
/// 1, s/p orbitals, Gaussian atomic charge); ultrasoft with smooth Q^L(r)
/// when `ultrasoft`, otherwise the same data as NC.
fn synthetic_upf(ultrasoft: bool) -> String {
    // z = 2: a closed s shell (see INPUT).
    let (z, rc, points) = (2.0_f64, 1.6_f64, 401usize);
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
                -2. * z * erf(r / rc) / r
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

const LS: [usize; 3] = [0, 0, 1];
/// Partial-wave matching radius and compensation-function radius (Bohr).
const RA: f64 = 1.5;

fn ps_wave(i: usize, r: f64) -> f64 {
    r.powi(LS[i] as i32 + 1) * (-r * r / 2.).exp() * (1. + 0.1 * i as f64)
}
fn sharp() -> bool {
    false
}
fn ae_wave(i: usize, r: f64) -> f64 {
    let d = if r >= RA {
        0.
    } else {
        let (a0, a1) = if sharp() { (0.3, 0.05) } else { (0.04, 0.01) };
        (a0 + a1 * i as f64) * r.powi(LS[i] as i32 + 1) * (RA * RA - r * r).powi(3)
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

#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// Genuine PAW: multipole-matched compensation charges, distinct cores.
    Paw,
    /// PAW with `n1 = n~1` (Delta E = 0).
    PawLimit,
    /// The limit file read as ultrasoft (no PP_PAW / PP_FULL_WFC).
    UsLimit,
}

/// Synthetic dataset text. Gaussian ion of charge `z`, projectors l = 0, 0, 1
/// with `D^0 = [[2, 0.4, 0], [0.4, 4, 0], [0, 0, 6]] Ry + shift`, PS partial
/// waves `r^(l+1) exp(-r^2/2)`, AE = PS + a compact `(RA^2 - r^2)^3` term.
fn paw_text(kind: Kind, z: f64, functional: &str, shift: Option<(usize, usize, f64)>) -> String {
    let (rmin, dx, rmax) = (2e-4_f64, 0.02_f64, 12.0_f64);
    let points = ((rmax / rmin).ln() / dx) as usize + 1;
    let r: Vec<f64> = (0..points).map(|i| rmin * (i as f64 * dx).exp()).collect();
    let rab: Vec<f64> = r.iter().map(|r| r * dx).collect();
    let iraug = r.iter().position(|&x| x >= RA).unwrap() + 1;
    let rc = 1.6;
    let local: Vec<f64> = r.iter().map(|&r| -2. * z * erf(r / rc) / r).collect();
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
                    Kind::PawLimit | Kind::UsLimit => r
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
    // Cores: AE 2 electrons in a Gaussian; PS a smooth partial core.
    let ae_core: Vec<f64> = r
        .iter()
        .map(|&x| {
            let a: f64 = if sharp() { 6. } else { 0.6 };
            2. * (a / PI).powf(1.5) * (-a * x * x).exp()
        })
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

fn paw_upf() -> String {
    paw_text(Kind::Paw, 2., "SLA PZ", None)
}

/// fcc two-atom cell, 8x density cutoff (dual grid), a two-point SCF list.
/// One closed-shell z = 2 atom per fcc cell: an insulator (gap about 3 eV
/// for both datasets), as the band and DOS writers need a VBM reference.
const INPUT: &str = "[system]\nname='synthetic'\nlattice_unit='bohr'\nlattice_vectors=[[0.0,5.0,5.0],[5.0,0.0,5.0],[5.0,5.0,0.0]]\n[[system.atoms]]\nspecies='Si'\nfractional=[0.0,0.0,0.0]\n[pseudopotentials]\nSi='synthetic.upf'\n[basis]\necutwfc_ry=3.0\necutrho_ry=24.0\nkpoints=[[0.0,0.0,0.0,0.25],[0.25,-0.125,0.0,0.75]]\n[xc]\nfunctional='lda-pz'\n[scf]\nnbands=6\nstandard_threshold_ha=1e-12\nmax_iterations=150\n[bands]\npoints=[{label='L',fractional=[0.5,0.5,0.5]},{label='Gamma',fractional=[0.0,0.0,0.0]},{label='X',fractional=[0.5,0.0,0.5]}]\npoints_per_segment=3\nnbands=6\n[dos]\ndos_kgrid=[2,2,2]\nnbands=6\n[nscf]\nbands=6\nband_solver='davidson'\neigen_tolerance_ha=1e-8\n";

fn check(d: &Path, file: &str, class: &str) -> serde_json::Value {
    let r: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(d.join(file)).unwrap()).unwrap();
    let a = &r["augmented"];
    println!("NSCF-AUG CLI {class} {file}: {a}");
    assert_eq!(a["class"], class, "{file}");
    assert_eq!(a["paw_rho_ij_frozen"], class == "paw", "{file}");
    assert!(
        a["min_overlap_eigenvalue"].as_f64().unwrap() > 1e-8,
        "{file}"
    );
    assert!(
        a["max_s_orthonormality_defect"].as_f64().unwrap() <= 1e-12,
        "{file}"
    );
    assert!(
        a["max_band_s_norm_defect"].as_f64().unwrap() <= 1e-12,
        "{file}"
    );
    let e = &a["electron_count"];
    let (total, expected) = (
        e["total_electrons"].as_f64().unwrap(),
        e["expected_electrons"].as_f64().unwrap(),
    );
    assert!(
        (total - expected).abs() <= 1e-10,
        "{file}: {total} vs {expected}"
    );
    assert!(
        e["augmentation_electrons"].as_f64().unwrap().abs() > 1e-3,
        "{file}"
    );
    assert_ne!(
        a["dense_fft_grid"], a["smooth_fft_grid"],
        "{file}: dual grid"
    );
    r
}

fn run_all(class: &str, upf: &str) {
    let d = dir(class);
    std::fs::write(d.join("synthetic.upf"), upf).unwrap();
    std::fs::write(d.join("input.toml"), INPUT).unwrap();
    for cmd in ["bands", "dos", "nscf"] {
        let out = cli(&d, &[cmd, "input.toml", "--output-dir", cmd]);
        assert!(out.status.success(), "{cmd}: {}", text(&out));
    }
    let b = check(&d.join("bands"), "bands.json", class);
    check(&d.join("bands"), "results.json", class);
    let dos = check(&d.join("dos"), "dos.json", class);
    let n = check(&d.join("nscf"), "nscf.json", class);
    // The DOS mesh integrates the SCF state; its augmentation charge is
    // close to (not equal to: other k sampling) the SCF's.
    assert!(
        dos["augmented"]["scf_augmentation_charge_e"]
            .as_f64()
            .unwrap()
            > 1e-3
    );
    // `baandi nscf` at the [basis] points reproduces the SCF eigenvalues to
    // first order in the SCF density residual (standard_threshold_ha 1e-12
    // here); the 1e-8 Ha gate is the engine test with a 1e-14 Ry SCF.
    if let Some(dev) = n["augmented"]["scf_eigenvalue_max_deviation_ha"].as_f64() {
        println!("NSCF-AUG CLI {class}: SCF reproduction {dev:e} Ha");
        assert!(dev <= 1e-7, "{class}: {dev:e}");
    }
    assert_eq!(n["band_solver"], "davidson");
    assert!(b["gap_ev"].as_f64().unwrap().is_finite());
    for f in ["bands.csv", "bands.dat.gnu", "bands.agr", "EIGENVAL"] {
        assert!(d.join("bands").join(f).is_file(), "{f}");
    }
    for f in ["dos.csv", "dos.dat", "DOSCAR"] {
        assert!(d.join("dos").join(f).is_file(), "{f}");
    }
    std::fs::remove_dir_all(d).unwrap();
}

#[test]
#[ignore = "debug runtime over 10 s; release: cargo test --release -p dft-cli --test uspp_paw_bands_cli -- --ignored --nocapture"]
fn uspp_bands_dos_nscf_run_from_toml() {
    run_all("ultrasoft", &synthetic_upf(true));
}

#[test]
#[ignore = "debug runtime over 10 s; release: cargo test --release -p dft-cli --test uspp_paw_bands_cli -- --ignored --nocapture"]
fn paw_bands_dos_nscf_run_from_toml() {
    run_all("paw", &paw_upf());
}

/// Rejections that happen before any SCF (fast).
#[test]
fn augmented_band_entry_points_fail_closed_by_name() {
    let d = dir("reject");
    std::fs::write(d.join("synthetic.upf"), synthetic_upf(true)).unwrap();
    let cases = [
        (
            "nscf",
            INPUT.replace("band_solver='davidson'", "band_solver='dense'"),
            "davidson",
        ),
        (
            "bands",
            format!("{INPUT}[spin]\nmode='collinear'\nstarting_magnetization={{Si=0.2}}\n"),
            "unpolarized",
        ),
        (
            "dos",
            INPUT.replace(
                "[dos]",
                "[response]\necut_chi_ha=1.0\nk_mesh=[1,1,1]\n[dos]",
            ),
            "response",
        ),
    ];
    for (cmd, input, needle) in cases {
        std::fs::write(d.join("input.toml"), &input).unwrap();
        let out = cli(&d, &[cmd, "input.toml", "--output-dir", "out"]);
        let all = text(&out);
        println!(
            "NSCF-AUG CLI rejection [{cmd}]: {}",
            all.lines().find(|l| l.contains(needle)).unwrap_or("")
        );
        assert!(!out.status.success(), "{cmd}: {all}");
        assert!(all.contains(needle), "{cmd}: {all}");
    }
    std::fs::remove_dir_all(d).unwrap();
}
