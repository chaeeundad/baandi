//! USPP-S3 CLI boundary: PAW SCF through `baandi run` on a synthetic dataset
//! written at run time (SYNTHETIC "Si"-labelled data, never a real
//! pseudopotential, never committed). Checks the additive `uspp.paw` record
//! and the `energies.paw` ledger, and that USPP/NC results carry neither.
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

fn dir(name: &str) -> PathBuf {
    let base = std::env::var_os("BAANDI_TEST_TMP")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let d = base.join(format!("paw-cli-s3-{}-{name}", std::process::id()));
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

#[test]
fn paw_scf_runs_end_to_end_and_reports_the_paw_record() {
    for kind in [Kind::Paw, Kind::UsLimit] {
        let paw = kind == Kind::Paw;
        let d = dir(if paw { "paw" } else { "us" });
        std::fs::write(d.join("synthetic.upf"), text(kind, 4., "SLA PZ", None)).unwrap();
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
        assert!(u["max_s_orthonormality_defect"].as_f64().unwrap() <= 1e-12);
        let ledger = &r["energies"]["paw"];
        if paw {
            println!("S3 CLI uspp.paw record: {:#}", u["paw"]);
            println!("S3 CLI energies.paw: {ledger:#}");
            assert_eq!(u["stage"], "USPP-S3");
            assert!(
                u["derivatives"]
                    .as_str()
                    .unwrap()
                    .contains("paw_one_center")
            );
            assert_eq!(u["paw"]["mixing"], "joint");
            assert_eq!(u["paw"]["lebedev_points"], 302);
            assert_eq!(u["paw"]["paw_atoms"], 2);
            assert!(ledger["one_center_total_ha"].as_f64().unwrap().abs() > 1e-6);
            assert_eq!(ledger["core_energy_ha"], -3.5);
            let total = r["energies"]["total"]["ha"].as_f64().unwrap();
            let with_core = ledger["total_with_core_energy_ha"].as_f64().unwrap();
            assert!((with_core - total + 3.5).abs() <= 1e-12);
        } else {
            assert!(u["paw"].is_null() && ledger.is_null());
            assert_eq!(u["stage"], "USPP-S2");
        }
        std::fs::remove_dir_all(d).unwrap();
    }
}

#[test]
fn paw_outside_the_s3_scope_fails_closed_by_name() {
    let d = dir("scope");
    std::fs::write(d.join("synthetic.upf"), text(Kind::Paw, 4., "SLA PZ", None)).unwrap();
    for (extra, needle) in [
        ("[symmetry]\nmode='auto'\n", "symmetry.mode"),
        // USPP-S4a/S4b: forces, stress and relaxation are available.
        // USPP-PAW-NSCF-BANDS: unpolarized [dos] is available; collinear
        // spin with [dos] stays rejected by name.
        (
            "[spin]\nmode='collinear'\n[dos]\n",
            "dos: [dos] with collinear spin is not supported",
        ),
    ] {
        let input = if extra.contains("spin") {
            // Collinear PAW spin needs lda-pw or pbe in the one-centre XC.
            SKEWED.replace(
                "functional='lda-pz'",
                "functional='pbe'\nallow_functional_override=true",
            )
        } else {
            SKEWED.to_string()
        };
        std::fs::write(d.join("input.toml"), format!("{input}{extra}")).unwrap();
        let out = cli(&d, &["validate", "input.toml"]);
        let all = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        println!(
            "S3 CLI rejection [{extra:?}]: {}",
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

/// dev08 #136: a free-moment collinear Fermi-Dirac PBE run with an augmented
/// dataset and a dual density grid (ecutrho = 8 ecutwfc) must reach the
/// reference spin/FD driver, not the G4D strict-oracle fallback (which
/// supports neither USPP/PAW nor a dual grid).
#[test]
fn free_moment_collinear_fd_pbe_paw_runs_on_the_reference_driver() {
    let d = dir("fe-route");
    std::fs::write(
        d.join("synthetic.upf"),
        text(Kind::Paw, 4., "SLA PW PBX PBC", None),
    )
    .unwrap();
    let input = SKEWED
        .replace("functional='lda-pz'", "functional='pbe'")
        .replace("nbands=6", "nbands=12")
        + "[spin]\nmode='collinear'\n[occupations]\nmode='fermi_dirac'\nsmearing_ha=0.01\n";
    std::fs::write(d.join("input.toml"), input).unwrap();
    let out = cli(&d, &["run", "input.toml"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "{}\n{stderr}",
        String::from_utf8_lossy(&out.stdout)
    );
    let text = std::fs::read_to_string(d.join("results").join("results.json")).unwrap();
    let r: serde_json::Value = serde_json::from_str(&text).unwrap();
    println!(
        "S3 CLI free-moment FD PBE PAW: driver {} reason {}; converged {}; energies.paw.one_center_total_ha {}",
        r["scf"]["driver"],
        r["scf"]["driver_reason"],
        r["convergence"]["converged"],
        r["energies"]["paw"]["one_center_total_ha"]
    );
    assert_eq!(r["scf"]["driver"], "reference", "{r:#}");
    assert!(r["reference_driver_fallback_reason"].is_null());
    assert_eq!(r["convergence"]["converged"], true);
    assert!(r["energies"]["paw"].is_object());
    std::fs::remove_dir_all(d).unwrap();
}

/// USPP/PAW scope (`Config::validate_uspp_scope`, ADR 0067): every feature
/// section outside the released scope is rejected by name before any
/// computation, for genuine PAW and for the same file read as ultrasoft.
/// Complements `paw_outside_the_s3_scope_fails_closed_by_name` (symmetry and
/// dos) with the sections that had no CLI rejection test. `[dispersion]` is
/// left out: without the D3 build feature it is rejected earlier, for that
/// reason, so the result would depend on the build. A fixed chemical
/// potential needs `[solvation]`, which this scope rejects first.
#[test]
fn augmented_unsupported_sections_fail_closed_by_name() {
    let cases: [(&str, &str); 7] = [
        // USPP-PAW-NSCF-BANDS: unpolarized [bands]/[dos]/[nscf] are
        // released (positive check in
        // `augmented_unpolarized_bands_dos_nscf_validate`); collinear spin
        // with them stays rejected by name before any SCF.
        (
            "[spin]\nmode='collinear'\n[bands]\npreset='cubic'\n",
            "bands: [bands] with collinear spin is not supported",
        ),
        (
            "[spin]\nmode='collinear'\n[nscf]\nk_mesh=[1,1,1]\nbands=8\n",
            "nscf: [nscf] with collinear spin is not supported",
        ),
        (
            "[spin]\nmode='collinear'\n[[hubbard.site]]\nspecies='Si'\nl=1\nu_ev=2.0\n",
            "hubbard: [hubbard] is not supported",
        ),
        (
            "[solvation]\nepsilon_bulk = 78.4\n",
            "solvation: [solvation] is not supported",
        ),
        ("[phonon]\n", "phonon: [phonon] is not supported"),
        ("[md.bomd]\n", "md.bomd: [md.bomd] is not supported"),
        ("[rpa]\n", "rpa: [rpa] is not supported"),
    ];
    for kind in [Kind::Paw, Kind::UsLimit] {
        let d = dir(if kind == Kind::Paw {
            "scope-paw"
        } else {
            "scope-us"
        });
        std::fs::write(d.join("synthetic.upf"), text(kind, 4., "SLA PZ", None)).unwrap();
        for (extra, needle) in cases {
            // Single grid (ecutrho absent): the USPP/PAW scope check itself
            // answers (with a dual grid the S2a dual-grid checks answer
            // first, as in `uspp_outside_the_s2_scope_fails_closed_by_name`).
            let mut single = SKEWED.replace("ecutrho_ry=24.0\n", "");
            if extra.contains("spin") {
                // DFT+U and collinear spin need the spin driver, which needs
                // lda-pw or pbe.
                single = single.replace(
                    "functional='lda-pz'",
                    "functional='pbe'\nallow_functional_override=true",
                );
            }
            std::fs::write(d.join("input.toml"), format!("{single}{extra}")).unwrap();
            let out = cli(&d, &["validate", "input.toml"]);
            let all = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            println!(
                "{kind:?} [{extra:?}]: {}",
                all.lines()
                    .find(|l| l.contains(needle))
                    .unwrap_or("NOT FOUND")
            );
            assert!(
                !out.status.success() || all.contains("\"valid\": false"),
                "{extra}: {all}"
            );
            assert!(all.contains(needle), "{kind:?} {extra}: {all}");
        }
        std::fs::remove_dir_all(d).unwrap();
    }
}

/// USPP-PAW-NSCF-BANDS: unpolarized `[bands]`, `[dos]` and `[nscf]` pass
/// `baandi validate` for genuine PAW and for the same file read as ultrasoft,
/// on the single and the dual density grid (the positive side of the scope
/// tests above; the full runs are in `uspp_paw_bands_cli`).
#[test]
fn augmented_unpolarized_bands_dos_nscf_validate() {
    for kind in [Kind::Paw, Kind::UsLimit] {
        let d = dir(if kind == Kind::Paw {
            "released-paw"
        } else {
            "released-us"
        });
        std::fs::write(d.join("synthetic.upf"), text(kind, 4., "SLA PZ", None)).unwrap();
        for grid in ["dual", "single"] {
            let base = if grid == "dual" {
                SKEWED.to_string()
            } else {
                SKEWED.replace("ecutrho_ry=24.0\n", "")
            };
            for extra in [
                "[bands]\npreset='cubic'\n",
                "[dos]\n",
                "[nscf]\nk_mesh=[1,1,1]\nbands=8\n",
            ] {
                std::fs::write(d.join("input.toml"), format!("{base}{extra}")).unwrap();
                let out = cli(&d, &["validate", "input.toml"]);
                let all = format!(
                    "{}{}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
                println!(
                    "{kind:?} {grid} [{extra:?}]: success {}",
                    out.status.success()
                );
                assert!(
                    out.status.success() && !all.contains("\"valid\": false"),
                    "{kind:?} {grid} {extra}: {all}"
                );
            }
        }
        std::fs::remove_dir_all(d).unwrap();
    }
}
