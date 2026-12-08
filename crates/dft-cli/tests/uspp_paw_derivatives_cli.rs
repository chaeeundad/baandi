//! USPP-S4b CLI boundary (ticket USPP-S4): with an ultrasoft species the
//! frozen-Miller stress is released on a dual density grid (additive
//! `per_term.augmentation`, ledger rows available), and fixed- and
//! variable-cell relaxation run end to end (smoke tests; each ultrasoft step
//! starts fresh). Synthetic dataset written at run time (never real data).
use std::path::{Path, PathBuf};
use std::process::Command;

fn dir(name: &str) -> PathBuf {
    let base = std::env::var_os("BAANDI_TEST_TMP")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let d = base.join(format!("uspp-cli-s4b-{}-{name}", std::process::id()));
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

fn ok(out: &std::process::Output) {
    assert!(
        out.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Synthetic "Si"-labelled dataset of `uspp_cli.rs` (Gaussian ion z = 4,
/// projectors l = 0, 0, 1, Gaussian `Q_ij^L(r)` for every allowed L).
fn array(v: &[f64]) -> String {
    v.iter()
        .map(|v| format!("{v:.17e}"))
        .collect::<Vec<_>>()
        .join(" ")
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
const SKEWED: &str = "[system]\nname='synthetic'\nlattice_unit='bohr'\nlattice_vectors=[[6.5,0.0,0.0],[0.4,6.8,0.0],[0.0,0.3,7.1]]\n[[system.atoms]]\nspecies='Si'\nfractional=[0.13,0.21,0.32]\n[[system.atoms]]\nspecies='Si'\nfractional=[0.61,0.55,0.71]\n[pseudopotentials]\nSi='synthetic.upf'\n[basis]\necutwfc_ry=3.0\necutrho_ry=24.0\nkpoints=[[0.0,0.0,0.0,0.25],[0.25,-0.125,0.0,0.75]]\n[xc]\nfunctional='lda-pz'\n[scf]\nnbands=6\n";

#[test]
fn uspp_dual_grid_stress_reports_the_augmentation_term() {
    let d = dir("stress");
    std::fs::write(d.join("synthetic.upf"), synthetic_upf(true)).unwrap();
    std::fs::write(
        d.join("input.toml"),
        format!("{SKEWED}[output]\nforces = true\nstress = true\n"),
    )
    .unwrap();
    let out = cli(&d, &["run", "input.toml"]);
    ok(&out);
    let text = std::fs::read_to_string(d.join("results").join("results.json")).unwrap();
    let r: serde_json::Value = serde_json::from_str(&text).unwrap();
    let s = &r["stress"];
    assert_eq!(s["status"], "available", "{r:#}");
    let names: Vec<String> = s["per_term"].as_object().unwrap().keys().cloned().collect();
    assert!(names.iter().any(|n| n == "augmentation"), "{names:?}");
    for a in 0..3 {
        for b in 0..3 {
            let sum: f64 = s["per_term"]
                .as_object()
                .unwrap()
                .values()
                .map(|t| t[a][b].as_f64().unwrap())
                .sum();
            let v = s["values"][a][b].as_f64().unwrap();
            assert!((sum - v).abs() <= 1e-12 * (1. + v.abs()), "{s:#}");
        }
    }
    let aug: f64 = s["per_term"]["augmentation"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row.as_array().unwrap())
        .map(|x| x.as_f64().unwrap().abs())
        .fold(0., f64::max);
    assert!(aug > 1e-8, "{s:#}");
    for id in ["uspp_overlap", "uspp_augmentation"] {
        assert!(
            s["derivative_ledger"]
                .as_array()
                .unwrap()
                .iter()
                .any(|e| e["term_id"] == id && e["stress_capability"] == "available"),
            "{s:#}"
        );
    }
    println!(
        "S4b CLI USPP dual-grid stress: pressure {} Ha/Bohr^3, max |augmentation| {aug:.3e}",
        s["pressure_ha_bohr3"]
    );
    std::fs::remove_dir_all(d).unwrap();
}

fn relax_case(name: &str, relax: &str) -> serde_json::Value {
    let d = dir(name);
    std::fs::write(d.join("synthetic.upf"), synthetic_upf(true)).unwrap();
    std::fs::write(d.join("input.toml"), format!("{SKEWED}{relax}")).unwrap();
    let out = cli(&d, &["relax", "input.toml", "--output-dir", "out"]);
    // A smoke test: a few steps, so `max_steps reached` is the expected end.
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

#[test]
fn uspp_fixed_cell_relaxation_smoke() {
    let r = relax_case(
        "relax-ions",
        "[relax]\nmax_steps = 3\nforce_tol_ha_bohr = 1e-6\n",
    );
    let f = frames(&r);
    println!(
        "S4b CLI USPP fixed-cell relax: status {}, frames {}, energies {:?}, max force {:?}",
        r["relaxation"]["status"],
        f.len(),
        f.iter().map(|x| x["energy_ha"].clone()).collect::<Vec<_>>(),
        f.iter()
            .map(|x| x["max_force_ha_bohr"].clone())
            .collect::<Vec<_>>()
    );
    assert!(f.len() >= 2, "{r:#}");
    let e0 = f[0]["energy_ha"].as_f64().unwrap();
    let e1 = f.last().unwrap()["energy_ha"].as_f64().unwrap();
    assert!(e1 < e0, "relaxation lowers the energy: {e0} -> {e1}");
}

#[test]
fn uspp_variable_cell_relaxation_smoke() {
    let r = relax_case(
        "relax-cell",
        "[relax]\nmode = \"ions_cell\"\nmax_steps = 3\nforce_tol_ha_bohr = 1e-6\n",
    );
    let f = frames(&r);
    println!(
        "S4b CLI USPP variable-cell relax: status {}, frames {}, energies {:?}, stress {:?}",
        r["relaxation"]["status"],
        f.len(),
        f.iter().map(|x| x["energy_ha"].clone()).collect::<Vec<_>>(),
        f.iter()
            .map(|x| x["stress_ha_bohr3"].clone())
            .collect::<Vec<_>>()
    );
    assert!(f.len() >= 2, "{r:#}");
    assert!(f.iter().all(|x| x["stress_ha_bohr3"].is_array()), "{r:#}");
    let e0 = f[0]["energy_ha"].as_f64().unwrap();
    let e1 = f.last().unwrap()["energy_ha"].as_f64().unwrap();
    assert!(e1 < e0, "relaxation lowers the energy: {e0} -> {e1}");
}
