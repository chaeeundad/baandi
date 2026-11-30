//! USPP-S1 reader gates (design 11.1 items 1, 2 and 4). Synthetic fixtures
//! only, generated at runtime: SYNTHETIC "Xx" datasets, not real
//! pseudopotentials. No UPF file is committed.
//!
//! - round trip against the independent Python reader
//!   `scripts/oracles/parse_uspp_paw_upf.py`: every array and converted energy
//!   within 1e-14 relative to the array's largest magnitude (defects: 1e-14
//!   absolute);
//! - exact monopole integral q_ij = int Q_ij^0 dr within 1e-11 on the
//!   synthetic meshes (q_ij from the closed form);
//! - named rejections and flag/section consistency;
//! - NC delegation is bit-identical and `parse_upf` still rejects USPP/PAW;
//! - `real_dataset_sweep` (ignored): the dev08 reader sweep over real files.
// Index loops over (i, j) projector pairs read clearer than iterator chains.
#![allow(clippy::needless_range_loop)]
#[allow(dead_code)]
#[path = "common/mod.rs"]
mod common;
use dft_upf::{
    AugmentationShape, PseudopotentialClass, UnsupportedFeature, UpfError, parse_upf,
    parse_upf_any_class, pseudopotential_class,
};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

const H: f64 = 0.005;
const N: usize = 2001;
const RC: f64 = 1.6;
const LS: [usize; 5] = [0, 0, 1, 2, 3];

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    UsppT,
    UsppF,
    Paw,
}

fn arr(x: &[f64]) -> String {
    x.iter()
        .map(|v| format!("{v:.17e}"))
        .collect::<Vec<_>>()
        .join(" ")
}
fn binom(n: usize, k: usize) -> f64 {
    (0..k).fold(1.0, |v, i| v * (n - i) as f64 / (i + 1) as f64)
}
fn mesh() -> Vec<f64> {
    (0..N).map(|i| i as f64 * H).collect()
}
/// g_L(r) = r^(L+2) (rc^2 - r^2)^4 for r < rc, 0 beyond (C^3, compact).
fn shape(l: usize, r: f64) -> f64 {
    if r >= RC {
        0.0
    } else {
        r.powi(l as i32 + 2) * (RC * RC - r * r).powi(4)
    }
}
/// int_0^rc r^2 (rc^2 - r^2)^4 dr in closed form.
fn shape0_integral() -> f64 {
    RC.powi(11)
        * (0..=4)
            .map(|k| binom(4, k) * if k % 2 == 0 { 1.0 } else { -1.0 } / (2 * k + 3) as f64)
            .sum::<f64>()
}
fn allowed(li: usize, lj: usize) -> impl Iterator<Item = usize> {
    (li.abs_diff(lj)..=li + lj).step_by(2)
}
fn amplitude(i: usize, j: usize, l: usize) -> f64 {
    0.1 * (1 + i + j) as f64 + 0.05 * l as f64
}
const RA: f64 = 1.5;
fn ps_wave(i: usize, r: f64) -> f64 {
    r.powi(LS[i] as i32 + 1) * (-r * r / 2.0).exp() * (1.0 + 0.1 * i as f64)
}
fn delta_wave(i: usize, r: f64) -> f64 {
    if r >= RA {
        0.0
    } else {
        (0.3 + 0.05 * i as f64) * r.powi(LS[i] as i32 + 1) * (RA * RA - r * r).powi(3)
    }
}
/// Reference q_ij of the PAW fixture by a fine composite Simpson rule on the
/// analytic functions (independent of the reader's mesh quadrature).
fn paw_q(i: usize, j: usize) -> f64 {
    let m = 200_000;
    let h = RA / m as f64;
    let f = |r: f64| {
        let (ai, aj) = (
            ps_wave(i, r) + delta_wave(i, r),
            ps_wave(j, r) + delta_wave(j, r),
        );
        ai * aj - ps_wave(i, r) * ps_wave(j, r)
    };
    let mut s = f(0.0) + f(RA);
    for k in 1..m {
        s += f(k as f64 * h) * if k % 2 == 1 { 4.0 } else { 2.0 };
    }
    s * h / 3.0
}

fn fixture(kind: Kind) -> String {
    let r = mesh();
    let np = LS.len();
    let paw = kind == Kind::Paw;
    let local: Vec<f64> = r
        .iter()
        .map(|&r| {
            if r == 0.0 {
                -16.0 / std::f64::consts::PI.sqrt()
            } else {
                -8.0 * libm::erf(r) / r
            }
        })
        .collect();
    let mut betas = String::new();
    for (i, &l) in LS.iter().enumerate() {
        let v: Vec<f64> = r
            .iter()
            .map(|&r| r.powi(l as i32 + 1) * (-r * r / (i + 1) as f64).exp())
            .collect();
        betas.push_str(&format!(
            "<PP_BETA.{k} type=\"real\" size=\"{N}\" index=\"{k}\" angular_momentum=\"{l}\" cutoff_radius_index=\"{N}\" cutoff_radius=\"10.0\" ultrasoft_cutoff_radius=\"1.6\">{}</PP_BETA.{k}>\n",
            arr(&v),
            k = i + 1
        ));
    }
    let mut dij = vec![0.0; np * np];
    for (i, j, v) in [
        (0, 0, 2.0),
        (0, 1, 0.4),
        (1, 1, 4.0),
        (2, 2, -1.0),
        (3, 3, 0.5),
        (4, 4, 0.3),
    ] {
        dij[i * np + j] = v;
        dij[j * np + i] = v;
    }
    let i0 = shape0_integral();
    let mut q = vec![0.0; np * np];
    for i in 0..np {
        for j in 0..np {
            if LS[i] == LS[j] {
                q[i * np + j] = if paw {
                    paw_q(i.min(j), i.max(j))
                } else {
                    amplitude(i.min(j), j.max(i), 0) * i0
                };
            }
        }
    }
    let nqlc = 7;
    let nqf = if kind == Kind::UsppF { 8 } else { 0 };
    let mut body = format!(
        "<PP_Q type=\"real\" size=\"{}\">{}</PP_Q>\n",
        np * np,
        arr(&q)
    );
    if paw {
        let m: Vec<f64> = (0..np * np * nqlc).map(|k| 0.001 * k as f64).collect();
        body.push_str(&format!("<PP_MULTIPOLES>{}</PP_MULTIPOLES>\n", arr(&m)));
    }
    if kind == Kind::UsppF {
        let mut c = vec![0.0; nqf * nqlc * np * np];
        for i in 0..np {
            for j in 0..np {
                let b = amplitude(i.min(j), i.max(j), 0);
                for l in 0..nqlc {
                    for k in 0..nqf {
                        c[k + nqf * (l + nqlc * (i + np * j))] = if l == 0 {
                            if k <= 4 {
                                b * binom(4, k)
                                    * if k % 2 == 0 { 1.0 } else { -1.0 }
                                    * RC.powi(2 * (4 - k) as i32)
                            } else {
                                0.0
                            }
                        } else {
                            b * 0.01 * (k + 1) as f64 * if k % 2 == 0 { 1.0 } else { -1.0 }
                        };
                    }
                }
            }
        }
        let rinner: Vec<f64> = (0..nqlc).map(|l| if l == 0 { 1.0 } else { 0.9 }).collect();
        body.push_str(&format!(
            "<PP_QFCOEF>{}</PP_QFCOEF>\n<PP_RINNER>{}</PP_RINNER>\n",
            arr(&c),
            arr(&rinner)
        ));
        for i in 0..np {
            for j in i..np {
                let v: Vec<f64> = r
                    .iter()
                    .map(|&r| amplitude(i, j, 0) * shape(0, r))
                    .collect();
                body.push_str(&format!(
                    "<PP_QIJ.{a}.{b} type=\"real\" size=\"{N}\" first_index=\"{a}\" second_index=\"{b}\">{}</PP_QIJ.{a}.{b}>\n",
                    arr(&v),
                    a = i + 1,
                    b = j + 1
                ));
            }
        }
    } else {
        for i in 0..np {
            for j in i..np {
                for l in allowed(LS[i], LS[j]) {
                    let amp = if paw && l == 0 {
                        q[i * np + j] / i0
                    } else {
                        amplitude(i, j, l)
                    };
                    let v: Vec<f64> = r.iter().map(|&r| amp * shape(l, r)).collect();
                    body.push_str(&format!(
                        "<PP_QIJL.{a}.{b}.{l} type=\"real\" size=\"{N}\" first_index=\"{a}\" second_index=\"{b}\" angular_momentum=\"{l}\">{}</PP_QIJL.{a}.{b}.{l}>\n",
                        arr(&v),
                        a = i + 1,
                        b = j + 1
                    ));
                }
            }
        }
    }
    let aug_attrs = if paw {
        format!(
            "q_with_l=\"T\" nqf=\"0\" nqlc=\"{nqlc}\" shape=\"PSQ\" cutoff_r=\"1.8\" cutoff_r_index=\"361\" augmentation_epsilon=\"1e-12\" l_max_aug=\"6\""
        )
    } else {
        format!(
            "q_with_l=\"{}\" nqf=\"{nqf}\" nqlc=\"{nqlc}\"",
            if kind == Kind::UsppT { "T" } else { "F" }
        )
    };
    let chi: Vec<String> = [0usize, 1]
        .iter()
        .map(|&l| {
            let v: Vec<f64> = r
                .iter()
                .map(|&r| r.powi(l as i32 + 1) * (-r).exp())
                .collect();
            format!(
                "<PP_CHI.{k} label=\"{k}S\" l=\"{l}\" occupation=\"{}\">{}</PP_CHI.{k}>",
                1.0 + l as f64,
                arr(&v),
                k = l + 1
            )
        })
        .collect();
    let rho: Vec<f64> = r.iter().map(|&r| 4.0 * r * r * (-r).exp()).collect();
    let mut paw_sections = String::new();
    let mut nlcc = String::new();
    if paw {
        let mut full = String::new();
        for i in 0..np {
            let ps: Vec<f64> = r.iter().map(|&r| ps_wave(i, r)).collect();
            let ae: Vec<f64> = r
                .iter()
                .map(|&r| ps_wave(i, r) + delta_wave(i, r))
                .collect();
            full.push_str(&format!(
                "<PP_AEWFC.{k} index=\"{k}\" label=\"W{k}\" l=\"{l}\">{}</PP_AEWFC.{k}>\n<PP_PSWFC.{k} index=\"{k}\" label=\"W{k}\" l=\"{l}\">{}</PP_PSWFC.{k}>\n",
                arr(&ae),
                arr(&ps),
                k = i + 1,
                l = LS[i]
            ));
        }
        let a = 4.0_f64;
        let pi = std::f64::consts::PI;
        let ae_core: Vec<f64> = r
            .iter()
            .map(|&r| 10.0 * (a / pi).powf(1.5) * (-a * r * r).exp())
            .collect();
        let vloc: Vec<f64> = r
            .iter()
            .map(|&r| {
                if r == 0.0 {
                    -40.0 / pi.sqrt()
                } else {
                    -20.0 * libm::erf(r) / r
                }
            })
            .collect();
        paw_sections = format!(
            "<PP_FULL_WFC number_of_wfc=\"{np}\">\n{full}</PP_FULL_WFC>\n<PP_PAW paw_data_format=\"2\" core_energy=\"-123.456\">\n<PP_OCCUPATIONS size=\"{np}\">2 0 1 0.5 0</PP_OCCUPATIONS>\n<PP_AE_NLCC>{}</PP_AE_NLCC>\n<PP_AE_VLOC>{}</PP_AE_VLOC>\n</PP_PAW>\n",
            arr(&ae_core),
            arr(&vloc)
        );
        let ps_core: Vec<f64> = r.iter().map(|&r| 0.5 * (-r * r).exp()).collect();
        nlcc = format!("<PP_NLCC>{}</PP_NLCC>\n", arr(&ps_core));
    }
    let (pseudo_type, us, is_paw) = if paw {
        ("PAW", "T", "T")
    } else {
        ("US", "T", "F")
    };
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<UPF version="2.0.1">
<PP_INFO>SYNTHETIC Xx test dataset; not a real pseudopotential. &input bare ampersand < and > /</PP_INFO>
<!-- synthetic -->
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic"
 element="Xx" pseudo_type="{pseudo_type}" relativistic="scalar" is_ultrasoft="{us}" is_paw="{is_paw}" is_coulomb="F"
 has_so="F" has_wfc="F" has_gipaw="F" paw_as_gipaw="F" core_correction="{core}" functional="SLA PZ"
 z_valence="11" total_psenergy="0" wfc_cutoff="30" rho_cutoff="240" l_max="3" l_max_rho="6" l_local="-1"
 mesh_size="{N}" number_of_wfc="2" number_of_proj="{np}"/>
<PP_MESH dx="0" mesh="{N}" xmin="0" rmax="10" zmesh="1"><PP_R type="real" size="{N}" units="Bohr">{r}</PP_R><PP_RAB>{rab}</PP_RAB></PP_MESH>
{nlcc}<PP_LOCAL units="Ry">{local}</PP_LOCAL>
<PP_NONLOCAL>
{betas}<PP_DIJ size="{nn}">{dij}</PP_DIJ>
<PP_AUGMENTATION {aug_attrs}>
{body}</PP_AUGMENTATION>
</PP_NONLOCAL>
<PP_PSWFC>{chi}</PP_PSWFC>
{paw_sections}<PP_RHOATOM>{rho}</PP_RHOATOM>
</UPF>
"#,
        core = if paw { "T" } else { "F" },
        r = arr(&r),
        rab = arr(&vec![H; N]),
        local = arr(&local),
        nn = np * np,
        dij = arr(&dij),
        chi = chi.join(""),
        rho = arr(&rho),
    )
}

fn scratch(name: &str) -> PathBuf {
    let base = std::env::var_os("BAANDI_TEST_TMP")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let dir = base.join(format!("uspp-s1-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

struct OracleOutput {
    sha256: String,
    status: String,
    values: BTreeMap<String, Vec<f64>>,
}
fn run_oracle(path: &Path) -> OracleOutput {
    let script =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/oracles/parse_uspp_paw_upf.py");
    let out = Command::new("python3")
        .arg("-I")
        .arg(&script)
        .arg(path)
        .output()
        .expect("python3 is required for the USPP-S1 oracle");
    let text = String::from_utf8(out.stdout).unwrap();
    let mut lines = text.lines();
    let sha256 = lines
        .next()
        .unwrap()
        .trim_start_matches("sha256 ")
        .to_string();
    let status = lines.next().unwrap_or("status none").to_string();
    let mut values = BTreeMap::new();
    for line in lines {
        let mut t = line.split_whitespace();
        let key = t.next().unwrap().to_string();
        let n: usize = t.next().unwrap().parse().unwrap();
        let v: Vec<f64> = t.map(|x| x.parse().unwrap()).collect();
        assert_eq!(v.len(), n, "{key}");
        values.insert(key, v);
    }
    OracleOutput {
        sha256,
        status,
        values,
    }
}

/// BAANDI's values under the oracle's keys.
fn baandi_values(p: &dft_upf::Pseudopotential) -> BTreeMap<String, Vec<f64>> {
    let mut m = BTreeMap::new();
    let a = p.augmentation().unwrap();
    let n = p.mesh().r().len();
    m.insert("z_valence".into(), vec![p.z_valence()]);
    m.insert("r".into(), p.mesh().r().to_vec());
    m.insert("rab".into(), p.mesh().rab().to_vec());
    m.insert("local_ha".into(), p.local_hartree().to_vec());
    m.insert("dij_ha".into(), p.dij_hartree().to_vec());
    for (i, b) in p.projectors().iter().enumerate() {
        let mut v = b.radial_times_r().to_vec();
        v.resize(n, 0.0);
        m.insert(format!("beta.{i}"), v);
    }
    m.insert("q_integrals".into(), a.q_integrals.clone());
    m.insert("q_with_l".into(), vec![if a.q_with_l { 1.0 } else { 0.0 }]);
    m.insert("nqf".into(), vec![a.nqf as f64]);
    m.insert("nqlc".into(), vec![a.nqlc as f64]);
    m.insert("r_inner".into(), a.r_inner.clone());
    m.insert("qfcoef".into(), a.qfcoef.clone());
    if let Some(mp) = &a.multipoles {
        m.insert("multipoles".into(), mp.clone());
    }
    for c in &a.qfuncl {
        m.insert(format!("qfuncl.{}.{}.{}", c.i, c.j, c.l), c.values.clone());
    }
    m.insert(
        "max_q_integral_defect".into(),
        vec![a.max_q_integral_defect],
    );
    if let Some(c) = p.core_density() {
        m.insert("ps_core".into(), c.to_vec());
    }
    if let Some(w) = p.paw() {
        if let Some(e) = w.core_energy_ha {
            m.insert("core_energy_ha".into(), vec![e]);
        }
        m.insert("raug".into(), vec![w.raug_bohr]);
        m.insert("iraug".into(), vec![w.iraug as f64]);
        m.insert("lmax_aug".into(), vec![w.lmax_aug as f64]);
        m.insert("ae_core".into(), w.ae_core_density.clone());
        m.insert("ae_core_charge".into(), vec![w.ae_core_charge]);
        if let Some(v) = &w.ae_vloc_ha {
            m.insert("ae_vloc_ha".into(), v.clone());
        }
        m.insert("occupations".into(), w.occupations.clone());
        for i in 0..w.wavefunctions.ae.len() {
            m.insert(format!("ae_wfc.{i}"), w.wavefunctions.ae[i].clone());
            m.insert(format!("ps_wfc.{i}"), w.wavefunctions.ps[i].clone());
        }
        m.insert("max_tail_defect".into(), vec![w.max_tail_defect]);
        m.insert("max_charge_defect".into(), vec![w.max_charge_defect]);
    }
    m
}

/// Max relative difference (to the array's largest magnitude); defects absolute.
fn compare(
    rust: &BTreeMap<String, Vec<f64>>,
    oracle: &BTreeMap<String, Vec<f64>>,
) -> Result<f64, String> {
    let rk: Vec<_> = rust.keys().collect();
    let ok: Vec<_> = oracle.keys().collect();
    if rk != ok {
        return Err(format!("key sets differ: {rk:?} vs {ok:?}"));
    }
    let mut worst = 0.0_f64;
    for (key, a) in rust {
        let b = &oracle[key];
        if a.len() != b.len() {
            return Err(format!("{key}: length {} vs {}", a.len(), b.len()));
        }
        let scale = if key.starts_with("max_") {
            1.0
        } else {
            b.iter()
                .fold(0.0_f64, |s, v| s.max(v.abs()))
                .max(f64::MIN_POSITIVE)
        };
        for (x, y) in a.iter().zip(b) {
            let d = (x - y).abs() / scale;
            worst = worst.max(d);
            if d > 1e-14 {
                return Err(format!("{key}: {x:e} vs {y:e} (relative {d:e})"));
            }
        }
    }
    Ok(worst)
}

#[test]
fn synthetic_round_trip_matches_independent_oracle() {
    let dir = scratch("roundtrip");
    for (name, kind, class) in [
        ("uspp_t", Kind::UsppT, PseudopotentialClass::Ultrasoft),
        ("uspp_f", Kind::UsppF, PseudopotentialClass::Ultrasoft),
        ("paw", Kind::Paw, PseudopotentialClass::Paw),
    ] {
        let text = fixture(kind);
        let path = dir.join(format!("{name}.upf"));
        std::fs::write(&path, &text).unwrap();
        let p = parse_upf_any_class(&text).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(p.class(), class);
        assert_eq!(pseudopotential_class(&text).unwrap(), class);
        let o = run_oracle(&path);
        assert!(o.status.starts_with("status ok"), "{name}: {}", o.status);
        assert_eq!(o.sha256.len(), 64);
        let worst =
            compare(&baandi_values(&p), &o.values).unwrap_or_else(|e| panic!("{name}: {e}"));
        println!(
            "{name}: {} arrays/scalars vs Python oracle, max relative difference {worst:e}",
            o.values.len()
        );
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn monopole_integral_is_exact_on_synthetic_meshes() {
    let pi = std::f64::consts::PI;
    for kind in [Kind::UsppT, Kind::UsppF, Kind::Paw] {
        let p = parse_upf_any_class(&fixture(kind)).unwrap();
        let a = p.augmentation().unwrap();
        // USPP: PP_Q is the closed form; PAW: PP_Q is the analytic partial-wave
        // charge and Q^0 = q g_0 / int g_0, so the defect is quadrature only.
        println!("max |q_ij - int Q_ij^0 dr| = {:e}", a.max_q_integral_defect);
        assert!(a.max_q_integral_defect <= 1e-11);
        let np = p.projectors().len();
        for i in 0..np {
            for j in i..np {
                if LS[i] == LS[j] {
                    let t0 = p.augmentation_transform(i, j, 0, 0.0).unwrap();
                    assert!((t0 - 4.0 * pi * a.q_integrals[i * np + j]).abs() <= 1e-10);
                }
                for l in allowed(LS[i], LS[j]).filter(|&l| l > 0) {
                    assert_eq!(p.augmentation_transform(j, i, l, 0.0).unwrap(), 0.0);
                }
            }
        }
        assert!(p.augmentation_transform(0, 2, 0, 0.0).is_err()); // s-p has no L = 0
    }
}

#[test]
fn legacy_q_with_l_false_expands_to_l_resolved_channels() {
    let p = parse_upf_any_class(&fixture(Kind::UsppF)).unwrap();
    let a = p.augmentation().unwrap();
    assert!(!a.q_with_l);
    assert_eq!((a.nqf, a.nqlc), (8, 7));
    assert_eq!(a.shape, AugmentationShape::None);
    assert_eq!(a.max_l(), 6);
    let r = p.mesh().r();
    // Expected channel count: every i <= j and allowed L.
    let expected: usize = (0..5)
        .flat_map(|i| (i..5).map(move |j| allowed(LS[i], LS[j]).count()))
        .sum();
    assert_eq!(a.qfuncl.len(), expected);
    for c in &a.qfuncl {
        let outer = amplitude(c.i, c.j, 0);
        for (k, &rk) in r.iter().enumerate() {
            let file = outer * shape(0, rk);
            if c.l == 0 {
                // The L = 0 polynomial is the expansion of the outer function.
                assert!((c.values[k] - file).abs() <= 1e-13, "L=0 r={rk}");
            } else if rk >= 0.9 {
                assert_eq!(c.values[k], file);
            } else {
                let coef: Vec<f64> = (0..8)
                    .map(|q| outer * 0.01 * (q + 1) as f64 * if q % 2 == 0 { 1.0 } else { -1.0 })
                    .collect();
                let poly: f64 = coef
                    .iter()
                    .enumerate()
                    .map(|(q, c)| c * rk.powi(2 * q as i32))
                    .sum::<f64>()
                    * rk.powi(c.l as i32 + 2);
                assert!((c.values[k] - poly).abs() <= 1e-13 * poly.abs().max(1e-3));
            }
        }
    }
    assert!(a.max_inner_join_defect > 0.0);
    // Symmetric channel lookup.
    assert!(a.channel(4, 3, 1).is_some() && a.channel(3, 4, 1).is_some());
}

#[test]
fn paw_metadata_and_conversions() {
    let p = parse_upf_any_class(&fixture(Kind::Paw)).unwrap();
    let w = p.paw().unwrap();
    assert_eq!(w.core_energy_ha, Some(-61.728));
    assert_eq!((w.iraug, w.lmax_aug, w.raug_bohr), (361, 6, 1.8));
    assert_eq!(w.data_format.as_deref(), Some("2"));
    assert_eq!(w.max_tail_defect, 0.0);
    // Mesh Simpson (h = 0.005) against the fine analytic reference: the
    // defect is the O(h^4) quadrature error of this fixture, far below the
    // reader's 1e-4 tolerance (measured 6.5e-9).
    println!("PAW charge identity defect {:e}", w.max_charge_defect);
    assert!(w.max_charge_defect <= 1e-8, "{:e}", w.max_charge_defect);
    assert!(
        (w.ae_core_charge - 10.0).abs() <= 1e-10,
        "{}",
        w.ae_core_charge
    );
    assert_eq!(w.occupations, vec![2.0, 0.0, 1.0, 0.5, 0.0]);
    assert_eq!(p.augmentation().unwrap().shape, AugmentationShape::Psq);
    assert!(p.core_density().is_some());
    assert_eq!(p.raw().header.wfc_cutoff, 30.0);
    assert_eq!(p.raw().local.values[5], 2.0 * p.local_hartree()[5]);
    assert_eq!(p.projectors().len(), 5);
    assert_eq!(p.atomic_wavefunctions().unwrap().len(), 2);
}

#[test]
fn nc_files_delegate_bit_identically_and_parse_upf_stays_nc_only() {
    let text = common::fixture();
    let a = parse_upf(&text).unwrap();
    let b = parse_upf_any_class(&text).unwrap();
    assert_eq!(a.class(), PseudopotentialClass::NormConserving);
    assert_eq!(b.class(), PseudopotentialClass::NormConserving);
    assert!(b.augmentation().is_none() && b.paw().is_none());
    assert_eq!(a.raw(), b.raw());
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(a.local_hartree()), bits(b.local_hartree()));
    assert_eq!(bits(a.dij_hartree()), bits(b.dij_hartree()));
    for (x, y) in a.projectors().iter().zip(b.projectors()) {
        assert_eq!(bits(x.radial_times_r()), bits(y.radial_times_r()));
    }
    // Fail closed: the NC entry point rejects every augmented file.
    for kind in [Kind::UsppT, Kind::UsppF, Kind::Paw] {
        assert!(parse_upf(&fixture(kind)).is_err());
        let plain_info = fixture(kind).replace(" &input bare ampersand < and > /", "");
        assert!(matches!(
            parse_upf(&plain_info),
            Err(UpfError::Unsupported(_))
        ));
    }
}

fn unsupported(text: &str) -> UnsupportedFeature {
    match parse_upf_any_class(text) {
        Err(UpfError::UnsupportedFeature(f)) => f,
        other => panic!("expected a named rejection, got {other:?}"),
    }
}
fn invalid(text: &str) -> String {
    match parse_upf_any_class(text) {
        Err(e @ (UpfError::Invalid { .. } | UpfError::Missing(_) | UpfError::NonSymmetricD)) => {
            e.to_string()
        }
        other => panic!(
            "expected an invalid-file error, got {:?}",
            other.map(|p| p.class())
        ),
    }
}

#[test]
fn named_rejections() {
    let us = fixture(Kind::UsppT);
    let paw = fixture(Kind::Paw);
    use UnsupportedFeature as U;
    // UPF v1: no <UPF> root.
    assert_eq!(
        unsupported("<PP_INFO>\nold\n</PP_INFO>\n<PP_HEADER>\n 0 Version\n</PP_HEADER>"),
        U::UpfVersion("1".into())
    );
    assert_eq!(
        unsupported(&us.replace("<UPF version=\"2.0.1\">", "<UPF version=\"3.0\">")),
        U::UpfVersion("3.0".into())
    );
    for text in [&us, &paw] {
        assert_eq!(
            unsupported(&text.replace("has_so=\"F\"", "has_so=\"T\"")),
            U::SpinOrbit
        );
        assert_eq!(
            unsupported(&text.replace("relativistic=\"scalar\"", "relativistic=\"full\"")),
            U::FullyRelativistic
        );
        assert_eq!(
            unsupported(&text.replace("has_gipaw=\"F\"", "has_gipaw=\"T\"")),
            U::Gipaw
        );
        assert_eq!(
            unsupported(&text.replace("paw_as_gipaw=\"F\"", "paw_as_gipaw=\"T\"")),
            U::PawAsGipaw
        );
        assert_eq!(
            unsupported(&text.replace("is_coulomb=\"F\"", "is_coulomb=\"T\"")),
            U::BareCoulomb
        );
        assert_eq!(
            unsupported(&text.replace("<PP_RHOATOM>", "<PP_GIPAW/><PP_RHOATOM>")),
            U::Gipaw
        );
        assert_eq!(
            unsupported(&text.replace("<PP_RHOATOM>", "<PP_SPIN_ORB/><PP_RHOATOM>")),
            U::SpinOrbit
        );
        assert_eq!(
            unsupported(&text.replace("<PP_RHOATOM>", "<PP_SEMILOCAL/><PP_RHOATOM>")),
            U::Section("PP_SEMILOCAL".into())
        );
        assert_eq!(
            unsupported(&text.replace(
                "angular_momentum=\"3\" cutoff",
                "angular_momentum=\"4\" cutoff"
            )),
            U::ProjectorAngularMomentum(4)
        );
        assert_eq!(
            unsupported(&text.replace("<PP_LOCAL units=\"Ry\">", "<PP_LOCAL units=\"Ha\">")),
            U::Units {
                section: "PP_LOCAL".into(),
                units: "Ha".into()
            }
        );
        assert_eq!(
            unsupported(&text.replace("<PP_Q ", "<PP_QEXTRA/><PP_Q ")),
            U::Section("PP_QEXTRA".into())
        );
    }
    assert_eq!(
        unsupported(&paw.replace("shape=\"PSQ\"", "shape=\"HAT\"")),
        U::AugmentationShape("HAT".into())
    );
    assert_eq!(
        unsupported(&us.replace("nqlc=\"7\"", "nqlc=\"7\" shape=\"WIGGLE\"")),
        U::AugmentationShape("WIGGLE".into())
    );
    assert_eq!(
        unsupported(&paw.replace("<PP_AEWFC.1 ", "<PP_AEWFC_REL.1/><PP_AEWFC.1 ")),
        U::FullyRelativistic
    );
    assert_eq!(
        unsupported(&paw.replace("<PP_OCCUPATIONS", "<PP_KDIFF/><PP_OCCUPATIONS")),
        U::Section("PP_KDIFF".into())
    );
    // Codes are stable.
    assert_eq!(U::SpinOrbit.code(), "spin_orbit");
    assert_eq!(U::ProjectorAngularMomentum(4).code(), "projector_l");
}

#[test]
fn header_flag_and_section_consistency() {
    let us = fixture(Kind::UsppT);
    let paw = fixture(Kind::Paw);
    for (text, what) in [
        (
            us.replace("is_paw=\"F\"", "is_paw=\"T\""),
            "USPP with is_paw",
        ),
        (
            us.replace("is_ultrasoft=\"T\"", "is_ultrasoft=\"F\""),
            "US without is_ultrasoft",
        ),
        (
            us.replace("pseudo_type=\"US\"", "pseudo_type=\"NC\""),
            "NC with augmentation",
        ),
        (
            paw.replace("is_paw=\"T\"", "is_paw=\"F\""),
            "PAW without is_paw",
        ),
        (
            paw.replace("pseudo_type=\"PAW\"", "pseudo_type=\"US\""),
            "US with PP_PAW",
        ),
        (
            us.replace("<PP_AUGMENTATION ", "<PP_X ")
                .replace("</PP_AUGMENTATION>", "</PP_X>"),
            "US without PP_AUGMENTATION",
        ),
    ] {
        let e = invalid(&text);
        assert!(
            e.contains("PP_HEADER") || e.contains("inconsistent"),
            "{what}: {e}"
        );
    }
    // Array-level validation.
    let np = 5;
    let qs = |text: &str| {
        let start = text.find("<PP_Q ").unwrap();
        let body = text[start..].find('>').unwrap() + start + 1;
        let end = text[body..].find("</PP_Q>").unwrap() + body;
        (body, end)
    };
    let (b, e) = qs(&us);
    let mut q: Vec<f64> = us[b..e]
        .split_whitespace()
        .map(|t| t.parse().unwrap())
        .collect();
    let mut nonsym = q.clone();
    nonsym[1] += 1e-9;
    assert!(invalid(&format!("{}{}{}", &us[..b], arr(&nonsym), &us[e..])).contains("symmetric"));
    let mut cross = q.clone();
    cross[2] = 1e-3; // (0, 2) is s-p
    cross[2 * np] = 1e-3;
    assert!(invalid(&format!("{}{}{}", &us[..b], arr(&cross), &us[e..])).contains("angular"));
    q[0] += 2e-5; // monopole defect above 1e-5
    assert!(invalid(&format!("{}{}{}", &us[..b], arr(&q), &us[e..])).contains("monopole"));
    // PAW tail: perturb an AE partial wave beyond r_aug.
    let tag = "<PP_AEWFC.1 index=\"1\" label=\"W1\" l=\"0\">";
    let s = paw.find(tag).unwrap() + tag.len();
    let e2 = paw[s..].find("</PP_AEWFC.1>").unwrap() + s;
    let mut ae: Vec<f64> = paw[s..e2]
        .split_whitespace()
        .map(|t| t.parse().unwrap())
        .collect();
    ae[1000] += 1e-4;
    assert!(invalid(&format!("{}{}{}", &paw[..s], arr(&ae), &paw[e2..])).contains("beyond r_aug"));
    // Missing required PAW arrays.
    let no_core = {
        let s = paw.find("<PP_AE_NLCC>").unwrap();
        let e = paw.find("</PP_AE_NLCC>").unwrap() + "</PP_AE_NLCC>".len();
        format!("{}{}", &paw[..s], &paw[e..])
    };
    assert!(invalid(&no_core).contains("PP_AE_NLCC"));
    let no_ps3 = {
        let s = paw.find("<PP_PSWFC.3 ").unwrap();
        let e = paw.find("</PP_PSWFC.3>").unwrap() + "</PP_PSWFC.3>".len();
        format!("{}{}", &paw[..s], &paw[e..])
    };
    assert!(invalid(&no_ps3).contains("PP_PSWFC.3"));
    // Missing a q_with_l channel.
    let s = us.find("<PP_QIJL.1.1.0 ").unwrap();
    let e = us.find("</PP_QIJL.1.1.0>").unwrap() + "</PP_QIJL.1.1.0>".len();
    assert!(invalid(&format!("{}{}", &us[..s], &us[e..])).contains("PP_QIJL.1.1.0"));
    // Forbidden L by the selection rules (s-s pair, L = 2).
    let forbidden = us.replace("PP_QIJL.1.1.0", "PP_QIJL.1.1.2").replacen(
        "first_index=\"1\" second_index=\"1\" angular_momentum=\"0\"",
        "first_index=\"1\" second_index=\"1\" angular_momentum=\"2\"",
        1,
    );
    assert!(invalid(&forbidden).contains("selection"));
}

/// dev08 real-dataset reader sweep (design 11.1 item 4). Never commit the
/// files. Run:
///   BAANDI_UPF_SWEEP_DIR=/path/to/upf cargo test --release -p dft-upf \
///     --test uspp_paw_parser -- --ignored --nocapture real_dataset_sweep
/// Every *.upf/*.UPF below the directory (recursive) is parsed by BAANDI and
/// by the Python oracle; one line per file records SHA-256, class, status and
/// the defects. Assertions: the two readers agree on accept/reject (and on the
/// named code), accepted files agree within 1e-14 and satisfy the defect
/// tolerances (the reader enforces them).
#[test]
#[ignore = "needs real UPF files (BAANDI_UPF_SWEEP_DIR); dev08 sweep"]
fn real_dataset_sweep() {
    let dir = PathBuf::from(std::env::var("BAANDI_UPF_SWEEP_DIR").expect("BAANDI_UPF_SWEEP_DIR"));
    let mut files = Vec::new();
    let mut stack = vec![dir];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x.eq_ignore_ascii_case("upf")) {
                files.push(p);
            }
        }
    }
    files.sort();
    let mut failures = Vec::new();
    for path in &files {
        let text = std::fs::read_to_string(path).unwrap_or_default();
        let rust = parse_upf_any_class(&text);
        let o = run_oracle(path);
        let name = path.display();
        let line = match &rust {
            Ok(p) if p.class() == PseudopotentialClass::NormConserving => {
                "NC (not swept by the oracle)".to_string()
            }
            Ok(p) => {
                let a = p.augmentation().unwrap();
                let paw = p.paw().map_or(String::new(), |w| {
                    format!(
                        " tail={:.2e} charge={:.2e} multipole={:.2e} ae_core_charge={:.6} z_valence={} core_energy_ha={:?}",
                        w.max_tail_defect,
                        w.max_charge_defect,
                        w.max_multipole_defect,
                        w.ae_core_charge,
                        p.z_valence(),
                        w.core_energy_ha
                    )
                });
                let verdict = if o.status.starts_with("status ok") {
                    match compare(&baandi_values(p), &o.values) {
                        Ok(d) => format!("AGREE max_rel={d:.2e}"),
                        Err(e) => {
                            failures.push(format!("{name}: values differ: {e}"));
                            format!("DIFFER {e}")
                        }
                    }
                } else {
                    failures.push(format!("{name}: BAANDI parsed, oracle {}", o.status));
                    "DISAGREE".into()
                };
                format!(
                    "{} np={} q_with_l={} nqf={} nqlc={} shape={} q_defect={:.2e} join={:.2e}{paw} {verdict}",
                    p.class().name(),
                    p.projectors().len(),
                    a.q_with_l,
                    a.nqf,
                    a.nqlc,
                    a.shape.name(),
                    a.max_q_integral_defect,
                    a.max_inner_join_defect
                )
            }
            Err(UpfError::UnsupportedFeature(f)) => {
                if !o
                    .status
                    .starts_with(&format!("status rejected {}", f.code()))
                {
                    failures.push(format!(
                        "{name}: BAANDI rejects {} , oracle {}",
                        f.code(),
                        o.status
                    ));
                }
                format!("REJECTED {} ({f})", f.code())
            }
            Err(e) => {
                if o.status.starts_with("status ok") {
                    failures.push(format!("{name}: BAANDI error {e}, oracle parsed"));
                }
                format!("ERROR {e} | oracle {}", o.status)
            }
        };
        println!("{} {name} {line}", o.sha256);
    }
    println!("{} files, {} disagreements", files.len(), failures.len());
    assert!(failures.is_empty(), "{failures:#?}");
}
