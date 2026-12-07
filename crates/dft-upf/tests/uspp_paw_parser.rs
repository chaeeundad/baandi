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
    m.insert(
        "gipaw_data_ignored".into(),
        vec![if a.gipaw_data_ignored { 1.0 } else { 0.0 }],
    );
    if let Some(w) = a.monopole_defect_warning {
        m.insert("monopole_defect_warning".into(), vec![w]);
    }
    if let Some(c) = p.core_density() {
        m.insert("ps_core".into(), c.to_vec());
    }
    if let Some(w) = p.paw() {
        if let Some(e) = w.core_energy_ha {
            m.insert("core_energy_ha".into(), vec![e]);
        }
        m.insert("raug".into(), vec![w.raug_bohr]);
        m.insert(
            "raug_from_index".into(),
            vec![if w.raug_from_index { 1.0 } else { 0.0 }],
        );
        m.insert("tail_check_radius".into(), vec![w.tail_check_radius_bohr]);
        m.insert("q_support_index".into(), vec![w.q_support_index as f64]);
        m.insert(
            "ae_ps_support_index".into(),
            vec![w.ae_ps_support_index as f64],
        );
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
    // UPF v1 (no <UPF> root) is read since 2026-12-01; a truncated v1 header
    // is invalid, and a v1 type other than NC/US is a named rejection.
    assert!(matches!(
        parse_upf_any_class("<PP_INFO>\nold\n</PP_INFO>\n<PP_HEADER>\n 0 Version\n</PP_HEADER>"),
        Err(UpfError::Invalid { .. })
    ));
    assert!(matches!(
        unsupported(
            &v1_pair(true)
                .0
                .replace("   US     Ultrasoft", "   PAW    PAW dataset")
        ),
        U::Section(_)
    ));
    assert_eq!(
        unsupported(&v1_pair(true).0.replace(
            "</PP_RHOATOM>",
            "</PP_RHOATOM>\n<PP_ADDINFO>\n</PP_ADDINFO>"
        )),
        U::SpinOrbit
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
        // GIPAW data is ignored for USPP/PAW (2026-12-01), recorded in the data.
        for flagged in [
            text.replace("has_gipaw=\"F\"", "has_gipaw=\"T\""),
            text.replace("paw_as_gipaw=\"F\"", "paw_as_gipaw=\"T\""),
            text.replace("<PP_RHOATOM>", "<PP_GIPAW/><PP_RHOATOM>"),
        ] {
            let p = parse_upf_any_class(&flagged).unwrap();
            assert!(p.augmentation().unwrap().gipaw_data_ignored);
        }
        assert!(
            !parse_upf_any_class(text)
                .unwrap()
                .augmentation()
                .unwrap()
                .gipaw_data_ignored
        );
        assert_eq!(
            unsupported(&text.replace("is_coulomb=\"F\"", "is_coulomb=\"T\"")),
            U::BareCoulomb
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
    // NC files keep the GIPAW rejection.
    let nc = common::fixture();
    assert_eq!(
        unsupported(&nc.replace("has_gipaw=\"F\"", "has_gipaw=\"T\"")),
        U::Gipaw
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
    // Monopole defect (owner decision 2026-12-01): 2e-5 reads with a recorded
    // warning (also in the oracle); 2e-3 is the corrupt-file rejection.
    let mut warn = q.clone();
    warn[0] += 2e-5;
    let warn_text = format!("{}{}{}", &us[..b], arr(&warn), &us[e..]);
    let p = parse_upf_any_class(&warn_text).unwrap();
    let w = p.augmentation().unwrap().monopole_defect_warning.unwrap();
    assert!((w - 2e-5).abs() < 1e-9, "{w:e}");
    assert!(
        parse_upf_any_class(&us)
            .unwrap()
            .augmentation()
            .unwrap()
            .monopole_defect_warning
            .is_none()
    );
    let dir = scratch("monopole");
    let path = dir.join("warn.upf");
    std::fs::write(&path, &warn_text).unwrap();
    let o = run_oracle(&path);
    assert!(o.status.starts_with("status ok"), "{}", o.status);
    compare(&baandi_values(&p), &o.values).unwrap();
    q[0] += 2e-3;
    let corrupt = format!("{}{}{}", &us[..b], arr(&q), &us[e..]);
    assert!(matches!(
        parse_upf_any_class(&corrupt),
        Err(UpfError::CorruptAugmentation { defect }) if defect > 1e-3
    ));
    std::fs::write(&path, &corrupt).unwrap();
    assert!(run_oracle(&path).status.contains("corrupt"));
    std::fs::remove_dir_all(dir).unwrap();
    // PAW tail: perturb an AE partial wave beyond r_aug.
    let tag = "<PP_AEWFC.1 index=\"1\" label=\"W1\" l=\"0\">";
    let s = paw.find(tag).unwrap() + tag.len();
    let e2 = paw[s..].find("</PP_AEWFC.1>").unwrap() + s;
    let mut ae: Vec<f64> = paw[s..e2]
        .split_whitespace()
        .map(|t| t.parse().unwrap())
        .collect();
    ae[1000] += 1e-4;
    assert!(
        invalid(&format!("{}{}{}", &paw[..s], arr(&ae), &paw[e2..]))
            .contains("beyond r_aug / rcutus")
    );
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

fn lines4(v: &[String]) -> String {
    v.chunks(4)
        .map(|c| c.join(" "))
        .collect::<Vec<_>>()
        .join("\n")
}
fn fmt(v: &[f64]) -> Vec<String> {
    v.iter().map(|x| format!("{x:.17e}")).collect()
}

/// A synthetic UPF v1 file and the equivalent UPF v2 document written by hand
/// with the same numeric tokens. NC: projectors l = 0, 1 with NLCC; USPP:
/// l = 0, 0, 1, 2, nqf = 8, nqlc = 5 (q_with_l = F). SYNTHETIC "Xx" data.
fn v1_pair(ultrasoft: bool) -> (String, String) {
    let n = 1201;
    let h = 0.005;
    let r: Vec<f64> = (0..n).map(|i| i as f64 * h).collect();
    let ls: Vec<usize> = if ultrasoft {
        vec![0, 0, 1, 2]
    } else {
        vec![0, 1]
    };
    let np = ls.len();
    let lmax = *ls.iter().max().unwrap();
    let nqlc = 2 * lmax + 1;
    let nqf = 8;
    let kk = 801;
    let rs = fmt(&r);
    let rab = fmt(&vec![h; n]);
    let local = fmt(&r
        .iter()
        .map(|&x| -6.0 / (x * x + 1.0).sqrt())
        .collect::<Vec<_>>());
    let nlcc = fmt(&r.iter().map(|&x| 0.3 * (-x * x).exp()).collect::<Vec<_>>());
    let rho = fmt(&r
        .iter()
        .map(|&x| 3.0 * x * x * (-x).exp())
        .collect::<Vec<_>>());
    let betas: Vec<Vec<String>> = ls
        .iter()
        .enumerate()
        .map(|(i, &l)| {
            fmt(&r[..kk]
                .iter()
                .map(|&x| x.powi(l as i32 + 1) * (-x * x / (i + 1) as f64).exp() * (4.0 - x))
                .collect::<Vec<_>>())
        })
        .collect();
    let mut dij = vec![0.0; np * np];
    for i in 0..np {
        dij[i * np + i] = 1.0 + i as f64;
        for j in 0..np {
            if i != j && ls[i] == ls[j] {
                dij[i * np + j] = 0.25;
            }
        }
    }
    let chis: Vec<(String, usize, String, Vec<String>)> =
        [(0usize, "1S", "2.00"), (1, "2P", "1.00")]
            .iter()
            .map(|&(l, label, occ)| {
                (
                    label.to_string(),
                    l,
                    occ.to_string(),
                    fmt(&r
                        .iter()
                        .map(|&x| x.powi(l as i32 + 1) * (-x).exp())
                        .collect::<Vec<_>>()),
                )
            })
            .collect();
    let functional = "SLA  PW   PBX  PBC";
    let mut v1 = format!(
        "<PP_INFO>\n  SYNTHETIC v1 test dataset, not a real pseudopotential. &input r<rc\n</PP_INFO>\n<PP_HEADER>\n   0                   Version Number\n  Xx                   Element\n   {}\n    {}                  Nonlinear Core Correction\n {functional:<20}   PBE  Exchange-Correlation functional\n    3.00000000000      Z valence\n  -10.0000000000      Total energy\n    25.0000000    200.0000000 Suggested cutoff for wfc and rho\n    {lmax}                  Max angular momentum component\n  {n}                  Number of points in mesh\n    2    {np}             Number of Wavefunctions, Number of Projectors\n Wavefunctions         nl  l   occ\n                       1S  0  2.00\n                       2P  1  1.00\n</PP_HEADER>\n",
        if ultrasoft {
            "US     Ultrasoft pseudopotential"
        } else {
            "NC     Norm - Conserving pseudopotential"
        },
        if ultrasoft { "F" } else { "T" },
    );
    v1.push_str(&format!(
        "<PP_MESH>\n  <PP_R>\n{}\n  </PP_R>\n  <PP_RAB>\n{}\n  </PP_RAB>\n</PP_MESH>\n",
        lines4(&rs),
        lines4(&rab)
    ));
    if !ultrasoft {
        v1.push_str(&format!("<PP_NLCC>\n{}\n</PP_NLCC>\n", lines4(&nlcc)));
    }
    v1.push_str(&format!(
        "<PP_LOCAL>\n{}\n</PP_LOCAL>\n<PP_NONLOCAL>\n",
        lines4(&local)
    ));
    let mut v2_betas = String::new();
    for (i, b) in betas.iter().enumerate() {
        let trailer = if i == 0 {
            "\n    1.50000000000    1.70000000000"
        } else {
            ""
        };
        v1.push_str(&format!(
            "  <PP_BETA>\n    {}    {}             Beta    L\n   {kk}\n{}{trailer}\n  </PP_BETA>\n",
            i + 1,
            ls[i],
            lines4(b)
        ));
        let radii = if i == 0 {
            " cutoff_radius=\"1.50000000000\" ultrasoft_cutoff_radius=\"1.70000000000\""
        } else {
            ""
        };
        v2_betas.push_str(&format!(
            "<PP_BETA.{k} index=\"{k}\" angular_momentum=\"{}\" cutoff_radius_index=\"{kk}\"{radii}>{}</PP_BETA.{k}>\n",
            ls[i],
            b.join(" "),
            k = i + 1
        ));
    }
    let nonzero: Vec<(usize, usize)> = (0..np)
        .flat_map(|i| (i..np).map(move |j| (i, j)))
        .filter(|&(i, j)| dij[i * np + j] != 0.0)
        .collect();
    v1.push_str(&format!(
        "  <PP_DIJ>\n    {}    Number of nonzero Dij\n",
        nonzero.len()
    ));
    for &(i, j) in &nonzero {
        v1.push_str(&format!(
            "    {}    {}  {:.17e}\n",
            i + 1,
            j + 1,
            dij[i * np + j]
        ));
    }
    v1.push_str("  </PP_DIJ>\n");
    let mut v2_aug = String::new();
    if ultrasoft {
        let rc = RC;
        let outer = |i: usize, j: usize, x: f64| amplitude(i, j, 0) * shape(0, x);
        let qint = |i: usize, j: usize| {
            if ls[i] == ls[j] {
                amplitude(i, j, 0) * shape0_integral()
            } else {
                0.0
            }
        };
        let coef = |i: usize, j: usize, l: usize, k: usize| -> f64 {
            let b = amplitude(i, j, 0);
            if l == 0 {
                if k <= 4 {
                    b * binom(4, k)
                        * if k.is_multiple_of(2) { 1.0 } else { -1.0 }
                        * rc.powi(2 * (4 - k) as i32)
                } else {
                    0.0
                }
            } else {
                b * 0.01 * (k + 1) as f64 * if k.is_multiple_of(2) { 1.0 } else { -1.0 }
            }
        };
        let rinner: Vec<f64> = (0..nqlc).map(|l| if l == 0 { 1.0 } else { 0.9 }).collect();
        v1.push_str(&format!(
            "  <PP_QIJ>\n    {nqf}     nqf. If not zero, Qij's inside rinner are computed using qfcoef's\n    <PP_RINNER>\n"
        ));
        for (l, ri) in rinner.iter().enumerate() {
            v1.push_str(&format!("      {}   {ri:.17e}\n", l + 1));
        }
        v1.push_str("    </PP_RINNER>\n");
        let mut q = vec![0.0; np * np];
        let mut qf = vec![0.0; nqf * nqlc * np * np];
        let mut v2_qij = String::new();
        for i in 0..np {
            for j in i..np {
                q[i * np + j] = qint(i, j);
                q[j * np + i] = qint(i, j);
                let vals = fmt(&r.iter().map(|&x| outer(i, j, x)).collect::<Vec<_>>());
                let cs: Vec<f64> = (0..nqlc)
                    .flat_map(|l| (0..nqf).map(move |k| (l, k)))
                    .map(|(l, k)| coef(i, j, l, k))
                    .collect();
                for l in 0..nqlc {
                    for k in 0..nqf {
                        qf[k + nqf * (l + nqlc * (i + np * j))] = coef(i, j, l, k);
                        qf[k + nqf * (l + nqlc * (j + np * i))] = coef(i, j, l, k);
                    }
                }
                v1.push_str(&format!(
                    "    {}    {}    {}       i  j  (l(j))\n  {:.17e}  Q_int\n{}\n    <PP_QFCOEF>\n{}\n    </PP_QFCOEF>\n",
                    i + 1,
                    j + 1,
                    ls[j],
                    qint(i, j),
                    lines4(&vals),
                    lines4(&fmt(&cs))
                ));
                v2_qij.push_str(&format!(
                    "<PP_QIJ.{a}.{b}>{}</PP_QIJ.{a}.{b}>\n",
                    vals.join(" "),
                    a = i + 1,
                    b = j + 1
                ));
            }
        }
        v1.push_str("  </PP_QIJ>\n");
        v2_aug = format!(
            "<PP_AUGMENTATION q_with_l=\"F\" nqf=\"{nqf}\" nqlc=\"{nqlc}\"><PP_Q>{}</PP_Q><PP_QFCOEF>{}</PP_QFCOEF><PP_RINNER>{}</PP_RINNER>\n{v2_qij}</PP_AUGMENTATION>\n",
            fmt(&q).join(" "),
            fmt(&qf).join(" "),
            fmt(&rinner).join(" ")
        );
    }
    v1.push_str("</PP_NONLOCAL>\n<PP_PSWFC>\n");
    let mut v2_chi = String::new();
    for (k, (label, l, occ, vals)) in chis.iter().enumerate() {
        v1.push_str(&format!(
            "   {label}    {l}  {occ}          Wavefunction\n{}\n",
            lines4(vals)
        ));
        v2_chi.push_str(&format!(
            "<PP_CHI.{n} label=\"{label}\" l=\"{l}\" occupation=\"{occ}\">{}</PP_CHI.{n}>",
            vals.join(" "),
            n = k + 1
        ));
    }
    v1.push_str(&format!(
        "</PP_PSWFC>\n<PP_RHOATOM>\n{}\n</PP_RHOATOM>\n",
        lines4(&rho)
    ));
    let v2 = format!(
        r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC v2 twin</PP_INFO>
<PP_HEADER generated="g" author="a" date="d" comment="c" element="Xx" pseudo_type="{pt}" relativistic="scalar" is_ultrasoft="{us}" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="{cc}" functional="{functional}" z_valence="3.00000000000" total_psenergy="-10.0000000000" wfc_cutoff="25.0000000" rho_cutoff="200.0000000" l_max="{lmax}" l_max_rho="{lr}" l_local="-1" mesh_size="{n}" number_of_wfc="2" number_of_proj="{np}"/>
<PP_MESH mesh="{n}"><PP_R>{r}</PP_R><PP_RAB>{rab}</PP_RAB></PP_MESH>
{nlcc}<PP_LOCAL>{local}</PP_LOCAL><PP_NONLOCAL>{v2_betas}<PP_DIJ>{dij}</PP_DIJ>{v2_aug}</PP_NONLOCAL>
<PP_PSWFC>{v2_chi}</PP_PSWFC><PP_RHOATOM>{rho}</PP_RHOATOM></UPF>"#,
        pt = if ultrasoft { "US" } else { "NC" },
        us = if ultrasoft { "T" } else { "F" },
        cc = if ultrasoft { "F" } else { "T" },
        lr = 2 * lmax,
        r = rs.join(" "),
        rab = rab.join(" "),
        nlcc = if ultrasoft {
            String::new()
        } else {
            format!("<PP_NLCC>{}</PP_NLCC>", nlcc.join(" "))
        },
        local = local.join(" "),
        dij = fmt(&dij).join(" "),
        rho = rho.join(" "),
    );
    (v1, v2)
}

fn assert_same_numbers(a: &dft_upf::Pseudopotential, b: &dft_upf::Pseudopotential) {
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(a.class(), b.class());
    assert_eq!(a.element(), b.element());
    assert_eq!(a.functional(), b.functional());
    assert_eq!(a.z_valence().to_bits(), b.z_valence().to_bits());
    assert_eq!(bits(a.mesh().r()), bits(b.mesh().r()));
    assert_eq!(bits(a.mesh().rab()), bits(b.mesh().rab()));
    assert_eq!(bits(a.local_hartree()), bits(b.local_hartree()));
    assert_eq!(bits(a.dij_hartree()), bits(b.dij_hartree()));
    assert_eq!(a.core_density().map(bits), b.core_density().map(bits));
    assert_eq!(a.projectors().len(), b.projectors().len());
    for (x, y) in a.projectors().iter().zip(b.projectors()) {
        assert_eq!(x.l(), y.l());
        assert_eq!(x.declared_cutoff_index(), y.declared_cutoff_index());
        assert_eq!(bits(x.radial_times_r()), bits(y.radial_times_r()));
    }
    let (wa, wb) = (
        a.atomic_wavefunctions().unwrap(),
        b.atomic_wavefunctions().unwrap(),
    );
    assert_eq!(wa.len(), wb.len());
    for (x, y) in wa.iter().zip(wb) {
        assert_eq!((x.l, x.occupation, &x.label), (y.l, y.occupation, &y.label));
        assert_eq!(bits(&x.radial_times_r), bits(&y.radial_times_r));
    }
    assert_eq!(bits(&a.raw().rhoatom.values), bits(&b.raw().rhoatom.values));
    assert_eq!(a.raw().header.wfc_cutoff, b.raw().header.wfc_cutoff);
    assert_eq!(a.raw().nonlocal, b.raw().nonlocal);
}

#[test]
fn upf_v1_nc_reads_as_the_equivalent_v2_file() {
    let (v1, v2) = v1_pair(false);
    let a = parse_upf(&v1).unwrap();
    let b = parse_upf(&v2).unwrap();
    assert_same_numbers(&a, &b);
    assert_eq!(a.class(), PseudopotentialClass::NormConserving);
    assert!(a.core_density().is_some());
    assert_eq!(a.functional(), "SLA  PW   PBX  PBC");
    // The any-class reader and the header classification agree.
    assert_same_numbers(&parse_upf_any_class(&v1).unwrap(), &b);
    assert_eq!(
        pseudopotential_class(&v1).unwrap(),
        PseudopotentialClass::NormConserving
    );
    let facts = dft_upf::header_facts(&v1).unwrap();
    assert!(facts.blockers.is_empty(), "{:?}", facts.blockers);
}

#[test]
fn upf_v1_uspp_reads_as_the_equivalent_v2_file_and_matches_the_oracle() {
    let (v1, v2) = v1_pair(true);
    let a = parse_upf_any_class(&v1).unwrap();
    let b = parse_upf_any_class(&v2).unwrap();
    assert_same_numbers(&a, &b);
    assert_eq!(a.class(), PseudopotentialClass::Ultrasoft);
    let (va, vb) = (baandi_values(&a), baandi_values(&b));
    assert_eq!(compare(&va, &vb).unwrap(), 0.0);
    let aug = a.augmentation().unwrap();
    assert!(!aug.q_with_l && aug.nqf == 8 && aug.nqlc == 5);
    assert!(
        aug.max_q_integral_defect <= 1e-11,
        "{:e}",
        aug.max_q_integral_defect
    );
    // L = 0 replacement reproduces the outer function: no jump there; L > 0
    // channels use arbitrary coefficients, so the join diagnostic is nonzero.
    assert!(aug.max_inner_join_defect > 0.0);
    let p = a.projectors();
    assert_eq!(a.raw().nonlocal.betas.len(), 4);
    assert_eq!(p[0].declared_cutoff_index(), 801);
    assert_eq!(
        pseudopotential_class(&v1).unwrap(),
        PseudopotentialClass::Ultrasoft
    );
    // The NC entry point rejects the v1 ultrasoft file.
    assert!(matches!(parse_upf(&v1), Err(UpfError::Unsupported(_))));
    // Independent Python v1 reader.
    let dir = scratch("v1");
    let path = dir.join("v1_us.upf");
    std::fs::write(&path, &v1).unwrap();
    let o = run_oracle(&path);
    assert!(o.status.starts_with("status ok"), "{}", o.status);
    let worst = compare(&va, &o.values).unwrap();
    println!("UPF v1 USPP vs Python oracle: max relative difference {worst:e}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn gipaw_flagged_paw_is_read_with_gipaw_ignored() {
    // Standard ld1 PAW header: has_gipaw and paw_as_gipaw true, scalar.
    let plain = fixture(Kind::Paw);
    let flagged = plain
        .replace("has_gipaw=\"F\" paw_as_gipaw=\"F\"", "has_gipaw=\"true\" paw_as_gipaw=\"true\"")
        .replace(
            "<PP_RHOATOM>",
            "<PP_GIPAW gipaw_data_format=\"2\"><PP_GIPAW_CORE_ORBITALS number_of_core_orbitals=\"1\"><PP_GIPAW_CORE_ORBITAL.1 index=\"1\" label=\"1S\" n=\"1\" l=\"0\">1 2 3</PP_GIPAW_CORE_ORBITAL.1></PP_GIPAW_CORE_ORBITALS></PP_GIPAW>\n<PP_RHOATOM>",
        );
    assert_ne!(plain, flagged);
    let a = parse_upf_any_class(&flagged).unwrap();
    let b = parse_upf_any_class(&plain).unwrap();
    assert_eq!(a.class(), PseudopotentialClass::Paw);
    assert!(a.augmentation().unwrap().gipaw_data_ignored);
    let (mut va, vb) = (baandi_values(&a), baandi_values(&b));
    assert_eq!(va.remove("gipaw_data_ignored"), Some(vec![1.0]));
    let mut vb2 = vb.clone();
    vb2.remove("gipaw_data_ignored");
    assert_eq!(compare(&va, &vb2).unwrap(), 0.0);
    // Spin-orbit stays rejected.
    assert_eq!(
        unsupported(&flagged.replace("has_so=\"F\"", "has_so=\"T\"")),
        UnsupportedFeature::SpinOrbit
    );
    let dir = scratch("gipaw");
    let path = dir.join("paw_gipaw.upf");
    std::fs::write(&path, &flagged).unwrap();
    let o = run_oracle(&path);
    assert!(o.status.starts_with("status ok"), "{}", o.status);
    compare(&baandi_values(&a), &o.values).unwrap();
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn unescaped_pp_inputfile_is_opaque_text() {
    let info = "<PP_INFO>\nGenerated by a synthetic test\n<PP_INPUTFILE>\n&input\n   title='Xx', r<rc, a&&b, <tag-like text\n/\n</PP_INPUTFILE>\n</PP_INFO>";
    let nc = common::fixture();
    let start = nc.find("<PP_INFO>").unwrap();
    let end = nc.find("</PP_INFO>").unwrap() + "</PP_INFO>".len();
    let messy = format!("{}{info}{}", &nc[..start], &nc[end..]);
    let a = parse_upf(&messy).unwrap();
    let b = parse_upf(&nc).unwrap();
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(a.local_hartree()), bits(b.local_hartree()));
    assert_eq!(bits(a.dij_hartree()), bits(b.dij_hartree()));
    assert_eq!(a.raw().nonlocal, b.raw().nonlocal);
    let input = a.raw().info.as_ref().unwrap().input_file.clone().unwrap();
    assert!(
        input.contains("&input") && input.contains("r<rc"),
        "{input}"
    );
    assert!(dft_upf::header_facts(&messy).is_ok());
    assert!(parse_upf_any_class(&messy).is_ok());
    // Same for an ultrasoft file and the Python oracle.
    let us = fixture(Kind::UsppT);
    let s = us.find("<PP_INFO>").unwrap();
    let e = us.find("</PP_INFO>").unwrap() + "</PP_INFO>".len();
    let messy_us = format!("{}{info}{}", &us[..s], &us[e..]);
    let p = parse_upf_any_class(&messy_us).unwrap();
    let dir = scratch("inputfile");
    let path = dir.join("us_info.upf");
    std::fs::write(&path, &messy_us).unwrap();
    let o = run_oracle(&path);
    assert!(o.status.starts_with("status ok"), "{}", o.status);
    compare(&baandi_values(&p), &o.values).unwrap();
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn paw_cutoff_r_sentinel_uses_the_one_based_index() {
    // ld1 writes cutoff_r = "-1.0": r_aug = r(cutoff_r_index), one-based.
    let explicit = fixture(Kind::Paw);
    let sentinel = explicit.replace("cutoff_r=\"1.8\"", "cutoff_r=\"-1.0\"");
    assert_ne!(explicit, sentinel);
    let a = parse_upf_any_class(&sentinel).unwrap();
    let b = parse_upf_any_class(&explicit).unwrap();
    let (wa, wb) = (a.paw().unwrap(), b.paw().unwrap());
    assert!(wa.raug_from_index && !wb.raug_from_index);
    assert_eq!(wa.iraug, 361);
    assert_eq!(wa.raug_bohr, a.mesh().r()[360]);
    assert!((wa.raug_bohr - 1.8).abs() < 1e-12);
    assert_eq!(wa.max_charge_defect, wb.max_charge_defect);
    // Diagnostics: Q vanishes at r = 1.6 (one-based index 321 is r = 1.6, the
    // last nonzero sample is index 320); AE - PS vanishes beyond r = 1.5.
    assert_eq!(wa.q_support_index, 320);
    assert!(wa.ae_ps_support_index <= 301, "{}", wa.ae_ps_support_index);
    let dir = scratch("sentinel");
    for (name, text, p) in [("sentinel", &sentinel, &a), ("explicit", &explicit, &b)] {
        let path = dir.join(format!("{name}.upf"));
        std::fs::write(&path, text).unwrap();
        let o = run_oracle(&path);
        assert!(o.status.starts_with("status ok"), "{name}: {}", o.status);
        compare(&baandi_values(p), &o.values).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
    std::fs::remove_dir_all(dir).unwrap();
    // A sentinel with an index outside the mesh is invalid.
    assert!(
        invalid(&sentinel.replace("cutoff_r_index=\"361\"", "cutoff_r_index=\"99999\""))
            .contains("cutoff_r_index")
    );
}

#[test]
fn paw_tail_is_checked_beyond_the_partial_wave_matching_radius() {
    // r_aug = 1.2 inside the partial-wave matching radius (AE != PS up to 1.5,
    // ultrasoft_cutoff_radius = 1.6): legal ld1 layout, tail radius 1.6.
    let inner = fixture(Kind::Paw)
        .replace("cutoff_r=\"1.8\"", "cutoff_r=\"1.2\"")
        .replace("cutoff_r_index=\"361\"", "cutoff_r_index=\"241\"");
    let p = parse_upf_any_class(&inner).unwrap();
    let w = p.paw().unwrap();
    assert_eq!(w.raug_bohr, 1.2);
    assert_eq!(w.tail_check_radius_bohr, 1.6);
    assert_eq!(w.max_tail_defect, 0.0);
    assert!(w.max_charge_defect <= 1e-8);
    // Without the matching radius the same file fails the tail check by name.
    let no_rcutus = inner.replace(" ultrasoft_cutoff_radius=\"1.6\"", "");
    assert!(invalid(&no_rcutus).contains("beyond r_aug / rcutus"));
    let dir = scratch("tailradius");
    let path = dir.join("inner.upf");
    std::fs::write(&path, &inner).unwrap();
    let o = run_oracle(&path);
    assert!(o.status.starts_with("status ok"), "{}", o.status);
    compare(&baandi_values(&p), &o.values).unwrap();
    let path = dir.join("no_rcutus.upf");
    std::fs::write(&path, &no_rcutus).unwrap();
    assert!(run_oracle(&path).status.starts_with("status invalid"));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn upf_v1_local_only_lmax_minus_one() {
    let (v1, _) = v1_pair(false);
    // Remove every projector block and PP_DIJ, declare lmax = -1, nbeta = 0.
    let mut t = v1.clone();
    for tag in ["PP_BETA", "PP_DIJ"] {
        while let Some(s) = t.find(&format!("<{tag}>")) {
            let e = t.find(&format!("</{tag}>")).unwrap() + tag.len() + 3;
            t.replace_range(s..e, "");
        }
    }
    let t = t
        .replace(
            "    1                  Max angular",
            "   -1                  Max angular",
        )
        .replace(
            "    2    2             Number of Wavefunctions",
            "    2    0             Number of Wavefunctions",
        );
    let p = parse_upf(&t).unwrap();
    assert!(p.projectors().is_empty());
    // lmax = -1 with projectors is invalid and names the field.
    let bad = v1.replace(
        "    1                  Max angular",
        "   -1                  Max angular",
    );
    assert!(invalid(&bad).contains("lmax"));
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
                        " raug={} from_index={} iraug={} q_support_index={} ae_ps_support_index={} tail_radius={} tail={:.2e} charge={:.2e} multipole={:.2e} ae_core_charge={:.6} z_valence={} core_energy_ha={:?}",
                        w.raug_bohr,
                        w.raug_from_index,
                        w.iraug,
                        w.q_support_index,
                        w.ae_ps_support_index,
                        w.tail_check_radius_bohr,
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
                    "{} np={} q_with_l={} nqf={} nqlc={} shape={} q_defect={:.2e} monopole_defect_warning={:?} gipaw_data_ignored={} join={:.2e}{paw} {verdict}",
                    p.class().name(),
                    p.projectors().len(),
                    a.q_with_l,
                    a.nqf,
                    a.nqlc,
                    a.shape.name(),
                    a.max_q_integral_defect,
                    a.monopole_defect_warning,
                    a.gipaw_data_ignored,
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

#[test]
fn augmented_projectors_share_the_species_common_endpoint() {
    // DEF-BAANDI-003: ld1 writes nonzero projector samples beyond
    // cutoff_radius_index. All projectors of a species are integrated to one
    // common endpoint: the largest declared index over the species'
    // projectors, and for PAW also the augmentation index cutoff_r_index
    // (361 in the fixture) when larger. A projector with a smaller declared
    // index keeps its samples up to the common endpoint; samples beyond the
    // common endpoint are excluded. The fixture projectors are Gaussians,
    // nonzero on the whole mesh, so the old full-stored-support rule kept
    // every sample.
    let set_indices = |text: &str, first: usize, rest: usize| {
        let mut out = text.to_string();
        for (k, l) in LS.iter().enumerate() {
            let k = k + 1;
            let idx = if k == 1 { first } else { rest };
            let from =
                format!("index=\"{k}\" angular_momentum=\"{l}\" cutoff_radius_index=\"{N}\"");
            let to =
                format!("index=\"{k}\" angular_momentum=\"{l}\" cutoff_radius_index=\"{idx}\"");
            assert!(out.contains(&from), "fixture layout changed");
            out = out.replace(&from, &to);
        }
        out
    };
    // (kind, first projector's index, other projectors' index, common endpoint)
    let cases = [
        (Kind::UsppT, 300, 400, 400),
        (Kind::UsppT, 300, N, N),
        (Kind::Paw, 300, 400, 400),
        (Kind::Paw, 300, 350, 361),
    ];
    for (kind, first, rest, common) in cases {
        let full = fixture(kind);
        let text = set_indices(&full, first, rest);
        let p = parse_upf_any_class(&text).unwrap();
        let q = parse_upf_any_class(&full).unwrap();
        for (i, b) in p.projectors().iter().enumerate() {
            let declared = if i == 0 { first } else { rest };
            assert_eq!(b.declared_cutoff_index(), declared);
            assert_eq!(b.effective_support_index(), common, "projector {i}");
            // The kept samples are the stored ones, unmodified, up to the
            // common endpoint (also beyond this projector's declared index).
            assert_eq!(
                b.radial_times_r(),
                &q.projectors()[i].radial_times_r()[..common]
            );
            assert_eq!(b.largest_tail_magnitude() > 0.0, declared < N);
        }
    }
}

/// Independent Python evaluation (stdlib only) of
/// 4 pi sum_i w_i r_i u_i j_l(q r_i) rab_i over the first `n` mesh points:
/// composite Simpson in the index, a final 3/8 panel for an even count.
const SIMPSON_ORACLE: &str = r#"
import math, re, sys
t = open(sys.argv[1]).read(); n = int(sys.argv[2]); qs = [float(x) for x in sys.argv[3].split(",")]
num = lambda s: [float(x) for x in s.split()]
r = num(re.search(r"<PP_R\b[^>]*>(.*?)</PP_R>", t, re.S).group(1))
rab = num(re.search(r"<PP_RAB\b[^>]*>(.*?)</PP_RAB>", t, re.S).group(1))
u = num(re.search(r"<PP_BETA\.1\b[^>]*>(.*?)</PP_BETA\.1>", t, re.S).group(1))
def j0(x): return 1.0 - x * x / 6.0 if abs(x) < 1e-4 else math.sin(x) / x
def simpson(f):
    m = len(f); last = m - 4 if m % 2 == 0 else m - 1
    s = math.fsum((f[i] + 4 * f[i + 1] + f[i + 2]) / 3 for i in range(0, last, 2))
    if m % 2 == 0:
        s += 3 * (f[last] + 3 * f[last + 1] + 3 * f[last + 2] + f[last + 3]) / 8
    return s
print(" ".join("%.17e" % (4 * math.pi * simpson([r[i] * u[i] * j0(q * r[i]) * rab[i] for i in range(n)])) for q in qs))
"#;

#[test]
fn augmented_projector_transform_runs_to_the_common_endpoint_through_trailing_zeros() {
    // DEF-BAANDI-003 (owner review of #192): an augmented projector whose
    // stored samples are exactly zero beyond its own declared index (300)
    // must still be integrated over the full species-common endpoint (303 or
    // 304, set by the other projectors). Dropping the trailing zeros shortens
    // the Simpson interval and changes the weight of the last nonzero sample.
    let declared = 300;
    let qs = [0.0, 1.0, 3.0, 6.0];
    for common in [303, 304] {
        let mut text = fixture(Kind::UsppT);
        for (k, l) in LS.iter().enumerate() {
            let k = k + 1;
            let idx = if k == 1 { declared } else { common };
            let from =
                format!("index=\"{k}\" angular_momentum=\"{l}\" cutoff_radius_index=\"{N}\"");
            let to =
                format!("index=\"{k}\" angular_momentum=\"{l}\" cutoff_radius_index=\"{idx}\"");
            assert!(text.contains(&from), "fixture layout changed");
            text = text.replace(&from, &to);
        }
        // Projector 1 (l = 0): stored samples exactly zero from index 300 on.
        let open = text.find("<PP_BETA.1 ").unwrap();
        let body = open + text[open..].find('>').unwrap() + 1;
        let close = body + text[body..].find("</PP_BETA.1>").unwrap();
        let values: Vec<String> = text[body..close]
            .split_whitespace()
            .enumerate()
            .map(|(i, v)| {
                if i < declared {
                    v.to_string()
                } else {
                    "0.0".into()
                }
            })
            .collect();
        assert_ne!(values[declared - 1], "0.0");
        text.replace_range(body..close, &values.join(" "));

        let p = parse_upf_any_class(&text).unwrap();
        let b = &p.projectors()[0];

        let dir = scratch(&format!("trailing-zeros-{common}"));
        let path = dir.join("fixture.upf");
        std::fs::write(&path, &text).unwrap();
        let q_list = qs.map(|q| q.to_string()).join(",");
        let out = Command::new("python3")
            .arg("-I")
            .arg("-c")
            .arg(SIMPSON_ORACLE)
            .arg(&path)
            .arg(common.to_string())
            .arg(&q_list)
            .output()
            .expect("python3 is required for the Simpson oracle");
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let expected: Vec<f64> = String::from_utf8(out.stdout)
            .unwrap()
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect();
        for (q, want) in qs.iter().zip(&expected) {
            let got = p.projector_transform(0, *q).unwrap();
            assert!(
                (got - want).abs() <= 1e-12 * want.abs().max(1.0),
                "common {common}, q {q}: BAANDI {got:.17e}, Python {want:.17e}"
            );
        }
        // The kept samples are exactly the stored ones up to the endpoint.
        assert_eq!(b.declared_cutoff_index(), declared);
        assert_eq!(b.effective_support_index(), common);
        assert_eq!(b.radial_times_r().len(), common);
        std::fs::remove_dir_all(&dir).ok();
    }
}
