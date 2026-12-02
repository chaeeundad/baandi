//! USPP-S1 process-boundary checks: `inspect-upf` reports USPP/PAW metadata,
//! and every SCF entry (validate/run/explain) rejects augmented datasets with a
//! named reason until stage S2 (USPP; since USPP-S2c only `explain`) / S3
//! (PAW). Synthetic SYNTHETIC "Si"
//! datasets generated at runtime only; not real pseudopotentials.
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const N: usize = 2001;
const H: f64 = 0.005;
const RC: f64 = 1.6;

fn arr(x: &[f64]) -> String {
    x.iter()
        .map(|v| format!("{v:.17e}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Projectors l = 0, 1. USPP: Q_00^0 = r^2 (rc^2 - r^2)^4 with the closed-form
/// PP_Q; PAW: AE = PS partial waves, so every q_ij and Q_ij^L is zero.
fn fixture(paw: bool) -> String {
    let r: Vec<f64> = (0..N).map(|i| i as f64 * H).collect();
    let g = |l: i32, r: f64| {
        if r >= RC {
            0.0
        } else {
            r.powi(l + 2) * (RC * RC - r * r).powi(4)
        }
    };
    let i0 = RC.powi(11) * (1.0 / 3.0 - 4.0 / 5.0 + 6.0 / 7.0 - 4.0 / 9.0 + 1.0 / 11.0);
    let amp = if paw { 0.0 } else { 0.2 };
    // Smooth Coulomb-tailed synthetic local potential, in Ry.
    let local: Vec<f64> = r.iter().map(|&r| -8.0 / (r * r + 1.0).sqrt()).collect();
    let beta = |l: i32| -> Vec<f64> { r.iter().map(|&r| r.powi(l + 1) * (-r * r).exp()).collect() };
    let q00 = amp * i0;
    let qij = |a: usize, b: usize, l: usize, scale: f64| {
        let v: Vec<f64> = r.iter().map(|&x| scale * g(l as i32, x)).collect();
        format!(
            "<PP_QIJL.{a}.{b}.{l} angular_momentum=\"{l}\">{}</PP_QIJL.{a}.{b}.{l}>",
            arr(&v)
        )
    };
    let aug_attrs = if paw {
        "q_with_l=\"T\" nqf=\"0\" nqlc=\"3\" shape=\"PSQ\" cutoff_r=\"1.8\" cutoff_r_index=\"361\" l_max_aug=\"2\""
    } else {
        "q_with_l=\"T\" nqf=\"0\" nqlc=\"3\""
    };
    let wave = |l: i32| -> Vec<f64> {
        r.iter()
            .map(|&r| r.powi(l + 1) * (-r * r / 2.0).exp())
            .collect()
    };
    let paw_sections = if paw {
        let core: Vec<f64> = r.iter().map(|&r| 3.0 * (-4.0 * r * r).exp()).collect();
        format!(
            "<PP_FULL_WFC number_of_wfc=\"2\"><PP_AEWFC.1 l=\"0\">{a0}</PP_AEWFC.1><PP_AEWFC.2 l=\"1\">{a1}</PP_AEWFC.2><PP_PSWFC.1 l=\"0\">{a0}</PP_PSWFC.1><PP_PSWFC.2 l=\"1\">{a1}</PP_PSWFC.2></PP_FULL_WFC>\n<PP_PAW paw_data_format=\"2\" core_energy=\"-10.5\"><PP_OCCUPATIONS>2 2</PP_OCCUPATIONS><PP_AE_NLCC>{c}</PP_AE_NLCC></PP_PAW>\n",
            a0 = arr(&wave(0)),
            a1 = arr(&wave(1)),
            c = arr(&core)
        )
    } else {
        String::new()
    };
    let (pt, us, pw) = if paw {
        ("PAW", "T", "T")
    } else {
        ("US", "T", "F")
    };
    format!(
        r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC CLI TEST ONLY</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="Si"
 pseudo_type="{pt}" relativistic="scalar" is_ultrasoft="{us}" is_paw="{pw}" is_coulomb="F"
 has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PZ"
 z_valence="4" total_psenergy="0" wfc_cutoff="30" rho_cutoff="240" l_max="1" l_max_rho="2"
 l_local="-1" mesh_size="{N}" number_of_wfc="0" number_of_proj="2"/>
<PP_MESH><PP_R>{r}</PP_R><PP_RAB>{rab}</PP_RAB></PP_MESH>
<PP_LOCAL>{local}</PP_LOCAL><PP_NONLOCAL>
<PP_BETA.1 index="1" angular_momentum="0" cutoff_radius_index="{N}">{b0}</PP_BETA.1>
<PP_BETA.2 index="2" angular_momentum="1" cutoff_radius_index="{N}">{b1}</PP_BETA.2>
<PP_DIJ>1 0 0 2</PP_DIJ>
<PP_AUGMENTATION {aug_attrs}><PP_Q>{q00:.17e} 0 0 0</PP_Q>
{q1}{q2}{q3}{q4}</PP_AUGMENTATION></PP_NONLOCAL>
{paw_sections}</UPF>"#,
        r = arr(&r),
        rab = arr(&vec![H; N]),
        local = arr(&local),
        b0 = arr(&beta(0)),
        b1 = arr(&beta(1)),
        q1 = qij(1, 1, 0, amp),
        q2 = qij(1, 2, 1, amp * 0.5),
        q3 = qij(2, 2, 0, 0.0),
        q4 = qij(2, 2, 2, amp * 0.25),
    )
}

fn dir(name: &str) -> PathBuf {
    let base = std::env::var_os("BAANDI_TEST_TMP")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let d = base.join(format!("inspect-uspp-paw-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}
fn cli(cwd: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_dft-cli"))
        .current_dir(cwd)
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn inspect_reports_augmented_metadata_and_blocks_scf() {
    for (paw, class, stage) in [(false, "USPP", "stage S2"), (true, "PAW", "stage S3")] {
        let d = dir(class);
        let upf = d.join("synthetic.upf");
        std::fs::write(&upf, fixture(paw)).unwrap();
        let out = cli(&d, &["inspect-upf", "synthetic.upf", "--json"]);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let report: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(report["supported_by_engine"], false);
        let u = &report["uspp_paw"];
        assert_eq!(u["class"], class, "{report:#}");
        assert_eq!(u["number_of_proj"], 2);
        assert_eq!(u["projector_l"], serde_json::json!([0, 1]));
        assert_eq!(u["q_with_l"], true);
        assert_eq!(u["nqf"], 0);
        assert_eq!(u["nqlc"], 3);
        assert_eq!(u["max_augmentation_l"], 2);
        assert_eq!(u["gipaw_data_ignored"], false);
        assert!(u["max_q_integral_defect"].as_f64().unwrap() <= 1e-11);
        if paw {
            assert_eq!(u["shape"], "PSQ");
            assert_eq!(u["paw"]["raug_bohr"], 1.8);
            assert_eq!(u["paw"]["iraug"], 361);
            assert_eq!(u["paw"]["core_energy_ha"], -5.25);
            assert_eq!(u["paw"]["max_tail_defect_bohr_minus_half"], 0.0);
        } else {
            assert!(u["paw"].is_null());
        }
        assert!(report["blockers"].to_string().contains(stage), "{report:#}");
        // Text mode prints the blocker, then fails closed (NC-only summary).
        let out = cli(&d, &["inspect-upf", "synthetic.upf"]);
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stdout).contains(stage));
        // SCF entry points reject with the named reason. USPP-S2c lifts
        // `validate` and `run` for ultrasoft datasets in the S2 scope
        // (`tests/uspp_cli.rs`); the non-SCF `explain` path keeps the blocker.
        let input = "[system]\nname='synthetic'\nlattice_unit='bohr'\nlattice_vectors=[[6.0,0.0,0.0],[0.0,6.0,0.0],[0.0,0.0,6.0]]\n[[system.atoms]]\nspecies='Si'\nfractional=[0.0,0.0,0.0]\n[pseudopotentials]\nSi='synthetic.upf'\n[basis]\necutwfc_ry=3.0\nkpoints=[[0.0,0.0,0.0]]\n[xc]\nfunctional='lda-pz'\n";
        std::fs::write(d.join("input.toml"), input).unwrap();
        let commands: &[&str] = if paw {
            &["validate", "run", "explain"]
        } else {
            &["explain"]
        };
        for &command in commands {
            let out = cli(&d, &[command, "input.toml"]);
            assert!(!out.status.success(), "{command} must fail closed");
            let err = String::from_utf8_lossy(&out.stderr);
            assert!(
                err.contains(&format!(
                    "{class} pseudopotential read by the USPP-S1 reader"
                )) && err.contains(stage),
                "{command}: {err}"
            );
        }
        std::fs::remove_dir_all(d).unwrap();
    }
}

#[test]
fn inspect_reports_named_rejection_codes() {
    let d = dir("reject");
    std::fs::write(
        d.join("so.upf"),
        fixture(false).replace("has_so=\"F\"", "has_so=\"T\""),
    )
    .unwrap();
    let out = cli(&d, &["inspect-upf", "so.upf", "--json"]);
    assert!(out.status.success());
    let report: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["supported_by_engine"], false);
    assert_eq!(report["uspp_paw_rejection"]["code"], "spin_orbit");
    std::fs::remove_dir_all(d).unwrap();
}
