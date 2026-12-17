//! Configuration checks require no private inputs. The real CLI test consumes
//! only an explicitly supplied, prequalified ADR 0059 export.
use dft_cli::config::Transport;
use serde_json::Value;
use std::{fs, process::Command};

#[test]
fn wannier_is_explicit_and_rejects_t1_controls() {
    let base = "quadrature='wannier_subspace'\nk_mesh=[120,120,120]\nmu_reference='vbm'\nmu_ev=[0.05,-0.15]\n";
    let valid = format!("{base}hr='subspace_hr.dat'\n");
    let check = |s: &str| toml::from_str::<Transport>(s).unwrap().validate();
    assert!(check(&valid).is_ok());
    assert!(check(base).is_err());
    for bad in [
        valid.replace("vbm", "absolute"),
        valid.replace("-0.15", "-0.05"),
        valid.replace("-0.15", "0.05"),
        format!("{valid}temperatures_k=[301.0]"),
    ] {
        assert!(check(&bad).is_err());
    }
    assert!(check("hr='subspace_hr.dat'").is_err());
    assert!(check(&valid.replace("120", "14")).is_err());
    for bad in [
        "subgrid=12",
        "k_shift=[0.5,0.5,0.5]",
        "bands=12",
        "singular_rcond=1e-15",
        "thermal_window_kt=1.0",
        "degeneracy_tolerance_ha=0.0",
    ] {
        assert!(check(&format!("{valid}{bad}")).is_err(), "{bad}");
    }
}

#[test]
#[ignore = "requires BAANDI_T2_MGO_INPUT and BAANDI_T2_QE40, release build"]
fn real_mgo_against_independent_qe40() {
    let input = std::env::var_os("BAANDI_T2_MGO_INPUT").unwrap();
    let bytes = fs::read(std::env::var_os("BAANDI_T2_QE40").unwrap()).unwrap();
    assert_eq!(
        dft_cli::run::sha256(&bytes),
        "6789d6179ad255dd3587d746849d87f1ae88acb5a9ef2fc929d02349c5b9b0a7"
    );
    let control: Value = serde_json::from_slice(&bytes).unwrap();
    let dir = std::env::temp_dir().join(format!("mgo-t2-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let status = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .args(["--no-progress", "transport"])
        .arg(input)
        .arg("--output-dir")
        .arg(&dir)
        .status()
        .unwrap();
    assert!(status.success());
    let data: Value =
        serde_json::from_slice(&fs::read(dir.join("transport.json")).unwrap()).unwrap();
    assert_eq!(data["sampling"]["quadrature"], "wannier_subspace");
    assert_eq!(data["points"].as_array().unwrap().len(), 2);
    for i in 0..2 {
        let pt = &data["points"][i];
        assert_eq!(pt["mu_relative_ev"], control["comparison"][i]["offset_eV"]);
        assert_eq!(pt["temperature_k"], 300.);
        assert_eq!(pt["diagnostics"]["max_cluster_dim"], 3);
        let qe = &control["comparison"][i]["qe_btp"];
        for axis in 0..3 {
            let xx = |key: &str| pt[key][axis][axis].as_f64().unwrap();
            assert!((xx("sigma_over_tau_s_per_m_s") / qe[0].as_f64().unwrap() - 1.).abs() <= 0.03);
            assert!((xx("seebeck_v_per_k") * 1e6 - qe[1].as_f64().unwrap()).abs() <= 2.);
            assert!(
                (xx("kappa_e_over_tau_w_per_m_k_s") / qe[2].as_f64().unwrap() - 1.).abs() <= 0.03
            );
        }
    }
}
