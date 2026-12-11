//! Phase 3 end-to-end CLI `baandi negf-iv` integration tests
//! (`docs/research/negf-phase3-design.md` §3 P3-Dev-4, ADR 0072).
//!
//! Covers:
//! 1. Verified P2b `U = 2 eV` barrier shifted `-1.25 eV` round-trip through
//!    8-decimal Wannier90 `*_hr.dat` files into `baandi negf-iv` at `T = 300 K`
//!    (`g_s = 2`), verifying mandatory `model = "fixed_h_landauer_non_self_consistent"`,
//!    exact 2019 SI Amperes & Siemens conversion, atomic units, ADR 0072 §3
//!    `truncation` object, bias antisymmetry, `V * I(V) >= 0`, and match against
//!    in-memory `device_landauer_iv`.
//! 2. Fail-closed CLI exit on negative temperature, invalid spin degeneracy,
//!    and mismatched P2b supercell `H00` interface.

use dft_cli::negf::format_hr_dat;
use dft_negf::device_junction::{
    AlignmentMode, DeviceJunctionSpec, DeviceMapping, EnergyFrame, InterfaceTolerances, LeadGauge,
    WrapAroundPolicy, build_pristine_supercell,
};
use dft_negf::landauer_iv::{LandauerIvConfig, MODEL_TAG, device_landauer_iv};
use dft_negf::principal_layer::{
    DEFAULT_HERMITICITY_TOL, HoppingBlock, PackingPolicy, RealSpaceHamiltonian, TransportAxis,
    TransverseMesh,
};
use dft_negf::two_terminal::SolverSettings;
use dft_units::dynamics::{ELEMENTARY_CHARGE_C, PLANCK_H_J_S, kelvin_to_ha};
use dft_units::{EnergyUnit, HARTREE_IN_EV, to_hartree};
use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

struct TempCase(PathBuf);

impl Drop for TempCase {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl TempCase {
    fn new(tag: &str) -> Self {
        let root = std::env::var("BAANDI_TEST_TMP")
            .map(PathBuf::from)
            .unwrap_or_else(|_| std::env::temp_dir());
        let dir = root.join(format!("negf-p3-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_baandi"));
        for (key, _) in std::env::vars().filter(|(k, _)| k.starts_with("BAANDI_")) {
            cmd.env_remove(key);
        }
        cmd.current_dir(&self.0);
        cmd
    }
}

fn uniform_chain_ha(onsite_ev: f64, t_ev: f64) -> RealSpaceHamiltonian {
    let e0 = to_hartree(onsite_ev, EnergyUnit::ElectronVolt);
    let t = to_hartree(t_ev, EnergyUnit::ElectronVolt);
    let blk = |r: i32, v: f64| HoppingBlock::from_col_major([0, 0, r], 1, 1, &[(v, 0.0)]).unwrap();
    RealSpaceHamiltonian::new(1, vec![blk(-1, t), blk(0, e0), blk(1, t)], "Ha")
}

#[test]
fn cli_negf_iv_u2_barrier_roundtrip_si_units_and_linear_response() {
    let tmp = TempCase::new("u2-iv");
    let lead = uniform_chain_ha(0.0, -1.0);
    let shift_ha = to_hartree(-1.25, EnergyUnit::ElectronVolt);
    let mut barrier_sc = build_pristine_supercell(
        &lead,
        TransportAxis::A2,
        5,
        WrapAroundPolicy::ZeroAllInterSupercell,
        shift_ha,
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    let u_ha = to_hartree(2.0, EnergyUnit::ElectronVolt);
    barrier_sc
        .blocks
        .iter_mut()
        .find(|b| b.r == [0, 0, 0])
        .unwrap()
        .matrix[(2, 2)]
        .re += u_ha;

    let lead_path = tmp.0.join("lead_hr.dat");
    let dev_path = tmp.0.join("device_hr.dat");
    let out_dir = tmp.0.join("out_iv");
    fs::write(
        &lead_path,
        format_hr_dat(&lead, "P3 uniform t=-1 eV lead").unwrap(),
    )
    .unwrap();
    fs::write(
        &dev_path,
        format_hr_dat(&barrier_sc, "P3 U=2 eV barrier shifted -1.25 eV").unwrap(),
    )
    .unwrap();

    let out = tmp
        .command()
        .args([
            "negf-iv",
            "--left-hr",
            lead_path.to_str().unwrap(),
            "--right-hr",
            lead_path.to_str().unwrap(),
            "--device-hr",
            dev_path.to_str().unwrap(),
            "--output-dir",
            out_dir.to_str().unwrap(),
            "--ef-ev",
            "0.0",
            "--bias-ev",
            "-0.6,0.0,0.3,0.6",
            "--temp-k",
            "300.0",
            "--bias-split",
            "0.5",
            "--spin-degeneracy",
            "2",
            "--axis",
            "2",
            "--k-perp",
            "1x1",
            "--wrap-policy",
            "zero-all",
            "--energy-frame",
            "left-lead",
            "--tol-h00",
            "1e-8",
            "--tol-h01",
            "1e-8",
            "--tol-range",
            "1e-8",
            "--tol-wrap",
            "1e-8",
            "--eta",
            "1e-10",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "baandi negf-iv failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let json_text = fs::read_to_string(out_dir.join("negf_iv.json")).unwrap();
    let v: Value = serde_json::from_str(&json_text).unwrap();
    assert_eq!(v["kind"], "baandi_negf_iv_p3");
    assert_eq!(v["model"], MODEL_TAG);
    assert_eq!(v["spin_degeneracy"], 2);
    assert_eq!(v["truncation"]["exact"], true);

    let g0_single = (ELEMENTARY_CHARGE_C * ELEMENTARY_CHARGE_C) / PLANCK_H_J_S;
    let g0_json = v["conductance_quantum_single_spin_s"].as_f64().unwrap();
    assert!((g0_json - g0_single).abs() <= 1e-18);

    // Cross-check against in-memory device_landauer_iv.
    let mesh = TransverseMesh::gamma_only();
    let biases_ev = [-0.6, 0.0, 0.3, 0.6];
    let biases_ha: Vec<f64> = biases_ev
        .iter()
        .map(|&b| to_hartree(b, EnergyUnit::ElectronVolt))
        .collect();
    let iv_cfg = LandauerIvConfig::symmetric(0.0, kelvin_to_ha(300.0));
    let settings = SolverSettings {
        eta: 1e-10,
        ..SolverSettings::default()
    };
    let in_mem = device_landauer_iv(
        &DeviceJunctionSpec {
            left_lead: &lead,
            right_lead: &lead,
            device_supercell: &barrier_sc,
            axis: TransportAxis::A2,
            mapping: DeviceMapping::contiguous(1, 1, 5).unwrap(),
            wrap_policy: WrapAroundPolicy::ZeroAllInterSupercell,
            left_packing: PackingPolicy::default(),
            right_packing: PackingPolicy::default(),
            left_gauge: LeadGauge::Identity,
            right_gauge: LeadGauge::Identity,
            alignment: AlignmentMode::default(),
            tolerances: InterfaceTolerances::exact(),
            energy_frame: EnergyFrame::LeftLead,
        },
        &mesh,
        &biases_ha,
        &iv_cfg,
        &settings,
    )
    .unwrap();

    let pts = v["points"].as_array().unwrap();
    assert_eq!(pts.len(), 4);
    assert_eq!(pts[1]["current_si_a"].as_f64().unwrap(), 0.0);
    let i_neg = pts[0]["current_si_a"].as_f64().unwrap();
    let i_pos = pts[3]["current_si_a"].as_f64().unwrap();
    assert!(
        (i_neg + i_pos).abs() <= 1e-12 * i_pos.abs().max(1.0),
        "CLI bias antisymmetry failed: I(-0.6)={i_neg}, I(+0.6)={i_pos}"
    );

    let mut max_rel_i = 0.0_f64;
    let mut max_rel_g = 0.0_f64;
    for (idx, pt) in pts.iter().enumerate() {
        let i_cli = pt["current_si_a"].as_f64().unwrap();
        let i_ref = in_mem.points[idx].current_e_over_h * g0_single * HARTREE_IN_EV;
        let g_cli = pt["conductance_si_s"].as_f64().unwrap();
        let g_ref = in_mem.points[idx].conductance_e2_over_h * g0_single;
        assert!(biases_ev[idx] * i_cli >= 0.0);
        if i_ref.abs() > 0.0 {
            max_rel_i = max_rel_i.max((i_cli - i_ref).abs() / i_ref.abs());
        }
        max_rel_g = max_rel_g.max((g_cli - g_ref).abs() / g_ref.abs());
    }
    assert!(
        max_rel_i <= 1e-7,
        "CLI I_SI round-trip rel err {max_rel_i:.3e} > 1e-7"
    );
    assert!(
        max_rel_g <= 1e-7,
        "CLI G_SI round-trip rel err {max_rel_g:.3e} > 1e-7"
    );

    let g_lin_cli = v["linear_conductance"]["conductance_si_s"]
        .as_f64()
        .unwrap();
    let g_zero_cli = pts[1]["conductance_si_s"].as_f64().unwrap();
    assert!((g_lin_cli - g_zero_cli).abs() <= 1e-14 * g_lin_cli.abs().max(1.0));

    let csv_text = fs::read_to_string(out_dir.join("negf_iv.csv")).unwrap();
    assert!(csv_text.contains(MODEL_TAG));
    let data_rows: Vec<&str> = csv_text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with("bias_ev") && !l.trim().is_empty())
        .collect();
    assert_eq!(data_rows.len(), 4);
    eprintln!(
        "[P3-CLI] U=2 eV 300 K: I(+0.6 V)={i_pos:.6e} A, G(0)={g_lin_cli:.6e} S, max_rel_I={max_rel_i:.2e}, max_rel_G={max_rel_g:.2e}"
    );
}

#[test]
fn cli_negf_iv_fail_closed_on_invalid_args_and_broken_interface() {
    let tmp = TempCase::new("fail-closed");
    let lead = uniform_chain_ha(0.0, -1.0);
    let sc = build_pristine_supercell(
        &lead,
        TransportAxis::A2,
        5,
        WrapAroundPolicy::ZeroAllInterSupercell,
        0.0,
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    let lead_path = tmp.0.join("lead_hr.dat");
    let dev_path = tmp.0.join("dev_hr.dat");
    fs::write(&lead_path, format_hr_dat(&lead, "lead").unwrap()).unwrap();
    fs::write(&dev_path, format_hr_dat(&sc, "dev").unwrap()).unwrap();

    // 1. Negative temperature -> non-zero exit.
    let out_neg_t = tmp
        .command()
        .args([
            "negf-iv",
            "--left-hr",
            lead_path.to_str().unwrap(),
            "--right-hr",
            lead_path.to_str().unwrap(),
            "--device-hr",
            dev_path.to_str().unwrap(),
            "--output-dir",
            tmp.0.join("out_negt").to_str().unwrap(),
            "--bias-ev",
            "0.1",
            "--temp-k",
            "-10.0",
        ])
        .output()
        .unwrap();
    assert!(!out_neg_t.status.success());

    // 2. Invalid spin degeneracy 3 -> non-zero exit.
    let out_gs = tmp
        .command()
        .args([
            "negf-iv",
            "--left-hr",
            lead_path.to_str().unwrap(),
            "--right-hr",
            lead_path.to_str().unwrap(),
            "--device-hr",
            dev_path.to_str().unwrap(),
            "--output-dir",
            tmp.0.join("out_gs").to_str().unwrap(),
            "--bias-ev",
            "0.1",
            "--spin-degeneracy",
            "3",
        ])
        .output()
        .unwrap();
    assert!(!out_gs.status.success());

    // 3. Broken P2b supercell outer H01 -> non-zero exit with OuterH01Mismatch.
    let mut bad_sc = sc.clone();
    {
        let h0 = &mut bad_sc
            .blocks
            .iter_mut()
            .find(|b| b.r == [0, 0, 0])
            .unwrap()
            .matrix;
        h0[(0, 1)].re *= 0.5;
        h0[(1, 0)].re *= 0.5;
    }
    let bad_path = tmp.0.join("bad_dev_hr.dat");
    fs::write(&bad_path, format_hr_dat(&bad_sc, "bad h01").unwrap()).unwrap();
    let out_bad = tmp
        .command()
        .args([
            "negf-iv",
            "--left-hr",
            lead_path.to_str().unwrap(),
            "--right-hr",
            lead_path.to_str().unwrap(),
            "--device-hr",
            bad_path.to_str().unwrap(),
            "--output-dir",
            tmp.0.join("out_bad").to_str().unwrap(),
            "--bias-ev",
            "0.1",
        ])
        .output()
        .unwrap();
    assert!(!out_bad.status.success());
    let stderr = String::from_utf8_lossy(&out_bad.stderr);
    assert!(
        stderr.contains("OuterH01Mismatch"),
        "expected OuterH01Mismatch on stderr, got: {stderr}"
    );
}
