//! Phase 2b end-to-end CLI `baandi negf-device` integration tests
//! (Gate 4 in `docs/research/negf-phase2b-design.md`, ADR 0072).
//!
//! Covers:
//! 1. Pristine shifted supercell zero-reflection round-trip through 8-decimal
//!    Wannier90 `*_hr.dat` files (`eV <-> Ha` conversion, `CutPeriodicBoundary`,
//!    `LeftLead` energy frame, symmetric-shift guard, `T(0) -> 2`).
//! 2. Defect junction round-trip (both analytic 1-site barrier `U = 2` with
//!    explicit `--left-outer/--left-inner/--central/--right-inner/--right-outer`
//!    mapping and 5-PL `t1=1/2, t2=1` central barrier with default contiguous
//!    mapping) matching in-memory `device_transmission` within `<= 1e-7`.
//! 3. Fail-closed CLI exit (non-zero status + typed error on stderr) on pure
//!    relative layer phase twist (`OuterH01Mismatch` with `delta_00 = 0`) and on
//!    non-scalar outer-buffer on-site perturbation (`OuterH00Mismatch`).

use dft_cli::negf::format_hr_dat;
use dft_negf::device_junction::{
    AlignmentMode, DeviceJunctionSpec, DeviceMapping, EnergyFrame, InterfaceTolerances, LeadGauge,
    WrapAroundPolicy, build_pristine_supercell, device_transmission,
};
use dft_negf::principal_layer::{
    DEFAULT_HERMITICITY_TOL, HoppingBlock, PackingPolicy, RealSpaceHamiltonian, TransportAxis,
    TransverseMesh, bulk_transmission,
};
use dft_negf::two_terminal::SolverSettings;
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
        let dir = root.join(format!("negf-p2b-{tag}-{}", std::process::id()));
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

fn scalar_chain_t1_t2_ha(t1: f64, t2: f64) -> RealSpaceHamiltonian {
    let blk = |r: i32, v: f64| HoppingBlock::from_col_major([0, 0, r], 1, 1, &[(v, 0.0)]).unwrap();
    RealSpaceHamiltonian::new(
        1,
        vec![
            blk(-2, t2),
            blk(-1, t1),
            blk(0, 0.0),
            blk(1, t1),
            blk(2, t2),
        ],
        "Ha",
    )
}

fn uniform_chain_ha(onsite: f64, t: f64) -> RealSpaceHamiltonian {
    let blk = |r: i32, v: f64| HoppingBlock::from_col_major([0, 0, r], 1, 1, &[(v, 0.0)]).unwrap();
    RealSpaceHamiltonian::new(1, vec![blk(-1, t), blk(0, onsite), blk(1, t)], "Ha")
}

#[test]
fn cli_negf_device_pristine_shifted_zero_reflection_roundtrip() {
    let tmp = TempCase::new("pristine-t1t2");
    let lead = scalar_chain_t1_t2_ha(0.5, 1.0);
    let shift_ha = 0.73;
    let supercell = build_pristine_supercell(
        &lead,
        TransportAxis::A2,
        5,
        WrapAroundPolicy::CutPeriodicBoundary,
        shift_ha,
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();

    let lead_path = tmp.0.join("lead_hr.dat");
    let dev_path = tmp.0.join("device_hr.dat");
    let out_dir = tmp.0.join("out");
    fs::write(
        &lead_path,
        format_hr_dat(&lead, "P2b lead t1=0.5 t2=1.0").unwrap(),
    )
    .unwrap();
    fs::write(
        &dev_path,
        format_hr_dat(&supercell, "P2b pristine 5-PL shifted +0.73 Ha").unwrap(),
    )
    .unwrap();

    let energies = [-1.5, -0.5, 0.0, 0.5, 1.5, 2.5];
    let energies_arg = energies
        .iter()
        .map(|e| format!("{e}"))
        .collect::<Vec<_>>()
        .join(",");

    let out = tmp
        .command()
        .args([
            "negf-device",
            lead_path.to_str().unwrap(),
            lead_path.to_str().unwrap(),
            dev_path.to_str().unwrap(),
            "--output-dir",
            out_dir.to_str().unwrap(),
            "--axis",
            "2",
            "--k-perp",
            "1x1",
            "--wrap-policy",
            "cut-periodic",
            "--energy-frame",
            "left-lead",
            "--preset",
            "dft",
            "--tol-h00",
            "1e-8",
            "--tol-h01",
            "1e-8",
            "--tol-range",
            "1e-8",
            "--tol-wrap",
            "1e-8",
            "--require-symmetric-shift",
            "1e-8",
            "--energies",
            &energies_arg,
            "--eta",
            "1e-9",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "baandi negf-device failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let json_text = fs::read_to_string(out_dir.join("negf_device.json")).unwrap();
    let v: Value = serde_json::from_str(&json_text).unwrap();
    assert_eq!(v["kind"], "baandi_negf_device_p2b");
    assert_eq!(v["energy_frame"], "left-lead");
    assert_eq!(v["wrap_policy"], "cut-periodic");
    assert_eq!(v["layer_dim_left"], 2);
    assert_eq!(v["layer_dim_right"], 2);
    assert_eq!(v["device_dim"], 10);

    let de_l = v["delta_e_left"].as_f64().unwrap();
    let de_r = v["delta_e_right"].as_f64().unwrap();
    assert!(
        (de_l - shift_ha).abs() <= 1e-8 && (de_r - shift_ha).abs() <= 1e-8,
        "CLI shift recovery mismatch: de_l={de_l}, de_r={de_r}, expected {shift_ha}"
    );
    assert!(v["max_delta_h00"].as_f64().unwrap() <= 1e-8);
    assert!(v["max_delta_h01"].as_f64().unwrap() <= 1e-8);
    assert!(v["max_delta_range"].as_f64().unwrap() <= 1e-8);
    assert!(v["max_delta_wrap"].as_f64().unwrap() <= 1e-8);
    assert_eq!(v["truncation"]["exact"], true);
    assert_eq!(
        v["truncation"]["max_dropped_frobenius_left_ha"]
            .as_f64()
            .unwrap(),
        0.0
    );

    // Cross-check against exact in-memory bulk and device transmission.
    let mesh = TransverseMesh::gamma_only();
    let settings = SolverSettings::default();
    let bulk = bulk_transmission(
        &lead,
        TransportAxis::A2,
        &mesh,
        &energies,
        PackingPolicy::default(),
        &settings,
    )
    .unwrap();
    let in_mem = device_transmission(
        &DeviceJunctionSpec {
            left_lead: &lead,
            right_lead: &lead,
            device_supercell: &supercell,
            axis: TransportAxis::A2,
            mapping: DeviceMapping::contiguous(2, 2, 10).unwrap(),
            wrap_policy: WrapAroundPolicy::CutPeriodicBoundary,
            left_packing: PackingPolicy::default(),
            right_packing: PackingPolicy::default(),
            left_gauge: LeadGauge::Identity,
            right_gauge: LeadGauge::Identity,
            alignment: AlignmentMode::AutoScalar {
                require_symmetric_shift: Some(1e-12),
            },
            tolerances: InterfaceTolerances::exact(),
            energy_frame: EnergyFrame::LeftLead,
        },
        &mesh,
        &energies,
        &settings,
    )
    .unwrap();

    let pts = v["points"].as_array().unwrap();
    assert_eq!(pts.len(), energies.len());
    let mut max_rt_err = 0.0_f64;
    let mut max_bulk_err = 0.0_f64;
    for (idx, pt) in pts.iter().enumerate() {
        let t_cli = pt["transmission"].as_f64().unwrap();
        let t_mem = in_mem.points[idx].transmission;
        let t_bulk = bulk.points[idx].transmission;
        max_rt_err = max_rt_err.max((t_cli - t_mem).abs());
        max_bulk_err = max_bulk_err.max((t_cli - t_bulk).abs());
        assert!(
            pt["max_ward_relative_error"].as_f64().unwrap() <= 1e-6,
            "CLI Ward exceeded at E={}",
            energies[idx]
        );
        assert!(
            pt["max_reverse_diff"].as_f64().unwrap() <= 1e-9,
            "CLI reciprocity exceeded at E={}",
            energies[idx]
        );
    }
    // Check T(0) -> 2 directly!
    let t_zero = pts[2]["transmission"].as_f64().unwrap();
    assert!(
        (t_zero - 2.0).abs() <= 1e-6,
        "CLI pristine t1=1/2, t2=1 T(0) expected 2, got {t_zero}"
    );
    assert!(
        max_rt_err <= 1e-7,
        "CLI pristine round-trip error {max_rt_err:.3e} > 1e-7"
    );
    assert!(
        max_bulk_err <= 1e-6,
        "CLI pristine zero-reflection error {max_bulk_err:.3e} > 1e-6"
    );

    // Verify CSV has header + comment + 6 data rows.
    let csv_text = fs::read_to_string(out_dir.join("negf_device_transmission.csv")).unwrap();
    let data_rows: Vec<&str> = csv_text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with("energy_ha") && !l.trim().is_empty())
        .collect();
    assert_eq!(data_rows.len(), energies.len());
    eprintln!(
        "[Gate4-pristine] de_L={de_l:.9} Ha, max_rt_err={max_rt_err:.3e}, max_bulk_err={max_bulk_err:.3e}, T(0)={t_zero:.9}"
    );
}

#[test]
fn cli_negf_device_defect_junction_roundtrip_matches_in_memory_and_analytic() {
    // Subcase A: Analytic 1-site barrier U = 2.0 in shifted 5-site t = -1 chain
    // using explicit mapping flags (--left-outer/--left-inner/--central/--right-inner/--right-outer).
    let tmp = TempCase::new("defect-barrier");
    let lead = uniform_chain_ha(0.0, -1.0);
    let shift_ha = -1.25;
    let mut barrier_sc = build_pristine_supercell(
        &lead,
        TransportAxis::A2,
        5,
        WrapAroundPolicy::ZeroAllInterSupercell,
        shift_ha,
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    let u0 = 2.0;
    barrier_sc
        .blocks
        .iter_mut()
        .find(|b| b.r == [0, 0, 0])
        .unwrap()
        .matrix[(2, 2)]
        .re += u0;

    let lead_path = tmp.0.join("u_lead_hr.dat");
    let dev_path = tmp.0.join("u_dev_hr.dat");
    let out_dir = tmp.0.join("out_u");
    fs::write(
        &lead_path,
        format_hr_dat(&lead, "Uniform t=-1 lead").unwrap(),
    )
    .unwrap();
    fs::write(
        &dev_path,
        format_hr_dat(&barrier_sc, "Uniform 5-site barrier U=2 shifted -1.25").unwrap(),
    )
    .unwrap();

    let energies = [-1.0, 0.0, 1.0];
    let out = tmp
        .command()
        .args([
            "negf-device",
            lead_path.to_str().unwrap(),
            lead_path.to_str().unwrap(),
            dev_path.to_str().unwrap(),
            "--output-dir",
            out_dir.to_str().unwrap(),
            "--axis",
            "2",
            "--wrap-policy",
            "zero-all",
            "--energy-frame",
            "left-lead",
            "--preset",
            "dft",
            "--tol-h00",
            "1e-8",
            "--tol-h01",
            "1e-8",
            "--tol-range",
            "1e-8",
            "--tol-wrap",
            "1e-8",
            "--left-outer",
            "0",
            "--left-inner",
            "1",
            "--central",
            "2",
            "--right-inner",
            "3",
            "--right-outer",
            "4",
            "--energies",
            "-1.0,0.0,1.0",
            "--eta",
            "1e-9",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "baandi negf-device barrier failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let v: Value =
        serde_json::from_str(&fs::read_to_string(out_dir.join("negf_device.json")).unwrap())
            .unwrap();
    let mesh = TransverseMesh::gamma_only();
    let settings = SolverSettings::default();
    let in_mem = device_transmission(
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
        &energies,
        &settings,
    )
    .unwrap();

    let de_l = v["delta_e_left"].as_f64().unwrap();
    assert!((de_l - shift_ha).abs() <= 1e-8);
    let pts = v["points"].as_array().unwrap();
    let mut max_rt_u = 0.0_f64;
    let mut max_analytic_u = 0.0_f64;
    for (idx, pt) in pts.iter().enumerate() {
        let e = energies[idx];
        let t_cli = pt["transmission"].as_f64().unwrap();
        let t_mem = in_mem.points[idx].transmission;
        let t_exact = (4.0 - e * e) / (u0 * u0 + 4.0 - e * e);
        max_rt_u = max_rt_u.max((t_cli - t_mem).abs());
        max_analytic_u = max_analytic_u.max((t_cli - t_exact).abs());
    }
    assert!(
        max_rt_u <= 1e-7,
        "barrier CLI round-trip err {max_rt_u:.3e} > 1e-7"
    );
    assert!(
        max_analytic_u <= 1e-6,
        "barrier CLI analytic err {max_analytic_u:.3e} > 1e-6"
    );

    // Subcase B: 5-PL t1=1/2, t2=1 central 2-site barrier [+1.5, -0.8], shifted +0.42 Ha.
    let lead2 = scalar_chain_t1_t2_ha(0.5, 1.0);
    let mut dev2 = build_pristine_supercell(
        &lead2,
        TransportAxis::A2,
        5,
        WrapAroundPolicy::ZeroAllInterSupercell,
        0.42,
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    {
        let h0 = &mut dev2
            .blocks
            .iter_mut()
            .find(|b| b.r == [0, 0, 0])
            .unwrap()
            .matrix;
        h0[(4, 4)].re += 1.5;
        h0[(5, 5)].re += -0.8;
    }
    let lead2_path = tmp.0.join("t1t2_lead_hr.dat");
    let dev2_path = tmp.0.join("t1t2_dev_hr.dat");
    let out_dir2 = tmp.0.join("out_t1t2");
    fs::write(&lead2_path, format_hr_dat(&lead2, "t1t2 lead").unwrap()).unwrap();
    fs::write(
        &dev2_path,
        format_hr_dat(&dev2, "t1t2 2-site defect").unwrap(),
    )
    .unwrap();

    let e2 = [-1.5, -0.5, 0.0, 0.5, 1.5, 2.5];
    let e2_arg = e2
        .iter()
        .map(|e| format!("{e}"))
        .collect::<Vec<_>>()
        .join(",");
    let out2 = tmp
        .command()
        .args([
            "negf-device",
            lead2_path.to_str().unwrap(),
            lead2_path.to_str().unwrap(),
            dev2_path.to_str().unwrap(),
            "--output-dir",
            out_dir2.to_str().unwrap(),
            "--axis",
            "2",
            "--wrap-policy",
            "zero-all",
            "--energy-frame",
            "left-lead",
            "--energies",
            &e2_arg,
            "--eta",
            "1e-9",
        ])
        .output()
        .unwrap();
    assert!(
        out2.status.success(),
        "baandi negf-device t1t2 defect failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out2.stdout),
        String::from_utf8_lossy(&out2.stderr)
    );
    let v2: Value =
        serde_json::from_str(&fs::read_to_string(out_dir2.join("negf_device.json")).unwrap())
            .unwrap();
    let in_mem2 = device_transmission(
        &DeviceJunctionSpec {
            left_lead: &lead2,
            right_lead: &lead2,
            device_supercell: &dev2,
            axis: TransportAxis::A2,
            mapping: DeviceMapping::contiguous(2, 2, 10).unwrap(),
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
        &e2,
        &settings,
    )
    .unwrap();
    let mut max_rt_2 = 0.0_f64;
    for (idx, pt) in v2["points"].as_array().unwrap().iter().enumerate() {
        let t_cli = pt["transmission"].as_f64().unwrap();
        max_rt_2 = max_rt_2.max((t_cli - in_mem2.points[idx].transmission).abs());
    }
    assert!(
        max_rt_2 <= 1e-7,
        "t1t2 defect CLI round-trip err {max_rt_2:.3e} > 1e-7"
    );
    eprintln!(
        "[Gate4-defect] U=2 max_rt={max_rt_u:.3e}, max_analytic={max_analytic_u:.3e}; t1t2 defect max_rt={max_rt_2:.3e}"
    );
}

#[test]
fn cli_negf_device_fail_closed_on_phase_twist_and_h00_mismatch() {
    let tmp = TempCase::new("fail-closed");
    let lead = scalar_chain_t1_t2_ha(0.5, 1.0);
    let lead_path = tmp.0.join("lead_hr.dat");
    fs::write(&lead_path, format_hr_dat(&lead, "lead").unwrap()).unwrap();

    // 1. Pure relative layer phase twist e^{i 0.2} on left_outer_pl ONLY (delta_00 == 0!).
    let mut dev_twist = build_pristine_supercell(
        &lead,
        TransportAxis::A2,
        5,
        WrapAroundPolicy::ZeroAllInterSupercell,
        0.0,
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    let (c_ph, s_ph) = (0.2_f64.cos(), 0.2_f64.sin());
    {
        let h0 = &mut dev_twist
            .blocks
            .iter_mut()
            .find(|b| b.r == [0, 0, 0])
            .unwrap()
            .matrix;
        for i in 0..2 {
            for j in 2..10 {
                let z = h0[(i, j)];
                h0[(i, j)].re = z.re * c_ph + z.im * s_ph;
                h0[(i, j)].im = z.im * c_ph - z.re * s_ph;
                let w = h0[(j, i)];
                h0[(j, i)].re = w.re * c_ph - w.im * s_ph;
                h0[(j, i)].im = w.re * s_ph + w.im * c_ph;
            }
        }
    }
    let twist_path = tmp.0.join("dev_twist_hr.dat");
    fs::write(
        &twist_path,
        format_hr_dat(&dev_twist, "phase twist").unwrap(),
    )
    .unwrap();
    let out_twist = tmp
        .command()
        .args([
            "negf-device",
            lead_path.to_str().unwrap(),
            lead_path.to_str().unwrap(),
            twist_path.to_str().unwrap(),
            "--output-dir",
            tmp.0.join("out_twist").to_str().unwrap(),
            "--axis",
            "2",
            "--wrap-policy",
            "zero-all",
            "--energies",
            "0.0",
        ])
        .output()
        .unwrap();
    assert!(
        !out_twist.status.success(),
        "CLI must fail closed on H01 relative phase twist"
    );
    let stderr_twist = String::from_utf8_lossy(&out_twist.stderr);
    assert!(
        stderr_twist.contains("OuterH01Mismatch"),
        "expected OuterH01Mismatch on stderr, got: {stderr_twist}"
    );

    // 2. Non-scalar H00 perturbation in left_outer_pl.
    let mut dev_h00 = build_pristine_supercell(
        &lead,
        TransportAxis::A2,
        5,
        WrapAroundPolicy::ZeroAllInterSupercell,
        0.0,
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    {
        let h0 = &mut dev_h00
            .blocks
            .iter_mut()
            .find(|b| b.r == [0, 0, 0])
            .unwrap()
            .matrix;
        h0[(0, 0)].re += 0.15;
        h0[(1, 1)].re -= 0.15;
    }
    let h00_path = tmp.0.join("dev_h00_hr.dat");
    fs::write(&h00_path, format_hr_dat(&dev_h00, "h00 mismatch").unwrap()).unwrap();
    let out_h00 = tmp
        .command()
        .args([
            "negf-device",
            lead_path.to_str().unwrap(),
            lead_path.to_str().unwrap(),
            h00_path.to_str().unwrap(),
            "--output-dir",
            tmp.0.join("out_h00").to_str().unwrap(),
            "--axis",
            "2",
            "--wrap-policy",
            "zero-all",
            "--energies",
            "0.0",
        ])
        .output()
        .unwrap();
    assert!(
        !out_h00.status.success(),
        "CLI must fail closed on non-scalar H00 mismatch"
    );
    let stderr_h00 = String::from_utf8_lossy(&out_h00.stderr);
    assert!(
        stderr_h00.contains("OuterH00Mismatch"),
        "expected OuterH00Mismatch on stderr, got: {stderr_h00}"
    );
}
