//! Second independent oracle: TBtrans (SIESTA 5.4.2 suite, Green-function based)
//! on the real parts of the Kwant fixture blocks. Reference data:
//! tests/reference/negf/tbtrans_v1.json from scripts/negf/tbtrans_oracle.py.
//! Band-edge points are identified from this crate's own channel counts at
//! E +- 0.049 (not from TBtrans) and excluded from the gate, as in the design note.

use dft_negf::two_terminal::{
    Lead, SolverSettings, TwoTerminalSystem, open_channels, transmission_at,
};
use faer::Mat;
use num_complex::Complex64 as C64;
use serde_json::Value;

fn load(name: &str) -> Value {
    let p = format!(
        "{}/../../tests/reference/negf/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn real_mat(v: &Value) -> Mat<C64> {
    let re = v["re"].as_array().unwrap();
    let cols = re[0].as_array().unwrap().len();
    Mat::from_fn(re.len(), cols, |i, j| {
        C64::new(re[i][j].as_f64().unwrap(), 0.0)
    })
}

fn real_system(f: &Value) -> TwoTerminalSystem {
    TwoTerminalSystem {
        device: real_mat(&f["device"]),
        left: Lead {
            h00: real_mat(&f["left_h00"]),
            h01: real_mat(&f["left_h01"]),
        },
        v_left_device: real_mat(&f["v_ld"]),
        right: Lead {
            h00: real_mat(&f["right_h00"]),
            h01: real_mat(&f["right_h01"]),
        },
        v_device_right: real_mat(&f["v_dr"]),
        energy_unit: "t (= 1 eV in TBtrans)".into(),
    }
}

fn near_edge(sys: &TwoTerminalSystem, e: f64, k: usize) -> bool {
    let c = |x: f64| {
        (
            open_channels(&sys.left, x, k).unwrap(),
            open_channels(&sys.right, x, k).unwrap(),
        )
    };
    let mid = c(e);
    c(e - 0.049) != mid || c(e + 0.049) != mid
}

fn compare(select_holdout: bool) -> (f64, f64, usize) {
    let kw = load("kwant_v1.json");
    let tb = load("tbtrans_v1.json");
    let s = SolverSettings::default();
    let (mut worst, mut worst_rev, mut n) = (0.0f64, 0.0f64, 0usize);
    for f in tb["fixtures"].as_array().unwrap() {
        let idx = f["kwant_fixture_index"].as_u64().unwrap() as usize;
        let sys = real_system(&kw["fixtures"][idx]);
        let (mut w, mut wr) = (0.0f64, 0.0f64);
        for p in f["points"].as_array().unwrap() {
            if p["holdout"].as_bool().unwrap() != select_holdout {
                continue;
            }
            let e = p["energy"].as_f64().unwrap();
            if near_edge(&sys, e, s.channel_k_points) {
                continue;
            }
            let r = transmission_at(&sys, e, &s).unwrap();
            w = w.max((r.transmission - p["transmission"].as_f64().unwrap()).abs());
            wr = wr
                .max((r.transmission_reverse - p["transmission_reverse"].as_f64().unwrap()).abs());
            n += 1;
        }
        println!(
            "{}: worst |dT| = {w:.3e}, worst |dT_RL| = {wr:.3e}",
            f["name"]
        );
        worst = worst.max(w);
        worst_rev = worst_rev.max(wr);
    }
    (worst, worst_rev, n)
}

#[test]
fn tbtrans_development_set() {
    let (w, wr, n) = compare(false);
    println!("development: {n} points, worst |dT| {w:.3e}, worst |dT_RL| {wr:.3e}");
    assert!(n > 40);
    assert!(w <= 1e-6, "worst |T - T_tbtrans| = {w}");
    assert!(wr <= 1e-6, "worst |T_RL - T_RL,tbtrans| = {wr}");
}

#[test]
fn tbtrans_holdout() {
    let (w, wr, n) = compare(true);
    println!("holdout: {n} points, worst |dT| {w:.3e}, worst |dT_RL| {wr:.3e}");
    assert!(n > 20);
    assert!(w <= 1e-6, "holdout worst |T - T_tbtrans| = {w}");
    assert!(wr <= 1e-6, "holdout worst |T_RL - T_RL,tbtrans| = {wr}");
}
