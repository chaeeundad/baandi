//! Independent oracle: Kwant 1.5 scattering matrix on identical blocks
//! (design note section 7). Reference data: tests/reference/negf/kwant_v1.json,
//! produced by scripts/negf/kwant_oracle.py in an external environment.
//! Development gate: non-edge, non-holdout points. Holdout points (section 8)
//! are checked by `kwant_holdout`, which was run once after development.

use dft_negf::two_terminal::{Lead, SolverSettings, TwoTerminalSystem, transmission_at};
use faer::Mat;
use num_complex::Complex64 as C64;
use serde_json::Value;

fn mat(v: &Value) -> Mat<C64> {
    let re = v["re"].as_array().unwrap();
    let im = v["im"].as_array().unwrap();
    let rows = re.len();
    let cols = re[0].as_array().unwrap().len();
    Mat::from_fn(rows, cols, |i, j| {
        C64::new(re[i][j].as_f64().unwrap(), im[i][j].as_f64().unwrap())
    })
}

fn load() -> Value {
    let p = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/reference/negf/kwant_v1.json"
    );
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn system(f: &Value) -> TwoTerminalSystem {
    TwoTerminalSystem {
        device: mat(&f["device"]),
        left: Lead {
            h00: mat(&f["left_h00"]),
            h01: mat(&f["left_h01"]),
        },
        v_left_device: mat(&f["v_ld"]),
        right: Lead {
            h00: mat(&f["right_h00"]),
            h01: mat(&f["right_h01"]),
        },
        v_device_right: mat(&f["v_dr"]),
        energy_unit: f["energy_unit"].as_str().unwrap().to_string(),
    }
}

/// Returns (worst |T - T_kwant|, worst |T - (N_L - R_LL)|, points, channel mismatches).
fn compare(select_holdout: bool) -> (f64, f64, usize, usize) {
    let data = load();
    let s = SolverSettings::default();
    let (mut worst_t, mut worst_r, mut n, mut chan) = (0.0f64, 0.0f64, 0usize, 0usize);
    for f in data["fixtures"].as_array().unwrap() {
        let sys = system(f);
        let (mut wt, mut wr) = (0.0f64, 0.0f64);
        for p in f["points"].as_array().unwrap() {
            if p["band_edge"].as_bool().unwrap()
                || p["holdout"].as_bool().unwrap() != select_holdout
            {
                continue;
            }
            let e = p["energy"].as_f64().unwrap();
            let r = transmission_at(&sys, e, &s)
                .unwrap_or_else(|err| panic!("{} E = {e}: {err}", f["name"]));
            let tk = p["transmission"].as_f64().unwrap();
            let nl = p["open_left"].as_u64().unwrap() as f64;
            let rk = p["reflection_left"].as_f64().unwrap();
            wt = wt.max((r.transmission - tk).abs());
            wr = wr.max((r.transmission - (nl - rk)).abs());
            if r.open_channels_left.map(|x| x as u64) != p["open_left"].as_u64()
                || r.open_channels_right.map(|x| x as u64) != p["open_right"].as_u64()
            {
                chan += 1;
            }
            n += 1;
        }
        println!(
            "{}: worst |dT| = {wt:.3e}, worst |T - (N_L - R_LL)| = {wr:.3e}",
            f["name"]
        );
        worst_t = worst_t.max(wt);
        worst_r = worst_r.max(wr);
    }
    (worst_t, worst_r, n, chan)
}

#[test]
fn kwant_development_set() {
    let (wt, wr, n, chan) = compare(false);
    println!(
        "development: {n} points, worst |dT| {wt:.3e}, worst conservation {wr:.3e}, channel mismatches {chan}"
    );
    assert!(n > 50);
    assert!(wt <= 1e-6, "worst |T - T_kwant| = {wt}");
    assert!(wr <= 1e-6, "worst |T - (N_L - R_LL)| = {wr}");
    assert_eq!(chan, 0);
}

#[test]
fn kwant_holdout() {
    let (wt, wr, n, chan) = compare(true);
    println!(
        "holdout: {n} points, worst |dT| {wt:.3e}, worst conservation {wr:.3e}, channel mismatches {chan}"
    );
    assert!(n > 20);
    assert!(wt <= 1e-6, "holdout worst |T - T_kwant| = {wt}");
    assert!(wr <= 1e-6, "holdout worst |T - (N_L - R_LL)| = {wr}");
    assert_eq!(chan, 0);
}
