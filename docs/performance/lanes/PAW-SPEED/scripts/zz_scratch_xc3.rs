//! SCRATCH (server only, never committed): is xcx unpolarized PBE-c slowness state- or data-dependent?
use std::time::Instant;
use xcx::{Functional, FunctionalId, Spin, XcInput};
fn data(np: usize, lo: f64, hi: f64) -> (Vec<f64>, Vec<f64>) {
    let n: Vec<f64> = (0..np).map(|i| 10f64.powf(lo + (hi - lo) * (i as f64 / np as f64))).collect();
    let sigma = n.iter().enumerate().map(|(i, n)| { let s = 3.0 * ((i * 7919) % 1000) as f64 / 1000.0; let kf = (3.0 * std::f64::consts::PI.powi(2) * n).cbrt(); (2.0 * kf * n * s).powi(2) }).collect();
    (n, sigma)
}
#[test]
#[ignore]
fn scratch_xc3() {
    let np = 100_000;
    let fu = Functional::new(FunctionalId::GgaCPbe, Spin::Unpolarized).unwrap();
    let fp = Functional::new(FunctionalId::GgaCPbe, Spin::Polarized).unwrap();
    for round in 0..3 {
        for (label, lo, hi) in [("high", 0.0, 2.0), ("all", -6.0, 2.0), ("low", -6.0, -2.0), ("all", -6.0, 2.0)] {
            let (n, s) = data(np, lo, hi);
            let t = Instant::now();
            let ru = fu.eval(np, &XcInput::gga(&n, &s)).unwrap();
            let tu = t.elapsed().as_secs_f64() * 1e6 / np as f64;
            let rho2: Vec<f64> = n.iter().flat_map(|v| [0.5 * v, 0.5 * v]).collect();
            let sig3: Vec<f64> = s.iter().flat_map(|v| [0.25 * v, 0.25 * v, 0.25 * v]).collect();
            let t = Instant::now();
            let rp = fp.eval(np, &XcInput::gga(&rho2, &sig3)).unwrap();
            let tp = t.elapsed().as_secs_f64() * 1e6 / np as f64;
            // unpolarized derivatives from the equal-channel polarized ones
            let mut vr = (0usize, 0.0f64); let mut vs = (0usize, 0.0f64);
            for i in 0..np {
                let a = 0.5 * (rp.vrho[2 * i] + rp.vrho[2 * i + 1]);
                let b = 0.25 * (rp.vsigma[3 * i] + rp.vsigma[3 * i + 1] + rp.vsigma[3 * i + 2]);
                if a.to_bits() == ru.vrho[i].to_bits() { vr.0 += 1 } else { vr.1 = vr.1.max(((a - ru.vrho[i]) / ru.vrho[i]).abs()) }
                if b.to_bits() == ru.vsigma[i].to_bits() { vs.0 += 1 } else { vs.1 = vs.1.max(((b - ru.vsigma[i]) / ru.vsigma[i]).abs()) }
            }
            let ex = ru.exc.iter().zip(&rp.exc).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
            println!("SCRATCHXC3 round {round} {label}: unpol {tu:.3} us/pt pol {tp:.3} us/pt; exc identical {ex}/{np}; vrho identical {}/{np} max rel {:.1e}; vsigma identical {}/{np} max rel {:.1e}", vr.0, vr.1, vs.0, vs.1);
        }
    }
}
