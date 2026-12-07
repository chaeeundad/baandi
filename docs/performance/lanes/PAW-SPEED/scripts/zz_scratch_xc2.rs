//! SCRATCH (server only, never committed): xcx unpolarized vs polarized at the SAME physical points.
use std::time::Instant;
use xcx::{Functional, FunctionalId, Spin, XcInput};
fn time(id: FunctionalId, spin: Spin, np: usize, inp: &XcInput) -> (f64, Vec<f64>) {
    let f = Functional::new(id, spin).unwrap();
    let _ = f.eval(np, inp).unwrap();
    let t = Instant::now();
    let mut r = f.eval(np, inp).unwrap();
    for _ in 0..2 { r = f.eval(np, inp).unwrap(); }
    (t.elapsed().as_secs_f64() / 3.0 * 1e6 / np as f64, r.exc)
}
#[test]
#[ignore]
fn scratch_xc2() {
    let np = 200_000usize;
    // log-spaced densities 1e-6..1e2, reduced gradient s in 0..3
    for (label, lo, hi) in [("all", -6.0f64, 2.0f64), ("low n<1e-2", -6.0, -2.0), ("mid", -2.0, 0.0), ("high n>1", 0.0, 2.0)] {
        let n: Vec<f64> = (0..np).map(|i| 10f64.powf(lo + (hi - lo) * (i as f64 / np as f64))).collect();
        let sigma: Vec<f64> = n.iter().enumerate().map(|(i, n)| { let s = 3.0 * ((i * 7919) % 1000) as f64 / 1000.0; let kf = (3.0 * std::f64::consts::PI.powi(2) * n).cbrt(); (2.0 * kf * n * s).powi(2) }).collect();
        let up = XcInput::gga(&n, &sigma);
        let rho2: Vec<f64> = n.iter().flat_map(|v| [0.5 * v, 0.5 * v]).collect();
        let sig3: Vec<f64> = sigma.iter().flat_map(|s| [0.25 * s, 0.25 * s, 0.25 * s]).collect();
        let pp = XcInput::gga(&rho2, &sig3);
        for id in [FunctionalId::GgaCPbe, FunctionalId::GgaXPbe] {
            let (tu, eu) = time(id, Spin::Unpolarized, np, &up);
            let (tp, ep) = time(id, Spin::Polarized, np, &pp);
            let maxrel = eu.iter().zip(&ep).map(|(a, b)| if a.abs() > 0.0 { ((a - b) / a).abs() } else { (a - b).abs() }).fold(0.0, f64::max);
            let ident = eu.iter().zip(&ep).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
            println!("SCRATCHXC2 {label} {id:?}: unpol {tu:.3} us/pt, pol(equal halves) {tp:.3} us/pt, exc max rel diff {maxrel:.2e}, bit-identical {ident}/{np}");
        }
        let lu = XcInput::lda(&n); let lp = XcInput::lda(&rho2);
        let (tu, _) = time(FunctionalId::LdaCPw, Spin::Unpolarized, np, &lu);
        let (tp, _) = time(FunctionalId::LdaCPw, Spin::Polarized, np, &lp);
        println!("SCRATCHXC2 {label} LdaCPw: unpol {tu:.3} us/pt, pol {tp:.3} us/pt");
    }
}
