//! SCRATCH (server only, never committed): denormal hypothesis for xcx unpolarized PBE-c window 0.1<=n<10.
use std::time::Instant;
use xcx::{Functional, FunctionalId, Spin, XcInput};
#[allow(deprecated)]
fn set_ftz_daz(on: bool) {
    unsafe {
        use std::arch::x86_64::{_mm_getcsr, _mm_setcsr};
        let c = _mm_getcsr();
        _mm_setcsr(if on { c | 0x8040 } else { c & !0x8040 });
    }
}
#[test]
#[ignore]
fn scratch_xc5() {
    let np = 100_000;
    let fu = Functional::new(FunctionalId::GgaCPbe, Spin::Unpolarized).unwrap();
    for (lo, hi) in [(-2.0f64, -1.0f64), (-1.0, 0.0), (0.0, 1.0), (1.0, 2.0)] {
        let n: Vec<f64> = (0..np).map(|i| 10f64.powf(lo + (hi - lo) * (i as f64 / np as f64))).collect();
        let s: Vec<f64> = n.iter().map(|n| 0.3 * n.powf(8.0 / 3.0)).collect();
        for ftz in [false, true, false] {
            set_ftz_daz(ftz);
            let t = Instant::now();
            let r = fu.eval(np, &XcInput::gga(&n, &s)).unwrap();
            let tu = 1e6 * t.elapsed().as_secs_f64() / np as f64;
            set_ftz_daz(false);
            println!("SCRATCHXC5 n in [1e{lo},1e{hi}) FTZ/DAZ {ftz}: C unpol {tu:.3} us/pt (exc[0] {:e})", r.exc[0]);
        }
    }
    // single-point sweep in rs to find the window edges
    let mut prev = 0.0;
    for k in 0..60 {
        let n = 10f64.powf(-2.0 + 4.0 * k as f64 / 60.0);
        let nn = vec![n; 20000]; let ss = vec![0.3 * n.powf(8.0 / 3.0); 20000];
        let t = Instant::now(); let _ = fu.eval(20000, &XcInput::gga(&nn, &ss)).unwrap();
        let tu = 1e6 * t.elapsed().as_secs_f64() / 20000.0;
        let rs = (3.0 / (4.0 * std::f64::consts::PI * n)).cbrt();
        if (tu > 1.0) != (prev > 1.0) { println!("SCRATCHXC5 edge near n {n:.4e} rs {rs:.4}: {tu:.3} us/pt"); }
        prev = tu;
    }
}
