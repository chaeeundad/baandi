//! SCRATCH (server only, never committed): batching AE+PS one-centre points into one xcx call.
use std::time::Instant;
use xcx::{Functional, FunctionalId, Spin, XcInput};
fn load(f: &str) -> (Vec<f64>, Vec<f64>) {
    let b = std::fs::read(f).unwrap();
    let n = u64::from_le_bytes(b[..8].try_into().unwrap()) as usize;
    let v: Vec<f64> = b[8..].chunks(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    (v[..n].to_vec(), v[n..].to_vec())
}
#[test]
#[ignore]
fn scratch_xc6() {
    let dir = std::env::var("SCRATCH_XC_DUMP").unwrap();
    let (ra, sa) = load(&format!("{dir}/ae-1.bin"));
    let (rp, sp) = load(&format!("{dir}/ps-1.bin"));
    let x = Functional::new(FunctionalId::GgaXPbe, Spin::Unpolarized).unwrap();
    let c = Functional::new(FunctionalId::GgaCPbe, Spin::Polarized).unwrap();
    let half = |r: &[f64], s: &[f64]| (r.iter().flat_map(|v| [0.5 * v, 0.5 * v]).collect::<Vec<_>>(), s.iter().flat_map(|v| [0.25 * v; 3]).collect::<Vec<_>>());
    for rep in 0..3 {
        let t = Instant::now();
        for (r, s) in [(&ra, &sa), (&rp, &sp)] {
            let _ = x.eval(r.len(), &XcInput::gga(r, s)).unwrap();
            let (r2, s3) = half(r, s);
            let _ = c.eval(r.len(), &XcInput::gga(&r2, &s3)).unwrap();
        }
        let sep = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let r: Vec<f64> = ra.iter().chain(&rp).copied().collect();
        let s: Vec<f64> = sa.iter().chain(&sp).copied().collect();
        let _ = x.eval(r.len(), &XcInput::gga(&r, &s)).unwrap();
        let (r2, s3) = half(&r, &s);
        let _ = c.eval(r.len(), &XcInput::gga(&r2, &s3)).unwrap();
        let bat = t.elapsed().as_secs_f64();
        println!("SCRATCHXC6 rep {rep}: 4 calls (AE, PS separately) {sep:.4} s; 2 batched calls {bat:.4} s");
    }
}
