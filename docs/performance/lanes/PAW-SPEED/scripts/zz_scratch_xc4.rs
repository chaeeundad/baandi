//! SCRATCH (server only, never committed): xcx timing on REAL one-centre (rho, sigma) of Si PAW.
use std::time::Instant;
use dft_physics::paw::{AngularGrid, LebedevOrder, PawOneCenter, PawSphere, PawXc};
use xcx::{Functional, FunctionalId, Spin, XcInput};
fn load(f: &str) -> (Vec<f64>, Vec<f64>) {
    let b = std::fs::read(f).unwrap();
    let n = u64::from_le_bytes(b[..8].try_into().unwrap()) as usize;
    let v: Vec<f64> = b[8..].chunks(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    (v[..n].to_vec(), v[n..].to_vec())
}
#[test]
#[ignore]
fn scratch_xc4() {
    let dir = std::env::var("SCRATCH_XC_DUMP").unwrap();
    let path = std::env::var("BAANDI_PAW_UPF").unwrap();
    let pp = dft_upf::parse_upf_any_class(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let s = PawSphere::from_upf(&pp).unwrap();
    let oc = PawOneCenter::new(&s, PawXc::Pbe, AngularGrid::lebedev(LebedevOrder::L302)).unwrap();
    let nb = oc.channel_count();
    let occ = &pp.paw().unwrap().occupations;
    let mut rho = vec![0.0; nb * nb];
    for (i, &(a, l, _)) in oc.channels().iter().enumerate() { rho[i * nb + i] = occ[a] / (2 * l + 1) as f64; }
    let t = Instant::now(); oc.evaluate(&[rho.clone()]).unwrap(); println!("SCRATCHXC4 full evaluate {:.3} s", t.elapsed().as_secs_f64());
    for kind in ["ae", "ps"] {
        let (r, sg) = load(&format!("{dir}/{kind}-1.bin"));
        let np = r.len();
        // what the engine passes: screened points zeroed (n <= 1e-10 style) is done inside evaluate; replicate roughly: pass as is
        let fu_c = Functional::new(FunctionalId::GgaCPbe, Spin::Unpolarized).unwrap();
        let fu_x = Functional::new(FunctionalId::GgaXPbe, Spin::Unpolarized).unwrap();
        let fp_c = Functional::new(FunctionalId::GgaCPbe, Spin::Polarized).unwrap();
        let rho2: Vec<f64> = r.iter().flat_map(|v| [0.5 * v, 0.5 * v]).collect();
        let sig3: Vec<f64> = sg.iter().flat_map(|v| [0.25 * v, 0.25 * v, 0.25 * v]).collect();
        for rep in 0..2 {
            let t = Instant::now(); let _ = fu_x.eval(np, &XcInput::gga(&r, &sg)).unwrap(); let tx = t.elapsed().as_secs_f64();
            let t = Instant::now(); let ru = fu_c.eval(np, &XcInput::gga(&r, &sg)).unwrap(); let tc = t.elapsed().as_secs_f64();
            let t = Instant::now(); let rp = fp_c.eval(np, &XcInput::gga(&rho2, &sig3)).unwrap(); let tp = t.elapsed().as_secs_f64();
            let same = (0..np).filter(|&i| ru.exc[i].to_bits() == rp.exc[i].to_bits()
                && ru.vrho[i].to_bits() == (0.5 * (rp.vrho[2*i] + rp.vrho[2*i+1])).to_bits()
                && ru.vsigma[i].to_bits() == (0.25 * (rp.vsigma[3*i] + rp.vsigma[3*i+1] + rp.vsigma[3*i+2])).to_bits()).count();
            println!("SCRATCHXC4 {kind} rep {rep}: np {np}: X unpol {:.3} us/pt, C unpol {:.3} us/pt, C pol-equal {:.3} us/pt; exc/vrho/vsigma identical {same}/{np}", 1e6*tx/np as f64, 1e6*tc/np as f64, 1e6*tp/np as f64);
        }
        // per density decade timing of C unpol
        for dec in -12..5 {
            let idx: Vec<usize> = (0..np).filter(|&i| r[i] > 0.0 && r[i].log10().floor() as i32 == dec).collect();
            if idx.len() < 2000 { continue; }
            let rr: Vec<f64> = idx.iter().map(|&i| r[i]).collect(); let ss: Vec<f64> = idx.iter().map(|&i| sg[i]).collect();
            let t = Instant::now(); let _ = fu_c.eval(rr.len(), &XcInput::gga(&rr, &ss)).unwrap(); let tc = t.elapsed().as_secs_f64();
            let r2: Vec<f64> = rr.iter().flat_map(|v| [0.5 * v, 0.5 * v]).collect(); let s3: Vec<f64> = ss.iter().flat_map(|v| [0.25 * v, 0.25 * v, 0.25 * v]).collect();
            let t = Instant::now(); let _ = fp_c.eval(rr.len(), &XcInput::gga(&r2, &s3)).unwrap(); let tp = t.elapsed().as_secs_f64();
            println!("SCRATCHXC4 {kind} n in 1e{dec}: {} points, C unpol {:.3} us/pt, pol-equal {:.3} us/pt", idx.len(), 1e6*tc/idx.len() as f64, 1e6*tp/idx.len() as f64);
        }
        let nonpos = r.iter().filter(|v| **v <= 0.0).count();
        println!("SCRATCHXC4 {kind}: nonpositive {nonpos}, max n {:.3e}, max sigma {:.3e}", r.iter().cloned().fold(0.0, f64::max), sg.iter().cloned().fold(0.0, f64::max));
    }
}
