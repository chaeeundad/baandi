//! DEF-BAANDI-003 diagnostic (not part of the engine): central finite-difference
//! check of BAANDI's one-centre D_ij^PAW = d E_PAW / d rho_ij at a given rho_ij.
//! usage: paw_dij_fd <UPF> <rho.txt> [pbe|lda-pz] [h]
use dft_physics::paw::{AngularGrid, LebedevOrder, PawOneCenter, PawSphere, PawXc};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let pp = dft_upf::from_file_any_class(&a[1]).expect("UPF");
    let sphere = PawSphere::from_upf(&pp).expect("PAW sphere");
    let xc = match a.get(3).map(String::as_str).unwrap_or("pbe") {
        "lda-pz" => PawXc::LdaPz,
        _ => PawXc::Pbe,
    };
    let h: f64 = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(1e-4);
    let oc = PawOneCenter::new(&sphere, xc, AngularGrid::lebedev(LebedevOrder::L302)).unwrap();
    let rho: Vec<f64> = std::fs::read_to_string(&a[2]).unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect();
    let n = oc.channel_count();
    let full = oc.evaluate(&[rho.clone()]).unwrap();
    let d = &full.d_paw_per_spin[0];
    let mut worst = (0.0f64, 0, 0);
    for i in 0..n {
        for j in i..n {
            let mut p = rho.clone();
            let mut m = rho.clone();
            p[i * n + j] += h;
            m[i * n + j] -= h;
            if i != j {
                p[j * n + i] += h;
                m[j * n + i] -= h;
            }
            let ep = oc.evaluate_energy(&[p]).unwrap().total_ha;
            let em = oc.evaluate_energy(&[m]).unwrap().total_ha;
            let fd = (ep - em) / (2.0 * h);
            let an = if i == j { d[i * n + i] } else { d[i * n + j] + d[j * n + i] };
            let err = (fd - an).abs();
            if rho[i * n + i].abs() > 0.0 && (i == j || rho[i * n + j].abs() > 1e-3) {
                println!("ij {:2} {:2} rho {:+.6e} D_analytic {:+.10e} D_fd {:+.10e} diff {:+.2e}", i, j, rho[i * n + j], an, fd, fd - an);
            }
            if err > worst.0 {
                worst = (err, i, j);
            }
        }
    }
    println!("xc {:?} h {:e} max |fd - analytic| {:.3e} at ({}, {}) over all {} pairs", xc, h, worst.0, worst.1, worst.2, n * (n + 1) / 2);
}
