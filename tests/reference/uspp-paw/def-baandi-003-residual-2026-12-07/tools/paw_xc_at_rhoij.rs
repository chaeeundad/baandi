//! DEF-BAANDI-003 diagnostic (not part of the engine): evaluate BAANDI's PAW
//! one-centre Hartree and XC energies for one atom at a given occupancy
//! matrix rho_ij (unpolarized, BAANDI channel order, n x n whitespace text).
//! usage: paw_xc_at_rhoij <UPF> <rho.txt> [pbe|lda-pz|lda-pw] [110|194|302]
use dft_physics::paw::{AngularGrid, LebedevOrder, PawOneCenter, PawSphere, PawXc};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let pp = dft_upf::from_file_any_class(&a[1]).expect("UPF");
    let sphere = PawSphere::from_upf(&pp).expect("PAW sphere");
    let xc = match a.get(3).map(String::as_str).unwrap_or("pbe") {
        "lda-pz" => PawXc::LdaPz,
        "lda-pw" => PawXc::LdaPw,
        _ => PawXc::Pbe,
    };
    let order = LebedevOrder::from_points(a.get(4).map(|s| s.parse().unwrap()).unwrap_or(302)).unwrap();
    let oc = PawOneCenter::new(&sphere, xc, AngularGrid::lebedev(order)).expect("one-centre");
    let rho: Vec<f64> = std::fs::read_to_string(&a[2])
        .unwrap()
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect();
    assert_eq!(rho.len(), oc.channel_count() * oc.channel_count());
    let e = oc.evaluate_energy(&[rho]).expect("evaluate");
    println!("channels {:?}", oc.channels());
    println!(
        "xc {:?} lebedev {} | E_H AE {:.10} PS {:.10} dH {:.10} | E_xc AE {:.10} PS {:.10} dXC {:.10} | total {:.10} Ha",
        xc, order.points(), e.hartree_ae_ha, e.hartree_ps_ha, e.energy_hartree_ha,
        e.xc_ae_ha, e.xc_ps_ha, e.energy_xc_ha, e.total_ha
    );
}
