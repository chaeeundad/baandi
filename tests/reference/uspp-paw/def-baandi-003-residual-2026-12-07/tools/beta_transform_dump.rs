//! DEF-BAANDI-003 diagnostic (not part of the engine): print, for every
//! projector of an augmented UPF as BAANDI reads it, the declared and the
//! effective support index and BAANDI's radial transform
//! beta_i(q) = 4 pi int r u_i(r) j_l(q r) dr at a few q (Bohr^-1).
//! usage: beta_transform_dump <UPF> [q1,q2,...]
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let pp = dft_upf::from_file_any_class(&a[1]).expect("UPF");
    let qs: Vec<f64> = a
        .get(2)
        .map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or_else(|| vec![0.0, 1.0, 3.0, 6.0, 10.0]);
    for (i, p) in pp.projectors().iter().enumerate() {
        let t: Vec<String> = qs
            .iter()
            .map(|&q| format!("{:.15e}", pp.projector_transform(i, q).unwrap()))
            .collect();
        println!(
            "beta {} l {} declared {} support {} q {:?} transform {}",
            i + 1,
            p.l(),
            p.declared_cutoff_index(),
            p.effective_support_index(),
            qs,
            t.join(" ")
        );
    }
}
