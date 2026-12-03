//! Author: Codex. External-density diagnostic; no production arithmetic changes.
use dft_geometry::Cell;
use dft_physics::{data::*, hartree};

fn compensated(xs: impl Iterator<Item = f64>) -> f64 {
    let (mut sum, mut correction) = (0.0_f64, 0.0_f64);
    for x in xs {
        let next = sum + x;
        correction += if sum.abs() >= x.abs() {
            (sum - next) + x
        } else {
            (x - next) + sum
        };
        sum = next;
    }
    sum + correction
}

#[test]
#[ignore = "external density; run in release on H200 with PWAO_DENSITY_BIN"]
fn external_density_hartree_identity() {
    let path = std::env::var("PWAO_DENSITY_BIN").expect("density path");
    let bytes = std::fs::read(path).unwrap();
    let values: Vec<f64> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_le_bytes(*b))
        .collect();
    let n = Array3::from_shape_vec([120, 120, 120], values).unwrap();
    let cell = Cell::from_user_rows_bohr([[20., 0., 0.], [0., 20., 0.], [0., 0., 20.]]).unwrap();
    let dv = cell.volume_bohr3() / n.len() as f64;
    let mut fft = FftPlan3d::new([120, 120, 120]).unwrap();
    let h = hartree::evaluate(&n, &cell, &mut fft).unwrap();
    let terms = || n.iter().zip(&h.potential).map(|(n, v)| n * v.re);
    let real_naive = dv * terms().sum::<f64>();
    let real_compensated = dv * compensated(terms());
    let mut rho_g = Array3::zeros(n.raw_dim());
    fft.to_reciprocal(&n.mapv(|x| Complex64::new(x.max(0.), 0.)), &mut rho_g)
        .unwrap();
    let g2 = hartree::squared_frequencies(&cell, [120, 120, 120]).unwrap();
    let reciprocal_compensated = cell.volume_bohr3()
        * compensated(rho_g.iter().zip(&g2).map(|(z, g)| {
            if *g == 0. {
                0.
            } else {
                4. * std::f64::consts::PI / g * z.norm_sqr()
            }
        }));
    println!("twice_hartree_naive_ha={:.17e}", 2. * h.energy.0);
    println!("density_potential_naive_ha={real_naive:.17e}");
    println!("density_potential_compensated_ha={real_compensated:.17e}");
    println!("twice_hartree_compensated_ha={reciprocal_compensated:.17e}");
    println!(
        "naive_identity_defect_ha={:.17e}",
        2. * h.energy.0 - real_naive
    );
    println!(
        "compensated_identity_defect_ha={:.17e}",
        reciprocal_compensated - real_compensated
    );
    let accurate = hartree::evaluate_compensated(&n, &cell, &mut fft).unwrap();
    assert_eq!(h.potential, accurate.potential);
    assert_eq!(h.reciprocal_potential, accurate.reciprocal_potential);
    let repaired_defect = 2. * accurate.energy.0 - real_compensated;
    println!("repaired_identity_defect_ha={repaired_defect:.17e}");
    assert!(repaired_defect.abs() < 2e-11, "Hartree identity, Ha");
}

/// Broad reciprocal spectra in two cell shapes; no external pseudopotentials.
#[test]
#[ignore = "large FFT grids; cargo test --release -p dft-engine --test pwao_hartree_diagnostic manufactured -- --ignored --nocapture"]
fn manufactured_localized_density_identity() {
    for rows in [
        [[20., 0., 0.], [0., 20., 0.], [0., 0., 20.]],
        [[18., 0.3, 0.], [1.2, 21., 0.4], [0.1, 0.7, 24.]],
    ] {
        let cell = Cell::from_user_rows_bohr(rows).unwrap();
        let dims = [96, 100, 108];
        let n = Array3::from_shape_fn(dims, |(i, j, k)| {
            let f = [
                i as f64 / dims[0] as f64,
                j as f64 / dims[1] as f64,
                k as f64 / dims[2] as f64,
            ];
            1e-5 + [[0.25, 0.4, 0.5], [0.7, 0.6, 0.35]]
                .iter()
                .map(|c| {
                    let r2: f64 = (0..3)
                        .map(|a| {
                            let d = f[a] - c[a];
                            let d = d - d.round();
                            d * d
                        })
                        .sum();
                    12. * (-r2 / 0.002).exp()
                })
                .sum::<f64>()
        });
        let mut fft = FftPlan3d::new(dims).unwrap();
        let old = hartree::evaluate(&n, &cell, &mut fft).unwrap();
        let fixed = hartree::evaluate_compensated(&n, &cell, &mut fft).unwrap();
        assert_eq!(old.potential, fixed.potential);
        let integral = cell.volume_bohr3() / n.len() as f64
            * compensated(n.iter().zip(&fixed.potential).map(|(n, v)| n * v.re));
        println!(
            "volume={} old_defect_ha={:.17e} fixed_defect_ha={:.17e}",
            cell.volume_bohr3(),
            2. * old.energy.0 - integral,
            2. * fixed.energy.0 - integral
        );
        assert!((2. * fixed.energy.0 - integral).abs() < 1e-10);
    }
}
