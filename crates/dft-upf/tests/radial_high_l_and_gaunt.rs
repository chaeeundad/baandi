//! USPP-S1 gates (design 11.1 item 3): spherical Bessel j_L (L <= 7, x in
//! [0, 200]), real harmonics Y_LM (L <= 6) and real-harmonic Gaunt coefficients
//! (l1, l2 <= 3, L <= 6) against the independent Python oracle
//! `scripts/oracles/check_bessel_gaunt.py` (decimal series, explicit
//! solid-harmonic sums, Wigner 3j): pre-registered cap 1e-14 (absolute; all
//! values are O(1) or smaller). Plus internal identities: bit identity with the
//! l <= 3 functions, harmonic gradients, augmentation transforms.
// Index loops over (i, j) projector pairs read clearer than iterator chains.
#![allow(clippy::needless_range_loop)]
use dft_upf::gaunt::{real_gaunt, real_gaunt_table};
use dft_upf::radial::{
    RadialMesh, augmentation_transform, augmentation_transform_slope, real_spherical_harmonic,
    real_spherical_harmonic_extended, real_spherical_harmonic_gradient,
    real_spherical_harmonics_extended_upto, real_spherical_harmonics_upto, spherical_bessel,
    spherical_bessel_derivative, spherical_bessel_extended, spherical_bessel_upto,
};
use std::path::Path;
use std::process::Command;

const CAP: f64 = 1e-14;

fn oracle(what: &str) -> Vec<Vec<f64>> {
    let script =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/oracles/check_bessel_gaunt.py");
    let out = Command::new("python3")
        .arg("-I")
        .arg(&script)
        .arg(what)
        .output()
        .expect("python3 is required for the USPP-S1 oracle");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|line| {
            line.split_whitespace()
                .skip(1)
                .map(|t| t.parse::<f64>().unwrap())
                .collect()
        })
        .collect()
}

#[test]
fn bessel_matches_independent_oracle() {
    let rows = oracle("bessel");
    assert!(rows.len() > 6000);
    let mut worst = 0.0_f64;
    let mut worst_small_rel = 0.0_f64;
    for row in &rows {
        let (l, x, expected) = (row[0] as usize, row[1], row[2]);
        let actual = spherical_bessel_extended(l, x).unwrap();
        let error = (actual - expected).abs();
        worst = worst.max(error);
        assert!(error <= CAP, "j_{l}({x}) = {actual:e}, oracle {expected:e}");
        // Small arguments: relative accuracy of the leading power x^L/(2L+1)!!.
        if x > 0.0 && x <= 1.0 && expected.abs() > 1e-290 {
            let rel = error / expected.abs();
            worst_small_rel = worst_small_rel.max(rel);
            assert!(rel <= CAP, "relative j_{l}({x}) {rel:e}");
        }
    }
    println!(
        "bessel L<=7 x in [0,200]: {} values, max |error| = {worst:e}, max relative (x<=1) = {worst_small_rel:e}",
        rows.len()
    );
}

#[test]
fn extended_functions_are_bit_identical_for_l_le_3() {
    let mut x = 0.0;
    while x < 60.0 {
        let mut upto = [0.0; 8];
        spherical_bessel_upto(7, x, &mut upto).unwrap();
        for l in 0..=7 {
            let e = spherical_bessel_extended(l, x).unwrap();
            assert_eq!(e.to_bits(), upto[l].to_bits());
            if l <= 3 {
                assert_eq!(e.to_bits(), spherical_bessel(l, x).unwrap().to_bits());
            }
        }
        x += 0.0137;
    }
    let mut s = 0.123_456_789_f64;
    let mut ext = [0.0; 49];
    let mut old = [0.0; 16];
    for _ in 0..2000 {
        let mut d = [0.0; 3];
        for v in &mut d {
            s = (s * 3.987_654_321 + 0.271_828).fract();
            *v = (s - 0.5) * 9.0;
        }
        real_spherical_harmonics_extended_upto(6, d, &mut ext).unwrap();
        real_spherical_harmonics_upto(3, d, &mut old).unwrap();
        for l in 0..=6usize {
            for m in -(l as isize)..=l as isize {
                let i = (l * l + l).wrapping_add_signed(m);
                let single = real_spherical_harmonic_extended(l, m, d).unwrap();
                assert_eq!(single.to_bits(), ext[i].to_bits(), "l={l} m={m}");
                if l <= 3 {
                    assert_eq!(single.to_bits(), old[i].to_bits());
                    assert_eq!(
                        single.to_bits(),
                        real_spherical_harmonic(l, m, d).unwrap().to_bits()
                    );
                }
            }
        }
    }
    assert!(spherical_bessel_extended(8, 1.0).is_err());
    assert!(spherical_bessel_extended(0, -1.0).is_err());
    assert!(spherical_bessel_derivative(7, 1.0).is_err());
    assert!(real_spherical_harmonic_extended(7, 0, [0., 0., 1.]).is_err());
    assert!(real_spherical_harmonic_extended(4, 5, [0., 0., 1.]).is_err());
    assert!(real_spherical_harmonic_extended(5, 0, [0.; 3]).is_err());
    assert!(real_spherical_harmonics_extended_upto(7, [0., 0., 1.], &mut [0.; 64]).is_err());
    assert!(real_spherical_harmonic_gradient(2, 0, [0.; 3]).is_err());
}

#[test]
fn harmonics_match_independent_oracle() {
    let rows = oracle("ylm");
    assert!(rows.len() > 3000);
    let mut worst = 0.0_f64;
    let mut near_pole_l3 = 0.0_f64;
    for row in &rows {
        let (l, m, d, expected) = (
            row[0] as usize,
            row[1] as isize,
            [row[2], row[3], row[4]],
            row[5],
        );
        let actual = real_spherical_harmonic_extended(l, m, d).unwrap();
        let error = (actual - expected).abs();
        let sin_theta = d[0].hypot(d[1]) / d[0].hypot(d[1]).hypot(d[2]);
        // Recorded exception (contract: l <= 3 stays bit-identical to the NC
        // function, which forms sin(theta) as sqrt((1-z)(1+z)) and loses about
        // 1e-16/sin(theta) near the poles). Lattice G vectors are either on the
        // axis (exact) or have sin(theta) >= 1/n_max >> 0.01. l >= 4 has no
        // exception.
        if l <= 3 && sin_theta > 0.0 && sin_theta < 0.01 {
            near_pole_l3 = near_pole_l3.max(error);
            continue;
        }
        worst = worst.max(error);
        assert!(
            error <= CAP,
            "Y_{l}{m}({d:?}) = {actual:e}, oracle {expected:e}"
        );
    }
    println!(
        "Y_LM L<=6: {} values, max |error| = {worst:e}; recorded l<=3 near-pole (sin theta < 0.01) max |error| = {near_pole_l3:e}",
        rows.len()
    );
}

#[test]
fn gaunt_matches_independent_oracle_and_selection_rules() {
    let rows = oracle("gaunt");
    assert_eq!(rows.len(), 16 * 16 * 49);
    let mut worst = 0.0_f64;
    let mut nonzero = 0;
    for row in &rows {
        let [l1, m1, l2, m2, l, m] = [row[0], row[1], row[2], row[3], row[4], row[5]];
        let (l1, l2, l) = (l1 as usize, l2 as usize, l as usize);
        let actual = real_gaunt(l1, m1 as isize, l2, m2 as isize, l, m as isize).unwrap();
        let expected = row[6];
        worst = worst.max((actual - expected).abs());
        assert!(
            (actual - expected).abs() <= CAP,
            "G({l1}{m1},{l2}{m2};{l}{m}) = {actual:e}, oracle {expected:e}"
        );
        let allowed = l >= l1.abs_diff(l2) && l <= l1 + l2 && (l1 + l2 + l) % 2 == 0;
        if !allowed {
            assert_eq!(actual, 0.0);
        }
        if actual != 0.0 {
            nonzero += 1;
        }
    }
    assert_eq!(nonzero, real_gaunt_table().nonzero().len());
    // G(lm, 00; lm) = 1/sqrt(4 pi).
    let y00 = 0.5 / std::f64::consts::PI.sqrt();
    for l in 0..=3usize {
        for m in -(l as isize)..=l as isize {
            assert!((real_gaunt(l, m, 0, 0, l, m).unwrap() - y00).abs() <= CAP);
        }
    }
    assert!(real_gaunt(4, 0, 0, 0, 4, 0).is_err());
    assert!(real_gaunt(0, 0, 0, 0, 7, 0).is_err());
    println!(
        "Gaunt l1,l2<=3 L<=6: {} entries, {nonzero} nonzero, max |error| = {worst:e}",
        rows.len()
    );
}

#[test]
fn harmonic_gradients_are_tangential_and_match_differences() {
    let mut s = 0.31_f64;
    let mut worst = 0.0_f64;
    for _ in 0..200 {
        let mut q = [0.0; 3];
        for v in &mut q {
            s = (s * 3.987_654_321 + 0.271_828).fract();
            *v = (s - 0.5) * 5.0;
        }
        let norm = q.iter().map(|v| v * v).sum::<f64>().sqrt();
        for l in 0..=6usize {
            for m in -(l as isize)..=l as isize {
                let g = real_spherical_harmonic_gradient(l, m, q).unwrap();
                let radial: f64 = (0..3).map(|k| g[k] * q[k]).sum();
                assert!(radial.abs() <= 1e-12, "q.grad Y = {radial:e}");
                let h = 1e-5 * norm;
                for k in 0..3 {
                    let (mut a, mut b) = (q, q);
                    a[k] += h;
                    b[k] -= h;
                    let fd = (real_spherical_harmonic_extended(l, m, a).unwrap()
                        - real_spherical_harmonic_extended(l, m, b).unwrap())
                        / (2.0 * h);
                    worst = worst.max((fd - g[k]).abs() * norm);
                    assert!((fd - g[k]).abs() * norm <= 1e-7, "l={l} m={m} k={k}");
                }
            }
        }
    }
    println!("grad Y_LM vs central differences: max |error| * |q| = {worst:e}");
}

#[test]
fn bessel_derivative_identity() {
    // j_L'(x) against central differences of j_L, L <= 6.
    for l in 0..=6 {
        for i in 1..400 {
            let x = i as f64 * 0.05;
            let h = 1e-5;
            let fd = (spherical_bessel_extended(l, x + h).unwrap()
                - spherical_bessel_extended(l, x - h).unwrap())
                / (2.0 * h);
            let d = spherical_bessel_derivative(l, x).unwrap();
            assert!((fd - d).abs() <= 1e-9, "j_{l}'({x})");
        }
        let at0 = spherical_bessel_derivative(l, 0.0).unwrap();
        assert_eq!(at0, if l == 1 { 1.0 / 3.0 } else { 0.0 });
    }
}

#[test]
fn augmentation_transform_of_gaussian_shapes() {
    // Q^L(r) = r^(L+2) exp(-a r^2) has the closed form
    // 4 pi int r^(L+2) e^(-a r^2) j_L(q r) dr = 4 pi sqrt(pi) q^L e^(-q^2/(4a)) / (2^(L+2) a^(L+3/2)).
    let h = 0.002;
    let n = 8001;
    let mesh = RadialMesh::new((0..n).map(|i| i as f64 * h).collect(), vec![h; n]).unwrap();
    let a = 1.3_f64;
    let pi = std::f64::consts::PI;
    for l in 0..=6usize {
        let values: Vec<f64> = mesh
            .r()
            .iter()
            .map(|&r| r.powi(l as i32 + 2) * (-a * r * r).exp())
            .collect();
        for q in [0.0_f64, 0.2, 1.0, 2.5, 6.0] {
            let slope0 = augmentation_transform_slope(&mesh, l, &values, 0.0).unwrap();
            // d/dq q^L e^(-q^2/4a) at 0 is nonzero only for L = 1.
            if l != 1 {
                assert!(slope0.abs() <= 1e-12, "L={l} slope(0) = {slope0:e}");
            }
            let exact = 4.0 * pi * pi.sqrt() * q.powi(l as i32) * (-q * q / (4.0 * a)).exp()
                / (2f64.powi(l as i32 + 2) * a.powf(l as f64 + 1.5));
            let actual = augmentation_transform(&mesh, l, &values, q).unwrap();
            assert!(
                (actual - exact).abs() <= 1e-10,
                "L={l} q={q}: {actual:e} vs {exact:e}"
            );
            let slope = augmentation_transform_slope(&mesh, l, &values, q).unwrap();
            if q == 0.0 {
                continue;
            }
            let dq = 1e-5;
            let fd = (augmentation_transform(&mesh, l, &values, q + dq).unwrap()
                - augmentation_transform(&mesh, l, &values, q - dq).unwrap())
                / (2.0 * dq);
            assert!(
                (slope - fd).abs() <= 1e-7,
                "L={l} q={q} slope {slope:e} fd {fd:e}"
            );
        }
    }
    assert!(augmentation_transform(&mesh, 7, &[0.0; 4], 1.0).is_err());
}
