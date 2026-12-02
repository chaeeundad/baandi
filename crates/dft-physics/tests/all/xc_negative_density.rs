//! ADR 0046 amendment (2026-12-02): `[xc] negative_density`, through the run
//! switch `XC_NEGATIVE`. `screen` is the engine rule; `abs` evaluates points
//! with n < -1e-10 at |n| with LDA only (energy eps(|n|) times the signed n,
//! potential v(|n|)). Checked on the serial unpolarized PBE evaluators:
//! - a positive density gives the same bits under both values;
//! - with negative points, the energy difference equals the independent LDA
//!   sum over those points and the potential there equals v_LDA(|n|), while
//!   every other point keeps its bits.
use dft_geometry::Cell;
use dft_numerics::{FftPlan3d, switches::RunConfig};
use dft_physics::{gga, pbe_pw92::Pw92Prefactor as A};
use ndarray::Array3;
use std::f64::consts::PI;

fn field(dims: [usize; 3], offset: f64) -> Array3<f64> {
    Array3::from_shape_fn(dims, |(i, j, k)| {
        offset
            + 0.15 * (2. * PI * i as f64 / dims[0] as f64).cos()
            + 0.01 * ((j + 2 * k) as f64).sin()
    })
}

/// Independent LDA (Slater exchange, PW92 correlation) energy per particle and
/// potential at density `n > 0`, PW92 prefactor `a`.
fn lda(n: f64, a: f64) -> (f64, f64) {
    let ex = -0.75 * (3. / PI).cbrt() * n.cbrt();
    let rs = (3. / (4. * PI * n)).cbrt();
    let (a1, b1, b2, b3, b4) = (0.21370, 7.5957, 3.5876, 1.6382, 0.49294);
    let q = 2. * a * (b1 * rs.sqrt() + b2 * rs + b3 * rs.powf(1.5) + b4 * rs * rs);
    let ec = -2. * a * (1. + a1 * rs) * (1. + 1. / q).ln();
    let dq = 2. * a * (0.5 * b1 / rs.sqrt() + b2 + 1.5 * b3 * rs.sqrt() + 2. * b4 * rs);
    let dec = -2. * a * a1 * (1. + 1. / q).ln() + 2. * a * (1. + a1 * rs) * dq / (q * q + q);
    (ex + ec, 4. / 3. * ex + ec - rs / 3. * dec)
}

#[test]
fn screen_and_abs_rules() {
    let cell = Cell::from_user_rows_bohr([[5., 0., 0.], [1., 6., 0.], [0.5, 1., 7.]]).unwrap();
    let dims = [12, 8, 10];
    let weight = cell.volume_bohr3() / (dims.iter().product::<usize>() as f64);
    let abs = RunConfig::from_pairs(&[("xc_negative", "abs")]).unwrap();
    let screen = RunConfig::from_pairs(&[("xc_negative", "screen")]).unwrap();
    for prefactor in [None, Some(A::Original), Some(A::Modified)] {
        let eval = |n: &Array3<f64>, config: &RunConfig| {
            let _scope = config.enter();
            let mut fft = FftPlan3d::new(dims).unwrap();
            match prefactor {
                None => gga::evaluate(n, &cell, &mut fft).unwrap(),
                Some(p) => gga::evaluate_pw92(p, n, &cell, &mut fft).unwrap(),
            }
        };
        // Positive density: identical bits.
        let positive = field(dims, 0.2);
        let (s, a) = (eval(&positive, &screen), eval(&positive, &abs));
        assert_eq!(s.energy.0.to_bits(), a.energy.0.to_bits());
        assert!(
            s.potential
                .iter()
                .zip(&a.potential)
                .all(|(x, y)| x.to_bits() == y.to_bits())
        );
        // A few small negative points (inside the screened-charge budget).
        let mut mixed = field(dims, 0.2);
        for (index, n) in mixed.iter_mut().enumerate() {
            if index % 37 == 0 {
                *n = -1e-4 * (1. + (index % 5) as f64);
            }
        }
        let negative: Vec<bool> = mixed.iter().map(|&n| n < -1e-10).collect();
        assert!(negative.iter().filter(|&&b| b).count() > 10);
        let (s, a) = (eval(&mixed, &screen), eval(&mixed, &abs));
        // `evaluate` uses the library PW92 (the modified prefactor).
        let pa = match prefactor {
            Some(A::Original) => 0.031091,
            _ => 0.0310907,
        };
        let expected: f64 = mixed
            .iter()
            .zip(&negative)
            .filter(|(_, b)| **b)
            .map(|(&n, _)| n * lda(-n, pa).0)
            .sum::<f64>()
            * weight;
        let delta = a.energy.0 - s.energy.0;
        assert!(
            (delta - expected).abs() <= 1e-10 * expected.abs(),
            "{prefactor:?}: delta {delta:e} expected {expected:e}"
        );
        for ((&n, (&vs, &va)), &b) in mixed
            .iter()
            .zip(s.potential.iter().zip(&a.potential))
            .zip(&negative)
        {
            if b {
                assert_eq!(vs, 0.);
                let v = lda(-n, pa).1;
                assert!(
                    (va - v).abs() <= 1e-9 * v.abs(),
                    "{prefactor:?} n {n:e}: {va:e} vs {v:e}"
                );
            }
        }
    }
}
