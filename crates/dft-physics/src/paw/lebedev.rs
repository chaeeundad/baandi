//! Angular quadratures on the unit sphere for the PAW one-centre layer
//! (USPP-S3, design 7.3).
//!
//! Lebedev grids are built from the published construction (V. I. Lebedev,
//! Zh. Vychisl. Mat. Mat. Fiz. 15, 48 (1975); 16, 293 (1976); V. I. Lebedev
//! and D. N. Laikov, Dokl. Math. 59, 477 (1999)): the rule is invariant under
//! the octahedral group with inversion, so its nodes are unions of orbits of
//! six types,
//!
//! ```text
//! a1: (1, 0, 0)              6 points
//! a2: (0, 1, 1)/sqrt(2)     12 points
//! a3: (1, 1, 1)/sqrt(3)      8 points
//! b:  (l, l, m), m = sqrt(1 - 2 l^2)            24 points
//! c:  (p, q, 0), q = sqrt(1 - p^2)              24 points
//! d:  (r, s, t), t = sqrt(1 - r^2 - s^2)        48 points
//! ```
//!
//! (all sign changes and coordinate permutations), with one weight per
//! orbit. The orbit parameters and weights below are the published values of
//! the three rules (orders 110, 194, 302, exact for polynomial degree 17, 23
//! and 29). They solve the moment equations to rounding: the residual
//! `max |sum_q w_q P_l(u_q . v)|` over `1 <= l <= degree` and twelve fixed
//! directions `v` is a few 1e-15 (gate 1e-14, unit tests, together with
//! exactness on every monomial and on real harmonics).
//!
//! Order choice (owner decision 2026-12-01 on the dev08 real-dataset check of
//! #125): 302 points by default. 194 points (degree 23) differed from 302 by
//! up to 8.7e-9 Ha on PSlibrary 1.0.0 Ga and 1.3e-9 Ha on Cu (gate 1e-9),
//! while 302 agreed with a 48x96 Gauss product rule within 2.7e-10 Ha on all
//! 11 files. 110 and 194 remain selectable by `BAANDI_PAW_LEBEDEV`. The
//! choice is generic (no material tuning).
//!
//! Weights are normalized to `sum_q w_q = 1`, so `int f dOmega = 4 pi sum_q w_q f(u_q)`.
use super::PawError;
use std::f64::consts::PI;

/// A discrete angular rule: unit vectors and weights summing to one.
#[derive(Clone, Debug)]
pub struct AngularGrid {
    points: Vec<[f64; 3]>,
    weights: Vec<f64>,
    degree: usize,
    name: String,
}

impl AngularGrid {
    pub fn points(&self) -> &[[f64; 3]] {
        &self.points
    }
    /// Weights normalized to one (`int dOmega = 4 pi sum w`).
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }
    /// Polynomial degree integrated exactly.
    pub fn degree(&self) -> usize {
        self.degree
    }
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn len(&self) -> usize {
        self.points.len()
    }
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }
    /// The Lebedev rule of the given order.
    pub fn lebedev(order: LebedevOrder) -> Self {
        let (orbits, degree): (&[Orbit], usize) = match order {
            LebedevOrder::L110 => (&LEBEDEV_110, 17),
            LebedevOrder::L194 => (&LEBEDEV_194, 23),
            LebedevOrder::L302 => (&LEBEDEV_302, 29),
        };
        let mut points = Vec::with_capacity(order.points());
        let mut weights = Vec::with_capacity(order.points());
        for orbit in orbits {
            let (base, w) = match *orbit {
                Orbit::A1(w) => ([1.0, 0.0, 0.0], w),
                Orbit::A2(w) => {
                    let h = 0.5_f64.sqrt();
                    ([0.0, h, h], w)
                }
                Orbit::A3(w) => {
                    let h = (1.0_f64 / 3.0).sqrt();
                    ([h, h, h], w)
                }
                Orbit::B(l, w) => ([l, l, (1.0 - 2.0 * l * l).sqrt()], w),
                Orbit::C(p, w) => ([p, (1.0 - p * p).sqrt(), 0.0], w),
                Orbit::D(r, s, w) => ([r, s, (1.0 - r * r - s * s).sqrt()], w),
            };
            for p in octahedral_orbit(base) {
                points.push(p);
                weights.push(w);
            }
        }
        debug_assert_eq!(points.len(), order.points());
        Self {
            points,
            weights,
            degree,
            name: format!("lebedev-{}", order.points()),
        }
    }
    /// Product rule: `n_theta` Gauss-Legendre nodes in cos(theta) times
    /// `n_phi` uniform azimuths `phi_k = 2 pi k / n_phi`. Exact for degree
    /// `min(2 n_theta - 1, n_phi - 1)`. Used by the independent-oracle
    /// comparison (the Python oracle builds the same published rule itself).
    pub fn gauss_product(n_theta: usize, n_phi: usize) -> Result<Self, PawError> {
        if n_theta == 0 || n_phi == 0 {
            return Err(PawError::Argument("empty product grid"));
        }
        let nodes = gauss_legendre(n_theta);
        let mut points = Vec::with_capacity(n_theta * n_phi);
        let mut weights = Vec::with_capacity(n_theta * n_phi);
        for &(z, w) in &nodes {
            let s = ((1.0 - z) * (1.0 + z)).sqrt();
            for k in 0..n_phi {
                let phi = 2.0 * PI * k as f64 / n_phi as f64;
                points.push([s * phi.cos(), s * phi.sin(), z]);
                weights.push(0.5 * w / n_phi as f64);
            }
        }
        Ok(Self {
            points,
            weights,
            degree: (2 * n_theta - 1).min(n_phi - 1),
            name: format!("gauss-product-{n_theta}x{n_phi}"),
        })
    }
}

/// Supported Lebedev orders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LebedevOrder {
    L110,
    L194,
    L302,
}

impl LebedevOrder {
    /// Environment switch for convergence checks (design 7.3).
    pub const ENV: &'static str = "BAANDI_PAW_LEBEDEV";
    pub fn points(self) -> usize {
        match self {
            Self::L110 => 110,
            Self::L194 => 194,
            Self::L302 => 302,
        }
    }
    pub fn from_points(n: usize) -> Result<Self, PawError> {
        match n {
            110 => Ok(Self::L110),
            194 => Ok(Self::L194),
            302 => Ok(Self::L302),
            _ => Err(PawError::Argument("Lebedev order must be 110, 194 or 302")),
        }
    }
    /// `BAANDI_PAW_LEBEDEV` (110, 194 or 302); 302 when unset. Read once at
    /// setup, never in a numerical loop.
    pub fn from_env() -> Result<Self, PawError> {
        match std::env::var(Self::ENV) {
            Err(_) => Ok(Self::L302),
            Ok(v) => v
                .trim()
                .parse::<usize>()
                .map_err(|_| PawError::Argument("BAANDI_PAW_LEBEDEV is not an integer"))
                .and_then(Self::from_points),
        }
    }
}

#[derive(Clone, Copy)]
enum Orbit {
    A1(f64),
    A2(f64),
    A3(f64),
    B(f64, f64),
    C(f64, f64),
    D(f64, f64, f64),
}

/// All distinct images of `v` under coordinate permutations and sign changes,
/// in a fixed order (the order only affects rounding of sums).
fn octahedral_orbit(v: [f64; 3]) -> Vec<[f64; 3]> {
    const PERMS: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut out: Vec<[f64; 3]> = Vec::with_capacity(48);
    for perm in PERMS {
        for signs in 0..8u32 {
            let mut p = [0.0; 3];
            for (k, value) in p.iter_mut().enumerate() {
                let x = v[perm[k]];
                // `0.0 * -1.0 = -0.0`; normalize so equal points compare equal.
                *value = if signs & (1 << k) != 0 { -x } else { x } + 0.0;
            }
            if !out.contains(&p) {
                out.push(p);
            }
        }
    }
    out
}

/// Gauss-Legendre nodes and weights on [-1, 1] (Newton on the three-term
/// recurrence).
pub(crate) fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    (0..n)
        .map(|i| {
            let mut x = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
            let mut dp = 1.0;
            for _ in 0..100 {
                let (mut p0, mut p1) = (1.0, x);
                for k in 2..=n {
                    let p2 = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / k as f64;
                    p0 = p1;
                    p1 = p2;
                }
                dp = n as f64 * (x * p1 - p0) / (x * x - 1.0);
                let dx = p1 / dp;
                x -= dx;
                if dx.abs() <= 1e-16 {
                    break;
                }
            }
            if n == 1 {
                (0.0, 2.0)
            } else {
                (x, 2.0 / ((1.0 - x * x) * dp * dp))
            }
        })
        .collect()
}

// Published orbit parameters and weights (Lebedev 1975/1976, Lebedev and
// Laikov 1999), weights normalized to a unit sum.
// Published digits kept verbatim (some exceed f64 precision).
#[allow(clippy::excessive_precision)]
const LEBEDEV_110: [Orbit; 6] = [
    Orbit::A1(0.003828270494937162),
    Orbit::A3(0.009793737512487512),
    Orbit::B(0.1851156353447362, 0.008211737283191111),
    Orbit::B(0.6904210483822922, 0.009942814891178103),
    Orbit::B(0.3956894730559419, 0.009595471336070963),
    Orbit::C(0.4783690288121502, 0.009694996361663028),
];

// Published digits kept verbatim (some exceed f64 precision).
#[allow(clippy::excessive_precision)]
const LEBEDEV_194: [Orbit; 9] = [
    Orbit::A1(0.1782340447244611e-2),
    Orbit::A2(0.5716905949977102e-2),
    Orbit::A3(0.5573383178848738e-2),
    Orbit::B(0.6712973442695226, 0.5608704082587997e-2),
    Orbit::B(0.2892465627575439, 0.5158237711805383e-2),
    Orbit::B(0.4446933178717437, 0.5518771467273614e-2),
    Orbit::B(0.1299335447650067, 0.4106777028169394e-2),
    Orbit::C(0.3457702197611283, 0.5051846064614808e-2),
    Orbit::D(
        0.1590417105383530,
        0.8360360154824589,
        0.5530248916233094e-2,
    ),
];

// Published digits kept verbatim (some exceed f64 precision).
#[allow(clippy::excessive_precision)]
const LEBEDEV_302: [Orbit; 12] = [
    Orbit::A1(0.8545911725128148e-3),
    Orbit::A3(0.3599119285025571e-2),
    Orbit::B(0.3515640345570105, 0.3449788424305883e-2),
    Orbit::B(0.6566329410219612, 0.3604822601419882e-2),
    Orbit::B(0.4729054132581005, 0.3576729661743367e-2),
    Orbit::B(0.9618308522614784e-1, 0.2352101413689164e-2),
    Orbit::B(0.2219645236294178, 0.3108953122413675e-2),
    Orbit::B(0.7011766416089545, 0.3650045807677255e-2),
    Orbit::C(0.2644152887060663, 0.2982344963171804e-2),
    Orbit::C(0.5718955891878961, 0.3600820932216460e-2),
    Orbit::D(
        0.2510034751770465,
        0.8000727494073952,
        0.3571540554273387e-2,
    ),
    Orbit::D(
        0.1233548532583327,
        0.4127724083168531,
        0.3392312205006170e-2,
    ),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact sphere average of x^a y^b z^c: zero unless all even, else
    /// (a-1)!!(b-1)!!(c-1)!!/(a+b+c+1)!!.
    fn monomial_average(a: u32, b: u32, c: u32) -> f64 {
        if a % 2 == 1 || b % 2 == 1 || c % 2 == 1 {
            return 0.0;
        }
        let dfact = |n: i64| -> f64 {
            let mut v = 1.0;
            let mut k = n;
            while k > 1 {
                v *= k as f64;
                k -= 2;
            }
            v
        };
        dfact(a as i64 - 1) * dfact(b as i64 - 1) * dfact(c as i64 - 1)
            / dfact((a + b + c) as i64 + 1)
    }

    #[test]
    fn paw_onecentre_lebedev_monomial_exactness() {
        for order in [LebedevOrder::L110, LebedevOrder::L194, LebedevOrder::L302] {
            let g = AngularGrid::lebedev(order);
            assert_eq!(g.len(), order.points());
            assert!(g.weights().iter().all(|w| *w > 0.0));
            for p in g.points() {
                assert!((p[0] * p[0] + p[1] * p[1] + p[2] * p[2] - 1.0).abs() < 1e-15);
            }
            let deg = g.degree() as u32;
            let mut worst = 0.0_f64;
            for a in 0..=deg {
                for b in 0..=deg - a {
                    for c in 0..=deg - a - b {
                        let q: f64 = g
                            .points()
                            .iter()
                            .zip(g.weights())
                            .map(|(p, w)| {
                                w * p[0].powi(a as i32) * p[1].powi(b as i32) * p[2].powi(c as i32)
                            })
                            .sum();
                        worst = worst.max((q - monomial_average(a, b, c)).abs());
                    }
                }
            }
            assert!(worst <= 1e-14, "{order:?}: {worst:e}");
        }
    }

    #[test]
    fn paw_onecentre_lebedev_harmonic_exactness() {
        use dft_upf::radial::real_spherical_harmonics_extended_upto;
        // Orthonormality of real Y_lm, l <= 6 (products of degree <= 12), and
        // the Gaunt table (degree <= 12) on every rule.
        for order in [LebedevOrder::L110, LebedevOrder::L194, LebedevOrder::L302] {
            let g = AngularGrid::lebedev(order);
            let mut y = vec![0.0; 49];
            let mut table = Vec::new();
            for p in g.points() {
                real_spherical_harmonics_extended_upto(6, *p, &mut y).unwrap();
                table.push(y.clone());
            }
            let mut worst = 0.0_f64;
            for i in 0..49 {
                for j in 0..49 {
                    let s: f64 = table
                        .iter()
                        .zip(g.weights())
                        .map(|(y, w)| 4.0 * PI * w * y[i] * y[j])
                        .sum();
                    worst = worst.max((s - if i == j { 1.0 } else { 0.0 }).abs());
                }
            }
            assert!(worst <= 1e-14, "{order:?} overlap {worst:e}");
            let gaunt = dft_upf::gaunt::real_gaunt_table();
            let mut worst = 0.0_f64;
            for i in 0..16 {
                for j in 0..16 {
                    for k in 0..49 {
                        let (l1, m1) = lm_of(i);
                        let (l2, m2) = lm_of(j);
                        let (l, m) = lm_of(k);
                        let s: f64 = table
                            .iter()
                            .zip(g.weights())
                            .map(|(y, w)| 4.0 * PI * w * y[i] * y[j] * y[k])
                            .sum();
                        let r = gaunt.get(l1, m1, l2, m2, l, m).unwrap();
                        worst = worst.max((s - r).abs());
                    }
                }
            }
            assert!(worst <= 1e-14, "{order:?} gaunt {worst:e}");
        }
    }

    #[test]
    fn paw_onecentre_lebedev_moment_residual() {
        // Addition-theorem form of the moment equations (the construction's
        // defining equations): sum_q w_q P_l(u_q . v) = 0 for 1 <= l <= degree.
        let dirs: Vec<[f64; 3]> = (0..12)
            .map(|k| {
                let z = 1.0 - 2.0 * (k as f64 + 0.5) / 12.0;
                let phi = k as f64 * 2.399963229728653;
                let s = (1.0 - z * z).sqrt();
                [s * phi.cos(), s * phi.sin(), z]
            })
            .collect();
        for order in [LebedevOrder::L110, LebedevOrder::L194, LebedevOrder::L302] {
            let g = AngularGrid::lebedev(order);
            let mut worst = (g.weights().iter().sum::<f64>() - 1.0).abs();
            for v in &dirs {
                for l in 1..=g.degree() {
                    let s: f64 = g
                        .points()
                        .iter()
                        .zip(g.weights())
                        .map(|(p, w)| w * legendre(l, p[0] * v[0] + p[1] * v[1] + p[2] * v[2]))
                        .sum();
                    worst = worst.max(s.abs());
                }
            }
            eprintln!("{order:?}: moment residual {worst:.3e}");
            assert!(worst <= 1e-14, "{order:?}: {worst:e}");
        }
    }

    #[test]
    fn paw_onecentre_gauss_product_exactness() {
        let g = AngularGrid::gauss_product(8, 16).unwrap();
        assert_eq!(g.degree(), 15);
        assert!((g.weights().iter().sum::<f64>() - 1.0).abs() < 1e-15);
        let q: f64 = g
            .points()
            .iter()
            .zip(g.weights())
            .map(|(p, w)| w * p[0].powi(4) * p[1].powi(2) * p[2].powi(8))
            .sum();
        assert!((q - monomial_average(4, 2, 8)).abs() < 1e-15);
    }

    fn legendre(l: usize, x: f64) -> f64 {
        let (mut p0, mut p1) = (1.0, x);
        if l == 0 {
            return 1.0;
        }
        for k in 2..=l {
            let p2 = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / k as f64;
            p0 = p1;
            p1 = p2;
        }
        p1
    }

    fn lm_of(i: usize) -> (usize, isize) {
        let l = (i as f64).sqrt() as usize;
        (l, i as isize - (l * l + l) as isize)
    }
}
