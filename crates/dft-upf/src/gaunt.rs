//! Real-harmonic Gaunt coefficients (USPP-S1, ADR 0067 decision 3, design 3.3):
//!
//! `G(l1 m1, l2 m2; L M) = int_{S^2} Y_{l1 m1} Y_{l2 m2} Y_{LM} dOmega`
//!
//! with BAANDI's real harmonics ([`crate::radial::real_spherical_harmonic_extended`]),
//! for `l1, l2 <= 3` and `L <= 6`. Computed once by a product rule: 16-point
//! Gauss-Legendre in cos(theta) (exact for polynomial degree 31) times a
//! 32-point trapezoid in phi (exact for trigonometric degree 31); the
//! integrands have degree at most 12 in both, so the rule is exact up to
//! rounding. Entries forbidden by the selection rules (triangle, even
//! `l1 + l2 + L`) and entries with |G| < 1e-14 are exactly zero.
use crate::radial::{RadialError, real_spherical_harmonics_extended_upto};
use std::f64::consts::PI;
use std::sync::OnceLock;

/// Largest l1, l2 in the table (projector angular momentum).
pub const GAUNT_MAX_L_PROJECTOR: usize = 3;
/// Largest L in the table.
pub const GAUNT_MAX_L: usize = 6;
/// Entries below this magnitude are stored as exact zero.
pub const GAUNT_PRUNE: f64 = 1e-14;
const NP: usize = (GAUNT_MAX_L_PROJECTOR + 1) * (GAUNT_MAX_L_PROJECTOR + 1);
const NL: usize = (GAUNT_MAX_L + 1) * (GAUNT_MAX_L + 1);
const N_THETA: usize = 16;
const N_PHI: usize = 32;

/// One nonzero coefficient; `m` indices are the real-harmonic m in -l..=l.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GauntEntry {
    pub l1: usize,
    pub m1: isize,
    pub l2: usize,
    pub m2: isize,
    pub l: usize,
    pub m: isize,
    pub value: f64,
}

/// Dense table `[lm1][lm2][LM]` (lm = l*l + l + m) plus its nonzero list.
#[derive(Debug)]
pub struct RealGauntTable {
    dense: Vec<f64>,
    nonzero: Vec<GauntEntry>,
}
impl RealGauntTable {
    pub fn get(
        &self,
        l1: usize,
        m1: isize,
        l2: usize,
        m2: isize,
        l: usize,
        m: isize,
    ) -> Result<f64, RadialError> {
        if l1 > GAUNT_MAX_L_PROJECTOR
            || l2 > GAUNT_MAX_L_PROJECTOR
            || l > GAUNT_MAX_L
            || m1.unsigned_abs() > l1
            || m2.unsigned_abs() > l2
            || m.unsigned_abs() > l
        {
            return Err(RadialError::Argument("Gaunt index"));
        }
        let i = |l: usize, m: isize| (l * l + l).wrapping_add_signed(m);
        Ok(self.dense[(i(l1, m1) * NP + i(l2, m2)) * NL + i(l, m)])
    }
    /// Nonzero entries ordered by (lm1, lm2, LM).
    pub fn nonzero(&self) -> &[GauntEntry] {
        &self.nonzero
    }
}

/// Gauss-Legendre nodes and weights on [-1, 1] by Newton iteration.
fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    (0..n)
        .map(|i| {
            let mut x = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
            let mut dp = 0.0;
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
            (x, 2.0 / ((1.0 - x * x) * dp * dp))
        })
        .collect()
}

fn build() -> RealGauntTable {
    let nodes = gauss_legendre(N_THETA);
    let mut points = Vec::with_capacity(N_THETA * N_PHI);
    let mut ylm = vec![0.0; NL];
    for &(z, w) in &nodes {
        let s = ((1.0 - z) * (1.0 + z)).sqrt();
        for k in 0..N_PHI {
            let phi = 2.0 * PI * k as f64 / N_PHI as f64;
            real_spherical_harmonics_extended_upto(
                GAUNT_MAX_L,
                [s * phi.cos(), s * phi.sin(), z],
                &mut ylm,
            )
            .expect("unit direction");
            points.push((w * 2.0 * PI / N_PHI as f64, ylm.clone()));
        }
    }
    let lm = |l: usize, m: isize| (l * l + l).wrapping_add_signed(m);
    let mut dense = vec![0.0; NP * NP * NL];
    let mut nonzero = Vec::new();
    for l1 in 0..=GAUNT_MAX_L_PROJECTOR {
        for m1 in -(l1 as isize)..=l1 as isize {
            for l2 in 0..=GAUNT_MAX_L_PROJECTOR {
                for m2 in -(l2 as isize)..=l2 as isize {
                    for l in l1.abs_diff(l2)..=(l1 + l2).min(GAUNT_MAX_L) {
                        if (l1 + l2 + l) % 2 == 1 {
                            continue;
                        }
                        for m in -(l as isize)..=l as isize {
                            let (a, b, c) = (lm(l1, m1), lm(l2, m2), lm(l, m));
                            let mut sum = 0.0;
                            for (w, y) in &points {
                                sum += w * y[a] * y[b] * y[c];
                            }
                            if sum.abs() < GAUNT_PRUNE {
                                continue;
                            }
                            dense[(a * NP + b) * NL + c] = sum;
                            nonzero.push(GauntEntry {
                                l1,
                                m1,
                                l2,
                                m2,
                                l,
                                m,
                                value: sum,
                            });
                        }
                    }
                }
            }
        }
    }
    RealGauntTable { dense, nonzero }
}

/// The process-wide table, built deterministically on first use.
pub fn real_gaunt_table() -> &'static RealGauntTable {
    static TABLE: OnceLock<RealGauntTable> = OnceLock::new();
    TABLE.get_or_init(build)
}

/// `G(l1 m1, l2 m2; L M)` from [`real_gaunt_table`].
pub fn real_gaunt(
    l1: usize,
    m1: isize,
    l2: usize,
    m2: isize,
    l: usize,
    m: isize,
) -> Result<f64, RadialError> {
    real_gaunt_table().get(l1, m1, l2, m2, l, m)
}
