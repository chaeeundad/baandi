//! One-centre Hartree term by the multipole solution of the radial Poisson
//! equation (design 7.3, item 2). For one real-harmonic component `n_LM(r)`
//! of a density `n(r) = sum_LM n_LM(r) Y_LM(r^)` inside the sphere `r <= R`,
//!
//! ```text
//! v_LM(r) = 4 pi/(2L+1) [ r^-(L+1) int_0^r t^(L+2) n_LM(t) dt
//!                         + r^L    int_r^R t^(1-L) n_LM(t) dt ]
//! E_LM    = 1/2 int_0^R r^2 n_LM(r) v_LM(r) dr
//! ```
//!
//! and `E_H = sum_LM E_LM` (the components decouple by orthonormality of the
//! real harmonics). The integrals use the order-6 rules of
//! [`super::RadialOps`]; the origin segment `[0, r_0]` of the inner integral
//! assumes `n_LM ~ r^L`. The discrete energy is a quadratic form
//! `E = 1/2 n^T M n`; its exact gradient `1/2 (M + M^T) n` is returned so
//! that `D_ij^H` is the derivative of the computed energy, not of a nearby
//! one.
use super::{MIN_POINTS, PawError, RadialOps};
use std::f64::consts::PI;

/// Energy, potential and exact energy gradient of one `(L, M)` component.
pub(crate) struct MultipoleTerm {
    pub energy: f64,
    pub potential: Vec<f64>,
    pub gradient: Vec<f64>,
}

pub(crate) fn multipole(ops: &RadialOps, l: usize, n: &[f64]) -> MultipoleTerm {
    multipole_with(ops, l, n, true)
}

/// [`multipole`]; with `gradient = false` the transposed (backward)
/// integrations are skipped and `gradient` is empty. The energy and the
/// potential are computed by the same operations in the same order either way
/// (bit-identical).
pub(crate) fn multipole_with(
    ops: &RadialOps,
    l: usize,
    n: &[f64],
    gradient: bool,
) -> MultipoleTerm {
    let r = &ops.r;
    let alpha = 4.0 * PI / (2 * l + 1) as f64;
    let li = l as i32;
    let head = r[0] / (2 * l + 3) as f64;
    let a: Vec<f64> = r.iter().zip(n).map(|(r, n)| r.powi(li + 2) * n).collect();
    let b: Vec<f64> = r.iter().zip(n).map(|(r, n)| r.powi(1 - li) * n).collect();
    let fin = ops.inner(&a, head);
    let fout = ops.outer(&b);
    let potential: Vec<f64> = r
        .iter()
        .zip(fin.iter().zip(&fout))
        .map(|(r, (fi, fo))| alpha * (r.powi(-li - 1) * fi + r.powi(li) * fo))
        .collect();
    // u = w r^2 n
    let u: Vec<f64> = (0..n.len())
        .map(|k| ops.weights[k] * r[k] * r[k] * n[k])
        .collect();
    let energy = 0.5 * u.iter().zip(&potential).map(|(u, v)| u * v).sum::<f64>();
    if !gradient {
        return MultipoleTerm {
            energy,
            potential,
            gradient: Vec::new(),
        };
    }
    let y1: Vec<f64> = r.iter().zip(&u).map(|(r, u)| r.powi(-li - 1) * u).collect();
    let y2: Vec<f64> = r.iter().zip(&u).map(|(r, u)| r.powi(li) * u).collect();
    let t1 = ops.inner_t(&y1, head);
    let t2 = ops.outer_t(&y2);
    let gradient = (0..n.len())
        .map(|k| {
            let wr2 = ops.weights[k] * r[k] * r[k];
            0.5 * (wr2 * potential[k]
                + alpha * (r[k].powi(li + 2) * t1[k] + r[k].powi(1 - li) * t2[k]))
        })
        .collect();
    MultipoleTerm {
        energy,
        potential,
        gradient,
    }
}

/// Multipole potential `v_LM(r)` of one component on a radial mesh (public
/// for the analytic Poisson gate and for diagnostics).
pub fn multipole_potential(
    r: &[f64],
    rab: &[f64],
    l: usize,
    n: &[f64],
) -> Result<Vec<f64>, PawError> {
    check(r, rab, n)?;
    Ok(multipole(&RadialOps::new(r, rab), l, n).potential)
}

/// Multipole energy `E_LM` of one component on a radial mesh.
pub fn multipole_energy(r: &[f64], rab: &[f64], l: usize, n: &[f64]) -> Result<f64, PawError> {
    check(r, rab, n)?;
    Ok(multipole(&RadialOps::new(r, rab), l, n).energy)
}

fn check(r: &[f64], rab: &[f64], n: &[f64]) -> Result<(), PawError> {
    if r.len() < MIN_POINTS
        || rab.len() != r.len()
        || n.len() != r.len()
        || r[0] <= 0.0
        || r.windows(2).any(|w| w[1] <= w[0])
        || rab.iter().any(|x| !(x.is_finite() && *x > 0.0))
        || n.iter().any(|x| !x.is_finite())
    {
        return Err(PawError::Argument("radial mesh or density"));
    }
    Ok(())
}
