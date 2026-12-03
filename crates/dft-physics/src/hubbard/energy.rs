//! Dudarev energy, potential and the exact expansion identities (design 5.1,
//! 5.2, 6.2). With Hermitian `n` and `Delta`:
//!
//! ```text
//! E_U(n)  = sum_I (U_eff,I / 2) sum_s Re Tr[n - n n]
//! V(n)    = U_eff (1/2 I - n),   V_{mm'} = dE_U / dn_{m'm}
//! E_U(n + Delta) = E_U(n) + Re Tr[V(n) Delta] - (U_eff / 2) ||Delta||_F^2
//! ```
//!
//! The fully localized limit double counting is part of `E_U`; nothing is
//! subtracted separately. Unpolarized storage (one spin block) counts twice.
use super::{HubbardError, Occupations, Site, invalid};
use num_complex::Complex64 as C;

/// Total Hubbard energy and its parts per (spin, site), spin major (Ha). For
/// unpolarized storage the single block's entry already includes both spins.
#[derive(Clone, Debug, PartialEq)]
pub struct EnergyTerms {
    pub total_ha: f64,
    pub per_block_ha: Vec<f64>,
}
fn check(n: &Occupations, sites: &[Site]) -> Result<(), HubbardError> {
    if n.sites() != sites.len() || sites.iter().zip(n.dims()).any(|(s, &d)| s.dim() != d) {
        return Err(invalid("site list does not match the occupation blocks"));
    }
    if sites.iter().any(|s| !s.u_eff_ha.is_finite()) {
        return Err(invalid("U_eff must be finite"));
    }
    Ok(())
}
/// `Re Tr[a b]` of two row-major `d x d` blocks, summed row by row.
fn trace_of_product(a: &[C], b: &[C], d: usize) -> f64 {
    let mut t = 0.;
    for i in 0..d {
        for j in 0..d {
            t += (a[i * d + j] * b[j * d + i]).re;
        }
    }
    t
}
/// `E_U[n]` (Ha).
pub fn energy(n: &Occupations, sites: &[Site]) -> Result<EnergyTerms, HubbardError> {
    check(n, sites)?;
    let mult = n.multiplicity();
    let mut per_block_ha = Vec::with_capacity(n.spins() * sites.len());
    let mut total_ha = 0.;
    for spin in 0..n.spins() {
        for (i, site) in sites.iter().enumerate() {
            let d = site.dim();
            let b = n.block(spin, i);
            let trace: f64 = (0..d).map(|m| b[m * d + m].re).sum();
            let e = mult * 0.5 * site.u_eff_ha * (trace - trace_of_product(b, b, d));
            per_block_ha.push(e);
            total_ha += e;
        }
    }
    Ok(EnergyTerms {
        total_ha,
        per_block_ha,
    })
}
/// `V(n) = U_eff (1/2 I - n)` per block into `out` (same shape as `n`).
pub fn potential(
    n: &Occupations,
    sites: &[Site],
    out: &mut Occupations,
) -> Result<(), HubbardError> {
    check(n, sites)?;
    if !out.same_shape(n) {
        return Err(invalid("potential output shape"));
    }
    for spin in 0..n.spins() {
        for (i, site) in sites.iter().enumerate() {
            let d = site.dim();
            let u = site.u_eff_ha;
            let (src, dst) = (n.block(spin, i), out.block_mut(spin, i));
            for m in 0..d {
                for mp in 0..d {
                    let half = if m == mp { 0.5 } else { 0. };
                    dst[m * d + mp] = u * (C::new(half, 0.) - src[m * d + mp]);
                }
            }
        }
    }
    Ok(())
}
/// `sum_{s,I} multiplicity Re Tr[V^{sI} n^{sI}]` (Ha).
pub fn trace_product(v: &Occupations, n: &Occupations) -> Result<f64, HubbardError> {
    if !v.same_shape(n) {
        return Err(invalid("trace product shape"));
    }
    let mut total = 0.;
    for spin in 0..n.spins() {
        for i in 0..n.sites() {
            total +=
                n.multiplicity() * trace_of_product(v.block(spin, i), n.block(spin, i), n.dim(i));
        }
    }
    Ok(total)
}
/// Exact difference `R_U = -sum_{s,I} mult (U_eff,I / 2) ||n_out - n_in||_F^2`
/// between the direct and Harris-Foulkes Hubbard parts (Ha).
pub fn remainder(
    n_in: &Occupations,
    n_out: &Occupations,
    sites: &[Site],
) -> Result<f64, HubbardError> {
    check(n_in, sites)?;
    let d2 = n_in.frobenius_distance2(n_out)?;
    let mut total = 0.;
    for spin in 0..n_in.spins() {
        for (i, site) in sites.iter().enumerate() {
            total -= n_in.multiplicity() * 0.5 * site.u_eff_ha * d2[spin * sites.len() + i];
        }
    }
    Ok(total)
}
/// `dE_U / dU_eff,I = sum_s mult (1/2) Re Tr[n (1 - n)]` per site (Ha / Ha).
pub fn u_derivative(n: &Occupations, sites: &[Site]) -> Result<Vec<f64>, HubbardError> {
    check(n, sites)?;
    let mut out = vec![0.; sites.len()];
    for spin in 0..n.spins() {
        for (i, site) in sites.iter().enumerate() {
            let d = site.dim();
            let b = n.block(spin, i);
            let trace: f64 = (0..d).map(|m| b[m * d + m].re).sum();
            out[i] += n.multiplicity() * 0.5 * (trace - trace_of_product(b, b, d));
        }
    }
    Ok(out)
}
