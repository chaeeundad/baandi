//! PAW one-centre layer (USPP-S3, design `docs/roadmap/uspp-paw-design.md`
//! section 7.3, ADR 0067 decision 8). Isolated from the SCF wiring: input is a
//! dataset restricted to the augmentation sphere and the per-atom, per-spin
//! occupancy matrix `rho_ij^{I,s}`; output is the one-centre energy
//! `Delta E = (E_H^1 - E~_H^1) + (E_xc^1 - E~_xc^1)` and its exact derivative
//! `D_ij^{PAW,s} = d Delta E / d rho_ij^s`.
//!
//! Published formulas only (Bloechl, PRB 50, 17953 (1994); Kresse and
//! Joubert, PRB 59, 1758 (1999)). Conventions:
//!
//! - Channel order of `rho_ij`: radial projector index in file order, then
//!   `m = -l..=l` (same as the nonlocal projector columns of
//!   `hamiltonian.rs`); real harmonics of `docs/physics-conventions.md`.
//! - `rho` per spin is a row-major `n x n` matrix. Unpolarized input is one
//!   matrix (total occupancy); collinear input is two (up, down).
//! - One-centre densities per spin (design 7.3, item 1):
//!   `n1^s = c_s n_c + sum_ij rho_ij^s phi_i phi_j / r^2 Y_i Y_j` and
//!   `n~1^s = c_s n~_c + sum_ij rho_ij^s [phi~_i phi~_j / r^2 Y_i Y_j
//!   + sum_LM G(ij; LM) Q_ij^L / r^2 Y_LM]` with `c_s = 1` (unpolarized) or
//!   `1/2` (collinear). The compensation charge is part of `n~1` in both the
//!   Hartree and the XC term, matching the plane-wave part where XC acts on
//!   `n~ + n^ + n~_c`.
//! - Hartree acts on the valence densities only; the static nucleus/core
//!   one-centre terms are linear or constant in `rho` and belong to the
//!   dataset `PP_DIJ` and `core_energy` (design 7.3, item 2; the exact UPF
//!   convention is checked against QE 7.6 on dev08, design 12 step 6).
//! - Energies in Hartree, lengths in Bohr.
pub mod hartree;
pub mod lebedev;
pub mod one_center;
pub mod xc;

pub use lebedev::{AngularGrid, LebedevOrder};
pub use one_center::{PawOneCenter, PawOneCenterEnergy, PawOneCenterResult};
pub use xc::PawXc;

use dft_upf::{Pseudopotential, PseudopotentialClass};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum PawError {
    #[error("PAW one-centre argument: {0}")]
    Argument(&'static str),
    #[error("PAW dataset: {0}")]
    Dataset(String),
    #[error("PAW one-centre: {0} is not supported")]
    Unsupported(&'static str),
    #[error("PAW one-centre XC library: {0}")]
    Xc(String),
    #[error("PAW one-centre: non-finite result")]
    NonFinite,
}

/// One augmentation channel `Q_ij^L(r)` (UPF convention: carries `r^2`).
#[derive(Clone, Debug)]
pub struct SphereAugmentation {
    pub i: usize,
    pub j: usize,
    pub l: usize,
    pub values: Vec<f64>,
}

/// Atomic PAW data restricted to the one-centre sphere (all arrays have the
/// length of `r`).
#[derive(Clone, Debug)]
pub struct PawSphere {
    /// Radial mesh, Bohr (strictly increasing, positive).
    pub r: Vec<f64>,
    /// `dr/di` of the mesh.
    pub rab: Vec<f64>,
    /// Angular momentum of each radial projector channel (`<= 3`).
    pub l: Vec<usize>,
    /// All-electron partial waves `r phi_i(r)`, Bohr^-1/2.
    pub ae_wfc: Vec<Vec<f64>>,
    /// Pseudo partial waves `r phi~_i(r)`, Bohr^-1/2.
    pub ps_wfc: Vec<Vec<f64>>,
    /// Compensation channels `Q_ij^L(r)` for `i <= j`, Bohr^-1.
    pub aug: Vec<SphereAugmentation>,
    /// All-electron core density `n_c(r)`, Bohr^-3.
    pub ae_core: Vec<f64>,
    /// Pseudized core density `n~_c(r)`, Bohr^-3 (zero when absent).
    pub ps_core: Vec<f64>,
}

impl PawSphere {
    /// Restrict a parsed PAW UPF dataset to its one-centre sphere.
    ///
    /// Sphere end (a choice to be confirmed against QE 7.6 on dev08): the
    /// last mesh point that still carries any difference between AE and PS
    /// partial waves or any compensation charge, i.e. the largest of the
    /// dataset's `iraug`, `q_support_index` and `ae_ps_support_index`
    /// (one-based), so that `n1 - n~1` vanishes outside. Missing pseudo core
    /// is zero.
    pub fn from_upf(pp: &Pseudopotential) -> Result<Self, PawError> {
        if pp.class() != PseudopotentialClass::Paw {
            return Err(PawError::Dataset("not a PAW dataset".into()));
        }
        let (Some(aug), Some(paw)) = (pp.augmentation(), pp.paw()) else {
            return Err(PawError::Dataset("missing augmentation or PAW data".into()));
        };
        let mesh = pp.mesh();
        let full = mesh.r().len();
        let n = paw
            .iraug
            .max(paw.q_support_index)
            .max(paw.ae_ps_support_index)
            .max(MIN_POINTS)
            .min(full);
        if n < MIN_POINTS {
            return Err(PawError::Dataset("sphere has too few mesh points".into()));
        }
        let cut = |v: &[f64]| -> Result<Vec<f64>, PawError> {
            if v.len() < n {
                return Err(PawError::Dataset("radial array shorter than sphere".into()));
            }
            Ok(v[..n].to_vec())
        };
        let wf = &paw.wavefunctions;
        let l: Vec<usize> = pp.projectors().iter().map(|p| p.l()).collect();
        if wf.ae.len() != l.len() || wf.ps.len() != l.len() {
            return Err(PawError::Dataset(
                "partial-wave count differs from projector count".into(),
            ));
        }
        Ok(Self {
            r: cut(mesh.r())?,
            rab: cut(mesh.rab())?,
            ae_wfc: wf.ae.iter().map(|v| cut(v)).collect::<Result<_, _>>()?,
            ps_wfc: wf.ps.iter().map(|v| cut(v)).collect::<Result<_, _>>()?,
            l,
            aug: aug
                .qfuncl
                .iter()
                .map(|c| {
                    Ok(SphereAugmentation {
                        i: c.i,
                        j: c.j,
                        l: c.l,
                        values: cut(&c.values)?,
                    })
                })
                .collect::<Result<_, PawError>>()?,
            ae_core: cut(&paw.ae_core_density)?,
            ps_core: match &paw.ps_core_density {
                Some(v) => cut(v)?,
                None => vec![0.0; n],
            },
        })
    }

    pub(crate) fn validate(&self) -> Result<(), PawError> {
        let n = self.r.len();
        let bad = |s: &str| Err(PawError::Dataset(s.into()));
        if n < MIN_POINTS || self.rab.len() != n {
            return bad("mesh too short or rab length differs");
        }
        if self.r[0] <= 0.0 || self.r.windows(2).any(|w| w[1] <= w[0]) {
            return bad("r must be positive and strictly increasing");
        }
        if self.rab.iter().any(|x| !(x.is_finite() && *x > 0.0)) {
            return bad("rab must be finite and positive");
        }
        if self.l.iter().any(|&l| l > 3) {
            return bad("projector l > 3");
        }
        let nb = self.l.len();
        if self.ae_wfc.len() != nb || self.ps_wfc.len() != nb {
            return bad("partial-wave count differs from channel count");
        }
        let arrays = self
            .ae_wfc
            .iter()
            .chain(&self.ps_wfc)
            .chain(std::iter::once(&self.ae_core))
            .chain(std::iter::once(&self.ps_core))
            .chain(self.aug.iter().map(|a| &a.values));
        for a in arrays {
            if a.len() != n || a.iter().any(|x| !x.is_finite()) {
                return bad("radial array length or non-finite value");
            }
        }
        for a in &self.aug {
            if a.i > a.j
                || a.j >= nb
                || a.l < self.l[a.i].abs_diff(self.l[a.j])
                || a.l > self.l[a.i] + self.l[a.j]
                || (a.l + self.l[a.i] + self.l[a.j]) % 2 == 1
            {
                return bad("augmentation channel index or L out of range");
            }
        }
        Ok(())
    }
}

/// Smallest sphere mesh (one 7-point derivative stencil).
pub const MIN_POINTS: usize = 7;

/// High-order quadrature, cumulative integrals and first derivative on a
/// (typically logarithmic) radial mesh, all in the uniform index coordinate
/// `x` with `dr = rab dx`:
///
/// - interval integrals `int_{x_m}^{x_m+1}` by the 6-point Lagrange rule on
///   the nearest nodes (centred inside, shifted at the ends; global order 6);
/// - node weights are their sums (used for every energy integral);
/// - cumulative inner integrals `int_0^{r_k}` add the origin segment
///   `[0, r_0]` assuming the integrand `t^{L+2} n_LM(t)` with `n_LM ~ t^L`;
/// - first derivative by the 7-point Lagrange stencil (centred inside).
///
/// Every operator is linear, and its transpose is provided so that energy
/// derivatives are exact for the discrete energies.
#[derive(Clone, Debug)]
pub(crate) struct RadialOps {
    pub r: Vec<f64>,
    /// Node weights including `rab`.
    pub weights: Vec<f64>,
    /// Per interval m: first node and the six weights (including `rab`).
    intervals: Vec<(usize, [f64; 6])>,
    /// Per node: first node and seven weights (including `1/rab`).
    derivative: Vec<(usize, [f64; 7])>,
}

impl RadialOps {
    pub fn new(r: &[f64], rab: &[f64]) -> Self {
        let n = r.len();
        assert!(n >= MIN_POINTS && rab.len() == n);
        let rule: Vec<[f64; 6]> = (0..5).map(interval_rule).collect();
        let mut intervals = Vec::with_capacity(n - 1);
        let mut weights = vec![0.0; n];
        for m in 0..n - 1 {
            let s = m.saturating_sub(2).min(n - 6);
            let mut w = rule[m - s];
            for (j, wj) in w.iter_mut().enumerate() {
                *wj *= rab[s + j];
                weights[s + j] += *wj;
            }
            intervals.push((s, w));
        }
        let stencils: Vec<[f64; 7]> = (0..7).map(derivative_rule).collect();
        let derivative = (0..n)
            .map(|p| {
                let s = p.saturating_sub(3).min(n - 7);
                let mut w = stencils[p - s];
                for wj in w.iter_mut() {
                    *wj /= rab[p];
                }
                (s, w)
            })
            .collect();
        Self {
            r: r.to_vec(),
            weights,
            intervals,
            derivative,
        }
    }
    pub fn len(&self) -> usize {
        self.r.len()
    }
    fn interval_values(&self, g: &[f64]) -> Vec<f64> {
        self.intervals
            .iter()
            .map(|(s, w)| w.iter().zip(&g[*s..*s + 6]).map(|(w, g)| w * g).sum())
            .collect()
    }
    /// `F_k = head * g_0 + int_{r_0}^{r_k} g dr`.
    pub fn inner(&self, g: &[f64], head: f64) -> Vec<f64> {
        let iv = self.interval_values(g);
        let mut out = Vec::with_capacity(g.len());
        let mut acc = head * g[0];
        out.push(acc);
        for v in iv {
            acc += v;
            out.push(acc);
        }
        out
    }
    /// Transpose of [`Self::inner`].
    pub fn inner_t(&self, y: &[f64], head: f64) -> Vec<f64> {
        let n = y.len();
        let mut out = vec![0.0; n];
        out[0] = head * y.iter().sum::<f64>();
        // suffix S_m = sum_{k > m} y_k
        let mut suffix = 0.0;
        for m in (0..n - 1).rev() {
            suffix += y[m + 1];
            let (s, w) = &self.intervals[m];
            for (j, wj) in w.iter().enumerate() {
                out[s + j] += suffix * wj;
            }
        }
        out
    }
    /// `O_k = int_{r_k}^{r_end} g dr`.
    pub fn outer(&self, g: &[f64]) -> Vec<f64> {
        let iv = self.interval_values(g);
        let n = g.len();
        let mut out = vec![0.0; n];
        let mut acc = 0.0;
        for k in (0..n - 1).rev() {
            acc += iv[k];
            out[k] = acc;
        }
        out
    }
    /// Transpose of [`Self::outer`].
    pub fn outer_t(&self, y: &[f64]) -> Vec<f64> {
        let n = y.len();
        let mut out = vec![0.0; n];
        let mut prefix = 0.0;
        for ((s, w), &ym) in self.intervals.iter().zip(y) {
            prefix += ym;
            for (j, wj) in w.iter().enumerate() {
                out[s + j] += prefix * wj;
            }
        }
        out
    }
    /// `df/dr` at every node.
    pub fn derivative(&self, f: &[f64]) -> Vec<f64> {
        self.derivative
            .iter()
            .map(|(s, w)| w.iter().zip(&f[*s..*s + 7]).map(|(w, f)| w * f).sum())
            .collect()
    }
    /// Transpose of [`Self::derivative`], accumulated into `out`.
    pub fn derivative_t_add(&self, y: &[f64], out: &mut [f64]) {
        for ((s, w), &yp) in self.derivative.iter().zip(y) {
            for (j, wj) in w.iter().enumerate() {
                out[s + j] += yp * wj;
            }
        }
    }
}

/// Coefficients (ascending powers) of the Lagrange basis polynomial `j` on
/// the integer nodes `0..count`.
fn lagrange_basis(count: usize, j: usize) -> Vec<f64> {
    let mut poly = vec![1.0];
    let mut denom = 1.0;
    for k in 0..count {
        if k == j {
            continue;
        }
        let mut next = vec![0.0; poly.len() + 1];
        for (d, c) in poly.iter().enumerate() {
            next[d + 1] += c;
            next[d] -= c * k as f64;
        }
        poly = next;
        denom *= j as f64 - k as f64;
    }
    poly.iter().map(|c| c / denom).collect()
}

/// `int_o^{o+1} L_j(t) dt` for the six-node basis.
fn interval_rule(o: usize) -> [f64; 6] {
    std::array::from_fn(|j| {
        lagrange_basis(6, j)
            .iter()
            .enumerate()
            .map(|(d, c)| {
                let p = (d + 1) as i32;
                c * (((o + 1) as f64).powi(p) - (o as f64).powi(p)) / p as f64
            })
            .sum()
    })
}

/// `L_j'(e)` for the seven-node basis (derivative at node `e`).
fn derivative_rule(e: usize) -> [f64; 7] {
    std::array::from_fn(|j| {
        if j == e {
            (0..7)
                .filter(|&k| k != e)
                .map(|k| 1.0 / (e as f64 - k as f64))
                .sum()
        } else {
            let num: f64 = (0..7)
                .filter(|&k| k != j && k != e)
                .map(|k| e as f64 - k as f64)
                .product();
            let den: f64 = (0..7)
                .filter(|&k| k != j)
                .map(|k| j as f64 - k as f64)
                .product();
            num / den
        }
    })
}

/// Logarithmic mesh `r_i = r_end exp((i - (n-1)) dx)`, `rab = dx r` (test
/// helper and oracle-comparison mesh; real datasets bring their own mesh).
pub fn log_mesh(r_end: f64, dx: f64, n: usize) -> (Vec<f64>, Vec<f64>) {
    let r: Vec<f64> = (0..n)
        .map(|i| r_end * ((i as f64 - (n - 1) as f64) * dx).exp())
        .collect();
    let rab = r.iter().map(|r| r * dx).collect();
    (r, rab)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paw_onecentre_radial_rules_are_exact_on_polynomials() {
        // In the index coordinate (rab = 1) the 6-point rule integrates
        // quintics exactly on every interval and the 7-point derivative is
        // exact on sextics.
        let n = 12;
        let x: Vec<f64> = (0..n).map(|i| 1.0 + i as f64).collect();
        let ops = RadialOps::new(&x, &vec![1.0; n]);
        let f: Vec<f64> = x.iter().map(|t| t.powi(5) - 3.0 * t * t + 1.0).collect();
        let exact =
            |a: f64, b: f64| (b.powi(6) - a.powi(6)) / 6.0 - (b.powi(3) - a.powi(3)) + (b - a);
        let inner = ops.inner(&f, 0.0);
        let outer = ops.outer(&f);
        for k in 0..n {
            assert!((inner[k] - exact(x[0], x[k])).abs() < 1e-9 * exact(x[0], x[n - 1]));
            assert!((outer[k] - exact(x[k], x[n - 1])).abs() < 1e-9 * exact(x[0], x[n - 1]));
        }
        let g: Vec<f64> = x.iter().map(|t| t.powi(6) - 2.0 * t).collect();
        let d = ops.derivative(&g);
        for k in 0..n {
            let e = 6.0 * x[k].powi(5) - 2.0;
            assert!(
                (d[k] - e).abs() <= 1e-9 * e.abs().max(1.0),
                "{k} {} {e}",
                d[k]
            );
        }
    }

    #[test]
    fn paw_onecentre_radial_transposes() {
        let (r, rab) = log_mesh(2.0, 0.05, 40);
        let ops = RadialOps::new(&r, &rab);
        let a: Vec<f64> = (0..40).map(|i| ((i * 7 % 11) as f64 - 5.0) / 3.0).collect();
        let b: Vec<f64> = (0..40).map(|i| ((i * 5 % 13) as f64 - 6.0) / 4.0).collect();
        let dot = |u: &[f64], v: &[f64]| u.iter().zip(v).map(|(u, v)| u * v).sum::<f64>();
        let h = 0.37;
        let lhs = dot(&b, &ops.inner(&a, h));
        let rhs = dot(&ops.inner_t(&b, h), &a);
        assert!((lhs - rhs).abs() <= 1e-13 * lhs.abs().max(1.0));
        let lhs = dot(&b, &ops.outer(&a));
        let rhs = dot(&ops.outer_t(&b), &a);
        assert!((lhs - rhs).abs() <= 1e-13 * lhs.abs().max(1.0));
        let lhs = dot(&b, &ops.derivative(&a));
        let mut t = vec![0.0; 40];
        ops.derivative_t_add(&b, &mut t);
        let rhs = dot(&t, &a);
        assert!((lhs - rhs).abs() <= 1e-12 * lhs.abs().max(1.0));
    }
}
