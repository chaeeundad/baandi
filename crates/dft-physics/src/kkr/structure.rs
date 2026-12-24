//! KKR 3D lattice structure constants `G^0_{LL'}(k; z)` (WS1: kkr-core).
//!
//! Independently derived from Korringa-Kohn-Rostoker multiple-scattering theory
//! and Ham-Segall (1961) Ewald summation in Hartree atomic units (`H_0 = -1/2 nabla^2`,
//! `kappa = sqrt(2 z)` with `Im(kappa) > 0` for `Im(z) > 0`).
//!
//! # Conventions
//!
//! Real spherical harmonics `Y_{lm}(r_hat)` are indexed canonically via
//! `lm_index(l, m) = l^2 + (l + m)` (`m = -l..=l`):
//! - `m < 0`: `sqrt(2) * N_{l,|m|} * P_l^{|m|}(cos theta) * sin(|m| phi)`
//! - `m = 0`: `N_{l,0} * P_l^0(cos theta)`
//! - `m > 0`: `sqrt(2) * N_{l,m} * P_l^m(cos theta) * cos(m phi)`
//!
//! with unsigned Ferrers associated Legendre polynomials `P_l^m(x) = (1-x^2)^{m/2} d^m/dx^m P_l(x)`.
//!
//! The 3D Bravais lattice structure constants satisfy:
//! ```text
//! G^0_{LL'}(k; z) = sum_{R != 0} exp(-i k . R) G^{0, R, 0}_{LL'}(z)
//!                 = 8 pi * sum_{L''} i^{l - l' + l''} C(L, L', L'') D_{L''}(k; z),
//! D_L(k; z)       = -i kappa * sum_{R != 0} exp(-i k . R) h_l^(+)(kappa R) Y_L(R_hat),
//! ```
//! and obey exact Bravais symmetries:
//! - `G^0_{LL'}(-k; z) = (-1)^{l + l'} G^0_{LL'}(k; z)`
//! - `G^0_{L'L}(k; z)  = G^0_{LL'}(-k; z)`
//! - `Im(G^0_{LL}(k; E + i 0^+)) = +2 kappa` away from free-electron poles `|k + G|^2 = 2 E`.

use std::f64::consts::{FRAC_2_SQRT_PI, PI, SQRT_2, TAU};

use dft_geometry::Cell;
use nalgebra::DMatrix;
use num_complex::Complex64;

use crate::kkr::conventions::{ComplexEnergy, KkrError, index_to_lm, lm_index, lmmax_for};

/// Maximum angular momentum `lmax` for `StructureConstants` (requires `2 * lmax <= 16`).
pub const MAX_STRUCTURE_LMAX: usize = 8;

/// Reusable scratch buffers for allocation-free `real_spherical_harmonics` evaluation
/// inside Ewald lattice loops.
struct SphericalHarmonicScratch {
    y: Vec<f64>,
    cos_m: Vec<f64>,
    sin_m: Vec<f64>,
    plm_norm: Vec<f64>,
}

impl SphericalHarmonicScratch {
    fn new(lmax: usize) -> Self {
        Self {
            y: vec![0.0_f64; lmmax_for(lmax)],
            cos_m: vec![0.0_f64; lmax + 1],
            sin_m: vec![0.0_f64; lmax + 1],
            plm_norm: vec![0.0_f64; (lmax + 1) * (lmax + 2) / 2],
        }
    }
}

/// Evaluate real spherical harmonics `Y_{lm}(dir_hat)` for `l = 0..=lmax`
/// in canonical `lm_index(l, m)` order.
///
/// For `dir = [0, 0, 0]`, returns `Y_{00} = 1 / sqrt(4 pi)` and `0` for all `l >= 1`.
pub fn real_spherical_harmonics(lmax: usize, dir: [f64; 3]) -> Result<Vec<f64>, KkrError> {
    if lmax > 2 * MAX_STRUCTURE_LMAX {
        return Err(KkrError::InvalidInput(format!(
            "lmax={lmax} exceeds maximum {}",
            2 * MAX_STRUCTURE_LMAX
        )));
    }
    let mut scratch = SphericalHarmonicScratch::new(lmax);
    fill_real_spherical_harmonics(lmax, dir, &mut scratch)?;
    Ok(scratch.y)
}

fn fill_real_spherical_harmonics(
    lmax: usize,
    dir: [f64; 3],
    scratch: &mut SphericalHarmonicScratch,
) -> Result<(), KkrError> {
    if dir.iter().any(|x| !x.is_finite()) {
        return Err(KkrError::NonFinite(
            "direction vector contains non-finite coordinate".into(),
        ));
    }

    let r2 = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
    if r2 == 0.0 {
        scratch.y.fill(0.0);
        scratch.y[0] = 1.0 / (4.0 * PI).sqrt();
        return Ok(());
    }

    let r = r2.sqrt();
    let cos_theta = (dir[2] / r).clamp(-1.0, 1.0);
    let rho = (dir[0] * dir[0] + dir[1] * dir[1]).sqrt();
    let (cos_phi, sin_phi) = if rho > 0.0 {
        (dir[0] / rho, dir[1] / rho)
    } else {
        (1.0, 0.0)
    };

    // cos(m phi) and sin(m phi) via Chebyshev/angle-addition recurrence.
    scratch.cos_m[0] = 1.0;
    scratch.sin_m[0] = 0.0;
    for m in 1..=lmax {
        scratch.cos_m[m] = scratch.cos_m[m - 1] * cos_phi - scratch.sin_m[m - 1] * sin_phi;
        scratch.sin_m[m] = scratch.sin_m[m - 1] * cos_phi + scratch.cos_m[m - 1] * sin_phi;
    }

    fill_normalized_associated_legendre(lmax, cos_theta, &mut scratch.plm_norm);

    for l in 0..=lmax {
        let base = l * l + l;
        scratch.y[base] = scratch.plm_norm[plm_flat(l, 0)];
        for m in 1..=l {
            let val = SQRT_2 * scratch.plm_norm[plm_flat(l, m)];
            scratch.y[base + m] = val * scratch.cos_m[m];
            scratch.y[base - m] = val * scratch.sin_m[m];
        }
    }

    Ok(())
}

#[inline]
fn plm_flat(l: usize, m: usize) -> usize {
    l * (l + 1) / 2 + m
}

/// Compute `N_{l,m} * P_l^m(x)` for `0 <= m <= l <= lmax`, where
/// `N_{l,m} = sqrt((2l+1)/(4 pi) * (l-m)!/(l+m)!)` and `P_l^m` is the unsigned Ferrers function.
fn normalized_associated_legendre(lmax: usize, x: f64) -> Vec<f64> {
    let size = (lmax + 1) * (lmax + 2) / 2;
    let mut out = vec![0.0_f64; size];
    fill_normalized_associated_legendre(lmax, x, &mut out);
    out
}

fn fill_normalized_associated_legendre(lmax: usize, x: f64, out: &mut [f64]) {
    let sin_theta = (1.0 - x * x).max(0.0).sqrt();

    // Compute P_l^m(x) with normalization folded in stably to avoid factorial overflow.
    out[plm_flat(0, 0)] = 1.0 / (4.0 * PI).sqrt();
    for m in 1..=lmax {
        // N_{m,m} P_m^m(x) = sqrt((2m+1)/(2m)) * sin(theta) * N_{m-1,m-1} P_{m-1}^{m-1}(x)
        let factor = ((2 * m + 1) as f64 / (2 * m) as f64).sqrt();
        out[plm_flat(m, m)] = factor * sin_theta * out[plm_flat(m - 1, m - 1)];
    }
    for m in 0..lmax {
        // N_{m+1,m} P_{m+1}^m(x) = sqrt(2m+3) * x * N_{m,m} P_m^m(x)
        let factor = ((2 * m + 3) as f64).sqrt();
        out[plm_flat(m + 1, m)] = factor * x * out[plm_flat(m, m)];
    }
    for m in 0..=lmax {
        for l in (m + 2)..=lmax {
            let a = (((2 * l - 1) * (2 * l + 1)) as f64 / ((l - m) * (l + m)) as f64).sqrt();
            let b = (((2 * l + 1) * (l + m - 1) * (l - m - 1)) as f64
                / ((2 * l - 3) * (l - m) * (l + m)) as f64)
                .sqrt();
            out[plm_flat(l, m)] = a * x * out[plm_flat(l - 1, m)] - b * out[plm_flat(l - 2, m)];
        }
    }
}

/// Exact real Gaunt coefficients `C(L, L', L'') = integral Y_L Y_{L'} Y_{L''} dOmega`
/// for `l, l' <= lmax` and `l'' <= 2 * lmax`.
#[derive(Clone, Debug)]
pub struct GauntTable {
    lmax: usize,
    lmmax: usize,
    /// Sparse nonzero entries `(lpp_idx, c_val)` indexed by `l1 * lmmax + l2`.
    entries: Vec<Vec<(usize, f64)>>,
}

impl GauntTable {
    /// Precompute exact Gaunt coefficients via Gauss-Legendre polar quadrature
    /// and exact analytic azimuthal integration.
    pub fn new(lmax: usize) -> Result<Self, KkrError> {
        if lmax > MAX_STRUCTURE_LMAX {
            return Err(KkrError::InvalidInput(format!(
                "lmax={lmax} exceeds MAX_STRUCTURE_LMAX={MAX_STRUCTURE_LMAX}"
            )));
        }
        let lmmax = lmmax_for(lmax);
        let lmax_double = 2 * lmax;
        let lmmax_double = lmmax_for(lmax_double);

        // Polynomial degree in cos(theta) is at most l1 + l2 + l3 <= 4 * lmax;
        // n_theta = 2 * lmax + 2 integrates up to degree 4 * lmax + 3 exactly.
        let n_theta = 2 * lmax + 2;
        let (gl_x, gl_w) = gauss_legendre(n_theta);

        let plm_nodes: Vec<Vec<f64>> = gl_x
            .iter()
            .map(|&x| normalized_associated_legendre(lmax_double, x))
            .collect();

        let mut entries = vec![Vec::new(); lmmax * lmmax];

        for idx1 in 0..lmmax {
            let (l1, m1) = index_to_lm(idx1);
            let am1 = m1.unsigned_abs();
            for idx2 in 0..lmmax {
                let (l2, m2) = index_to_lm(idx2);
                let am2 = m2.unsigned_abs();
                let l3_min = l1.abs_diff(l2);
                let l3_max = l1 + l2;
                let mut row = Vec::new();

                for idx3 in 0..lmmax_double {
                    let (l3, m3) = index_to_lm(idx3);
                    if l3 < l3_min || l3 > l3_max || !(l1 + l2 + l3).is_multiple_of(2) {
                        continue;
                    }
                    let phi_int = azimuthal_triple_integral(m1, m2, m3);
                    if phi_int.abs() < 1e-15 {
                        continue;
                    }
                    let am3 = m3.unsigned_abs();
                    let p1 = plm_flat(l1, am1);
                    let p2 = plm_flat(l2, am2);
                    let p3 = plm_flat(l3, am3);

                    let mut theta_int = 0.0_f64;
                    for q in 0..n_theta {
                        theta_int +=
                            gl_w[q] * plm_nodes[q][p1] * plm_nodes[q][p2] * plm_nodes[q][p3];
                    }
                    let val = phi_int * theta_int;
                    if val.abs() > 1e-14 {
                        row.push((idx3, val));
                    }
                }
                entries[idx1 * lmmax + idx2] = row;
            }
        }

        Ok(Self {
            lmax,
            lmmax,
            entries,
        })
    }

    #[inline]
    pub fn lmax(&self) -> usize {
        self.lmax
    }

    /// Return `C(l1_idx, l2_idx, l3_idx)` (`0.0` if forbidden by selection rules).
    pub fn get(&self, l1_idx: usize, l2_idx: usize, l3_idx: usize) -> f64 {
        for &(k, v) in &self.entries[l1_idx * self.lmmax + l2_idx] {
            if k == l3_idx {
                return v;
            }
        }
        0.0
    }

    /// Sparse nonzero `(l3_idx, C(l1_idx, l2_idx, l3_idx))` entries for a given `(l1_idx, l2_idx)`.
    #[inline]
    pub fn nonzero_entries(&self, l1_idx: usize, l2_idx: usize) -> &[(usize, f64)] {
        &self.entries[l1_idx * self.lmmax + l2_idx]
    }
}

/// Exact integral `int_0^{2 pi} Phi_{m1}(phi) Phi_{m2}(phi) Phi_{m3}(phi) dphi`,
/// where `Phi_0 = 1`, `Phi_{m>0} = sqrt(2) cos(m phi)`, `Phi_{m<0} = sqrt(2) sin(|m| phi)`.
fn azimuthal_triple_integral(m1: isize, m2: isize, m3: isize) -> f64 {
    fn terms(m: isize) -> [(isize, Complex64); 2] {
        if m == 0 {
            [(0, Complex64::new(1.0, 0.0)), (0, Complex64::new(0.0, 0.0))]
        } else if m > 0 {
            let c = Complex64::new(1.0 / SQRT_2, 0.0);
            [(m, c), (-m, c)]
        } else {
            let am = -m;
            let c = Complex64::new(0.0, -1.0 / SQRT_2);
            [(am, c), (-am, -c)]
        }
    }

    let t1 = terms(m1);
    let t2 = terms(m2);
    let t3 = terms(m3);
    let mut sum = Complex64::new(0.0, 0.0);
    for &(k1, c1) in &t1 {
        if c1.norm_sqr() == 0.0 {
            continue;
        }
        for &(k2, c2) in &t2 {
            if c2.norm_sqr() == 0.0 {
                continue;
            }
            for &(k3, c3) in &t3 {
                if c3.norm_sqr() == 0.0 {
                    continue;
                }
                if k1 + k2 + k3 == 0 {
                    sum += c1 * c2 * c3;
                }
            }
        }
    }
    TAU * sum.re
}

/// Gauss-Legendre nodes and weights on `[-1, 1]` of order `n >= 1`.
fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut x = vec![0.0_f64; n];
    let mut w = vec![0.0_f64; n];
    let half = n.div_ceil(2);
    for i in 0..half {
        let mut z = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut dp = 0.0;
        for _ in 0..32 {
            let mut p0 = 1.0;
            let mut p1 = z;
            for k in 2..=n {
                let p2 = ((2 * k - 1) as f64 * z * p1 - (k - 1) as f64 * p0) / (k as f64);
                p0 = p1;
                p1 = p2;
            }
            dp = (n as f64) * (z * p1 - p0) / (z * z - 1.0);
            let dz = p1 / dp;
            z -= dz;
            if dz.abs() < 1e-15 {
                break;
            }
        }
        x[i] = -z;
        x[n - 1 - i] = z;
        let wi = 2.0 / ((1.0 - z * z) * dp * dp);
        w[i] = wi;
        w[n - 1 - i] = wi;
    }
    (x, w)
}

/// Complex Faddeeva function `w(z) = exp(-z^2) * erfc(-i z)` accurate to `< 1e-14`
/// across the complex plane.
///
/// Uses the Laplace continued fraction for `|z| >= 7.5` (`Im(z) >= 0`), the exact
/// Poisson-summation trapezoidal rule with adaptive half-step shift for `|z| < 7.5`,
/// and the reflection identity `w(z) = 2 exp(-z^2) - w(-z)` for `Im(z) < 0`.
pub fn faddeeva_w(z: Complex64) -> Complex64 {
    if z.im < 0.0 {
        return 2.0 * (-z * z).exp() - faddeeva_w(-z);
    }

    if z.norm() >= 7.5 {
        // Laplace continued fraction in the upper half-plane:
        // w(z) = (i / sqrt(pi)) / (z - (1/2) / (z - 1 / (z - (3/2) / ...)))
        let mut cf = Complex64::new(0.0, 0.0);
        for n in (1..=26).rev() {
            let a = 0.5 * (n as f64);
            cf = Complex64::new(a, 0.0) / (z - cf);
        }
        return Complex64::new(0.0, 0.5 * FRAC_2_SQRT_PI) / (z - cf);
    }

    // Poisson-summation trapezoidal rule with h = 0.45, M = 16:
    // aliasing error ~ exp(-pi^2 / h^2) < 1e-21, tail ~ exp(-(M*h)^2) < 1e-22.
    const H: f64 = 0.45;
    const M: isize = 16;

    let frac = z.re / H - (z.re / H).round();
    let use_shifted = z.im < 0.5 && frac.abs() < 0.25;
    let pref = Complex64::new(0.0, H / PI);
    let mut sum = Complex64::new(0.0, 0.0);

    if use_shifted {
        for k in -M..M {
            let t = (k as f64 + 0.5) * H;
            let wt = (-t * t).exp();
            sum += wt / (z - Complex64::new(t, 0.0));
        }
        let phase = Complex64::new(0.0, TAU / H) * z;
        let exp_phase = phase.exp();
        let pole = 2.0 * (-z * z + phase).exp() / (Complex64::new(1.0, 0.0) + exp_phase);
        pref * sum + pole
    } else {
        for k in -M..=M {
            let t = (k as f64) * H;
            let wt = (-t * t).exp();
            sum += wt / (z - Complex64::new(t, 0.0));
        }
        let phase = Complex64::new(0.0, TAU / H) * z;
        let exp_phase = phase.exp();
        let pole = 2.0 * (-z * z + phase).exp() / (Complex64::new(1.0, 0.0) - exp_phase);
        pref * sum - pole
    }
}

/// Scaled complex complementary error function `erfcx(z) = exp(z^2) * erfc(z) = w(i z)`.
#[inline]
fn erfcx_complex(z: Complex64) -> Complex64 {
    faddeeva_w(Complex64::new(-z.im, z.re))
}

/// 3D Bravais lattice KKR structure constants calculator `G^0_{LL'}(k; z)`
/// using exact Ham-Segall Ewald summation.
#[derive(Clone, Debug)]
pub struct StructureConstants {
    cell: Cell,
    lmax: usize,
    gaunt: GauntTable,
    /// Optional explicit Ewald splitting parameter `eta` in `Bohr^-2`.
    /// When `None`, chosen automatically per energy to balance real and reciprocal sums.
    custom_eta_bohr_inv2: Option<f64>,
    /// Precomputed lattice vectors (columns of `A`) and reciprocal vectors (columns of `B`).
    a_vecs: [[f64; 3]; 3],
    b_vecs: [[f64; 3]; 3],
    a_norms: [f64; 3],
    b_norms: [f64; 3],
    /// Precomputed `i^{l - l' + l''} * C(L, L', L'')` contraction table per `(L, L')`.
    /// Stored as `(lpp_idx, weight)` for fast `G^0` assembly from `D_{L''}`.
    contraction: Vec<Vec<(usize, Complex64)>>,
}

impl StructureConstants {
    /// Create a structure-constants calculator for a 3D Bravais `cell` up to `lmax`
    /// using an automatically tuned Ewald splitting parameter.
    pub fn new(cell: Cell, lmax: usize) -> Result<Self, KkrError> {
        Self::build(cell, lmax, None)
    }

    /// Create a structure-constants calculator with an explicit Ewald splitting
    /// parameter `eta_bohr_inv2 > 0` (useful for Ewald-independence verification).
    pub fn with_ewald_eta(cell: Cell, lmax: usize, eta_bohr_inv2: f64) -> Result<Self, KkrError> {
        if !eta_bohr_inv2.is_finite() || eta_bohr_inv2 <= 0.0 {
            return Err(KkrError::InvalidInput(format!(
                "eta_bohr_inv2 must be finite and > 0, got {eta_bohr_inv2}"
            )));
        }
        Self::build(cell, lmax, Some(eta_bohr_inv2))
    }

    fn build(cell: Cell, lmax: usize, custom_eta_bohr_inv2: Option<f64>) -> Result<Self, KkrError> {
        let gaunt = GauntTable::new(lmax)?;
        let a_cols = cell.lattice_columns_bohr();
        let b_cols = cell.reciprocal_columns_inverse_bohr();
        let a_vecs: [[f64; 3]; 3] =
            std::array::from_fn(|j| [a_cols[0][j], a_cols[1][j], a_cols[2][j]]);
        let b_vecs = std::array::from_fn(|j| [b_cols[0][j], b_cols[1][j], b_cols[2][j]]);
        let a_norms = a_vecs.map(vec3_norm);
        let b_norms = b_vecs.map(vec3_norm);

        let lmmax = lmmax_for(lmax);
        let mut contraction = vec![Vec::new(); lmmax * lmmax];
        for l1_idx in 0..lmmax {
            let (l1, _) = index_to_lm(l1_idx);
            for l2_idx in 0..lmmax {
                let (l2, _) = index_to_lm(l2_idx);
                let mut row = Vec::new();
                for &(l3_idx, c_val) in gaunt.nonzero_entries(l1_idx, l2_idx) {
                    let (l3, _) = index_to_lm(l3_idx);
                    // Power of i: i^{l1 - l2 + l3}; since l1 + l2 + l3 is even, exponent is even,
                    // so i^{l1 - l2 + l3} = (-1)^{(l1 - l2 + l3) / 2} is purely real!
                    let exp = (l1 as isize) - (l2 as isize) + (l3 as isize);
                    let phase = i_pow(exp);
                    row.push((l3_idx, phase * (8.0 * PI * c_val)));
                }
                contraction[l1_idx * lmmax + l2_idx] = row;
            }
        }

        Ok(Self {
            cell,
            lmax,
            gaunt,
            custom_eta_bohr_inv2,
            a_vecs,
            b_vecs,
            a_norms,
            b_norms,
            contraction,
        })
    }

    #[inline]
    pub fn cell(&self) -> &Cell {
        &self.cell
    }

    #[inline]
    pub fn lmax(&self) -> usize {
        self.lmax
    }

    #[inline]
    pub fn gaunt(&self) -> &GauntTable {
        &self.gaunt
    }

    /// Convert a fractional reciprocal vector `k_frac` to Cartesian `Bohr^-1` via `k = B * k_frac`.
    pub fn k_fractional_to_cartesian(&self, k_frac: [f64; 3]) -> [f64; 3] {
        let mut k_cart = [0.0_f64; 3];
        for (b_vec, &kf) in self.b_vecs.iter().zip(&k_frac) {
            for (kc, &bc) in k_cart.iter_mut().zip(b_vec) {
                *kc += bc * kf;
            }
        }
        k_cart
    }

    /// Compute the reduced Ewald structure constants `D_L(k; z)` for `l = 0..=2 * lmax`
    /// at Cartesian wavevector `k_cart_bohr_inv` and complex energy `z`.
    pub fn reduced_dl(
        &self,
        k_cart_bohr_inv: [f64; 3],
        z: ComplexEnergy,
    ) -> Result<Vec<Complex64>, KkrError> {
        if k_cart_bohr_inv.iter().any(|x| !x.is_finite()) {
            return Err(KkrError::NonFinite(
                "non-finite k-vector in StructureConstants::reduced_dl".into(),
            ));
        }

        // Fold k into the first primitive reciprocal cell to minimize G-vector bounds;
        // D_L(k + G_0; z) = D_L(k; z) identically for any reciprocal lattice vector G_0.
        let k_cart = self.fold_k_cartesian(k_cart_bohr_inv);
        let k_norm = vec3_norm(k_cart);

        let kappa = z.kappa_bohr_inv();
        let kappa2 = z.z_ha * 2.0; // exact kappa^2 = 2 z
        let vol = self.cell.volume_bohr3();

        let eta = self.custom_eta_bohr_inv2.unwrap_or_else(|| {
            (PI / vol.powf(2.0 / 3.0))
                .max(kappa2.norm() * 0.25)
                .max(0.05)
        });
        let sqrt_eta = eta.sqrt();
        let inv_4eta = 0.25 / eta;

        let lmax2 = 2 * self.lmax;
        let lmmax2 = lmmax_for(lmax2);
        let mut d_l = vec![Complex64::new(0.0, 0.0); lmmax2];

        // Precompute powers of 1 / kappa: inv_kappa_pow[l] = kappa^{-l}.
        let inv_kappa = Complex64::new(1.0, 0.0) / kappa;
        let mut inv_kappa_pow = vec![Complex64::new(1.0, 0.0); lmax2 + 1];
        for l in 1..=lmax2 {
            inv_kappa_pow[l] = inv_kappa_pow[l - 1] * inv_kappa;
        }

        // --- Part 1: Reciprocal-space sum D_L^{(1)}(k; z) ---
        // D_L^(1) = -(4 pi (-i)^l) / (V * kappa^l) * sum_G [ q^l Y_L(q_hat) / (q^2 - kappa^2) ] * exp((kappa^2 - q^2)/(4 eta))
        let cutoff_exp = 38.0 + (lmax2 as f64);
        let q_max2 = (4.0 * eta * cutoff_exp + kappa2.re.max(0.0)).max(4.0 * eta * 10.0);
        let q_max = q_max2.sqrt();

        let g_max_radius = q_max + k_norm;
        let m_bounds = [
            ((g_max_radius * self.a_norms[0]) / TAU).ceil() as isize + 1,
            ((g_max_radius * self.a_norms[1]) / TAU).ceil() as isize + 1,
            ((g_max_radius * self.a_norms[2]) / TAU).ceil() as isize + 1,
        ];

        let mut recip_accum = vec![Complex64::new(0.0, 0.0); lmmax2];
        let mut sh_scratch = SphericalHarmonicScratch::new(lmax2);
        for m0 in -m_bounds[0]..=m_bounds[0] {
            let m0f = m0 as f64;
            for m1 in -m_bounds[1]..=m_bounds[1] {
                let m1f = m1 as f64;
                for m2 in -m_bounds[2]..=m_bounds[2] {
                    let m2f = m2 as f64;
                    let q = [
                        k_cart[0]
                            + m0f * self.b_vecs[0][0]
                            + m1f * self.b_vecs[1][0]
                            + m2f * self.b_vecs[2][0],
                        k_cart[1]
                            + m0f * self.b_vecs[0][1]
                            + m1f * self.b_vecs[1][1]
                            + m2f * self.b_vecs[2][1],
                        k_cart[2]
                            + m0f * self.b_vecs[0][2]
                            + m1f * self.b_vecs[1][2]
                            + m2f * self.b_vecs[2][2],
                    ];
                    let q2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
                    if q2 > q_max2 {
                        continue;
                    }
                    let denom = Complex64::new(q2, 0.0) - kappa2;
                    let exp_fac = ((kappa2 - Complex64::new(q2, 0.0)) * inv_4eta).exp();
                    let base = exp_fac / denom;

                    if q2 < 1e-28 {
                        // Only l = 0 contributes when |k + G| = 0.
                        recip_accum[0] += base / (4.0 * PI).sqrt();
                    } else {
                        let q_len = q2.sqrt();
                        fill_real_spherical_harmonics(lmax2, q, &mut sh_scratch)?;
                        let mut q_pow = 1.0_f64;
                        for l in 0..=lmax2 {
                            let scale = base * q_pow;
                            let start = l * l;
                            let end = (l + 1) * (l + 1);
                            for (acc, &y_val) in recip_accum[start..end]
                                .iter_mut()
                                .zip(&sh_scratch.y[start..end])
                            {
                                *acc += scale * y_val;
                            }
                            q_pow *= q_len;
                        }
                    }
                }
            }
        }

        let neg_4pi_over_v = -4.0 * PI / vol;
        for (l, &inv_kp) in inv_kappa_pow.iter().enumerate() {
            let pref = Complex64::new(neg_4pi_over_v, 0.0) * i_pow(-(l as isize)) * inv_kp;
            let start = l * l;
            let end = (l + 1) * (l + 1);
            for idx in start..end {
                d_l[idx] += pref * recip_accum[idx];
            }
        }

        // --- Part 2: Real-space sum D_L^{(2)}(k; z) ---
        // D_L^(2) = -(2^{l+1} / (sqrt(pi) kappa^l)) * sum_{R != 0} exp(-i k . R) R^l Y_L(R_hat) I_l(R, kappa, eta)
        let r_max2 = ((cutoff_exp + (kappa2.re * inv_4eta).max(0.0)) / eta).max(10.0 / eta);
        let r_max = r_max2.sqrt();
        let n_bounds = [
            ((r_max * self.b_norms[0]) / TAU).ceil() as isize + 1,
            ((r_max * self.b_norms[1]) / TAU).ceil() as isize + 1,
            ((r_max * self.b_norms[2]) / TAU).ceil() as isize + 1,
        ];

        let sqrt_pi = PI.sqrt();
        let kappa_over_2sqrt_eta = kappa / (2.0 * sqrt_eta);
        let i_unit = Complex64::new(0.0, 1.0);
        let mut real_accum = vec![Complex64::new(0.0, 0.0); lmmax2];
        let mut i_vals = vec![Complex64::new(0.0, 0.0); lmax2 + 1];

        for n0 in -n_bounds[0]..=n_bounds[0] {
            let n0f = n0 as f64;
            for n1 in -n_bounds[1]..=n_bounds[1] {
                let n1f = n1 as f64;
                for n2 in -n_bounds[2]..=n_bounds[2] {
                    if n0 == 0 && n1 == 0 && n2 == 0 {
                        continue;
                    }
                    let n2f = n2 as f64;
                    let r_vec = [
                        n0f * self.a_vecs[0][0] + n1f * self.a_vecs[1][0] + n2f * self.a_vecs[2][0],
                        n0f * self.a_vecs[0][1] + n1f * self.a_vecs[1][1] + n2f * self.a_vecs[2][1],
                        n0f * self.a_vecs[0][2] + n1f * self.a_vecs[1][2] + n2f * self.a_vecs[2][2],
                    ];
                    let r2 = r_vec[0] * r_vec[0] + r_vec[1] * r_vec[1] + r_vec[2] * r_vec[2];
                    if r2 > r_max2 {
                        continue;
                    }
                    let r = r2.sqrt();
                    let k_dot_r =
                        k_cart[0] * r_vec[0] + k_cart[1] * r_vec[1] + k_cart[2] * r_vec[2];
                    let bloch = Complex64::new(k_dot_r.cos(), -k_dot_r.sin());

                    // Compute I_l(R, kappa, eta) = int_{sqrt(eta)}^inf u^{2l} exp(-R^2 u^2 + kappa^2/(4 u^2)) du.
                    let g0 = (Complex64::new(-r2 * eta, 0.0) + kappa2 * inv_4eta).exp();
                    let r_sqrt_eta = Complex64::new(r * sqrt_eta, 0.0);
                    let shift = i_unit * kappa_over_2sqrt_eta;
                    let z_minus = r_sqrt_eta + shift;
                    let z_plus = r_sqrt_eta - shift;
                    let ex_minus = erfcx_complex(z_minus);
                    let ex_plus = erfcx_complex(z_plus);

                    let i0 = (sqrt_pi / (4.0 * r)) * g0 * (ex_minus + ex_plus);
                    let im1 = (i_unit * sqrt_pi / (2.0 * kappa)) * g0 * (ex_minus - ex_plus);
                    i_vals[0] = i0;

                    let inv_2r2 = 0.5 / r2;
                    let mut eta_pow = sqrt_eta; // eta^{l - 1/2} starting at l=1
                    for l in 1..=lmax2 {
                        let i_prev = i_vals[l - 1];
                        let i_prev2 = if l == 1 { im1 } else { i_vals[l - 2] };
                        i_vals[l] = (Complex64::new(eta_pow, 0.0) * g0
                            + Complex64::new((2 * l - 1) as f64, 0.0) * i_prev
                            - 0.5 * kappa2 * i_prev2)
                            * inv_2r2;
                        eta_pow *= eta;
                    }

                    fill_real_spherical_harmonics(lmax2, r_vec, &mut sh_scratch)?;
                    let mut r_pow = 1.0_f64;
                    for (l, &il_val) in i_vals.iter().enumerate() {
                        let weight = bloch * r_pow * il_val;
                        let start = l * l;
                        let end = (l + 1) * (l + 1);
                        for (acc, &y_val) in real_accum[start..end]
                            .iter_mut()
                            .zip(&sh_scratch.y[start..end])
                        {
                            *acc += weight * y_val;
                        }
                        r_pow *= r;
                    }
                }
            }
        }

        let mut two_pow = 2.0_f64; // 2^{l+1} starting at l=0
        for (l, &inv_kp) in inv_kappa_pow.iter().enumerate() {
            let pref = Complex64::new(-two_pow / sqrt_pi, 0.0) * inv_kp;
            let start = l * l;
            let end = (l + 1) * (l + 1);
            for idx in start..end {
                d_l[idx] += pref * real_accum[idx];
            }
            two_pow *= 2.0;
        }

        // --- Part 3: Self-interaction subtraction D_{00}^{(3)}(z) (l = 0 only) ---
        // D_{00}^(3) = (sqrt(eta) / pi) * exp(kappa^2/(4 eta)) * [ 1 + i sqrt(pi) w_0 w(w_0) ],
        // where w_0 = kappa / (2 sqrt(eta)).
        let w0 = kappa_over_2sqrt_eta;
        let d00_self = (sqrt_eta / PI)
            * (kappa2 * inv_4eta).exp()
            * (Complex64::new(1.0, 0.0) + i_unit * sqrt_pi * w0 * faddeeva_w(w0));
        d_l[0] += d00_self;

        if d_l.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
            return Err(KkrError::NonFinite(
                "non-finite reduced structure constant D_L(k; z)".into(),
            ));
        }

        Ok(d_l)
    }

    /// Compute the full `lmmax x lmmax` KKR structure-constant matrix `G^0_{LL'}(k; z)`
    /// (row-major, Hartree atomic units) at Cartesian wavevector `k_cart_bohr_inv`.
    pub fn matrix_cartesian(
        &self,
        k_cart_bohr_inv: [f64; 3],
        z: ComplexEnergy,
    ) -> Result<Vec<Complex64>, KkrError> {
        let d_l = self.reduced_dl(k_cart_bohr_inv, z)?;
        let lmmax = lmmax_for(self.lmax);
        let mut g0 = vec![Complex64::new(0.0, 0.0); lmmax * lmmax];
        for row in 0..lmmax {
            for col in 0..lmmax {
                let mut sum = Complex64::new(0.0, 0.0);
                for &(l3_idx, coeff) in &self.contraction[row * lmmax + col] {
                    sum += coeff * d_l[l3_idx];
                }
                g0[row * lmmax + col] = sum;
            }
        }
        Ok(g0)
    }

    /// Compute `G^0_{LL'}(k; z)` at fractional reciprocal coordinates `k_frac`.
    pub fn matrix_fractional(
        &self,
        k_frac: [f64; 3],
        z: ComplexEnergy,
    ) -> Result<Vec<Complex64>, KkrError> {
        let k_cart = self.k_fractional_to_cartesian(k_frac);
        self.matrix_cartesian(k_cart, z)
    }

    /// Compute `G^0_{LL'}(k; z)` directly as a `nalgebra::DMatrix<Complex64>`.
    pub fn matrix_dmatrix_cartesian(
        &self,
        k_cart_bohr_inv: [f64; 3],
        z: ComplexEnergy,
    ) -> Result<DMatrix<Complex64>, KkrError> {
        let row_major = self.matrix_cartesian(k_cart_bohr_inv, z)?;
        let lmmax = lmmax_for(self.lmax);
        Ok(DMatrix::from_fn(lmmax, lmmax, |r, c| {
            row_major[r * lmmax + c]
        }))
    }

    /// Fold a Cartesian k-vector into `[-0.5, 0.5)^3` fractional coordinates to keep `|k|` minimal.
    fn fold_k_cartesian(&self, k_cart: [f64; 3]) -> [f64; 3] {
        // k_frac_j = (a_j . k_cart) / (2 pi) by lattice duality.
        let mut k_frac = [0.0_f64; 3];
        for (a_vec, kf) in self.a_vecs.iter().zip(&mut k_frac) {
            let dot = a_vec[0] * k_cart[0] + a_vec[1] * k_cart[1] + a_vec[2] * k_cart[2];
            let f = dot / TAU;
            *kf = f - (f + 0.5).floor();
        }
        self.k_fractional_to_cartesian(k_frac)
    }
}

#[inline]
fn vec3_norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// Exact integer power `i^n` for signed `n`.
#[inline]
fn i_pow(n: isize) -> Complex64 {
    match n.rem_euclid(4) {
        0 => Complex64::new(1.0, 0.0),
        1 => Complex64::new(0.0, 1.0),
        2 => Complex64::new(-1.0, 0.0),
        3 => Complex64::new(0.0, -1.0),
        _ => unreachable!(),
    }
}

/// Helper to index `(l, m)` directly for consumers/tests.
pub fn channel_index(l: usize, m: isize) -> Result<usize, KkrError> {
    lm_index(l, m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kkr::scattering::spherical_hankel_plus;

    fn fcc_cu_cell() -> Cell {
        // fcc lattice constant a = 6.83 Bohr (Cu-like primitive cell).
        let a = 6.83;
        Cell::from_user_rows_bohr([
            [0.0, 0.5 * a, 0.5 * a],
            [0.5 * a, 0.0, 0.5 * a],
            [0.5 * a, 0.5 * a, 0.0],
        ])
        .unwrap()
    }

    #[test]
    fn faddeeva_identities_and_continuity() {
        // 1. On positive imaginary axis: w(i y) = exp(y^2) * erfc(y).
        for y in [0.0, 0.3, 1.2, 4.5, 7.4, 7.6, 12.0] {
            let w_val = faddeeva_w(Complex64::new(0.0, y));
            let expected = (y * y).exp() * libm::erfc(y);
            let rel = (w_val - Complex64::new(expected, 0.0)).norm() / expected.max(1e-30);
            assert!(
                rel < 1e-13,
                "w(i*{y}) failed: got {w_val:?}, expected {expected}, rel={rel:.3e}"
            );
        }
        // 2. Real axis: Re(w(x)) = exp(-x^2).
        for x in [0.0, 0.225, 0.45, 1.37, 4.2, 7.45, 7.55] {
            let w_val = faddeeva_w(Complex64::new(x, 0.0));
            let expected_re = (-x * x).exp();
            assert!(
                (w_val.re - expected_re).abs() < 1e-13,
                "Re(w({x})) failed: got {}, expected {}",
                w_val.re,
                expected_re
            );
        }
        // 3. ODE check: w'(z) = -2 z w(z) + 2i / sqrt(pi) across complex plane.
        let h = 1e-6;
        for &z in &[
            Complex64::new(0.7, 0.3),
            Complex64::new(2.1, 1.4),
            Complex64::new(6.8, 3.1),
            Complex64::new(8.2, 2.5),
            Complex64::new(-1.5, 0.4),
            Complex64::new(1.2, -0.3),
        ] {
            let dw_num = (faddeeva_w(z + h) - faddeeva_w(z - h)) / (2.0 * h);
            let dw_exact = -2.0 * z * faddeeva_w(z) + Complex64::new(0.0, FRAC_2_SQRT_PI);
            let err = (dw_num - dw_exact).norm();
            assert!(err < 1e-9, "Faddeeva ODE failed at z={z:?}: err={err:.3e}");
        }
    }

    #[test]
    fn real_spherical_harmonics_orthonormality_and_gaunt_symmetry() {
        let lmax = 3;
        let lmmax = lmmax_for(lmax);
        let n_theta = 10;
        let n_phi = 20;
        let (gl_x, gl_w) = gauss_legendre(n_theta);
        let dphi = TAU / (n_phi as f64);

        let mut overlap = vec![0.0_f64; lmmax * lmmax];
        for q in 0..n_theta {
            let cos_t = gl_x[q];
            let sin_t = (1.0 - cos_t * cos_t).sqrt();
            for p in 0..n_phi {
                let phi = (p as f64) * dphi;
                let dir = [sin_t * phi.cos(), sin_t * phi.sin(), cos_t];
                let y = real_spherical_harmonics(lmax, dir).unwrap();
                let wt = gl_w[q] * dphi;
                for i in 0..lmmax {
                    for j in 0..lmmax {
                        overlap[i * lmmax + j] += wt * y[i] * y[j];
                    }
                }
            }
        }
        for i in 0..lmmax {
            for j in 0..lmmax {
                let expected = if i == j { 1.0 } else { 0.0 };
                let err = (overlap[i * lmmax + j] - expected).abs();
                assert!(
                    err < 1e-13,
                    "Y_L orthonormality failed at ({i},{j}): err={err:.3e}"
                );
            }
        }

        // Gaunt symmetry: C(L1, L2, L3) = C(L2, L1, L3) and C(L, L, 0) = 1/sqrt(4 pi).
        let gaunt = GauntTable::new(lmax).unwrap();
        let y00 = 1.0 / (4.0 * PI).sqrt();
        for l1 in 0..lmmax {
            assert!((gaunt.get(l1, l1, 0) - y00).abs() < 1e-14);
            for l2 in 0..lmmax {
                for l3 in 0..lmmax_for(2 * lmax) {
                    let a = gaunt.get(l1, l2, l3);
                    let b = gaunt.get(l2, l1, l3);
                    assert!((a - b).abs() < 1e-14);
                }
            }
        }
    }

    #[test]
    fn ewald_structure_constants_eta_independence_symmetries_and_direct_sum() {
        let cell = fcc_cu_cell();
        let lmax = 3;
        let lmmax = lmmax_for(lmax);

        // 1. Ewald splitting parameter eta independence at small imaginary part (eta_E = 0.005 Ha).
        let z_small_eta = ComplexEnergy::retarded_ha(0.37, 0.005).unwrap();
        let k_frac = [0.17, -0.23, 0.31];
        let s1 = StructureConstants::with_ewald_eta(cell.clone(), lmax, 0.12).unwrap();
        let s2 = StructureConstants::with_ewald_eta(cell.clone(), lmax, 0.28).unwrap();
        let s3 = StructureConstants::with_ewald_eta(cell.clone(), lmax, 0.55).unwrap();

        let g1 = s1.matrix_fractional(k_frac, z_small_eta).unwrap();
        let g2 = s2.matrix_fractional(k_frac, z_small_eta).unwrap();
        let g3 = s3.matrix_fractional(k_frac, z_small_eta).unwrap();

        let diff_12 = g1
            .iter()
            .zip(&g2)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        let diff_23 = g2
            .iter()
            .zip(&g3)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        assert!(
            diff_12 < 1e-10,
            "Ewald eta independence (0.12 vs 0.28) failed: max diff={diff_12:.3e}"
        );
        assert!(
            diff_23 < 1e-10,
            "Ewald eta independence (0.28 vs 0.55) failed: max diff={diff_23:.3e}"
        );

        // 2. Exact symmetry identities:
        //    G^0_{LL'}(-k; z) = (-1)^{l+l'} G^0_{LL'}(k; z)
        //    G^0_{L'L}(k; z)  = G^0_{LL'}(-k; z)
        let g_pos = s2.matrix_fractional(k_frac, z_small_eta).unwrap();
        let g_neg = s2
            .matrix_fractional([-k_frac[0], -k_frac[1], -k_frac[2]], z_small_eta)
            .unwrap();
        let mut max_inv_err = 0.0_f64;
        let mut max_trans_err = 0.0_f64;
        for r in 0..lmmax {
            let (l1, _) = index_to_lm(r);
            for c in 0..lmmax {
                let (l2, _) = index_to_lm(c);
                let sign = if (l1 + l2).is_multiple_of(2) {
                    1.0
                } else {
                    -1.0
                };
                let e_inv = (g_neg[r * lmmax + c] - sign * g_pos[r * lmmax + c]).norm();
                let e_trans = (g_pos[c * lmmax + r] - g_neg[r * lmmax + c]).norm();
                max_inv_err = max_inv_err.max(e_inv);
                max_trans_err = max_trans_err.max(e_trans);
            }
        }
        assert!(
            max_inv_err < 1e-12,
            "inversion symmetry failed: max err={max_inv_err:.3e}"
        );
        assert!(
            max_trans_err < 1e-12,
            "transposition symmetry failed: max err={max_trans_err:.3e}"
        );

        // 3. Direct real-space lattice sum oracle at large Im(z) = 0.8 Ha where exp(i kappa R) decays fast.
        let z_damped = ComplexEnergy::retarded_ha(0.25, 0.80).unwrap();
        let kappa = z_damped.kappa_bohr_inv();
        let k_cart = s2.k_fractional_to_cartesian(k_frac);
        let d_ewald = s2.reduced_dl(k_cart, z_damped).unwrap();

        let lmax2 = 2 * lmax;
        let lmmax2 = lmmax_for(lmax2);
        let mut d_direct = vec![Complex64::new(0.0, 0.0); lmmax2];
        let a_cols = cell.lattice_columns_bohr();
        let a_vecs: [[f64; 3]; 3] =
            std::array::from_fn(|j| [a_cols[0][j], a_cols[1][j], a_cols[2][j]]);
        let neg_i_kappa = Complex64::new(0.0, -1.0) * kappa;
        for n0 in -9isize..=9 {
            for n1 in -9isize..=9 {
                for n2 in -9isize..=9 {
                    if n0 == 0 && n1 == 0 && n2 == 0 {
                        continue;
                    }
                    let r_vec = [
                        n0 as f64 * a_vecs[0][0]
                            + n1 as f64 * a_vecs[1][0]
                            + n2 as f64 * a_vecs[2][0],
                        n0 as f64 * a_vecs[0][1]
                            + n1 as f64 * a_vecs[1][1]
                            + n2 as f64 * a_vecs[2][1],
                        n0 as f64 * a_vecs[0][2]
                            + n1 as f64 * a_vecs[1][2]
                            + n2 as f64 * a_vecs[2][2],
                    ];
                    let r = vec3_norm(r_vec);
                    if r > 38.0 {
                        continue;
                    }
                    let kr = k_cart[0] * r_vec[0] + k_cart[1] * r_vec[1] + k_cart[2] * r_vec[2];
                    let bloch = Complex64::new(kr.cos(), -kr.sin());
                    let h = spherical_hankel_plus(lmax2, kappa * r).unwrap();
                    let y = real_spherical_harmonics(lmax2, r_vec).unwrap();
                    for (l, &hl) in h.iter().enumerate() {
                        let fac = neg_i_kappa * bloch * hl;
                        for idx in (l * l)..((l + 1) * (l + 1)) {
                            d_direct[idx] += fac * y[idx];
                        }
                    }
                }
            }
        }
        let max_direct_err = d_ewald
            .iter()
            .zip(&d_direct)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        assert!(
            max_direct_err < 1e-10,
            "Ewald vs direct real-space sum failed: max err={max_direct_err:.3e}"
        );

        // 4. Optical theorem cancellation check on the real axis (away from free-electron poles):
        // Im(G^0_{LL}(k; E + i 0+)) = +2 kappa.
        let z_real = ComplexEnergy::retarded_ha(0.37, 1e-10).unwrap();
        let kappa_real = (2.0 * 0.37_f64).sqrt();
        let g_real = s2.matrix_fractional(k_frac, z_real).unwrap();
        let mut max_im_err = 0.0_f64;
        for i in 0..lmmax {
            let im_diag = g_real[i * lmmax + i].im;
            let err = (im_diag - 2.0 * kappa_real).abs();
            max_im_err = max_im_err.max(err);
            assert!(
                err < 1e-6,
                "Im(G^0_{{{i},{i}}}) = {im_diag}, expected +2 kappa = {}, err={err:.3e}",
                2.0 * kappa_real
            );
        }
        println!(
            "ewald_g0: eta_diff_12={diff_12:.3e}, eta_diff_23={diff_23:.3e}, inv_err={max_inv_err:.3e}, trans_err={max_trans_err:.3e}, direct_sum_err={max_direct_err:.3e}, im_2kappa_err={max_im_err:.3e}"
        );
    }
}
