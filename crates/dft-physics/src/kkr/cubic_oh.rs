//! Exact cubic point-group (`O_h`) real-spherical-harmonic site-matrix projector
//! for nonmagnetic cubic IBZ (`fcc_oh`) KKR and single-site CPA calculations (Issue #221).
//!
//! Independently derived from real-spherical-harmonic representation theory of the
//! 48-element cubic point group `O_h`:
//!
//! - Every `R in O_h` acts orthogonally on the canonical real spherical harmonics
//!   `Y_{lm}(r_hat)` of [`crate::kkr::structure::real_spherical_harmonics`]:
//!   `Y_l(R r_hat) = U_l(R) Y_l(r_hat)`, with `U_l(R)^T U_l(R) = I_{2l+1}`.
//! - On a cubic Bravais lattice whose structure constants satisfy
//!   `G^0(R k; z) = U(R) G^0(k; z) U(R)^T`, any `O_h`-invariant effective t-matrix
//!   `U(R) t_eff U(R)^T = t_eff` obeys
//!   `tau^{00}_{full-BZ}(z) = P_{O_h}(tau^{00}_{IBZ}(z)) = (1 / 48) sum_{R in O_h} U(R) tau^{00}_{IBZ}(z) U(R)^T`.
//! - Projecting **both** `tau^{00}` and `t_eff` onto the exact `O_h`-invariant subspace
//!   preserves `U(R) t_eff U(R)^T = t_eff` across every CPA iteration, preventing both
//!   spurious symmetry-broken CPA branches and exponential amplification of non-`O_h`
//!   rounding perturbations in `t_eff`.

use std::f64::consts::TAU;

use nalgebra::DMatrix;
use num_complex::Complex64;

use crate::kkr::conventions::{KkrError, lmmax_for};
use crate::kkr::structure::{MAX_STRUCTURE_LMAX, real_spherical_harmonics};

/// Number of symmetry operations in the full cubic point group `O_h`.
pub const OH_GROUP_ORDER: usize = 48;

const OH_ORTHO_TOL: f64 = 1e-12;
const OH_CLOSURE_TOL: f64 = 1e-12;

/// Precomputed 48-operation cubic point-group (`O_h`) projector in the canonical
/// real-spherical-harmonic basis `lm_index(l, m) = l^2 + (l + m)` (`l = 0..=lmax`).
#[derive(Clone, Debug)]
pub struct CubicOhProjector {
    lmax: usize,
    lmmax: usize,
    rotations_3x3: Vec<[[f64; 3]; 3]>,
    /// Block-diagonal orthogonal matrices `u_blocks[l][op]` of dimension `(2l + 1) x (2l + 1)`.
    u_blocks: Vec<Vec<DMatrix<f64>>>,
}

impl CubicOhProjector {
    /// Construct and self-verify the 48 real-orthogonal `O_h` representation matrices
    /// `U_l(R)` (`l = 0..=lmax`) matching [`real_spherical_harmonics`].
    pub fn new(lmax: usize) -> Result<Self, KkrError> {
        if lmax > MAX_STRUCTURE_LMAX {
            return Err(KkrError::InvalidInput(format!(
                "CubicOhProjector lmax={lmax} exceeds MAX_STRUCTURE_LMAX={MAX_STRUCTURE_LMAX}"
            )));
        }
        let lmmax = lmmax_for(lmax);
        let rotations_3x3 = generate_oh_rotations_3x3();
        let pts = fibonacci_sphere_points(128);
        let n_pts = pts.len();

        let mut y_base = Vec::with_capacity(n_pts);
        for &p in &pts {
            y_base.push(real_spherical_harmonics(lmax, p)?);
        }

        // Precompute rotated real spherical harmonics Y(R p_q) for all 48 operations.
        let mut y_rot = Vec::with_capacity(OH_GROUP_ORDER);
        for rot in &rotations_3x3 {
            let mut rows = Vec::with_capacity(n_pts);
            for &p in &pts {
                let rp = mat3_mul_vec3(*rot, p);
                rows.push(real_spherical_harmonics(lmax, rp)?);
            }
            y_rot.push(rows);
        }

        let mut u_blocks: Vec<Vec<DMatrix<f64>>> = Vec::with_capacity(lmax + 1);
        for l in 0..=lmax {
            let dim = 2 * l + 1;
            let start = l * l;

            // Well-conditioned Gram matrix G = Y_l^T Y_l (dim x dim).
            let mut gram = DMatrix::<f64>::zeros(dim, dim);
            for y_q in &y_base {
                let row = &y_q[start..start + dim];
                for (i, &ri) in row.iter().enumerate() {
                    for (j, &rj) in row.iter().enumerate() {
                        gram[(i, j)] += ri * rj;
                    }
                }
            }
            let gram_lu = gram.lu();

            let mut ops_l = Vec::with_capacity(OH_GROUP_ORDER);
            let eye = DMatrix::<f64>::identity(dim, dim);
            for y_rot_g in &y_rot {
                let mut rhs = DMatrix::<f64>::zeros(dim, dim);
                for (y_b, y_r) in y_base.iter().zip(y_rot_g.iter()) {
                    let rb = &y_b[start..start + dim];
                    let rr = &y_r[start..start + dim];
                    for (i, &bi) in rb.iter().enumerate() {
                        for (j, &rj) in rr.iter().enumerate() {
                            rhs[(i, j)] += bi * rj;
                        }
                    }
                }
                let u_t = gram_lu.solve(&rhs).ok_or_else(|| {
                    KkrError::SingularMatrix(format!("CubicOhProjector Gram solve for l={l}"))
                })?;
                let u_l = u_t.transpose();

                let ortho_err = max_abs_real(&(&u_l.transpose() * &u_l - &eye));
                if !ortho_err.is_finite() || ortho_err > OH_ORTHO_TOL {
                    return Err(KkrError::InvalidInput(format!(
                        "CubicOhProjector orthogonality check failed at l={l}: err={ortho_err:.3e}"
                    )));
                }
                ops_l.push(u_l);
            }
            u_blocks.push(ops_l);
        }

        let proj = Self {
            lmax,
            lmmax,
            rotations_3x3,
            u_blocks,
        };
        proj.verify_group_closure()?;
        Ok(proj)
    }

    #[inline]
    pub fn lmax(&self) -> usize {
        self.lmax
    }

    #[inline]
    pub fn lmmax(&self) -> usize {
        self.lmmax
    }

    #[inline]
    pub fn num_operations(&self) -> usize {
        OH_GROUP_ORDER
    }

    /// Return the `3x3` Cartesian orthogonal matrix for `O_h` operation `op_idx in 0..48`.
    #[inline]
    pub fn rotation_matrix_3x3(&self, op_idx: usize) -> [[f64; 3]; 3] {
        self.rotations_3x3[op_idx]
    }

    /// Return the `(2l + 1) x (2l + 1)` real-SH representation block `U_l(R)` for `op_idx in 0..48`.
    #[inline]
    pub fn operation_block(&self, l: usize, op_idx: usize) -> &DMatrix<f64> {
        &self.u_blocks[l][op_idx]
    }

    /// Assemble the full block-diagonal `lmmax x lmmax` real-SH rotation matrix `U(R)`.
    pub fn full_rotation_matrix(&self, op_idx: usize) -> DMatrix<f64> {
        let mut out = DMatrix::<f64>::zeros(self.lmmax, self.lmmax);
        for l in 0..=self.lmax {
            let dim = 2 * l + 1;
            let start = l * l;
            let blk = &self.u_blocks[l][op_idx];
            for i in 0..dim {
                for j in 0..dim {
                    out[(start + i, start + j)] = blk[(i, j)];
                }
            }
        }
        out
    }

    /// Project a dense `lmmax x lmmax` complex site matrix onto the exact `O_h`-invariant
    /// subspace: `P_{O_h}(M) = (1 / 48) sum_{R in O_h} U(R) M U(R)^T`.
    ///
    /// Executes blockwise in `(l1, l2)` (setting odd-parity `l1 + l2` blocks identically to
    /// zero by inversion symmetry `-I in O_h`) with a single reused scratch buffer.
    pub fn project_dmatrix(
        &self,
        mat: &DMatrix<Complex64>,
    ) -> Result<DMatrix<Complex64>, KkrError> {
        if mat.nrows() != self.lmmax || mat.ncols() != self.lmmax {
            return Err(KkrError::DimensionMismatch {
                expected: self.lmmax,
                got: mat.nrows().max(mat.ncols()),
            });
        }
        let max_dim = 2 * self.lmax + 1;
        let mut out = DMatrix::<Complex64>::zeros(self.lmmax, self.lmmax);
        let mut tmp = vec![Complex64::new(0.0, 0.0); max_dim * max_dim];
        let inv_order = 1.0 / (OH_GROUP_ORDER as f64);

        for l1 in 0..=self.lmax {
            let d1 = 2 * l1 + 1;
            let s1 = l1 * l1;
            let u1_ops = &self.u_blocks[l1];
            for l2 in 0..=self.lmax {
                if !(l1 + l2).is_multiple_of(2) {
                    continue;
                }
                let d2 = 2 * l2 + 1;
                let s2 = l2 * l2;
                let u2_ops = &self.u_blocks[l2];

                for (u1, u2) in u1_ops.iter().zip(u2_ops.iter()) {
                    // tmp[a, b] = sum_k u1[(a, k)] * mat[(s1 + k, s2 + b)]
                    for a in 0..d1 {
                        for b in 0..d2 {
                            let mut acc = Complex64::new(0.0, 0.0);
                            for k in 0..d1 {
                                acc += mat[(s1 + k, s2 + b)] * u1[(a, k)];
                            }
                            tmp[a * d2 + b] = acc;
                        }
                    }
                    // out[(s1 + a, s2 + c)] += sum_b tmp[a, b] * u2[(c, b)]
                    for a in 0..d1 {
                        for c in 0..d2 {
                            let mut acc = Complex64::new(0.0, 0.0);
                            for b in 0..d2 {
                                acc += tmp[a * d2 + b] * u2[(c, b)];
                            }
                            out[(s1 + a, s2 + c)] += acc;
                        }
                    }
                }
                for a in 0..d1 {
                    for c in 0..d2 {
                        out[(s1 + a, s2 + c)] *= inv_order;
                    }
                }
            }
        }
        Ok(out)
    }

    /// Project a row-major `lmmax x lmmax` complex site matrix onto the exact `O_h`-invariant
    /// subspace: `P_{O_h}(M) = (1 / 48) sum_{R in O_h} U(R) M U(R)^T`.
    pub fn project_row_major(&self, data: &[Complex64]) -> Result<Vec<Complex64>, KkrError> {
        let expected = self.lmmax * self.lmmax;
        if data.len() != expected {
            return Err(KkrError::DimensionMismatch {
                expected,
                got: data.len(),
            });
        }
        let mat = DMatrix::from_fn(self.lmmax, self.lmmax, |r, c| data[r * self.lmmax + c]);
        let proj = self.project_dmatrix(&mat)?;
        let mut out = Vec::with_capacity(expected);
        for r in 0..self.lmmax {
            for c in 0..self.lmmax {
                out.push(proj[(r, c)]);
            }
        }
        Ok(out)
    }

    /// Compute the infinity-norm `O_h` asymmetry `||M - P_{O_h}(M)||_inf` of a site matrix.
    pub fn asymmetry_inf_norm_dmatrix(&self, mat: &DMatrix<Complex64>) -> Result<f64, KkrError> {
        let proj = self.project_dmatrix(mat)?;
        Ok((mat - &proj)
            .iter()
            .map(|v| v.norm())
            .fold(0.0_f64, f64::max))
    }

    fn verify_group_closure(&self) -> Result<(), KkrError> {
        let keys: Vec<[i8; 9]> = self
            .rotations_3x3
            .iter()
            .map(|&r| mat3_int_key(r))
            .collect();
        for (g1, &r1) in self.rotations_3x3.iter().enumerate() {
            for (g2, &r2) in self.rotations_3x3.iter().enumerate() {
                let prod = mat3_mul(r1, r2);
                let key = mat3_int_key(prod);
                let g12 = keys.iter().position(|&k| k == key).ok_or_else(|| {
                    KkrError::InvalidInput("O_h rotation table is not closed".into())
                })?;
                for (l, blocks_l) in self.u_blocks.iter().enumerate() {
                    let err = max_abs_real(&(&blocks_l[g1] * &blocks_l[g2] - &blocks_l[g12]));
                    if !err.is_finite() || err > OH_CLOSURE_TOL {
                        return Err(KkrError::InvalidInput(format!(
                            "CubicOhProjector closure check failed at l={l}, g1={g1}, g2={g2}: err={err:.3e}"
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

fn generate_oh_rotations_3x3() -> Vec<[[f64; 3]; 3]> {
    const PERMS: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut mats = Vec::with_capacity(OH_GROUP_ORDER);
    for perm in PERMS {
        for sign_mask in 0..8usize {
            let sx = if (sign_mask & 1) == 0 { 1.0 } else { -1.0 };
            let sy = if (sign_mask & 2) == 0 { 1.0 } else { -1.0 };
            let sz = if (sign_mask & 4) == 0 { 1.0 } else { -1.0 };
            let mut r = [[0.0_f64; 3]; 3];
            r[0][perm[0]] = sx;
            r[1][perm[1]] = sy;
            r[2][perm[2]] = sz;
            mats.push(r);
        }
    }
    mats
}

fn fibonacci_sphere_points(count: usize) -> Vec<[f64; 3]> {
    let golden = 0.5 * (1.0 + 5.0_f64.sqrt());
    let mut pts = Vec::with_capacity(count);
    let nf = count as f64;
    for i in 0..count {
        let x = (i as f64) + 0.5;
        let phi = TAU * x / golden;
        let cos_t = 1.0 - 2.0 * x / nf;
        let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
        pts.push([sin_t * phi.cos(), sin_t * phi.sin(), cos_t]);
    }
    pts
}

#[inline]
fn mat3_mul_vec3(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0_f64; 3]; 3];
    for (i, out_row) in out.iter_mut().enumerate() {
        for (j, slot) in out_row.iter_mut().enumerate() {
            *slot = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

fn mat3_int_key(m: [[f64; 3]; 3]) -> [i8; 9] {
    let mut key = [0_i8; 9];
    for (i, row) in m.iter().enumerate() {
        for (j, &val) in row.iter().enumerate() {
            key[i * 3 + j] = val.round() as i8;
        }
    }
    key
}

fn max_abs_real(m: &DMatrix<f64>) -> f64 {
    m.iter().map(|v| v.abs()).fold(0.0_f64, f64::max)
}
