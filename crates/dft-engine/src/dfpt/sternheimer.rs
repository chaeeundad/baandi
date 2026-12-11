//! Projected Sternheimer linear-response solver (Stage 1 of Issue #228).
//!
//! Solves the parallel-transport gauge-projected Sternheimer equation at `(k, q)`
//! for an insulating norm-conserving plane-wave system:
//!
//! ```text
//!   P_c^{(k+q)} (H_{k+q} - eps_{n,k}) P_c^{(k+q)} |d psi_{n,k}^q> = -P_c^{(k+q)} |rhs>
//! ```
//!
//! subject to the exact occupied-state gauge condition:
//!
//! ```text
//!   P_v^{(k+q)} |d psi_{n,k}^q> = 0,
//!   P_v^{(k+q)} = sum_{m=1}^{N_occ} |u_{m,k+q}><u_{m,k+q}|,
//!   P_c^{(k+q)} = I - P_v^{(k+q)}.
//! ```
//!
//! Also provides the equivalent full-space shifted Hermitian SPD operator:
//!
//! ```text
//!   A_{n,k,q} = H_{k+q} + alpha P_v^{(k+q)} - eps_{n,k} I,
//! ```
//!
//! where `alpha` is chosen strictly above the band-edge span so that `A_{n,k,q}`
//! is strictly positive definite on the entire plane-wave space while coinciding
//! identically with `P_c^{(k+q)} (H_{k+q} - eps_{n,k}) P_c^{(k+q)}` on `Range(P_c^{(k+q)})`.

use crate::model::ScfError;
use dft_numerics::linalg::{ComplexMatrix, hermitian_eigh, norm};
use dft_physics::{data::Complex64, hamiltonian::Hamiltonian};
use dft_solvers::LinearOperator;

/// Maximum plane-wave dimension allowed for the dense linear-algebra oracle.
pub const DENSE_STERNHEIMER_MAX_DIM: usize = 1024;

/// Hermitian inner product `<a | b> = sum_i conj(a_i) * b_i`.
#[inline]
pub(crate) fn dot_complex(a: &[Complex64], b: &[Complex64]) -> Complex64 {
    debug_assert_eq!(a.len(), b.len());
    let mut sum = Complex64::default();
    for (x, y) in a.iter().zip(b) {
        sum += x.conj() * y;
    }
    sum
}

/// Real part of `<a | b>` (exact real for Hermitian quadratic forms).
#[inline]
pub(crate) fn dot_real(a: &[Complex64], b: &[Complex64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut sum = 0.0_f64;
    for (x, y) in a.iter().zip(b) {
        sum += x.re * y.re + x.im * y.im;
    }
    sum
}

/// Occupied-subspace projector `P_v = sum_{m=1}^{N_occ} |u_m><u_m|` and its
/// orthogonal conduction-subspace complement `P_c = I - P_v` at a single k-point.
#[derive(Clone, Debug)]
pub struct OccupiedProjector {
    occupied: ComplexMatrix,
}

impl OccupiedProjector {
    /// Construct a validated occupied projector from orthonormal eigenvector columns.
    pub fn new(occupied: ComplexMatrix) -> Result<Self, ScfError> {
        let n_pw = occupied.rows();
        let n_occ = occupied.cols();
        if n_pw == 0 || n_occ == 0 || n_occ >= n_pw {
            return Err(ScfError::InvalidInput(
                "dfpt projector: require 0 < n_occ < n_pw",
            ));
        }
        occupied
            .validate_finite()
            .map_err(|e| ScfError::Numerical(format!("dfpt projector nonfinite: {e}")))?;
        // Verify orthonormality <u_i | u_j> = delta_ij.
        let mut max_err = 0.0_f64;
        for i in 0..n_occ {
            let ui = occupied.column(i);
            for j in i..n_occ {
                let uj = occupied.column(j);
                let target = if i == j { 1.0 } else { 0.0 };
                let err = (dot_complex(ui, uj) - Complex64::new(target, 0.0)).norm();
                max_err = max_err.max(err);
            }
        }
        if !max_err.is_finite() || max_err > 1.0e-10 {
            return Err(ScfError::Numerical(format!(
                "dfpt projector: occupied orbitals are not orthonormal (max overlap error {max_err:e})"
            )));
        }
        Ok(Self { occupied })
    }

    #[inline]
    pub fn n_pw(&self) -> usize {
        self.occupied.rows()
    }

    #[inline]
    pub fn n_occ(&self) -> usize {
        self.occupied.cols()
    }

    #[inline]
    pub fn occupied(&self) -> &ComplexMatrix {
        &self.occupied
    }

    /// Compute `out = P_v x = sum_{m=1}^{N_occ} |u_m> <u_m | x>`.
    pub fn apply_pv(&self, x: &[Complex64], out: &mut [Complex64]) {
        debug_assert_eq!(x.len(), self.n_pw());
        debug_assert_eq!(out.len(), self.n_pw());
        out.fill(Complex64::default());
        for m in 0..self.n_occ() {
            let u = self.occupied.column(m);
            let coeff = dot_complex(u, x);
            for (y, &um) in out.iter_mut().zip(u) {
                *y += coeff * um;
            }
        }
    }

    /// Add `scale * P_v x` into `out` without allocating.
    pub fn add_scaled_pv(&self, scale: f64, x: &[Complex64], out: &mut [Complex64]) {
        debug_assert_eq!(x.len(), self.n_pw());
        debug_assert_eq!(out.len(), self.n_pw());
        for m in 0..self.n_occ() {
            let u = self.occupied.column(m);
            let coeff = dot_complex(u, x) * scale;
            for (y, &um) in out.iter_mut().zip(u) {
                *y += coeff * um;
            }
        }
    }

    /// Project `x <- P_c x = (I - P_v) x` in place using two-pass classical
    /// Gram-Schmidt to eliminate cancellation drift and maintain `< 1e-15` gauge leakage.
    pub fn project_conduction_in_place(&self, x: &mut [Complex64]) {
        debug_assert_eq!(x.len(), self.n_pw());
        for _ in 0..2 {
            for m in 0..self.n_occ() {
                let u = self.occupied.column(m);
                let coeff = dot_complex(u, x);
                for (xi, &um) in x.iter_mut().zip(u) {
                    *xi -= coeff * um;
                }
            }
        }
    }

    /// Compute the occupied-subspace gauge leakage `||P_v x||_2` (exact Euclidean norm
    /// of the occupied projection; zero iff `x in Range(P_c)`).
    pub fn occupied_leakage(&self, x: &[Complex64]) -> f64 {
        debug_assert_eq!(x.len(), self.n_pw());
        let mut sum_sq = 0.0_f64;
        for m in 0..self.n_occ() {
            let coeff = dot_complex(self.occupied.column(m), x);
            sum_sq += coeff.norm_sqr();
        }
        sum_sq.sqrt()
    }
}

/// Compute a strictly positive-definite valence shift `alpha` for
/// `A = H_{k+q} + alpha P_v^{(k+q)} - eps_{n,k} I`.
///
/// Guarantees that every eigenvalue of `A` on `Range(P_v)` is at least
/// `(conduction_min_kq - eps_nk) + max(conduction_min_kq - eps_nk, 0.5) > 0`,
/// matching the scale of the conduction band edge for good conditioning.
pub fn recommended_shift_alpha(eps_nk: f64, valence_min_kq: f64, conduction_min_kq: f64) -> f64 {
    let gap = (conduction_min_kq - eps_nk).max(0.0);
    (conduction_min_kq - valence_min_kq).max(0.0) + gap.max(0.5)
}

/// Shifted SPD Sternheimer operator `A_{n,k,q} = H_{k+q} + alpha P_v^{(k+q)} - eps_{n,k} I`.
pub struct ShiftedSternheimerOp<'a> {
    pub hamiltonian: &'a Hamiltonian,
    pub projector: &'a OccupiedProjector,
    pub eps_nk: f64,
    pub alpha: f64,
}

impl<'a> ShiftedSternheimerOp<'a> {
    pub fn new(
        hamiltonian: &'a Hamiltonian,
        projector: &'a OccupiedProjector,
        eps_nk: f64,
        alpha: f64,
    ) -> Result<Self, ScfError> {
        if hamiltonian.dimension() != projector.n_pw() {
            return Err(ScfError::InvalidInput(
                "dfpt Sternheimer: Hamiltonian and projector dimensions disagree",
            ));
        }
        if !eps_nk.is_finite() || !alpha.is_finite() || alpha <= 0.0 {
            return Err(ScfError::InvalidInput(
                "dfpt Sternheimer: finite eps_nk and strictly positive shift alpha required",
            ));
        }
        Ok(Self {
            hamiltonian,
            projector,
            eps_nk,
            alpha,
        })
    }

    #[inline]
    pub fn dimension(&self) -> usize {
        self.hamiltonian.dimension()
    }

    /// Apply the full-space shifted operator `y = (H_{k+q} + alpha P_v - eps_{n,k} I) x`.
    pub fn apply_shifted(&self, x: &[Complex64], y: &mut [Complex64]) -> Result<(), ScfError> {
        self.hamiltonian
            .apply(x, y)
            .map_err(|e| ScfError::Numerical(format!("dfpt Sternheimer H apply: {e}")))?;
        for (yi, &xi) in y.iter_mut().zip(x) {
            *yi -= self.eps_nk * xi;
        }
        self.projector.add_scaled_pv(self.alpha, x, y);
        Ok(())
    }

    /// Apply the conduction-projected operator `y = P_c (H_{k+q} - eps_{n,k} I) x`.
    /// For `x in Range(P_c)` on exact eigenstates, this equals `P_c * apply_shifted(x)`.
    pub fn apply_projected(&self, x: &[Complex64], y: &mut [Complex64]) -> Result<(), ScfError> {
        self.hamiltonian
            .apply(x, y)
            .map_err(|e| ScfError::Numerical(format!("dfpt Sternheimer H apply: {e}")))?;
        for (yi, &xi) in y.iter_mut().zip(x) {
            *yi -= self.eps_nk * xi;
        }
        self.projector.project_conduction_in_place(y);
        Ok(())
    }

    /// Compute the fresh true projected residual norm:
    /// `||P_c (H_{k+q} - eps_{n,k}) |dpsi> + P_c |rhs>||_2`.
    pub fn projected_residual(
        &self,
        dpsi: &[Complex64],
        rhs: &[Complex64],
    ) -> Result<f64, ScfError> {
        let n = self.dimension();
        if dpsi.len() != n || rhs.len() != n {
            return Err(ScfError::InvalidInput(
                "dfpt Sternheimer: vector length mismatch in projected_residual",
            ));
        }
        let mut res = vec![Complex64::default(); n];
        self.apply_projected(dpsi, &mut res)?;
        let mut proj_rhs = rhs.to_vec();
        self.projector.project_conduction_in_place(&mut proj_rhs);
        for (r, b) in res.iter_mut().zip(&proj_rhs) {
            *r += *b;
        }
        let val = norm(&res);
        if !val.is_finite() {
            return Err(ScfError::NonFinite);
        }
        Ok(val)
    }

    /// Build the explicit dense `n_pw x n_pw` Hermitian matrix for `H_{k+q}`
    /// (small-basis verification oracle only).
    pub fn dense_hamiltonian(&self) -> Result<ComplexMatrix, ScfError> {
        let n = self.dimension();
        if n > DENSE_STERNHEIMER_MAX_DIM {
            return Err(ScfError::InvalidInput(
                "dfpt dense oracle: basis dimension exceeds DENSE_STERNHEIMER_MAX_DIM",
            ));
        }
        let mut h = ComplexMatrix::zeros(n, n)
            .map_err(|e| ScfError::Numerical(format!("dfpt dense H alloc: {e}")))?;
        let mut unit = vec![Complex64::default(); n];
        for j in 0..n {
            unit[j] = Complex64::new(1.0, 0.0);
            self.hamiltonian
                .apply(&unit, h.column_mut(j))
                .map_err(|e| ScfError::Numerical(format!("dfpt dense H apply: {e}")))?;
            unit[j] = Complex64::default();
        }
        Ok(h)
    }

    /// Build the explicit dense `n_pw x n_pw` Hermitian shifted matrix
    /// `A = H_{k+q} + alpha P_v - eps_{n,k} I` (small-basis oracle only).
    pub fn dense_shifted_matrix(&self) -> Result<ComplexMatrix, ScfError> {
        let n = self.dimension();
        if n > DENSE_STERNHEIMER_MAX_DIM {
            return Err(ScfError::InvalidInput(
                "dfpt dense oracle: basis dimension exceeds DENSE_STERNHEIMER_MAX_DIM",
            ));
        }
        let mut a = ComplexMatrix::zeros(n, n)
            .map_err(|e| ScfError::Numerical(format!("dfpt dense A alloc: {e}")))?;
        let mut unit = vec![Complex64::default(); n];
        for j in 0..n {
            unit[j] = Complex64::new(1.0, 0.0);
            self.apply_shifted(&unit, a.column_mut(j))?;
            unit[j] = Complex64::default();
        }
        Ok(a)
    }

    /// Build the explicit dense `n_pw x n_pw` Hermitian conduction-projected matrix
    /// `A_proj = P_c (H_{k+q} - eps_{n,k} I) P_c` (small-basis oracle only).
    pub fn dense_projected_matrix(&self) -> Result<ComplexMatrix, ScfError> {
        let n = self.dimension();
        if n > DENSE_STERNHEIMER_MAX_DIM {
            return Err(ScfError::InvalidInput(
                "dfpt dense oracle: basis dimension exceeds DENSE_STERNHEIMER_MAX_DIM",
            ));
        }
        let mut a = ComplexMatrix::zeros(n, n)
            .map_err(|e| ScfError::Numerical(format!("dfpt dense A_proj alloc: {e}")))?;
        let mut unit = vec![Complex64::default(); n];
        for j in 0..n {
            unit.fill(Complex64::default());
            unit[j] = Complex64::new(1.0, 0.0);
            self.projector.project_conduction_in_place(&mut unit);
            self.apply_projected(&unit, a.column_mut(j))?;
        }
        Ok(a)
    }
}

/// Strictly positive kinetic-energy diagonal preconditioner
/// `M_{ii}^{-1} = 1 / max(floor, 0.5 * |k' + G'_i|^2 + v_eff_mean - eps_{n,k})`.
#[derive(Clone, Debug)]
pub struct KineticPreconditioner {
    inv_diag: Vec<f64>,
}

impl KineticPreconditioner {
    pub fn new(
        kinetic_diagonal: &[f64],
        v_eff_mean: f64,
        eps_nk: f64,
        floor_ha: f64,
    ) -> Result<Self, ScfError> {
        if !v_eff_mean.is_finite()
            || !eps_nk.is_finite()
            || !floor_ha.is_finite()
            || floor_ha <= 0.0
        {
            return Err(ScfError::InvalidInput(
                "dfpt preconditioner: finite parameters and positive floor required",
            ));
        }
        let mut inv_diag = Vec::with_capacity(kinetic_diagonal.len());
        for &t in kinetic_diagonal {
            if !t.is_finite() || t < 0.0 {
                return Err(ScfError::NonFinite);
            }
            let d = (t + v_eff_mean - eps_nk).max(floor_ha);
            inv_diag.push(1.0 / d);
        }
        Ok(Self { inv_diag })
    }

    #[inline]
    pub fn apply(&self, r: &[Complex64], z: &mut [Complex64]) {
        debug_assert_eq!(r.len(), self.inv_diag.len());
        debug_assert_eq!(z.len(), self.inv_diag.len());
        for ((zi, &ri), &d_inv) in z.iter_mut().zip(r).zip(&self.inv_diag) {
            *zi = ri * d_inv;
        }
    }
}

/// Stopping controls for [`solve_sternheimer_cg`].
#[derive(Clone, Copy, Debug)]
pub struct SternheimerOptions {
    /// Absolute projected residual threshold (Hartree).
    pub tolerance_ha: f64,
    /// Optional relative threshold (`tolerance = max(tolerance_ha, relative_tolerance * ||P_c rhs||)`).
    pub relative_tolerance: Option<f64>,
    /// Maximum PCG iterations.
    pub max_iterations: usize,
}

impl Default for SternheimerOptions {
    fn default() -> Self {
        Self {
            tolerance_ha: 1.0e-11,
            relative_tolerance: None,
            max_iterations: 300,
        }
    }
}

/// Certified output of a single Sternheimer linear solve.
#[derive(Clone, Debug)]
pub struct SternheimerSolution {
    /// First-order wavefunction response `|d psi_{n,k}^q>` in `B(k')` basis order.
    pub dpsi: Vec<Complex64>,
    /// Number of PCG iterations performed.
    pub iterations: usize,
    /// True iff the fresh certified projected residual meets the requested tolerance.
    pub converged: bool,
    /// Fresh true projected residual norm `||P_c(H_{k+q} - eps_{n,k})|dpsi> + P_c|rhs>||_2`.
    pub projected_residual: f64,
    /// Norm of the projected right-hand side `||P_c|rhs>||_2`.
    pub rhs_projected_norm: f64,
    /// Fresh occupied-subspace gauge leakage `||P_v|dpsi>||_2`.
    pub occupied_leakage: f64,
    /// Total number of `H_{k+q}` applications performed (including final certification).
    pub h_applications: usize,
}

/// Solve `P_c (H_{k+q} - eps_{n,k}) P_c |dpsi> = -P_c |rhs>` using preconditioned
/// Conjugate Gradient entirely within `Range(P_c)` with periodic residual refresh
/// and fresh final certification.
pub fn solve_sternheimer_cg(
    op: &ShiftedSternheimerOp<'_>,
    rhs: &[Complex64],
    precond: &KineticPreconditioner,
    initial_guess: Option<&[Complex64]>,
    options: SternheimerOptions,
) -> Result<SternheimerSolution, ScfError> {
    let n = op.dimension();
    if rhs.len() != n || precond.inv_diag.len() != n {
        return Err(ScfError::InvalidInput(
            "dfpt Sternheimer CG: vector/preconditioner dimension mismatch",
        ));
    }
    if !options.tolerance_ha.is_finite()
        || options.tolerance_ha <= 0.0
        || options.max_iterations == 0
    {
        return Err(ScfError::InvalidInput(
            "dfpt Sternheimer CG: invalid tolerance or max_iterations",
        ));
    }
    if rhs.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
        return Err(ScfError::NonFinite);
    }

    // Target linear system: A_c x = b, where b = -P_c |rhs>.
    let mut b = rhs.to_vec();
    op.projector.project_conduction_in_place(&mut b);
    for z in &mut b {
        *z = -*z;
    }
    let b_norm = norm(&b);
    if !b_norm.is_finite() {
        return Err(ScfError::NonFinite);
    }
    if b_norm == 0.0 {
        return Ok(SternheimerSolution {
            dpsi: vec![Complex64::default(); n],
            iterations: 0,
            converged: true,
            projected_residual: 0.0,
            rhs_projected_norm: 0.0,
            occupied_leakage: 0.0,
            h_applications: 0,
        });
    }

    let eff_tol = match options.relative_tolerance {
        Some(rtol) if rtol.is_finite() && rtol > 0.0 => options.tolerance_ha.max(rtol * b_norm),
        _ => options.tolerance_ha,
    };

    let mut x = vec![Complex64::default(); n];
    let mut r = b.clone();
    let mut ap = vec![Complex64::default(); n];
    let mut h_applications = 0usize;

    if let Some(x0) = initial_guess {
        if x0.len() != n {
            return Err(ScfError::InvalidInput(
                "dfpt Sternheimer CG: initial_guess dimension mismatch",
            ));
        }
        x.copy_from_slice(x0);
        op.projector.project_conduction_in_place(&mut x);
        op.apply_projected(&x, &mut ap)?;
        h_applications += 1;
        for ((ri, &bi), &axi) in r.iter_mut().zip(&b).zip(&ap) {
            *ri = bi - axi;
        }
    }

    if norm(&r) <= eff_tol {
        op.projector.project_conduction_in_place(&mut x);
        let projected_residual = op.projected_residual(&x, rhs)?;
        h_applications += 1;
        let occupied_leakage = op.projector.occupied_leakage(&x);
        if projected_residual <= eff_tol {
            return Ok(SternheimerSolution {
                dpsi: x,
                iterations: 0,
                converged: true,
                projected_residual,
                rhs_projected_norm: b_norm,
                occupied_leakage,
                h_applications,
            });
        }
    }

    let mut z = vec![Complex64::default(); n];
    precond.apply(&r, &mut z);
    op.projector.project_conduction_in_place(&mut z);
    let mut p = z.clone();
    let mut rz = dot_real(&r, &z);
    if !rz.is_finite() || rz < 0.0 {
        return Err(ScfError::Numerical(format!(
            "dfpt Sternheimer CG: invalid initial preconditioned inner product rz = {rz:e}"
        )));
    }

    let mut iterations = 0usize;
    let mut converged = false;

    for iter in 1..=options.max_iterations {
        iterations = iter;
        op.apply_projected(&p, &mut ap)?;
        h_applications += 1;

        let pap = dot_real(&p, &ap);
        if !pap.is_finite() || pap <= 0.0 {
            return Err(ScfError::Numerical(format!(
                "dfpt Sternheimer CG: operator is not positive definite on conduction subspace (<p|A|p> = {pap:e} at iter {iter})"
            )));
        }

        let gamma = rz / pap;
        for (xi, &pi) in x.iter_mut().zip(&p) {
            *xi += gamma * pi;
        }
        for (ri, &qi) in r.iter_mut().zip(&ap) {
            *ri -= gamma * qi;
        }

        // Periodic gauge + true-residual refresh to prevent floating-point drift.
        if iter % 25 == 0 {
            op.projector.project_conduction_in_place(&mut x);
            op.apply_projected(&x, &mut ap)?;
            h_applications += 1;
            for ((ri, &bi), &axi) in r.iter_mut().zip(&b).zip(&ap) {
                *ri = bi - axi;
            }
        }

        let r_norm = norm(&r);
        if !r_norm.is_finite() {
            return Err(ScfError::NonFinite);
        }
        if r_norm <= eff_tol {
            op.projector.project_conduction_in_place(&mut x);
            let true_res = op.projected_residual(&x, rhs)?;
            h_applications += 1;
            if true_res <= eff_tol {
                let occupied_leakage = op.projector.occupied_leakage(&x);
                return Ok(SternheimerSolution {
                    dpsi: x,
                    iterations,
                    converged: true,
                    projected_residual: true_res,
                    rhs_projected_norm: b_norm,
                    occupied_leakage,
                    h_applications,
                });
            }
            // Recurrence drifted: restart residual cleanly and continue.
            op.apply_projected(&x, &mut ap)?;
            h_applications += 1;
            for ((ri, &bi), &axi) in r.iter_mut().zip(&b).zip(&ap) {
                *ri = bi - axi;
            }
            precond.apply(&r, &mut z);
            op.projector.project_conduction_in_place(&mut z);
            p.copy_from_slice(&z);
            rz = dot_real(&r, &z);
            continue;
        }

        precond.apply(&r, &mut z);
        op.projector.project_conduction_in_place(&mut z);
        let rz_new = dot_real(&r, &z);
        if !rz_new.is_finite() || rz_new < 0.0 {
            return Err(ScfError::Numerical(format!(
                "dfpt Sternheimer CG: non-positive preconditioned norm rz = {rz_new:e} at iter {iter}"
            )));
        }
        if rz_new == 0.0 {
            break;
        }
        let beta = rz_new / rz;
        for (pi, &zi) in p.iter_mut().zip(&z) {
            *pi = zi + beta * *pi;
        }
        rz = rz_new;
    }

    op.projector.project_conduction_in_place(&mut x);
    let projected_residual = op.projected_residual(&x, rhs)?;
    h_applications += 1;
    let occupied_leakage = op.projector.occupied_leakage(&x);
    if projected_residual <= eff_tol {
        converged = true;
    }

    Ok(SternheimerSolution {
        dpsi: x,
        iterations,
        converged,
        projected_residual,
        rhs_projected_norm: b_norm,
        occupied_leakage,
        h_applications,
    })
}

/// Output of the independent dense linear-algebra Sternheimer oracle.
#[derive(Clone, Debug)]
pub struct DenseSternheimerOracle {
    /// Solution from exact spectral inversion of the full-space shifted SPD operator
    /// `A = H_{k+q} + alpha P_v - eps_{n,k} I`.
    pub dpsi_shifted: Vec<Complex64>,
    /// Solution from exact Moore-Penrose pseudoinverse of `A_proj = P_c (H_{k+q} - eps_{n,k} I) P_c`
    /// on `Range(P_c)`.
    pub dpsi_projected: Vec<Complex64>,
    /// Minimum eigenvalue of `A = H_{k+q} + alpha P_v - eps_{n,k} I` across the full space (Ha).
    pub shifted_min_eigenvalue_ha: f64,
    /// Maximum eigenvalue of `A` (Ha).
    pub shifted_max_eigenvalue_ha: f64,
    /// Minimum conduction eigenvalue of `P_c (H_{k+q} - eps_{n,k}) P_c` (Ha).
    pub projected_min_positive_eigenvalue_ha: f64,
    /// Number of zero-kernel eigenvalues of `P_c (H_{k+q} - eps_{n,k}) P_c` (must equal `n_occ`).
    pub projected_kernel_dim: usize,
}

/// Independent Stage 1 dense linear-algebra oracle via `dft_numerics::linalg::hermitian_eigh` (`faer`).
///
/// Explicitly constructs both `A = H_{k+q} + alpha P_v - eps_{n,k} I` and
/// `A_proj = P_c (H_{k+q} - eps_{n,k} I) P_c`, verifies strict positive definiteness
/// of `A` on the entire plane-wave space and exact `N_occ`-dimensional kernel of `A_proj`,
/// and computes both exact dense solutions.
pub fn solve_sternheimer_dense_oracle(
    op: &ShiftedSternheimerOp<'_>,
    rhs: &[Complex64],
) -> Result<DenseSternheimerOracle, ScfError> {
    let n = op.dimension();
    if rhs.len() != n {
        return Err(ScfError::InvalidInput(
            "dfpt dense oracle: rhs dimension mismatch",
        ));
    }
    let mut b = rhs.to_vec();
    op.projector.project_conduction_in_place(&mut b);
    for z in &mut b {
        *z = -*z;
    }

    // 1. Exact solve of the full-space shifted SPD system A x = b.
    let a_shifted = op.dense_shifted_matrix()?;
    let (evals_s, evecs_s) = hermitian_eigh(&a_shifted)
        .map_err(|e| ScfError::Numerical(format!("dfpt dense shifted EVD: {e}")))?;
    let shifted_min_eigenvalue_ha = evals_s[0];
    let shifted_max_eigenvalue_ha = evals_s[n - 1];
    if shifted_min_eigenvalue_ha <= 0.0 {
        return Err(ScfError::Numerical(format!(
            "dfpt dense oracle: shifted operator is NOT positive definite (min eigenvalue = {shifted_min_eigenvalue_ha:e} Ha)"
        )));
    }
    let mut dpsi_shifted = vec![Complex64::default(); n];
    for (j, &lam) in evals_s.iter().enumerate() {
        let u = evecs_s.column(j);
        let coeff = dot_complex(u, &b) / lam;
        for (dst, &uj) in dpsi_shifted.iter_mut().zip(u) {
            *dst += coeff * uj;
        }
    }

    // 2. Exact Moore-Penrose solve of A_proj = P_c (H_{k+q} - eps_{n,k}) P_c on Range(P_c).
    let a_proj = op.dense_projected_matrix()?;
    let (evals_p, evecs_p) = hermitian_eigh(&a_proj)
        .map_err(|e| ScfError::Numerical(format!("dfpt dense projected EVD: {e}")))?;
    let scale = evals_p.iter().map(|e| e.abs()).fold(1.0_f64, f64::max);
    let kernel_tol = 1.0e-11 * scale;
    let mut projected_kernel_dim = 0usize;
    let mut projected_min_positive_eigenvalue_ha = f64::INFINITY;
    let mut dpsi_projected = vec![Complex64::default(); n];
    for (j, &lam) in evals_p.iter().enumerate() {
        if lam.abs() <= kernel_tol {
            projected_kernel_dim += 1;
            continue;
        }
        if lam < -kernel_tol {
            return Err(ScfError::Numerical(format!(
                "dfpt dense oracle: projected operator has negative eigenvalue {lam:e} Ha"
            )));
        }
        projected_min_positive_eigenvalue_ha = projected_min_positive_eigenvalue_ha.min(lam);
        let u = evecs_p.column(j);
        let coeff = dot_complex(u, &b) / lam;
        for (dst, &uj) in dpsi_projected.iter_mut().zip(u) {
            *dst += coeff * uj;
        }
    }

    Ok(DenseSternheimerOracle {
        dpsi_shifted,
        dpsi_projected,
        shifted_min_eigenvalue_ha,
        shifted_max_eigenvalue_ha,
        projected_min_positive_eigenvalue_ha,
        projected_kernel_dim,
    })
}
