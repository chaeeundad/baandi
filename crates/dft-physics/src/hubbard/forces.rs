//! DFTU-2 explicit projector derivatives (design 8.1--8.3).
//!
//! These kernels do not release the engine derivative ledger. They differentiate
//! the Hubbard functional at fixed orbitals; stationarity, MPI reduction and
//! the complete total-force ledger remain caller obligations.
use super::{HubbardError, Occupations, ProjectorKind, SINGULAR_TOLERANCE, invalid, numerical};
use dft_numerics::linalg::{ComplexMatrix, MatrixOp, gemm, hermitian_eigh};
use num_complex::Complex64 as C;

fn finite(a: &ComplexMatrix) -> Result<(), HubbardError> {
    a.validate_finite().map_err(numerical)
}

/// Explicit displacement derivative of full AO columns. `column_atoms` includes
/// every AO, including atoms without a Hubbard U (needed by the full Loewdin set).
pub fn atomic_displacement(
    ao: &ComplexMatrix,
    momenta: &[[f64; 3]],
    column_atoms: &[usize],
    atom: usize,
    axis: usize,
) -> Result<ComplexMatrix, HubbardError> {
    if axis >= 3
        || momenta.len() != ao.rows()
        || column_atoms.len() != ao.cols()
        || momenta.iter().flatten().any(|x| !x.is_finite())
    {
        return Err(invalid("AO displacement dimensions or momenta"));
    }
    finite(ao)?;
    let mut out = ComplexMatrix::zeros(ao.rows(), ao.cols()).map_err(numerical)?;
    for (j, &owner) in column_atoms.iter().enumerate() {
        if owner == atom {
            for (i, q) in momenta.iter().enumerate() {
                out[(i, j)] = C::new(0., -q[axis]) * ao[(i, j)];
            }
        }
    }
    finite(&out)?;
    Ok(out)
}

/// Frechet derivative of the positive inverse square root. Uses the full AO
/// overlap, not the Hubbard subset. The divided difference is well-defined at
/// repeated positive eigenvalues; no eigenvector derivatives or eigenvalue clips.
/// Returns `(O^-1/2, d(O^-1/2))` for Hermitian `O` and `dO`.
pub fn inverse_sqrt_derivative(
    overlap: &ComplexMatrix,
    derivative: &ComplexMatrix,
    k: usize,
) -> Result<(ComplexMatrix, ComplexMatrix), HubbardError> {
    let n = overlap.rows();
    if n == 0 || overlap.cols() != n || derivative.rows() != n || derivative.cols() != n {
        return Err(invalid("Loewdin derivative matrix dimensions"));
    }
    for a in [overlap, derivative] {
        finite(a)?;
        for j in 0..n {
            for i in 0..n {
                if (a[(i, j)] - a[(j, i)].conj()).norm() > 1e-12 * (1. + a[(i, j)].norm()) {
                    return Err(invalid("Loewdin derivative requires Hermitian matrices"));
                }
            }
        }
    }
    let (lambda, w) = hermitian_eigh(overlap).map_err(numerical)?;
    let min = lambda[0];
    if !min.is_finite() || min <= SINGULAR_TOLERANCE {
        return Err(HubbardError::Singular {
            k,
            min_eigenvalue: min,
        });
    }
    let t = gemm(&w, MatrixOp::Adjoint, derivative, MatrixOp::Identity).map_err(numerical)?;
    let mut dx = gemm(&t, MatrixOp::Identity, &w, MatrixOp::Identity).map_err(numerical)?;
    let mut x = ComplexMatrix::zeros(n, n).map_err(numerical)?;
    for j in 0..n {
        let sj = lambda[j].sqrt();
        x[(j, j)] = C::new(1. / sj, 0.);
        for i in 0..n {
            let si = lambda[i].sqrt();
            dx[(i, j)] /= -si * sj * (si + sj);
        }
    }
    let transform = |a: &ComplexMatrix| -> Result<ComplexMatrix, HubbardError> {
        let t = gemm(&w, MatrixOp::Identity, a, MatrixOp::Identity).map_err(numerical)?;
        let r = gemm(&t, MatrixOp::Identity, &w, MatrixOp::Adjoint).map_err(numerical)?;
        finite(&r)?;
        Ok(r)
    };
    Ok((transform(&x)?, transform(&dx)?))
}

/// Differentiate selected Hubbard columns after full-set orthonormalization.
/// `dao` may be a displacement or strain derivative of the *raw* AO matrix.
pub fn projector_derivative(
    ao: &ComplexMatrix,
    dao: &ComplexMatrix,
    selected: &[usize],
    kind: ProjectorKind,
    k: usize,
) -> Result<ComplexMatrix, HubbardError> {
    if ao.rows() != dao.rows()
        || ao.cols() != dao.cols()
        || selected.iter().any(|&j| j >= ao.cols())
    {
        return Err(invalid("Hubbard projector derivative dimensions"));
    }
    finite(ao)?;
    finite(dao)?;
    let full;
    let d = match kind {
        ProjectorKind::Atomic => dao,
        ProjectorKind::OrthoAtomic => {
            let o = gemm(ao, MatrixOp::Adjoint, ao, MatrixOp::Identity).map_err(numerical)?;
            let a = gemm(ao, MatrixOp::Adjoint, dao, MatrixOp::Identity).map_err(numerical)?;
            let mut doverlap = ComplexMatrix::zeros(ao.cols(), ao.cols()).map_err(numerical)?;
            for j in 0..ao.cols() {
                for i in 0..ao.cols() {
                    doverlap[(i, j)] = a[(i, j)] + a[(j, i)].conj();
                }
            }
            let (x, dx) = inverse_sqrt_derivative(&o, &doverlap, k)?;
            let mut first =
                gemm(dao, MatrixOp::Identity, &x, MatrixOp::Identity).map_err(numerical)?;
            let second =
                gemm(ao, MatrixOp::Identity, &dx, MatrixOp::Identity).map_err(numerical)?;
            for j in 0..ao.cols() {
                for i in 0..ao.rows() {
                    first[(i, j)] += second[(i, j)];
                }
            }
            full = first;
            &full
        }
    };
    let mut out = ComplexMatrix::zeros(ao.rows(), selected.len()).map_err(numerical)?;
    for (j, &c) in selected.iter().enumerate() {
        out.column_mut(j).copy_from_slice(d.column(c));
    }
    finite(&out)?;
    Ok(out)
}

/// `dE_U/dlambda` of one spin/k contribution, summing bands then sites/m.
/// `weights` includes normalized k weight and per-spin band occupation, but
/// excludes spin multiplicity (applied here exactly once). Force is its negative.
/// Potentials must be Hermitian and derived from the aggregate occupations.
pub fn energy_derivative(
    projections: &ComplexMatrix,
    derivatives: &ComplexMatrix,
    potential: &Occupations,
    spin: usize,
    weights: &[f64],
) -> Result<f64, HubbardError> {
    if spin >= potential.spins()
        || projections.rows() != potential.columns()
        || derivatives.rows() != projections.rows()
        || derivatives.cols() != projections.cols()
        || weights.len() != projections.cols()
        || weights.iter().any(|w| !w.is_finite() || *w < 0.)
    {
        return Err(invalid(
            "Hubbard derivative contraction dimensions or weights",
        ));
    }
    finite(projections)?;
    finite(derivatives)?;
    for site in 0..potential.sites() {
        let n = potential.dim(site);
        let v = potential.block(spin, site);
        for i in 0..n {
            for j in 0..n {
                if !v[i * n + j].re.is_finite()
                    || !v[i * n + j].im.is_finite()
                    || (v[i * n + j] - v[j * n + i].conj()).norm()
                        > 1e-12 * (1. + v[i * n + j].norm())
                {
                    return Err(invalid(
                        "Hubbard derivative potential must be finite and Hermitian",
                    ));
                }
            }
        }
    }
    let mut sum = 0.;
    for (band, &weight) in weights.iter().enumerate() {
        let mut offset = 0;
        for site in 0..potential.sites() {
            let n = potential.dim(site);
            let v = potential.block(spin, site);
            for i in 0..n {
                for j in 0..n {
                    sum += 2.
                        * potential.multiplicity()
                        * weight
                        * (derivatives[(offset + i, band)].conj()
                            * v[i * n + j]
                            * projections[(offset + j, band)])
                            .re;
                }
            }
            offset += n;
        }
    }
    if !sum.is_finite() {
        return Err(numerical("nonfinite Hubbard derivative"));
    }
    Ok(sum)
}
