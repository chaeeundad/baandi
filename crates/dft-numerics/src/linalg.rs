//! Dense backend boundary; all matrices are column-major and backend independent.
#[cfg(not(feature = "mkl"))]
use faer::{Accum, linalg::matmul::matmul};
use faer::{Mat, Par};
use num_complex::Complex64;
use std::ops::{Index, IndexMut};
use thiserror::Error;

/// Relative entrywise Hermiticity tolerance, with an absolute floor of one.
pub const HERMITIAN_TOLERANCE: f64 = 1e-12;
/// A column is dropped if its remaining norm is <= this times its original norm.
pub const DEPENDENCE_TOLERANCE: f64 = 1e-12;

/// Scaled real generalized eigensolve, without forming a triangular inverse.
/// S = D L L^t D; all library factor/solve calls are sequential. The caller
/// supplies its conditioning guard; rejected metrics leave its fallback intact.
pub struct RealGeneralizedFactor {
    lower: crate::RealMatrix,
    scale: Vec<f64>,
}

impl RealGeneralizedFactor {
    fn check(a: &crate::RealMatrix) -> Result<(), LinalgError> {
        if a.rows() != a.cols() {
            return Err(LinalgError::NotSquare);
        }
        if a.as_slice().iter().any(|v| !v.is_finite()) {
            return Err(LinalgError::NonFinite);
        }
        let scale = a.as_slice().iter().fold(1_f64, |s, v| s.max(v.abs()));
        let mut defect: f64 = 0.;
        for j in 0..a.cols() {
            for i in 0..j {
                defect = defect.max((a[(i, j)] - a[(j, i)]).abs());
            }
        }
        let allowed = HERMITIAN_TOLERANCE * scale;
        if defect > allowed {
            return Err(LinalgError::NotHermitian { defect, allowed });
        }
        Ok(())
    }

    pub fn new(s: &crate::RealMatrix, pivot_guard: f64) -> Result<Option<Self>, LinalgError> {
        use faer::linalg::cholesky::llt::factor;
        Self::check(s)?;
        if !pivot_guard.is_finite() || pivot_guard <= 0. {
            return Err(LinalgError::Dimension);
        }
        let n = s.rows();
        let scale: Vec<_> = (0..n).map(|i| s[(i, i)].sqrt()).collect();
        if scale.iter().any(|v| !v.is_finite() || *v == 0.) {
            return Ok(None);
        }
        let mut lower = s.clone();
        for j in 0..n {
            for i in 0..n {
                lower[(i, j)] /= scale[i] * scale[j];
            }
        }
        let mut buffer = faer::dyn_stack::MemBuffer::new(factor::cholesky_in_place_scratch::<f64>(
            n,
            Par::Seq,
            Default::default(),
        ));
        if factor::cholesky_in_place(
            lower.as_mut(),
            Default::default(),
            Par::Seq,
            faer::dyn_stack::MemStack::new(&mut buffer),
            Default::default(),
        )
        .is_err()
            || (0..n).any(|i| !lower[(i, i)].is_finite() || lower[(i, i)] <= pivot_guard)
        {
            return Ok(None);
        }
        Ok(Some(Self { lower, scale }))
    }

    /// L^-1 D^-1 A D^-1 L^-t using two library triangular solves.
    fn whiten(&self, a: &crate::RealMatrix) -> Result<crate::RealMatrix, LinalgError> {
        use faer::linalg::triangular_solve::solve_lower_triangular_in_place;
        let n = self.scale.len();
        if a.rows() != n || a.cols() != n {
            return Err(LinalgError::Dimension);
        }
        let mut reduced = a.clone();
        for j in 0..n {
            for i in 0..n {
                reduced[(i, j)] /= self.scale[i] * self.scale[j];
            }
        }
        solve_lower_triangular_in_place(self.lower.as_ref(), reduced.as_mut(), Par::Seq);
        solve_lower_triangular_in_place(
            self.lower.as_ref(),
            reduced.as_mut().transpose_mut(),
            Par::Seq,
        );
        if reduced.as_slice().iter().any(|v| !v.is_finite()) {
            return Err(LinalgError::NonFinite);
        }
        Ok(reduced)
    }

    /// Preserve the start's unit-metric accuracy guard without an inverse.
    pub fn metric_defect(&self, s: &crate::RealMatrix) -> Result<f64, LinalgError> {
        let metric = self.whiten(s)?;
        let mut defect: f64 = 0.;
        for j in 0..metric.cols() {
            for i in 0..metric.rows() {
                defect = defect.max((metric[(i, j)] - f64::from(i == j)).abs());
            }
        }
        Ok(defect)
    }

    /// One existing symmetric EVD (MKL dsyevd when enabled), followed by
    /// L^t Y = U_B and C = D^-1 Y for the requested lowest roots only.
    pub fn solve_lowest(
        &self,
        a: &crate::RealMatrix,
        bands: usize,
    ) -> Result<(Vec<f64>, crate::RealMatrix), LinalgError> {
        use faer::linalg::triangular_solve::solve_upper_triangular_in_place;
        Self::check(a)?;
        let n = self.scale.len();
        if bands > n {
            return Err(LinalgError::Dimension);
        }
        let mut reduced = self.whiten(a)?;
        for j in 0..n {
            for i in 0..j {
                let v = 0.5 * (reduced[(i, j)] + reduced[(j, i)]);
                reduced[(i, j)] = v;
                reduced[(j, i)] = v;
            }
        }
        let (mut values, vectors) = crate::symmetric_eigh(&reduced)?;
        let mut c = crate::RealMatrix::new(n, bands, vectors.as_slice()[..n * bands].to_vec())?;
        solve_upper_triangular_in_place(self.lower.as_ref().transpose(), c.as_mut(), Par::Seq);
        for j in 0..bands {
            for i in 0..n {
                c[(i, j)] /= self.scale[i];
            }
        }
        if c.as_slice().iter().any(|v| !v.is_finite()) {
            return Err(LinalgError::NonFinite);
        }
        values.truncate(bands);
        Ok((values, c))
    }
}

/// Caller-owned Hermitian factor/EVD storage for complex reference Davidson.
/// S = L L^H; squared pivots / original diagonals use the real rank criterion.
/// Library calls are sequential. Numerical storage is reserved for every active
/// size at construction; backend-internal packing is outside this guarantee.
pub struct ComplexOverlapFactor {
    capacity: usize,
    order: usize,
    lower: Mat<Complex64>,
    work: Mat<Complex64>,
    adjoint_work: Mat<Complex64>,
    reduced: ComplexMatrix,
    vectors: ComplexMatrix,
    diagonal: Vec<Complex64>,
    buffer: faer::dyn_stack::MemBuffer,
}
impl ComplexOverlapFactor {
    fn check(a: &ComplexMatrix) -> Result<(), LinalgError> {
        if a.rows() != a.cols() {
            return Err(LinalgError::NotSquare);
        }
        a.validate_finite()?;
        let scale = a.as_slice().iter().map(|v| v.norm()).fold(1_f64, f64::max);
        let allowed = HERMITIAN_TOLERANCE * scale;
        let mut defect = 0_f64;
        for j in 0..a.cols() {
            for i in 0..=j {
                defect = defect.max((a[(i, j)] - a[(j, i)].conj()).norm());
            }
        }
        if !scale.is_finite() || !defect.is_finite() {
            return Err(LinalgError::NonFinite);
        }
        if defect > allowed {
            return Err(LinalgError::NotHermitian { defect, allowed });
        }
        Ok(())
    }
    pub fn with_capacity(capacity: usize) -> Result<Self, LinalgError> {
        let reduced = ComplexMatrix::zeros(capacity, capacity)?;
        let mut requirements = Vec::new();
        for n in 1..=capacity {
            requirements.push(
                faer::linalg::cholesky::llt::factor::cholesky_in_place_scratch::<Complex64>(
                    n,
                    Par::Seq,
                    Default::default(),
                ),
            );
            requirements.push(faer::linalg::evd::self_adjoint_evd_scratch::<Complex64>(
                n,
                faer::linalg::evd::ComputeEigenvectors::Yes,
                Par::Seq,
                Default::default(),
            ));
        }
        Ok(Self {
            capacity,
            order: 0,
            lower: Mat::zeros(capacity, capacity),
            work: Mat::zeros(capacity, capacity),
            adjoint_work: Mat::zeros(capacity, capacity),
            vectors: reduced.clone(),
            reduced,
            diagonal: vec![Complex64::default(); capacity],
            buffer: faer::dyn_stack::MemBuffer::new(faer::dyn_stack::StackReq::any_of(
                &requirements,
            )),
        })
    }
    pub fn new(s: &ComplexMatrix, pivot_ratio_min: f64) -> Result<Option<Self>, LinalgError> {
        let mut f = Self::with_capacity(s.rows())?;
        Ok(if f.factor(s, pivot_ratio_min)? {
            Some(f)
        } else {
            None
        })
    }
    /// Invalidates the old factor even on rejection; use a separate trial
    /// workspace when a rejected border must preserve the old basis factor.
    pub fn factor(&mut self, s: &ComplexMatrix, pivot_ratio_min: f64) -> Result<bool, LinalgError> {
        use faer::linalg::cholesky::llt::factor;
        self.order = 0;
        Self::check(s)?;
        let n = s.rows();
        if n > self.capacity || !pivot_ratio_min.is_finite() || pivot_ratio_min <= 0. {
            return Err(LinalgError::Dimension);
        }
        if (0..n).any(|i| s[(i, i)].re <= 0.) {
            return Ok(false);
        }
        for j in 0..n {
            for i in 0..n {
                self.lower[(i, j)] = s[(i, j)];
            }
        }
        if n > 0
            && (factor::cholesky_in_place(
                self.lower.as_mut().submatrix_mut(0, 0, n, n),
                Default::default(),
                Par::Seq,
                faer::dyn_stack::MemStack::new(&mut self.buffer),
                Default::default(),
            )
            .is_err()
                || (0..n).any(|i| {
                    let ratio = self.lower[(i, i)].norm_sqr() / s[(i, i)].re;
                    !ratio.is_finite() || ratio < pivot_ratio_min
                }))
        {
            return Ok(false);
        }
        self.order = n;
        Ok(true)
    }
    /// Bordered Cholesky (GK10B): extend a valid factor of the leading
    /// `self.order()` block of `s` to all of `s`. The caller guarantees that
    /// the leading block of `s` is the matrix the current factor was built
    /// from. L21 = (L11^-1 S12)^H, L22 = chol(S22 - L21 L21^H); the new
    /// pivots pass the same ratio test as [`Self::factor`]. On rejection the
    /// factor stays valid for the leading block (only rows at and beyond the
    /// old order were written) and `Ok(false)` is returned.
    pub fn extend(&mut self, s: &ComplexMatrix, pivot_ratio_min: f64) -> Result<bool, LinalgError> {
        use faer::linalg::{
            cholesky::llt::factor, triangular_solve::solve_lower_triangular_in_place,
        };
        let from = self.order;
        Self::check(s)?;
        let n = s.rows();
        if n > self.capacity || n < from || !pivot_ratio_min.is_finite() || pivot_ratio_min <= 0. {
            return Err(LinalgError::Dimension);
        }
        let k = n - from;
        if k == 0 {
            return Ok(true);
        }
        if (from..n).any(|i| s[(i, i)].re <= 0.) {
            return Ok(false);
        }
        // Y = L11^-1 S12 in the work matrix (from x k), then L21 = Y^H.
        for j in 0..k {
            for i in 0..from {
                self.work[(i, j)] = s[(i, from + j)];
            }
        }
        if from > 0 {
            solve_lower_triangular_in_place(
                self.lower.as_ref().submatrix(0, 0, from, from),
                self.work.as_mut().submatrix_mut(0, 0, from, k),
                Par::Seq,
            );
        }
        for j in 0..from {
            for i in 0..k {
                self.lower[(from + i, j)] = self.work[(j, i)].conj();
            }
        }
        // S22 - L21 L21^H (lower triangle is what the factorization reads).
        for j in 0..k {
            for i in 0..k {
                let mut z = s[(from + i, from + j)];
                for p in 0..from {
                    z -= self.work[(p, i)].conj() * self.work[(p, j)];
                }
                self.lower[(from + i, from + j)] = z;
            }
        }
        let ok = factor::cholesky_in_place(
            self.lower.as_mut().submatrix_mut(from, from, k, k),
            Default::default(),
            Par::Seq,
            faer::dyn_stack::MemStack::new(&mut self.buffer),
            Default::default(),
        )
        .is_ok()
            && (from..n).all(|i| {
                let ratio = self.lower[(i, i)].norm_sqr() / s[(i, i)].re;
                ratio.is_finite() && ratio >= pivot_ratio_min
            })
            && (from..n).all(|i| {
                (0..=i).all(|j| {
                    let z = self.lower[(i, j)];
                    z.re.is_finite() && z.im.is_finite()
                })
            });
        if ok {
            self.order = n;
        }
        Ok(ok)
    }
    pub fn order(&self) -> usize {
        self.order
    }
    /// T = L^-H, so T^H S T = I, for exceptional rank repair only.
    pub fn basis_transform_into(&self, out: &mut ComplexMatrix) -> Result<(), LinalgError> {
        use faer::linalg::triangular_solve::solve_upper_triangular_in_place;
        let n = self.order;
        out.reshape_within_capacity(n, n)?;
        for j in 0..n {
            for i in 0..n {
                out[(i, j)] = Complex64::new(f64::from(i == j), 0.);
            }
        }
        solve_upper_triangular_in_place(
            self.lower.as_ref().submatrix(0, 0, n, n).adjoint(),
            faer::MatMut::from_column_major_slice_mut(out.as_mut_slice(), n, n),
            Par::Seq,
        );
        out.validate_finite()
    }
    pub fn basis_transform(&self) -> Result<ComplexMatrix, LinalgError> {
        let mut out = ComplexMatrix::zeros(self.order, self.order)?;
        self.basis_transform_into(&mut out)?;
        Ok(out)
    }
    pub fn solve_lowest_into(
        &mut self,
        a: &ComplexMatrix,
        values: &mut [f64],
        c: &mut ComplexMatrix,
    ) -> Result<(), LinalgError> {
        use faer::linalg::triangular_solve::{
            solve_lower_triangular_in_place, solve_upper_triangular_in_place,
        };
        Self::check(a)?;
        let n = self.order;
        let bands = values.len();
        if a.rows() != n || bands > n {
            return Err(LinalgError::Dimension);
        }
        c.reshape_within_capacity(n, bands)?;
        if n == 0 {
            return Ok(());
        }
        let lower = self.lower.as_ref().submatrix(0, 0, n, n);
        for j in 0..n {
            for i in 0..n {
                self.work[(i, j)] = a[(i, j)];
            }
        }
        solve_lower_triangular_in_place(
            lower,
            self.work.as_mut().submatrix_mut(0, 0, n, n),
            Par::Seq,
        );
        for j in 0..n {
            for i in 0..n {
                self.adjoint_work[(i, j)] = self.work[(j, i)].conj();
            }
        }
        solve_lower_triangular_in_place(
            lower,
            self.adjoint_work.as_mut().submatrix_mut(0, 0, n, n),
            Par::Seq,
        );
        self.reduced.reshape_within_capacity(n, n)?;
        self.vectors.reshape_within_capacity(n, n)?;
        for j in 0..n {
            for i in 0..n {
                self.reduced[(i, j)] =
                    (self.adjoint_work[(j, i)].conj() + self.adjoint_work[(i, j)]) * 0.5;
            }
        }
        self.reduced.validate_finite()?;
        faer::linalg::evd::self_adjoint_evd(
            faer::MatRef::from_column_major_slice(self.reduced.as_slice(), n, n),
            faer::diag::DiagMut::from_slice_mut(&mut self.diagonal[..n]),
            Some(faer::MatMut::from_column_major_slice_mut(
                self.vectors.as_mut_slice(),
                n,
                n,
            )),
            Par::Seq,
            faer::dyn_stack::MemStack::new(&mut self.buffer),
            Default::default(),
        )
        .map_err(|_| LinalgError::Decomposition)?;
        for (j, value) in values.iter_mut().enumerate() {
            *value = self.diagonal[j].re;
            c.column_mut(j).copy_from_slice(self.vectors.column(j));
        }
        solve_upper_triangular_in_place(
            lower.adjoint(),
            faer::MatMut::from_column_major_slice_mut(c.as_mut_slice(), n, bands),
            Par::Seq,
        );
        if values.iter().any(|v| !v.is_finite()) {
            return Err(LinalgError::NonFinite);
        }
        c.validate_finite()
    }
    pub fn solve_lowest(
        &mut self,
        a: &ComplexMatrix,
        bands: usize,
    ) -> Result<(Vec<f64>, ComplexMatrix), LinalgError> {
        let mut values = vec![0.; bands];
        let mut c = ComplexMatrix::zeros(self.order, bands)?;
        self.solve_lowest_into(a, &mut values, &mut c)?;
        Ok((values, c))
    }
}

#[derive(Debug, Clone, PartialEq, Error)]
pub enum LinalgError {
    #[error("incompatible matrix dimensions or storage length")]
    Dimension,
    #[error("matrix must be square")]
    NotSquare,
    #[error("matrix contains a non-finite value or arithmetic overflowed")]
    NonFinite,
    #[error("matrix is not Hermitian: defect {defect:e}, allowed {allowed:e}")]
    NotHermitian { defect: f64, allowed: f64 },
    #[error("backend eigendecomposition failed")]
    Decomposition,
}

/// Entry (i,j) is at i + j*rows. Dimensions and storage length cannot diverge.
#[derive(Debug, Clone, PartialEq)]
pub struct ComplexMatrix {
    rows: usize,
    cols: usize,
    data: Vec<Complex64>,
}
impl ComplexMatrix {
    pub fn new(rows: usize, cols: usize, data: Vec<Complex64>) -> Result<Self, LinalgError> {
        if rows.checked_mul(cols) != Some(data.len())
            || data.len() > isize::MAX as usize / size_of::<Complex64>()
        {
            return Err(LinalgError::Dimension);
        }
        Ok(Self { rows, cols, data })
    }
    pub fn zeros(rows: usize, cols: usize) -> Result<Self, LinalgError> {
        let len = rows
            .checked_mul(cols)
            .filter(|&n| n <= isize::MAX as usize / size_of::<Complex64>())
            .ok_or(LinalgError::Dimension)?;
        Self::new(rows, cols, vec![Complex64::new(0.0, 0.0); len])
    }
    /// Reserve a fixed column capacity during workspace construction. Live
    /// columns remain contiguous with leading dimension `rows`; spare columns
    /// are not visible to validation or backend matrix views.
    pub fn reserve_columns(&mut self, capacity: usize) -> Result<(), LinalgError> {
        let len = self
            .rows
            .checked_mul(capacity)
            .filter(|&n| n <= isize::MAX as usize / size_of::<Complex64>())
            .ok_or(LinalgError::Dimension)?;
        if capacity < self.cols {
            return Err(LinalgError::Dimension);
        }
        self.data.reserve_exact(len.saturating_sub(self.data.len()));
        Ok(())
    }

    /// Change the live prefix without allocation. New columns are zeroed;
    /// shrinking never copies retained columns or releases their capacity.
    pub fn resize_columns(&mut self, cols: usize) -> Result<(), LinalgError> {
        let len = self.rows.checked_mul(cols).ok_or(LinalgError::Dimension)?;
        if len > self.data.capacity() {
            return Err(LinalgError::Dimension);
        }
        self.data.resize(len, Complex64::default());
        self.cols = cols;
        Ok(())
    }

    /// Change contiguous shape within reserved capacity, without allocation.
    /// Contents are not preserved as a matrix when the leading dimension changes.
    pub fn reshape_within_capacity(&mut self, rows: usize, cols: usize) -> Result<(), LinalgError> {
        let len = rows.checked_mul(cols).ok_or(LinalgError::Dimension)?;
        if len > self.data.capacity() {
            return Err(LinalgError::Dimension);
        }
        self.data.resize(len, Complex64::default());
        self.rows = rows;
        self.cols = cols;
        Ok(())
    }

    /// Append only the new column range into reserved subspace storage.
    pub fn append_columns(&mut self, extra: &Self) -> Result<(), LinalgError> {
        if self.rows != extra.rows {
            return Err(LinalgError::Dimension);
        }
        let cols = self
            .cols
            .checked_add(extra.cols)
            .ok_or(LinalgError::Dimension)?;
        let len = self.rows.checked_mul(cols).ok_or(LinalgError::Dimension)?;
        if len > self.data.capacity() {
            return Err(LinalgError::Dimension);
        }
        crate::pool::analysis::copied(extra.data.len() * size_of::<Complex64>());
        self.data.extend_from_slice(&extra.data);
        self.cols = cols;
        Ok(())
    }

    /// Replace a live prefix while retaining the workspace allocation.
    pub fn replace_columns(&mut self, source: &Self) -> Result<(), LinalgError> {
        if self.rows != source.rows || source.data.len() > self.data.capacity() {
            return Err(LinalgError::Dimension);
        }
        crate::pool::analysis::copied(source.data.len() * size_of::<Complex64>());
        self.data.clear();
        self.data.extend_from_slice(&source.data);
        self.cols = source.cols;
        Ok(())
    }

    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn cols(&self) -> usize {
        self.cols
    }
    pub fn as_slice(&self) -> &[Complex64] {
        &self.data
    }
    /// Mutable column-major storage; dimensions and allocation remain unchanged.
    pub fn as_mut_slice(&mut self) -> &mut [Complex64] {
        &mut self.data
    }
    pub fn column(&self, j: usize) -> &[Complex64] {
        assert!(j < self.cols);
        &self.data[j * self.rows..(j + 1) * self.rows]
    }
    pub fn column_mut(&mut self, j: usize) -> &mut [Complex64] {
        assert!(j < self.cols);
        &mut self.data[j * self.rows..(j + 1) * self.rows]
    }
    pub fn validate_finite(&self) -> Result<(), LinalgError> {
        // Reduce without an early-exit branch per element, permitting SIMD.
        // Preserve rejection of either nonfinite component, including NaNs.
        let finite = self.data.iter().fold(true, |finite, z| {
            finite & z.re.is_finite() & z.im.is_finite()
        });
        if finite {
            Ok(())
        } else {
            Err(LinalgError::NonFinite)
        }
    }
}
impl Index<(usize, usize)> for ComplexMatrix {
    type Output = Complex64;
    fn index(&self, (i, j): (usize, usize)) -> &Self::Output {
        assert!(i < self.rows && j < self.cols);
        &self.data[i + j * self.rows]
    }
}
impl IndexMut<(usize, usize)> for ComplexMatrix {
    fn index_mut(&mut self, (i, j): (usize, usize)) -> &mut Self::Output {
        assert!(i < self.rows && j < self.cols);
        &mut self.data[i + j * self.rows]
    }
}
fn backend(a: &ComplexMatrix) -> Mat<Complex64> {
    crate::pool::analysis::copied(a.data.len() * size_of::<Complex64>());
    Mat::from_fn(a.rows, a.cols, |i, j| a[(i, j)])
}
fn owned(a: faer::MatRef<'_, Complex64>) -> Result<ComplexMatrix, LinalgError> {
    crate::pool::analysis::copied(a.nrows() * a.ncols() * size_of::<Complex64>());
    let mut result = ComplexMatrix::zeros(a.nrows(), a.ncols())?;
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            result[(i, j)] = a[(i, j)];
        }
    }
    result.validate_finite()?;
    Ok(result)
}

/// Cholesky factorization `A = L L^T` of a real symmetric positive-definite
/// matrix. Sequential faer calls. Used to solve SPD linear systems `A X = B`
/// without forming `A^-1` explicitly (e.g., Boltzmann transport `L_0 X = L_1`).
#[derive(Debug, Clone)]
pub struct RealCholesky {
    lower: Mat<f64>,
}

/// `Ok(None)` when `a` is not numerically positive definite (a pivot fails
/// or is not positive); `Err` for non-square, non-finite or non-symmetric input.
pub fn real_cholesky(a: &crate::RealMatrix) -> Result<Option<RealCholesky>, LinalgError> {
    use faer::linalg::cholesky::llt::factor;
    if a.rows() != a.cols() {
        return Err(LinalgError::NotSquare);
    }
    if a.as_slice().iter().any(|v| !v.is_finite()) {
        return Err(LinalgError::NonFinite);
    }
    let n = a.rows();
    let scale = a.as_slice().iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
    let tol = 1e-10 * scale;
    let mut lower = Mat::<f64>::zeros(n, n);
    for j in 0..n {
        if a[(j, j)] <= 0.0 {
            return Ok(None);
        }
        lower[(j, j)] = a[(j, j)];
        for i in 0..j {
            let lo = a[(j, i)];
            let hi = a[(i, j)];
            let defect = (lo - hi).abs();
            if defect > tol {
                return Err(LinalgError::NotHermitian {
                    defect,
                    allowed: tol,
                });
            }
            let avg = 0.5 * (lo + hi);
            lower[(j, i)] = avg;
            lower[(i, j)] = avg;
        }
    }
    let scratch = factor::cholesky_in_place_scratch::<f64>(n, Par::Seq, Default::default());
    let mut buffer = faer::dyn_stack::MemBuffer::new(scratch);
    if n > 0
        && factor::cholesky_in_place(
            lower.as_mut(),
            Default::default(),
            Par::Seq,
            faer::dyn_stack::MemStack::new(&mut buffer),
            Default::default(),
        )
        .is_err()
    {
        return Ok(None);
    }
    if (0..n).any(|i| {
        let d = lower[(i, i)];
        !(d.is_finite() && d > 0.0)
    }) {
        return Ok(None);
    }
    Ok(Some(RealCholesky { lower }))
}

impl RealCholesky {
    pub fn order(&self) -> usize {
        self.lower.nrows()
    }
    /// Smallest squared pivot `min_i L_ii^2`.
    pub fn min_pivot(&self) -> f64 {
        (0..self.order())
            .map(|i| self.lower[(i, i)].powi(2))
            .fold(f64::INFINITY, f64::min)
    }
    /// Overwrite `b` (rows = order) with the solution `X` of `A X = B`.
    pub fn solve_in_place(&self, b: &mut crate::RealMatrix) -> Result<(), LinalgError> {
        use faer::linalg::triangular_solve::{
            solve_lower_triangular_in_place, solve_upper_triangular_in_place,
        };
        let n = self.order();
        if b.rows() != n {
            return Err(LinalgError::Dimension);
        }
        if b.as_slice().iter().any(|v| !v.is_finite()) {
            return Err(LinalgError::NonFinite);
        }
        if n == 0 || b.cols() == 0 {
            return Ok(());
        }
        let cols = b.cols();
        let mut view = faer::MatMut::from_column_major_slice_mut(b.as_mut_slice(), n, cols);
        solve_lower_triangular_in_place(self.lower.as_ref(), view.as_mut(), Par::Seq);
        solve_upper_triangular_in_place(self.lower.as_ref().transpose(), view, Par::Seq);
        if b.as_slice().iter().any(|v| !v.is_finite()) {
            return Err(LinalgError::NonFinite);
        }
        Ok(())
    }
}

/// Cholesky factor `A = L L^H` of a Hermitian positive definite matrix
/// (R3 ACFDT log det and Schur complements). Sequential faer calls.
#[derive(Debug, Clone)]
pub struct HermitianCholesky {
    lower: Mat<Complex64>,
}
/// `Ok(None)` when `a` is not numerically positive definite (a pivot fails
/// or is not positive); `Err` for non-square, non-finite or non-Hermitian
/// input (same entrywise tolerance as [`hermitian_eigh`]).
pub fn hermitian_cholesky(a: &ComplexMatrix) -> Result<Option<HermitianCholesky>, LinalgError> {
    use faer::linalg::cholesky::llt::factor;
    ComplexOverlapFactor::check(a)?;
    let n = a.rows;
    if (0..n).any(|i| a[(i, i)].re <= 0.) {
        return Ok(None);
    }
    let mut lower = backend(a);
    let scratch = factor::cholesky_in_place_scratch::<Complex64>(n, Par::Seq, Default::default());
    let mut buffer = faer::dyn_stack::MemBuffer::new(scratch);
    if n > 0
        && factor::cholesky_in_place(
            lower.as_mut(),
            Default::default(),
            Par::Seq,
            faer::dyn_stack::MemStack::new(&mut buffer),
            Default::default(),
        )
        .is_err()
    {
        return Ok(None);
    }
    if (0..n).any(|i| {
        let d = lower[(i, i)];
        !(d.re.is_finite() && d.re > 0.)
    }) {
        return Ok(None);
    }
    Ok(Some(HermitianCholesky { lower }))
}
impl HermitianCholesky {
    pub fn order(&self) -> usize {
        self.lower.nrows()
    }
    /// `ln det A = 2 sum_i ln L_ii`.
    pub fn log_det(&self) -> f64 {
        2. * (0..self.order())
            .map(|i| self.lower[(i, i)].re.ln())
            .sum::<f64>()
    }
    /// Smallest squared pivot `min_i L_ii^2`.
    pub fn min_pivot(&self) -> f64 {
        (0..self.order())
            .map(|i| self.lower[(i, i)].re.powi(2))
            .fold(f64::INFINITY, f64::min)
    }
    /// Overwrite `b` (rows = order) with `A^-1 b`.
    pub fn solve_in_place(&self, b: &mut ComplexMatrix) -> Result<(), LinalgError> {
        use faer::linalg::triangular_solve::{
            solve_lower_triangular_in_place, solve_upper_triangular_in_place,
        };
        let n = self.order();
        if b.rows != n {
            return Err(LinalgError::Dimension);
        }
        if n == 0 || b.cols == 0 {
            return Ok(());
        }
        let cols = b.cols;
        let mut view = faer::MatMut::from_column_major_slice_mut(b.as_mut_slice(), n, cols);
        solve_lower_triangular_in_place(self.lower.as_ref(), view.as_mut(), Par::Seq);
        solve_upper_triangular_in_place(self.lower.as_ref().adjoint(), view, Par::Seq);
        b.validate_finite()
    }
}

/// Eigenvalues ascending, eigenvectors in corresponding columns. Empty square matrices are allowed.
pub fn hermitian_eigh(a: &ComplexMatrix) -> Result<(Vec<f64>, ComplexMatrix), LinalgError> {
    if a.rows != a.cols {
        return Err(LinalgError::NotSquare);
    }
    a.validate_finite()?;
    let scale = a.data.iter().map(|z| z.norm()).fold(1.0, f64::max);
    let allowed = HERMITIAN_TOLERANCE * scale;
    let mut defect: f64 = 0.0;
    for j in 0..a.cols {
        for i in 0..=j {
            defect = defect.max((a[(i, j)] - a[(j, i)].conj()).norm());
        }
    }
    if !scale.is_finite() || !defect.is_finite() {
        return Err(LinalgError::NonFinite);
    }
    if defect > allowed {
        return Err(LinalgError::NotHermitian { defect, allowed });
    }
    if a.rows == 0 {
        return Ok((vec![], a.clone()));
    }
    let a = backend(a);
    // Explicit sequential execution avoids process-global faer configuration.
    let mut vectors = Mat::zeros(a.nrows(), a.nrows());
    let mut diagonal = faer::diag::Diag::zeros(a.nrows());
    let scratch = faer::linalg::evd::self_adjoint_evd_scratch::<Complex64>(
        a.nrows(),
        faer::linalg::evd::ComputeEigenvectors::Yes,
        Par::Seq,
        Default::default(),
    );
    let mut buffer = faer::dyn_stack::MemBuffer::new(scratch);
    faer::linalg::evd::self_adjoint_evd(
        a.as_ref(),
        diagonal.as_mut(),
        Some(vectors.as_mut()),
        Par::Seq,
        faer::dyn_stack::MemStack::new(&mut buffer),
        Default::default(),
    )
    .map_err(|_| LinalgError::Decomposition)?;
    let values: Vec<_> = (0..a.nrows()).map(|i| diagonal[i].re).collect();
    if !values.iter().all(|x| x.is_finite()) {
        return Err(LinalgError::NonFinite);
    }
    Ok((values, owned(vectors.as_ref())?))
}

#[derive(Debug, Clone, Copy)]
pub enum MatrixOp {
    Identity,
    Adjoint,
}
/// Returns op(a)*op(b); backend GEMM is explicitly sequential.
#[cfg(not(feature = "mkl"))]
pub fn gemm(
    a: &ComplexMatrix,
    op_a: MatrixOp,
    b: &ComplexMatrix,
    op_b: MatrixOp,
) -> Result<ComplexMatrix, LinalgError> {
    a.validate_finite()?;
    b.validate_finite()?;
    let a = backend(a);
    let b = backend(b);
    let (m, k) = match op_a {
        MatrixOp::Identity => (a.nrows(), a.ncols()),
        MatrixOp::Adjoint => (a.ncols(), a.nrows()),
    };
    let (l, n) = match op_b {
        MatrixOp::Identity => (b.nrows(), b.ncols()),
        MatrixOp::Adjoint => (b.ncols(), b.nrows()),
    };
    if k != l {
        return Err(LinalgError::Dimension);
    }
    let mut c = Mat::zeros(m, n);
    let one = Complex64::new(1.0, 0.0);
    match (op_a, op_b) {
        (MatrixOp::Identity, MatrixOp::Identity) => {
            matmul(&mut c, Accum::Replace, &a, &b, one, Par::Seq)
        }
        (MatrixOp::Adjoint, MatrixOp::Identity) => {
            matmul(&mut c, Accum::Replace, a.adjoint(), &b, one, Par::Seq)
        }
        (MatrixOp::Identity, MatrixOp::Adjoint) => {
            matmul(&mut c, Accum::Replace, &a, b.adjoint(), one, Par::Seq)
        }
        (MatrixOp::Adjoint, MatrixOp::Adjoint) => matmul(
            &mut c,
            Accum::Replace,
            a.adjoint(),
            b.adjoint(),
            one,
            Par::Seq,
        ),
    }
    owned(c.as_ref())
}

/// MKL LP64 GEMM; eigendecomposition remains on faer.
#[cfg(feature = "mkl")]
pub fn gemm(
    a: &ComplexMatrix,
    op_a: MatrixOp,
    b: &ComplexMatrix,
    op_b: MatrixOp,
) -> Result<ComplexMatrix, LinalgError> {
    a.validate_finite()?;
    b.validate_finite()?;
    let adj_a = matches!(op_a, MatrixOp::Adjoint);
    let adj_b = matches!(op_b, MatrixOp::Adjoint);
    let (m, k) = if adj_a {
        (a.cols, a.rows)
    } else {
        (a.rows, a.cols)
    };
    let (l, n) = if adj_b {
        (b.cols, b.rows)
    } else {
        (b.rows, b.cols)
    };
    if k != l {
        return Err(LinalgError::Dimension);
    }
    let ma =
        dft_mkl::Matrix::new(a.as_slice(), a.rows, a.cols).map_err(|_| LinalgError::Dimension)?;
    let mb =
        dft_mkl::Matrix::new(b.as_slice(), b.rows, b.cols).map_err(|_| LinalgError::Dimension)?;
    let mut result = ComplexMatrix::zeros(m, n)?;
    dft_mkl::gemm(ma, adj_a, mb, adj_b, &mut result.data).map_err(|_| LinalgError::Dimension)?;
    result.validate_finite()?;
    Ok(result)
}

#[derive(Debug)]
pub struct Orthonormalized {
    pub vectors: ComplexMatrix,
    /// Original input column indices removed by rank filtering.
    pub dropped: Vec<usize>,
}
/// Stable Euclidean norm (avoids squaring very large/small components).
pub fn norm(x: &[Complex64]) -> f64 {
    let mut sums = [0.0; 4];
    let (chunks, remainder) = x.as_chunks::<2>();
    for pair in chunks {
        sums[0] += pair[0].re * pair[0].re;
        sums[1] += pair[0].im * pair[0].im;
        sums[2] += pair[1].re * pair[1].re;
        sums[3] += pair[1].im * pair[1].im;
    }
    for z in remainder {
        sums[0] += z.re * z.re;
        sums[1] += z.im * z.im;
    }
    let sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    // At most 2*n subnormal products lose <= MIN_POSITIVE*EPSILON each.
    // This conservative threshold bounds that loss relative to sum by EPSILON.
    if sum.is_finite() && sum > f64::MIN_POSITIVE * (2.0 * x.len() as f64).max(1.0) {
        sum.sqrt()
    } else {
        x.iter().fold(0.0_f64, |s, z| s.hypot(z.re).hypot(z.im))
    }
}
/// Two-pass modified Gram-Schmidt. `against` must already be orthonormal.
/// Filtering is relative to each original column norm, hence scale independent.
pub fn orthonormalize(
    block: &ComplexMatrix,
    against: Option<&ComplexMatrix>,
) -> Result<Orthonormalized, LinalgError> {
    block.validate_finite()?;
    if let Some(q) = against {
        q.validate_finite()?;
        if q.rows != block.rows {
            return Err(LinalgError::Dimension);
        }
    }
    let mut data = Vec::new();
    let mut dropped = Vec::new();
    let mut count = 0;
    for j in 0..block.cols {
        let mut v = block.column(j).to_vec();
        let original = norm(&v);
        if !original.is_finite() {
            return Err(LinalgError::NonFinite);
        }
        // Normalize first so rank decisions also work for very small input columns.
        if original == 0.0 {
            dropped.push(j);
            continue;
        }
        for z in &mut v {
            *z /= original;
        }
        for _ in 0..2 {
            if let Some(q) = against {
                for k in 0..q.cols {
                    subtract_projection(&mut v, q.column(k));
                }
            }
            for k in 0..count {
                subtract_projection(&mut v, &data[k * block.rows..(k + 1) * block.rows]);
            }
        }
        let remaining = norm(&v);
        if !remaining.is_finite() {
            return Err(LinalgError::NonFinite);
        }
        if remaining <= DEPENDENCE_TOLERANCE {
            dropped.push(j);
        } else {
            data.extend(v.iter().map(|z| z / remaining));
            count += 1;
        }
    }
    Ok(Orthonormalized {
        vectors: ComplexMatrix::new(block.rows, count, data)?,
        dropped,
    })
}
/// P48F (`BAANDI_PHASE_THREADS=on`): [`orthonormalize`] with the identical
/// arithmetic, scheduled on `pool`. Output bits equal the serial routine at
/// every pool size.
///
/// Why identical: each column receives exactly the serial sequence of
/// operations (normalize by its original norm; first pass against `against`
/// then against accepted columns 0..count in index order; second pass the
/// same; final norm, drop or accept), and every operation reads only that
/// column and already-final vectors. Only the order across columns changes:
/// first passes run right-looking, i.e. once a group of columns is accepted,
/// every later column takes its first-pass projections against that group in
/// parallel (one worker per column, no split reduction). The second pass of a
/// column needs all earlier columns final, so it stays sequential; at most
/// half of the projections are serial.
///
/// `GROUP` (columns finalized between parallel updates) and `CHUNK` (columns
/// per task) are scheduling constants only: no value changes a result.
pub fn orthonormalize_pooled(
    block: &ComplexMatrix,
    against: Option<&ComplexMatrix>,
    pool: &crate::pool::WorkerPool,
) -> Result<Orthonormalized, LinalgError> {
    const GROUP: usize = 8;
    const CHUNK: usize = 2;
    block.validate_finite()?;
    if let Some(q) = against {
        q.validate_finite()?;
        if q.rows != block.rows {
            return Err(LinalgError::Dimension);
        }
    }
    let (m, n) = (block.rows, block.cols);
    if m == 0 || n <= GROUP {
        return orthonormalize(block, against);
    }
    let originals: Vec<f64> = (0..n).map(|j| norm(block.column(j))).collect();
    if originals.iter().any(|x| !x.is_finite()) {
        return Err(LinalgError::NonFinite);
    }
    let mut work = block.data[..m * n].to_vec();
    // Normalization and the first-pass projections against `against`.
    pool.install(|| {
        crate::pool::for_each_chunk_mut(&mut work, m * CHUNK, &|first, cols| {
            for (c, v) in cols.chunks_mut(m).enumerate() {
                let original = originals[first / m + c];
                if original == 0.0 {
                    continue;
                }
                for z in v.iter_mut() {
                    *z /= original;
                }
                if let Some(q) = against {
                    for k in 0..q.cols {
                        subtract_projection(v, q.column(k));
                    }
                }
            }
            Ok::<(), LinalgError>(())
        })
    })?;
    let mut data: Vec<Complex64> = Vec::with_capacity(m * n);
    let mut dropped = Vec::new();
    let mut count = 0;
    let mut start = 0;
    while start < n {
        let end = (start + GROUP).min(n);
        let group_first = count;
        for j in start..end {
            if originals[j] == 0.0 {
                dropped.push(j);
                continue;
            }
            let v = &mut work[j * m..(j + 1) * m];
            // Rest of the first pass: columns accepted inside this group.
            for k in group_first..count {
                subtract_projection(v, &data[k * m..(k + 1) * m]);
            }
            if let Some(q) = against {
                for k in 0..q.cols {
                    subtract_projection(v, q.column(k));
                }
            }
            for k in 0..count {
                subtract_projection(v, &data[k * m..(k + 1) * m]);
            }
            let remaining = norm(v);
            if !remaining.is_finite() {
                return Err(LinalgError::NonFinite);
            }
            if remaining <= DEPENDENCE_TOLERANCE {
                dropped.push(j);
            } else {
                data.extend(v.iter().map(|z| z / remaining));
                count += 1;
            }
        }
        if count > group_first && end < n {
            let accepted = &data[group_first * m..count * m];
            pool.install(|| {
                crate::pool::for_each_chunk_mut(&mut work[end * m..], m * CHUNK, &|first, cols| {
                    for (c, v) in cols.chunks_mut(m).enumerate() {
                        if originals[end + first / m + c] == 0.0 {
                            continue;
                        }
                        for q in accepted.chunks_exact(m) {
                            subtract_projection(v, q);
                        }
                    }
                    Ok::<(), LinalgError>(())
                })
            })?;
        }
        start = end;
    }
    Ok(Orthonormalized {
        vectors: ComplexMatrix::new(m, count, data)?,
        dropped,
    })
}

/// v -= (q^H v) q with the fixed summation order of [`orthonormalize`]
/// (public so that a distributed schedule of the same two-pass Gram-Schmidt can
/// reproduce its bits).
pub fn subtract_projection(v: &mut [Complex64], q: &[Complex64]) {
    let mut sums = [Complex64::new(0.0, 0.0); 4];
    let (qc, qr) = q.as_chunks::<4>();
    let (vc, vr) = v.as_chunks::<4>();
    for (q, v) in qc.iter().zip(vc) {
        for k in 0..4 {
            sums[k] += q[k].conj() * v[k];
        }
    }
    let mut dot = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    for (q, v) in qr.iter().zip(vr) {
        dot += q.conj() * v;
    }
    for (v, q) in v.iter_mut().zip(q) {
        *v -= dot * q;
    }
}

#[cfg(test)]
mod tests;

/// MKL variant of `gemm_into`: writes `op(a) * op(b)` into `output` (beta = 0).
#[cfg(feature = "mkl")]
pub fn gemm_into(
    a: &ComplexMatrix,
    op_a: MatrixOp,
    b: &ComplexMatrix,
    op_b: MatrixOp,
    output: &mut ComplexMatrix,
) -> Result<(), LinalgError> {
    a.validate_finite()?;
    b.validate_finite()?;
    gemm_into_finite_inputs(a, op_a, b, op_b, output)
}

// Internal boundary: callers have checked both inputs since their last mutation.
// Dimensions and output finiteness are still checked here.
#[cfg(feature = "mkl")]
fn gemm_into_finite_inputs(
    a: &ComplexMatrix,
    op_a: MatrixOp,
    b: &ComplexMatrix,
    op_b: MatrixOp,
    output: &mut ComplexMatrix,
) -> Result<(), LinalgError> {
    let adj_a = matches!(op_a, MatrixOp::Adjoint);
    let adj_b = matches!(op_b, MatrixOp::Adjoint);
    let (m, k) = if adj_a {
        (a.cols, a.rows)
    } else {
        (a.rows, a.cols)
    };
    let (l, n) = if adj_b {
        (b.cols, b.rows)
    } else {
        (b.rows, b.cols)
    };
    if k != l || output.rows != m || output.cols != n {
        return Err(LinalgError::Dimension);
    }
    let ma =
        dft_mkl::Matrix::new(a.as_slice(), a.rows, a.cols).map_err(|_| LinalgError::Dimension)?;
    let mb =
        dft_mkl::Matrix::new(b.as_slice(), b.rows, b.cols).map_err(|_| LinalgError::Dimension)?;
    dft_mkl::gemm(ma, adj_a, mb, adj_b, &mut output.data).map_err(|_| LinalgError::Dimension)?;
    output.validate_finite()
}

/// Allocation-free adapter into an existing column-major output. Uses sequential
/// faer multiplication and borrowed views; operands must not alias the output.
#[cfg(not(feature = "mkl"))]
pub fn gemm_into(
    a: &ComplexMatrix,
    op_a: MatrixOp,
    b: &ComplexMatrix,
    op_b: MatrixOp,
    output: &mut ComplexMatrix,
) -> Result<(), LinalgError> {
    a.validate_finite()?;
    b.validate_finite()?;
    let a = faer::MatRef::from_column_major_slice(&a.data, a.rows, a.cols);
    let b = faer::MatRef::from_column_major_slice(&b.data, b.rows, b.cols);
    let (m, k) = match op_a {
        MatrixOp::Identity => (a.nrows(), a.ncols()),
        MatrixOp::Adjoint => (a.ncols(), a.nrows()),
    };
    let (l, n) = match op_b {
        MatrixOp::Identity => (b.nrows(), b.ncols()),
        MatrixOp::Adjoint => (b.ncols(), b.nrows()),
    };
    if k != l || output.rows != m || output.cols != n {
        return Err(LinalgError::Dimension);
    }
    let mut c = faer::MatMut::from_column_major_slice_mut(&mut output.data, m, n);
    let one = Complex64::new(1.0, 0.0);
    match (op_a, op_b) {
        (MatrixOp::Identity, MatrixOp::Identity) => {
            matmul(&mut c, Accum::Replace, a, b, one, Par::Seq)
        }
        (MatrixOp::Adjoint, MatrixOp::Identity) => {
            matmul(&mut c, Accum::Replace, a.adjoint(), b, one, Par::Seq)
        }
        (MatrixOp::Identity, MatrixOp::Adjoint) => {
            matmul(&mut c, Accum::Replace, a, b.adjoint(), one, Par::Seq)
        }
        (MatrixOp::Adjoint, MatrixOp::Adjoint) => matmul(
            &mut c,
            Accum::Replace,
            a.adjoint(),
            b.adjoint(),
            one,
            Par::Seq,
        ),
    }
    output.validate_finite()
}

/// Fixed-size sequential Hermitian eigensolve with persistent backend scratch.
/// Construction allocates; `solve` borrows all inputs and outputs.
pub struct HermitianWorkspace {
    dimension: usize,
    diagonal: faer::diag::Diag<Complex64>,
    scratch: faer::dyn_stack::MemBuffer,
}
impl HermitianWorkspace {
    pub fn new(dimension: usize) -> Result<Self, LinalgError> {
        // Validate sizes before asking the backend to size its scratch.
        dimension
            .checked_mul(dimension)
            .filter(|n| *n <= isize::MAX as usize / size_of::<Complex64>())
            .ok_or(LinalgError::Dimension)?;
        // The backend scratch query assumes n >= 1; preserve empty-matrix
        // semantics without calling it for zero dimensions.
        let scratch = if dimension == 0 {
            faer::dyn_stack::StackReq::EMPTY
        } else {
            faer::linalg::evd::self_adjoint_evd_scratch::<Complex64>(
                dimension,
                faer::linalg::evd::ComputeEigenvectors::Yes,
                Par::Seq,
                Default::default(),
            )
        };
        Ok(Self {
            dimension,
            diagonal: faer::diag::Diag::zeros(dimension),
            scratch: faer::dyn_stack::MemBuffer::new(scratch),
        })
    }
    pub fn solve(
        &mut self,
        a: &ComplexMatrix,
        values: &mut [f64],
        vectors: &mut ComplexMatrix,
    ) -> Result<(), LinalgError> {
        let n = self.dimension;
        if a.rows != n || a.cols != n || values.len() != n || vectors.rows != n || vectors.cols != n
        {
            return Err(LinalgError::Dimension);
        }
        self.solve_prefix(a, values, vectors)
    }

    /// Variable-size solve into storage reserved for this workspace's maximum
    /// dimension. Shapes change without allocation; the fixed-size API retains
    /// its dimension checks.
    pub fn solve_into(
        &mut self,
        a: &ComplexMatrix,
        values: &mut Vec<f64>,
        vectors: &mut ComplexMatrix,
    ) -> Result<(), LinalgError> {
        let n = a.rows;
        if a.cols != n
            || n > self.dimension
            || values.capacity() < n
            || vectors.data.capacity() < n * n
        {
            return Err(LinalgError::Dimension);
        }
        vectors.data.resize(n * n, Complex64::default());
        vectors.rows = n;
        vectors.cols = n;
        values.resize(n, 0.0);
        self.solve_prefix(a, values, vectors)
    }

    fn solve_prefix(
        &mut self,
        a: &ComplexMatrix,
        values: &mut [f64],
        vectors: &mut ComplexMatrix,
    ) -> Result<(), LinalgError> {
        let n = a.rows;
        a.validate_finite()?;
        let scale = a.data.iter().map(|z| z.norm()).fold(1.0, f64::max);
        let allowed = HERMITIAN_TOLERANCE * scale;
        let mut defect: f64 = 0.0;
        for j in 0..n {
            for i in 0..=j {
                defect = defect.max((a[(i, j)] - a[(j, i)].conj()).norm());
            }
        }
        if !scale.is_finite() || !defect.is_finite() {
            return Err(LinalgError::NonFinite);
        }
        if defect > allowed {
            return Err(LinalgError::NotHermitian { defect, allowed });
        }
        if n == 0 {
            return Ok(());
        }
        faer::linalg::evd::self_adjoint_evd(
            faer::MatRef::from_column_major_slice(&a.data, n, n),
            self.diagonal
                .as_mut()
                .column_vector_mut()
                .subrows_mut(0, n)
                .as_diagonal_mut(),
            Some(faer::MatMut::from_column_major_slice_mut(
                &mut vectors.data,
                n,
                n,
            )),
            Par::Seq,
            faer::dyn_stack::MemStack::new(&mut self.scratch),
            Default::default(),
        )
        .map_err(|_| LinalgError::Decomposition)?;
        for (i, value) in values.iter_mut().enumerate() {
            *value = self.diagonal[i].re;
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err(LinalgError::NonFinite);
        }
        vectors.validate_finite()
    }
}

/// Two-pass MGS into preallocated storage, returning retained rank. Trailing
/// columns are zeroed. `scratch` has exactly block.rows() entries. Same relative
/// rank policy and projection arithmetic as `orthonormalize`.
pub fn orthonormalize_into(
    block: &ComplexMatrix,
    output: &mut ComplexMatrix,
    scratch: &mut [Complex64],
) -> Result<usize, LinalgError> {
    if block.rows != output.rows || block.cols != output.cols || scratch.len() != block.rows {
        return Err(LinalgError::Dimension);
    }
    block.validate_finite()?;
    let mut count = 0;
    for j in 0..block.cols {
        scratch.copy_from_slice(block.column(j));
        let original = norm(scratch);
        if !original.is_finite() {
            return Err(LinalgError::NonFinite);
        }
        if original == 0.0 {
            continue;
        }
        for z in scratch.iter_mut() {
            *z /= original;
        }
        for _ in 0..2 {
            for k in 0..count {
                subtract_projection(scratch, output.column(k));
            }
        }
        let remaining = norm(scratch);
        if !remaining.is_finite() {
            return Err(LinalgError::NonFinite);
        }
        if remaining > DEPENDENCE_TOLERANCE {
            for (z, v) in output.column_mut(count).iter_mut().zip(scratch.iter()) {
                *z = *v / remaining;
            }
            count += 1;
        }
    }
    for j in count..output.cols {
        output.column_mut(j).fill(Complex64::default());
    }
    Ok(count)
}

pub mod accounting;
mod tiled;
pub use tiled::{GemmWorkspace, ProjectionWorkspace, complex_gemm_slices_into};

#[cfg(test)]
mod column_storage_tests {
    use super::*;
    #[test]
    fn live_column_ranges_preserve_storage_and_reject_overflow() {
        let mut a = ComplexMatrix::zeros(3, 1).unwrap();
        a[(1, 0)] = Complex64::new(2.0, -3.0);
        a.reserve_columns(4).unwrap();
        let address = a.as_slice().as_ptr();
        let b = a.clone();
        a.append_columns(&b).unwrap();
        assert_eq!(a.column(0), a.column(1));
        a.resize_columns(1).unwrap();
        a.resize_columns(4).unwrap();
        assert_eq!(a.column(0), b.column(0));
        assert!(a.as_slice()[3..].iter().all(|z| *z == Complex64::default()));
        assert_eq!(a.as_slice().as_ptr(), address);
        let before = a.clone();
        assert_eq!(a.resize_columns(5), Err(LinalgError::Dimension));
        assert_eq!(a.append_columns(&b), Err(LinalgError::Dimension));
        assert_eq!(a, before);
        a.replace_columns(&b).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.as_slice().as_ptr(), address);
    }
}

#[cfg(test)]
mod generalized_tests {
    use super::*;
    use crate::RealMatrix;

    #[test]
    fn known_generalized_spectrum_and_metric() {
        for n in [1, 4, 13, 65] {
            // Independent analytic pencil: S = L L^t, A = L diag(e) L^t.
            let l = |i: usize, j: usize| {
                if i < j {
                    0.
                } else if i == j {
                    1. + i as f64 / n as f64
                } else {
                    ((i + 3 * j) as f64).sin() / (4. * n as f64)
                }
            };
            let mut s = RealMatrix::zeros(n, n).unwrap();
            let mut a = s.clone();
            for j in 0..n {
                for i in 0..n {
                    s[(i, j)] = (0..n).map(|k| l(i, k) * l(j, k)).sum();
                    a[(i, j)] = (0..n).map(|k| l(i, k) * l(j, k) * (k as f64 - 2.)).sum();
                }
            }
            let factor = RealGeneralizedFactor::new(&s, 1e-6).unwrap().unwrap();
            let defect = factor.metric_defect(&s).unwrap();
            assert!(defect < 1e-12);
            let bands = n.div_ceil(2);
            let (values, c) = factor.solve_lowest(&a, bands).unwrap();
            let mut residual: f64 = 0.;
            let mut metric: f64 = 0.;
            for j in 0..bands {
                assert!((values[j] - (j as f64 - 2.)).abs() < 1e-12);
                for i in 0..n {
                    let r: f64 = (0..n)
                        .map(|k| (a[(i, k)] - values[j] * s[(i, k)]) * c[(k, j)])
                        .sum();
                    residual = residual.max(r.abs());
                }
                for i in 0..bands {
                    let mut dot = 0.;
                    for r in 0..n {
                        for k in 0..n {
                            dot += c[(r, i)] * s[(r, k)] * c[(k, j)];
                        }
                    }
                    metric = metric.max((dot - f64::from(i == j)).abs());
                }
            }
            assert!(residual < 1e-12, "{residual:e}");
            assert!(metric < 1e-12, "{metric:e}");
            println!(
                "P4 n={n} generalized residual={residual:e}, metric={metric:e}, factor metric={defect:e} (dimensionless)"
            );
        }
    }

    #[test]
    fn generalized_rejects_bad_metric_and_shapes() {
        let s = RealMatrix::new(2, 2, vec![1., 1. - 1e-14, 1. - 1e-14, 1.]).unwrap();
        assert!(RealGeneralizedFactor::new(&s, 1e-6).unwrap().is_none());
        let indefinite = RealMatrix::new(2, 2, vec![1., 2., 2., 1.]).unwrap();
        assert!(
            RealGeneralizedFactor::new(&indefinite, 1e-6)
                .unwrap()
                .is_none()
        );
        let bad = RealMatrix::new(1, 1, vec![f64::NAN]).unwrap();
        assert!(matches!(
            RealGeneralizedFactor::new(&bad, 1e-6),
            Err(LinalgError::NonFinite)
        ));
        assert!(matches!(
            RealGeneralizedFactor::new(&RealMatrix::zeros(1, 2).unwrap(), 1e-6),
            Err(LinalgError::NotSquare)
        ));
        let identity = RealMatrix::new(1, 1, vec![1.]).unwrap();
        let factor = RealGeneralizedFactor::new(&identity, 1e-6)
            .unwrap()
            .unwrap();
        assert!(factor.solve_lowest(&identity, 2).is_err());
        assert!(
            factor
                .solve_lowest(&RealMatrix::zeros(2, 2).unwrap(), 1)
                .is_err()
        );
    }
}
