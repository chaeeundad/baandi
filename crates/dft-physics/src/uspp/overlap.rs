//! Overlap operator `S = I + P Q P^H` and its SPD certificate (design 5.1,
//! 5.2; Lean item L1). Rows are the owned plane waves of one k point, in the
//! layout of `DistributedPairFft` (any row distribution works: every row
//! contraction is a local GEMM followed by the ascending-rank tree sum).
use super::{UsppError, validate_blocks};
use crate::hamiltonian::NonlocalOperator;
use dft_mpi::Collective;
use dft_numerics::{
    linalg::{ComplexMatrix, GemmWorkspace, MatrixOp, hermitian_eigh},
    pool::WorkerPool,
};
use dft_solvers::SolverError;
use num_complex::Complex64 as C;
use std::sync::Arc;

/// Reject `lambda_min(S) <= 1e-8` (ADR 0067 decision 5, design 5.2).
pub const OVERLAP_SPD_THRESHOLD: f64 = 1e-8;

pub(crate) fn error(e: impl std::fmt::Display) -> SolverError {
    SolverError::Application(e.to_string())
}

/// `base_g + sum_atom sum_ij A_ij P_gi conj(P_gj)` per row, pairs outside
/// the row loop, exact zeros skipped: the arithmetic of the NC complex
/// Hamiltonian's static diagonal (`distributed_complex::static_diagonal`).
pub(crate) fn weighted_diagonal(
    base: &[f64],
    projectors: &ComplexMatrix,
    channels: &[usize],
    blocks: &[Vec<f64>],
) -> Vec<f64> {
    let mut diagonal = base.to_vec();
    let mut offset = 0;
    for (&count, coupling) in channels.iter().zip(blocks) {
        for i in 0..count {
            for j in 0..count {
                let d = coupling[i * count + j];
                if d == 0. {
                    continue;
                }
                let (pi, pj) = (projectors.column(offset + i), projectors.column(offset + j));
                for ((value, a), b) in diagonal.iter_mut().zip(pi).zip(pj) {
                    *value += (d * *a * b.conj()).re;
                }
            }
        }
        offset += count;
    }
    diagonal
}

/// `out[:, band] = blockdiag(blocks) * projection[:, band]` for `cols` bands,
/// in the order of the NC complex Hamiltonian (iterator sum over j).
pub(crate) fn couple(
    channels: &[usize],
    blocks: &[Vec<f64>],
    projection: &ComplexMatrix,
    out: &mut ComplexMatrix,
    cols: usize,
) {
    for band in 0..cols {
        let mut offset = 0;
        for (&count, d) in channels.iter().zip(blocks) {
            for i in 0..count {
                out[(offset + i, band)] = (0..count)
                    .map(|j| d[i * count + j] * projection[(offset + j, band)])
                    .sum();
            }
            offset += count;
        }
    }
}

/// Exact `lambda_min(S)` of `S = I + P Q P^H` from the replicated projector
/// Gram matrix `G = P^H P` alone (Lean L1): with `G = U Sigma U^H` and
/// `W = U Sigma^1/2`, the non-unit eigenvalues of `S` are those of
/// `M = I + W^H Q W`, so `lambda_min(S) = min(1, lambda_min(M))` (the 1 is
/// attained whenever the plane-wave dimension exceeds the projector rank;
/// callers with `N <= rank P` still get a valid lower bound check because
/// every eigenvalue of `S` on `range(P)` is an eigenvalue of `M`).
pub fn overlap_min_eigenvalue(
    gram: &ComplexMatrix,
    channels: &[usize],
    q_blocks: &[Vec<f64>],
) -> Result<f64, UsppError> {
    let p: usize = channels.iter().sum();
    if gram.rows() != p || gram.cols() != p {
        return Err(UsppError::Shape("projector Gram matrix"));
    }
    validate_blocks(channels, q_blocks)?;
    if p == 0 {
        return Ok(1.);
    }
    let (sigma, u) = hermitian_eigh(gram)?;
    let mut w = ComplexMatrix::zeros(p, p)?;
    for k in 0..p {
        let root = sigma[k].max(0.).sqrt();
        for i in 0..p {
            w[(i, k)] = u[(i, k)] * root;
        }
    }
    // Q W (block diagonal Q, real symmetric blocks).
    let mut qw = ComplexMatrix::zeros(p, p)?;
    let mut offset = 0;
    for (&n, q) in channels.iter().zip(q_blocks) {
        for k in 0..p {
            for i in 0..n {
                qw[(offset + i, k)] = (0..n).map(|j| q[i * n + j] * w[(offset + j, k)]).sum();
            }
        }
        offset += n;
    }
    let mut m = ComplexMatrix::zeros(p, p)?;
    for b in 0..p {
        for a in 0..p {
            let z: C = (0..p).map(|i| w[(i, a)].conj() * qw[(i, b)]).sum();
            m[(a, b)] = z + C::new(f64::from(a == b), 0.);
        }
    }
    for b in 0..p {
        m[(b, b)].im = 0.;
        for a in 0..b {
            let z = (m[(a, b)] + m[(b, a)].conj()) * 0.5;
            m[(a, b)] = z;
            m[(b, a)] = z.conj();
        }
    }
    let (values, _) = hermitian_eigh(&m)?;
    let low = values.first().copied().unwrap_or(1.);
    if !low.is_finite() {
        return Err(UsppError::Shape("nonfinite overlap spectrum"));
    }
    Ok(low.min(1.))
}

/// `S = I + P Q P^H` on owned rows. Immutable after construction except for
/// scratch; the projectors and `Q` blocks never change for a geometry.
pub struct OverlapOperator {
    pub(crate) rank: usize,
    pub(crate) ranks: usize,
    pub(crate) projectors: ComplexMatrix,
    pub(crate) channels: Vec<usize>,
    q: Vec<Vec<f64>>,
    s_diag: Vec<f64>,
    min_eigenvalue: f64,
    pub(crate) capacity: usize,
    pub(crate) pool: Arc<WorkerPool>,
    pub(crate) gemm: GemmWorkspace,
    /// `B = P^H X` (replicated after the tree sum).
    pub(crate) projection: ComplexMatrix,
    /// `Q B`.
    qb: ComplexMatrix,
    /// `P (Q B)` (local rows).
    back: ComplexMatrix,
    partial: Vec<f64>,
    reduced: Vec<f64>,
}

impl OverlapOperator {
    /// Build from the owned projector rows (`rows x p`, channels in atom
    /// order) and one symmetric `n x n` block per atom. Collective: forms the
    /// replicated Gram matrix and fails closed with
    /// [`UsppError::NonPositiveOverlap`] when `lambda_min(S) <= 1e-8`.
    pub fn new<K: Collective>(
        comm: &K,
        projectors: ComplexMatrix,
        channels: Vec<usize>,
        q_blocks: Vec<Vec<f64>>,
        capacity: usize,
        pool: Arc<WorkerPool>,
    ) -> Result<Self, UsppError> {
        let p = projectors.cols();
        let shape_bad = capacity == 0 || channels.iter().sum::<usize>() != p;
        let local_bad = shape_bad
            || projectors.validate_finite().is_err()
            || validate_blocks(&channels, &q_blocks).is_err();
        let mut flag = [0.];
        comm.tree_sum_f64(&[f64::from(local_bad)], &mut flag)
            .map_err(error)?;
        if flag[0] != 0. {
            validate_blocks(&channels, &q_blocks)?;
            return Err(UsppError::Shape("overlap projectors/capacity on a rank"));
        }
        let rows = projectors.rows();
        let mut gemm = GemmWorkspace::with_pool(
            rows.max(p),
            capacity.max(p),
            pool.workers_created().max(1),
            pool.clone(),
        )?;
        // Replicated projector Gram matrix G = P^H P (ascending-rank sum).
        let mut gram = ComplexMatrix::zeros(p, p)?;
        if p > 0 && rows > 0 {
            gemm.multiply_into(
                &projectors,
                MatrixOp::Adjoint,
                &projectors,
                MatrixOp::Identity,
                &mut gram,
            )?;
        }
        let flat: Vec<f64> = gram.as_slice().iter().flat_map(|z| [z.re, z.im]).collect();
        let mut sum = vec![0.; flat.len()];
        comm.tree_sum_f64(&flat, &mut sum).map_err(error)?;
        for (z, pair) in gram.as_mut_slice().iter_mut().zip(sum.as_chunks::<2>().0) {
            *z = C::new(pair[0], pair[1]);
        }
        for b in 0..p {
            gram[(b, b)].im = 0.;
            for a in 0..b {
                let z = (gram[(a, b)] + gram[(b, a)].conj()) * 0.5;
                gram[(a, b)] = z;
                gram[(b, a)] = z.conj();
            }
        }
        let min_eigenvalue = overlap_min_eigenvalue(&gram, &channels, &q_blocks)?;
        if min_eigenvalue <= OVERLAP_SPD_THRESHOLD {
            return Err(UsppError::NonPositiveOverlap {
                min_eigenvalue,
                threshold: OVERLAP_SPD_THRESHOLD,
            });
        }
        let s_diag = weighted_diagonal(&vec![1.; rows], &projectors, &channels, &q_blocks);
        if s_diag.iter().any(|v| !v.is_finite() || *v <= 0.) {
            return Err(UsppError::Shape("overlap diagonal not positive"));
        }
        Ok(Self {
            rank: comm.rank(),
            ranks: comm.size(),
            projection: ComplexMatrix::zeros(p, capacity)?,
            qb: ComplexMatrix::zeros(p, capacity)?,
            back: ComplexMatrix::zeros(rows, capacity)?,
            partial: vec![0.; 2 * p * capacity],
            reduced: vec![0.; 2 * p * capacity],
            projectors,
            channels,
            q: q_blocks,
            s_diag,
            min_eigenvalue,
            capacity,
            pool,
            gemm,
        })
    }

    /// Projector rows of `local_rows` from the shared NC projector table.
    pub fn from_nonlocal<K: Collective>(
        comm: &K,
        nonlocal: &NonlocalOperator,
        local_rows: &[usize],
        q_blocks: Vec<Vec<f64>>,
        capacity: usize,
        pool: Arc<WorkerPool>,
    ) -> Result<Self, UsppError> {
        let p = nonlocal.projector_count();
        let projectors = ComplexMatrix::new(
            local_rows.len(),
            p,
            nonlocal
                .projector_rows(local_rows)
                .map_err(|e| UsppError::Pseudopotential(e.to_string()))?,
        )?;
        let channels = nonlocal.atoms().iter().map(|a| a.channel_count()).collect();
        Self::new(comm, projectors, channels, q_blocks, capacity, pool)
    }

    pub fn local_len(&self) -> usize {
        self.projectors.rows()
    }
    /// Grow the column capacity of the scratch (no change when `capacity` is
    /// not larger). Local.
    pub fn ensure_capacity(&mut self, capacity: usize) -> Result<(), UsppError> {
        if capacity <= self.capacity {
            return Ok(());
        }
        let (rows, p) = (self.projectors.rows(), self.projectors.cols());
        self.gemm = GemmWorkspace::with_pool(
            rows.max(p),
            capacity.max(p),
            self.pool.workers_created().max(1),
            self.pool.clone(),
        )?;
        self.projection = ComplexMatrix::zeros(p, capacity)?;
        self.qb = ComplexMatrix::zeros(p, capacity)?;
        self.back = ComplexMatrix::zeros(rows, capacity)?;
        self.partial = vec![0.; 2 * p * capacity];
        self.reduced = vec![0.; 2 * p * capacity];
        self.capacity = capacity;
        Ok(())
    }
    /// `P^H x` reduced over all ranks (replicated `p x cols`). Collective.
    pub fn projections<K: Collective>(
        &mut self,
        comm: &K,
        x: &ComplexMatrix,
    ) -> Result<ComplexMatrix, SolverError> {
        self.agree(
            comm,
            x.rows() != self.local_len()
                || x.cols() > self.capacity
                || x.validate_finite().is_err(),
        )?;
        self.project(comm, x)?;
        let mut out = ComplexMatrix::zeros(self.projectors.cols(), x.cols())?;
        out.as_mut_slice()
            .copy_from_slice(&self.projection.as_slice()[..self.projectors.cols() * x.cols()]);
        Ok(out)
    }
    pub fn projector_count(&self) -> usize {
        self.projectors.cols()
    }
    pub fn channels(&self) -> &[usize] {
        &self.channels
    }
    pub fn q_blocks(&self) -> &[Vec<f64>] {
        &self.q
    }
    /// Diagonal of `S` on the owned rows (`>= lambda_min(S) > 0`).
    pub fn s_diag(&self) -> &[f64] {
        &self.s_diag
    }
    /// Certified `lambda_min(S)` (replicated, identical on every rank).
    pub fn min_eigenvalue(&self) -> f64 {
        self.min_eigenvalue
    }

    pub(crate) fn agree<K: Collective>(&self, comm: &K, bad: bool) -> Result<(), SolverError> {
        let mut result = [0.];
        comm.tree_sum_f64(
            &[f64::from(
                bad || comm.rank() != self.rank || comm.size() != self.ranks,
            )],
            &mut result,
        )
        .map_err(error)?;
        if result[0] != 0. {
            Err(SolverError::InvalidParameter(
                "USPP distributed input on a rank",
            ))
        } else {
            Ok(())
        }
    }

    /// `self.projection = P^H x` reduced over all ranks (the one projection
    /// shared by `V_nl x` and `S x`); same arithmetic as the NC complex
    /// Hamiltonian's projection.
    pub(crate) fn project<K: Collective>(
        &mut self,
        comm: &K,
        x: &ComplexMatrix,
    ) -> Result<(), SolverError> {
        let p = self.projectors.cols();
        self.projection.resize_columns(x.cols())?;
        if p == 0 {
            return Ok(());
        }
        let product = self.gemm.multiply_into_known_finite(
            &self.projectors,
            MatrixOp::Adjoint,
            true,
            x,
            MatrixOp::Identity,
            true,
            &mut self.projection,
        );
        self.agree(comm, product.is_err())?;
        product?;
        let len = 2 * p * x.cols();
        for (pair, z) in self.partial[..len]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(self.projection.as_slice())
        {
            pair.copy_from_slice(&[z.re, z.im]);
        }
        comm.tree_sum_f64(&self.partial[..len], &mut self.reduced[..len])
            .map_err(error)?;
        for (z, pair) in self
            .projection
            .as_mut_slice()
            .iter_mut()
            .zip(self.reduced[..len].as_chunks::<2>().0)
        {
            *z = C::new(pair[0], pair[1]);
        }
        Ok(())
    }

    /// `back = P coeffs` (local rows), agreed across ranks.
    pub(crate) fn back_project<K: Collective>(
        &mut self,
        comm: &K,
        coeffs: &ComplexMatrix,
        back: &mut ComplexMatrix,
    ) -> Result<(), SolverError> {
        back.resize_columns(coeffs.cols())?;
        let product = self.gemm.multiply_into_known_finite(
            &self.projectors,
            MatrixOp::Identity,
            true,
            coeffs,
            MatrixOp::Identity,
            false,
            back,
        );
        self.agree(comm, product.is_err())?;
        product?;
        Ok(())
    }

    /// `sx = x + P (Q B)` with `B` already in `self.projection`.
    pub(crate) fn finish_s<K: Collective>(
        &mut self,
        comm: &K,
        x: &ComplexMatrix,
        sx: &mut ComplexMatrix,
    ) -> Result<(), SolverError> {
        sx.as_mut_slice().copy_from_slice(x.as_slice());
        if self.projectors.cols() == 0 {
            return Ok(());
        }
        self.qb.resize_columns(x.cols())?;
        couple(
            &self.channels,
            &self.q,
            &self.projection,
            &mut self.qb,
            x.cols(),
        );
        let mut back = std::mem::replace(&mut self.back, ComplexMatrix::zeros(0, 0)?);
        let qb = std::mem::replace(&mut self.qb, ComplexMatrix::zeros(0, 0)?);
        let result = self.back_project(comm, &qb, &mut back);
        self.qb = qb;
        if result.is_ok() {
            for (y, z) in sx.as_mut_slice().iter_mut().zip(back.as_slice()) {
                *y += z;
            }
        }
        self.back = back;
        result
    }

    /// `sx = S x` (no FFT). Collective.
    pub fn apply_block<K: Collective>(
        &mut self,
        comm: &K,
        x: &ComplexMatrix,
        sx: &mut ComplexMatrix,
    ) -> Result<(), SolverError> {
        self.agree(
            comm,
            x.rows() != self.local_len()
                || x.cols() > self.capacity
                || sx.rows() != x.rows()
                || sx.cols() != x.cols()
                || x.validate_finite().is_err(),
        )?;
        if x.cols() == 0 {
            return Ok(());
        }
        self.project(comm, x)?;
        self.finish_s(comm, x, sx)?;
        self.agree(comm, sx.validate_finite().is_err())
    }
}
