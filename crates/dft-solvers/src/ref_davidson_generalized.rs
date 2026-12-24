//! Generalized complex reference block Davidson for `H x = eps S x` (USPP-S2b,
//! ADR 0067 decision 6, design `docs/roadmap/uspp-paw-design.md` 6.1-6.2).
//!
//! A sibling of `ref_davidson_complex`: the NC traits and entry points are not
//! touched. The basis keeps the triplet (V, HV, SV) and the Ritz block the
//! triplet (X, HX, SX) with `X^H S X = I`:
//! - reduced problem: `S_r = V^H (S V)`, `H_r = V^H (H V)`, factored through
//!   the same `ComplexOverlapFactor` (Cholesky of `S_r`) as the NC solver, so
//!   the Ritz vectors are S-orthonormal by construction (Lean item L2);
//! - correction: `e = (h x - theta s x) / d(h_diag - theta s_diag)` with the
//!   reference smooth denominator evaluated at the shifted diagonal;
//! - repair: whitening `Q = V T`, `SQ = (SV) T`, Ritz coordinates
//!   `C = (SQ)^H X`, two-pass S-metric DGKS against Q and S-metric MGS inside
//!   the correction block, with `S E` carried linearly;
//! - ideal reset: the norm guard is `<x_b|S|x_b> = 1`, not the Euclidean norm.
//!
//! Convergence uses the reference Ritz-change rule of the NC solvers
//! (`Options::band_threshold`). The residual norms `||H x - eps S x||` and the
//! S-orthonormality defect `max |X^H S X - I|` are measured on the returned
//! block and reported in [`Solution`] for certification by the caller.
//!
//! Identity contract: when the operator returns `S X = X` bit for bit and
//! `s_diag == 1`, every floating-point operation that decides the returned
//! eigenpairs is the same as in `ref_davidson_complex::solve` (same products,
//! reductions, factors, reduced eigensolver, preconditioner and drop rules),
//! so the eigenvalues and eigenvectors are bit-identical to the NC solver.
//! Only the H-application counts differ (H and S are applied before the
//! acceptance test of a correction block).
//!
//! MPI: rows are distributed as in the NC complex solver; every row
//! contraction is a local GEMM followed by the deterministic ascending-rank
//! tree sum, so all ranks hold the same bits and a fixed rank count is
//! reproducible. The workspace is allocated per call (no thread cache).
use crate::ref_davidson::accounting::{Counted, clock, elapsed};
use crate::{
    SolverError,
    ref_davidson::{self, Iteration, Options, Record, ReducedPlacement},
};
use dft_mpi::Collective;
use dft_numerics::{
    linalg::{
        ComplexMatrix as Matrix, ComplexOverlapFactor, DEPENDENCE_TOLERANCE, GemmWorkspace,
        MatrixOp,
    },
    pool::WorkerPool,
};
use num_complex::Complex64 as C;
use std::sync::Arc;

/// Distributed operator pair (H, S) of a generalized Hermitian-definite
/// eigenproblem. Rows are owned plane waves as in
/// `ref_davidson_complex::DistributedComplexOperator`.
pub trait DistributedGeneralizedComplexOperator {
    fn global_len(&self) -> usize;
    fn local_rows(&self) -> &[usize];
    fn worker_pool(&self) -> Option<Arc<WorkerPool>> {
        None
    }
    /// `hx = H x` and `sx = S x` in one pass (one shared projection `P^H x`).
    /// Both outputs have the shape of `x` and must be overwritten completely.
    /// Implementations agree local failures before later internal collectives.
    fn apply_h_and_s_block<K: Collective>(
        &mut self,
        comm: &K,
        x: &Matrix,
        hx: &mut Matrix,
        sx: &mut Matrix,
    ) -> Result<(), SolverError>;
    /// `sx = S x` (no FFT).
    fn apply_s_block<K: Collective>(
        &mut self,
        comm: &K,
        x: &Matrix,
        sx: &mut Matrix,
    ) -> Result<(), SolverError>;
}

#[derive(Debug)]
pub struct Solution {
    pub eigenvalues: Vec<f64>,
    /// S-orthonormal Ritz vectors (local rows).
    pub eigenvectors: Matrix,
    /// `H X` (local rows) when `Options::return_hx`.
    pub hx: Option<Matrix>,
    /// `S X` (local rows), always returned for certification.
    pub sx: Option<Matrix>,
    pub converged: Vec<bool>,
    /// Global `||H x_b - eps_b S x_b||_2` per band (Ha), identical on all ranks.
    pub residual_norms: Vec<f64>,
    /// Global `max_ab |(X^H S X)_ab - delta_ab|`, identical on all ranks.
    pub s_orthonormality_defect: f64,
    pub ritz_changes_ha: Vec<Vec<f64>>,
    pub ritz_values_ha: Vec<Vec<[f64; 2]>>,
    pub band_thresholds_ha: Vec<f64>,
    pub record: Record,
}

fn error(e: impl std::fmt::Display) -> SolverError {
    SolverError::Application(e.to_string())
}
const DISAGREED: &str = "generalized reference Davidson invalid input on a rank";
fn agree<K: Collective>(comm: &K, bad: bool) -> Result<(), SolverError> {
    let mut out = [0.];
    comm.tree_sum_f64(&[f64::from(bad)], &mut out)
        .map_err(error)?;
    if out[0] != 0. {
        return Err(error(DISAGREED));
    }
    Ok(())
}
/// Error-flag agreement merged into the next numerical reduction (same
/// protocol as the NC complex solver).
struct Agreement {
    pending: bool,
}
impl Agreement {
    fn note(&mut self, bad: bool) {
        self.pending |= bad;
    }
    fn flush<K: Collective>(&mut self, comm: &K) -> Result<(), SolverError> {
        agree(comm, std::mem::take(&mut self.pending))
    }
    fn sum<K: Collective>(
        &mut self,
        comm: &K,
        local: &mut [f64],
        all: &mut [f64],
        len: usize,
    ) -> Result<(), SolverError> {
        local[len] = f64::from(std::mem::take(&mut self.pending));
        comm.tree_sum_f64(&local[..len + 1], &mut all[..len + 1])
            .map_err(error)?;
        if all[len] != 0. {
            return Err(error(DISAGREED));
        }
        Ok(())
    }
}
fn reduce_into<K: Collective>(
    comm: &K,
    a: &mut Matrix,
    local: &mut [f64],
    all: &mut [f64],
    ag: &mut Agreement,
) -> Result<(), SolverError> {
    let len = 2 * a.as_slice().len();
    for (p, z) in local[..len]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(a.as_slice())
    {
        *p = [z.re, z.im];
    }
    ag.sum(comm, local, all, len)?;
    for (z, p) in a
        .as_mut_slice()
        .iter_mut()
        .zip(all[..len].as_chunks::<2>().0)
    {
        *z = C::new(p[0], p[1]);
    }
    Ok(())
}
struct Products {
    gemm: GemmWorkspace,
    local: Vec<f64>,
    all: Vec<f64>,
}
impl Products {
    fn gram<K: Collective>(
        &mut self,
        comm: &K,
        ag: &mut Agreement,
        (a, a_finite): (&Matrix, bool),
        (b, b_finite): (&Matrix, bool),
        out: &mut Matrix,
        r: &mut Iteration,
    ) -> Result<(), SolverError> {
        let t = clock(r.profile);
        out.reshape_within_capacity(a.cols(), b.cols())?;
        let product = self.gemm.multiply_into_known_finite(
            a,
            MatrixOp::Adjoint,
            a_finite,
            b,
            MatrixOp::Identity,
            b_finite,
            out,
        );
        ag.note(product.is_err());
        r.gemm("generalized_gram", a.cols(), b.cols(), a.rows());
        if let Some(g) = r.gemms.last_mut() {
            g.flops *= 4;
        }
        reduce_into(comm, out, &mut self.local, &mut self.all, ag)?;
        product?;
        r.seconds[1] += elapsed(t);
        Ok(())
    }
    /// Border update of a Hermitian projected matrix after an append (same
    /// arithmetic as the NC complex solver): `a` holds the extended basis,
    /// `b` the appended right-operand columns (SE for S_r, HE for H_r).
    #[allow(clippy::too_many_arguments)]
    fn border<K: Collective>(
        &mut self,
        comm: &K,
        ag: &mut Agreement,
        a: &Matrix,
        (b, b_finite): (&Matrix, bool),
        out: &mut Matrix,
        scratch: &mut Matrix,
        r: &mut Iteration,
    ) -> Result<(), SolverError> {
        let total = a.cols();
        let k = b.cols();
        let m = total - k;
        debug_assert_eq!((out.rows(), out.cols()), (m, m));
        self.gram(comm, ag, (a, true), (b, b_finite), scratch, r)?;
        out.reshape_within_capacity(total, total)?;
        let d = out.as_mut_slice();
        for j in (1..m).rev() {
            d.copy_within(j * m..(j + 1) * m, j * total);
        }
        for jj in 0..k {
            let j = m + jj;
            out.column_mut(j).copy_from_slice(scratch.column(jj));
            for i in 0..m {
                out[(j, i)] = out[(i, j)].conj();
            }
        }
        for j in m..total {
            out[(j, j)].im = 0.;
            for i in m..j {
                let z = (out[(i, j)] + out[(j, i)].conj()) * 0.5;
                out[(i, j)] = z;
                out[(j, i)] = z.conj();
            }
        }
        Ok(())
    }
    fn rotate(
        &mut self,
        ag: &mut Agreement,
        (a, a_finite): (&Matrix, bool),
        c: &Matrix,
        out: &mut Matrix,
        r: &mut Iteration,
    ) -> Result<(), SolverError> {
        out.resize_columns(c.cols())?;
        let product = self.gemm.multiply_into_known_finite(
            a,
            MatrixOp::Identity,
            a_finite,
            c,
            MatrixOp::Identity,
            false,
            out,
        );
        ag.note(product.is_err());
        r.gemm("generalized_rotate", a.rows(), c.cols(), a.cols());
        if let Some(g) = r.gemms.last_mut() {
            g.flops *= 4;
        }
        Ok(())
    }
}
fn hermitize(a: &mut Matrix) {
    for j in 0..a.cols() {
        a[(j, j)].im = 0.;
        for i in 0..j {
            let z = (a[(i, j)] + a[(j, i)].conj()) * 0.5;
            a[(i, j)] = z;
            a[(j, i)] = z.conj();
        }
    }
}
fn identity(a: &mut Matrix, n: usize) -> Result<(), SolverError> {
    a.reshape_within_capacity(n, n)?;
    a.as_mut_slice().fill(C::default());
    for i in 0..n {
        a[(i, i)] = C::new(1., 0.);
    }
    Ok(())
}
fn factor(
    f: &mut ComplexOverlapFactor,
    s: &Matrix,
    r: &mut Iteration,
) -> Result<bool, SolverError> {
    let t = clock(r.profile);
    let ok = f.factor(s, crate::real_davidson::PIVOT_RATIO_MIN)?;
    r.seconds[2] += elapsed(t);
    Ok(ok)
}
/// Reduced generalized eigenproblem `H_r c = theta S_r c` through the factor
/// of `S_r` (lowest `bands` pairs, `c^H S_r c = I`). Root placement solves on
/// rank 0 and broadcasts [flag, values, coefficients] (same as NC).
#[allow(clippy::too_many_arguments)]
fn eigen<K: Collective>(
    comm: &K,
    ag: &mut Agreement,
    f: &mut ComplexOverlapFactor,
    h: &Matrix,
    o: Options,
    r: &mut Iteration,
    values: &mut [f64],
    c: &mut Matrix,
    packed: &mut [f64],
    canonical: &mut [C],
) -> Result<(), SolverError> {
    let t = clock(o.profile);
    let root = o.placement == ReducedPlacement::Root;
    c.reshape_within_capacity(h.rows(), o.bands)?;
    let result = if !root || comm.rank() == 0 {
        r.backend_solves += 1;
        f.solve_lowest_into(h, values, c)
    } else {
        Ok(())
    };
    if root {
        debug_assert!(!ag.pending);
        let n = values.len();
        let len = 2 * c.as_slice().len();
        if comm.rank() == 0 {
            packed[0] = f64::from(result.is_err());
            packed[1..=n].copy_from_slice(values);
            for (p, z) in packed[1 + n..1 + n + len]
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(c.as_slice())
            {
                *p = [z.re, z.im];
            }
        }
        comm.bcast_f64(&mut packed[..1 + n + len], 0)
            .map_err(error)?;
        if packed[0] != 0. {
            return Err(error(DISAGREED));
        }
        values.copy_from_slice(&packed[1..=n]);
        for (z, p) in c
            .as_mut_slice()
            .iter_mut()
            .zip(packed[1 + n..1 + n + len].as_chunks::<2>().0)
        {
            *z = C::new(p[0], p[1]);
        }
    } else {
        agree(comm, result.is_err())?;
        result?;
    }
    if !canonical.is_empty() {
        crate::ref_davidson_complex::canonicalize_clusters(values, c, canonical);
    }
    r.reduced_solves += 1;
    r.reduced_order = h.rows();
    r.seconds[3] += elapsed(t);
    Ok(())
}
fn rows_matrix(rows: usize, capacity: usize) -> Result<Matrix, SolverError> {
    let mut a = Matrix::zeros(rows, 0)?;
    a.reserve_columns(capacity)?;
    Ok(a)
}
/// `Re(a^H b)` of two columns in the operation order of `norm_sqr` when
/// `b == a` (`re*re + im*im` per row, ascending rows).
fn real_dot(a: &[C], b: &[C]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.re * y.re + x.im * y.im)
        .sum()
}
/// Shifted-diagonal safety of the smooth denominator for one column: the
/// reference rule `sqrt_safe` evaluated on every row's shifted diagonal
/// (equal to the NC bounds test when `s_diag == 1`, by convexity).
fn column_safe(h_diag: &[f64], s_diag: &[f64], value: f64) -> bool {
    h_diag
        .iter()
        .zip(s_diag)
        .all(|(&d, &s)| ref_davidson::stream::sqrt_safe((d, d), value * s))
}

/// Generalized solve with S-metric Rayleigh-Ritz. `h_diag` and `s_diag` are
/// the local diagonals of H and S (preconditioner `d(h - theta s)`); `start`
/// need not be S-orthonormal but must span `bands` independent directions.
pub fn solve<K: Collective, O: DistributedGeneralizedComplexOperator>(
    comm: &K,
    operator: &mut O,
    start: &Matrix,
    h_diag: &[f64],
    s_diag: &[f64],
    o: Options,
) -> Result<Solution, SolverError> {
    let total_clock = clock(o.profile);
    let comm = &Counted::new(comm, o.profile);
    let mut ag = Agreement { pending: false };
    let n = o.bands;
    let dim = operator.global_len();
    let rows = operator.local_rows().len();
    let cap = ref_davidson::workspace::capacity(dim, n, o.capacity);
    let bad = n == 0
        || n > dim
        || cap < n.saturating_mul(2).min(dim)
        || o.occupied > n
        || o.max_iterations == 0
        || !o.threshold.is_finite()
        || o.threshold <= 0.
        || !o.band_threshold(n.saturating_sub(1)).is_finite()
        || o.residual_tolerance
            .is_some_and(|t| !t.is_finite() || t <= 0.0)
        || start.rows() != rows
        || start.cols() != n
        || h_diag.len() != rows
        || s_diag.len() != rows
        || start.validate_finite().is_err()
        || h_diag.iter().any(|x| !x.is_finite())
        || s_diag.iter().any(|x| !x.is_finite() || *x <= 0.);
    agree(comm, bad)?;
    let canonical_on =
        dft_numerics::switches::on(dft_numerics::switches::Id::REFSCF_CANONICAL_CLUSTER);
    let pool = match operator.worker_pool() {
        Some(p) => p,
        None => WorkerPool::new(1).map_err(error)?,
    };
    let threads = pool.workers_created().max(1);
    let mut products = Products {
        gemm: GemmWorkspace::with_pool(rows.max(cap), cap, threads, pool)?,
        local: vec![0.; 2 * cap * cap + cap + 1],
        all: vec![0.; 2 * cap * cap + cap + 1],
    };
    let mut f = ComplexOverlapFactor::with_capacity(cap)?;
    let mut trial = ComplexOverlapFactor::with_capacity(cap)?;
    let square = || Matrix::zeros(cap, cap);
    let (mut s, mut h, mut c) = (square()?, square()?, square()?);
    let (mut selected, mut transform, mut proj) = (square()?, square()?, square()?);
    let mut border = Matrix::zeros(cap, n)?;
    let row = || rows_matrix(rows, cap);
    let (mut v, mut hv, mut sv) = (row()?, row()?, row()?);
    let (mut x, mut hx, mut sx) = (row()?, row()?, row()?);
    let (mut q, mut hq, mut sq) = (row()?, row()?, row()?);
    let (mut e, mut he, mut se) = (
        rows_matrix(rows, n)?,
        rows_matrix(rows, n)?,
        rows_matrix(rows, n)?,
    );
    let mut canonical = if canonical_on {
        vec![C::default(); cap * n + n * n + n]
    } else {
        Vec::new()
    };
    v.replace_columns(start)?;
    let mut values = vec![0.; n];
    let mut old = vec![0.; n];
    let mut record = Record::new(o.max_iterations, cap, o.profile, o.placement);
    let t = clock(o.profile);
    hv.resize_columns(n)?;
    sv.resize_columns(n)?;
    let applied = operator.apply_h_and_s_block(comm, &v, &mut hv, &mut sv);
    ag.note(applied.is_err() || hv.validate_finite().is_err() || sv.validate_finite().is_err());
    record.setup.h_calls += 1;
    record.setup.h_columns += n;
    record.setup.seconds[0] += elapsed(t);
    products.gram(
        comm,
        &mut ag,
        (&v, true),
        (&sv, true),
        &mut s,
        &mut record.setup,
    )?;
    hermitize(&mut s);
    if !factor(&mut f, &s, &mut record.setup)? {
        return Err(error("generalized reference Davidson start is S-dependent"));
    }
    products.gram(
        comm,
        &mut ag,
        (&v, true),
        (&hv, true),
        &mut h,
        &mut record.setup,
    )?;
    hermitize(&mut h);
    eigen(
        comm,
        &mut ag,
        &mut f,
        &h,
        o,
        &mut record.setup,
        &mut values,
        &mut c,
        &mut products.local,
        &mut canonical,
    )?;
    record.setup.communication = comm.snapshot();
    let mut s_valid = n;
    let mut h_valid = n;
    let mut active: Vec<_> = (0..n).collect();
    let mut check_bands = Vec::with_capacity(o.residual_guard_count());
    let mut converged = vec![false; n];
    let mut changes = if o.profile {
        vec![vec![0.; n]; o.max_iterations]
    } else {
        Vec::new()
    };
    let mut history = if o.profile {
        vec![vec![[0.; 2]; n]; o.max_iterations]
    } else {
        Vec::new()
    };
    let mut contracted = false;
    let mut contractions = 0usize;
    let mut reset_disabled = false;
    let mut norms = vec![0.; n + 1];
    let mut sums = vec![0.; n + 1];
    let mut iterations = 0;
    for (step, r) in record.iterations.iter_mut().enumerate() {
        let before = comm.snapshot();
        let m = v.cols();
        r.basis_before = m;
        r.active_bands.extend_from_slice(&active);
        let t = clock(o.profile);
        selected.reshape_within_capacity(m, active.len())?;
        for (j, &b) in active.iter().enumerate() {
            selected.column_mut(j).copy_from_slice(c.column(b));
        }
        if contracted {
            for (dst, src) in [(&mut x, &v), (&mut hx, &hv), (&mut sx, &sv)] {
                dst.resize_columns(active.len())?;
                for (j, &band) in active.iter().enumerate() {
                    dst.column_mut(j).copy_from_slice(src.column(band));
                }
            }
        } else {
            products.rotate(&mut ag, (&v, true), &selected, &mut x, r)?;
            products.rotate(&mut ag, (&hv, true), &selected, &mut hx, r)?;
            products.rotate(&mut ag, (&sv, true), &selected, &mut sx, r)?;
        }
        contracted = false;
        e.resize_columns(active.len())?;
        norms[..active.len()].fill(0.);
        for (j, &b) in active.iter().enumerate() {
            let value = values[b];
            let safe = column_safe(h_diag, s_diag, value);
            let (hc, sc) = (hx.column(j), sx.column(j));
            let ec = e.column_mut(j);
            let mut acc = 0.;
            for i in 0..rows {
                let d = h_diag[i];
                let shift = value * s_diag[i];
                let denominator = if safe {
                    ref_davidson::stream::sqrt_denominator(d, shift)
                } else {
                    ref_davidson::preconditioner_denominator(d, shift)
                };
                let z = (hc[i] - value * sc[i]) / denominator;
                ec[i] = z;
                acc += z.norm_sqr();
            }
            norms[j] = acc;
        }
        ag.sum(comm, &mut norms, &mut sums, active.len())?;
        let drop_tol = o.residual_tolerance.map_or(DEPENDENCE_TOLERANCE, |tol| {
            DEPENDENCE_TOLERANCE
                .min(tol * 1.0e-3)
                .max(32.0 * f64::EPSILON)
        });
        let mut kept = 0;
        for (j, &norm2) in sums[..active.len()].iter().enumerate() {
            let norm = norm2.sqrt();
            if !norm.is_finite() {
                return Err(error("nonfinite generalized correction"));
            }
            if norm <= drop_tol {
                r.dropped_corrections += 1;
                continue;
            }
            for i in 0..rows {
                e[(i, kept)] = e[(i, j)] / norm;
            }
            kept += 1;
        }
        e.resize_columns(kept)?;
        r.seconds[4] += elapsed(t);
        let mut accepted = false;
        let mut extended = false;
        // Whether `se` holds S E of the current normalized block.
        let mut block_applied = false;
        if m + kept <= cap && kept > 0 {
            // H and S of the normalized block in one shared-projection pass.
            let t = clock(o.profile);
            he.resize_columns(kept)?;
            se.resize_columns(kept)?;
            let applied = operator.apply_h_and_s_block(comm, &e, &mut he, &mut se);
            ag.note(
                applied.is_err() || he.validate_finite().is_err() || se.validate_finite().is_err(),
            );
            r.h_calls += 1;
            r.h_columns += kept;
            r.seconds[0] += elapsed(t);
            block_applied = true;
            v.append_columns(&e)?;
            sv.append_columns(&se)?;
            let bordered = s_valid == m;
            if bordered {
                products.border(comm, &mut ag, &v, (&se, true), &mut s, &mut border, r)?;
            } else {
                products.gram(comm, &mut ag, (&v, true), (&sv, true), &mut s, r)?;
                hermitize(&mut s);
            }
            s_valid = m + kept;
            if bordered && f.order() == m {
                let t = clock(r.profile);
                accepted = f.extend(&s, crate::real_davidson::PIVOT_RATIO_MIN)?;
                r.seconds[2] += elapsed(t);
                extended = accepted;
            } else {
                accepted = factor(&mut trial, &s, r)?;
            }
        }
        if !accepted {
            let t = clock(o.profile);
            let child_seconds = r.seconds[1] + r.seconds[2];
            r.repairs += 1;
            h_valid = 0;
            v.resize_columns(m)?;
            sv.resize_columns(m)?;
            if !block_applied {
                // The block was not applied (no room): S E for the metric.
                se.resize_columns(e.cols())?;
                let applied = operator.apply_s_block(comm, &e, &mut se);
                ag.note(applied.is_err() || se.validate_finite().is_err());
            }
            // Whiten the old basis: Q = V T, HQ = HV T, SQ = SV T, so that
            // Q^H S Q = I; Ritz coordinates C = (SQ)^H X (Lean L2).
            products.rotate(&mut ag, (&v, false), &c, &mut x, r)?;
            f.basis_transform_into(&mut transform)?;
            products.rotate(&mut ag, (&v, false), &transform, &mut q, r)?;
            products.rotate(&mut ag, (&hv, false), &transform, &mut hq, r)?;
            products.rotate(&mut ag, (&sv, false), &transform, &mut sq, r)?;
            products.gram(comm, &mut ag, (&sq, false), (&x, false), &mut c, r)?;
            std::mem::swap(&mut v, &mut q);
            std::mem::swap(&mut hv, &mut hq);
            std::mem::swap(&mut sv, &mut sq);
            // Two-pass S-metric DGKS: Pi = (SV)^H E, E -= V Pi, SE -= SV Pi.
            for _ in 0..2 {
                products.gram(comm, &mut ag, (&sv, false), (&e, false), &mut proj, r)?;
                products.rotate(&mut ag, (&v, false), &proj, &mut x, r)?;
                products.rotate(&mut ag, (&sv, false), &proj, &mut sx, r)?;
                for (a, b) in e.as_mut_slice().iter_mut().zip(x.as_slice()) {
                    *a -= b;
                }
                for (a, b) in se.as_mut_slice().iter_mut().zip(sx.as_slice()) {
                    *a -= b;
                }
            }
            ag.flush(comm)?;
            // Two-pass S-metric MGS inside E, carrying S E linearly.
            let input = e.cols();
            kept = 0;
            for j in 0..input {
                for _ in 0..2 {
                    for a in 0..kept {
                        let z: C = (0..rows).map(|i| se[(i, a)].conj() * e[(i, j)]).sum();
                        let mut sum = [0.; 2];
                        comm.tree_sum_f64(&[z.re, z.im], &mut sum).map_err(error)?;
                        let z = C::new(sum[0], sum[1]);
                        for i in 0..rows {
                            let qa = e[(i, a)];
                            e[(i, j)] -= z * qa;
                            let sa = se[(i, a)];
                            se[(i, j)] -= z * sa;
                        }
                    }
                }
                let z = real_dot(se.column(j), e.column(j));
                let mut sum = [0.];
                comm.tree_sum_f64(&[z], &mut sum).map_err(error)?;
                let norm = sum[0].max(0.).sqrt();
                if norm <= DEPENDENCE_TOLERANCE || m + kept == cap {
                    r.dropped_corrections += 1;
                    continue;
                }
                for i in 0..rows {
                    e[(i, kept)] = e[(i, j)] / norm;
                    se[(i, kept)] = se[(i, j)] / norm;
                }
                kept += 1;
            }
            e.resize_columns(kept)?;
            // Fresh H E and S E of the repaired block (consistent operator
            // values for the metric; the linear S E served the MGS only).
            he.resize_columns(kept)?;
            se.resize_columns(kept)?;
            if kept > 0 {
                let t0 = clock(o.profile);
                let applied = operator.apply_h_and_s_block(comm, &e, &mut he, &mut se);
                ag.note(
                    applied.is_err()
                        || he.validate_finite().is_err()
                        || se.validate_finite().is_err(),
                );
                r.h_calls += 1;
                r.h_columns += kept;
                r.seconds[0] += elapsed(t0);
            }
            v.append_columns(&e)?;
            sv.append_columns(&se)?;
            products.gram(comm, &mut ag, (&v, false), (&sv, false), &mut s, r)?;
            hermitize(&mut s);
            s_valid = v.cols();
            accepted = factor(&mut trial, &s, r)?;
            if !accepted {
                return Err(error("generalized S metric remains dependent after repair"));
            }
            r.seconds[5] += (elapsed(t) - (r.seconds[1] + r.seconds[2] - child_seconds)).max(0.);
        }
        if !extended {
            std::mem::swap(&mut f, &mut trial);
        }
        old.copy_from_slice(&values);
        if kept > 0 {
            hv.append_columns(&he)?;
            if h_valid == v.cols() - kept {
                products.border(comm, &mut ag, &v, (&he, true), &mut h, &mut border, r)?;
            } else {
                products.gram(comm, &mut ag, (&v, true), (&hv, true), &mut h, r)?;
                hermitize(&mut h);
            }
            h_valid = v.cols();
            eigen(
                comm,
                &mut ag,
                &mut f,
                &h,
                o,
                r,
                &mut values,
                &mut c,
                &mut products.local,
                &mut canonical,
            )?;
        } else {
            r.reduced_order = m;
        }
        active.clear();
        check_bands.clear();
        if let Some(res_tol) = o.residual_tolerance {
            if o.profile {
                for i in 0..n {
                    let delta = (values[i] - old[i]).abs();
                    changes[step][i] = delta;
                    history[step][i] = [old[i], values[i]];
                }
            }
            products.rotate(&mut ag, (&sv, true), &c, &mut sx, r)?;
            products.rotate(&mut ag, (&hv, true), &c, &mut hx, r)?;
            for (j, &value) in values.iter().enumerate() {
                norms[j] = hx
                    .column(j)
                    .iter()
                    .zip(sx.column(j))
                    .map(|(a, b)| (a - value * b).norm_sqr())
                    .sum();
            }
            ag.sum(comm, &mut norms, &mut sums, n)?;
            for (i, flag) in converged.iter_mut().enumerate() {
                let res2 = sums[i];
                *flag = res2.is_finite() && res2 >= 0.0 && res2.sqrt() <= res_tol;
                if !*flag {
                    active.push(i);
                }
            }
            let req = o.occupied;
            if req > 0 && converged[..req].iter().all(|&v| v) {
                active.clear();
            }
        } else {
            for i in 0..n {
                let delta = (values[i] - old[i]).abs();
                converged[i] = delta < o.band_threshold(i);
                if converged[i] && o.occupied_residual_threshold(i).is_some() {
                    check_bands.push(i);
                }
                if !converged[i] {
                    active.push(i);
                }
                if o.profile {
                    changes[step][i] = delta;
                    history[step][i] = [old[i], values[i]];
                }
            }
            if !check_bands.is_empty() {
                let width = v.cols();
                selected.reshape_within_capacity(width, check_bands.len())?;
                for (j, &b) in check_bands.iter().enumerate() {
                    selected.column_mut(j).copy_from_slice(c.column(b));
                }
                products.rotate(&mut ag, (&sv, true), &selected, &mut sx, r)?;
                products.rotate(&mut ag, (&hv, true), &selected, &mut hx, r)?;
                for (j, &b) in check_bands.iter().enumerate() {
                    let value = values[b];
                    norms[j] = hx
                        .column(j)
                        .iter()
                        .zip(sx.column(j))
                        .map(|(a, b)| (a - value * b).norm_sqr())
                        .sum();
                }
                ag.sum(comm, &mut norms, &mut sums, check_bands.len())?;
                let mut demoted = false;
                for (j, &b) in check_bands.iter().enumerate() {
                    let r_tol = o
                        .occupied_residual_threshold(b)
                        .expect("checked band is occupied");
                    let res2 = sums[j];
                    if !res2.is_finite() || res2.sqrt() >= r_tol {
                        converged[b] = false;
                        demoted = true;
                    }
                }
                if demoted {
                    active.clear();
                    for (i, &flag) in converged.iter().enumerate() {
                        if !flag {
                            active.push(i);
                        }
                    }
                }
            }
        }
        r.unconverged = active.len();
        iterations = step + 1;
        if !active.is_empty()
            && kept > 0
            && iterations < o.max_iterations
            && v.cols() + active.len() > cap
        {
            let t = clock(o.profile);
            let child_seconds = r.seconds[1] + r.seconds[2];
            products.rotate(&mut ag, (&v, true), &c, &mut x, r)?;
            products.rotate(&mut ag, (&hv, true), &c, &mut hx, r)?;
            products.rotate(&mut ag, (&sv, true), &c, &mut sx, r)?;
            std::mem::swap(&mut v, &mut x);
            std::mem::swap(&mut hv, &mut hx);
            std::mem::swap(&mut sv, &mut sx);
            contractions += 1;
            contracted = true;
            identity(&mut c, n)?;
            let mut ideal = false;
            r.resets.attempts += 1;
            if reset_disabled {
                r.resets.disabled_refreshes += 1;
            } else if contractions.is_multiple_of(ref_davidson::ideal_reset::REFRESH_INTERVAL) {
                r.resets.periodic_refreshes += 1;
            } else {
                // S-metric norm guard <x_b|S|x_b> = 1 (design 6.2 step 6).
                for (j, norm) in norms[..n].iter_mut().enumerate() {
                    *norm = real_dot(sv.column(j), v.column(j));
                }
                ag.sum(comm, &mut norms, &mut sums, n)?;
                ideal = sums[..n].iter().all(|v| {
                    v.is_finite()
                        && (v - 1.).abs() <= ref_davidson::ideal_reset::ORTHOGONALITY_LIMIT
                });
                if ideal {
                    r.resets.ideal += 1;
                } else {
                    reset_disabled = true;
                    r.resets.guard_fallbacks += 1;
                }
            }
            if ideal {
                identity(&mut s, n)?;
                identity(&mut h, n)?;
                for j in 0..n {
                    h[(j, j)] = C::new(values[j], 0.);
                }
            } else {
                products.gram(comm, &mut ag, (&v, true), (&sv, true), &mut s, r)?;
                hermitize(&mut s);
                products.gram(comm, &mut ag, (&v, true), (&hv, true), &mut h, r)?;
                hermitize(&mut h);
                if !reset_disabled {
                    let mut defect = 0_f64;
                    for j in 0..n {
                        for i in 0..n {
                            defect = defect.max((s[(i, j)] - C::new(f64::from(i == j), 0.)).norm());
                        }
                    }
                    r.resets.max_measured_defect = defect;
                    if !defect.is_finite()
                        || defect > ref_davidson::ideal_reset::ORTHOGONALITY_LIMIT
                    {
                        reset_disabled = true;
                        r.resets.guard_fallbacks += 1;
                    }
                }
            }
            s_valid = n;
            h_valid = n;
            if !factor(&mut f, &s, r)? {
                return Err(error("generalized restart S metric is dependent"));
            }
            r.restarts += 1;
            r.seconds[6] += (elapsed(t) - (r.seconds[1] + r.seconds[2] - child_seconds)).max(0.);
        }
        r.communication = comm.snapshot().difference(before);
        if active.is_empty() || kept == 0 || iterations == o.max_iterations {
            break;
        }
    }
    record.iterations.truncate(iterations);
    changes.truncate(iterations);
    history.truncate(iterations);
    let t = clock(o.profile);
    products.rotate(&mut ag, (&v, true), &c, &mut x, &mut record.finish)?;
    products.rotate(&mut ag, (&hv, true), &c, &mut hx, &mut record.finish)?;
    products.rotate(&mut ag, (&sv, true), &c, &mut sx, &mut record.finish)?;
    ag.flush(comm)?;
    // Certification: S-orthonormality defect and global residual norms.
    products.gram(
        comm,
        &mut ag,
        (&x, true),
        (&sx, true),
        &mut s,
        &mut record.finish,
    )?;
    let mut defect = 0_f64;
    for j in 0..n {
        for i in 0..n {
            defect = defect.max((s[(i, j)] - C::new(f64::from(i == j), 0.)).norm());
        }
    }
    for (j, norm) in norms[..n].iter_mut().enumerate() {
        let value = values[j];
        *norm = hx
            .column(j)
            .iter()
            .zip(sx.column(j))
            .map(|(a, b)| (a - value * b).norm_sqr())
            .sum();
    }
    ag.sum(comm, &mut norms, &mut sums, n)?;
    let residual_norms: Vec<f64> = sums[..n].iter().map(|v| v.sqrt()).collect();
    record.finish.seconds[7] += elapsed(t);
    record.communication = comm.snapshot();
    record.total_seconds = elapsed(total_clock);
    record.summarize();
    let tight = |a: &Matrix| Matrix::new(a.rows(), a.cols(), a.as_slice().to_vec());
    Ok(Solution {
        eigenvalues: values,
        eigenvectors: tight(&x)?,
        hx: o.return_hx.then(|| tight(&hx)).transpose()?,
        sx: Some(tight(&sx)?),
        converged,
        residual_norms,
        s_orthonormality_defect: defect,
        ritz_changes_ha: changes,
        ritz_values_ha: history,
        band_thresholds_ha: (0..n).map(|i| o.band_threshold(i)).collect(),
        record,
    })
}
