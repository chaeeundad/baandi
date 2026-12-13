//! Complex, owned-row reference block Davidson. Gamma keeps its real solver.
//! Uses the reference Ritz-change/empty-band rules and Hermitian overlap metric.
//! All ranks process the same k point; there are no k-parallel pools here.
//!
//! GK3 (bit-identical): the workspace is kept per calling thread across
//! calls (k points, SCF maps) like the real path's row cache; error flags ride
//! as one extra element of the next numerical reduction (or the
//! reduced-eigenpair broadcast) instead of their own collectives; GEMM
//! operands already known finite are not rescanned.
//!
//! GK10 (rounding class): after an append the projected overlap and
//! Hamiltonian keep their leading block and only the border V^H E and V^H HE
//! is computed (one Gram product and one reduction each, (m + k) k instead of
//! (m + k)^2 entries). A repair rotates the basis and falls back to the full
//! recompute; restarts are unchanged.
//!
//! GK10B: the overlap Cholesky factor is extended over the appended columns
//! only when S was border-updated (`ComplexOverlapFactor::extend`, rounding
//! class); corrections are computed in one column pass with the
//! preconditioner branch hoisted per column (bit-identical).
//!
//! The rollback switches of these steps (CDAV_REUSE, CDAV_BORDER_GRAM,
//! CDAV_BORDER_FACTOR, CDAV_STREAM) were retired in CL1 (2026-11-27,
//! docs/performance/switch-retirement.md).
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
use std::{cell::RefCell, sync::Arc};

pub trait DistributedComplexOperator {
    fn global_len(&self) -> usize;
    fn local_rows(&self) -> &[usize];
    fn worker_pool(&self) -> Option<Arc<WorkerPool>> {
        None
    }
    /// Implementations agree local failures before entering later internal collectives.
    /// `out` has the shape of `x` and must be overwritten completely: its
    /// previous contents are unspecified (reused solver storage).
    fn apply_block<K: Collective>(
        &mut self,
        comm: &K,
        x: &Matrix,
        out: &mut Matrix,
    ) -> Result<(), SolverError>;
}
#[derive(Debug)]
pub struct Solution {
    pub eigenvalues: Vec<f64>,
    pub eigenvectors: Matrix,
    pub hx: Option<Matrix>,
    pub converged: Vec<bool>,
    pub ritz_changes_ha: Vec<Vec<f64>>,
    pub ritz_values_ha: Vec<Vec<[f64; 2]>>,
    pub band_thresholds_ha: Vec<f64>,
    pub record: Record,
}
fn error(e: impl std::fmt::Display) -> SolverError {
    SolverError::Application(e.to_string())
}
const DISAGREED: &str = "complex reference Davidson invalid input on a rank";
fn agree<K: Collective>(comm: &K, bad: bool) -> Result<(), SolverError> {
    let mut out = [0.];
    comm.tree_sum_f64(&[f64::from(bad)], &mut out)
        .map_err(error)?;
    if out[0] != 0. {
        return Err(error(DISAGREED));
    }
    Ok(())
}
/// Error-flag agreement. Unmerged (switch off) every local check is agreed at
/// once by its own collective. Merged, local failures accumulate and travel as
/// one extra element of the next numerical reduction or broadcast, which every
/// rank reaches with the same call sequence; no decision that differs between
/// ranks reads failed data before that collective. The data elements keep
/// their reduction association: the tree sum is element-wise.
struct Agreement {
    merge: bool,
    pending: bool,
}
impl Agreement {
    fn note<K: Collective>(&mut self, comm: &K, bad: bool) -> Result<(), SolverError> {
        if self.merge {
            self.pending |= bad;
            Ok(())
        } else {
            agree(comm, bad)
        }
    }
    /// A standalone agreement where no numerical collective follows.
    fn flush<K: Collective>(&mut self, comm: &K) -> Result<(), SolverError> {
        if self.merge {
            agree(comm, std::mem::take(&mut self.pending))
        } else {
            Ok(())
        }
    }
    /// Tree sum of `local[..len]` carrying the pending flag (merged only) in
    /// element `len`; `local` and `all` hold at least `len + 1` elements.
    fn sum<K: Collective>(
        &mut self,
        comm: &K,
        local: &mut [f64],
        all: &mut [f64],
        len: usize,
    ) -> Result<(), SolverError> {
        let total = if self.merge {
            local[len] = f64::from(std::mem::take(&mut self.pending));
            len + 1
        } else {
            len
        };
        comm.tree_sum_f64(&local[..total], &mut all[..total])
            .map_err(error)?;
        if total > len && all[len] != 0. {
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
#[cfg(test)]
fn reduce<K: Collective>(comm: &K, a: &mut Matrix) -> Result<(), SolverError> {
    let len = 2 * a.as_slice().len();
    let mut ag = Agreement {
        merge: false,
        pending: false,
    };
    reduce_into(comm, a, &mut vec![0.; len], &mut vec![0.; len], &mut ag)
}
struct Products {
    gemm: GemmWorkspace,
    local: Vec<f64>,
    all: Vec<f64>,
    /// Skip finite scans of operands flagged known finite (GK3 arm).
    skip_scans: bool,
}
impl Products {
    /// `a_finite`/`b_finite`: the operand was checked finite since its last
    /// mutation (see the invariant in `solve_with_initial_hx`).
    #[allow(clippy::too_many_arguments)]
    fn multiply(
        &mut self,
        a: &Matrix,
        oa: MatrixOp,
        a_finite: bool,
        b: &Matrix,
        ob: MatrixOp,
        b_finite: bool,
        out: &mut Matrix,
    ) -> Result<(), dft_numerics::linalg::LinalgError> {
        if self.skip_scans {
            self.gemm
                .multiply_into_known_finite(a, oa, a_finite, b, ob, b_finite, out)
        } else {
            self.gemm.multiply_into(a, oa, b, ob, out)
        }
    }
    #[allow(clippy::too_many_arguments)]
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
        let product = self.multiply(
            a,
            MatrixOp::Adjoint,
            a_finite,
            b,
            MatrixOp::Identity,
            b_finite,
            out,
        );
        ag.note(comm, product.is_err())?;
        r.gemm("complex_gram", a.cols(), b.cols(), a.rows());
        if let Some(g) = r.gemms.last_mut() {
            g.flops *= 4;
        }
        reduce_into(comm, out, &mut self.local, &mut self.all, ag)?;
        // Agreed above: a failed product on any rank already returned.
        product?;
        r.seconds[1] += elapsed(t);
        Ok(())
    }
    /// GK10 border update of a Hermitian projected matrix after an append.
    /// `out` holds the hermitized `m x m` projection of the leading `m`
    /// columns of `a` (compact, `m = a.cols() - b.cols()`); `b` holds the
    /// appended columns of the right operand (E for the overlap, HE for the
    /// Hamiltonian). One Gram product `a^H b` ((m + k) x k) and its one
    /// reduction give the new columns; the new rows are their adjoint and the
    /// new k x k corner is hermitized as the full recompute does. The leading
    /// block is kept bit for bit.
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
        merge_hermitian_border(out, scratch, m, k)
    }
    /// Local rotation; its failure flag is agreed by `ag` (at once when
    /// unmerged, else with the next collective).
    #[allow(clippy::too_many_arguments)]
    fn rotate<K: Collective>(
        &mut self,
        comm: &K,
        ag: &mut Agreement,
        (a, a_finite): (&Matrix, bool),
        c: &Matrix,
        out: &mut Matrix,
        r: &mut Iteration,
    ) -> Result<(), SolverError> {
        out.resize_columns(c.cols())?;
        let product = self.multiply(
            a,
            MatrixOp::Identity,
            a_finite,
            c,
            MatrixOp::Identity,
            false,
            out,
        );
        ag.note(comm, product.is_err())?;
        r.gemm("complex_rotate", a.rows(), c.cols(), a.cols());
        if let Some(g) = r.gemms.last_mut() {
            g.flops *= 4;
        }
        Ok(())
    }
}
/// Pure CPU decision/matrix helpers shared identically between host
/// [`solve_with_initial_hx`] and resident GPU [`solve_resident`].
fn merge_hermitian_border(
    out: &mut Matrix,
    scratch: &Matrix,
    m: usize,
    k: usize,
) -> Result<(), SolverError> {
    let total = m + k;
    out.reshape_within_capacity(total, total)?;
    let d = out.as_mut_slice();
    // Re-lay the kept m x m block with leading dimension `total`; moving
    // the last column first never overwrites an unmoved column.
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

fn select_active_coefficients(
    c: &Matrix,
    m: usize,
    active: &[usize],
    selected: &mut Matrix,
) -> Result<(), SolverError> {
    selected.reshape_within_capacity(m, active.len())?;
    for (j, &b) in active.iter().enumerate() {
        selected.column_mut(j).copy_from_slice(c.column(b));
    }
    Ok(())
}

fn compute_diagonal_bounds(diagonal: &[f64]) -> (f64, f64) {
    diagonal
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
            (lo.min(v), hi.max(v))
        })
}

#[allow(dead_code)]
fn preconditioner_safe_flags(bounds: (f64, f64), values: &[f64], active: &[usize]) -> Vec<u32> {
    active
        .iter()
        .map(|&b| u32::from(ref_davidson::stream::sqrt_safe(bounds, values[b])))
        .collect()
}

fn correction_drop_tolerance(o: Options) -> f64 {
    o.residual_tolerance.map_or(DEPENDENCE_TOLERANCE, |tol| {
        DEPENDENCE_TOLERANCE
            .min(tol * 1.0e-3)
            .max(32.0 * f64::EPSILON)
    })
}

fn select_surviving_corrections(
    norm_sq: &[f64],
    drop_tol: f64,
    r: &mut Iteration,
) -> Result<Vec<(usize, f64)>, SolverError> {
    let mut kept = Vec::with_capacity(norm_sq.len());
    for (j, &norm2) in norm_sq.iter().enumerate() {
        let norm = norm2.sqrt();
        if !norm.is_finite() {
            return Err(error("nonfinite complex correction"));
        }
        if norm <= drop_tol {
            r.dropped_corrections += 1;
            continue;
        }
        kept.push((j, norm));
    }
    Ok(kept)
}

fn record_ritz_profile(
    values: &[f64],
    old: &[f64],
    o: Options,
    step: usize,
    changes: &mut [Vec<f64>],
    history: &mut [Vec<[f64; 2]>],
) {
    if o.profile {
        for i in 0..values.len() {
            let delta = (values[i] - old[i]).abs();
            changes[step][i] = delta;
            history[step][i] = [old[i], values[i]];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn update_ritz_convergence_and_guard_checks(
    values: &[f64],
    old: &[f64],
    o: Options,
    step: usize,
    converged: &mut [bool],
    active: &mut Vec<usize>,
    check_bands: &mut Vec<usize>,
    changes: &mut [Vec<f64>],
    history: &mut [Vec<[f64; 2]>],
) {
    active.clear();
    check_bands.clear();
    for i in 0..values.len() {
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
}

fn apply_occupied_residual_guard(
    check_bands: &[usize],
    residual_norms_sq: &[f64],
    o: Options,
    converged: &mut [bool],
    active: &mut Vec<usize>,
) {
    let mut demoted = false;
    for (j, &b) in check_bands.iter().enumerate() {
        let r_tol = o
            .occupied_residual_threshold(b)
            .expect("checked band is occupied");
        let res2 = residual_norms_sq[j];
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

fn apply_residual_tolerance_convergence(
    residual_norms_sq: &[f64],
    res_tol: f64,
    occupied: usize,
    converged: &mut [bool],
    active: &mut Vec<usize>,
) {
    active.clear();
    for (i, flag) in converged.iter_mut().enumerate() {
        let res2 = residual_norms_sq[i];
        *flag = res2.is_finite() && res2 >= 0.0 && res2.sqrt() <= res_tol;
        if !*flag {
            active.push(i);
        }
    }
    if occupied > 0 && converged[..occupied].iter().all(|&v| v) {
        active.clear();
    }
}

fn should_restart(
    active_len: usize,
    kept: usize,
    iterations: usize,
    max_iterations: usize,
    basis_cols: usize,
    cap: usize,
) -> bool {
    active_len > 0 && kept > 0 && iterations < max_iterations && basis_cols + active_len > cap
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IdealResetAction {
    Disabled,
    PeriodicRefresh,
    CheckNorms,
}

fn decide_ideal_reset(
    contractions: usize,
    reset_disabled: bool,
    r: &mut Iteration,
) -> IdealResetAction {
    r.resets.attempts += 1;
    if reset_disabled {
        r.resets.disabled_refreshes += 1;
        IdealResetAction::Disabled
    } else if contractions.is_multiple_of(ref_davidson::ideal_reset::REFRESH_INTERVAL) {
        r.resets.periodic_refreshes += 1;
        IdealResetAction::PeriodicRefresh
    } else {
        IdealResetAction::CheckNorms
    }
}

fn assess_ideal_reset_norms(
    norms_sq: &[f64],
    reset_disabled: &mut bool,
    r: &mut Iteration,
) -> bool {
    let ideal = norms_sq
        .iter()
        .all(|v| v.is_finite() && (v - 1.).abs() <= ref_davidson::ideal_reset::ORTHOGONALITY_LIMIT);
    if ideal {
        r.resets.ideal += 1;
    } else {
        *reset_disabled = true;
        r.resets.guard_fallbacks += 1;
    }
    ideal
}

fn fill_ideal_restart_matrices(
    s: &mut Matrix,
    h: &mut Matrix,
    values: &[f64],
    n: usize,
) -> Result<(), SolverError> {
    identity(s, n)?;
    identity(h, n)?;
    for j in 0..n {
        h[(j, j)] = C::new(values[j], 0.);
    }
    Ok(())
}

fn assess_measured_restart_orthogonality(
    s: &Matrix,
    n: usize,
    reset_disabled: &mut bool,
    r: &mut Iteration,
) {
    if *reset_disabled {
        return;
    }
    let mut defect = 0_f64;
    for j in 0..n {
        for i in 0..n {
            defect = defect.max((s[(i, j)] - C::new(f64::from(i == j), 0.)).norm());
        }
    }
    r.resets.max_measured_defect = defect;
    if !defect.is_finite() || defect > ref_davidson::ideal_reset::ORTHOGONALITY_LIMIT {
        *reset_disabled = true;
        r.resets.guard_fallbacks += 1;
    }
}

#[allow(dead_code)]
fn solve_single_rank_reduced_eigen(
    f: &mut ComplexOverlapFactor,
    h: &Matrix,
    o: Options,
    r: &mut Iteration,
    values: &mut [f64],
    c: &mut Matrix,
    canonical: &mut [C],
) -> Result<(), SolverError> {
    let t = clock(o.profile);
    c.reshape_within_capacity(h.rows(), o.bands)?;
    r.backend_solves += 1;
    f.solve_lowest_into(h, values, c)?;
    if !canonical.is_empty() {
        canonicalize_clusters(values, c, canonical);
    }
    r.reduced_solves += 1;
    r.reduced_order = h.rows();
    r.seconds[3] += elapsed(t);
    Ok(())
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
    if root && ag.merge {
        // Every caller reaches here right after a fused reduction, so no
        // flag is pending; only rank 0 can fail and its flag leads the one
        // broadcast of [flag, values, coefficients] (copies, identical bits).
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
        if root {
            comm.bcast_f64(values, 0).map_err(error)?;
            let len = 2 * c.as_slice().len();
            for (p, z) in packed[..len]
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(c.as_slice())
            {
                *p = [z.re, z.im];
            }
            comm.bcast_f64(&mut packed[..len], 0).map_err(error)?;
            for (z, p) in c
                .as_mut_slice()
                .iter_mut()
                .zip(packed[..len].as_chunks::<2>().0)
            {
                *z = C::new(p[0], p[1]);
            }
        }
    }
    if !canonical.is_empty() {
        canonicalize_clusters(values, c, canonical);
    }
    r.reduced_solves += 1;
    r.reduced_order = h.rows();
    r.seconds[3] += elapsed(t);
    Ok(())
}
/// Choose a deterministic basis of a roundoff-degenerate Ritz cluster by
/// projecting ordered coordinate axes into its coefficient subspace. The
/// cluster transformation is unitary even for a generalized overlap metric.
/// Scratch is allocated by the caller before the Davidson iteration loop.
pub fn canonicalize_clusters(values: &[f64], c: &mut Matrix, scratch: &mut [C]) {
    let scale = values.iter().map(|v| v.abs()).fold(0., f64::max);
    let tolerance = 64. * f64::EPSILON * scale;
    let mut first = 0;
    while first < values.len() {
        let mut end = first + 1;
        while end < values.len() && values[end] - values[first] <= tolerance {
            end += 1;
        }
        let k = end - first;
        if k > 1 {
            let rows = c.rows();
            let (old, rest) = scratch.split_at_mut(rows * k);
            let (rotation, work) = rest.split_at_mut(k * k);
            for j in 0..k {
                old[j * rows..(j + 1) * rows].copy_from_slice(c.column(first + j));
            }
            let mut kept = 0;
            for row in 0..rows {
                for j in 0..k {
                    work[j] = old[j * rows + row].conj();
                }
                for _ in 0..2 {
                    for j in 0..kept {
                        let dot: C = (0..k).map(|i| rotation[j * k + i].conj() * work[i]).sum();
                        for i in 0..k {
                            work[i] -= dot * rotation[j * k + i];
                        }
                    }
                }
                let norm = work[..k].iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
                if norm <= 64. * f64::EPSILON {
                    continue;
                }
                for i in 0..k {
                    rotation[kept * k + i] = work[i] / norm;
                }
                kept += 1;
                if kept == k {
                    break;
                }
            }
            if kept == k {
                for j in 0..k {
                    for row in 0..rows {
                        c[(row, first + j)] = (0..k)
                            .map(|i| old[i * rows + row] * rotation[j * k + i])
                            .sum();
                    }
                }
            }
        }
        first = end;
    }
}
/// All per-call storage of one solve. Numerical content never carries over
/// between calls: every matrix is (re)shaped and completely written before it
/// is read, the factors are refactored, and the operator overwrites its
/// output. Only allocations (and their pages) are reused.
struct Workspace {
    cap: usize,
    n: usize,
    /// Rows reserved in the row matrices (largest local row count seen).
    rows: usize,
    long: usize,
    threads: usize,
    /// `None`: the solver's own one-worker pool (operator without a pool).
    pool: Option<Arc<WorkerPool>>,
    canonical_on: bool,
    products: Products,
    f: ComplexOverlapFactor,
    trial: ComplexOverlapFactor,
    s: Matrix,
    h: Matrix,
    c: Matrix,
    selected: Matrix,
    transform: Matrix,
    proj: Matrix,
    q: Matrix,
    hq: Matrix,
    v: Matrix,
    hv: Matrix,
    x: Matrix,
    hx: Matrix,
    e: Matrix,
    he: Matrix,
    /// GK10 border product ((m + k) x k, k <= n).
    border: Matrix,
    canonical: Vec<C>,
}
thread_local! {
    static CACHE: RefCell<Option<Workspace>> = const { RefCell::new(None) };
}
/// Drop this thread's kept complex workspace (run end, before delivery).
pub(crate) fn release_workspace() {
    CACHE.with(|slot| *slot.borrow_mut() = None);
}
fn rows_matrix(rows: usize, capacity: usize) -> Result<Matrix, SolverError> {
    // Reserved, not zeroed: callers shape and write before reading.
    let mut a = Matrix::zeros(rows, 0)?;
    a.reserve_columns(capacity)?;
    Ok(a)
}
/// Product workspace with its identity key: (workspace, long, threads, pool).
type GemmParts = (GemmWorkspace, usize, usize, Option<Arc<WorkerPool>>);
fn gemm_for(
    rows: usize,
    cap: usize,
    pool: Option<Arc<WorkerPool>>,
) -> Result<GemmParts, SolverError> {
    let run = match &pool {
        Some(p) => p.clone(),
        None => WorkerPool::new(1).map_err(error)?,
    };
    let long = rows.max(cap);
    let threads = run.workers_created().max(1);
    Ok((
        GemmWorkspace::with_pool(long, cap, threads, run)?,
        long,
        threads,
        pool,
    ))
}
impl Workspace {
    fn new(
        rows: usize,
        n: usize,
        cap: usize,
        pool: Option<Arc<WorkerPool>>,
        canonical_on: bool,
    ) -> Result<Self, SolverError> {
        let (gemm, long, threads, pool) = gemm_for(rows, cap, pool)?;
        let s = Matrix::zeros(cap, cap)?;
        Ok(Self {
            cap,
            n,
            rows,
            long,
            threads,
            pool,
            canonical_on,
            // Gram (2 cap^2 + flag) and root broadcast (flag + n + 2 cap n).
            products: Products {
                gemm,
                local: vec![0.; 2 * cap * cap + cap + 1],
                all: vec![0.; 2 * cap * cap + cap + 1],
                skip_scans: false,
            },
            f: ComplexOverlapFactor::with_capacity(cap)?,
            trial: ComplexOverlapFactor::with_capacity(cap)?,
            h: s.clone(),
            c: s.clone(),
            selected: s.clone(),
            transform: s.clone(),
            proj: s.clone(),
            s,
            q: rows_matrix(rows, cap)?,
            hq: rows_matrix(rows, cap)?,
            v: rows_matrix(rows, cap)?,
            hv: rows_matrix(rows, cap)?,
            x: rows_matrix(rows, cap)?,
            hx: rows_matrix(rows, cap)?,
            e: rows_matrix(rows, n)?,
            he: rows_matrix(rows, n)?,
            border: Matrix::zeros(cap, n)?,
            canonical: if canonical_on {
                vec![C::default(); cap * n + n * n + n]
            } else {
                Vec::new()
            },
        })
    }
    /// Take this thread's kept workspace when it serves the request, else
    /// build one (rows grow monotonically so a k loop settles after one map).
    fn take(
        rows: usize,
        n: usize,
        cap: usize,
        pool: Option<Arc<WorkerPool>>,
        canonical_on: bool,
    ) -> Result<Self, SolverError> {
        let kept = CACHE.with(|slot| slot.borrow_mut().take());
        let Some(mut w) = kept else {
            return Self::new(rows, n, cap, pool, canonical_on);
        };
        if w.cap != cap || w.n != n || w.canonical_on != canonical_on || rows > w.rows {
            let rows = rows.max(if w.cap == cap && w.n == n { w.rows } else { 0 });
            drop(w);
            return Self::new(rows, n, cap, pool, canonical_on);
        }
        let same_pool = match (&w.pool, &pool) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        let threads = pool
            .as_ref()
            .map_or(w.threads, |p| p.workers_created().max(1));
        if !same_pool || threads != w.threads || w.long < rows.max(cap) {
            // Tile/scheduling identity: rebuild only the product workspace.
            let (gemm, long, threads, pool) = gemm_for(w.rows, cap, pool)?;
            w.products.gemm = gemm;
            w.long = long;
            w.threads = threads;
            w.pool = pool;
        }
        Ok(w)
    }
}

pub fn solve<K: Collective, O: DistributedComplexOperator>(
    comm: &K,
    operator: &mut O,
    start: &Matrix,
    diagonal: &[f64],
    options: Options,
) -> Result<Solution, SolverError> {
    solve_with_initial_hx(comm, operator, start, diagonal, options, None)
}
pub fn solve_with_initial_hx<K: Collective, O: DistributedComplexOperator>(
    comm: &K,
    operator: &mut O,
    start: &Matrix,
    diagonal: &[f64],
    o: Options,
    initial_hx: Option<&Matrix>,
) -> Result<Solution, SolverError> {
    let total = clock(o.profile);
    let comm = &Counted::new(comm, o.profile);
    // GK3 (kept workspace, merged agreements, skipped scans), GK10 (border
    // Gram), GK10B (bordered factor, streamed corrections) are the only path
    // since CL1 (2026-11-27); their former rollback switches CDAV_REUSE,
    // CDAV_BORDER_GRAM, CDAV_BORDER_FACTOR and CDAV_STREAM were retired.
    let mut ag = Agreement {
        merge: true,
        pending: false,
    };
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
        || diagonal.len() != rows
        || start.validate_finite().is_err()
        || diagonal.iter().any(|x| !x.is_finite())
        || initial_hx
            .is_some_and(|x| x.rows() != rows || x.cols() != n || x.validate_finite().is_err());
    let has = f64::from(initial_hx.is_some());
    {
        // Input agreement and the initial-HX presence count in one sum.
        let mut out = [0.; 2];
        comm.tree_sum_f64(&[f64::from(bad), has], &mut out)
            .map_err(error)?;
        if out[0] != 0. {
            return Err(error(DISAGREED));
        }
        if out[1] != 0. && out[1] != comm.size() as f64 {
            return Err(error("complex initial HX differs across ranks"));
        }
    }
    let canonical_on =
        dft_numerics::switches::on(dft_numerics::switches::Id::REFSCF_CANONICAL_CLUSTER);
    let mut w = Workspace::take(rows, n, cap, operator.worker_pool(), canonical_on)?;
    w.products.skip_scans = true;
    let Workspace {
        products,
        f,
        trial,
        s,
        h,
        c,
        selected,
        transform,
        proj,
        q,
        hq,
        v,
        hv,
        x,
        hx,
        e,
        he,
        border,
        canonical,
        ..
    } = &mut w;
    for a in [&mut *q, &mut *hq, &mut *x, &mut *hx] {
        a.reshape_within_capacity(rows, 0)?;
    }
    for a in [&mut *v, &mut *hv, &mut *e, &mut *he] {
        a.reshape_within_capacity(rows, 0)?;
    }
    // Finite-operand invariant (GK3): at every product below, V and HV were
    // checked finite since their last mutation: START and HV by the input
    // agreement or the operator check, appended corrections by their finite
    // agreed norms (|e_ij| <= norm), appended HE by its explicit check,
    // rotated/repaired bases as validated product outputs or by a scanned
    // Gram. Small coefficient operands are always scanned.
    v.replace_columns(start)?;
    let mut values = vec![0.; n];
    let mut old = vec![0.; n];
    let mut record = Record::new(o.max_iterations, cap, o.profile, o.placement);
    let t = clock(o.profile);
    if let Some(h) = initial_hx {
        hv.replace_columns(h)?;
    } else {
        hv.resize_columns(n)?;
        let applied = operator.apply_block(comm, v, hv);
        ag.note(comm, applied.is_err() || hv.validate_finite().is_err())?;
        if !ag.merge {
            applied?;
        }
        record.setup.h_calls += 1;
        record.setup.h_columns += n;
    }
    record.setup.seconds[0] += elapsed(t);
    products.gram(comm, &mut ag, (v, true), (v, true), s, &mut record.setup)?;
    hermitize(s);
    if !factor(f, s, &mut record.setup)? {
        return Err(error(
            "complex reference Davidson start is numerically dependent",
        ));
    }
    products.gram(comm, &mut ag, (v, true), (hv, true), h, &mut record.setup)?;
    hermitize(h);
    eigen(
        comm,
        &mut ag,
        f,
        h,
        o,
        &mut record.setup,
        &mut values,
        c,
        &mut products.local,
        canonical,
    )?;
    record.setup.communication = comm.snapshot();
    // GK10: leading basis columns whose projections S and H currently hold
    // (0: stale, e.g. after a repair rotated the basis). A border update is
    // used only when the whole previous basis is covered.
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
    let bounds = compute_diagonal_bounds(diagonal);
    let mut contracted = false;
    let mut contractions = 0usize;
    let mut reset_disabled = false;
    // One spare element for a fused agreement flag.
    let mut norms = vec![0.; n + 1];
    let mut sums = vec![0.; n + 1];
    let mut iterations = 0;
    for (step, r) in record.iterations.iter_mut().enumerate() {
        let before = comm.snapshot();
        let m = v.cols();
        r.basis_before = m;
        r.active_bands.extend_from_slice(&active);
        let t = clock(o.profile);
        select_active_coefficients(c, m, &active, selected)?;
        if contracted {
            x.resize_columns(active.len())?;
            hx.resize_columns(active.len())?;
            for (j, &band) in active.iter().enumerate() {
                x.column_mut(j).copy_from_slice(v.column(band));
                hx.column_mut(j).copy_from_slice(hv.column(band));
            }
        } else {
            products.rotate(comm, &mut ag, (v, true), selected, x, r)?;
            products.rotate(comm, &mut ag, (hv, true), selected, hx, r)?;
        }
        contracted = false;
        e.resize_columns(active.len())?;
        norms[..active.len()].fill(0.);
        // GK10B: the preconditioner branch depends on the column only; one
        // streamed pass per column with an ascending accumulation.
        for (j, &b) in active.iter().enumerate() {
            let value = values[b];
            let safe = ref_davidson::stream::sqrt_safe(bounds, value);
            let (xc, hc) = (x.column(j), hx.column(j));
            let ec = e.column_mut(j);
            let mut acc = 0.;
            for i in 0..rows {
                let d = diagonal[i];
                let denominator = if safe {
                    ref_davidson::stream::sqrt_denominator(d, value)
                } else {
                    ref_davidson::preconditioner_denominator(d, value)
                };
                let z = (hc[i] - value * xc[i]) / denominator;
                ec[i] = z;
                acc += z.norm_sqr();
            }
            norms[j] = acc;
        }
        ag.sum(comm, &mut norms, &mut sums, active.len())?;
        let surviving =
            select_surviving_corrections(&sums[..active.len()], correction_drop_tolerance(o), r)?;
        let mut kept = 0;
        for (j, norm) in surviving {
            for i in 0..rows {
                e[(i, kept)] = e[(i, j)] / norm;
            }
            kept += 1;
        }
        e.resize_columns(kept)?;
        r.seconds[4] += elapsed(t);
        // Try the complete normalized correction block, then repair only if
        // its metric is dependent or the full physical space has been reached.
        let mut accepted = false;
        // GK10B: the factor `f` was extended in place (no swap with `trial`).
        let mut extended = false;
        if m + kept <= cap && kept > 0 {
            v.append_columns(e)?;
            let bordered = s_valid == m;
            if bordered {
                products.border(comm, &mut ag, v, (e, true), s, border, r)?;
            } else {
                products.gram(comm, &mut ag, (v, true), (v, true), s, r)?;
                hermitize(s);
            }
            s_valid = m + kept;
            if bordered && f.order() == m {
                // Bordered Cholesky: the leading block of S is kept bit for
                // bit by the border update, so the factor of the previous
                // basis stays valid and only the new columns are factored.
                // On rejection `f` still factors the old basis (repair).
                let t = clock(r.profile);
                accepted = f.extend(s, crate::real_davidson::PIVOT_RATIO_MIN)?;
                r.seconds[2] += elapsed(t);
                extended = accepted;
            } else {
                accepted = factor(trial, s, r)?;
            }
        }
        if !accepted {
            let t = clock(o.profile);
            let child_seconds = r.seconds[1] + r.seconds[2];
            r.repairs += 1;
            // The repair rotates the old basis: H goes stale (S is recomputed
            // in full below).
            h_valid = 0;
            v.resize_columns(m)?;
            // Whiten the OLD basis and HV without reapplying H. Preserve the
            // physical Ritz block through a freshly measured coordinate map.
            // The rare repair path scans every operand.
            products.rotate(comm, &mut ag, (v, false), c, x, r)?;
            f.basis_transform_into(transform)?;
            products.rotate(comm, &mut ag, (v, false), transform, q, r)?;
            products.rotate(comm, &mut ag, (hv, false), transform, hq, r)?;
            products.gram(comm, &mut ag, (q, false), (x, false), c, r)?;
            std::mem::swap(v, q);
            std::mem::swap(hv, hq);
            for _ in 0..2 {
                products.gram(comm, &mut ag, (v, false), (e, false), proj, r)?;
                products.rotate(comm, &mut ag, (v, false), proj, x, r)?;
                for (a, b) in e.as_mut_slice().iter_mut().zip(x.as_slice()) {
                    *a -= b;
                }
            }
            ag.flush(comm)?;
            let input = e.cols();
            kept = 0;
            for j in 0..input {
                for _ in 0..2 {
                    for a in 0..kept {
                        let z: C = (0..rows).map(|i| e[(i, a)].conj() * e[(i, j)]).sum();
                        let mut sum = [0.; 2];
                        comm.tree_sum_f64(&[z.re, z.im], &mut sum).map_err(error)?;
                        let z = C::new(sum[0], sum[1]);
                        for i in 0..rows {
                            let q = e[(i, a)];
                            e[(i, j)] -= z * q;
                        }
                    }
                }
                let z: f64 = e.column(j).iter().map(|z| z.norm_sqr()).sum();
                let mut sum = [0.];
                comm.tree_sum_f64(&[z], &mut sum).map_err(error)?;
                let norm = sum[0].sqrt();
                if norm <= DEPENDENCE_TOLERANCE || m + kept == cap {
                    r.dropped_corrections += 1;
                    continue;
                }
                for i in 0..rows {
                    e[(i, kept)] = e[(i, j)] / norm;
                }
                kept += 1;
            }
            e.resize_columns(kept)?;
            v.append_columns(e)?;
            // Scanned: establishes the invariant for the repaired basis.
            products.gram(comm, &mut ag, (v, false), (v, false), s, r)?;
            hermitize(s);
            s_valid = v.cols();
            accepted = factor(trial, s, r)?;
            if !accepted {
                return Err(error("complex overlap remains dependent after repair"));
            }
            r.seconds[5] += (elapsed(t) - (r.seconds[1] + r.seconds[2] - child_seconds)).max(0.);
        }
        if !extended {
            std::mem::swap(f, trial);
        }
        old.copy_from_slice(&values);
        if kept > 0 {
            let t = clock(o.profile);
            he.resize_columns(kept)?;
            let applied = operator.apply_block(comm, e, he);
            ag.note(comm, applied.is_err() || he.validate_finite().is_err())?;
            if !ag.merge {
                applied?;
            }
            r.h_calls += 1;
            r.h_columns += kept;
            r.seconds[0] += elapsed(t);
            hv.append_columns(he)?;
            if h_valid == v.cols() - kept {
                products.border(comm, &mut ag, v, (he, true), h, border, r)?;
            } else {
                products.gram(comm, &mut ag, (v, true), (hv, true), h, r)?;
                hermitize(h);
            }
            h_valid = v.cols();
            eigen(
                comm,
                &mut ag,
                f,
                h,
                o,
                r,
                &mut values,
                c,
                &mut products.local,
                canonical,
            )?;
        } else {
            r.reduced_order = m;
        }
        if let Some(res_tol) = o.residual_tolerance {
            check_bands.clear();
            record_ritz_profile(&values, &old, o, step, &mut changes, &mut history);
            products.rotate(comm, &mut ag, (v, true), c, x, r)?;
            products.rotate(comm, &mut ag, (hv, true), c, hx, r)?;
            for (j, &value) in values.iter().enumerate() {
                norms[j] = hx
                    .column(j)
                    .iter()
                    .zip(x.column(j))
                    .map(|(a, b)| (a - value * b).norm_sqr())
                    .sum();
            }
            ag.sum(comm, &mut norms, &mut sums, n)?;
            apply_residual_tolerance_convergence(
                &sums[..n],
                res_tol,
                o.occupied,
                &mut converged,
                &mut active,
            );
        } else {
            update_ritz_convergence_and_guard_checks(
                &values,
                &old,
                o,
                step,
                &mut converged,
                &mut active,
                &mut check_bands,
                &mut changes,
                &mut history,
            );
            if !check_bands.is_empty() {
                let width = v.cols();
                select_active_coefficients(c, width, &check_bands, selected)?;
                products.rotate(comm, &mut ag, (v, true), selected, x, r)?;
                products.rotate(comm, &mut ag, (hv, true), selected, hx, r)?;
                for (j, &b) in check_bands.iter().enumerate() {
                    let value = values[b];
                    norms[j] = hx
                        .column(j)
                        .iter()
                        .zip(x.column(j))
                        .map(|(a, b)| (a - value * b).norm_sqr())
                        .sum();
                }
                ag.sum(comm, &mut norms, &mut sums, check_bands.len())?;
                apply_occupied_residual_guard(
                    &check_bands,
                    &sums[..check_bands.len()],
                    o,
                    &mut converged,
                    &mut active,
                );
            }
        }
        r.unconverged = active.len();
        iterations = step + 1;
        if should_restart(
            active.len(),
            kept,
            iterations,
            o.max_iterations,
            v.cols(),
            cap,
        ) {
            let t = clock(o.profile);
            let child_seconds = r.seconds[1] + r.seconds[2];
            products.rotate(comm, &mut ag, (v, true), c, x, r)?;
            products.rotate(comm, &mut ag, (hv, true), c, hx, r)?;
            {
                std::mem::swap(v, x);
                std::mem::swap(hv, hx);
            }
            contractions += 1;
            contracted = true;
            identity(c, n)?;
            let ideal = match decide_ideal_reset(contractions, reset_disabled, r) {
                IdealResetAction::Disabled | IdealResetAction::PeriodicRefresh => false,
                IdealResetAction::CheckNorms => {
                    for (j, norm) in norms[..n].iter_mut().enumerate() {
                        *norm = v.column(j).iter().map(|z| z.norm_sqr()).sum();
                    }
                    ag.sum(comm, &mut norms, &mut sums, n)?;
                    assess_ideal_reset_norms(&sums[..n], &mut reset_disabled, r)
                }
            };
            if ideal {
                fill_ideal_restart_matrices(s, h, &values, n)?;
            } else {
                products.gram(comm, &mut ag, (v, true), (v, true), s, r)?;
                hermitize(s);
                products.gram(comm, &mut ag, (v, true), (hv, true), h, r)?;
                hermitize(h);
                assess_measured_restart_orthogonality(s, n, &mut reset_disabled, r);
            }
            s_valid = n;
            h_valid = n;
            if !factor(f, s, r)? {
                return Err(error("complex restart metric is dependent"));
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
    products.rotate(comm, &mut ag, (v, true), c, x, &mut record.finish)?;
    if o.return_hx {
        products.rotate(comm, &mut ag, (hv, true), c, hx, &mut record.finish)?;
    }
    ag.flush(comm)?;
    record.finish.seconds[7] += elapsed(t);
    record.communication = comm.snapshot();
    record.total_seconds = elapsed(total);
    record.summarize();
    let (eigenvectors, returned_hx) = {
        // Tight copies; the capacity-wide storage stays with the thread.
        let tight = |a: &Matrix| Matrix::new(a.rows(), a.cols(), a.as_slice().to_vec());
        let pair = (tight(x)?, o.return_hx.then(|| tight(hx)).transpose()?);
        CACHE.with(|slot| *slot.borrow_mut() = Some(w));
        pair
    };
    Ok(Solution {
        eigenvalues: values,
        eigenvectors,
        hx: returned_hx,
        converged,
        ritz_changes_ha: changes,
        ritz_values_ha: history,
        band_thresholds_ha: (0..n).map(|i| o.band_threshold(i)).collect(),
        record,
    })
}

/// Exact Davidson subspace capacity matching `ref_davidson::workspace::capacity`.
#[cfg(feature = "cuda")]
pub fn resident_capacity(dim: usize, bands: usize, requested: usize) -> usize {
    ref_davidson::workspace::capacity(dim, bands, requested)
}

/// Neutral resident-GPU complex Bloch operator trait (P1.c).
///
/// Uses only `dft_numerics::cuda_backend` neutral handles (zero raw CUDA
/// pointers). Keeps `V, HV, C, HC` resident on GPU and transfers only `O(m^2)`
/// projected matrices to CPU for the existing `ComplexOverlapFactor` Ritz solve.
#[cfg(feature = "cuda")]
pub trait ResidentComplexOperator {
    fn global_len(&self) -> usize;
    fn local_rows_len(&self) -> usize;
    fn session_mut(&mut self) -> &mut dft_numerics::cuda_backend::Session;
    /// Apply H to `x[:, x_col_offset..x_col_offset+cols]`, completely
    /// overwriting `out[:, out_col_offset..out_col_offset+cols]`.
    fn apply_block_resident(
        &mut self,
        x: &dft_numerics::cuda_backend::DeviceComplexMatrix,
        x_col_offset: usize,
        cols: usize,
        out: &mut dft_numerics::cuda_backend::DeviceComplexMatrix,
        out_col_offset: usize,
    ) -> Result<(), SolverError>;
}

/// Metadata and Ritz values returned by [`solve_resident`]; the converged
/// eigenvectors and optional `H X` remain resident on the device.
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub struct ResidentSolution {
    pub eigenvalues: Vec<f64>,
    pub converged: Vec<bool>,
    pub ritz_changes_ha: Vec<Vec<f64>>,
    pub ritz_values_ha: Vec<Vec<[f64; 2]>>,
    pub band_thresholds_ha: Vec<f64>,
    pub record: Record,
}

/// Preallocated device + host workspace for [`solve_resident`] at a fixed
/// `(rows, bands, cap)` shape. Reused across SCF maps and k-points with the
/// same `rows` so inner iterations allocate zero device memory.
#[cfg(feature = "cuda")]
pub struct ResidentWorkspace {
    rows: usize,
    n: usize,
    cap: usize,
    v: dft_numerics::cuda_backend::DeviceComplexMatrix,
    hv: dft_numerics::cuda_backend::DeviceComplexMatrix,
    x: dft_numerics::cuda_backend::DeviceComplexMatrix,
    hx: dft_numerics::cuda_backend::DeviceComplexMatrix,
    q: dft_numerics::cuda_backend::DeviceComplexMatrix,
    hq: dft_numerics::cuda_backend::DeviceComplexMatrix,
    e: dft_numerics::cuda_backend::DeviceComplexMatrix,
    he: dft_numerics::cuda_backend::DeviceComplexMatrix,
    e_tmp: dft_numerics::cuda_backend::DeviceComplexMatrix,
    d_diag: dft_numerics::cuda_backend::DeviceBuffer<f64>,
    /// Small `r x cap` device matrices indexed by `r - n` for `r in n..=cap`,
    /// guaranteeing exact `rows == m` for every `zgemm` / `write_matrix` /
    /// `download_matrix_view` with zero runtime allocations.
    d_coeff_by_rows: Vec<dft_numerics::cuda_backend::DeviceComplexMatrix>,
    d_gram_by_rows: Vec<dft_numerics::cuda_backend::DeviceComplexMatrix>,
    f: ComplexOverlapFactor,
    trial: ComplexOverlapFactor,
    s: Matrix,
    h: Matrix,
    c: Matrix,
    selected: Matrix,
    transform: Matrix,
    border: Matrix,
    canonical: Vec<C>,
}

#[cfg(feature = "cuda")]
impl ResidentWorkspace {
    pub fn new(
        session: &mut dft_numerics::cuda_backend::Session,
        rows: usize,
        n: usize,
        cap: usize,
        canonical_on: bool,
    ) -> Result<Self, SolverError> {
        let be = |e: dft_numerics::cuda_backend::BackendError| error(e);
        if rows == 0 || n == 0 || cap < n {
            return Err(SolverError::InvalidParameter(
                "resident Davidson workspace shape",
            ));
        }
        let mut d_coeff_by_rows = Vec::with_capacity(cap - n + 1);
        let mut d_gram_by_rows = Vec::with_capacity(cap - n + 1);
        for r in n..=cap {
            d_coeff_by_rows.push(session.alloc_matrix(r, cap, cap).map_err(be)?);
            d_gram_by_rows.push(session.alloc_matrix(r, cap, cap).map_err(be)?);
        }
        let s = Matrix::zeros(cap, cap)?;
        Ok(Self {
            rows,
            n,
            cap,
            v: session.alloc_matrix(rows, 0, cap).map_err(be)?,
            hv: session.alloc_matrix(rows, 0, cap).map_err(be)?,
            x: session.alloc_matrix(rows, 0, cap).map_err(be)?,
            hx: session.alloc_matrix(rows, 0, cap).map_err(be)?,
            q: session.alloc_matrix(rows, 0, cap).map_err(be)?,
            hq: session.alloc_matrix(rows, 0, cap).map_err(be)?,
            e: session.alloc_matrix(rows, 0, n).map_err(be)?,
            he: session.alloc_matrix(rows, 0, n).map_err(be)?,
            e_tmp: session.alloc_matrix(rows, 0, n).map_err(be)?,
            d_diag: session.alloc_f64(rows).map_err(be)?,
            d_coeff_by_rows,
            d_gram_by_rows,
            f: ComplexOverlapFactor::with_capacity(cap)?,
            trial: ComplexOverlapFactor::with_capacity(cap)?,
            h: s.clone(),
            c: s.clone(),
            selected: s.clone(),
            transform: s.clone(),
            border: Matrix::zeros(cap, n)?,
            s,
            canonical: if canonical_on {
                vec![C::default(); cap * n + n * n + n]
            } else {
                Vec::new()
            },
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn bands(&self) -> usize {
        self.n
    }

    pub fn capacity(&self) -> usize {
        self.cap
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn gpu_gram_to_host(
    session: &mut dft_numerics::cuda_backend::Session,
    a: &dft_numerics::cuda_backend::DeviceComplexMatrix,
    a_cols: usize,
    b: &dft_numerics::cuda_backend::DeviceComplexMatrix,
    b_cols: usize,
    d_gram: &mut dft_numerics::cuda_backend::DeviceComplexMatrix,
    out: &mut Matrix,
    r: &mut Iteration,
) -> Result<(), SolverError> {
    let t = clock(r.profile);
    let be = |e: dft_numerics::cuda_backend::BackendError| error(e);
    let a_view = a.view_cols(0, a_cols).map_err(be)?;
    let b_view = b.view_cols(0, b_cols).map_err(be)?;
    let g_view = d_gram.view_cols_mut(0, b_cols).map_err(be)?;
    session
        .zgemm(
            MatrixOp::Adjoint,
            MatrixOp::Identity,
            C::new(1.0, 0.0),
            a_view,
            b_view,
            C::new(0.0, 0.0),
            g_view,
        )
        .map_err(be)?;
    let g_ro = d_gram.view_cols(0, b_cols).map_err(be)?;
    let host = session.download_matrix_view(g_ro).map_err(be)?;
    out.reshape_within_capacity(a_cols, b_cols)?;
    out.as_mut_slice().copy_from_slice(host.as_slice());
    r.gemm("complex_gram", a_cols, b_cols, a.rows());
    if let Some(g) = r.gemms.last_mut() {
        g.flops *= 4;
    }
    r.seconds[1] += elapsed(t);
    Ok(())
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn gpu_rotate_with_host_coeff(
    session: &mut dft_numerics::cuda_backend::Session,
    a: &dft_numerics::cuda_backend::DeviceComplexMatrix,
    a_cols: usize,
    coeff_host: &Matrix,
    d_coeff: &mut dft_numerics::cuda_backend::DeviceComplexMatrix,
    out: &mut dft_numerics::cuda_backend::DeviceComplexMatrix,
    r: &mut Iteration,
) -> Result<(), SolverError> {
    let be = |e: dft_numerics::cuda_backend::BackendError| error(e);
    let out_cols = coeff_host.cols();
    session.write_matrix(d_coeff, 0, coeff_host).map_err(be)?;
    out.reshape_cols(out_cols).map_err(be)?;
    let a_view = a.view_cols(0, a_cols).map_err(be)?;
    let c_view = d_coeff.view_cols(0, out_cols).map_err(be)?;
    let out_view = out.view_cols_mut(0, out_cols).map_err(be)?;
    session
        .zgemm(
            MatrixOp::Identity,
            MatrixOp::Identity,
            C::new(1.0, 0.0),
            a_view,
            c_view,
            C::new(0.0, 0.0),
            out_view,
        )
        .map_err(be)?;
    r.gemm("complex_rotate", a.rows(), out_cols, a_cols);
    if let Some(g) = r.gemms.last_mut() {
        g.flops *= 4;
    }
    Ok(())
}

/// Additive resident-GPU complex reference block Davidson (P1.c).
///
/// Shares the exact pure CPU decision helpers with [`solve_with_initial_hx`]
/// (thresholds, border merges, Cholesky extension, repair, restarts,
/// `ComplexOverlapFactor`, `canonicalize_clusters`) while keeping `V, HV, C, HC`
/// resident on the device. Writes converged eigenvectors to `out_x` and
/// (when `o.return_hx`) `H X` to `out_hx` on the device.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn solve_resident<O: ResidentComplexOperator>(
    operator: &mut O,
    start: &dft_numerics::cuda_backend::DeviceComplexMatrix,
    initial_hx: Option<&dft_numerics::cuda_backend::DeviceComplexMatrix>,
    diagonal: &[f64],
    o: Options,
    w: &mut ResidentWorkspace,
    out_x: &mut dft_numerics::cuda_backend::DeviceComplexMatrix,
    out_hx: Option<&mut dft_numerics::cuda_backend::DeviceComplexMatrix>,
) -> Result<ResidentSolution, SolverError> {
    let be = |e: dft_numerics::cuda_backend::BackendError| error(e);
    let total = clock(o.profile);
    let n = o.bands;
    let dim = operator.global_len();
    let rows = operator.local_rows_len();
    let cap = ref_davidson::workspace::capacity(dim, n, o.capacity);
    if n == 0
        || n > dim
        || cap < n.saturating_mul(2).min(dim)
        || o.occupied > n
        || o.max_iterations == 0
        || !o.threshold.is_finite()
        || o.threshold <= 0.
        || !o.band_threshold(n.saturating_sub(1)).is_finite()
        || o.residual_tolerance
            .is_some_and(|t| !t.is_finite() || t <= 0.0)
        || rows != w.rows
        || n != w.n
        || cap != w.cap
        || start.rows() != rows
        || start.cols() != n
        || out_x.rows() != rows
        || out_x.capacity_cols() < n
        || diagonal.len() != rows
        || diagonal.iter().any(|x| !x.is_finite())
        || initial_hx.is_some_and(|h| h.rows() != rows || h.cols() != n)
        || (o.return_hx
            && out_hx
                .as_ref()
                .is_none_or(|h| h.rows() != rows || h.capacity_cols() < n))
    {
        return Err(error(DISAGREED));
    }

    {
        let sess = operator.session_mut();
        if !sess.check_all_finite_c64(start.view()).map_err(be)? {
            return Err(error(DISAGREED));
        }
        if let Some(h0) = initial_hx
            && !sess.check_all_finite_c64(h0.view()).map_err(be)?
        {
            return Err(error(DISAGREED));
        }
        sess.write_f64(&mut w.d_diag, diagonal).map_err(be)?;
        w.v.reshape_cols(n).map_err(be)?;
        sess.copy_columns(start.view(), w.v.view_cols_mut(0, n).map_err(be)?)
            .map_err(be)?;
    }

    let mut values = vec![0.; n];
    let mut old = vec![0.; n];
    let mut record = Record::new(o.max_iterations, cap, o.profile, o.placement);

    let t = clock(o.profile);
    w.hv.reshape_cols(n).map_err(be)?;
    if let Some(h0) = initial_hx {
        let sess = operator.session_mut();
        sess.copy_columns(h0.view(), w.hv.view_cols_mut(0, n).map_err(be)?)
            .map_err(be)?;
    } else {
        operator.apply_block_resident(&w.v, 0, n, &mut w.hv, 0)?;
        record.setup.h_calls += 1;
        record.setup.h_columns += n;
    }
    record.setup.seconds[0] += elapsed(t);

    {
        let sess = operator.session_mut();
        gpu_gram_to_host(
            sess,
            &w.v,
            n,
            &w.v,
            n,
            &mut w.d_gram_by_rows[0],
            &mut w.s,
            &mut record.setup,
        )?;
        hermitize(&mut w.s);
        if !factor(&mut w.f, &w.s, &mut record.setup)? {
            return Err(error(
                "complex reference Davidson start is numerically dependent",
            ));
        }
        gpu_gram_to_host(
            sess,
            &w.v,
            n,
            &w.hv,
            n,
            &mut w.d_gram_by_rows[0],
            &mut w.h,
            &mut record.setup,
        )?;
        hermitize(&mut w.h);
        solve_single_rank_reduced_eigen(
            &mut w.f,
            &w.h,
            o,
            &mut record.setup,
            &mut values,
            &mut w.c,
            &mut w.canonical,
        )?;
    }

    let mut s_valid = n;
    let mut h_valid = n;
    let mut active: Vec<usize> = (0..n).collect();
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
    let bounds = compute_diagonal_bounds(diagonal);
    let mut contracted = false;
    let mut contractions = 0usize;
    let mut reset_disabled = false;
    let mut iterations = 0usize;

    for (step, r) in record.iterations.iter_mut().enumerate() {
        let m = w.v.cols();
        let idx_m = m - n;
        r.basis_before = m;
        r.active_bands.extend_from_slice(&active);

        let t = clock(o.profile);
        select_active_coefficients(&w.c, m, &active, &mut w.selected)?;
        let k_act = active.len();
        let mut kept: usize;
        {
            let sess = operator.session_mut();
            if contracted {
                w.x.reshape_cols(k_act).map_err(be)?;
                w.hx.reshape_cols(k_act).map_err(be)?;
                sess.gather_columns(
                    w.v.view_cols(0, m).map_err(be)?,
                    &active,
                    w.x.view_cols_mut(0, k_act).map_err(be)?,
                )
                .map_err(be)?;
                sess.gather_columns(
                    w.hv.view_cols(0, m).map_err(be)?,
                    &active,
                    w.hx.view_cols_mut(0, k_act).map_err(be)?,
                )
                .map_err(be)?;
            } else {
                gpu_rotate_with_host_coeff(
                    sess,
                    &w.v,
                    m,
                    &w.selected,
                    &mut w.d_coeff_by_rows[idx_m],
                    &mut w.x,
                    r,
                )?;
                gpu_rotate_with_host_coeff(
                    sess,
                    &w.hv,
                    m,
                    &w.selected,
                    &mut w.d_coeff_by_rows[idx_m],
                    &mut w.hx,
                    r,
                )?;
            }
            contracted = false;

            let active_evals: Vec<f64> = active.iter().map(|&b| values[b]).collect();
            let safe_flags = preconditioner_safe_flags(bounds, &values, &active);
            w.e.reshape_cols(k_act).map_err(be)?;
            let norms_sq = sess
                .davidson_precondition_and_norm(
                    w.x.view_cols(0, k_act).map_err(be)?,
                    w.hx.view_cols(0, k_act).map_err(be)?,
                    &w.d_diag,
                    &active_evals,
                    &safe_flags,
                    w.e.view_cols_mut(0, k_act).map_err(be)?,
                )
                .map_err(be)?;

            let surviving =
                select_surviving_corrections(&norms_sq, correction_drop_tolerance(o), r)?;
            kept = surviving.len();
            if kept > 0 {
                let src_cols: Vec<u32> = surviving.iter().map(|&(j, _)| j as u32).collect();
                let norm_vals: Vec<f64> = surviving.iter().map(|&(_, nm)| nm).collect();
                w.e_tmp.reshape_cols(kept).map_err(be)?;
                sess.compact_scale_columns(
                    w.e.view_cols(0, k_act).map_err(be)?,
                    w.e_tmp.view_cols_mut(0, kept).map_err(be)?,
                    &src_cols,
                    &norm_vals,
                )
                .map_err(be)?;
                std::mem::swap(&mut w.e, &mut w.e_tmp);
            } else {
                w.e.reshape_cols(0).map_err(be)?;
            }
        }
        r.seconds[4] += elapsed(t);

        let mut accepted = false;
        let mut extended = false;
        if m + kept <= cap && kept > 0 {
            let sess = operator.session_mut();
            let total_m = m + kept;
            let idx_tot = total_m - n;
            w.v.reshape_cols(total_m).map_err(be)?;
            sess.copy_columns(
                w.e.view_cols(0, kept).map_err(be)?,
                w.v.view_cols_mut(m, kept).map_err(be)?,
            )
            .map_err(be)?;
            let bordered = s_valid == m;
            if bordered {
                gpu_gram_to_host(
                    sess,
                    &w.v,
                    total_m,
                    &w.e,
                    kept,
                    &mut w.d_gram_by_rows[idx_tot],
                    &mut w.border,
                    r,
                )?;
                merge_hermitian_border(&mut w.s, &w.border, m, kept)?;
            } else {
                gpu_gram_to_host(
                    sess,
                    &w.v,
                    total_m,
                    &w.v,
                    total_m,
                    &mut w.d_gram_by_rows[idx_tot],
                    &mut w.s,
                    r,
                )?;
                hermitize(&mut w.s);
            }
            s_valid = total_m;
            if bordered && w.f.order() == m {
                let t = clock(r.profile);
                accepted = w.f.extend(&w.s, crate::real_davidson::PIVOT_RATIO_MIN)?;
                r.seconds[2] += elapsed(t);
                extended = accepted;
            } else {
                accepted = factor(&mut w.trial, &w.s, r)?;
            }
        }

        if !accepted {
            let t = clock(o.profile);
            let child_seconds = r.seconds[1] + r.seconds[2];
            r.repairs += 1;
            h_valid = 0;
            w.v.reshape_cols(m).map_err(be)?;
            let sess = operator.session_mut();
            // Whiten old basis and HV on GPU without reapplying H.
            gpu_rotate_with_host_coeff(
                sess,
                &w.v,
                m,
                &w.c,
                &mut w.d_coeff_by_rows[idx_m],
                &mut w.x,
                r,
            )?;
            w.f.basis_transform_into(&mut w.transform)?;
            gpu_rotate_with_host_coeff(
                sess,
                &w.v,
                m,
                &w.transform,
                &mut w.d_coeff_by_rows[idx_m],
                &mut w.q,
                r,
            )?;
            gpu_rotate_with_host_coeff(
                sess,
                &w.hv,
                m,
                &w.transform,
                &mut w.d_coeff_by_rows[idx_m],
                &mut w.hq,
                r,
            )?;
            gpu_gram_to_host(
                sess,
                &w.q,
                m,
                &w.x,
                n,
                &mut w.d_gram_by_rows[idx_m],
                &mut w.c,
                r,
            )?;
            std::mem::swap(&mut w.v, &mut w.q);
            std::mem::swap(&mut w.hv, &mut w.hq);

            let input_e = w.e.cols();
            if input_e > 0 {
                // Two-pass block projection E -= V * (V^H * E) on GPU.
                for _ in 0..2 {
                    let v_view = w.v.view_cols(0, m).map_err(be)?;
                    let e_view = w.e.view_cols(0, input_e).map_err(be)?;
                    let p_mut = w.d_gram_by_rows[idx_m]
                        .view_cols_mut(0, input_e)
                        .map_err(be)?;
                    sess.zgemm(
                        MatrixOp::Adjoint,
                        MatrixOp::Identity,
                        C::new(1.0, 0.0),
                        v_view,
                        e_view,
                        C::new(0.0, 0.0),
                        p_mut,
                    )
                    .map_err(be)?;
                    let p_ro = w.d_gram_by_rows[idx_m].view_cols(0, input_e).map_err(be)?;
                    let e_mut = w.e.view_cols_mut(0, input_e).map_err(be)?;
                    sess.zgemm(
                        MatrixOp::Identity,
                        MatrixOp::Identity,
                        C::new(-1.0, 0.0),
                        v_view,
                        p_ro,
                        C::new(1.0, 0.0),
                        e_mut,
                    )
                    .map_err(be)?;
                }
            }
            // Column-by-column 2-pass MGS on GPU into non-aliasing `w.e_tmp`.
            kept = 0;
            for j in 0..input_e {
                for _ in 0..2 {
                    for a in 0..kept {
                        let z = sess
                            .col_dot_c64(
                                w.e_tmp.view_cols(0, kept).map_err(be)?,
                                a,
                                w.e.view_cols(0, input_e).map_err(be)?,
                                j,
                            )
                            .map_err(be)?;
                        sess.col_axpy_c64(
                            w.e.view_cols_mut(0, input_e).map_err(be)?,
                            j,
                            w.e_tmp.view_cols(0, kept).map_err(be)?,
                            a,
                            -z,
                        )
                        .map_err(be)?;
                    }
                }
                let norm = sess
                    .col_norm_sqr(w.e.view_cols(j, 1).map_err(be)?)
                    .map_err(be)?[0]
                    .sqrt();
                if !norm.is_finite() {
                    return Err(error("nonfinite complex correction during repair"));
                }
                if norm <= DEPENDENCE_TOLERANCE || m + kept == cap {
                    r.dropped_corrections += 1;
                    continue;
                }
                sess.compact_scale_columns(
                    w.e.view_cols(j, 1).map_err(be)?,
                    w.e_tmp.view_cols_mut(kept, 1).map_err(be)?,
                    &[0],
                    &[norm],
                )
                .map_err(be)?;
                kept += 1;
            }
            std::mem::swap(&mut w.e, &mut w.e_tmp);
            w.e.reshape_cols(kept).map_err(be)?;
            let total_m = m + kept;
            let idx_tot = total_m - n;
            w.v.reshape_cols(total_m).map_err(be)?;
            if kept > 0 {
                sess.copy_columns(
                    w.e.view_cols(0, kept).map_err(be)?,
                    w.v.view_cols_mut(m, kept).map_err(be)?,
                )
                .map_err(be)?;
            }
            gpu_gram_to_host(
                sess,
                &w.v,
                total_m,
                &w.v,
                total_m,
                &mut w.d_gram_by_rows[idx_tot],
                &mut w.s,
                r,
            )?;
            hermitize(&mut w.s);
            s_valid = total_m;
            accepted = factor(&mut w.trial, &w.s, r)?;
            if !accepted {
                return Err(error("complex overlap remains dependent after repair"));
            }
            r.seconds[5] += (elapsed(t) - (r.seconds[1] + r.seconds[2] - child_seconds)).max(0.);
        }

        if !extended {
            std::mem::swap(&mut w.f, &mut w.trial);
        }
        old.copy_from_slice(&values);

        if kept > 0 {
            let t = clock(o.profile);
            w.he.reshape_cols(kept).map_err(be)?;
            operator.apply_block_resident(&w.e, 0, kept, &mut w.he, 0)?;
            r.h_calls += 1;
            r.h_columns += kept;
            r.seconds[0] += elapsed(t);

            let total_m = w.v.cols();
            let idx_tot = total_m - n;
            let prev_m = total_m - kept;
            let sess = operator.session_mut();
            w.hv.reshape_cols(total_m).map_err(be)?;
            sess.copy_columns(
                w.he.view_cols(0, kept).map_err(be)?,
                w.hv.view_cols_mut(prev_m, kept).map_err(be)?,
            )
            .map_err(be)?;
            if h_valid == prev_m {
                gpu_gram_to_host(
                    sess,
                    &w.v,
                    total_m,
                    &w.he,
                    kept,
                    &mut w.d_gram_by_rows[idx_tot],
                    &mut w.border,
                    r,
                )?;
                merge_hermitian_border(&mut w.h, &w.border, prev_m, kept)?;
            } else {
                gpu_gram_to_host(
                    sess,
                    &w.v,
                    total_m,
                    &w.hv,
                    total_m,
                    &mut w.d_gram_by_rows[idx_tot],
                    &mut w.h,
                    r,
                )?;
                hermitize(&mut w.h);
            }
            h_valid = total_m;
            solve_single_rank_reduced_eigen(
                &mut w.f,
                &w.h,
                o,
                r,
                &mut values,
                &mut w.c,
                &mut w.canonical,
            )?;
        } else {
            r.reduced_order = m;
        }

        if let Some(res_tol) = o.residual_tolerance {
            check_bands.clear();
            record_ritz_profile(&values, &old, o, step, &mut changes, &mut history);
            let cur_m = w.v.cols();
            let idx_cur = cur_m - n;
            let sess = operator.session_mut();
            gpu_rotate_with_host_coeff(
                sess,
                &w.v,
                cur_m,
                &w.c,
                &mut w.d_coeff_by_rows[idx_cur],
                &mut w.x,
                r,
            )?;
            gpu_rotate_with_host_coeff(
                sess,
                &w.hv,
                cur_m,
                &w.c,
                &mut w.d_coeff_by_rows[idx_cur],
                &mut w.hx,
                r,
            )?;
            let res2 = sess
                .residual_norm_sqr(
                    w.x.view_cols(0, n).map_err(be)?,
                    w.hx.view_cols(0, n).map_err(be)?,
                    &values,
                )
                .map_err(be)?;
            apply_residual_tolerance_convergence(
                &res2,
                res_tol,
                o.occupied,
                &mut converged,
                &mut active,
            );
        } else {
            update_ritz_convergence_and_guard_checks(
                &values,
                &old,
                o,
                step,
                &mut converged,
                &mut active,
                &mut check_bands,
                &mut changes,
                &mut history,
            );
            if !check_bands.is_empty() {
                let cur_m = w.v.cols();
                let idx_cur = cur_m - n;
                let k_chk = check_bands.len();
                select_active_coefficients(&w.c, cur_m, &check_bands, &mut w.selected)?;
                let sess = operator.session_mut();
                gpu_rotate_with_host_coeff(
                    sess,
                    &w.v,
                    cur_m,
                    &w.selected,
                    &mut w.d_coeff_by_rows[idx_cur],
                    &mut w.x,
                    r,
                )?;
                gpu_rotate_with_host_coeff(
                    sess,
                    &w.hv,
                    cur_m,
                    &w.selected,
                    &mut w.d_coeff_by_rows[idx_cur],
                    &mut w.hx,
                    r,
                )?;
                let chk_evals: Vec<f64> = check_bands.iter().map(|&b| values[b]).collect();
                let res2 = sess
                    .residual_norm_sqr(
                        w.x.view_cols(0, k_chk).map_err(be)?,
                        w.hx.view_cols(0, k_chk).map_err(be)?,
                        &chk_evals,
                    )
                    .map_err(be)?;
                apply_occupied_residual_guard(&check_bands, &res2, o, &mut converged, &mut active);
            }
        }
        r.unconverged = active.len();
        iterations = step + 1;

        if should_restart(
            active.len(),
            kept,
            iterations,
            o.max_iterations,
            w.v.cols(),
            cap,
        ) {
            let t = clock(o.profile);
            let child_seconds = r.seconds[1] + r.seconds[2];
            let cur_m = w.v.cols();
            let idx_cur = cur_m - n;
            let sess = operator.session_mut();
            gpu_rotate_with_host_coeff(
                sess,
                &w.v,
                cur_m,
                &w.c,
                &mut w.d_coeff_by_rows[idx_cur],
                &mut w.x,
                r,
            )?;
            gpu_rotate_with_host_coeff(
                sess,
                &w.hv,
                cur_m,
                &w.c,
                &mut w.d_coeff_by_rows[idx_cur],
                &mut w.hx,
                r,
            )?;
            std::mem::swap(&mut w.v, &mut w.x);
            std::mem::swap(&mut w.hv, &mut w.hx);
            w.v.reshape_cols(n).map_err(be)?;
            w.hv.reshape_cols(n).map_err(be)?;
            contractions += 1;
            contracted = true;
            identity(&mut w.c, n)?;
            let ideal = match decide_ideal_reset(contractions, reset_disabled, r) {
                IdealResetAction::Disabled | IdealResetAction::PeriodicRefresh => false,
                IdealResetAction::CheckNorms => {
                    let norms_sq = sess
                        .col_norm_sqr(w.v.view_cols(0, n).map_err(be)?)
                        .map_err(be)?;
                    assess_ideal_reset_norms(&norms_sq, &mut reset_disabled, r)
                }
            };
            if ideal {
                fill_ideal_restart_matrices(&mut w.s, &mut w.h, &values, n)?;
            } else {
                gpu_gram_to_host(
                    sess,
                    &w.v,
                    n,
                    &w.v,
                    n,
                    &mut w.d_gram_by_rows[0],
                    &mut w.s,
                    r,
                )?;
                hermitize(&mut w.s);
                gpu_gram_to_host(
                    sess,
                    &w.v,
                    n,
                    &w.hv,
                    n,
                    &mut w.d_gram_by_rows[0],
                    &mut w.h,
                    r,
                )?;
                hermitize(&mut w.h);
                assess_measured_restart_orthogonality(&w.s, n, &mut reset_disabled, r);
            }
            s_valid = n;
            h_valid = n;
            if !factor(&mut w.f, &w.s, r)? {
                return Err(error("complex restart metric is dependent"));
            }
            r.restarts += 1;
            r.seconds[6] += (elapsed(t) - (r.seconds[1] + r.seconds[2] - child_seconds)).max(0.);
        }

        if active.is_empty() || kept == 0 || iterations == o.max_iterations {
            break;
        }
    }

    record.iterations.truncate(iterations);
    changes.truncate(iterations);
    history.truncate(iterations);

    let t = clock(o.profile);
    {
        let cur_m = w.v.cols();
        let idx_cur = cur_m - n;
        let sess = operator.session_mut();
        gpu_rotate_with_host_coeff(
            sess,
            &w.v,
            cur_m,
            &w.c,
            &mut w.d_coeff_by_rows[idx_cur],
            out_x,
            &mut record.finish,
        )?;
        if o.return_hx
            && let Some(hx_dst) = out_hx
        {
            gpu_rotate_with_host_coeff(
                sess,
                &w.hv,
                cur_m,
                &w.c,
                &mut w.d_coeff_by_rows[idx_cur],
                hx_dst,
                &mut record.finish,
            )?;
        }
    }
    record.finish.seconds[7] += elapsed(t);
    record.total_seconds = elapsed(total);
    record.summarize();

    Ok(ResidentSolution {
        eigenvalues: values,
        converged,
        ritz_changes_ha: changes,
        ritz_values_ha: history,
        band_thresholds_ha: (0..n).map(|i| o.band_threshold(i)).collect(),
        record,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Dense {
        h: Matrix,
        rows: Vec<usize>,
    }
    impl DistributedComplexOperator for Dense {
        fn global_len(&self) -> usize {
            self.h.rows()
        }
        fn local_rows(&self) -> &[usize] {
            &self.rows
        }
        fn apply_block<K: Collective>(
            &mut self,
            comm: &K,
            x: &Matrix,
            out: &mut Matrix,
        ) -> Result<(), SolverError> {
            let mut full = Matrix::zeros(self.h.rows(), x.cols())?;
            for j in 0..x.cols() {
                for (i, &g) in self.rows.iter().enumerate() {
                    full[(g, j)] = x[(i, j)];
                }
            }
            reduce(comm, &mut full)?;
            for j in 0..x.cols() {
                for (i, &g) in self.rows.iter().enumerate() {
                    out[(i, j)] = (0..self.h.rows())
                        .map(|a| self.h[(g, a)] * full[(a, j)])
                        .sum();
                }
            }
            Ok(())
        }
    }
    #[test]
    fn complex_reference_matches_hermitian_oracle_and_supplied_hx() {
        for ranks in [1, 3, 8] {
            dft_mpi::simulate(ranks, |comm| {
                let dim = 11;
                let n = 3;
                let mut h = Matrix::zeros(dim, dim).unwrap();
                for i in 0..dim {
                    h[(i, i)] = C::new(i as f64 * 0.3 - 0.7, 0.);
                    if i > 0 {
                        h[(i - 1, i)] = C::new(0.09, 0.07);
                        h[(i, i - 1)] = h[(i - 1, i)].conj();
                    }
                }
                let (exact, _) = dft_numerics::linalg::hermitian_eigh(&h).unwrap();
                let rows: Vec<_> = (0..dim).filter(|i| i % ranks == comm.rank()).collect();
                let mut start = Matrix::zeros(rows.len(), n).unwrap();
                for j in 0..n {
                    for (i, &g) in rows.iter().enumerate() {
                        start[(i, j)] = C::new(f64::from(g == j), 0.)
                            + C::new(
                                ((g + 1) * (j + 2)) as f64 * 0.001,
                                ((g + 2) * (j + 1)) as f64 * 0.002,
                            );
                    }
                }
                let diagonal: Vec<_> = rows.iter().map(|&i| h[(i, i)].re).collect();
                let mut op = Dense { h, rows };
                for (placement, flags) in [
                    (ReducedPlacement::Root, "off"),
                    (ReducedPlacement::Replicated, "on"),
                ] {
                    let config = dft_numerics::switches::RunConfig::from_pairs(&[]).unwrap();
                    let _scope = config.enter();
                    let mut o = Options::new(n, 1e-13, n);
                    o.max_iterations = 100;
                    o.return_hx = true;
                    o.profile = true;
                    o.placement = placement;
                    let a = solve(comm, &mut op, &start, &diagonal, o).unwrap();
                    assert!(a.converged.iter().all(|b| *b));
                    if flags == "on" {
                        assert!(a.record.resets.attempts > 0);
                    }
                    for (e, want) in a.eigenvalues.iter().zip(&exact) {
                        assert!((e - want).abs() < 1e-11, "{e} {want}");
                    }
                    let mut hs = Matrix::zeros(start.rows(), n).unwrap();
                    op.apply_block(comm, &start, &mut hs).unwrap();
                    let b = solve_with_initial_hx(comm, &mut op, &start, &diagonal, o, Some(&hs))
                        .unwrap();
                    assert_eq!(a.eigenvalues, b.eigenvalues);
                    assert_eq!(a.eigenvectors, b.eigenvectors);
                    assert_eq!(a.record.h_columns, b.record.h_columns + n);
                }
                let mut bad = start.clone();
                bad.column_mut(1).copy_from_slice(start.column(0));
                assert!(solve(comm, &mut op, &bad, &diagonal, Options::new(n, 1e-9, n)).is_err());
            });
        }
    }
    /// FD buffer bands (engine `electronic_map::buffer_bands`): a strongly
    /// coupled 16-state cluster cut in the middle by the retained count n = 20.
    /// The top retained Ritz pairs converge at the rate set by the next
    /// unretained cluster state, so requiring them without extra columns
    /// exhausts six 20-iteration calls at 5e-14 Ha (the reference ethr floor
    /// 1e-13 Ry / 2). Solving n + max(4, ceil(n/10)) = 24 columns and requiring
    /// only the first 20 converges in at most two calls to the dense answer.
    #[test]
    fn cut_cluster_converges_with_buffer_columns() {
        let (dim, n, cluster) = (400, 20, 16);
        let mut seed = 12345_u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1_u64 << 53) as f64) - 0.5
        };
        let mut h = Matrix::zeros(dim, dim).unwrap();
        let lo = n - cluster / 2;
        for i in 0..dim {
            h[(i, i)] = C::new(
                if i < lo {
                    -1. + i as f64 / lo as f64
                } else if i < lo + cluster {
                    1. + 1e-2 * (i - lo) as f64 / cluster as f64
                } else {
                    1.5 + 50. * ((i - lo - cluster) as f64 / dim as f64).powi(2)
                },
                0.,
            );
        }
        for i in 0..dim {
            for j in i + 1..dim {
                let z = C::new(rnd(), rnd()) * 0.015 / (1. + (j - i) as f64);
                h[(i, j)] += z;
                h[(j, i)] += z.conj();
            }
        }
        let (exact, _) = dft_numerics::linalg::hermitian_eigh(&h).unwrap();
        let width = n + 4_usize.max(n.div_ceil(10));
        let mut start = Matrix::zeros(dim, width).unwrap();
        for j in 0..width {
            for i in 0..dim {
                start[(i, j)] = C::new(f64::from(i == j), 0.) + C::new(rnd(), rnd()) * 0.2;
            }
        }
        let diagonal: Vec<_> = (0..dim).map(|i| h[(i, i)].re).collect();
        // Calls needed until the first n flags converge (None: six exhausted).
        let calls = |columns: usize| -> Option<(usize, f64)> {
            dft_mpi::simulate(1, |comm| {
                let mut op = Dense {
                    h: h.clone(),
                    rows: (0..dim).collect(),
                };
                let mut block = Matrix::zeros(dim, columns).unwrap();
                for j in 0..columns {
                    block.column_mut(j).copy_from_slice(start.column(j));
                }
                let o = Options::new(columns, 5e-14, n);
                for call in 1..=6 {
                    let s = solve(comm, &mut op, &block, &diagonal, o).unwrap();
                    if s.converged[..n].iter().all(|&v| v) {
                        let error = (0..n)
                            .map(|i| (s.eigenvalues[i] - exact[i]).abs())
                            .fold(0., f64::max);
                        return Some((call, error));
                    }
                    block = s.eigenvectors;
                }
                None
            })[0]
        };
        let unbuffered = calls(n);
        let (used, error) = calls(width).expect("buffer columns converge");
        assert!(used <= 2, "{used} calls");
        // Negative control: without buffer columns the cut cluster exhausts the
        // six calls on the native backend; with MKL rounding it may scrape
        // through, but only with clearly more calls than the buffered solve.
        if let Some((unbuffered_calls, _)) = unbuffered {
            assert!(
                unbuffered_calls > used + 2,
                "cut cluster without buffer: {unbuffered_calls} calls vs {used} buffered"
            );
        }
        assert!(error < 1e-11, "{error:e} Ha");
    }
    /// A k-like sequence: Hermitian operators of different dimensions (local
    /// row counts change between calls, as between k points), repeated twice
    /// (two "SCF maps"), both reduced placements, with fixtures that restart
    /// (capacity 2n < dim) and repair (n > dim/2). Returns a bit hash of every
    /// eigenpair, HX and decision count, and the per-iteration collectives.
    fn k_sequence(comm: &dft_mpi::SimRank) -> (u64, u64, usize, usize, [f64; 2]) {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        let mut mix = |bits: u64| {
            for b in bits.to_le_bytes() {
                hash = (hash ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
            }
        };
        let (mut collectives, mut iterations, mut repairs, mut restarts) = (0, 0, 0, 0);
        // Ordinary iterations (one H block, no repair/restart), per placement.
        let mut plain = [(0_u64, 0_u64); 2];
        for _map in 0..2 {
            for (k, &(dim, n)) in [(37, 6), (41, 6), (29, 6), (9, 5), (11, 4)]
                .iter()
                .enumerate()
            {
                let mut h = Matrix::zeros(dim, dim).unwrap();
                for i in 0..dim {
                    h[(i, i)] = C::new(i as f64 * 0.21 - 0.9 + 0.05 * k as f64, 0.);
                    for j in 0..i {
                        let z = C::new(
                            0.03 / (1. + (i - j) as f64) * ((i * 3 + j + k) as f64).sin(),
                            0.02 / (1. + (i - j) as f64) * ((i + 5 * j + k) as f64).cos(),
                        );
                        h[(i, j)] = z;
                        h[(j, i)] = z.conj();
                    }
                }
                let rows: Vec<_> = (0..dim)
                    .filter(|i| i % comm.size() == comm.rank())
                    .collect();
                let mut start = Matrix::zeros(rows.len(), n).unwrap();
                for j in 0..n {
                    for (i, &g) in rows.iter().enumerate() {
                        start[(i, j)] = C::new(f64::from(g == j), 0.)
                            + C::new(
                                ((g + 1) * (j + 3)) as f64 * 0.003,
                                ((g + 2) * (j + 1)) as f64 * -0.002,
                            );
                    }
                }
                let diagonal: Vec<_> = rows.iter().map(|&i| h[(i, i)].re).collect();
                let mut op = Dense { h, rows };
                for placement in [ReducedPlacement::Root, ReducedPlacement::Replicated] {
                    let mut o = Options::new(n, 1e-12, n);
                    o.max_iterations = 40;
                    o.return_hx = true;
                    o.profile = true;
                    o.placement = placement;
                    let s = solve(comm, &mut op, &start, &diagonal, o).unwrap();
                    for v in &s.eigenvalues {
                        mix(v.to_bits());
                    }
                    for z in s.eigenvectors.as_slice() {
                        mix(z.re.to_bits());
                        mix(z.im.to_bits());
                    }
                    for z in s.hx.as_ref().unwrap().as_slice() {
                        mix(z.re.to_bits());
                        mix(z.im.to_bits());
                    }
                    for c in &s.converged {
                        mix(u64::from(*c));
                    }
                    mix(s.record.h_columns as u64);
                    mix(s.record.iterations.len() as u64);
                    for r in &s.record.iterations {
                        let count = r.communication.reductions + r.communication.broadcasts;
                        collectives += count;
                        repairs += r.repairs;
                        restarts += r.restarts;
                        if r.repairs == 0 && r.restarts == 0 && r.h_calls == 1 {
                            let slot = usize::from(placement == ReducedPlacement::Replicated);
                            plain[slot].0 += count;
                            plain[slot].1 += 1;
                        }
                    }
                    iterations += s.record.iterations.len();
                }
            }
        }
        assert!(
            repairs > 0 && restarts > 0,
            "{repairs} repairs {restarts} restarts"
        );
        let ratio = |(c, i): (u64, u64)| c as f64 / i.max(1) as f64;
        (
            hash,
            collectives,
            iterations,
            repairs,
            [ratio(plain[0]), ratio(plain[1])],
        )
    }
    /// GK3: a fresh workspace and the kept (reused) workspace give the same
    /// bits. The former per-call allocation arm (`CDAV_REUSE=off`) was
    /// retired in CL1; its bit identity with this path is recorded in the
    /// attempts ledger (GK3 / CL1-SWITCH-CONSOLIDATE).
    #[test]
    fn workspace_reuse_and_merged_agreements_are_bit_identical() {
        for ranks in [1, 3, 8] {
            let out = dft_mpi::simulate(ranks, |comm| {
                release_workspace();
                let fresh = k_sequence(comm);
                let again = k_sequence(comm);
                (fresh, again)
            });
            for (fresh, again) in &out {
                assert_eq!(fresh.0, again.0, "ranks {ranks}");
                assert_eq!(fresh.2, again.2);
                assert_eq!(fresh.1, again.1);
            }
            let (on, _) = out[0];
            // The Dense test operator adds one reduction per H block.
            eprintln!(
                "GK3 ranks {ranks}: hash {:016x}, iterations {}, repairs {}, collectives per iteration (all) {:.2}; ordinary iteration root {:.2}, replicated {:.2}",
                on.0,
                on.2,
                on.3,
                on.1 as f64 / on.2 as f64,
                on.4[0],
                on.4[1]
            );
        }
    }
    /// A fault on ONE rank in a later H block (non-finite output or an
    /// error) must become an error on every rank in both GK3 arms and both
    /// placements, without a hang; the kept workspace then serves a clean
    /// solve bit-identically.
    #[test]
    fn complex_reference_agrees_one_rank_fault_mid_solve() {
        struct Late {
            inner: Dense,
            calls: usize,
            fault_call: usize,
            fault_rank: usize,
            nan: bool,
        }
        impl DistributedComplexOperator for Late {
            fn global_len(&self) -> usize {
                self.inner.global_len()
            }
            fn local_rows(&self) -> &[usize] {
                self.inner.local_rows()
            }
            fn apply_block<K: Collective>(
                &mut self,
                comm: &K,
                x: &Matrix,
                out: &mut Matrix,
            ) -> Result<(), SolverError> {
                self.inner.apply_block(comm, x, out)?;
                self.calls += 1;
                if self.calls == self.fault_call && comm.rank() == self.fault_rank {
                    if self.nan {
                        if let Some(z) = out.as_mut_slice().first_mut() {
                            *z = C::new(f64::NAN, 0.);
                        }
                    } else {
                        return Err(error("injected local failure"));
                    }
                }
                Ok(())
            }
        }
        let dim = 23;
        let n = 4;
        let mut h = Matrix::zeros(dim, dim).unwrap();
        for i in 0..dim {
            h[(i, i)] = C::new(i as f64 * 0.17 - 0.5, 0.);
            if i > 0 {
                h[(i - 1, i)] = C::new(0.05, -0.03);
                h[(i, i - 1)] = h[(i - 1, i)].conj();
            }
        }
        for ranks in [2, 3, 8] {
            {
                for placement in [ReducedPlacement::Root, ReducedPlacement::Replicated] {
                    for (fault_call, nan) in [(1, true), (3, true), (3, false), (5, true)] {
                        dft_mpi::simulate(ranks, |comm| {
                            let rows: Vec<_> =
                                (0..dim).filter(|i| i % ranks == comm.rank()).collect();
                            let mut start = Matrix::zeros(rows.len(), n).unwrap();
                            for j in 0..n {
                                for (i, &g) in rows.iter().enumerate() {
                                    start[(i, j)] = C::new(f64::from(g == j), 0.)
                                        + C::new(0.01 * (g + j) as f64, 0.002 * g as f64);
                                }
                            }
                            let diagonal: Vec<_> = rows.iter().map(|&i| h[(i, i)].re).collect();
                            let mut o = Options::new(n, 1e-12, n);
                            o.max_iterations = 30;
                            o.placement = placement;
                            let mut clean = Dense {
                                h: h.clone(),
                                rows: rows.clone(),
                            };
                            let want = solve(comm, &mut clean, &start, &diagonal, o).unwrap();
                            let mut op = Late {
                                inner: Dense { h: h.clone(), rows },
                                calls: 0,
                                fault_call,
                                fault_rank: ranks - 1,
                                nan,
                            };
                            assert!(
                                solve(comm, &mut op, &start, &diagonal, o).is_err(),
                                "rank {} ranks {ranks} call {fault_call}",
                                comm.rank()
                            );
                            let again = solve(comm, &mut clean, &start, &diagonal, o).unwrap();
                            assert_eq!(want.eigenvalues, again.eigenvalues);
                            assert_eq!(want.eigenvectors, again.eigenvectors);
                        });
                    }
                }
            }
        }
    }
    #[test]
    fn complex_reference_agrees_nonfinite_operator_output() {
        struct Fault {
            rows: Vec<usize>,
        }
        impl DistributedComplexOperator for Fault {
            fn global_len(&self) -> usize {
                1
            }
            fn local_rows(&self) -> &[usize] {
                &self.rows
            }
            fn apply_block<K: Collective>(
                &mut self,
                _comm: &K,
                _x: &Matrix,
                out: &mut Matrix,
            ) -> Result<(), SolverError> {
                out.as_mut_slice().fill(C::new(f64::NAN, 0.));
                Ok(())
            }
        }
        for ranks in [1, 3, 8] {
            dft_mpi::simulate(ranks, |comm| {
                let rows = if comm.rank() == 0 {
                    vec![0]
                } else {
                    Vec::new()
                };
                let mut start = Matrix::zeros(rows.len(), 1).unwrap();
                start.as_mut_slice().fill(C::new(1., 0.));
                let diagonal = vec![1.; rows.len()];
                let mut op = Fault { rows };
                assert!(solve(comm, &mut op, &start, &diagonal, Options::new(1, 1e-8, 1)).is_err());
            });
        }
    }

    /// GK10 fixture set: (dim, bands, capacity) Hermitian operators with
    /// plain growth, restarts (capacity < dim) and repairs (bands > dim / 2),
    /// one clustered spectrum and one large sparse-gap case.
    fn border_fixture(dim: usize, seed: usize, cluster: bool) -> Matrix {
        let mut h = Matrix::zeros(dim, dim).unwrap();
        for i in 0..dim {
            let base = if cluster && (4..10).contains(&i) {
                0.4 + 1e-3 * i as f64
            } else {
                i as f64 * 0.21 - 0.9 + 0.05 * seed as f64
            };
            h[(i, i)] = C::new(base, 0.);
            for j in 0..i {
                let z = C::new(
                    0.03 / (1. + (i - j) as f64) * ((i * 3 + j + seed) as f64).sin(),
                    0.02 / (1. + (i - j) as f64) * ((i + 5 * j + seed) as f64).cos(),
                );
                h[(i, j)] = z;
                h[(j, i)] = z.conj();
            }
        }
        h
    }
    struct BorderRun {
        values: Vec<Vec<f64>>,
        converged: Vec<Vec<bool>>,
        iterations: Vec<usize>,
        h_columns: Vec<usize>,
        gram_flops: u64,
        gram_calls: u64,
        reduction_bytes: u64,
        reductions: u64,
        loop_iterations: usize,
        repairs: usize,
        restarts: usize,
        /// [ideal, guard fallbacks, disabled (measured) refreshes].
        resets: [usize; 3],
    }
    fn border_run(comm: &dft_mpi::SimRank) -> BorderRun {
        let mut out = BorderRun {
            values: Vec::new(),
            converged: Vec::new(),
            iterations: Vec::new(),
            h_columns: Vec::new(),
            gram_flops: 0,
            gram_calls: 0,
            reduction_bytes: 0,
            reductions: 0,
            loop_iterations: 0,
            repairs: 0,
            restarts: 0,
            resets: [0; 3],
        };
        let cases = [
            (37, 6, 0, false, 1e-12),
            (41, 6, 1, true, 1e-12),
            (29, 6, 2, false, 1e-12),
            (9, 5, 3, false, 1e-12),
            (11, 4, 4, false, 1e-12),
            (160, 12, 5, false, 1e-11),
        ];
        for &(dim, n, seed, cluster, threshold) in &cases {
            let h = border_fixture(dim, seed, cluster);
            let rows: Vec<_> = (0..dim)
                .filter(|i| i % comm.size() == comm.rank())
                .collect();
            let mut start = Matrix::zeros(rows.len(), n).unwrap();
            for j in 0..n {
                for (i, &g) in rows.iter().enumerate() {
                    start[(i, j)] = C::new(f64::from(g == j), 0.)
                        + C::new(
                            ((g + 1) * (j + 3)) as f64 * 0.003,
                            ((g + 2) * (j + 1)) as f64 * -0.002,
                        );
                }
            }
            let diagonal: Vec<_> = rows.iter().map(|&i| h[(i, i)].re).collect();
            let mut op = Dense { h, rows };
            for placement in [ReducedPlacement::Root, ReducedPlacement::Replicated] {
                let mut o = Options::new(n, threshold, n);
                o.max_iterations = 60;
                o.profile = true;
                o.placement = placement;
                let s = solve(comm, &mut op, &start, &diagonal, o).unwrap();
                out.values.push(s.eigenvalues.clone());
                out.converged.push(s.converged.clone());
                out.iterations.push(s.record.iterations.len());
                out.h_columns.push(s.record.h_columns);
                for r in &s.record.iterations {
                    for g in r.gemms.iter().filter(|g| g.stage == "complex_gram") {
                        out.gram_flops += g.flops;
                        out.gram_calls += 1;
                    }
                    out.reduction_bytes += r.communication.reduction_bytes;
                    out.reductions += r.communication.reductions;
                    out.repairs += r.repairs;
                    out.restarts += r.restarts;
                    out.resets[0] += r.resets.ideal;
                    out.resets[1] += r.resets.guard_fallbacks;
                    out.resets[2] += r.resets.disabled_refreshes;
                }
                out.loop_iterations += s.record.iterations.len();
            }
        }
        out
    }
    /// GK10/GK10B (border-only S/H, bordered Cholesky, streamed corrections;
    /// the only path since CL1): on these separated fixtures with repairs and
    /// restarts the eigenvalues are rank-count independent within 1e-12 Ha,
    /// every rank holds the same eigenvalues, and convergence decisions and
    /// work agree across rank counts. The retired full-recompute arms
    /// (`CDAV_BORDER_GRAM=off`, `CDAV_BORDER_FACTOR=off`, `CDAV_STREAM=off`)
    /// agreed within 1e-12 Ha (stream: bit-identical); that evidence stays in
    /// the attempts ledger (GK10, GK10B).
    #[test]
    fn border_path_is_rank_independent() {
        let mut reference: Option<BorderRun> = None;
        for ranks in [1, 3, 8] {
            let out = dft_mpi::simulate(ranks, border_run);
            let on = &out[0];
            assert!(
                on.repairs > 0 && on.restarts > 0,
                "{} {}",
                on.repairs,
                on.restarts
            );
            // Every rank sees the same eigenvalues (replicated decisions).
            for other in &out[1..] {
                assert_eq!(other.values, on.values);
            }
            let mut across = 0_f64;
            if let Some(want) = &reference {
                for (a, b) in want.values.iter().zip(&on.values) {
                    for (x, y) in a.iter().zip(b) {
                        across = across.max((x - y).abs());
                    }
                }
                assert!(across <= 1e-12, "ranks {ranks} vs 1: {across:e} Ha");
                assert_eq!(want.converged, on.converged, "ranks {ranks}");
                assert_eq!(want.iterations, on.iterations, "ranks {ranks}");
                assert_eq!(want.h_columns, on.h_columns, "ranks {ranks}");
            }
            let per = |x: u64, r: &BorderRun| x as f64 / r.loop_iterations as f64;
            eprintln!(
                "GK10 ranks {ranks}: vs 1 rank {across:.2e} Ha; iterations {} (repairs {}, restarts {}); per iteration gram flops {:.0}, gram products {:.2}, reductions {:.2}, reduced bytes {:.0}; resets {:?}",
                on.loop_iterations,
                on.repairs,
                on.restarts,
                per(on.gram_flops, on),
                per(on.gram_calls, on),
                per(on.reductions, on),
                per(on.reduction_bytes, on),
                on.resets,
            );
            if reference.is_none() {
                reference = Some(out.into_iter().next().unwrap());
            }
        }
    }

    /// The bordered extension equals a full factorization of the bordered
    /// matrix within rounding, keeps the leading factor on rejection, and
    /// rejects a dependent border.
    #[test]
    fn complex_factor_extension_matches_full() {
        let n = 9;
        let mut a = Matrix::zeros(14, n).unwrap();
        for j in 0..n {
            for i in 0..14 {
                a[(i, j)] = C::new(
                    ((i * 7 + j * 3) as f64).sin() + f64::from(i == j),
                    ((i + 2 * j) as f64).cos() * 0.3,
                );
            }
        }
        let mut s = Matrix::zeros(n, n).unwrap();
        for j in 0..n {
            for i in 0..n {
                s[(i, j)] = (0..14).map(|r| a[(r, i)].conj() * a[(r, j)]).sum();
            }
        }
        hermitize(&mut s);
        let lead = |k: usize| {
            let mut b = Matrix::zeros(k, k).unwrap();
            for j in 0..k {
                for i in 0..k {
                    b[(i, j)] = s[(i, j)];
                }
            }
            b
        };
        let ratio = crate::real_davidson::PIVOT_RATIO_MIN;
        let mut full = ComplexOverlapFactor::with_capacity(n).unwrap();
        assert!(full.factor(&s, ratio).unwrap());
        let mut ext = ComplexOverlapFactor::with_capacity(n).unwrap();
        assert!(ext.factor(&lead(5), ratio).unwrap());
        assert!(ext.extend(&s, ratio).unwrap());
        assert_eq!(ext.order(), n);
        let (tf, te) = (
            full.basis_transform().unwrap(),
            ext.basis_transform().unwrap(),
        );
        let worst = tf
            .as_slice()
            .iter()
            .zip(te.as_slice())
            .map(|(x, y)| (x - y).norm())
            .fold(0., f64::max);
        assert!(worst < 1e-12, "{worst:e}");
        // A dependent border (copy of column 0) is rejected and the leading
        // factor survives.
        let mut d = Matrix::zeros(6, 6).unwrap();
        for j in 0..6 {
            for i in 0..6 {
                let (p, q) = (if i == 5 { 0 } else { i }, if j == 5 { 0 } else { j });
                d[(i, j)] = s[(p, q)];
            }
        }
        let mut ext = ComplexOverlapFactor::with_capacity(n).unwrap();
        assert!(ext.factor(&lead(5), ratio).unwrap());
        let before = ext.basis_transform().unwrap();
        assert!(!ext.extend(&d, ratio).unwrap());
        assert_eq!(ext.order(), 5);
        assert_eq!(ext.basis_transform().unwrap(), before);
    }

    #[test]
    fn shared_pure_davidson_decision_helpers_match_contract() {
        // 1. Border merge preserves leading m x m bits and hermitizes the new k x k corner.
        let mut s = Matrix::zeros(5, 5).unwrap();
        s.reshape_within_capacity(3, 3).unwrap();
        for j in 0..3 {
            for i in 0..3 {
                s[(i, j)] = if i == j {
                    C::new(2.0 + i as f64, 0.0)
                } else if i < j {
                    C::new(0.1 * (i + 1) as f64, -0.05 * (j + 1) as f64)
                } else {
                    C::new(0.1 * (j + 1) as f64, 0.05 * (i + 1) as f64)
                };
            }
        }
        let leading_before: Vec<C> = s.as_slice().to_vec();
        let mut border = Matrix::zeros(5, 2).unwrap();
        for jj in 0..2 {
            for i in 0..5 {
                border[(i, jj)] = C::new(0.03 * (i + jj + 1) as f64, 0.02 * (i as f64 - jj as f64));
            }
        }
        merge_hermitian_border(&mut s, &border, 3, 2).unwrap();
        assert_eq!((s.rows(), s.cols()), (5, 5));
        for j in 0..3 {
            for i in 0..3 {
                assert_eq!(s[(i, j)], leading_before[j * 3 + i]);
            }
        }
        for j in 0..5 {
            assert_eq!(s[(j, j)].im, 0.0);
            for i in 0..j {
                assert_eq!(s[(j, i)], s[(i, j)].conj());
            }
        }

        // 2. Surviving corrections filter drops dependent norms and rejects NaN.
        let mut rec = Record::new(1, 5, false, ReducedPlacement::Replicated);
        let iter = &mut rec.setup;
        let kept =
            select_surviving_corrections(&[1e-4, 0.0, 1e-34, 4.0], DEPENDENCE_TOLERANCE, iter)
                .unwrap();
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].0, 0);
        assert_eq!(kept[1].0, 3);
        assert_eq!(iter.dropped_corrections, 2);
        assert!(select_surviving_corrections(&[f64::NAN], DEPENDENCE_TOLERANCE, iter).is_err());

        // 3. Convergence, empty-band threshold, and occupied residual guard rules.
        let mut o = Options::new(3, 1e-8, 2);
        o.profile = true;
        let mut converged = vec![false; 3];
        let mut active = Vec::new();
        let mut check_bands = Vec::new();
        let mut changes = vec![vec![0.0; 3]];
        let mut history = vec![vec![[0.0; 2]; 3]];
        update_ritz_convergence_and_guard_checks(
            &[1.0, 2.0 + 1e-7, 3.0 + 1e-6],
            &[1.0, 2.0, 3.0],
            o,
            0,
            &mut converged,
            &mut active,
            &mut check_bands,
            &mut changes,
            &mut history,
        );
        // Band 0 (occ): 0 < 1e-8 -> converged (guard inactive at 1e-8).
        // Band 1 (occ): 1e-7 >= 1e-8 -> active.
        // Band 2 (empty): 1e-6 < max(5e-8, 5e-6) = 5e-6 -> converged.
        assert_eq!(converged, vec![true, false, true]);
        assert_eq!(active, vec![1]);
        assert!(check_bands.is_empty());

        let mut tight = Options::new(3, 5e-14, 2);
        tight.residual_guard_max_threshold_ha =
            Options::OCCUPIED_RESIDUAL_GUARD_KPOINT_MAX_THRESHOLD_HA;
        update_ritz_convergence_and_guard_checks(
            &[1.0, 2.0, 3.0],
            &[1.0, 2.0, 3.0],
            tight,
            0,
            &mut converged,
            &mut active,
            &mut check_bands,
            &mut changes,
            &mut history,
        );
        assert_eq!(check_bands, vec![0, 1]);
        // Band 0 passes guard; band 1 fails guard and is demoted back to active.
        apply_occupied_residual_guard(
            &check_bands,
            &[1e-20, 1e-12],
            tight,
            &mut converged,
            &mut active,
        );
        assert_eq!(converged, vec![true, false, true]);
        assert_eq!(active, vec![1]);
        assert!(!should_restart(1, 0, 1, 20, 6, 6));
        assert!(should_restart(1, 1, 1, 20, 6, 6));

        // 4. Ideal reset decision and guard fallback.
        let mut disabled = false;
        assert_eq!(
            decide_ideal_reset(1, disabled, iter),
            IdealResetAction::CheckNorms
        );
        assert!(assess_ideal_reset_norms(
            &[1.0, 1.0 + 1e-14],
            &mut disabled,
            iter
        ));
        assert!(!disabled);
        assert!(!assess_ideal_reset_norms(
            &[1.0, 1.0 + 1e-2],
            &mut disabled,
            iter
        ));
        assert!(disabled);
        assert_eq!(
            decide_ideal_reset(2, disabled, iter),
            IdealResetAction::Disabled
        );
    }

    #[test]
    fn occupied_residual_guard_prevents_early_ritz_change_retirement() {
        let dim = 28;
        let bands = 4;
        let occupied = 2;
        let h = border_fixture(dim, 17, false);
        let diag_full: Vec<f64> = (0..dim).map(|i| h[(i, i)].re).collect();
        let mut o = Options::new(bands, 5e-14, occupied);
        o.max_iterations = 60;
        o.return_hx = true;
        o.profile = true;
        for b in 0..occupied {
            assert!(o.occupied_residual_threshold(b).is_some());
        }
        for b in occupied..bands {
            assert!(o.occupied_residual_threshold(b).is_none());
        }
        let r_tol = o.occupied_residual_threshold(0).unwrap();
        assert!(
            (r_tol - (Options::OCCUPIED_RESIDUAL_GAP_SCALE_HA.sqrt() * 5e-14_f64.sqrt())).abs()
                < 1e-22
        );

        let run_for = |ranks: usize| -> (Vec<f64>, Matrix, Vec<f64>) {
            let per_rank = dft_mpi::simulate(ranks, |comm| {
                let counts = dft_mpi::block_counts(dim, comm.size());
                let start_row: usize = counts[..comm.rank()].iter().sum();
                let rows: Vec<usize> = (start_row..start_row + counts[comm.rank()]).collect();
                let diag: Vec<f64> = rows.iter().map(|&g| diag_full[g]).collect();
                let mut x0 = Matrix::zeros(rows.len(), bands).unwrap();
                for j in 0..bands {
                    for (i, &g) in rows.iter().enumerate() {
                        x0[(i, j)] = C::new(
                            if g == j {
                                1.0
                            } else {
                                0.03 * ((g + j) as f64).sin()
                            },
                            0.02 * ((g * 3 + j) as f64).cos(),
                        );
                    }
                }
                let mut op = Dense {
                    h: h.clone(),
                    rows: rows.clone(),
                };
                let sol = solve(comm, &mut op, &x0, &diag, o).unwrap();
                assert!(sol.converged[..occupied].iter().all(|&v| v));
                let hx = sol.hx.as_ref().unwrap();
                let mut res_sq = vec![0.0; bands];
                for (j, slot) in res_sq.iter_mut().enumerate() {
                    let ev = sol.eigenvalues[j];
                    let local: f64 = hx
                        .column(j)
                        .iter()
                        .zip(sol.eigenvectors.column(j))
                        .map(|(&a, &b)| (a - ev * b).norm_sqr())
                        .sum();
                    let mut sum = [0.0];
                    comm.tree_sum_f64(&[local], &mut sum).unwrap();
                    *slot = sum[0];
                }
                let mut full_x = Matrix::zeros(dim, occupied).unwrap();
                for j in 0..occupied {
                    for (i, &g) in rows.iter().enumerate() {
                        full_x[(g, j)] = sol.eigenvectors[(i, j)];
                    }
                }
                reduce(comm, &mut full_x).unwrap();
                let residuals: Vec<f64> = res_sq.iter().map(|v| v.sqrt()).collect();
                (sol.eigenvalues, full_x, residuals)
            });
            per_rank.into_iter().next().unwrap()
        };

        let (ev1, x1, res1) = run_for(1);
        let (ev4, x4, res4) = run_for(4);
        for b in 0..occupied {
            assert!(
                res1[b] < r_tol,
                "1-rank band {b} residual {:e} >= r_tol {:e}",
                res1[b],
                r_tol
            );
            assert!(
                res4[b] < r_tol,
                "4-rank band {b} residual {:e} >= r_tol {:e}",
                res4[b],
                r_tol
            );
            assert!((ev1[b] - ev4[b]).abs() < 1e-13);
        }
        // Occupied subspace projector distance ||X_1 X_1^H - X_4 X_4^H||_F directly
        // (avoids sqrt(2*(n - overlap_f2)) floating-point cancellation near 1e-16).
        let mut diff_f2 = 0.0;
        for a in 0..dim {
            for b in 0..dim {
                let p1: C = (0..occupied).map(|k| x1[(a, k)] * x1[(b, k)].conj()).sum();
                let p4: C = (0..occupied).map(|k| x4[(a, k)] * x4[(b, k)].conj()).sum();
                diff_f2 += (p1 - p4).norm_sqr();
            }
        }
        let proj_dist = diff_f2.sqrt();
        assert!(proj_dist < 1e-11, "occupied projector dist {proj_dist:e}");

        // Conditional activation regression: NSCF sentinel f64::MIN_POSITIVE and
        // early/mid-SCF thresholds must NOT activate the tight residual guard.
        let mut o_nscf = Options::new(bands, f64::MIN_POSITIVE, bands);
        o_nscf.max_iterations = 40;
        o_nscf.return_hx = true;
        assert!(o_nscf.occupied_residual_threshold(0).is_none());
        let mut o_early = Options::new(bands, 1e-6, occupied);
        o_early.max_iterations = 40;
        o_early.return_hx = true;
        assert!(o_early.occupied_residual_threshold(0).is_none());

        dft_mpi::simulate(1, |comm| {
            let rows: Vec<usize> = (0..dim).collect();
            let mut x0 = Matrix::zeros(dim, bands).unwrap();
            for j in 0..bands {
                for (i, &g) in rows.iter().enumerate() {
                    x0[(i, j)] = C::new(
                        if g == j {
                            1.0
                        } else {
                            0.03 * ((g + j) as f64).sin()
                        },
                        0.02 * ((g * 3 + j) as f64).cos(),
                    );
                }
            }
            let mut op = Dense {
                h: h.clone(),
                rows: rows.clone(),
            };
            let sol_nscf = solve(comm, &mut op, &x0, &diag_full, o_nscf).unwrap();
            assert!(
                sol_nscf.record.iterations.len() < o_nscf.max_iterations,
                "NSCF sentinel f64::MIN_POSITIVE must converge without demotion collapse"
            );
            let hx = sol_nscf.hx.as_ref().unwrap();
            for (j, &ev) in sol_nscf.eigenvalues.iter().enumerate().take(bands) {
                let res = hx
                    .column(j)
                    .iter()
                    .zip(sol_nscf.eigenvectors.column(j))
                    .map(|(&a, &b)| (a - ev * b).norm_sqr())
                    .sum::<f64>()
                    .sqrt();
                assert!(
                    res < 1e-8,
                    "NSCF band {j} residual {res:e} did not converge"
                );
            }
            let sol_early = solve(comm, &mut op, &x0, &diag_full, o_early).unwrap();
            assert!(sol_early.converged[..occupied].iter().all(|&v| v));
            assert!(
                sol_early.record.iterations.len() < sol_nscf.record.iterations.len(),
                "early-SCF solve should stop earlier than NSCF sentinel"
            );

            // Narrowed residual_guard_bands regression: at the 5e-14 Ha floor,
            // disabling the guard (`residual_guard_bands = 0`) leaves bands on
            // the Ritz-change rule only, while narrowing to `k < occupied`
            // enforces `r_tol` on `0..k` without changing `band_threshold`.
            let mut o_disabled = Options::new(bands, 5e-14, occupied);
            o_disabled.residual_guard_bands = 0;
            o_disabled.max_iterations = 40;
            o_disabled.return_hx = true;
            assert!(o_disabled.occupied_residual_threshold(0).is_none());
            assert_eq!(o_disabled.band_threshold(0), 5e-14);
            let sol_disabled = solve(comm, &mut op, &x0, &diag_full, o_disabled).unwrap();
            assert!(sol_disabled.converged[..occupied].iter().all(|&v| v));

            let mut o_narrow = Options::new(bands, 5e-14, occupied);
            o_narrow.residual_guard_bands = 1;
            o_narrow.max_iterations = 40;
            o_narrow.return_hx = true;
            let r_tol_narrow = o_narrow.occupied_residual_threshold(0).unwrap();
            assert!(o_narrow.occupied_residual_threshold(1).is_none());
            assert_eq!(o_narrow.band_threshold(1), 5e-14);
            let sol_narrow = solve(comm, &mut op, &x0, &diag_full, o_narrow).unwrap();
            assert!(sol_narrow.converged[..occupied].iter().all(|&v| v));
            let hx_narrow = sol_narrow.hx.as_ref().unwrap();
            let ev0 = sol_narrow.eigenvalues[0];
            let res0 = hx_narrow
                .column(0)
                .iter()
                .zip(sol_narrow.eigenvectors.column(0))
                .map(|(&a, &b)| (a - ev0 * b).norm_sqr())
                .sum::<f64>()
                .sqrt();
            assert!(
                res0 < r_tol_narrow,
                "guarded band 0 residual {res0:e} >= r_tol {r_tol_narrow:e}"
            );
        });
    }

    #[test]
    fn explicit_residual_tolerance_overcomes_ulp_ritz_stagnation_counterexample() {
        // Synthetic counterexample reproducing the latent NSCF defect:
        // H is block-diagonal (5 + 15). Bands 0..4 start exact; band 4 (eig 0.75 Ha,
        // ULP = 1.11e-16 Ha) has a 2e-10 contamination in the virtual block so its
        // Ritz-value error (~9e-20 Ha) underflows 0.5*ULP -> delta == 0.0 on iter 1,
        // while its true residual is > 1e-11 Ha (~1.5e-10 Ha).
        let dim = 20;
        let bands = 5;
        let tol = 1e-11;
        let mut h = Matrix::zeros(dim, dim).unwrap();
        let low_eigs = [0.50, 0.55, 0.60, 0.65, 0.75];
        for (i, &e) in low_eigs.iter().enumerate() {
            h[(i, i)] = C::new(e, 0.0);
        }
        for i in bands..dim {
            h[(i, i)] = C::new(3.0 + 0.1 * (i - bands) as f64, 0.0);
            if i + 1 < dim {
                let off = C::new(0.8, 0.4);
                h[(i, i + 1)] = off;
                h[(i + 1, i)] = off.conj();
            }
        }
        let diag_full: Vec<f64> = (0..dim).map(|i| h[(i, i)].re).collect();
        let alpha = 2.0e-10_f64;
        let inv_norm = 1.0 / (1.0 + alpha * alpha).sqrt();

        for ranks in [1, 3] {
            dft_mpi::simulate(ranks, |comm| {
                let counts = dft_mpi::block_counts(dim, comm.size());
                let offset: usize = counts[..comm.rank()].iter().sum();
                let rows: Vec<usize> = (offset..offset + counts[comm.rank()]).collect();
                let diag: Vec<f64> = rows.iter().map(|&g| diag_full[g]).collect();
                let mut x0 = Matrix::zeros(rows.len(), bands).unwrap();
                for (i, &g) in rows.iter().enumerate() {
                    if g < 4 {
                        x0[(i, g)] = C::new(1.0, 0.0);
                    } else if g == 4 {
                        x0[(i, 4)] = C::new(inv_norm, 0.0);
                    } else if g == 5 {
                        x0[(i, 4)] = C::new(alpha * inv_norm, 0.0);
                    }
                }
                let mut op = Dense {
                    h: h.clone(),
                    rows: rows.clone(),
                };

                // Helper computing fresh ||H X - X E||_2 per band via apply_block.
                let fresh_residuals = |op: &mut Dense, sol: &Solution| -> Vec<f64> {
                    let mut hx = Matrix::zeros(rows.len(), bands).unwrap();
                    op.apply_block(comm, &sol.eigenvectors, &mut hx).unwrap();
                    let mut local = vec![0.0; bands];
                    let mut global = vec![0.0; bands];
                    for (j, slot) in local.iter_mut().enumerate() {
                        let ev = sol.eigenvalues[j];
                        *slot = hx
                            .column(j)
                            .iter()
                            .zip(sol.eigenvectors.column(j))
                            .map(|(&a, &b)| (a - ev * b).norm_sqr())
                            .sum();
                    }
                    comm.tree_sum_f64(&local, &mut global).unwrap();
                    global.into_iter().map(f64::sqrt).collect()
                };

                // 1. Control (`f64::MIN_POSITIVE`, `residual_tolerance: None`):
                //    exits prematurely on iter 1 due to ULP Ritz stagnation with
                //    band-4 fresh residual still > 1e-11 Ha.
                let mut o_ctrl = Options::new(bands, f64::MIN_POSITIVE, bands);
                o_ctrl.max_iterations = 20;
                let sol_ctrl = solve(comm, &mut op, &x0, &diag, o_ctrl).unwrap();
                assert_eq!(sol_ctrl.record.iterations.len(), 1);
                assert!(sol_ctrl.converged.iter().all(|&v| v));
                let ctrl_res = fresh_residuals(&mut op, &sol_ctrl);
                assert!(
                    ctrl_res[4] > tol,
                    "control should stall above tol={tol:e}, got {:e}",
                    ctrl_res[4]
                );

                // 2. Fix (`residual_tolerance = Some(tol)`):
                //    retires exact bands 0..3 after iter 0, keeps only band 4 active,
                //    and converges all 5 bands cleanly below `tol` in 1 call.
                let mut o_fix = Options::new(bands, f64::MIN_POSITIVE, bands);
                o_fix.max_iterations = 20;
                o_fix.residual_tolerance = Some(tol);
                let sol_fix = solve(comm, &mut op, &x0, &diag, o_fix).unwrap();
                assert!(
                    sol_fix.record.iterations.len() > 1
                        && sol_fix.record.iterations.len() < o_fix.max_iterations,
                    "expected clean multi-step convergence in 1 call, got {} iters",
                    sol_fix.record.iterations.len()
                );
                assert_eq!(sol_fix.record.iterations[1].active_bands, vec![4]);
                assert!(sol_fix.converged.iter().all(|&v| v));
                let fix_res = fresh_residuals(&mut op, &sol_fix);
                for (b, &r) in fix_res.iter().enumerate() {
                    assert!(
                        r <= tol,
                        "ranks {ranks} band {b} fresh residual {r:e} > tol {tol:e}"
                    );
                }

                // 3. Invalid residual_tolerance must fail closed collectively.
                for bad_tol in [0.0, -1e-11, f64::NAN, f64::INFINITY] {
                    let mut o_bad = Options::new(bands, 1e-8, bands);
                    o_bad.residual_tolerance = Some(bad_tol);
                    assert!(solve(comm, &mut op, &x0, &diag, o_bad).is_err());
                }
            });
        }
    }

    #[test]
    fn buffered_residual_tolerance_clears_cut_near_degenerate_multiplet() {
        // Synthetic counterexample reproducing the DFPT NSCF cut-multiplet stall:
        // bands 4 and 5 are separated by delta = 4e-6 Ha and delocalized across
        // distinct diagonal entries so diagonal preconditioning is inexact.
        // Without buffer bands (n = 5, cap = 10), contraction discards band 5 and
        // band 4 stalls well above tol = 1e-11 Ha; with buffer bands (n = 9,
        // occupied = 5), all 5 requested bands converge in 1 call and stop early.
        let dim = 27;
        let bands = 5;
        let solve_bands = 9;
        let tol = 1e-11;
        let mut eigs = vec![0.0; dim];
        let low = [-0.04, 0.38, 0.383, 0.66, 0.732434, 0.732438, 0.740];
        eigs[..low.len()].copy_from_slice(&low);
        for (idx, slot) in eigs.iter_mut().enumerate().skip(low.len()) {
            *slot = 0.90 + 0.45 * (idx - low.len()) as f64;
        }

        // Deterministic unitary Q from Givens rotations.
        let mut q = Matrix::zeros(dim, dim).unwrap();
        for i in 0..dim {
            q[(i, i)] = C::new(1.0, 0.0);
        }
        let apply_givens = |m: &mut Matrix, p: usize, r: usize, theta: f64, phi: f64| {
            let ct = theta.cos();
            let st = theta.sin();
            let ep = C::new(phi.cos(), phi.sin());
            let em = ep.conj();
            for row in 0..dim {
                let qp = m[(row, p)];
                let qr = m[(row, r)];
                m[(row, p)] = qp * ct - qr * (em * st);
                m[(row, r)] = qp * (ep * st) + qr * ct;
            }
        };
        for b in [4usize, 5, 6] {
            for k in 7..dim {
                let theta = 0.22 / (1.0 + 0.25 * (k - 7) as f64);
                let phi = 0.7 * b as f64 + 0.43 * k as f64;
                apply_givens(&mut q, b, k, theta, phi);
            }
        }
        for k in 7..(dim - 1) {
            apply_givens(&mut q, k, k + 1, 0.18, 0.5 * k as f64);
        }

        // H = Q diag(eigs) Q^H, explicitly hermitized.
        let mut h = Matrix::zeros(dim, dim).unwrap();
        for i in 0..dim {
            for j in 0..dim {
                let mut sum = C::new(0.0, 0.0);
                for (k, &ev) in eigs.iter().enumerate() {
                    sum += q[(i, k)] * C::new(ev, 0.0) * q[(j, k)].conj();
                }
                h[(i, j)] = sum;
            }
        }
        for i in 0..dim {
            h[(i, i)] = C::new(h[(i, i)].re, 0.0);
            for j in (i + 1)..dim {
                let avg = (h[(i, j)] + h[(j, i)].conj()) * 0.5;
                h[(i, j)] = avg;
                h[(j, i)] = avg.conj();
            }
        }
        let diag_full: Vec<f64> = (0..dim).map(|i| h[(i, i)].re).collect();

        // Full X5: cols 0..4 exact, col 4 mixes Q[:,4] + 2e-5 Q[:,5] + 5e-2 Q[:,7].
        let mut x5_full = Matrix::zeros(dim, bands).unwrap();
        for col in 0..4 {
            for row in 0..dim {
                x5_full[(row, col)] = q[(row, col)];
            }
        }
        let mut norm2 = 0.0;
        for row in 0..dim {
            let v = q[(row, 4)] + q[(row, 5)] * 2.0e-5 + q[(row, 7)] * 5.0e-2;
            x5_full[(row, 4)] = v;
            norm2 += v.norm_sqr();
        }
        let inv = 1.0 / norm2.sqrt();
        for row in 0..dim {
            x5_full[(row, 4)] *= inv;
        }

        // Extend X5 -> X9 by 2-pass CGS of canonical basis vectors (mirroring extend_k_orbitals).
        let mut x9_full = Matrix::zeros(dim, solve_bands).unwrap();
        for col in 0..bands {
            for row in 0..dim {
                x9_full[(row, col)] = x5_full[(row, col)];
            }
        }
        let mut filled = bands;
        for basis_idx in 0..dim {
            if filled == solve_bands {
                break;
            }
            let mut col = vec![C::new(0.0, 0.0); dim];
            col[basis_idx] = C::new(1.0, 0.0);
            for _ in 0..2 {
                for prev in 0..filled {
                    let dot: C = (0..dim).map(|r| x9_full[(r, prev)].conj() * col[r]).sum();
                    for (r, slot) in col.iter_mut().enumerate() {
                        *slot -= dot * x9_full[(r, prev)];
                    }
                }
            }
            let nrm = col.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
            if nrm > 1e-6 {
                for (r, &v) in col.iter().enumerate() {
                    x9_full[(r, filled)] = v / nrm;
                }
                filled += 1;
            }
        }
        assert_eq!(filled, solve_bands);

        for ranks in [1, 3] {
            dft_mpi::simulate(ranks, |comm| {
                let counts = dft_mpi::block_counts(dim, comm.size());
                let offset: usize = counts[..comm.rank()].iter().sum();
                let rows: Vec<usize> = (offset..offset + counts[comm.rank()]).collect();
                let diag: Vec<f64> = rows.iter().map(|&g| diag_full[g]).collect();
                let slice_start = |full: &Matrix, cols: usize| -> Matrix {
                    let mut m = Matrix::zeros(rows.len(), cols).unwrap();
                    for j in 0..cols {
                        for (i, &g) in rows.iter().enumerate() {
                            m[(i, j)] = full[(g, j)];
                        }
                    }
                    m
                };
                let x5 = slice_start(&x5_full, bands);
                let x9 = slice_start(&x9_full, solve_bands);
                let mut op = Dense {
                    h: h.clone(),
                    rows: rows.clone(),
                };
                let fresh_leading_res =
                    |op: &mut Dense, sol: &Solution, count: usize| -> Vec<f64> {
                        let mut lead = Matrix::zeros(rows.len(), count).unwrap();
                        for j in 0..count {
                            lead.column_mut(j)
                                .copy_from_slice(sol.eigenvectors.column(j));
                        }
                        let mut hx = Matrix::zeros(rows.len(), count).unwrap();
                        op.apply_block(comm, &lead, &mut hx).unwrap();
                        let mut local = vec![0.0; count];
                        let mut global = vec![0.0; count];
                        for (j, slot) in local.iter_mut().enumerate() {
                            let ev = sol.eigenvalues[j];
                            *slot = hx
                                .column(j)
                                .iter()
                                .zip(lead.column(j))
                                .map(|(&a, &b)| (a - ev * b).norm_sqr())
                                .sum();
                        }
                        comm.tree_sum_f64(&local, &mut global).unwrap();
                        global.into_iter().map(f64::sqrt).collect()
                    };

                // 1. Unbuffered (n = 5, occupied = 5): stalls well above 1e-11 Ha even after 5 calls.
                let mut o_unbuf = Options::new(bands, f64::MIN_POSITIVE, bands);
                o_unbuf.max_iterations = 20;
                o_unbuf.residual_tolerance = Some(tol);
                let mut vecs = x5;
                let mut unbuf_max = f64::INFINITY;
                for _ in 0..5 {
                    let sol = solve(comm, &mut op, &vecs, &diag, o_unbuf).unwrap();
                    unbuf_max = fresh_leading_res(&mut op, &sol, bands)
                        .into_iter()
                        .fold(0.0_f64, f64::max);
                    vecs = sol.eigenvectors;
                }
                assert!(
                    unbuf_max > 1e-9,
                    "expected unbuffered cut-multiplet stall > 1e-9 Ha, got {unbuf_max:e}"
                );

                // 2. Buffered (n = 9, occupied = 5): converges all 5 requested bands in 1 call
                //    and stops early without waiting for buffer bands 5..9.
                let mut o_buf = Options::new(solve_bands, f64::MIN_POSITIVE, bands);
                o_buf.max_iterations = 20;
                o_buf.residual_tolerance = Some(tol);
                let sol_buf = solve(comm, &mut op, &x9, &diag, o_buf).unwrap();
                assert!(
                    sol_buf.record.iterations.len() < o_buf.max_iterations,
                    "buffered solve should finish in 1 call, got {} iters",
                    sol_buf.record.iterations.len()
                );
                assert!(sol_buf.converged[..bands].iter().all(|&v| v));
                let buf_res = fresh_leading_res(&mut op, &sol_buf, bands);
                for (b, &r) in buf_res.iter().enumerate() {
                    assert!(
                        r <= tol,
                        "ranks {ranks} buffered band {b} residual {r:e} > tol {tol:e}"
                    );
                }

                // 3. occupied == 0 must NOT vacuously stop early; requires all solve_bands.
                let mut o_zero = Options::new(solve_bands, f64::MIN_POSITIVE, 0);
                o_zero.max_iterations = 20;
                o_zero.residual_tolerance = Some(tol);
                let sol_zero = solve(comm, &mut op, &x9, &diag, o_zero).unwrap();
                assert!(
                    sol_zero.record.iterations.len() > sol_buf.record.iterations.len(),
                    "occupied == 0 must not stop on empty prefix"
                );
            });
        }
    }

    #[test]
    fn occupied_residual_guard_tight_scf_subfloor_window_and_guard_off_control() {
        // Covers the sub-floor tight-SCF regime (6e-14 < tau <= 1e-12 Ha) where
        // low-nelec cells reach O(1e-13 Ha) before clamping to the 5e-14 Ha floor,
        // plus guard-off / above-ceiling unaffected controls.
        let dim = 28;
        let bands = 4;
        let occupied = 2;
        let h = border_fixture(dim, 17, false);
        let diag_full: Vec<f64> = (0..dim).map(|i| h[(i, i)].re).collect();

        let make_start = |rows: &[usize]| -> Matrix {
            let mut x0 = Matrix::zeros(rows.len(), bands).unwrap();
            for j in 0..bands {
                for (i, &g) in rows.iter().enumerate() {
                    x0[(i, j)] = C::new(
                        if g == j {
                            1.0
                        } else {
                            0.03 * ((g + j) as f64).sin()
                        },
                        0.02 * ((g * 3 + j) as f64).cos(),
                    );
                }
            }
            x0
        };

        let solve_full = |ranks: usize, o: Options| -> (Vec<f64>, Matrix, Vec<f64>) {
            let per_rank = dft_mpi::simulate(ranks, |comm| {
                let counts = dft_mpi::block_counts(dim, comm.size());
                let start_row: usize = counts[..comm.rank()].iter().sum();
                let rows: Vec<usize> = (start_row..start_row + counts[comm.rank()]).collect();
                let diag: Vec<f64> = rows.iter().map(|&g| diag_full[g]).collect();
                let x0 = make_start(&rows);
                let mut op = Dense {
                    h: h.clone(),
                    rows: rows.clone(),
                };
                let sol = solve(comm, &mut op, &x0, &diag, o).unwrap();
                assert!(sol.converged[..occupied].iter().all(|&v| v));
                let hx = sol.hx.as_ref().unwrap();
                let mut res_sq = vec![0.0; bands];
                for (j, slot) in res_sq.iter_mut().enumerate() {
                    let ev = sol.eigenvalues[j];
                    let local: f64 = hx
                        .column(j)
                        .iter()
                        .zip(sol.eigenvectors.column(j))
                        .map(|(&a, &b)| (a - ev * b).norm_sqr())
                        .sum();
                    let mut sum = [0.0];
                    comm.tree_sum_f64(&[local], &mut sum).unwrap();
                    *slot = sum[0];
                }
                let mut full_x = Matrix::zeros(dim, occupied).unwrap();
                for j in 0..occupied {
                    for (i, &g) in rows.iter().enumerate() {
                        full_x[(g, j)] = sol.eigenvectors[(i, j)];
                    }
                }
                reduce(comm, &mut full_x).unwrap();
                (
                    sol.eigenvalues,
                    full_x,
                    res_sq.into_iter().map(f64::sqrt).collect(),
                )
            });
            per_rank.into_iter().next().unwrap()
        };

        // 1. Tight-SCF sub-floor regime (1e-13 Ha and 1e-12 Ha): guard active across 1 vs 4 ranks.
        for tau in [1.0e-13, 1.0e-12] {
            let mut o = Options::new(bands, tau, occupied);
            o.residual_guard_max_threshold_ha =
                Options::OCCUPIED_RESIDUAL_GUARD_KPOINT_MAX_THRESHOLD_HA;
            o.max_iterations = 60;
            o.return_hx = true;
            let r_tol = o
                .occupied_residual_threshold(0)
                .expect("guard must be active in (6e-14, 1e-12] Ha");
            assert!(o.occupied_residual_threshold(occupied).is_none());

            let (ev1, x1, res1) = solve_full(1, o);
            let (ev4, x4, res4) = solve_full(4, o);
            for b in 0..occupied {
                assert!(
                    res1[b] < r_tol,
                    "tau={tau:e} 1-rank band {b} res {:e} >= {:e}",
                    res1[b],
                    r_tol
                );
                assert!(
                    res4[b] < r_tol,
                    "tau={tau:e} 4-rank band {b} res {:e} >= {:e}",
                    res4[b],
                    r_tol
                );
                assert!(
                    (ev1[b] - ev4[b]).abs() < 1e-12,
                    "tau={tau:e} ev diff {:e}",
                    (ev1[b] - ev4[b]).abs()
                );
            }
            let mut proj_diff_sq = 0.0;
            for i in 0..dim {
                for j in 0..dim {
                    let mut p1 = C::new(0.0, 0.0);
                    let mut p4 = C::new(0.0, 0.0);
                    for b in 0..occupied {
                        p1 += x1[(i, b)] * x1[(j, b)].conj();
                        p4 += x4[(i, b)] * x4[(j, b)].conj();
                    }
                    proj_diff_sq += (p1 - p4).norm_sqr();
                }
            }
            assert!(
                proj_diff_sq.sqrt() < 1e-10,
                "tau={tau:e} occupied subspace projector diff {:e} >= 1e-10",
                proj_diff_sq.sqrt()
            );
        }

        // 2. Guard-off unaffected controls (> 1e-12 Ha, default 5e-9 Ha, and NSCF MIN_POSITIVE):
        // default Options must be bit-identical to explicit residual_guard_bands = 0.
        for tau in [1.01e-12, 5.0e-9, f64::MIN_POSITIVE] {
            let mut o_default = Options::new(bands, tau, occupied);
            o_default.residual_guard_max_threshold_ha =
                Options::OCCUPIED_RESIDUAL_GUARD_KPOINT_MAX_THRESHOLD_HA;
            o_default.max_iterations = 60;
            o_default.return_hx = true;
            assert!(
                o_default.occupied_residual_threshold(0).is_none(),
                "guard must remain inactive at tau={tau:e}"
            );
            let mut o_off = o_default;
            o_off.residual_guard_bands = 0;

            let (ev_def, x_def, _) = solve_full(4, o_default);
            let (ev_off, x_off, _) = solve_full(4, o_off);
            let def_bits: Vec<u64> = ev_def.iter().map(|v| v.to_bits()).collect();
            let off_bits: Vec<u64> = ev_off.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                def_bits, off_bits,
                "tau={tau:e} eigenvalues altered outside guard window"
            );
            for j in 0..occupied {
                for i in 0..dim {
                    assert_eq!(
                        (x_def[(i, j)].re.to_bits(), x_def[(i, j)].im.to_bits()),
                        (x_off[(i, j)].re.to_bits(), x_off[(i, j)].im.to_bits()),
                        "tau={tau:e} eigenvector bit mismatch at ({i},{j})"
                    );
                }
            }
        }
    }
}
