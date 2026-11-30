//! Constrained RPA core (R4B-CRPA slice 1; design
//! `docs/roadmap/crpa-r4-design.md` sections 4-6, ADR 0063).
//!
//! - Constraint factors `c_nm` (`weighted`: `1 - p_nk p_m,k+q`, Sasioglu,
//!   Friedrich, Bluegel PRB 83, 121101 (2011); `band`: window exclusion,
//!   Aryasetiawan et al. PRB 70, 195104 (2004)) and the per-column chi0
//!   weights `s_k c (f_n - f_m)` for ordered pairs `f_n > f_m` (design 4.1)
//!   with the constrained-gap guard (design 4.3).
//! - Wannier pair densities (design 5.1):
//!   `M^q_ij(G) = (1/N_k) sum_k [U(k)^H R^{k,q}(G) U(k+q)]_ij`,
//!   `R_mn = rho_mn^k(q+G)` for window bands m at k, n at k+q.
//! - Contraction (design 5.3): `S = v^1/2 M` (columns: index pairs (a, b),
//!   column `a N + b` holds `M_ab`), `V^q = S^H S`, `U^q = S^H (1 - X_r)^-1 S`
//!   with one Cholesky of `B = 1 - X_r` per q and frequency; the screening
//!   correction `S^H (B^-1 S - S)` is formed on the response sphere, the bare
//!   part on the bare sphere.
//! - Tensor (design 5.2): `U_{ij,kl} = (1/(N_k Omega)) sum_q sum_GG'
//!   conj(M^q_ji(G)) W_GG'(q) M^q_kl(G')`, stored as the pair-space matrix
//!   `T[(j i), (k l)]` (Hermitian positive semidefinite for V and U).
//! - q = 0 (design 5.4 with the head of ADR 0063): the G = 0 head is the
//!   constant `H(E)` of [`crate::coulomb`] on the density-density entries
//!   (`M^0_ij(0) = delta_ij`); body over G != 0 with `(1 - X)^-1_BB = B^-1 +
//!   B^-1 x x^H B^-1 / eps_M(q^)` (the second term direction-averaged over the
//!   q = 0 cell); the wings are odd in q^ and drop.
//! - Reductions: Kanamori U, U', J and the Hubbard averages UU, JJ (Vaugier,
//!   Jiang, Biermann PRB 86, 165105 (2012)).
use crate::{
    ResponseError,
    chi0::Chi0,
    coulomb::{self, MeshCell, Q0Scheme},
    input, numerical,
    pair::PairFft,
    transitions::{KOrbitals, Transitions},
};
use dft_mpi::Collective;
use dft_numerics::linalg::{ComplexMatrix, MatrixOp, gemm, hermitian_cholesky, hermitian_eigh};
use num_complex::Complex64 as C;
use std::f64::consts::PI;

/// Constraint scheme (`[crpa] scheme`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scheme {
    /// `c = 1 - p_n p_m` (default, design 4.2).
    Weighted,
    /// `c = 0` if n is in W(k) and m in W(k+q), else 1.
    Band,
    /// No constraint (`c = 1`): the full RPA (limit checks).
    None,
}
impl Scheme {
    pub fn name(self) -> &'static str {
        match self {
            Self::Weighted => "weighted",
            Self::Band => "band",
            Self::None => "none",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "weighted" => Some(Self::Weighted),
            "band" => Some(Self::Band),
            "none" => Some(Self::None),
            _ => None,
        }
    }
}

/// Per-band data of the constraint: occupation fraction f in [0, 1]
/// (no spin factor), subspace weight p in [0, 1], window membership.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BandFactor {
    pub occupation: f64,
    pub weight: f64,
    pub in_window: bool,
}

/// `c_nm` of a scheme (design 4.2), in [0, 1].
pub fn constraint(scheme: Scheme, left: BandFactor, right: BandFactor) -> f64 {
    match scheme {
        Scheme::None => 1.,
        Scheme::Band => {
            if left.in_window && right.in_window {
                0.
            } else {
                1.
            }
        }
        Scheme::Weighted => {
            let c = 1. - left.weight * right.weight;
            if c <= CONSTRAINT_ZERO { 0. } else { c.min(1.) }
        }
    }
}

/// Weighted-scheme factors `1 - p_n p_m` at or below this value are exact
/// zeros (the pair is removed). Two weights of an isolated target are 1 only
/// up to roundoff (`p = 1 +- 1e-16`), so without the snap the product fell
/// on either side of 1 with the MPI rank count and the same pair was
/// `removed` on one run and `kept` with a weight of ~1e-16 on another
/// (SrVO3 t2g, dev08 2026-11-30: kept/removed 55243/161 at np = 1,
/// 55302/102 at np = 4). The same numerical zero as the Loewdin handoff
/// gate and [`GUARD_FACTOR`] (1e-12): far above roundoff of `p` and far below
/// any physical constraint; a removed column's weight would have been at most
/// this value times `f_n - f_m`. The only change for fixed occupations: the
/// Si sp3 smoke (window bands 1-11) has 311 columns with `0 < c <= 1e-13`
/// (bands lying in the orbital span to roundoff) that were kept with weights
/// of ~1e-14 and are now removed (static UU moves by 8e-16 relative).
pub const CONSTRAINT_ZERO: f64 = 1e-12;

/// Default energy tolerance (Ha) of a degenerate band group for the
/// weighted scheme (a numerical zero, as the gap floor of ADR 0054 item 8).
pub const DEGENERACY_TOLERANCE: f64 = 1e-6;

/// Per-band weights averaged over degenerate groups (consecutive ascending
/// energies closer than `tolerance`), returning the number of groups with
/// more than one band. Per-band `p_m` depends on the arbitrary basis of a
/// degenerate eigenspace (only its group sum is invariant); with the group
/// mean the factor `1 - p_n p_m` is constant on every degenerate block, so
/// the weighted chi0_r is invariant under rotations inside degenerate sets
/// and time-reversal consistent (ADR 0063 item 3). Weights already constant
/// on each group (isolated manifolds, p in {0, 1}) are unchanged.
pub fn degenerate_group_mean(energies: &[f64], weights: &mut [f64], tolerance: f64) -> usize {
    let mut groups = 0;
    let mut start = 0;
    while start < energies.len() {
        let mut end = start + 1;
        while end < energies.len() && energies[end] - energies[end - 1] < tolerance {
            end += 1;
        }
        if end - start > 1 {
            groups += 1;
            let mean = weights[start..end].iter().sum::<f64>() / (end - start) as f64;
            if weights[start..end].iter().any(|w| *w != weights[start]) {
                weights[start..end].fill(mean);
            }
        }
        start = end;
    }
    groups
}

/// A window boundary that splits a degenerate band group (the grouping of
/// [`degenerate_group_mean`]: consecutive ascending energies closer than the
/// tolerance).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowCut {
    /// Band `inside` (in the window) and band `outside` (not in it) belong
    /// to one degenerate group.
    Split { inside: usize, outside: usize },
    /// The window contains the highest solved band `top`, so the band above
    /// it is unknown and a group may continue there.
    ReachesTop { top: usize },
}

/// The first degenerate group of `energies` (ascending, Ha; grouping of
/// [`degenerate_group_mean`]) that `window` (band indices, ascending,
/// without duplicates) cuts while carrying weight in it: a group is cut when
/// some band of the group is outside the window (or the group holds the
/// highest solved band, so it may continue above the solved bands) and some
/// band of the group inside the window has `carries(band)` (its gauge row is
/// nonzero; use `|_| true` before a gauge exists). `None`: every group that
/// carries weight lies wholly inside the window and below the top.
///
/// Why it matters (R4B-CRPA MPI defect, 2026-11-29): a gauge built on a
/// window that holds only part of a degenerate eigenspace depends on the
/// arbitrary basis the eigensolver returns inside that eigenspace. The
/// Loewdin gauge, the Wannier functions and every tensor built from them
/// then change by O(1) on that group when the Hamiltonian changes by
/// roundoff, e.g. between MPI rank counts (whose SCF densities agree only to
/// about 1e-14): Si sp3 `band_range = [1, 12]` cuts the band 12/13 pair at
/// 7 of 27 k points and moved the bare tensor by ~1e-3 relative between
/// np = 1, 2, 3, 4, 8. Whole groups are rotation covariant (ADR 0059 A7).
pub fn degenerate_window_cut(
    energies: &[f64],
    window: &[usize],
    tolerance: f64,
    carries: impl Fn(usize) -> bool,
) -> Option<WindowCut> {
    let n = energies.len();
    let inside = |b: usize| window.binary_search(&b).is_ok();
    let mut start = 0;
    while start < n {
        let mut end = start + 1;
        while end < n && energies[end] - energies[end - 1] < tolerance {
            end += 1;
        }
        let loaded = (start..end).find(|&b| inside(b) && carries(b));
        if let Some(b) = loaded {
            if let Some(outside) = (start..end).find(|&o| !inside(o)) {
                return Some(WindowCut::Split { inside: b, outside });
            }
            if end == n {
                return Some(WindowCut::ReachesTop { top: n - 1 });
            }
        }
        start = end;
    }
    None
}

/// Guard threshold on `c (f_n - f_m)` (design 4.3).
pub const GUARD_FACTOR: f64 = 1e-12;

/// Counters of [`column_weights`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WeightStats {
    /// Columns with a positive weight.
    pub kept: u64,
    /// Columns removed by the constraint (`c (f_n - f_m) = 0` with f_n > f_m).
    pub removed: u64,
    /// Columns with `0 < c (f_n - f_m) <= 1e-12` and `|D| < gap_floor`
    /// (dropped, design 4.3).
    pub dropped: u64,
    /// Largest `c (f_n - f_m)` among the dropped columns.
    pub dropped_max_factor: f64,
    /// Kept columns in the degenerate limit (`|D|` below the degeneracy
    /// tolerance, weight from `df/de`; [`DegenerateLimit`]).
    pub limit: u64,
}
impl WeightStats {
    pub fn merge(&mut self, o: &Self) {
        self.limit += o.limit;
        self.kept += o.kept;
        self.removed += o.removed;
        self.dropped += o.dropped;
        self.dropped_max_factor = self.dropped_max_factor.max(o.dropped_max_factor);
    }
}

/// A transition that violates the constrained-gap guard (column indices
/// into the left list and the right block). `missing_width`: a
/// near-degenerate pair with fractional occupations met no Fermi-Dirac
/// width (the degenerate limit needs `theta`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GuardViolation {
    pub left: usize,
    pub right: usize,
    pub factor: f64,
    pub delta: f64,
    pub missing_width: bool,
}

/// The degenerate (intraband) limit of the transition weights for one
/// transition block (CRPA-FD-GUARD, ADR 0063 amendment 2026-11-30).
///
/// For a pair with `|D| = |e_n - e_m| < tolerance` the difference quotient
/// `(f_n - f_m) / D` (noise-dominated when the split is roundoff or SCF
/// noise) is replaced by its analytic limit, the Fermi-Dirac derivative at
/// the pair's mean energy,
/// `df/de = -f (1 - f) / theta` with `f = (f_n + f_m) / 2`,
/// where `f` is the occupation fraction of the channel maximum (in [0, 1],
/// no spin factor; the spin factor is in `s_k`) and
/// `f(e) = 1 / (1 + exp((e - mu) / theta))`. The mean of the two delivered
/// fractions equals `f` at the mean energy to O(D^2), so the limit and the
/// explicit quotient agree to O((D / theta)^2) at the switch. Occupations
/// are used as delivered (never averaged). Each unordered near-degenerate
/// pair is counted once, in the orientation `e_n < e_m` (ties: the state
/// with the smaller (k index, band index) on the left), independent of the
/// noise in `f`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DegenerateLimit {
    /// `|D|` below this value (Ha) takes the limit form
    /// ([`DEGENERACY_TOLERANCE`] by default).
    pub tolerance: f64,
    /// Fermi-Dirac width (Ha); `None` for fixed occupations.
    pub theta: Option<f64>,
    /// Mesh index of the left (k) and right (k + q) states.
    pub k_left: usize,
    pub k_right: usize,
    /// Band index of the first right column of the block.
    pub right_start: usize,
}

/// Smallest `|D|` (Ha) used for the effective energy of a limit column: at
/// w = 0 the column contributes exactly `2 s_k c df/de` for any nonzero
/// value; at w > 0 the limit form `2 s_k c df/de D^2 / (D^2 + w^2)` of a
/// pair with D = 0 is zero, reproduced to `(1e-12 / w)^2`.
pub const LIMIT_MIN_DELTA: f64 = 1e-12;

/// Column weights of one transition block (columns `n * count + t`, the
/// layout of [`Transitions::block`]): `s_k c (f_n - f_m)` for `f_n > f_m`,
/// zero otherwise (design 4.1). With `c = 1`, `f in {0, 1}` the weight is
/// `s_k` bit for bit (R2/R3 reduction). `out` is reused scratch.
///
/// Near-degenerate pairs (`|D| < limit.tolerance`) take the degenerate
/// limit of [`DegenerateLimit`]: weight `s_k c f (1 - f) / theta x |D'|`
/// with the effective energy `D' = -max(|D|, LIMIT_MIN_DELTA)` written to
/// `delta_out` (the accumulator forms `weight 2 D' / (D'^2 + w^2)`, i.e.
/// `2 s_k c df/de D'^2 / (D'^2 + w^2)`); their column indices are appended
/// to `limit_columns` (the caller zeroes their q -> 0 slopes: the intraband
/// head of a metal is not part of slice 1). Every other column keeps its
/// delta. Fixed occupations: every near-degenerate pair has `f_n = f_m`
/// (`f (1 - f) = 0`), so nothing changes bit for bit.
///
/// Guard (design 4.3): a weighted column whose two states both carry target
/// weight (`p_n p_m > CONSTRAINT_ZERO`) with `|D|` below `gap_floor` and a
/// weight factor above [`GUARD_FACTOR`] rejects (an entangled target); so
/// does an ordered pair whose occupied state lies above the emptier one by
/// at least the tolerance, and a NaN. Pairs with one state outside the
/// target (`1 - p_n p_m = 1`) or a zero constraint are never rejected for
/// a small `D`.
#[allow(clippy::too_many_arguments)]
pub fn column_weights(
    scheme: Scheme,
    left: &[BandFactor],
    right: &[BandFactor],
    delta: &[f64],
    s_k: f64,
    gap_floor: f64,
    limit: &DegenerateLimit,
    out: &mut Vec<f64>,
    delta_out: &mut Vec<f64>,
    limit_columns: &mut Vec<usize>,
    stats: &mut WeightStats,
) -> Result<(), GuardViolation> {
    let count = right.len();
    out.clear();
    delta_out.clear();
    limit_columns.clear();
    let violation = |n, t, factor, delta, missing_width| GuardViolation {
        left: n,
        right: t,
        factor,
        delta,
        missing_width,
    };
    for (n, l) in left.iter().enumerate() {
        for (t, r) in right.iter().enumerate() {
            let column = n * count + t;
            let d = delta[column];
            let mut w = 0.;
            let mut d_out = d;
            let both_target = l.weight * r.weight > CONSTRAINT_ZERO;
            if d.is_nan() {
                return Err(violation(n, t, f64::NAN, d, false));
            }
            if d.abs() < limit.tolerance {
                // Degenerate limit: one orientation per unordered pair.
                let m = limit.right_start + t;
                let first = d < 0. || (d == 0. && (limit.k_left, n) < (limit.k_right, m));
                let f = 0.5 * (l.occupation + r.occupation);
                let v = f * (1. - f);
                if first && v > 0. {
                    let c = constraint(scheme, *l, *r);
                    let Some(theta) = limit.theta else {
                        return Err(violation(n, t, v, d, true));
                    };
                    if c == 0. {
                        stats.removed += 1;
                    } else if both_target && d.abs() < gap_floor && c * v > GUARD_FACTOR {
                        return Err(violation(n, t, c * v, d, false));
                    } else {
                        let e = d.abs().max(LIMIT_MIN_DELTA);
                        w = s_k * c * v / theta * e;
                        d_out = -e;
                        limit_columns.push(column);
                        stats.kept += 1;
                        stats.limit += 1;
                    }
                }
            } else if l.occupation > r.occupation {
                let x = constraint(scheme, *l, *r) * (l.occupation - r.occupation);
                if x == 0. {
                    stats.removed += 1;
                } else if d < 0. && (-d >= gap_floor || !both_target) {
                    w = s_k * x;
                    stats.kept += 1;
                } else if x > GUARD_FACTOR || d >= gap_floor {
                    // A target pair below the floor (entangled), or an
                    // ordered pair whose left state lies above the right one.
                    return Err(violation(n, t, x, d, false));
                } else {
                    stats.dropped += 1;
                    stats.dropped_max_factor = stats.dropped_max_factor.max(x);
                }
            }
            out.push(w);
            delta_out.push(d_out);
        }
    }
    Ok(())
}

/// Accumulator of the Wannier pair densities `M^q` on one response (bare)
/// sphere: `N_G x N_orb^2`, column `i N + j` = `M_ij`.
pub struct WannierPairs {
    n_orb: usize,
    m: ComplexMatrix,
    left: ComplexMatrix,
    right: ComplexMatrix,
    t: ComplexMatrix,
}

impl WannierPairs {
    pub fn new(n_g: usize, n_orb: usize) -> Result<Self, ResponseError> {
        if n_g == 0 || n_orb == 0 {
            return Err(input("WannierPairs: empty sphere or subspace"));
        }
        let z = |r, c| ComplexMatrix::zeros(r, c).map_err(numerical);
        Ok(Self {
            n_orb,
            m: z(n_g, n_orb * n_orb)?,
            left: z(0, 0)?,
            right: z(0, 0)?,
            t: z(0, 0)?,
        })
    }
    pub fn n_orb(&self) -> usize {
        self.n_orb
    }

    /// Add `weight [U(k)^H R^{k,q} U(k+q)]` for one k: `left` orbitals at k
    /// with window `left_window` and gauge `left_gauge` (`|W| x N_orb`),
    /// right orbitals at k' (`k + q = k' + shift`) likewise. `fft` is the
    /// pair FFT of this sphere.
    #[allow(clippy::too_many_arguments)]
    pub fn add_k(
        &mut self,
        dims: [usize; 3],
        fft: &mut PairFft,
        left: KOrbitals<'_>,
        left_window: &[usize],
        left_gauge: &ComplexMatrix,
        right: KOrbitals<'_>,
        right_window: &[usize],
        right_gauge: &ComplexMatrix,
        shift: [i32; 3],
        weight: f64,
    ) -> Result<(), ResponseError> {
        let n = self.n_orb;
        let (wl, wr) = (left_window.len(), right_window.len());
        if left_gauge.rows() != wl
            || right_gauge.rows() != wr
            || left_gauge.cols() != n
            || right_gauge.cols() != n
            || wl == 0
            || wr == 0
            || fft.response_len() != self.m.rows()
        {
            return Err(input("WannierPairs: window or gauge shapes"));
        }
        gather_columns(left.coefficients, left_window, &mut self.left)?;
        gather_columns(right.coefficients, right_window, &mut self.right)?;
        let le: Vec<f64> = left_window.iter().map(|&b| left.energies[b]).collect();
        let re: Vec<f64> = right_window.iter().map(|&b| right.energies[b]).collect();
        let lo = KOrbitals {
            miller: left.miller,
            coefficients: &self.left,
            energies: &le,
        };
        let ro = KOrbitals {
            miller: right.miller,
            coefficients: &self.right,
            energies: &re,
        };
        let mut transitions = Transitions::new(dims, lo, wl, right.miller, shift)?;
        let block = transitions.block(fft, ro, 0..wr, None)?;
        let pairs = block.pairs; // columns m * wr + t
        let n_g = pairs.rows();
        // T[:, (m, j)] = sum_t R[:, (m, t)] U_r[t, j].
        if self.t.rows() != n_g || self.t.cols() != wl * n {
            self.t = ComplexMatrix::zeros(n_g, wl * n).map_err(numerical)?;
        } else {
            self.t.as_mut_slice().fill(C::default());
        }
        for m in 0..wl {
            for j in 0..n {
                let col = self.t.column_mut(m * n + j);
                for t in 0..wr {
                    let u = right_gauge[(t, j)];
                    if u == C::default() {
                        continue;
                    }
                    for (c, r) in col.iter_mut().zip(pairs.column(m * wr + t)) {
                        *c += r * u;
                    }
                }
            }
        }
        // M[:, (i, j)] += weight sum_m conj(U_l[m, i]) T[:, (m, j)].
        for i in 0..n {
            for m in 0..wl {
                let u = left_gauge[(m, i)].conj() * weight;
                if u == C::default() {
                    continue;
                }
                for j in 0..n {
                    let (src, dst) = (m * n + j, i * n + j);
                    for g in 0..n_g {
                        let v = self.t[(g, src)] * u;
                        self.m[(g, dst)] += v;
                    }
                }
            }
        }
        Ok(())
    }

    /// Rank partial sums combined by the fixed-association tree (collective).
    pub fn reduce<K: Collective>(self, comm: &K) -> Result<ComplexMatrix, ResponseError> {
        let mut m = self.m;
        let flat: Vec<f64> = m.as_slice().iter().flat_map(|z| [z.re, z.im]).collect();
        let mut sum = vec![0.; flat.len()];
        comm.tree_sum_f64(&flat, &mut sum).map_err(numerical)?;
        for (z, p) in m.as_mut_slice().iter_mut().zip(sum.as_chunks::<2>().0) {
            *z = C::new(p[0], p[1]);
        }
        Ok(m)
    }

    /// The local (unreduced) matrix.
    pub fn into_local(self) -> ComplexMatrix {
        self.m
    }
}

fn gather_columns(
    source: &ComplexMatrix,
    columns: &[usize],
    target: &mut ComplexMatrix,
) -> Result<(), ResponseError> {
    if columns.iter().any(|&c| c >= source.cols()) {
        return Err(input("band index outside the solved bands"));
    }
    if target.rows() != source.rows() || target.cols() != columns.len() {
        *target = ComplexMatrix::zeros(source.rows(), columns.len()).map_err(numerical)?;
    }
    for (j, &c) in columns.iter().enumerate() {
        target.column_mut(j).copy_from_slice(source.column(c));
    }
    Ok(())
}

/// `S = diag(v^1/2(q+G)) M` restricted to `rows` (indices into the rows of
/// M; norms `|q+G|` of those rows, all positive).
pub fn scaled_pairs(
    m: &ComplexMatrix,
    rows: &[usize],
    norms: &[f64],
) -> Result<ComplexMatrix, ResponseError> {
    if rows.len() != norms.len() || norms.iter().any(|g| !g.is_finite() || *g <= 0.) {
        return Err(input("scaled pairs: rows or norms"));
    }
    let mut s = ComplexMatrix::zeros(rows.len(), m.cols()).map_err(numerical)?;
    for c in 0..m.cols() {
        let src = m.column(c);
        for ((dst, &r), &g) in s.column_mut(c).iter_mut().zip(rows).zip(norms) {
            *dst = src[r] * coulomb::sqrt_coulomb(g);
        }
    }
    Ok(s)
}

/// Hermitian part of `X = v^1/2 chi0 v^1/2` on `rows` of the chi0 sphere,
/// with the relative Hermiticity defect.
fn x_matrix(
    chi0: &ComplexMatrix,
    rows: &[usize],
    norms: &[f64],
) -> Result<(ComplexMatrix, f64), ResponseError> {
    let n = rows.len();
    let sv: Vec<f64> = norms.iter().map(|g| coulomb::sqrt_coulomb(*g)).collect();
    let mut x = ComplexMatrix::zeros(n, n).map_err(numerical)?;
    let (mut defect, mut scale) = (0_f64, 0_f64);
    for (j, &gj) in rows.iter().enumerate() {
        for (i, &gi) in rows.iter().enumerate() {
            let a = chi0[(gi, gj)] * sv[i] * sv[j];
            let b = chi0[(gj, gi)].conj() * sv[i] * sv[j];
            defect = defect.max((a - b).norm());
            scale = scale.max(a.norm());
            x[(i, j)] = 0.5 * (a + b);
        }
    }
    Ok((x, if scale > 0. { defect / scale } else { 0. }))
}

/// Diagnostics of one screened contraction.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ContractionStats {
    /// Smallest squared Cholesky pivot of `B = 1 - X_r` (>= 1 for chi0_r <= 0).
    pub min_pivot: f64,
    /// Relative Hermiticity defect of X before Hermitization.
    pub hermiticity: f64,
}

/// `S^H (B^-1 S - S)` with `B = 1 - X`, X Hermitian NSD (the screening
/// correction `U - V` restricted to the sphere of S). Exactly zero for X = 0.
pub fn screening_correction(
    x: &ComplexMatrix,
    s: &ComplexMatrix,
) -> Result<(ComplexMatrix, f64), ResponseError> {
    let n = x.rows();
    if x.cols() != n || s.rows() != n {
        return Err(input("screening correction: shapes"));
    }
    let mut b = x.clone();
    for z in b.as_mut_slice() {
        *z = -*z;
    }
    for i in 0..n {
        b[(i, i)] += 1.;
    }
    let factor = hermitian_cholesky(&b).map_err(numerical)?.ok_or_else(|| {
        numerical("1 - v^1/2 chi0_r v^1/2 is not positive definite (chi0_r lost its sign)")
    })?;
    let mut y = s.clone();
    factor.solve_in_place(&mut y).map_err(numerical)?;
    for (yv, sv) in y.as_mut_slice().iter_mut().zip(s.as_slice()) {
        *yv -= sv;
    }
    Ok((
        gemm(s, MatrixOp::Adjoint, &y, MatrixOp::Identity).map_err(numerical)?,
        factor.min_pivot(),
    ))
}

/// Finite-q pair tensors `T^q` (unnormalized sums over G, G'):
/// `V^q = S_v^H S_v` on the bare sphere and, per frequency, `U^q = V^q +
/// S_chi^H (B^-1 S_chi - S_chi)` on the response sphere.
pub struct FiniteQ<'a> {
    /// `M^q` on the bare sphere (`N_Gv x N_orb^2`).
    pub m: &'a ComplexMatrix,
    /// `|q+G|` of the bare-sphere rows (all positive).
    pub bare_norms: &'a [f64],
    /// Rows of the bare sphere in response-sphere order.
    pub response_rows: &'a [usize],
}

pub fn contract_finite(
    q: &FiniteQ<'_>,
    chi0: Option<&Chi0>,
) -> Result<(ComplexMatrix, Vec<ComplexMatrix>, ContractionStats), ResponseError> {
    let all: Vec<usize> = (0..q.m.rows()).collect();
    let sv = scaled_pairs(q.m, &all, q.bare_norms)?;
    let v = gemm(&sv, MatrixOp::Adjoint, &sv, MatrixOp::Identity).map_err(numerical)?;
    let mut stats = ContractionStats {
        min_pivot: f64::INFINITY,
        hermiticity: 0.,
    };
    let mut u = Vec::new();
    if let Some(chi0) = chi0 {
        let rows = q.response_rows;
        let norms: Vec<f64> = rows.iter().map(|&r| q.bare_norms[r]).collect();
        let s = scaled_pairs(q.m, rows, &norms)?;
        let local: Vec<usize> = (0..rows.len()).collect();
        for body in &chi0.body {
            if body.rows() != rows.len() {
                return Err(input("contract: chi0 and response sphere sizes"));
            }
            let (x, h) = x_matrix(body, &local, &norms)?;
            let (corr, pivot) = screening_correction(&x, &s)?;
            let mut total = v.clone();
            for (t, c) in total.as_mut_slice().iter_mut().zip(corr.as_slice()) {
                *t += c;
            }
            stats.min_pivot = stats.min_pivot.min(pivot);
            stats.hermiticity = stats.hermiticity.max(h);
            u.push(total);
        }
    }
    Ok((v, u, stats))
}

/// The q = 0 pair tensors. Row 0 of both spheres is G = 0 (norm 0).
pub struct OpticalQ<'a> {
    pub m: &'a ComplexMatrix,
    pub bare_norms: &'a [f64],
    pub response_rows: &'a [usize],
    /// `prefactor = 1 / (N_k Omega)` of the body sums (Bohr^-3).
    pub prefactor: f64,
    pub cell: &'a MeshCell,
    pub scheme: Q0Scheme,
}

/// One frequency of the q = 0 contraction: macroscopic tensor and head.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OpticalHead {
    /// `E = 1 - 4 pi L - Q` (constrained, with local fields).
    pub epsilon: [[f64; 3]; 3],
    /// Head constant `H(E)` (Ha).
    pub head: f64,
}

/// Normalized q = 0 tensors (Ha).
pub struct OpticalTensors {
    /// `V^0`: body sum times the prefactor plus the bare head.
    pub v: ComplexMatrix,
    /// Bare head `H(1)` (Ha).
    pub head_v: f64,
    /// Per frequency `U^0` and its macroscopic tensor and head.
    pub u: Vec<(ComplexMatrix, OpticalHead)>,
    pub stats: ContractionStats,
}

/// Normalized q = 0 tensors: `V^0` and per frequency `U^0` (Ha), each the
/// body sum times the prefactor plus the head on the density-density entries.
pub fn contract_optical(
    q: &OpticalQ<'_>,
    chi0: Option<&Chi0>,
) -> Result<OpticalTensors, ResponseError> {
    let nb = q.m.rows();
    if nb == 0
        || q.bare_norms.len() != nb
        || q.bare_norms[0] != 0.
        || q.response_rows.first() != Some(&0)
    {
        return Err(input("q = 0 contraction: row 0 must be G = 0"));
    }
    let n2 = q.m.cols();
    let n_orb = (n2 as f64).sqrt().round() as usize;
    if n_orb * n_orb != n2 {
        return Err(input("q = 0 contraction: pair columns"));
    }
    let body_rows: Vec<usize> = (1..nb).collect();
    let sv = scaled_pairs(q.m, &body_rows, &q.bare_norms[1..])?;
    let mut v = gemm(&sv, MatrixOp::Adjoint, &sv, MatrixOp::Identity).map_err(numerical)?;
    for z in v.as_mut_slice() {
        *z *= q.prefactor;
    }
    let head_v = q.cell.head(q.scheme, &coulomb::identity())?;
    let add_head = |t: &mut ComplexMatrix, h: f64| {
        for i in 0..n_orb {
            for k in 0..n_orb {
                t[(i * n_orb + i, k * n_orb + k)] += h;
            }
        }
    };
    let mut v_total = v.clone();
    add_head(&mut v_total, head_v);
    let mut stats = ContractionStats {
        min_pivot: f64::INFINITY,
        hermiticity: 0.,
    };
    let mut out = Vec::new();
    if let Some(chi0) = chi0 {
        let rr = &q.response_rows[1..];
        let norms: Vec<f64> = rr.iter().map(|&r| q.bare_norms[r]).collect();
        let s = scaled_pairs(q.m, rr, &norms)?;
        let local: Vec<usize> = (1..q.response_rows.len()).collect();
        if chi0.head.len() != chi0.body.len() {
            return Err(input("q = 0 contraction needs an optical chi0"));
        }
        for (w, body) in chi0.body.iter().enumerate() {
            if body.rows() != q.response_rows.len() {
                return Err(input("q = 0 contraction: chi0 and response sphere sizes"));
            }
            let (x, h) = x_matrix(body, &local, &norms)?;
            let mut b = x.clone();
            for z in b.as_mut_slice() {
                *z = -*z;
            }
            for i in 0..b.rows() {
                b[(i, i)] += 1.;
            }
            let factor = hermitian_cholesky(&b)
                .map_err(numerical)?
                .ok_or_else(|| numerical("q = 0 body of 1 - X_r is not positive definite"))?;
            // Body correction S^H (B^-1 S - S).
            let mut y = s.clone();
            factor.solve_in_place(&mut y).map_err(numerical)?;
            for (yv, sv) in y.as_mut_slice().iter_mut().zip(s.as_slice()) {
                *yv -= sv;
            }
            let corr = gemm(&s, MatrixOp::Adjoint, &y, MatrixOp::Identity).map_err(numerical)?;
            // Wings: u_b = sqrt(4 pi) v^1/2(G) W_Gb; Y_b = B^-1 u_b.
            let wings = &chi0.wings[w];
            let m = local.len();
            let mut u = ComplexMatrix::zeros(m, 3).map_err(numerical)?;
            for (i, &g) in local.iter().enumerate() {
                for c in 0..3 {
                    u[(i, c)] = wings[(g, c)] * coulomb::sqrt_coulomb(norms[i]) * (4. * PI).sqrt();
                }
            }
            let mut yu = u.clone();
            factor.solve_in_place(&mut yu).map_err(numerical)?;
            let qm = gemm(&u, MatrixOp::Adjoint, &yu, MatrixOp::Identity).map_err(numerical)?;
            let z = gemm(&s, MatrixOp::Adjoint, &yu, MatrixOp::Identity).map_err(numerical)?;
            let l = &chi0.head[w];
            let mut e = [[0.; 3]; 3];
            for a in 0..3 {
                for c in 0..3 {
                    let head = 4. * PI * 0.5 * (l[a][c] + l[c][a].conj()).re;
                    let lf = 0.5 * (qm[(a, c)] + qm[(c, a)].conj()).re;
                    e[a][c] = f64::from(a == c) - head - lf;
                }
            }
            let avg = q.cell.direction_average(&e)?;
            let head = q.cell.head(q.scheme, &e)?;
            let mut total = v.clone();
            for col in 0..n2 {
                for row in 0..n2 {
                    let mut wing = C::default();
                    for a in 0..3 {
                        for c in 0..3 {
                            wing += z[(row, a)] * z[(col, c)].conj() * avg[a][c];
                        }
                    }
                    total[(row, col)] += q.prefactor * (corr[(row, col)] + wing);
                }
            }
            add_head(&mut total, head);
            stats.min_pivot = stats.min_pivot.min(factor.min_pivot());
            stats.hermiticity = stats.hermiticity.max(h);
            out.push((total, OpticalHead { epsilon: e, head }));
        }
    }
    Ok(OpticalTensors {
        v: v_total,
        head_v,
        u: out,
        stats,
    })
}

/// `U_{ij,kl}` from the pair matrix `T[(j i), (k l)]`.
pub fn element(t: &ComplexMatrix, n: usize, i: usize, j: usize, k: usize, l: usize) -> C {
    t[(j * n + i, k * n + l)]
}

/// Kanamori and Hubbard averages of a static on-site tensor (Ha).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reductions {
    /// `U = mean_i Re U_{ii,ii}`.
    pub u: f64,
    /// `U' = mean_{i != j} Re U_{ii,jj}` (None for one orbital).
    pub u_prime: Option<f64>,
    /// `J = mean_{i != j} Re U_{ij,ji}` (None for one orbital).
    pub j: Option<f64>,
    /// `UU = (1/N^2) sum_ij Re U_{ii,jj}`.
    pub hubbard_u: f64,
    /// `JJ = UU - (1/(N(N-1))) sum_{i != j} Re(U_{ii,jj} - U_{ij,ji})` (None for one orbital).
    pub hubbard_j: Option<f64>,
    /// `UU - JJ` (derived).
    pub u_eff: Option<f64>,
    /// Largest |Im| of the entries entering the reductions.
    pub max_imaginary: f64,
}

pub fn reductions(t: &ComplexMatrix, n: usize) -> Result<Reductions, ResponseError> {
    if t.rows() != n * n || t.cols() != n * n || n == 0 {
        return Err(input("reductions: tensor shape"));
    }
    let e = |i, j, k, l| element(t, n, i, j, k, l);
    let mut max_im = 0_f64;
    let mut diag = 0.;
    let mut all = 0.;
    let (mut up, mut jj, mut off_diff) = (0., 0., 0.);
    for i in 0..n {
        let z = e(i, i, i, i);
        max_im = max_im.max(z.im.abs());
        diag += z.re;
        for j in 0..n {
            let a = e(i, i, j, j);
            max_im = max_im.max(a.im.abs());
            all += a.re;
            if i != j {
                let b = e(i, j, j, i);
                max_im = max_im.max(b.im.abs());
                up += a.re;
                jj += b.re;
                off_diff += a.re - b.re;
            }
        }
    }
    let nf = n as f64;
    let pairs = nf * (nf - 1.);
    let hubbard_u = all / (nf * nf);
    let hubbard_j = (n > 1).then(|| hubbard_u - off_diff / pairs);
    Ok(Reductions {
        u: diag / nf,
        u_prime: (n > 1).then(|| up / pairs),
        j: (n > 1).then(|| jj / pairs),
        hubbard_u,
        hubbard_j,
        u_eff: hubbard_j.map(|j| hubbard_u - j),
        max_imaginary: max_im,
    })
}

/// Smallest eigenvalue of the Hermitian part of `a - b` relative to the
/// largest |eigenvalue| of `a` (Loewner order `a >= b` holds when it is
/// >= -1e-12).
pub fn loewner_margin(a: &ComplexMatrix, b: &ComplexMatrix) -> Result<f64, ResponseError> {
    let n = a.rows();
    if a.cols() != n || b.rows() != n || b.cols() != n {
        return Err(input("Loewner: shapes"));
    }
    let herm = |m: &ComplexMatrix| -> Result<ComplexMatrix, ResponseError> {
        let mut h = ComplexMatrix::zeros(n, n).map_err(numerical)?;
        for i in 0..n {
            for j in 0..n {
                h[(i, j)] = 0.5 * (m[(i, j)] + m[(j, i)].conj());
            }
        }
        Ok(h)
    };
    let mut d = ComplexMatrix::zeros(n, n).map_err(numerical)?;
    for (x, (p, q)) in d
        .as_mut_slice()
        .iter_mut()
        .zip(a.as_slice().iter().zip(b.as_slice()))
    {
        *x = p - q;
    }
    let (ld, _) = hermitian_eigh(&herm(&d)?).map_err(numerical)?;
    let (la, _) = hermitian_eigh(&herm(a)?).map_err(numerical)?;
    let scale = la.iter().map(|x| x.abs()).fold(0., f64::max);
    Ok(if scale > 0. { ld[0] / scale } else { ld[0] })
}

/// Largest relative defect of `U_{ij,kl} = conj(U_{ji,lk})` and of the
/// pair-swap symmetry `U_{ij,kl} = U_{kl,ij}`.
pub fn symmetry_defects(t: &ComplexMatrix, n: usize) -> (f64, f64) {
    let e = |i, j, k, l| element(t, n, i, j, k, l);
    let scale = t
        .as_slice()
        .iter()
        .map(|z| z.norm())
        .fold(0., f64::max)
        .max(1e-300);
    let (mut herm, mut swap) = (0_f64, 0_f64);
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                for l in 0..n {
                    herm = herm.max((e(i, j, k, l) - e(j, i, l, k).conj()).norm());
                    swap = swap.max((e(i, j, k, l) - e(k, l, i, j)).norm());
                }
            }
        }
    }
    (herm / scale, swap / scale)
}

/// `max_ij |M^0_ij(G = 0) - delta_ij|` (row 0 must be G = 0).
pub fn m0_defect(m: &ComplexMatrix, n: usize) -> f64 {
    let mut d = 0_f64;
    for i in 0..n {
        for j in 0..n {
            let target = if i == j { 1. } else { 0. };
            d = d.max((m[(0, i * n + j)] - C::new(target, 0.)).norm());
        }
    }
    d
}
