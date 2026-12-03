//! Half-sphere Hartree bilinear form: 8 pi Omega sum Re(a* b)/G^2 [Ry].
//! The Ha form is exactly half. G=0 is carried in vectors but has zero weight.
//! Each batch uses ONE allgather of scalar partials, followed by ascending-rank
//! summation. Fixed local G order; across rank counts differences are rounding
//! only (this does not claim bitwise rank-count independence).
use super::memory::{Component as Mem, bytes, observe};
use super::{Error, invalid, numerical};
use dft_mpi::Collective;
use dft_physics::data::Complex64 as C;
use std::f64::consts::PI;

fn next_identity() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

pub struct Metric {
    identity: u64,
    weights: Vec<f64>,
    local: Vec<f64>,
    gathered: Vec<f64>,
    counts: Vec<usize>,
}
impl Metric {
    pub fn new(
        volume: f64,
        g2: &[f64],
        smooth: &[bool],
        ranks: usize,
        max_batch: usize,
    ) -> Result<Self, Error> {
        if !volume.is_finite()
            || volume <= 0.0
            || g2.len() != smooth.len()
            || ranks == 0
            || max_batch == 0
            || g2.iter().any(|g| !g.is_finite() || *g < 0.0)
        {
            return Err(invalid("metric geometry/shape"));
        }
        let weights = g2
            .iter()
            .zip(smooth)
            .map(|(&g, &low)| {
                if low && g > 0.0 {
                    8.0 * PI * volume / g
                } else {
                    0.0
                }
            })
            .collect();
        let metric = Self {
            identity: next_identity(),
            weights,
            local: vec![0.; max_batch],
            gathered: vec![0.; ranks * max_batch],
            counts: vec![0; ranks],
        };
        observe(
            Mem::Metric,
            bytes(&metric.weights)
                + bytes(&metric.local)
                + bytes(&metric.gathered)
                + bytes(&metric.counts),
        );
        Ok(metric)
    }
    /// ONEPATH-3 metric on stacked charge/magnetization coefficients, in Ry.
    /// The uniform spin mode has the longest-wavelength full-sphere weight.
    pub fn spin<K: Collective>(
        comm: &K,
        volume: f64,
        g2: &[f64],
        smooth: &[bool],
        max_batch: usize,
    ) -> Result<Self, Error> {
        let mut metric = Self::new(volume, g2, smooth, comm.size(), max_batch)?;
        let local = g2
            .iter()
            .zip(smooth)
            .filter(|(g, low)| **g > 0. && **low)
            .map(|(g, _)| *g)
            .fold(f64::MAX, f64::min);
        let mut minima = vec![0.; comm.size()];
        comm.allgatherv_f64(&[local], &vec![1; comm.size()], &mut minima)
            .map_err(numerical)?;
        let minimum = minima.into_iter().fold(f64::MAX, f64::min);
        if minimum == f64::MAX {
            return Err(invalid("spin metric requires a nonzero G"));
        }
        let spin: Vec<_> = metric
            .weights
            .iter()
            .zip(g2)
            .map(|(&w, &g)| {
                if g == 0. {
                    4. * PI * volume / minimum
                } else {
                    w
                }
            })
            .collect();
        metric.weights.extend(spin);
        Ok(metric)
    }
    /// Grand-canonical charge `G = 0` weight (ADR 0062), in Ry: assigns the
    /// unpaired half-sphere factor `4 * pi * volume / min(eps_b * kappa^2, G_min^2)`
    /// to the charge-channel `G = 0` mode so `dr2`, verification error, and
    /// Broyden's Gram matrix respond to `Delta N_e`. Canonical runs never call
    /// this method.
    pub(crate) fn enable_gc_zero_mode<K: Collective>(
        &mut self,
        comm: &K,
        g2: &[f64],
        smooth: &[bool],
        volume: f64,
        eps_b_kappa2: f64,
    ) -> Result<(), Error> {
        if !volume.is_finite()
            || volume <= 0.0
            || !eps_b_kappa2.is_finite()
            || eps_b_kappa2 <= 0.0
            || g2.len() != smooth.len()
            || (self.weights.len() != g2.len() && self.weights.len() != 2 * g2.len())
            || comm.size() != self.counts.len()
        {
            return Err(invalid("grand-canonical metric geometry/parameters"));
        }
        let local = g2
            .iter()
            .zip(smooth)
            .filter(|(g, low)| **g > 0. && **low)
            .map(|(g, _)| *g)
            .fold(f64::MAX, f64::min);
        let mut minima = vec![0.; comm.size()];
        comm.allgatherv_f64(&[local], &vec![1; comm.size()], &mut minima)
            .map_err(numerical)?;
        let g2_min = minima.into_iter().fold(f64::MAX, f64::min);
        if g2_min == f64::MAX {
            return Err(invalid("grand-canonical metric requires a nonzero G"));
        }
        let weight = 4.0 * PI * volume / eps_b_kappa2.min(g2_min);
        for (i, &g) in g2.iter().enumerate() {
            if g == 0.0 {
                self.weights[i] = weight;
            }
        }
        self.identity = next_identity();
        Ok(())
    }
    /// Diagnostic decomposition in Ry, without changing the production norm.
    /// The three entries are charge, nonuniform spin, and uniform spin.
    pub fn spin_terms<K: Collective>(
        &mut self,
        comm: &K,
        f: &[C],
        g2: &[f64],
    ) -> Result<[f64; 3], Error> {
        if f.len() != self.weights.len()
            || f.len() != 2 * g2.len()
            || self.local.len() < 3
            || self.counts.len() != comm.size()
        {
            return Err(invalid("spin diagnostic shape"));
        }
        let mut local = [0.; 3];
        for (i, (v, w)) in f.iter().zip(&self.weights).enumerate() {
            let term = if i < g2.len() {
                0
            } else if g2[i - g2.len()] == 0. {
                2
            } else {
                1
            };
            local[term] += w * v.norm_sqr();
        }
        self.counts.fill(3);
        let gathered = &mut self.gathered[..3 * comm.size()];
        comm.allgatherv_f64(&local, &self.counts, gathered)
            .map_err(numerical)?;
        let mut out = [0.; 3];
        for row in gathered.as_chunks::<3>().0 {
            for (a, b) in out.iter_mut().zip(row) {
                *a += b;
            }
        }
        Ok(out)
    }
    /// DFT+U joint mixing (ADR 0066, design 6.3): append the occupation-matrix
    /// block with per-parameter weights in Ry. The block is replicated on
    /// every rank; the caller passes the weights on rank 0 and zeros on every
    /// other rank so the gathered sums count it once. Hubbard runs only.
    pub(crate) fn append_hubbard_block(&mut self, weights: &[f64]) -> Result<(), Error> {
        if weights.iter().any(|w| !w.is_finite() || *w < 0.) {
            return Err(invalid("Hubbard metric weights"));
        }
        self.weights.extend_from_slice(weights);
        self.identity = next_identity();
        Ok(())
    }
    /// PAW joint mixing (USPP-S3, design 7.5): append the occupancy block
    /// `rho_ij^{I,s}` with per-parameter weights in Ry, replicated on every
    /// rank and weighted on rank 0 only (the DFT+U block layout).
    pub(crate) fn append_paw_block(&mut self, weights: &[f64]) -> Result<(), Error> {
        self.append_hubbard_block(weights)
    }
    /// Immutable geometry identity for the mixer's exact Gram cache. A new
    /// metric invalidates it even when the vector lengths happen to agree.
    pub(super) fn identity(&self) -> u64 {
        self.identity
    }
    pub fn batch<K: Collective>(
        &mut self,
        comm: &K,
        pairs: &[(&[C], &[C])],
        out: &mut [f64],
    ) -> Result<(), Error> {
        self.prediction_batch(comm, pairs, out)?
            .then_some(())
            .ok_or_else(|| numerical("nonfinite metric"))
    }
    /// Predictor-only form: nonfinite arithmetic is undefined, while shape and
    /// collective errors still propagate. All ranks inspect the same sums.
    pub fn prediction_batch<K: Collective>(
        &mut self,
        comm: &K,
        pairs: &[(&[C], &[C])],
        out: &mut [f64],
    ) -> Result<bool, Error> {
        let n = pairs.len();
        if n > self.local.len()
            || out.len() != n
            || comm.size() != self.counts.len()
            || pairs
                .iter()
                .any(|(a, b)| a.len() != self.weights.len() || b.len() != self.weights.len())
        {
            return Err(invalid("metric batch shape"));
        }
        for (p, (a, b)) in pairs.iter().enumerate() {
            // Neumaier compensation limits partition-dependent rounding without
            // gathering densities or introducing a rank-count-dependent tree.
            let (mut sum, mut correction) = (0.0_f64, 0.0_f64);
            for ((a, b), w) in a.iter().zip(*b).zip(&self.weights) {
                let v = w * (a.re * b.re + a.im * b.im);
                let next = sum + v;
                correction += if sum.abs() >= v.abs() {
                    (sum - next) + v
                } else {
                    (v - next) + sum
                };
                sum = next;
            }
            self.local[p] = sum + correction;
        }
        self.counts.fill(n);
        comm.allgatherv_f64(
            &self.local[..n],
            &self.counts,
            &mut self.gathered[..n * comm.size()],
        )
        .map_err(numerical)?;
        out.fill(0.0);
        for values in self.gathered[..n * comm.size()].chunks(n.max(1)) {
            for (o, v) in out.iter_mut().zip(values) {
                *o += v;
            }
        }
        Ok(out.iter().all(|v| v.is_finite()))
    }
    pub fn norm<K: Collective>(&mut self, comm: &K, f: &[C]) -> Result<f64, Error> {
        let mut out = [0.0];
        self.batch(comm, &[(f, f)], &mut out)?;
        if out[0] < 0.0 {
            return Err(numerical("negative dr2"));
        }
        Ok(out[0])
    }
}

/// Serial collective with the same adapter calls as distributed execution.
#[derive(Clone, Copy, Default)]
pub struct Serial;
impl Collective for Serial {
    fn rank(&self) -> usize {
        0
    }
    fn size(&self) -> usize {
        1
    }
    fn barrier(&self) -> Result<(), dft_mpi::MpiError> {
        Ok(())
    }
    fn allgatherv_f64(
        &self,
        local: &[f64],
        counts: &[usize],
        out: &mut [f64],
    ) -> Result<(), dft_mpi::MpiError> {
        if counts != [local.len()] || out.len() != local.len() {
            return Err(dft_mpi::MpiError::Shape("serial gather"));
        }
        out.copy_from_slice(local);
        Ok(())
    }
    fn tree_sum_f64(&self, local: &[f64], out: &mut [f64]) -> Result<(), dft_mpi::MpiError> {
        self.allgatherv_f64(local, &[local.len()], out)
    }
    fn bcast_f64(&self, _: &mut [f64], root: usize) -> Result<(), dft_mpi::MpiError> {
        if root == 0 {
            Ok(())
        } else {
            Err(dft_mpi::MpiError::Shape("serial root"))
        }
    }
    fn alltoall_f64(
        &self,
        send: &[f64],
        block: usize,
        recv: &mut [f64],
    ) -> Result<(), dft_mpi::MpiError> {
        self.allgatherv_f64(send, &[block], recv)
    }
}
