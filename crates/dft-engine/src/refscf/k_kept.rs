//! Exact per-k X/HX/potential cache. Verification borrows without publishing.
use super::{kept_hx::Report, numerical};
use crate::{model::ScfError, refstart::KStartState};
use dft_mpi::Collective;
use dft_numerics::linalg::ComplexMatrix;
use dft_physics::{data::Complex64, distributed_complex::DistributedComplexHamiltonian};
use std::sync::Arc;

/// Exact bit-level 256-bit fingerprint of a `ComplexMatrix` (rows, cols, and
/// four independent 64-bit lanes mixed over the raw IEEE-754 bits), allowing
/// `KeptHx` and `start_hx` to verify bit identity without retaining a
/// duplicate full copy of `X` per k point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatrixFingerprint {
    pub rows: usize,
    pub cols: usize,
    pub hash: [u64; 4],
}

impl MatrixFingerprint {
    pub fn of(x: &ComplexMatrix) -> Self {
        Self {
            rows: x.rows(),
            cols: x.cols(),
            hash: hash256_complex_slice(x.as_slice()),
        }
    }

    pub fn matches(&self, x: &ComplexMatrix) -> bool {
        self.rows == x.rows()
            && self.cols == x.cols()
            && self.hash == hash256_complex_slice(x.as_slice())
    }
}

#[inline(always)]
fn wymix(a: u64, b: u64) -> u64 {
    let p = (a as u128).wrapping_mul(b as u128);
    (p as u64) ^ ((p >> 64) as u64)
}

/// Fast 4-lane 256-bit bit-exact digest over IEEE-754 `Complex64` entries
/// (~15-20 GB/s, zero external dependencies).
fn hash256_complex_slice(slice: &[Complex64]) -> [u64; 4] {
    const S0: u64 = 0xa076_1d64_78bd_642f;
    const S1: u64 = 0xe703_7ed1_a0b4_28db;
    const S2: u64 = 0x8ebc_6af0_9c88_c6e3;
    const S3: u64 = 0x5899_65cc_7537_4cc3;
    const M0: u64 = 0x9e37_79b9_7f4a_7c15;
    const M1: u64 = 0xbf58_476d_1ce4_e5b9;
    const M2: u64 = 0x94d0_49bb_1331_11eb;
    const M3: u64 = 0x1d8e_4e27_c47d_124f;

    let len = slice.len() as u64;
    let mut h0 = S0 ^ len.wrapping_mul(M0);
    let mut h1 = S1 ^ len.wrapping_mul(M1);
    let mut h2 = S2 ^ len.wrapping_mul(M2);
    let mut h3 = S3 ^ len.wrapping_mul(M3);

    let (chunks, rem) = slice.as_chunks::<2>();
    for [z0, z1] in chunks {
        h0 = wymix(h0 ^ z0.re.to_bits(), M0);
        h1 = wymix(h1 ^ z0.im.to_bits(), M1);
        h2 = wymix(h2 ^ z1.re.to_bits(), M2);
        h3 = wymix(h3 ^ z1.im.to_bits(), M3);
    }
    for z in rem {
        h0 = wymix(h0 ^ z.re.to_bits(), M0);
        h1 = wymix(h1 ^ z.im.to_bits(), M1);
    }
    // Cross-lane avalanche so every output word depends on every input bit.
    let mix = wymix(h0 ^ h2, h1 ^ h3);
    [
        wymix(h0 ^ mix, S0),
        wymix(h1 ^ mix, S1),
        wymix(h2 ^ mix, S2),
        wymix(h3 ^ mix, S3),
    ]
}

struct Entry {
    identity: Arc<()>,
    epoch: u64,
    x_fp: MatrixFingerprint,
    hx: ComplexMatrix,
    potential: Arc<[f64]>,
    /// GK17: leading columns of x whose real-space planes are in `slabs[k]`
    /// (stored by the density pass of the map that produced x); 0 = none.
    slab_bands: usize,
}
pub(super) struct KeptHx {
    enabled: bool,
    preserve: bool,
    entries: Vec<Option<Entry>>,
    hits: usize,
    columns: usize,
    /// GK17 `K_KEPT_SLABS`: per-rank slab budget in bytes (None = off).
    slab_budget: Option<usize>,
    /// Per k: planes of the leading bands of the entry's x (operator layout).
    slabs: Vec<Vec<Complex64>>,
    slab_high: usize,
}
impl KeptHx {
    pub fn new(enabled: bool) -> Self {
        use dft_numerics::switches::{Id, number, on};
        let slab_budget = on(Id::K_KEPT_SLABS).then(|| {
            number(Id::K_KEPT_SLAB_MB).map_or(0, |mb| (mb as usize).saturating_mul(1 << 20))
        });
        Self {
            enabled,
            preserve: false,
            entries: Vec::new(),
            hits: 0,
            columns: 0,
            slab_budget,
            slabs: Vec::new(),
            slab_high: 0,
        }
    }
    /// GK17: slab sink for the density pass of k: the buffer and the number of
    /// leading bands to keep. `band_bytes` must be the same on every rank that
    /// shares the k solve (the caller passes 16 x grid points / ranks rounded
    /// up), and `local_k` the k count of this rank, so the band count (which
    /// decides the transforms, hence the collectives, of the next update) is
    /// rank-independent. Nothing is kept while verification borrows the cache.
    pub fn slab_sink(
        &mut self,
        k: usize,
        local_k: usize,
        bands: usize,
        band_bytes: usize,
        plane_points: usize,
    ) -> (&mut [Complex64], usize) {
        let keep = match self.slab_budget {
            Some(budget) if self.enabled && !self.preserve && band_bytes > 0 => {
                bands.min(budget / local_k.max(1) / band_bytes)
            }
            _ => 0,
        };
        if self.slabs.len() <= k {
            self.slabs.resize_with(k + 1, Vec::new);
        }
        let store = &mut self.slabs[k];
        store.resize(keep * plane_points, Complex64::default());
        let held: usize = self.slabs.iter().map(|v| 16 * v.len()).sum();
        self.slab_high = self.slab_high.max(held);
        (&mut self.slabs[k][..], keep)
    }
    /// `retain` for an x whose leading `slab_bands` planes the density pass
    /// just stored through [`Self::slab_sink`] for the same k.
    pub fn retain_with_slabs(
        &mut self,
        k: usize,
        state: &KStartState,
        x: &ComplexMatrix,
        hx: ComplexMatrix,
        potential: Arc<[f64]>,
        slab_bands: usize,
    ) {
        self.retain(k, state, x, hx, potential);
        if let Some(Some(e)) = self.entries.get_mut(k) {
            e.slab_bands = slab_bands;
        }
    }
    /// GF1: the density pass of the spin/FD map stored the leading
    /// `slab_bands` planes of k's retained x (retained before the density).
    pub fn mark_slabs(&mut self, k: usize, slab_bands: usize) {
        if let Some(Some(e)) = self.entries.get_mut(k) {
            e.slab_bands = slab_bands;
        }
    }
    pub fn preserve_input(&mut self, p: bool) {
        self.preserve = p;
    }
    pub fn invalidate(&mut self) {
        for e in &mut self.entries {
            *e = None;
        }
    }
    pub fn release_storage(&mut self) {
        self.entries.clear();
        self.slabs.clear();
    }
    pub fn prepare<K: Collective>(
        &mut self,
        k: usize,
        comm: &K,
        op: &mut DistributedComplexHamiltonian,
        x: &ComplexMatrix,
        potential: &[f64],
    ) -> Result<Option<ComplexMatrix>, ScfError> {
        if !self.enabled {
            return Ok(None);
        }
        if self.entries.len() <= k {
            self.entries.resize_with(k + 1, || None);
        }
        let old = self.entries[k].take();
        let hit = old.as_ref().is_some_and(|e| {
            Arc::ptr_eq(&e.identity, &op.identity())
                && e.x_fp.matches(x)
                && e.potential.len() == potential.len()
                && op.owned_epoch().is_some_and(|v| v > e.epoch)
        });
        let delta: Vec<_> = match (&old, hit) {
            (Some(e), true) => potential
                .iter()
                .zip(e.potential.iter())
                .map(|(a, b)| a - b)
                .collect(),
            _ => Vec::new(),
        };
        // The zero-change count (GK10B redo on the same potential) rides in
        // the same sum as the miss count.
        let local_nonzero = f64::from(delta.iter().any(|d| *d != 0.));
        let mut flags = [0.; 2];
        comm.tree_sum_f64(&[f64::from(!hit), local_nonzero], &mut flags)
            .map_err(numerical)?;
        if flags[0] != 0. {
            return Ok(None);
        }
        let e = old.expect("global hit");
        let slab_bands = e.slab_bands;
        let mut hx = if self.preserve {
            let hx = e.hx.clone();
            self.entries[k] = Some(e);
            hx
        } else {
            e.hx
        };
        // A zero change on every rank adds nothing: skip its transforms.
        if flags[1] != 0. {
            // GK17: the planes stored with this exact x skip the inverse
            // transform of the leading bands (same bits; rank-independent
            // band count, see `slab_sink`).
            let kept = slab_bands;
            if kept > 0
                && op.kept_planes_exact()
                && self.slabs.get(k).is_some_and(|v| !v.is_empty())
            {
                op.add_local_change_kept(comm, x, &delta, &mut hx, &self.slabs[k], kept)
                    .map_err(numerical)?;
            } else {
                op.add_local_change(comm, x, &delta, &mut hx)
                    .map_err(numerical)?;
            }
        }
        self.hits += 1;
        self.columns += x.cols();
        Ok(Some(hx))
    }
    pub fn retain(
        &mut self,
        k: usize,
        state: &KStartState,
        x: &ComplexMatrix,
        hx: ComplexMatrix,
        potential: Arc<[f64]>,
    ) {
        self.retain_fingerprinted(k, state, MatrixFingerprint::of(x), hx, potential);
    }
    pub fn retain_fingerprinted(
        &mut self,
        k: usize,
        state: &KStartState,
        x_fp: MatrixFingerprint,
        hx: ComplexMatrix,
        potential: Arc<[f64]>,
    ) {
        if !self.enabled || self.preserve {
            return;
        }
        if self.entries.len() <= k {
            self.entries.resize_with(k + 1, || None);
        }
        let op = &state.blocks[k].operator;
        self.entries[k] = Some(Entry {
            identity: op.identity(),
            epoch: op.owned_epoch().expect("potential"),
            x_fp,
            hx,
            potential,
            slab_bands: 0,
        });
    }
    pub fn report<K: Collective>(&self, comm: &K) -> Result<Report, ScfError> {
        Ok(Report {
            cache_hits: self.hits,
            full_h_starting_columns_replaced: self.columns,
            delta_v_columns: self.columns,
            // GK17: this rank's own high-water (other ranks' slots stay 0;
            // no collective is spent on a report field).
            retained_slab_bytes_per_rank: (0..comm.size())
                .map(|r| if r == comm.rank() { self.slab_high } else { 0 })
                .collect(),
        })
    }
}

impl KeptHx {
    pub(super) fn checkpoint(
        &mut self,
        io: &mut super::checkpoint::Exchange<'_>,
        state: &KStartState,
    ) -> Result<(), ScfError> {
        use super::checkpoint::invalid;
        io.same(&self.enabled)?;
        io.value(&mut self.preserve)?;
        if self.preserve {
            return Err(invalid("k HX capture during verification"));
        }
        let mut data = if io.loading() {
            Vec::new()
        } else {
            self.entries
                .iter()
                .enumerate()
                .map(|(k, e)| {
                    e.as_ref().and_then(|e| {
                        let x = state.orbitals.0.get(k)?;
                        e.x_fp
                            .matches(x)
                            .then(|| (x.clone(), e.hx.clone(), (e.potential.to_vec(), e.epoch)))
                    })
                })
                .collect()
        };
        io.value(&mut data)?;
        if data.len() > state.blocks.len() {
            return Err(invalid("k HX block count"));
        }
        if io.loading() {
            self.entries.clear();
        }
        for (k, entry) in data.into_iter().enumerate() {
            let op = &state.blocks[k].operator;
            let restored = if let Some((x, hx, (potential, epoch))) = entry {
                let bands = state.orbitals.0[k].cols();
                if x.rows() != op.local_rows().len()
                    || x.cols() != bands
                    || hx.rows() != x.rows()
                    || hx.cols() != bands
                    || potential.len() != op.plane_points()
                    || x.as_slice()
                        .iter()
                        .chain(hx.as_slice())
                        .any(|v| !v.re.is_finite() || !v.im.is_finite())
                {
                    return Err(invalid("k HX shape/values"));
                }
                io.finite(&potential)?;
                Some(Entry {
                    identity: op.identity(),
                    x_fp: MatrixFingerprint::of(&x),
                    hx,
                    potential: Arc::from(potential),
                    epoch,
                    // Planes are not checkpointed: the restarted map runs
                    // both transforms (same bits).
                    slab_bands: 0,
                })
            } else {
                None
            };
            if io.loading() {
                self.entries.push(restored);
            }
        }
        io.value(&mut self.hits)?;
        io.value(&mut self.columns)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrix_fingerprint_distinguishes_single_bit_and_signed_zero() {
        for (rows, cols) in [(5, 3), (4, 2), (1, 1), (0, 2)] {
            let mut a = ComplexMatrix::zeros(rows, cols).unwrap();
            for j in 0..cols {
                for i in 0..rows {
                    a[(i, j)] = Complex64::new(
                        (i * 3 + j + 1) as f64 * 0.25,
                        -((i + j * 5) as f64) * 0.125,
                    );
                }
            }
            let fp = MatrixFingerprint::of(&a);
            assert!(fp.matches(&a));

            let same = a.clone();
            assert!(fp.matches(&same));

            if rows > 0 && cols > 0 {
                // Single-bit flip in real part
                let mut flipped = a.clone();
                let z = flipped[(rows - 1, cols - 1)];
                flipped[(rows - 1, cols - 1)] =
                    Complex64::new(f64::from_bits(z.re.to_bits() ^ 1), z.im);
                assert!(!fp.matches(&flipped));

                // Signed zero distinction (-0.0 vs +0.0)
                let mut z_pos = a.clone();
                z_pos[(0, 0)] = Complex64::new(0.0, 0.0);
                let mut z_neg = a.clone();
                z_neg[(0, 0)] = Complex64::new(-0.0, 0.0);
                assert_ne!(MatrixFingerprint::of(&z_pos), MatrixFingerprint::of(&z_neg));
            }

            // Shape mismatch even with same element count
            let reshaped = ComplexMatrix::zeros(cols, rows).unwrap();
            if rows != cols {
                assert!(!fp.matches(&reshaped));
            }
        }
    }
}
