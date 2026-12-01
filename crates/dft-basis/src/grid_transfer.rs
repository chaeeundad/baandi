//! Dual density grids and the Fourier transfer between them (ADR 0033 grid
//! roles, design `docs/roadmap/uspp-paw-design.md` section 4, USPP-S2 slice S2a).
//!
//! The *smooth* density sphere `B_s` holds every reciprocal vector with
//! `|G|^2 / 2 <= 4 E_cut,wfc` (all differences of two wavefunction vectors);
//! the *dense* sphere `B_d` holds `|G|^2 / 2 <= E_cut,rho` with
//! `E_cut,rho >= 4 E_cut,wfc`, so `B_s` is a subset of `B_d`. Each sphere has
//! its own alias-free FFT grid; the smooth grid is never larger than the dense
//! grid on any axis.
//!
//! [`GridTransfer`] moves full-grid Fourier coefficients between the two
//! grids under BAANDI's normalization (forward `1/N sum exp(-iG.r)`, inverse
//! unscaled):
//! - embedding (smooth -> dense, density prolongation): every `G` in `B_s` is
//!   copied, every other dense coefficient is zero;
//! - restriction (dense -> smooth, potential restriction): every `G` in `B_s`
//!   is copied, every other smooth coefficient is zero.
//!
//! Both are pure copies (no arithmetic), so `restrict(embed(a)) = a` bit for
//! bit for `a` supported on `B_s`, and restriction is the exact adjoint of the
//! embedding in the coefficient inner product: `<E a, b>_d = <a, R b>_s`. With
//! the grid quadrature `Omega / N` this is the real-space identity
//! `Omega/N_d sum_r (E u) v = Omega/N_s sum_r u (R v)` of design 4.2 for real
//! fields. `B_s` never reaches a Nyquist plane of the smooth grid (alias-free
//! dimensions satisfy `2 |m| + 1 <= n`), and `B_s` is inversion symmetric, so
//! real fields map to real fields.
//!
//! [`SmoothDenseGMap`] is the distributed form: it pairs the transfer
//! coefficients held by every rank on one grid with those held on the other
//! grid (matched by Miller index) and packs them for one equal-block
//! all-to-all. The plan depends only on the replicated per-rank Miller lists,
//! so every rank builds the same global plan; the exchange is again a pure copy
//! and therefore bit-identical to the serial transfer for any rank count.
use crate::{BasisError, FftGridSpec, PlaneWaveBasis};
use dft_units::Hartree;
use num_complex::Complex64;
use std::collections::{HashMap, HashSet};

/// Errors of the dual-grid layer.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum DualGridError {
    #[error(transparent)]
    Basis(#[from] BasisError),
    #[error(
        "dense density cutoff {dense_ha} Ha is below the smooth cutoff {smooth_ha} Ha (4 * ecutwfc)"
    )]
    DenseBelowSmooth { dense_ha: f64, smooth_ha: f64 },
    #[error("smooth FFT grid {smooth:?} exceeds the dense FFT grid {dense:?} on some axis")]
    SmoothExceedsDense {
        smooth: [usize; 3],
        dense: [usize; 3],
    },
    #[error("transfer array length must be {expected}, got {actual}")]
    Length { expected: usize, actual: usize },
    #[error("distributed transfer plan: {0}")]
    Plan(&'static str),
}

impl PlaneWaveBasis {
    /// Unshifted density sphere at an explicit cutoff `ecutrho` (Ha), beside
    /// the unchanged [`PlaneWaveBasis::density_basis`] (four times the
    /// wavefunction cutoff). `ecutrho` must be at least four times this
    /// basis's cutoff. A frozen density reference (P23A) is honoured exactly
    /// as in `density_basis`. With `ecutrho == 4 * cutoff` the result equals
    /// `density_basis` (same vectors, same order).
    pub fn density_basis_with_cutoff(
        &self,
        cell: &dft_geometry::Cell,
        ecutrho: Hartree,
    ) -> Result<Self, DualGridError> {
        let smooth = 4.0 * self.cutoff().0;
        if !ecutrho.0.is_finite() || ecutrho.0 <= 0.0 {
            return Err(BasisError::InvalidCutoff.into());
        }
        if ecutrho.0 < smooth {
            return Err(DualGridError::DenseBelowSmooth {
                dense_ha: ecutrho.0,
                smooth_ha: smooth,
            });
        }
        Ok(match self.density_reference_cell() {
            Some(reference) => Self::new(reference, ecutrho)?.in_cell(cell)?,
            None => Self::new(cell, ecutrho)?,
        })
    }
}

/// Grid descriptors of a dual-grid run: the smooth grid (wavefunction FFTs,
/// `4 * ecutwfc` sphere) and the dense grid (density, Hartree, XC and local
/// potentials, `ecutrho` sphere). `aliased` is true when both roles share one
/// grid (`ecutrho == 4 * ecutwfc` and no explicit smooth grid): the legacy
/// single-grid run, with no transfer at all.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DualGridSpec {
    pub smooth_cutoff: Hartree,
    pub dense_cutoff: Hartree,
    pub smooth_dims: [usize; 3],
    pub dense_dims: [usize; 3],
    pub aliased: bool,
}

impl DualGridSpec {
    /// Grids for one wavefunction basis. `dense_override` is the explicit
    /// `[basis] fft_grid` (dense role), `smooth_override` the explicit
    /// `[basis] smooth_fft_grid`. Both are checked alias-free against their
    /// sphere; the smooth grid may not exceed the dense grid on any axis.
    pub fn new(
        wavefunctions: &PlaneWaveBasis,
        cell: &dft_geometry::Cell,
        dense_cutoff: Hartree,
        dense_override: Option<[usize; 3]>,
        smooth_override: Option<[usize; 3]>,
    ) -> Result<Self, DualGridError> {
        let smooth_sphere = wavefunctions.density_basis(cell)?;
        let dense_sphere = wavefunctions.density_basis_with_cutoff(cell, dense_cutoff)?;
        let dense_dims = FftGridSpec::new(wavefunctions, &dense_sphere, dense_override)?.dims();
        let smooth_cutoff = Hartree(4.0 * wavefunctions.cutoff().0);
        let aliased = dense_cutoff.0 == smooth_cutoff.0 && smooth_override.is_none();
        let smooth_dims = if aliased {
            dense_dims
        } else {
            FftGridSpec::new(wavefunctions, &smooth_sphere, smooth_override)?.dims()
        };
        Self::from_dims(
            smooth_cutoff,
            dense_cutoff,
            smooth_dims,
            dense_dims,
            aliased,
        )
    }

    /// Checked descriptor from already selected dimensions (for example the
    /// union over k points of the engine).
    pub fn from_dims(
        smooth_cutoff: Hartree,
        dense_cutoff: Hartree,
        smooth_dims: [usize; 3],
        dense_dims: [usize; 3],
        aliased: bool,
    ) -> Result<Self, DualGridError> {
        if dense_cutoff.0 < smooth_cutoff.0 {
            return Err(DualGridError::DenseBelowSmooth {
                dense_ha: dense_cutoff.0,
                smooth_ha: smooth_cutoff.0,
            });
        }
        if (0..3).any(|a| smooth_dims[a] > dense_dims[a]) || (aliased && smooth_dims != dense_dims)
        {
            return Err(DualGridError::SmoothExceedsDense {
                smooth: smooth_dims,
                dense: dense_dims,
            });
        }
        Ok(Self {
            smooth_cutoff,
            dense_cutoff,
            smooth_dims,
            dense_dims,
            aliased,
        })
    }
}

/// Serial full-grid Fourier transfer between the smooth and the dense grid.
/// Entry `i` is the `i`-th vector of the smooth density sphere (its
/// `PlaneWaveBasis` order: |G| then Miller), at flat C-order index
/// `smooth_index[i]` of the smooth grid and `dense_index[i]` of the dense grid.
#[derive(Debug, Clone)]
pub struct GridTransfer {
    smooth_dims: [usize; 3],
    dense_dims: [usize; 3],
    miller: Vec<[i32; 3]>,
    smooth_index: Vec<usize>,
    dense_index: Vec<usize>,
}

fn flat(index: [usize; 3], dims: [usize; 3]) -> usize {
    (index[0] * dims[1] + index[1]) * dims[2] + index[2]
}

/// Miller index of a flat C-order FFT index (canonical interval
/// `[-n/2, (n-1)/2]`, the inverse of [`FftGridSpec::map_miller`]).
pub fn miller_of_flat(index: usize, dims: [usize; 3]) -> [i32; 3] {
    let ijk = [
        index / (dims[1] * dims[2]),
        index / dims[2] % dims[1],
        index % dims[2],
    ];
    std::array::from_fn(|a| {
        if ijk[a] <= (dims[a] - 1) / 2 {
            ijk[a] as i32
        } else {
            ijk[a] as i32 - dims[a] as i32
        }
    })
}

impl GridTransfer {
    /// `smooth_sphere` is the `4 * ecutwfc` density sphere. Every vector must
    /// map inside the canonical frequencies of both grids.
    pub fn new(
        smooth_sphere: &PlaneWaveBasis,
        smooth_dims: [usize; 3],
        dense_dims: [usize; 3],
    ) -> Result<Self, DualGridError> {
        if (0..3).any(|a| smooth_dims[a] > dense_dims[a]) {
            return Err(DualGridError::SmoothExceedsDense {
                smooth: smooth_dims,
                dense: dense_dims,
            });
        }
        let n = smooth_sphere.vectors().len();
        let mut miller = Vec::with_capacity(n);
        let mut smooth_index = Vec::with_capacity(n);
        let mut dense_index = Vec::with_capacity(n);
        for g in smooth_sphere.vectors() {
            let s = FftGridSpec::map_miller(g.miller, smooth_dims)?;
            let d = FftGridSpec::map_miller(g.miller, dense_dims)?;
            miller.push(g.miller);
            smooth_index.push(flat(s, smooth_dims));
            dense_index.push(flat(d, dense_dims));
        }
        Ok(Self {
            smooth_dims,
            dense_dims,
            miller,
            smooth_index,
            dense_index,
        })
    }
    pub fn smooth_dims(&self) -> [usize; 3] {
        self.smooth_dims
    }
    pub fn dense_dims(&self) -> [usize; 3] {
        self.dense_dims
    }
    /// Number of transferred coefficients (|B_s|).
    pub fn len(&self) -> usize {
        self.miller.len()
    }
    pub fn is_empty(&self) -> bool {
        self.miller.is_empty()
    }
    /// Miller indices of the transferred coefficients, in transfer order.
    pub fn miller(&self) -> &[[i32; 3]] {
        &self.miller
    }
    pub fn smooth_index(&self) -> &[usize] {
        &self.smooth_index
    }
    pub fn dense_index(&self) -> &[usize] {
        &self.dense_index
    }
    fn check(len: usize, dims: [usize; 3]) -> Result<(), DualGridError> {
        let expected = dims.iter().product::<usize>();
        if len != expected {
            return Err(DualGridError::Length {
                expected,
                actual: len,
            });
        }
        Ok(())
    }
    /// Density prolongation: `dense` (full dense grid, C order) receives the
    /// `B_s` coefficients of `smooth`; all other dense entries are zero.
    pub fn embed(
        &self,
        smooth: &[Complex64],
        dense: &mut [Complex64],
    ) -> Result<(), DualGridError> {
        Self::check(smooth.len(), self.smooth_dims)?;
        Self::check(dense.len(), self.dense_dims)?;
        dense.fill(Complex64::default());
        for (&s, &d) in self.smooth_index.iter().zip(&self.dense_index) {
            dense[d] = smooth[s];
        }
        Ok(())
    }
    /// Potential restriction: `smooth` (full smooth grid) receives the `B_s`
    /// coefficients of `dense`; all other smooth entries are zero.
    pub fn restrict(
        &self,
        dense: &[Complex64],
        smooth: &mut [Complex64],
    ) -> Result<(), DualGridError> {
        Self::check(smooth.len(), self.smooth_dims)?;
        Self::check(dense.len(), self.dense_dims)?;
        smooth.fill(Complex64::default());
        for (&s, &d) in self.smooth_index.iter().zip(&self.dense_index) {
            smooth[s] = dense[d];
        }
        Ok(())
    }
}

/// Deterministic distributed pairing of transfer coefficients between two
/// layouts (one grid's per-rank coefficient slots and the other's), for one
/// equal-block all-to-all of interleaved `(re, im)` pairs.
///
/// `source[r]` lists the Miller indices of the slots rank `r` sends from (in
/// its local slot order) and `target[r]` those rank `r` receives into. Every
/// Miller index may appear at most once in all of `source` and at most once in
/// all of `target`. Indices present on both sides are paired; target slots
/// without a source stay untouched by `unpack` (callers zero them first) and
/// are counted in [`SmoothDenseGMap::unmatched_targets`]. The order inside one
/// (sender, receiver) block is the receiver's slot order, so every rank derives
/// the same plan from the same replicated lists. The map also runs in reverse
/// (`*_reverse`), target slots back to source slots, over the same pairs.
#[derive(Debug, Clone)]
pub struct SmoothDenseGMap {
    rank: usize,
    ranks: usize,
    block: usize,
    /// Per destination rank: local source slots, in block order.
    send: Vec<Vec<usize>>,
    /// Per sending rank: local target slots, in block order.
    recv: Vec<Vec<usize>>,
    unmatched_targets: usize,
}

impl SmoothDenseGMap {
    pub fn new(
        rank: usize,
        source: &[Vec<[i32; 3]>],
        target: &[Vec<[i32; 3]>],
    ) -> Result<Self, DualGridError> {
        let ranks = source.len();
        if ranks == 0 || target.len() != ranks || rank >= ranks {
            return Err(DualGridError::Plan("rank lists"));
        }
        let mut owner: HashMap<[i32; 3], (usize, usize)> = HashMap::new();
        for (r, list) in source.iter().enumerate() {
            for (slot, &m) in list.iter().enumerate() {
                if owner.insert(m, (r, slot)).is_some() {
                    return Err(DualGridError::Plan("duplicate source Miller index"));
                }
            }
        }
        let mut seen: HashSet<[i32; 3]> = HashSet::new();
        // counts[s * ranks + d]: pairs from sender s to receiver d.
        let mut counts = vec![0usize; ranks * ranks];
        let mut send = vec![Vec::new(); ranks];
        let mut recv = vec![Vec::new(); ranks];
        let mut unmatched_targets = 0;
        for (d, list) in target.iter().enumerate() {
            for (slot, &m) in list.iter().enumerate() {
                if !seen.insert(m) {
                    return Err(DualGridError::Plan("duplicate target Miller index"));
                }
                match owner.get(&m) {
                    Some(&(s, source_slot)) => {
                        counts[s * ranks + d] += 1;
                        if s == rank {
                            send[d].push(source_slot);
                        }
                        if d == rank {
                            recv[s].push(slot);
                        }
                    }
                    None => {
                        if d == rank {
                            unmatched_targets += 1;
                        }
                    }
                }
            }
        }
        let block = counts.iter().copied().max().unwrap_or(0);
        Ok(Self {
            rank,
            ranks,
            block,
            send,
            recv,
            unmatched_targets,
        })
    }
    pub fn rank(&self) -> usize {
        self.rank
    }
    pub fn ranks(&self) -> usize {
        self.ranks
    }
    /// Complex pairs per (sender, receiver) block; the all-to-all block is
    /// `2 * block()` f64 values.
    pub fn block(&self) -> usize {
        self.block
    }
    /// Length of the send and receive buffers (`2 * block * ranks` f64).
    pub fn buffer_len(&self) -> usize {
        2 * self.block * self.ranks
    }
    /// Target slots of this rank that no source supplies.
    pub fn unmatched_targets(&self) -> usize {
        self.unmatched_targets
    }
    fn pack_lists(
        lists: &[Vec<usize>],
        block: usize,
        values: &[Complex64],
        buffer: &mut [f64],
    ) -> Result<(), DualGridError> {
        if buffer.len() != 2 * block * lists.len() {
            return Err(DualGridError::Plan("send buffer length"));
        }
        buffer.fill(0.0);
        for (peer, slots) in lists.iter().enumerate() {
            let base = 2 * block * peer;
            for (i, &slot) in slots.iter().enumerate() {
                let z = values
                    .get(slot)
                    .ok_or(DualGridError::Plan("slot outside the value array"))?;
                buffer[base + 2 * i] = z.re;
                buffer[base + 2 * i + 1] = z.im;
            }
        }
        Ok(())
    }
    fn unpack_lists(
        lists: &[Vec<usize>],
        block: usize,
        buffer: &[f64],
        out: &mut [Complex64],
    ) -> Result<(), DualGridError> {
        if buffer.len() != 2 * block * lists.len() {
            return Err(DualGridError::Plan("receive buffer length"));
        }
        for (peer, slots) in lists.iter().enumerate() {
            let base = 2 * block * peer;
            for (i, &slot) in slots.iter().enumerate() {
                let z = out
                    .get_mut(slot)
                    .ok_or(DualGridError::Plan("slot outside the output array"))?;
                *z = Complex64::new(buffer[base + 2 * i], buffer[base + 2 * i + 1]);
            }
        }
        Ok(())
    }
    /// Source slot values -> all-to-all send buffer.
    pub fn pack(&self, source: &[Complex64], send: &mut [f64]) -> Result<(), DualGridError> {
        Self::pack_lists(&self.send, self.block, source, send)
    }
    /// All-to-all receive buffer -> target slots (only paired slots written).
    pub fn unpack(&self, recv: &[f64], target: &mut [Complex64]) -> Result<(), DualGridError> {
        Self::unpack_lists(&self.recv, self.block, recv, target)
    }
    /// Reverse direction: target slot values -> send buffer.
    pub fn pack_reverse(
        &self,
        target: &[Complex64],
        send: &mut [f64],
    ) -> Result<(), DualGridError> {
        Self::pack_lists(&self.recv, self.block, target, send)
    }
    /// Reverse direction: receive buffer -> source slots (only paired slots).
    pub fn unpack_reverse(
        &self,
        recv: &[f64],
        source: &mut [Complex64],
    ) -> Result<(), DualGridError> {
        Self::unpack_lists(&self.send, self.block, recv, source)
    }
    /// One exchange through a caller-supplied equal-block all-to-all
    /// (`alltoall(send, block_f64, recv)`, the `dft_mpi::Collective`
    /// contract). `reverse` selects the direction. Paired output slots are
    /// overwritten; the caller zeroes the others when it needs zeros.
    pub fn exchange<E>(
        &self,
        input: &[Complex64],
        output: &mut [Complex64],
        reverse: bool,
        alltoall: impl FnOnce(&[f64], usize, &mut [f64]) -> Result<(), E>,
    ) -> Result<(), ExchangeError<E>> {
        let mut send = vec![0.0; self.buffer_len()];
        let mut recv = vec![0.0; self.buffer_len()];
        if reverse {
            self.pack_reverse(input, &mut send)?;
        } else {
            self.pack(input, &mut send)?;
        }
        alltoall(&send, 2 * self.block, &mut recv).map_err(ExchangeError::Collective)?;
        if reverse {
            self.unpack_reverse(&recv, output)?;
        } else {
            self.unpack(&recv, output)?;
        }
        Ok(())
    }
}

/// Error of [`SmoothDenseGMap::exchange`]: a plan error or the collective's.
#[derive(Debug)]
pub enum ExchangeError<E> {
    Plan(DualGridError),
    Collective(E),
}
impl<E> From<DualGridError> for ExchangeError<E> {
    fn from(e: DualGridError) -> Self {
        Self::Plan(e)
    }
}
impl<E: std::fmt::Display> std::fmt::Display for ExchangeError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Plan(e) => write!(f, "{e}"),
            Self::Collective(e) => write!(f, "dual-grid exchange collective: {e}"),
        }
    }
}
