//! Owned-G complex Bloch Hamiltonian for the reference k-point extension.
//! Each rank participates in every k point. Coefficients are the periodic
//! Bloch part; kinetic/projectors use k+G, while the FFT uses integer G.
//! No Gamma pair weights or time-reversal multiplicities belong here.
use crate::hamiltonian::{CompactProjectorRows, NonlocalOperator};
use dft_basis::{FftGridSpec, PlaneWaveBasis};
use dft_mpi::Collective;
use dft_numerics::{
    linalg::{ComplexMatrix, GemmWorkspace, MatrixOp},
    pool::WorkerPool,
};
use dft_solvers::{
    SolverError,
    distributed_fft::{DistributedPairFft, FftWorkBuffers},
};
use num_complex::Complex64 as C;
use std::sync::{Arc, Mutex};

fn error(e: impl std::fmt::Display) -> SolverError {
    SolverError::Application(e.to_string())
}

/// Kinetic plus nonlocal diagonal per owned row:
/// `T_g + sum_atom sum_ij D_ij P_gi conj(P_gj)`, added per row in the order
/// (atom, i, j). GK16: the pair loop is outside the row loop, so each pass
/// reads two contiguous projector columns, and pairs with an exactly zero
/// coupling (different l or m) are skipped. Bit-identical to the row-outer
/// form: every row receives the same terms in the same order, and a skipped
/// term is a signed zero (finite projectors, validated by the caller) whose
/// addition cannot change a row value that starts at T_g >= +0 and never
/// becomes -0 under round-to-nearest.
fn static_diagonal(
    kinetic: &[f64],
    projectors: &ComplexMatrix,
    channels: &[usize],
    couplings: &[Vec<f64>],
) -> Vec<f64> {
    let mut diagonal = kinetic.to_vec();
    let mut offset = 0;
    for (&count, coupling) in channels.iter().zip(couplings) {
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

fn ensure_matrix_shape(m: &mut ComplexMatrix, rows: usize, cols: usize) -> Result<(), SolverError> {
    if m.reshape_within_capacity(rows, cols).is_err() {
        *m = ComplexMatrix::zeros(rows, cols)?;
    }
    Ok(())
}

enum Projectors {
    Dense(ComplexMatrix),
    Compact(Arc<CompactProjectorRows>),
}

impl Projectors {
    fn cols(&self) -> usize {
        match self {
            Self::Dense(m) => m.cols(),
            Self::Compact(c) => c.cols(),
        }
    }

    fn resident_bytes(&self) -> usize {
        match self {
            Self::Dense(m) => 16 * m.as_slice().len(),
            Self::Compact(c) => c.compact_bytes(),
        }
    }
}

/// Reusable mutable workspace shared across all k-point
/// [`DistributedComplexHamiltonian`] instances on a rank (and across spin
/// channels). Only one k-point apply runs at a time per rank, so sharing avoids
/// holding N_k idle copies of GEMM tiles, nonlocal back-projection matrices,
/// expanded per-atom projector matrices, and FFT transpose/stick buffers.
pub struct ComplexOperatorScratch {
    pool: Arc<WorkerPool>,
    gemm: Option<GemmWorkspace>,
    gemm_long: usize,
    gemm_short: usize,
    back: ComplexMatrix,
    projection: ComplexMatrix,
    coupled: ComplexMatrix,
    partial: Vec<f64>,
    reduced: Vec<f64>,
    fft_work: FftWorkBuffers,
    projectors: ComplexMatrix,
    projectors_owner: Option<Arc<()>>,
    projectors_phases: Vec<C>,
}

impl ComplexOperatorScratch {
    pub fn new(pool: Arc<WorkerPool>) -> Self {
        Self {
            pool,
            gemm: None,
            gemm_long: 0,
            gemm_short: 0,
            back: ComplexMatrix::zeros(0, 0).expect("empty matrix"),
            projection: ComplexMatrix::zeros(0, 0).expect("empty matrix"),
            coupled: ComplexMatrix::zeros(0, 0).expect("empty matrix"),
            partial: Vec::new(),
            reduced: Vec::new(),
            fft_work: FftWorkBuffers::default(),
            projectors: ComplexMatrix::zeros(0, 0).expect("empty matrix"),
            projectors_owner: None,
            projectors_phases: Vec::new(),
        }
    }

    fn ensure_projectors(
        &mut self,
        owner: &Arc<()>,
        compact: &CompactProjectorRows,
    ) -> Result<(), SolverError> {
        if self
            .projectors_owner
            .as_ref()
            .is_some_and(|id| Arc::ptr_eq(id, owner))
        {
            return Ok(());
        }
        ensure_matrix_shape(&mut self.projectors, compact.rows(), compact.cols())?;
        compact.materialize_into(self.projectors.as_mut_slice(), &mut self.projectors_phases);
        self.projectors_owner = Some(Arc::clone(owner));
        Ok(())
    }

    fn ensure_gemm(
        &mut self,
        long: usize,
        short: usize,
    ) -> Result<&mut GemmWorkspace, SolverError> {
        if self.gemm.is_none() || long > self.gemm_long || short > self.gemm_short {
            let next_long = self.gemm_long.max(long);
            let next_short = self.gemm_short.max(short);
            self.gemm = Some(GemmWorkspace::with_pool(
                next_long,
                next_short,
                self.pool.workers_created().max(1),
                self.pool.clone(),
            )?);
            self.gemm_long = next_long;
            self.gemm_short = next_short;
        }
        Ok(self.gemm.as_mut().expect("initialized gemm workspace"))
    }
}

/// RAII guard that attaches shared FFT scratch buffers to `fft` on entry and
/// returns them to `work` on drop (even on early error return).
struct FftWorkGuard<'a> {
    fft: &'a mut DistributedPairFft,
    work: &'a mut FftWorkBuffers,
}
impl<'a> FftWorkGuard<'a> {
    fn new(fft: &'a mut DistributedPairFft, work: &'a mut FftWorkBuffers) -> Self {
        fft.attach_work(work);
        Self { fft, work }
    }
}
impl Drop for FftWorkGuard<'_> {
    fn drop(&mut self) {
        self.fft.detach_work(self.work);
    }
}

/// Read-only snapshot of an immutable norm-conserving complex Bloch operator
/// for resident device staging (P1.c). Materializes compact projectors using
/// the exact existing CPU rules without mutating operator state or CPU behavior.
#[derive(Debug, Clone)]
pub struct NcComplexSnapshot {
    pub global_len: usize,
    pub local_rows: Vec<usize>,
    /// Global `g -> [ix, iy, iz]` FFT grid coordinates.
    pub g_to_fft: Vec<[usize; 3]>,
    /// Owned-row linear C-order FFT offsets `((ix * ny) + iy) * nz + iz`,
    /// indexed 1:1 with `local_rows`. Verified injective and within `u32::MAX`.
    pub local_g_to_fft_linear: Vec<u32>,
    /// Kinetic diagonal `|k+G|^2 / 2` in Ha for owned rows.
    pub kinetic: Vec<f64>,
    /// Static Hamiltonian diagonal (kinetic + nonlocal) in Ha for owned rows.
    pub diagonal_static: Vec<f64>,
    /// Dense `g x p` projector matrix (`rows = local_rows.len()`, `cols = p`).
    pub beta: ComplexMatrix,
    /// Per-atom projector channel counts (`sum == beta.cols()`).
    pub channels: Vec<usize>,
    /// Per-atom row-major `c_a x c_a` nonlocal coupling blocks `D_ij` (Ha).
    pub couplings: Vec<Vec<f64>>,
    /// 3D FFT grid dimensions `[nx, ny, nz]`.
    pub fft_shape: [usize; 3],
    /// Operator slab first axis (`0` = x-first, `1` = y-first).
    pub first_axis: usize,
    /// Owned real-space plane point count (`nx * ny * nz` on single rank).
    pub plane_points: usize,
    /// Permutation from operator plane-local index to dense C-order box index.
    pub plane_offsets: Vec<usize>,
    /// Unit cell volume in Bohr^3 (validated finite and positive).
    pub cell_volume: f64,
    /// Operator identity token (matches [`DistributedComplexHamiltonian::identity`]).
    pub identity: Arc<()>,
    pub rank: usize,
    pub ranks: usize,
}

/// The layout, k point, kinetic energy and projectors are immutable. Construct
/// a distinct operator for each k point; a potential update changes only V(r).
/// Scratch is bounded by `capacity` bands and may be shared across all k points
/// on a rank via [`ComplexOperatorScratch`].
pub struct DistributedComplexHamiltonian {
    fft: DistributedPairFft,
    global_len: usize,
    capacity: usize,
    rank: usize,
    ranks: usize,
    kinetic: Vec<f64>,
    diagonal: Vec<f64>,
    projectors: Projectors,
    couplings: Vec<Vec<f64>>,
    channels: Vec<usize>,
    /// GK16: V(r) on the owned planes only (`plane_points()` values in the
    /// plane-local layout of `set_owned_potential`), shared via `Arc<[f64]>`
    /// across k points that share the same plane layout.
    potential: Arc<[f64]>,
    epoch: Option<u64>,
    identity: Arc<()>,
    pool: Arc<WorkerPool>,
    scratch: Arc<Mutex<ComplexOperatorScratch>>,
    /// R1: FFT grid index of every global plane-wave row (the plan's input),
    /// read only by the explicit dense matrix.
    g_to_fft: Vec<[usize; 3]>,
}

impl DistributedComplexHamiltonian {
    #[allow(clippy::too_many_arguments)]
    pub fn new_owned(
        basis: &PlaneWaveBasis,
        grid: &FftGridSpec,
        nonlocal: &NonlocalOperator,
        capacity: usize,
        rank: usize,
        ranks: usize,
        pool: Arc<WorkerPool>,
    ) -> Result<Self, SolverError> {
        let scratch = Arc::new(Mutex::new(ComplexOperatorScratch::new(pool.clone())));
        Self::new_owned_shared(basis, grid, nonlocal, capacity, rank, ranks, pool, scratch)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_owned_shared(
        basis: &PlaneWaveBasis,
        grid: &FftGridSpec,
        nonlocal: &NonlocalOperator,
        capacity: usize,
        rank: usize,
        ranks: usize,
        pool: Arc<WorkerPool>,
        scratch: Arc<Mutex<ComplexOperatorScratch>>,
    ) -> Result<Self, SolverError> {
        if ranks == 0
            || rank >= ranks
            || capacity == 0
            || grid.g_to_fft().len() != basis.vectors().len()
        {
            return Err(SolverError::InvalidParameter("complex distributed layout"));
        }
        for (g, &index) in basis.vectors().iter().zip(grid.g_to_fft()) {
            if FftGridSpec::map_miller(g.miller, grid.dims()).map_err(error)? != index {
                return Err(SolverError::InvalidParameter(
                    "complex distributed grid mapping",
                ));
            }
        }
        let fft = DistributedPairFft::new_direct_parked(grid.dims(), grid.g_to_fft(), rank, ranks)
            .map_err(error)?;
        let rows = fft.local_len();
        let plane_points = fft.plane_points();
        let p = nonlocal.projector_count();
        let channels: Vec<_> = nonlocal.atoms().iter().map(|a| a.channel_count()).collect();
        let couplings: Vec<_> = nonlocal
            .atoms()
            .iter()
            .map(|a| a.coupling_hartree().to_vec())
            .collect();
        let kinetic: Vec<_> = fft
            .local_positions()
            .iter()
            .map(|&g| basis.momenta()[g].norm_squared / 2.)
            .collect();
        let identity = Arc::new(());
        let (projectors, diagonal) = if let Some(compact) = nonlocal
            .compact_projector_rows(fft.local_positions())
            .filter(|c| c.is_smaller_than_dense())
        {
            let mut s = scratch.lock().expect("operator scratch lock");
            s.ensure_projectors(&identity, &compact)?;
            s.projectors.validate_finite()?;
            let diag = static_diagonal(&kinetic, &s.projectors, &channels, &couplings);
            drop(s);
            (Projectors::Compact(Arc::new(compact)), diag)
        } else {
            let dense = ComplexMatrix::new(
                rows,
                p,
                nonlocal
                    .projector_rows(fft.local_positions())
                    .map_err(error)?,
            )?;
            dense.validate_finite()?;
            let diag = static_diagonal(&kinetic, &dense, &channels, &couplings);
            (Projectors::Dense(dense), diag)
        };
        if diagonal.iter().any(|v| !v.is_finite()) {
            return Err(SolverError::InvalidParameter("complex nonfinite diagonal"));
        }
        Ok(Self {
            fft,
            global_len: basis.vectors().len(),
            capacity,
            rank,
            ranks,
            kinetic,
            diagonal,
            projectors,
            couplings,
            channels,
            potential: Arc::from(vec![f64::NAN; plane_points]),
            epoch: None,
            identity,
            pool,
            scratch,
            g_to_fft: grid.g_to_fft().to_vec(),
        })
    }

    /// Named owned numerical arrays of this k-point operator; excludes shared
    /// scratch and opaque FFT/GEMM backend storage.
    pub fn payload_bytes(&self) -> usize {
        8 * (self.kinetic.len()
            + self.diagonal.len()
            + self.couplings.iter().map(Vec::len).sum::<usize>())
            + self.projectors.resident_bytes()
    }
    pub fn global_len(&self) -> usize {
        self.global_len
    }
    pub fn local_rows(&self) -> &[usize] {
        self.fft.local_positions()
    }
    pub fn kinetic_diagonal(&self) -> &[f64] {
        &self.kinetic
    }
    /// Kinetic plus nonlocal diagonal (Ha). Add the mean current local V.
    pub fn diagonal_static(&self) -> &[f64] {
        &self.diagonal
    }
    pub fn identity(&self) -> Arc<()> {
        self.identity.clone()
    }
    pub fn owned_epoch(&self) -> Option<u64> {
        self.epoch
    }
    /// True when an owned potential is installed and backed by the exact same
    /// immutable `Arc<[f64]>` allocation as `potential`.
    pub fn owned_potential_ptr_eq(&self, potential: &Arc<[f64]>) -> bool {
        self.epoch.is_some() && Arc::ptr_eq(&self.potential, potential)
    }
    pub fn worker_pool(&self) -> Arc<WorkerPool> {
        self.pool.clone()
    }
    /// Scratch band capacity (columns per apply).
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    /// Grow the band scratch to at least `capacity` columns. A no-op when the
    /// scratch is already large enough; the potential, epoch and identity are
    /// unchanged, so cached H X entries keyed on this operator stay valid.
    pub fn ensure_capacity(&mut self, capacity: usize) -> Result<(), SolverError> {
        if capacity <= self.capacity {
            return Ok(());
        }
        self.capacity = capacity;
        Ok(())
    }
    pub fn first_axis(&self) -> usize {
        self.fft.first_axis()
    }
    pub fn fft_shape(&self) -> [usize; 3] {
        self.fft.shape()
    }
    pub fn plane_points(&self) -> usize {
        self.fft.plane_points()
    }
    pub fn plane_offsets(&self) -> Vec<usize> {
        let nz = self.fft.shape()[2];
        (0..self.fft.plane_count())
            .flat_map(|i| {
                (0..self.fft.rows()).flat_map(move |j| {
                    let start = self.fft.grid_start(i, j);
                    start..start + nz
                })
            })
            .collect()
    }

    /// Build a read-only snapshot of this norm-conserving complex operator
    /// (dense projectors, linear FFT scatter/gather indices, plane layout,
    /// kinetic/static diagonals, and atom coupling blocks) without altering
    /// any CPU operator state.
    pub fn nc_snapshot(&self, cell_volume: f64) -> Result<NcComplexSnapshot, SolverError> {
        if !cell_volume.is_finite() || cell_volume <= 0.0 {
            return Err(SolverError::InvalidParameter(
                "nc_snapshot: cell volume must be finite and positive",
            ));
        }
        let fft_shape = self.fft.shape();
        let grid_points = fft_shape[0]
            .checked_mul(fft_shape[1])
            .and_then(|v| v.checked_mul(fft_shape[2]))
            .ok_or(SolverError::InvalidParameter(
                "nc_snapshot: FFT grid size overflow",
            ))?;
        if grid_points == 0 || grid_points > u32::MAX as usize {
            return Err(SolverError::InvalidParameter(
                "nc_snapshot: FFT grid points out of u32 range",
            ));
        }
        let local_rows = self.local_rows().to_vec();
        let mut local_g_to_fft_linear = Vec::with_capacity(local_rows.len());
        let mut seen = vec![false; grid_points];
        for &g in &local_rows {
            let &[ix, iy, iz] = self.g_to_fft.get(g).ok_or(SolverError::InvalidParameter(
                "nc_snapshot: local row exceeds g_to_fft",
            ))?;
            if ix >= fft_shape[0] || iy >= fft_shape[1] || iz >= fft_shape[2] {
                return Err(SolverError::InvalidParameter(
                    "nc_snapshot: g_to_fft coordinate out of bounds",
                ));
            }
            let linear = (ix * fft_shape[1] + iy) * fft_shape[2] + iz;
            if seen[linear] {
                return Err(SolverError::InvalidParameter(
                    "nc_snapshot: non-injective g_to_fft mapping",
                ));
            }
            seen[linear] = true;
            local_g_to_fft_linear.push(linear as u32);
        }
        let beta = match &self.projectors {
            Projectors::Dense(m) => m.clone(),
            Projectors::Compact(compact) => {
                let mut dense = ComplexMatrix::zeros(compact.rows(), compact.cols())?;
                let mut phases = Vec::new();
                compact.materialize_into(dense.as_mut_slice(), &mut phases);
                dense
            }
        };
        if beta.rows() != local_rows.len()
            || beta.cols() != self.channels.iter().sum::<usize>()
            || beta.validate_finite().is_err()
        {
            return Err(SolverError::InvalidParameter(
                "nc_snapshot: invalid projector dimensions or nonfinite values",
            ));
        }
        Ok(NcComplexSnapshot {
            global_len: self.global_len,
            local_rows,
            g_to_fft: self.g_to_fft.clone(),
            local_g_to_fft_linear,
            kinetic: self.kinetic.clone(),
            diagonal_static: self.diagonal.clone(),
            beta,
            channels: self.channels.clone(),
            couplings: self.couplings.clone(),
            fft_shape,
            first_axis: self.fft.first_axis(),
            plane_points: self.fft.plane_points(),
            plane_offsets: self.plane_offsets(),
            cell_volume,
            identity: self.identity(),
            rank: self.rank,
            ranks: self.ranks,
        })
    }

    /// Callers agree errors before any subsequent collective. Only the owned
    /// planes are stored (GK16; formerly a full-grid array per operator whose
    /// unowned part stayed poisoned).
    pub fn set_owned_potential(&mut self, values: &[f64], epoch: u64) -> Result<(), SolverError> {
        self.set_shared_potential(Arc::from(values), epoch)
    }

    /// Share one plane-local effective potential across all k-point operators
    /// with the same plane layout, avoiding N_k duplicate copies.
    pub fn set_shared_potential(
        &mut self,
        values: Arc<[f64]>,
        epoch: u64,
    ) -> Result<(), SolverError> {
        if values.len() != self.plane_points()
            || values.iter().any(|v| !v.is_finite())
            || self.epoch.is_some_and(|old| epoch <= old)
        {
            return Err(SolverError::InvalidParameter(
                "complex owned potential/epoch",
            ));
        }
        self.potential = values;
        self.epoch = Some(epoch);
        Ok(())
    }

    fn agree<K: Collective>(&self, comm: &K, bad: bool) -> Result<(), SolverError> {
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
                "complex distributed input on a rank",
            ))
        } else {
            Ok(())
        }
    }

    fn project_with<K: Collective>(
        &self,
        comm: &K,
        x: &ComplexMatrix,
        s: &mut ComplexOperatorScratch,
    ) -> Result<(), SolverError> {
        use MatrixOp::{Adjoint, Identity};
        let rows = self.local_rows().len();
        let p = self.projectors.cols();
        let cols = x.cols();
        ensure_matrix_shape(&mut s.projection, p, cols)?;
        ensure_matrix_shape(&mut s.coupled, p, cols)?;
        if p == 0 {
            return Ok(());
        }
        let short = self.capacity.max(cols).max(p);
        s.ensure_gemm(rows.max(p), short)?;
        if let Projectors::Compact(compact) = &self.projectors {
            s.ensure_projectors(&self.identity, compact)?;
        }
        // GK17: the projectors were checked finite at construction and never
        // change; every caller checked x at its entry agreement. Skipping the
        // two operand scans (the projector block is rows x p, the largest
        // operand of the apply) leaves the arithmetic unchanged.
        let ComplexOperatorScratch {
            gemm,
            projection,
            projectors: cached_proj,
            ..
        } = s;
        let proj_mat = match &self.projectors {
            Projectors::Dense(m) => m,
            Projectors::Compact(_) => cached_proj,
        };
        let product = gemm
            .as_mut()
            .unwrap()
            .multiply_into_known_finite(proj_mat, Adjoint, true, x, Identity, true, projection);
        self.agree(comm, product.is_err())?;
        product?;
        let len = 2 * p * cols;
        if s.partial.len() < len {
            s.partial.resize(len, 0.);
            s.reduced.resize(len, 0.);
        }
        for (pair, z) in s.partial[..len]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(s.projection.as_slice())
        {
            pair.copy_from_slice(&[z.re, z.im]);
        }
        comm.tree_sum_f64(&s.partial[..len], &mut s.reduced[..len])
            .map_err(error)?;
        for (z, pair) in s
            .projection
            .as_mut_slice()
            .iter_mut()
            .zip(s.reduced[..len].as_chunks::<2>().0)
        {
            *z = C::new(pair[0], pair[1]);
        }
        for band in 0..cols {
            let mut offset = 0;
            for (&count, d) in self.channels.iter().zip(&self.couplings) {
                for i in 0..count {
                    s.coupled[(offset + i, band)] = (0..count)
                        .map(|j| d[i * count + j] * s.projection[(offset + j, band)])
                        .sum();
                }
                offset += count;
            }
        }
        Ok(())
    }

    pub fn apply_block<K: Collective>(
        &mut self,
        comm: &K,
        x: &ComplexMatrix,
        out: &mut ComplexMatrix,
    ) -> Result<(), SolverError> {
        self.agree(
            comm,
            self.epoch.is_none()
                || x.rows() != self.local_rows().len()
                || x.cols() > self.capacity
                || out.rows() != x.rows()
                || out.cols() != x.cols()
                || x.validate_finite().is_err(),
        )?;
        if x.cols() == 0 {
            return Ok(());
        }
        out.as_mut_slice().copy_from_slice(x.as_slice());
        let scratch = self.scratch.clone();
        let mut s = scratch.lock().expect("operator scratch lock");
        {
            let guard = FftWorkGuard::new(&mut self.fft, &mut s.fft_work);
            guard
                .fft
                .apply_local_batch_planes(comm, out.as_mut_slice(), &self.potential, x.cols())
                .map_err(error)?;
        }
        for band in 0..x.cols() {
            for (g, &t) in self.kinetic.iter().enumerate() {
                out[(g, band)] += t * x[(g, band)];
            }
        }
        self.project_with(comm, x, &mut s)?;
        let p = self.projectors.cols();
        if p > 0 {
            let rows = self.local_rows().len();
            let cols = x.cols();
            ensure_matrix_shape(&mut s.back, rows, cols)?;
            let short = self.capacity.max(cols).max(p);
            s.ensure_gemm(rows.max(p), short)?;
            if let Projectors::Compact(compact) = &self.projectors {
                s.ensure_projectors(&self.identity, compact)?;
            }
            let ComplexOperatorScratch {
                gemm,
                coupled,
                back,
                projectors: cached_proj,
                ..
            } = &mut *s;
            let proj_mat = match &self.projectors {
                Projectors::Dense(m) => m,
                Projectors::Compact(_) => cached_proj,
            };
            let product = gemm.as_mut().unwrap().multiply_into_known_finite(
                proj_mat,
                MatrixOp::Identity,
                true,
                coupled,
                MatrixOp::Identity,
                false,
                back,
            );
            self.agree(comm, product.is_err())?;
            product?;
            for (y, z) in out.as_mut_slice().iter_mut().zip(back.as_slice()) {
                *y += z;
            }
        }
        drop(s);
        self.agree(comm, out.validate_finite().is_err())
    }

    /// Add (V_new - V_old) X to caller-owned HX. The caller owns the exact
    /// X/HX/potential identity check; this kernel never decides cache validity.
    /// Plane values are reconstructed, with no retained real-space slab cache.
    pub fn add_local_change<K: Collective>(
        &mut self,
        comm: &K,
        x: &ComplexMatrix,
        change: &[f64],
        hx: &mut ComplexMatrix,
    ) -> Result<(), SolverError> {
        self.agree(
            comm,
            x.rows() != self.local_rows().len()
                || x.cols() > self.capacity
                || hx.rows() != x.rows()
                || hx.cols() != x.cols()
                || change.len() != self.plane_points()
                || change.iter().any(|v| !v.is_finite())
                || x.validate_finite().is_err()
                || hx.validate_finite().is_err(),
        )?;
        if x.cols() == 0 {
            return Ok(());
        }
        let scratch = self.scratch.clone();
        let mut s = scratch.lock().expect("operator scratch lock");
        let rows = self.local_rows().len();
        ensure_matrix_shape(&mut s.back, rows, x.cols())?;
        s.back.as_mut_slice().copy_from_slice(x.as_slice());
        // GK16: the plane-local change is used in place (no full-grid copy).
        {
            let ComplexOperatorScratch { back, fft_work, .. } = &mut *s;
            let guard = FftWorkGuard::new(&mut self.fft, fft_work);
            guard
                .fft
                .apply_local_batch_planes(comm, back.as_mut_slice(), change, x.cols())
                .map_err(error)?;
        }
        for (h, d) in hx.as_mut_slice().iter_mut().zip(s.back.as_slice()) {
            *h += d;
        }
        drop(s);
        self.agree(comm, hx.validate_finite().is_err())
    }

    /// GK17: [`Self::add_local_change`] where the first `kept` columns of x
    /// come with their real-space planes (`planes[b * plane_points()..]`, the
    /// slabs [`Self::band_density_sum_keeping`] stored for this same x), so
    /// only the forward transform runs for them. Bit-identical to
    /// `add_local_change` when the planes belong to x; with fused rows
    /// ([`Self::kept_planes_exact`] false) the caller must not use it.
    pub fn add_local_change_kept<K: Collective>(
        &mut self,
        comm: &K,
        x: &ComplexMatrix,
        change: &[f64],
        hx: &mut ComplexMatrix,
        planes: &[C],
        kept: usize,
    ) -> Result<(), SolverError> {
        let pp = self.plane_points();
        self.agree(
            comm,
            x.rows() != self.local_rows().len()
                || x.cols() > self.capacity
                || hx.rows() != x.rows()
                || hx.cols() != x.cols()
                || change.len() != pp
                || kept > x.cols()
                || planes.len() < kept * pp
                || !self.kept_planes_exact()
                || change.iter().any(|v| !v.is_finite())
                || x.validate_finite().is_err()
                || hx.validate_finite().is_err(),
        )?;
        if x.cols() == 0 {
            return Ok(());
        }
        let scratch = self.scratch.clone();
        let mut s = scratch.lock().expect("operator scratch lock");
        let rows = self.local_rows().len();
        ensure_matrix_shape(&mut s.back, rows, x.cols())?;
        s.back.as_mut_slice().copy_from_slice(x.as_slice());
        {
            let ComplexOperatorScratch { back, fft_work, .. } = &mut *s;
            let guard = FftWorkGuard::new(&mut self.fft, fft_work);
            guard
                .fft
                .apply_local_batch_kept_planes(
                    comm,
                    back.as_mut_slice(),
                    change,
                    x.cols(),
                    kept,
                    planes,
                )
                .map_err(error)?;
        }
        for (h, d) in hx.as_mut_slice().iter_mut().zip(s.back.as_slice()) {
            *h += d;
        }
        drop(s);
        self.agree(comm, hx.validate_finite().is_err())
    }

    /// True when stored density planes reproduce the bits of the local
    /// application's inverse transform (always since the fused-row
    /// experiment `FFT_FUSED_ROWS` was retired in CL1; kept as the contract
    /// the kept-slab consumer checks).
    pub fn kept_planes_exact(&self) -> bool {
        true
    }

    /// Sum f_b |u_b(r)|² / volume in band order on owned planes. The driver
    /// supplies weights f_b = occupation_b * k_weight, including TR reduction.
    pub fn band_density_sum<K: Collective>(
        &mut self,
        comm: &K,
        x: &ComplexMatrix,
        weights: &[f64],
        volume: f64,
        density: &mut [f64],
    ) -> Result<(), SolverError> {
        self.band_density_sum_keeping(comm, x, weights, volume, density, &mut [], 0)
    }

    /// [`Self::band_density_sum`] that also stores the real-space planes of
    /// the first `keep_bands` columns in `keep` (`keep[b * plane_points()..]`,
    /// the slab of each owned plane in order; GK17 kept slabs). The density
    /// arithmetic is unchanged.
    #[allow(clippy::too_many_arguments)] // density inputs plus the slab sink
    pub fn band_density_sum_keeping<K: Collective>(
        &mut self,
        comm: &K,
        x: &ComplexMatrix,
        weights: &[f64],
        volume: f64,
        density: &mut [f64],
        keep: &mut [C],
        keep_bands: usize,
    ) -> Result<(), SolverError> {
        self.agree(comm, weights.len() != x.cols())?;
        self.band_density_sum_leading_keeping(comm, x, weights, volume, density, keep, keep_bands)
    }

    /// Like [`Self::band_density_sum_keeping`], operating on the leading
    /// `weights.len()` columns of `x` (`weights.len() <= x.cols()`) without
    /// copying `x` when trailing buffer columns are present.
    #[allow(clippy::too_many_arguments)] // density inputs plus the slab sink
    pub fn band_density_sum_leading_keeping<K: Collective>(
        &mut self,
        comm: &K,
        x: &ComplexMatrix,
        weights: &[f64],
        volume: f64,
        density: &mut [f64],
        keep: &mut [C],
        keep_bands: usize,
    ) -> Result<(), SolverError> {
        let pp = self.plane_points();
        let n_bands = weights.len();
        let prefix_len = x.rows().checked_mul(n_bands);
        let prefix_nonfinite = prefix_len
            .and_then(|len| x.as_slice().get(..len))
            .is_none_or(|slice| slice.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()));
        self.agree(
            comm,
            x.rows() != self.local_rows().len()
                || n_bands > x.cols()
                || n_bands > self.capacity
                || density.len() != pp
                || keep_bands > n_bands
                || keep.len() < keep_bands * pp
                || !volume.is_finite()
                || volume <= 0.
                || prefix_nonfinite
                || weights.iter().any(|v| !v.is_finite() || *v < 0.),
        )?;
        let prefix_len = prefix_len.expect("validated prefix length");
        density.fill(0.);
        if n_bands == 0 {
            return Ok(());
        }
        let scratch = self.scratch.clone();
        let mut s = scratch.lock().expect("operator scratch lock");
        let guard = FftWorkGuard::new(&mut self.fft, &mut s.fft_work);
        let plane_len = guard.fft.rows() * guard.fft.shape()[2];
        if guard.fft.is_direct() {
            // One-rank direct path: stream one band at a time so the stick
            // buffer stays 1 vector wide instead of growing to `n_bands`.
            for (band, &weight) in weights.iter().enumerate() {
                guard
                    .fft
                    .begin_to_real(comm, x.column(band))
                    .map_err(error)?;
                for i in 0..guard.fft.plane_count() {
                    guard.fft.to_real_plane(i).map_err(error)?;
                    if band < keep_bands {
                        let at = band * pp + i * plane_len;
                        keep[at..at + plane_len].copy_from_slice(guard.fft.plane());
                    }
                    for (n, z) in density[i * plane_len..(i + 1) * plane_len]
                        .iter_mut()
                        .zip(guard.fft.plane())
                    {
                        *n += weight * z.norm_sqr() / volume;
                    }
                }
            }
        } else {
            guard
                .fft
                .begin_to_real_batch(comm, &x.as_slice()[..prefix_len], n_bands)
                .map_err(error)?;
            for (band, &weight) in weights.iter().enumerate() {
                for i in 0..guard.fft.plane_count() {
                    guard
                        .fft
                        .to_real_plane_in(band, n_bands, i)
                        .map_err(error)?;
                    if band < keep_bands {
                        let at = band * pp + i * plane_len;
                        keep[at..at + plane_len].copy_from_slice(guard.fft.plane());
                    }
                    for (n, z) in density[i * plane_len..(i + 1) * plane_len]
                        .iter_mut()
                        .zip(guard.fft.plane())
                    {
                        *n += weight * z.norm_sqr() / volume;
                    }
                }
            }
        }
        drop(guard);
        drop(s);
        self.agree(comm, density.iter().any(|v| !v.is_finite()))
    }

    /// Per-band nonlocal expectation in Ha, already reduced across G owners.
    pub fn nonlocal_band_energies<K: Collective>(
        &mut self,
        comm: &K,
        x: &ComplexMatrix,
        energies: &mut [f64],
    ) -> Result<(), SolverError> {
        self.agree(comm, energies.len() != x.cols())?;
        self.nonlocal_leading_band_energies(comm, x, energies)
    }

    /// Like [`Self::nonlocal_band_energies`], returning expectations for the
    /// leading `energies.len()` columns of `x` (`energies.len() <= x.cols()`)
    /// without copying `x` when trailing buffer columns are present.
    pub fn nonlocal_leading_band_energies<K: Collective>(
        &mut self,
        comm: &K,
        x: &ComplexMatrix,
        energies: &mut [f64],
    ) -> Result<(), SolverError> {
        self.agree(
            comm,
            x.rows() != self.local_rows().len()
                || x.cols() > self.capacity
                || energies.len() > x.cols()
                || x.validate_finite().is_err(),
        )?;
        let scratch = self.scratch.clone();
        let mut s = scratch.lock().expect("operator scratch lock");
        self.project_with(comm, x, &mut s)?;
        for (band, e) in energies.iter_mut().enumerate() {
            *e = s
                .projection
                .column(band)
                .iter()
                .zip(s.coupled.column(band))
                .map(|(a, b)| (a.conj() * b).re)
                .sum();
        }
        drop(s);
        self.agree(comm, energies.iter().any(|v| !v.is_finite()))
    }
}

/// R1 (many-empty-band solve, `docs/roadmap/rpa-crpa-plan.md` 3.2): the
/// explicit matrix of this operator and a rigorous upper spectral bound.
/// Neither runs inside the SCF or the iterative band solvers' apply loop.
impl DistributedComplexHamiltonian {
    /// Every rank's owned rows (global index, kinetic, projector row), gathered
    /// in global plane-wave order. A permutation of the owned values: the
    /// result has the same bits for every rank count.
    fn gather_rows<K: Collective>(
        &self,
        comm: &K,
    ) -> Result<(Vec<f64>, ComplexMatrix), SolverError> {
        let n = self.global_len;
        let p = self.projectors.cols();
        let width = 2 + 2 * p;
        let rows = self.local_rows();
        let mut lens = vec![0.; comm.size()];
        comm.allgatherv_f64(&[rows.len() as f64], &vec![1; comm.size()], &mut lens)
            .map_err(error)?;
        let counts: Vec<usize> = lens.iter().map(|&l| l as usize * width).collect();
        if counts.iter().sum::<usize>() != n * width {
            return Err(SolverError::InvalidParameter("dense matrix row layout"));
        }
        let mut local = Vec::with_capacity(rows.len() * width);
        let materialized;
        let proj_ref: &ComplexMatrix = match &self.projectors {
            Projectors::Dense(m) => m,
            Projectors::Compact(c) => {
                let mut buf = ComplexMatrix::zeros(c.rows(), c.cols())?;
                let mut phases = Vec::new();
                c.materialize_into(buf.as_mut_slice(), &mut phases);
                materialized = buf;
                &materialized
            }
        };
        for (i, &g) in rows.iter().enumerate() {
            local.push(g as f64);
            local.push(self.kinetic[i]);
            for c in 0..p {
                let z = proj_ref[(i, c)];
                local.extend([z.re, z.im]);
            }
        }
        let mut all = vec![0.; n * width];
        comm.allgatherv_f64(&local, &counts, &mut all)
            .map_err(error)?;
        let mut kinetic = vec![f64::NAN; n];
        let mut projectors = ComplexMatrix::zeros(n, p)?;
        for row in all.chunks_exact(width) {
            let g = row[0] as usize;
            if g >= n || !kinetic[g].is_nan() {
                return Err(SolverError::InvalidParameter("dense matrix row ownership"));
            }
            kinetic[g] = row[1];
            for c in 0..p {
                projectors[(g, c)] = C::new(row[2 + 2 * c], row[3 + 2 * c]);
            }
        }
        Ok((kinetic, projectors))
    }

    /// Replicated explicit H_k (`global_len()` square, rows and columns in
    /// global plane-wave order):
    /// `T_G delta_GG' + V_N(G - G') + sum_atom sum_ij P_Gi D_ij conj(P_G'j)`,
    /// with `V_N(h) = N^-1 sum_r V(r) exp(-i h.r)` on this operator's grid and
    /// `G - G'` taken modulo the grid, which is exactly the convolution the
    /// FFT apply performs; the dense matrix and [`Self::apply_block`] are the
    /// same linear map up to roundoff, through an independent route (one
    /// serial 3D DFT of the gathered potential, no distributed FFT). The
    /// result is Hermitian by construction (averaged with its adjoint) and
    /// has identical bits on every rank for every rank count. Memory: one
    /// N x N complex matrix plus one full grid. Collective.
    pub fn dense_matrix<K: Collective>(&self, comm: &K) -> Result<ComplexMatrix, SolverError> {
        self.agree(comm, self.epoch.is_none())?;
        let (kinetic, projectors) = self.gather_rows(comm)?;
        let shape = self.fft.shape();
        let mut full = vec![0.; shape.iter().product()];
        let mut scratch = Vec::new();
        self.fft
            .gather_planes(comm, &self.potential, &mut scratch, &mut full)
            .map_err(error)?;
        drop(scratch);
        let real = ndarray::Array3::from_shape_vec(
            shape,
            full.into_iter().map(|v| C::new(v, 0.)).collect(),
        )
        .map_err(error)?;
        let mut vg = ndarray::Array3::zeros(shape);
        {
            use dft_numerics::Fft3d;
            dft_numerics::FftPlan3d::new(shape)
                .map_err(error)?
                .to_reciprocal(&real, &mut vg)
                .map_err(error)?;
        }
        drop(real);
        let n = self.global_len;
        let mut h = ComplexMatrix::zeros(n, n)?;
        for j in 0..n {
            let b = self.g_to_fft[j];
            let column = h.column_mut(j);
            for (value, a) in column.iter_mut().zip(&self.g_to_fft) {
                *value = vg[[
                    (a[0] + shape[0] - b[0]) % shape[0],
                    (a[1] + shape[1] - b[1]) % shape[1],
                    (a[2] + shape[2] - b[2]) % shape[2],
                ]];
            }
            column[j] += kinetic[j];
        }
        drop(vg);
        // Q = P D (block diagonal per atom), then H += Q P^H column by column.
        let p = projectors.cols();
        let mut q = ComplexMatrix::zeros(n, p)?;
        let mut offset = 0;
        for (&count, d) in self.channels.iter().zip(&self.couplings) {
            for j in 0..count {
                for i in 0..count {
                    let coupling = d[i * count + j];
                    if coupling == 0. {
                        continue;
                    }
                    for g in 0..n {
                        let z = coupling * projectors[(g, offset + i)];
                        q[(g, offset + j)] += z;
                    }
                }
            }
            offset += count;
        }
        for j in 0..n {
            for c in 0..p {
                let s = projectors[(j, c)].conj();
                if s == C::default() {
                    continue;
                }
                for (value, z) in h.column_mut(j).iter_mut().zip(q.column(c)) {
                    *value += z * s;
                }
            }
        }
        for j in 0..n {
            h[(j, j)] = C::new(h[(j, j)].re, 0.);
            for i in 0..j {
                let average = (h[(i, j)] + h[(j, i)].conj()) * 0.5;
                h[(i, j)] = average;
                h[(j, i)] = average.conj();
            }
        }
        h.validate_finite()?;
        self.agree(comm, false)?;
        Ok(h)
    }

    /// Rigorous upper bound of the spectrum (Ha):
    /// `max T + max V(r) + max(0, max_atom lambda_max(D_atom)) lambda_max(P^H P)`.
    /// Each term bounds its operator's Rayleigh quotient (the FFT apply's
    /// local part is `N^-1 sum_r V(r) |psi(r)|^2` with Parseval). Collective.
    pub fn spectral_upper_bound<K: Collective>(&mut self, comm: &K) -> Result<f64, SolverError> {
        self.agree(comm, self.epoch.is_none())?;
        let local = [
            self.kinetic
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max),
            self.potential
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max),
        ];
        let mut all = vec![0.; 2 * comm.size()];
        comm.allgatherv_f64(&local, &vec![2; comm.size()], &mut all)
            .map_err(error)?;
        let t = all
            .iter()
            .step_by(2)
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let v = all
            .iter()
            .skip(1)
            .step_by(2)
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let p = self.projectors.cols();
        let mut nonlocal = 0.;
        if p > 0 {
            let materialized;
            let proj_ref: &ComplexMatrix = match &self.projectors {
                Projectors::Dense(m) => m,
                Projectors::Compact(c) => {
                    let mut buf = ComplexMatrix::zeros(c.rows(), c.cols())?;
                    let mut phases = Vec::new();
                    c.materialize_into(buf.as_mut_slice(), &mut phases);
                    materialized = buf;
                    &materialized
                }
            };
            let mut gram = dft_numerics::linalg::gemm(
                proj_ref,
                MatrixOp::Adjoint,
                proj_ref,
                MatrixOp::Identity,
            )?;
            let flat: Vec<f64> = gram.as_slice().iter().flat_map(|z| [z.re, z.im]).collect();
            let mut sum = vec![0.; flat.len()];
            comm.tree_sum_f64(&flat, &mut sum).map_err(error)?;
            for (z, pair) in gram.as_mut_slice().iter_mut().zip(sum.as_chunks::<2>().0) {
                *z = C::new(pair[0], pair[1]);
            }
            for j in 0..p {
                for i in 0..j {
                    let average = (gram[(i, j)] + gram[(j, i)].conj()) * 0.5;
                    gram[(i, j)] = average;
                    gram[(j, i)] = average.conj();
                }
            }
            let norm = dft_numerics::linalg::hermitian_eigh(&gram)?
                .0
                .last()
                .copied()
                .unwrap_or(0.);
            let mut coupling = 0_f64;
            for (&count, d) in self.channels.iter().zip(&self.couplings) {
                if count == 0 {
                    continue;
                }
                let mut m = ComplexMatrix::zeros(count, count)?;
                for j in 0..count {
                    for i in 0..count {
                        m[(i, j)] = C::new(0.5 * (d[i * count + j] + d[j * count + i]), 0.);
                    }
                }
                let top = dft_numerics::linalg::hermitian_eigh(&m)?.0[count - 1];
                coupling = coupling.max(top);
            }
            nonlocal = coupling.max(0.) * norm.max(0.);
        }
        let bound = t + v + nonlocal;
        if !bound.is_finite() {
            return Err(SolverError::InvalidParameter("nonfinite spectral bound"));
        }
        Ok(bound)
    }
}

impl dft_solvers::ref_davidson_complex::DistributedComplexOperator
    for DistributedComplexHamiltonian
{
    fn global_len(&self) -> usize {
        self.global_len()
    }
    fn local_rows(&self) -> &[usize] {
        self.local_rows()
    }
    fn worker_pool(&self) -> Option<Arc<WorkerPool>> {
        Some(self.worker_pool())
    }
    fn apply_block<K: Collective>(
        &mut self,
        comm: &K,
        x: &ComplexMatrix,
        out: &mut ComplexMatrix,
    ) -> Result<(), SolverError> {
        self.apply_block(comm, x, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{density, hamiltonian::Hamiltonian};
    use dft_geometry::Cell;
    use dft_numerics::{FftPlan3d, linalg::norm};
    use dft_solvers::LinearOperator;
    use dft_units::Hartree;
    use ndarray::Array3;

    fn fixture(
        cell: &Cell,
        k: [f64; 3],
        projectors: bool,
    ) -> (PlaneWaveBasis, FftGridSpec, Hamiltonian) {
        let basis = PlaneWaveBasis::at_k(cell, Hartree(0.9), k).unwrap();
        let db = PlaneWaveBasis::new(cell, Hartree(3.6)).unwrap();
        let grid = FftGridSpec::new(&basis, &db, None).unwrap();
        let atoms = if projectors {
            [2, 1]
                .into_iter()
                .map(|count| {
                    let columns = (0..count)
                        .map(|j| {
                            basis
                                .momenta()
                                .iter()
                                .map(|g| {
                                    C::from_polar(
                                        0.2 / (1. + g.norm_squared),
                                        g.cartesian[0] * (j + 1) as f64 * 0.37
                                            + g.cartesian[1] * 0.23,
                                    )
                                })
                                .collect()
                        })
                        .collect();
                    let coupling = (0..count * count)
                        .map(|i| if i / count == i % count { 0.7 } else { -0.13 })
                        .collect();
                    (columns, coupling)
                })
                .collect()
        } else {
            Vec::new()
        };
        let nonlocal = NonlocalOperator::from_columns(basis.momenta().to_vec(), atoms, 2);
        let dims = grid.dims();
        let potential = Array3::from_shape_fn(dims, |(i, j, l)| {
            0.2 * (std::f64::consts::TAU * i as f64 / dims[0] as f64).cos()
                + 0.1 * (std::f64::consts::TAU * j as f64 / dims[1] as f64).sin()
                - 0.07 * (std::f64::consts::TAU * l as f64 / dims[2] as f64).cos()
        });
        let h = Hamiltonian::new_with_grid(&basis, grid.clone(), potential, nonlocal).unwrap();
        (basis, grid, h)
    }

    /// GK16: the column-pass diagonal equals the former row-outer loop bit for
    /// bit, including skipped zero couplings and a G = 0 row with T = +0.
    #[test]
    fn static_diagonal_matches_row_outer_loop_bitwise() {
        let rows = 37;
        let channels = [4usize, 1, 3];
        let p: usize = channels.iter().sum();
        let mut projectors = ComplexMatrix::zeros(rows, p).unwrap();
        for c in 0..p {
            for g in 0..rows {
                projectors[(g, c)] = if g == 0 && c % 2 == 0 {
                    C::new(0., -0.)
                } else {
                    C::new(
                        ((g * 5 + c * 3 + 1) as f64).sin() * 0.3,
                        ((g * 2 + c * 7) as f64).cos() * 0.2,
                    )
                };
            }
        }
        let couplings: Vec<Vec<f64>> = channels
            .iter()
            .enumerate()
            .map(|(a, &n)| {
                (0..n * n)
                    .map(|k| match (k + a) % 3 {
                        0 => 0.,
                        1 => -0.,
                        _ => 0.4 - 0.11 * k as f64,
                    })
                    .collect()
            })
            .collect();
        let kinetic: Vec<f64> = (0..rows).map(|g| 0.5 * (g * g) as f64 / 7.).collect();
        let mut reference = kinetic.clone();
        let mut offset = 0;
        for (&count, coupling) in channels.iter().zip(&couplings) {
            for (g, value) in reference.iter_mut().enumerate() {
                for i in 0..count {
                    for j in 0..count {
                        *value += (coupling[i * count + j]
                            * projectors[(g, offset + i)]
                            * projectors[(g, offset + j)].conj())
                        .re;
                    }
                }
            }
            offset += count;
        }
        let fast = static_diagonal(&kinetic, &projectors, &channels, &couplings);
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&fast), bits(&reference));
    }

    fn waves(rows: usize, bands: usize) -> ComplexMatrix {
        let mut x = ComplexMatrix::zeros(rows, bands).unwrap();
        for j in 0..bands {
            for i in 0..rows {
                x[(i, j)] = C::new(
                    ((i * 7 + j * 13 + 1) as f64).sin(),
                    ((i * 11 + j * 3 + 2) as f64).cos(),
                );
            }
            let length = norm(x.column(j));
            for z in x.column_mut(j) {
                *z /= length;
            }
        }
        x
    }

    #[test]
    fn complex_owned_h_density_and_nonlocal_match_serial() {
        let mut worst_h = 0_f64;
        let mut worst_density = 0_f64;
        let mut worst_nl = 0_f64;
        for skew in [false, true] {
            let cell = Cell::from_user_rows_bohr(if skew {
                [[6., 0., 0.], [0.7, 5.5, 0.], [0.3, -0.2, 7.]]
            } else {
                [[6., 0., 0.], [0., 6., 0.], [0., 0., 6.]]
            })
            .unwrap();
            for k in [[0.; 3], [0.25; 3], [-0.5, 0., -0.5], [0.13, -0.21, 0.07]] {
                for projectors in [false, true] {
                    let (basis, grid, h) = fixture(&cell, k, projectors);
                    for bands in [1, 3] {
                        let x = waves(basis.vectors().len(), bands);
                        let mut hx = ComplexMatrix::zeros(x.rows(), bands).unwrap();
                        h.apply_block(&x, &mut hx).unwrap();
                        let weights: Vec<_> =
                            (0..bands).map(|j| if j == 0 { 0.7 } else { 0. }).collect();
                        let rho = density::from_orbitals(
                            &(0..bands).map(|j| x.column(j).to_vec()).collect::<Vec<_>>(),
                            &weights,
                            &grid,
                            cell.volume_bohr3(),
                            &mut FftPlan3d::new(grid.dims()).unwrap(),
                        )
                        .unwrap();
                        let expected_nl: Vec<_> = (0..bands)
                            .map(|j| {
                                let mut y = vec![C::default(); x.rows()];
                                h.nonlocal().apply(x.column(j), &mut y).unwrap();
                                x.column(j)
                                    .iter()
                                    .zip(y)
                                    .map(|(a, b)| (a.conj() * b).re)
                                    .sum::<f64>()
                            })
                            .collect();
                        for ranks in [1, 3, 8] {
                            // Hamiltonian owns mutable scratch and is not Sync; only
                            // immutable input/oracle arrays cross the simulator boundary.
                            let outputs = dft_mpi::simulate(ranks, |comm| {
                                let (_, _, h) = fixture(&cell, k, projectors);
                                let mut op = DistributedComplexHamiltonian::new_owned(
                                    &basis,
                                    &grid,
                                    h.nonlocal(),
                                    bands,
                                    comm.rank(),
                                    ranks,
                                    WorkerPool::new(1).unwrap(),
                                )
                                .unwrap();
                                let offsets = op.plane_offsets();
                                let potential: Vec<_> = offsets
                                    .iter()
                                    .map(|&i| h.local_potential_values()[i])
                                    .collect();
                                op.set_owned_potential(&potential, 0).unwrap();
                                let mut local =
                                    ComplexMatrix::zeros(op.local_rows().len(), bands).unwrap();
                                for j in 0..bands {
                                    for (i, &g) in op.local_rows().iter().enumerate() {
                                        local[(i, j)] = x[(g, j)];
                                    }
                                }
                                let mut out = ComplexMatrix::zeros(local.rows(), bands).unwrap();
                                op.apply_block(comm, &local, &mut out).unwrap();
                                let dh = (0..bands)
                                    .flat_map(|j| {
                                        op.local_rows()
                                            .iter()
                                            .enumerate()
                                            .map(move |(i, &g)| (i, g, j))
                                    })
                                    .map(|(i, g, j)| (out[(i, j)] - hx[(g, j)]).norm())
                                    .fold(0., f64::max);
                                let mut density = vec![0.; offsets.len()];
                                op.band_density_sum(
                                    comm,
                                    &local,
                                    &weights,
                                    cell.volume_bohr3(),
                                    &mut density,
                                )
                                .unwrap();
                                let dn = offsets
                                    .iter()
                                    .zip(&density)
                                    .map(|(&i, n)| (n - rho.as_slice().unwrap()[i]).abs())
                                    .fold(0., f64::max);
                                let mut energies = vec![0.; bands];
                                op.nonlocal_band_energies(comm, &local, &mut energies)
                                    .unwrap();
                                let de = energies
                                    .iter()
                                    .zip(&expected_nl)
                                    .map(|(a, b)| (a - b).abs())
                                    .fold(0., f64::max);
                                // Reuse the buffers after their density and projection mutations.
                                let old = out.clone();
                                op.apply_block(comm, &local, &mut out).unwrap();
                                assert_eq!(old, out);
                                assert!(op.set_owned_potential(&potential, 0).is_err());
                                (dh, dn, de)
                            });
                            for (dh, dn, de) in outputs {
                                worst_h = worst_h.max(dh);
                                worst_density = worst_density.max(dn);
                                worst_nl = worst_nl.max(de);
                                assert!(dh < 1e-13, "H error {dh:e} Ha");
                                assert!(dn < 1e-13, "density error {dn:e} e/Bohr^3");
                                assert!(de < 1e-13, "nonlocal error {de:e} Ha");
                            }
                        }
                    }
                }
            }
        }
        eprintln!(
            "G3 complex operator: max H={worst_h:e} Ha, density={worst_density:e} e/Bohr^3, nonlocal={worst_nl:e} Ha"
        );
    }

    /// R1: the explicit dense H_k equals the FFT apply on unit vectors, is
    /// bit-identical across rank counts, and the spectral bound is an upper
    /// bound of its largest eigenvalue.
    #[test]
    fn dense_matrix_matches_apply_and_bounds_spectrum() {
        let mut worst = 0_f64;
        for skew in [false, true] {
            let cell = Cell::from_user_rows_bohr(if skew {
                [[6., 0., 0.], [0.7, 5.5, 0.], [0.3, -0.2, 7.]]
            } else {
                [[6., 0., 0.], [0., 6., 0.], [0., 0., 6.]]
            })
            .unwrap();
            for k in [[0.; 3], [0.13, -0.21, 0.07]] {
                for projectors in [false, true] {
                    let (basis, grid, h) = fixture(&cell, k, projectors);
                    let n = basis.vectors().len();
                    let mut identity = ComplexMatrix::zeros(n, n).unwrap();
                    for i in 0..n {
                        identity[(i, i)] = C::new(1., 0.);
                    }
                    let mut expected = ComplexMatrix::zeros(n, n).unwrap();
                    h.apply_block(&identity, &mut expected).unwrap();
                    let mut reference: Option<Vec<u64>> = None;
                    for ranks in [1, 3] {
                        let outputs = dft_mpi::simulate(ranks, |comm| {
                            let (_, _, h) = fixture(&cell, k, projectors);
                            let mut op = DistributedComplexHamiltonian::new_owned(
                                &basis,
                                &grid,
                                h.nonlocal(),
                                1,
                                comm.rank(),
                                ranks,
                                WorkerPool::new(1).unwrap(),
                            )
                            .unwrap();
                            let potential: Vec<_> = op
                                .plane_offsets()
                                .iter()
                                .map(|&i| h.local_potential_values()[i])
                                .collect();
                            op.set_owned_potential(&potential, 0).unwrap();
                            let dense = op.dense_matrix(comm).unwrap();
                            let bound = op.spectral_upper_bound(comm).unwrap();
                            (dense, bound)
                        });
                        for (dense, bound) in outputs {
                            let bits: Vec<u64> = dense
                                .as_slice()
                                .iter()
                                .flat_map(|z| [z.re.to_bits(), z.im.to_bits()])
                                .collect();
                            match &reference {
                                None => reference = Some(bits),
                                Some(r) => assert!(*r == bits, "dense H differs across ranks"),
                            }
                            let error = dense
                                .as_slice()
                                .iter()
                                .zip(expected.as_slice())
                                .map(|(a, b)| (a - b).norm())
                                .fold(0., f64::max);
                            worst = worst.max(error);
                            assert!(error < 1e-13, "dense vs apply {error:e} Ha");
                            let top = *dft_numerics::linalg::hermitian_eigh(&dense)
                                .unwrap()
                                .0
                                .last()
                                .unwrap();
                            assert!(bound >= top, "bound {bound} below lambda_max {top}");
                        }
                    }
                }
            }
        }
        eprintln!("R1 dense H vs FFT apply: max {worst:e} Ha");
    }

    #[test]
    fn complex_empty_owners_delta_and_collective_rejection() {
        let cell = Cell::from_user_rows_bohr([[2., 0., 0.], [0.1, 2., 0.], [0., 0., 2.]]).unwrap();
        for ranks in [1, 3, 8] {
            dft_mpi::simulate(ranks, |comm| {
                let (basis, grid, h) = fixture(&cell, [0.1, -0.05, 0.], true);
                let mut op = DistributedComplexHamiltonian::new_owned(
                    &basis,
                    &grid,
                    h.nonlocal(),
                    2,
                    comm.rank(),
                    ranks,
                    WorkerPool::new(1).unwrap(),
                )
                .unwrap();
                let mut x = ComplexMatrix::zeros(op.local_rows().len(), 2).unwrap();
                for j in 0..2 {
                    for z in x.column_mut(j) {
                        *z = C::new(0.3, 0.4);
                    }
                }
                let potential: Vec<_> = op
                    .plane_offsets()
                    .iter()
                    .map(|&i| h.local_potential_values()[i])
                    .collect();
                let mut hx = ComplexMatrix::zeros(x.rows(), 2).unwrap();
                // An unset potential on even an empty owner fails collectively.
                if comm.rank() + 1 != ranks {
                    op.set_owned_potential(&potential, 0).unwrap();
                }
                assert!(op.apply_block(comm, &x, &mut hx).is_err());
                if comm.rank() + 1 == ranks {
                    op.set_owned_potential(&potential, 0).unwrap();
                }
                op.apply_block(comm, &x, &mut hx).unwrap();
                let change: Vec<_> = potential.iter().map(|v| 0.2 - 0.13 * v).collect();
                let mut updated = hx.clone();
                op.add_local_change(comm, &x, &change, &mut updated)
                    .unwrap();
                let next: Vec<_> = potential.iter().zip(&change).map(|(v, d)| v + d).collect();
                op.set_owned_potential(&next, 1).unwrap();
                op.apply_block(comm, &x, &mut hx).unwrap();
                let delta = hx
                    .as_slice()
                    .iter()
                    .zip(updated.as_slice())
                    .map(|(a, b)| (*a - *b).norm())
                    .fold(0., f64::max);
                assert!(delta < 1e-13, "delta-HX error {delta:e} Ha");
                let empty = ComplexMatrix::zeros(x.rows(), 0).unwrap();
                let mut out = empty.clone();
                op.apply_block(comm, &empty, &mut out).unwrap();
                let mut density = vec![1.; op.plane_points()];
                op.band_density_sum(comm, &empty, &[], cell.volume_bohr3(), &mut density)
                    .unwrap();
                assert!(density.iter().all(|&n| n == 0.));
                // Invalid shape on one rank must be agreed before FFT work.
                let bad =
                    ComplexMatrix::zeros(x.rows() + usize::from(comm.rank() == 0), 2).unwrap();
                assert!(op.apply_block(comm, &bad, &mut hx).is_err());
            });
        }
    }

    #[test]
    fn shared_scratch_and_compact_projectors_match_private_dense_bitwise() {
        use crate::hamiltonian::Species;
        use std::sync::Mutex;

        // Multi-atom cell sharing species factors so CompactProjectorRows is
        // strictly smaller than dense (rows x P).
        let cell =
            Cell::from_user_rows_bohr([[7.5, 0., 0.], [0.3, 7.2, 0.], [0., -0.2, 7.8]]).unwrap();
        let db = PlaneWaveBasis::new(&cell, Hartree(4.8)).unwrap();
        let kpoints = [[0.0, 0.0, 0.0], [0.25, -0.125, 0.0], [0.13, 0.21, -0.07]];
        let positions = [
            [0.0, 0.0, 0.0],
            [1.8, 0.9, 0.4],
            [3.6, 2.1, 1.3],
            [0.7, 3.8, 2.9],
            [2.4, 4.9, 4.1],
        ];
        let ls = [0usize, 1];
        let mesh = 41usize;
        let fmt_grid = |f: &dyn Fn(f64) -> f64| -> String {
            (0..mesh)
                .map(|i| format!("{:.17e}", f(i as f64 * 0.15)))
                .collect::<Vec<_>>()
                .join(" ")
        };
        let mut beta = String::new();
        for (j, &l) in ls.iter().enumerate() {
            let i = j + 1;
            beta.push_str(&format!(
                "<PP_BETA.{i} index=\"{i}\" angular_momentum=\"{l}\" cutoff_radius=\"12\" cutoff_radius_index=\"{mesh}\">{}</PP_BETA.{i}>",
                fmt_grid(&|r| r.powi(l as i32 + 1) * (-r * r / (1. + j as f64 * 0.1)).exp())
            ));
        }
        let pp = dft_upf::parse_upf(&format!(
            r#"<UPF version="2.0.1"><PP_INFO>Synthetic WP3 fixture</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="Xx" pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PZ" z_valence="4" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="1" l_max_rho="0" l_local="-1" mesh_size="{mesh}" number_of_wfc="0" number_of_proj="2"/>
<PP_MESH dx="0.15" mesh="{mesh}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH><PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL>{beta}<PP_DIJ>1.0 0.0 0.0 1.1</PP_DIJ></PP_NONLOCAL><PP_RHOATOM>{}</PP_RHOATOM></UPF>"#,
            fmt_grid(&|r| r),
            fmt_grid(&|_| 0.15),
            fmt_grid(&|r| -2.0 / (1.0 + r)),
            fmt_grid(&|_| 0.0)
        ))
        .unwrap();
        let species = [Species {
            potential: &pp,
            positions_bohr: &positions,
        }];

        let bits_c = |m: &ComplexMatrix| -> Vec<u64> {
            m.as_slice()
                .iter()
                .flat_map(|z| [z.re.to_bits(), z.im.to_bits()])
                .collect()
        };
        let bits_f = |v: &[f64]| -> Vec<u64> { v.iter().map(|x| x.to_bits()).collect() };

        for ranks in [1usize, 3] {
            dft_mpi::simulate(ranks, |comm| {
                let workers = WorkerPool::new(1).unwrap();
                let shared_scratch =
                    Arc::new(Mutex::new(ComplexOperatorScratch::new(workers.clone())));
                let bands = 3usize;
                let weights = [0.7, 0.3, 0.0];

                let mut ops_private = Vec::new();
                let mut ops_shared = Vec::new();
                let mut bases = Vec::new();
                let mut grids = Vec::new();
                let mut xs = Vec::new();
                let mut pots = Vec::new();
                let mut deltas = Vec::new();

                for (ki, &k) in kpoints.iter().enumerate() {
                    let basis = PlaneWaveBasis::at_k(&cell, Hartree(1.2), k).unwrap();
                    let grid = FftGridSpec::new(&basis, &db, None).unwrap();
                    let nl = NonlocalOperator::new(&basis, cell.volume_bohr3(), &species).unwrap();

                    let op_priv = DistributedComplexHamiltonian::new_owned(
                        &basis,
                        &grid,
                        &nl,
                        bands,
                        comm.rank(),
                        ranks,
                        workers.clone(),
                    )
                    .unwrap();
                    let nl_owned = NonlocalOperator::new_owned_rows_only_with_rule(
                        &basis,
                        cell.volume_bohr3(),
                        &species,
                        dft_upf::radial::RadialEvenRule::Simpson3_8,
                        op_priv.local_rows(),
                    )
                    .unwrap();

                    let op_sh = DistributedComplexHamiltonian::new_owned_shared(
                        &basis,
                        &grid,
                        &nl_owned,
                        bands,
                        comm.rank(),
                        ranks,
                        workers.clone(),
                        Arc::clone(&shared_scratch),
                    )
                    .unwrap();

                    if !op_sh.local_rows().is_empty() {
                        assert!(
                            matches!(op_sh.projectors, Projectors::Compact(_)),
                            "ranks={ranks} k={ki}: expected Compact projectors for 5 identical atoms"
                        );
                        assert!(
                            op_sh.payload_bytes() < op_priv.payload_bytes(),
                            "ranks={ranks} k={ki}: shared compact payload {} must be < private dense {}",
                            op_sh.payload_bytes(),
                            op_priv.payload_bytes()
                        );
                    }

                    let dims = grid.dims();
                    let pot_vec: Vec<f64> = op_priv
                        .plane_offsets()
                        .iter()
                        .map(|&idx| {
                            let z = idx % dims[2];
                            let y = (idx / dims[2]) % dims[1];
                            let x = idx / (dims[1] * dims[2]);
                            0.25 * (std::f64::consts::TAU * x as f64 / dims[0] as f64).cos()
                                - 0.13 * (std::f64::consts::TAU * y as f64 / dims[1] as f64).sin()
                                + 0.09 * (std::f64::consts::TAU * z as f64 / dims[2] as f64).cos()
                        })
                        .collect();
                    let delta_vec: Vec<f64> = pot_vec.iter().map(|&v| 0.07 - 0.11 * v).collect();
                    let x = waves(op_priv.local_rows().len(), bands);

                    ops_private.push(op_priv);
                    ops_shared.push(op_sh);
                    bases.push(basis);
                    grids.push(grid);
                    xs.push(x);
                    pots.push(pot_vec);
                    deltas.push(delta_vec);
                }

                // Interleave operations across multiple k-points sharing the same
                // scratch to exercise cache eviction, re-materialization, and
                // FFT work buffer attach/detach.
                for round in 0..2u64 {
                    for ki in 0..kpoints.len() {
                        let epoch = round + 1;
                        let pot: Vec<f64> =
                            pots[ki].iter().map(|&v| v + 0.05 * round as f64).collect();
                        let pot_arc: Arc<[f64]> = Arc::from(pot.as_slice());

                        ops_private[ki].set_owned_potential(&pot, epoch).unwrap();
                        ops_shared[ki]
                            .set_shared_potential(Arc::clone(&pot_arc), epoch)
                            .unwrap();

                        let mut hx_priv = ComplexMatrix::zeros(xs[ki].rows(), bands).unwrap();
                        let mut hx_sh = ComplexMatrix::zeros(xs[ki].rows(), bands).unwrap();
                        ops_private[ki]
                            .apply_block(comm, &xs[ki], &mut hx_priv)
                            .unwrap();
                        ops_shared[ki]
                            .apply_block(comm, &xs[ki], &mut hx_sh)
                            .unwrap();
                        assert_eq!(
                            bits_c(&hx_sh),
                            bits_c(&hx_priv),
                            "apply_block mismatch at ranks={ranks} k={ki} round={round}"
                        );

                        // Second apply hits the shared projector cache for this k.
                        let mut hx_sh2 = ComplexMatrix::zeros(xs[ki].rows(), bands).unwrap();
                        ops_shared[ki]
                            .apply_block(comm, &xs[ki], &mut hx_sh2)
                            .unwrap();
                        assert_eq!(bits_c(&hx_sh2), bits_c(&hx_priv));

                        ops_private[ki]
                            .add_local_change(comm, &xs[ki], &deltas[ki], &mut hx_priv)
                            .unwrap();
                        ops_shared[ki]
                            .add_local_change(comm, &xs[ki], &deltas[ki], &mut hx_sh)
                            .unwrap();
                        assert_eq!(
                            bits_c(&hx_sh),
                            bits_c(&hx_priv),
                            "add_local_change mismatch at ranks={ranks} k={ki} round={round}"
                        );

                        let mut rho_priv = vec![0.0; ops_private[ki].plane_points()];
                        let mut rho_sh = vec![0.0; ops_shared[ki].plane_points()];
                        ops_private[ki]
                            .band_density_sum(
                                comm,
                                &xs[ki],
                                &weights,
                                cell.volume_bohr3(),
                                &mut rho_priv,
                            )
                            .unwrap();
                        ops_shared[ki]
                            .band_density_sum(
                                comm,
                                &xs[ki],
                                &weights,
                                cell.volume_bohr3(),
                                &mut rho_sh,
                            )
                            .unwrap();
                        assert_eq!(
                            bits_f(&rho_sh),
                            bits_f(&rho_priv),
                            "band_density_sum mismatch at ranks={ranks} k={ki} round={round}"
                        );

                        let mut nl_priv = vec![0.0; bands];
                        let mut nl_sh = vec![0.0; bands];
                        ops_private[ki]
                            .nonlocal_band_energies(comm, &xs[ki], &mut nl_priv)
                            .unwrap();
                        ops_shared[ki]
                            .nonlocal_band_energies(comm, &xs[ki], &mut nl_sh)
                            .unwrap();
                        assert_eq!(
                            bits_f(&nl_sh),
                            bits_f(&nl_priv),
                            "nonlocal_band_energies mismatch at ranks={ranks} k={ki} round={round}"
                        );

                        let b_priv = ops_private[ki].spectral_upper_bound(comm).unwrap();
                        let b_sh = ops_shared[ki].spectral_upper_bound(comm).unwrap();
                        assert_eq!(
                            b_sh.to_bits(),
                            b_priv.to_bits(),
                            "spectral_upper_bound mismatch at ranks={ranks} k={ki} round={round}"
                        );
                    }
                }
            });
        }
    }

    #[test]
    fn leading_band_density_rejects_asymmetric_length_collectively_and_matches_truncated() {
        let cell = Cell::from_user_rows_bohr([[7., 0., 0.], [0.2, 7., 0.], [0., 0., 7.]]).unwrap();
        let (basis, grid, _) = fixture(&cell, [0.13, -0.21, 0.07], true);
        let width = 5usize;
        let bands = 3usize;
        let keep_bands = 2usize;
        let x_full = waves(basis.vectors().len(), width);
        let weights = [0.7, 0.3, 0.0];

        // 1. Asymmetric rank-local weights.len() > x.cols() on rank 0 (with rows > 0)
        // must NOT panic before self.agree; every rank must receive Err collectively.
        let results = dft_mpi::simulate(3, |comm| {
            let (_, _, h) = fixture(&cell, [0.13, -0.21, 0.07], true);
            let mut op = DistributedComplexHamiltonian::new_owned(
                &basis,
                &grid,
                h.nonlocal(),
                width,
                comm.rank(),
                3,
                WorkerPool::new(1).unwrap(),
            )
            .unwrap();
            assert!(
                !op.local_rows().is_empty(),
                "test fixture must assign >0 rows per rank"
            );
            let x2 = waves(op.local_rows().len(), 2);
            let mut density = vec![0.0; op.plane_points()];
            let bad_weights = [0.5, 0.5, 0.0];
            let good_weights = [0.5, 0.5];
            let w: &[f64] = if comm.rank() == 0 {
                &bad_weights
            } else {
                &good_weights
            };
            op.band_density_sum_leading_keeping(
                comm,
                &x2,
                w,
                cell.volume_bohr3(),
                &mut density,
                &mut [],
                0,
            )
            .is_err()
        });
        assert_eq!(
            results,
            [true, true, true],
            "all ranks must agree Err when one rank supplies weights.len() > x.cols()"
        );

        // 2. Normal FD leading-column path (width=5, bands=3) matches explicit
        // truncated 3-column matrix bit-for-bit on density & kept slabs and agrees
        // on nonlocal band energies across ranks = 1 and 3.
        for ranks in [1usize, 3] {
            dft_mpi::simulate(ranks, |comm| {
                let (_, _, h) = fixture(&cell, [0.13, -0.21, 0.07], true);
                let mut op = DistributedComplexHamiltonian::new_owned(
                    &basis,
                    &grid,
                    h.nonlocal(),
                    width,
                    comm.rank(),
                    ranks,
                    WorkerPool::new(1).unwrap(),
                )
                .unwrap();
                let mut x_wide = ComplexMatrix::zeros(op.local_rows().len(), width).unwrap();
                for j in 0..width {
                    for (i, &g) in op.local_rows().iter().enumerate() {
                        x_wide[(i, j)] = x_full[(g, j)];
                    }
                }
                let rows = x_wide.rows();
                let x_trunc =
                    ComplexMatrix::new(rows, bands, x_wide.as_slice()[..rows * bands].to_vec())
                        .unwrap();

                let pp = op.plane_points();
                let mut rho_lead = vec![0.0; pp];
                let mut keep_lead = vec![C::default(); keep_bands * pp];
                op.band_density_sum_leading_keeping(
                    comm,
                    &x_wide,
                    &weights,
                    cell.volume_bohr3(),
                    &mut rho_lead,
                    &mut keep_lead,
                    keep_bands,
                )
                .unwrap();

                let mut rho_trunc = vec![0.0; pp];
                let mut keep_trunc = vec![C::default(); keep_bands * pp];
                op.band_density_sum_keeping(
                    comm,
                    &x_trunc,
                    &weights,
                    cell.volume_bohr3(),
                    &mut rho_trunc,
                    &mut keep_trunc,
                    keep_bands,
                )
                .unwrap();

                assert_eq!(
                    rho_lead.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    rho_trunc.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "ranks={ranks}: leading-column density must match truncated matrix bitwise"
                );
                assert_eq!(
                    keep_lead
                        .iter()
                        .flat_map(|z| [z.re.to_bits(), z.im.to_bits()])
                        .collect::<Vec<_>>(),
                    keep_trunc
                        .iter()
                        .flat_map(|z| [z.re.to_bits(), z.im.to_bits()])
                        .collect::<Vec<_>>(),
                    "ranks={ranks}: leading-column kept slabs must match truncated matrix bitwise"
                );

                let mut nl_lead = vec![0.0; bands];
                let mut nl_trunc = vec![0.0; bands];
                op.nonlocal_leading_band_energies(comm, &x_wide, &mut nl_lead)
                    .unwrap();
                op.nonlocal_band_energies(comm, &x_trunc, &mut nl_trunc)
                    .unwrap();
                for (a, b) in nl_lead.iter().zip(&nl_trunc) {
                    assert!(
                        (a - b).abs() < 1e-13,
                        "ranks={ranks}: leading nonlocal energy {a} vs truncated {b}"
                    );
                }
            });
        }
    }

    #[test]
    fn nc_snapshot_preserves_operator_layout_and_projectors() {
        let cell =
            Cell::from_user_rows_bohr([[7.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 9.0]]).unwrap();
        let (basis, grid, h) = fixture(&cell, [0.15, -0.25, 0.3], true);
        let pool = WorkerPool::new(1).unwrap();
        let op =
            DistributedComplexHamiltonian::new_owned(&basis, &grid, h.nonlocal(), 4, 0, 1, pool)
                .unwrap();
        let snap = op.nc_snapshot(cell.volume_bohr3()).unwrap();
        assert_eq!(snap.global_len, op.global_len());
        assert_eq!(snap.local_rows, op.local_rows());
        assert_eq!(snap.kinetic, op.kinetic_diagonal());
        assert_eq!(snap.diagonal_static, op.diagonal_static());
        assert_eq!(snap.fft_shape, op.fft_shape());
        assert_eq!(snap.first_axis, op.first_axis());
        assert_eq!(snap.plane_points, op.plane_points());
        assert_eq!(snap.plane_offsets, op.plane_offsets());
        assert_eq!(snap.local_g_to_fft_linear.len(), snap.local_rows.len());
        assert_eq!(snap.beta.rows(), snap.local_rows.len());
        assert_eq!(snap.beta.cols(), snap.channels.iter().sum::<usize>());
        assert!(Arc::ptr_eq(&snap.identity, &op.identity()));
        let n_grid: usize = snap.fft_shape.iter().product();
        assert_eq!(snap.plane_offsets.len(), n_grid);
        let mut seen_plane = vec![false; n_grid];
        for &off in &snap.plane_offsets {
            assert!(
                !seen_plane[off],
                "plane_offsets must be bijective on 1 rank"
            );
            seen_plane[off] = true;
        }
        assert!(op.nc_snapshot(0.0).is_err());
        assert!(op.nc_snapshot(f64::NAN).is_err());
    }
}
