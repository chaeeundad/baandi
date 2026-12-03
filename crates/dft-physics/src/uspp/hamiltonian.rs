//! Owned-G complex USPP Hamiltonian/overlap pair for the generalized
//! reference Davidson (design 6.1; ADR 0067 decision 6).
//!
//! `H X = T X + V_loc X + P (D B)` and `S X = X + P (Q B)` with the single
//! shared projection `B = P^H X` (one GEMM and one tree sum for both). `D` is
//! a mutable full-symmetric `nc x nc` block per atom (S2b: the bare `D^0`;
//! S2c refreshes it every SCF step with `int V_eff Q_ij`).
//!
//! Identity contract: the H half performs exactly the operations of
//! `DistributedComplexHamiltonian::apply_block` (same FFT, kinetic loop,
//! projection GEMM, reduction, coupling sum order and back GEMM), so with the
//! NC couplings it returns the same bits; with `Q = 0` the S half returns `X`.
use super::{
    UsppError,
    overlap::{OverlapOperator, couple, error, weighted_diagonal},
    validate_blocks,
};
use crate::hamiltonian::NonlocalOperator;
use dft_basis::{FftGridSpec, PlaneWaveBasis};
use dft_mpi::Collective;
use dft_numerics::{linalg::ComplexMatrix, pool::WorkerPool};
use dft_solvers::{
    SolverError, distributed_fft::DistributedPairFft,
    ref_davidson_complex::DistributedComplexOperator,
    ref_davidson_generalized::DistributedGeneralizedComplexOperator,
};
use std::sync::Arc;

pub struct DistributedGeneralizedComplexHamiltonian {
    fft: DistributedPairFft,
    global_len: usize,
    kinetic: Vec<f64>,
    /// Kinetic plus `sum D_ij P_gi conj(P_gj)`; refreshed by `set_couplings`.
    diagonal: Vec<f64>,
    couplings: Vec<Vec<f64>>,
    overlap: OverlapOperator,
    potential: Vec<f64>,
    epoch: Option<u64>,
    coupled: ComplexMatrix,
    back: ComplexMatrix,
}

impl DistributedGeneralizedComplexHamiltonian {
    /// Collective (the overlap SPD certificate reduces the projector Gram
    /// matrix). `couplings`: one symmetric `nc x nc` `D` block per atom, or
    /// `None` for the NC operator's own couplings (the expanded bare `D^0`).
    /// `q_blocks`: one symmetric `nc x nc` block per atom.
    #[allow(clippy::too_many_arguments)]
    pub fn new_owned<K: Collective>(
        comm: &K,
        basis: &PlaneWaveBasis,
        grid: &FftGridSpec,
        nonlocal: &NonlocalOperator,
        couplings: Option<Vec<Vec<f64>>>,
        q_blocks: Vec<Vec<f64>>,
        capacity: usize,
        pool: Arc<WorkerPool>,
    ) -> Result<Self, UsppError> {
        let (rank, ranks) = (comm.rank(), comm.size());
        if capacity == 0 || grid.g_to_fft().len() != basis.vectors().len() {
            return Err(UsppError::Shape("generalized distributed layout"));
        }
        for (g, &index) in basis.vectors().iter().zip(grid.g_to_fft()) {
            if FftGridSpec::map_miller(g.miller, grid.dims()).map_err(error)? != index {
                return Err(UsppError::Shape("generalized distributed grid mapping"));
            }
        }
        let fft = DistributedPairFft::new_direct(grid.dims(), grid.g_to_fft(), rank, ranks)
            .map_err(error)?;
        let overlap = OverlapOperator::from_nonlocal(
            comm,
            nonlocal,
            fft.local_positions(),
            q_blocks,
            capacity,
            pool,
        )?;
        let couplings = couplings.unwrap_or_else(|| {
            nonlocal
                .atoms()
                .iter()
                .map(|a| a.coupling_hartree().to_vec())
                .collect()
        });
        validate_blocks(overlap.channels(), &couplings)?;
        let kinetic: Vec<f64> = fft
            .local_positions()
            .iter()
            .map(|&g| basis.momenta()[g].norm_squared / 2.)
            .collect();
        let diagonal = weighted_diagonal(
            &kinetic,
            &overlap.projectors,
            overlap.channels(),
            &couplings,
        );
        if diagonal.iter().any(|v| !v.is_finite()) {
            return Err(UsppError::Shape("generalized nonfinite diagonal"));
        }
        let (rows, p) = (fft.local_len(), overlap.projector_count());
        Ok(Self {
            global_len: basis.vectors().len(),
            potential: vec![f64::NAN; fft.plane_points()],
            fft,
            kinetic,
            diagonal,
            couplings,
            overlap,
            epoch: None,
            coupled: ComplexMatrix::zeros(p, capacity)?,
            back: ComplexMatrix::zeros(rows, capacity)?,
        })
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
    /// Kinetic plus nonlocal diagonal of `H` (Ha); add the mean local V.
    pub fn diagonal_static(&self) -> &[f64] {
        &self.diagonal
    }
    /// Diagonal of `S` on the owned rows.
    pub fn s_diag(&self) -> &[f64] {
        self.overlap.s_diag()
    }
    /// Certified `lambda_min(S)` (design 5.2 telemetry).
    pub fn min_overlap_eigenvalue(&self) -> f64 {
        self.overlap.min_eigenvalue()
    }
    pub fn overlap(&self) -> &OverlapOperator {
        &self.overlap
    }
    pub fn couplings(&self) -> &[Vec<f64>] {
        &self.couplings
    }
    pub fn worker_pool(&self) -> Arc<WorkerPool> {
        self.overlap.pool.clone()
    }
    pub fn capacity(&self) -> usize {
        self.overlap.capacity
    }
    /// Grow the column capacity (no change when not larger). Local.
    pub fn ensure_capacity(&mut self, capacity: usize) -> Result<(), UsppError> {
        if capacity <= self.overlap.capacity {
            return Ok(());
        }
        self.overlap.ensure_capacity(capacity)?;
        let (rows, p) = (self.fft.local_len(), self.overlap.projector_count());
        self.coupled = ComplexMatrix::zeros(p, capacity)?;
        self.back = ComplexMatrix::zeros(rows, capacity)?;
        Ok(())
    }
    /// Replicated projections `B = P^H x` (`p x cols`, channels in atom
    /// order), the input of `becsum`. Collective.
    pub fn projections<K: Collective>(
        &mut self,
        comm: &K,
        x: &ComplexMatrix,
    ) -> Result<ComplexMatrix, SolverError> {
        self.overlap.projections(comm, x)
    }
    /// Epoch of the owned potential (`None` before the first one).
    pub fn owned_epoch(&self) -> Option<u64> {
        self.epoch
    }
    pub fn plane_points(&self) -> usize {
        self.fft.plane_points()
    }
    /// Standard-layout grid offsets of the owned plane points (the layout of
    /// `set_owned_potential`), as in the NC complex Hamiltonian.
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
    pub fn set_owned_potential(&mut self, values: &[f64], epoch: u64) -> Result<(), SolverError> {
        if values.len() != self.plane_points()
            || values.iter().any(|v| !v.is_finite())
            || self.epoch.is_some_and(|old| epoch <= old)
        {
            return Err(SolverError::InvalidParameter(
                "generalized owned potential/epoch",
            ));
        }
        self.potential.copy_from_slice(values);
        self.epoch = Some(epoch);
        Ok(())
    }
    /// Replace the per-atom `D` blocks (full symmetric, Ha) and refresh the
    /// diagonal. Local (no collective); every rank must pass the same blocks.
    pub fn set_couplings(&mut self, couplings: Vec<Vec<f64>>) -> Result<(), UsppError> {
        validate_blocks(self.overlap.channels(), &couplings)?;
        let diagonal = weighted_diagonal(
            &self.kinetic,
            &self.overlap.projectors,
            self.overlap.channels(),
            &couplings,
        );
        if diagonal.iter().any(|v| !v.is_finite()) {
            return Err(UsppError::Shape("generalized nonfinite diagonal"));
        }
        self.couplings = couplings;
        self.diagonal = diagonal;
        Ok(())
    }

    fn check<K: Collective>(
        &self,
        comm: &K,
        x: &ComplexMatrix,
        outs: &[&ComplexMatrix],
    ) -> Result<(), SolverError> {
        self.overlap.agree(
            comm,
            self.epoch.is_none()
                || x.rows() != self.local_rows().len()
                || x.cols() > self.capacity()
                || outs
                    .iter()
                    .any(|o| o.rows() != x.rows() || o.cols() != x.cols())
                || x.validate_finite().is_err(),
        )
    }

    /// `out += P (D B)` with `out = (T + V_loc) x` and `B` already projected.
    fn finish_h<K: Collective>(
        &mut self,
        comm: &K,
        x: &ComplexMatrix,
        out: &mut ComplexMatrix,
    ) -> Result<(), SolverError> {
        self.coupled.resize_columns(x.cols())?;
        if self.overlap.projector_count() > 0 {
            couple(
                &self.overlap.channels,
                &self.couplings,
                &self.overlap.projection,
                &mut self.coupled,
                x.cols(),
            );
            self.overlap
                .back_project(comm, &self.coupled, &mut self.back)?;
            for (y, z) in out.as_mut_slice().iter_mut().zip(self.back.as_slice()) {
                *y += z;
            }
        }
        Ok(())
    }

    fn local_part<K: Collective>(
        &mut self,
        comm: &K,
        x: &ComplexMatrix,
        out: &mut ComplexMatrix,
    ) -> Result<(), SolverError> {
        out.as_mut_slice().copy_from_slice(x.as_slice());
        self.fft
            .apply_local_batch_planes(comm, out.as_mut_slice(), &self.potential, x.cols())
            .map_err(error)?;
        for band in 0..x.cols() {
            for (g, &t) in self.kinetic.iter().enumerate() {
                out[(g, band)] += t * x[(g, band)];
            }
        }
        Ok(())
    }

    /// `hx = H x`, `sx = S x` with one shared projection `P^H x`. Collective.
    pub fn apply_h_and_s_block<K: Collective>(
        &mut self,
        comm: &K,
        x: &ComplexMatrix,
        hx: &mut ComplexMatrix,
        sx: &mut ComplexMatrix,
    ) -> Result<(), SolverError> {
        self.check(comm, x, &[hx, sx])?;
        if x.cols() == 0 {
            return Ok(());
        }
        self.local_part(comm, x, hx)?;
        self.overlap.project(comm, x)?;
        self.finish_h(comm, x, hx)?;
        self.overlap.finish_s(comm, x, sx)?;
        self.overlap.agree(
            comm,
            hx.validate_finite().is_err() || sx.validate_finite().is_err(),
        )
    }

    /// `hx = H x` only (the NC-shaped operator; same bits as the H half).
    pub fn apply_block<K: Collective>(
        &mut self,
        comm: &K,
        x: &ComplexMatrix,
        hx: &mut ComplexMatrix,
    ) -> Result<(), SolverError> {
        self.check(comm, x, &[hx])?;
        if x.cols() == 0 {
            return Ok(());
        }
        self.local_part(comm, x, hx)?;
        self.overlap.project(comm, x)?;
        self.finish_h(comm, x, hx)?;
        self.overlap.agree(comm, hx.validate_finite().is_err())
    }

    /// `sx = S x` (no FFT). Collective.
    pub fn apply_s_block<K: Collective>(
        &mut self,
        comm: &K,
        x: &ComplexMatrix,
        sx: &mut ComplexMatrix,
    ) -> Result<(), SolverError> {
        self.overlap.apply_block(comm, x, sx)
    }
}

impl DistributedGeneralizedComplexOperator for DistributedGeneralizedComplexHamiltonian {
    fn global_len(&self) -> usize {
        self.global_len()
    }
    fn local_rows(&self) -> &[usize] {
        self.local_rows()
    }
    fn worker_pool(&self) -> Option<Arc<WorkerPool>> {
        Some(self.worker_pool())
    }
    fn apply_h_and_s_block<K: Collective>(
        &mut self,
        comm: &K,
        x: &ComplexMatrix,
        hx: &mut ComplexMatrix,
        sx: &mut ComplexMatrix,
    ) -> Result<(), SolverError> {
        self.apply_h_and_s_block(comm, x, hx, sx)
    }
    fn apply_s_block<K: Collective>(
        &mut self,
        comm: &K,
        x: &ComplexMatrix,
        sx: &mut ComplexMatrix,
    ) -> Result<(), SolverError> {
        self.apply_s_block(comm, x, sx)
    }
}

impl DistributedComplexOperator for DistributedGeneralizedComplexHamiltonian {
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
