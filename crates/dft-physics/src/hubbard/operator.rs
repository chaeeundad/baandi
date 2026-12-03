//! The Hubbard operator in `H |psi>` (design 5.3):
//!
//! ```text
//! V_U^s = sum_I sum_{mm'} |phi^I_m> V^{Is}_{mm'} <phi^I_m'|,
//! <psi| V_U |psi> = sum V_{mm'} conj(p_m) p_m',   p = <phi | psi>
//! ```
//!
//! The `NonlocalOperator` is not touched: this operator is added after it.
//! Projection and expansion go through [`ProjectorSpace`] with a metric `M`
//! (`M = I` for plane waves, [`PlaneWaveProjectors`]); a non-orthogonal basis
//! (Track A, `H psi = eps S psi`) supplies its own columns and `M = S`, and the
//! occupation projections become `Phi^H S psi` without changes here.
//!
//! `apply_into` and `expectation_values` use only caller-owned or
//! construction-time scratch: no allocation per apply or per band (scratch
//! grows only through the explicit [`HubbardOperator::ensure_capacity`]).
use super::{HubbardError, Occupations, invalid, numerical};
use dft_numerics::linalg::{ComplexMatrix, MatrixOp, gemm_into};
use num_complex::Complex64 as C;

/// Projection `Phi^H M x` and expansion `y += M Phi w` of a projector basis.
pub trait ProjectorSpace {
    /// Rows of the vectors this space acts on (owned plane-wave rows).
    fn rows(&self) -> usize;
    /// Number of projector columns.
    fn count(&self) -> usize;
    /// `out = Phi^H M x` (`count x x.cols()`); `out` has that shape.
    fn project_into(&self, x: &ComplexMatrix, out: &mut ComplexMatrix) -> Result<(), HubbardError>;
    /// `y += M Phi w` using `scratch` (`rows x w.cols()`).
    fn expand_add(
        &self,
        w: &ComplexMatrix,
        y: &mut ComplexMatrix,
        scratch: &mut ComplexMatrix,
    ) -> Result<(), HubbardError>;
    /// Fixed-order projection of one vector (row order, one accumulator per
    /// column): the deterministic route of occupations and expectations.
    fn project_column(&self, x: &[C], out: &mut [C]);
    /// `y += M Phi w` for one vector, fixed row order.
    fn expand_column(&self, w: &[C], y: &mut [C]);
}

/// Plane-wave projector columns (`M = I`), rows in the caller's row layout.
#[derive(Clone, Debug)]
pub struct PlaneWaveProjectors {
    columns: ComplexMatrix,
}
impl PlaneWaveProjectors {
    pub fn new(columns: ComplexMatrix) -> Result<Self, HubbardError> {
        columns.validate_finite().map_err(numerical)?;
        Ok(Self { columns })
    }
    pub fn columns(&self) -> &ComplexMatrix {
        &self.columns
    }
}
impl ProjectorSpace for PlaneWaveProjectors {
    fn rows(&self) -> usize {
        self.columns.rows()
    }
    fn count(&self) -> usize {
        self.columns.cols()
    }
    fn project_into(&self, x: &ComplexMatrix, out: &mut ComplexMatrix) -> Result<(), HubbardError> {
        gemm_into(&self.columns, MatrixOp::Adjoint, x, MatrixOp::Identity, out).map_err(numerical)
    }
    fn expand_add(
        &self,
        w: &ComplexMatrix,
        y: &mut ComplexMatrix,
        scratch: &mut ComplexMatrix,
    ) -> Result<(), HubbardError> {
        gemm_into(
            &self.columns,
            MatrixOp::Identity,
            w,
            MatrixOp::Identity,
            scratch,
        )
        .map_err(numerical)?;
        for (a, b) in y.as_mut_slice().iter_mut().zip(scratch.as_slice()) {
            *a += b;
        }
        Ok(())
    }
    fn project_column(&self, x: &[C], out: &mut [C]) {
        for (j, o) in out.iter_mut().enumerate() {
            let mut sum = C::default();
            for (a, b) in self.columns.column(j).iter().zip(x) {
                sum += a.conj() * b;
            }
            *o = sum;
        }
    }
    fn expand_column(&self, w: &[C], y: &mut [C]) {
        for (j, &wj) in w.iter().enumerate() {
            for (a, b) in y.iter_mut().zip(self.columns.column(j)) {
                *a += b * wj;
            }
        }
    }
}

/// Hubbard operator for one k block and one spin channel.
pub struct HubbardOperator<P: ProjectorSpace = PlaneWaveProjectors> {
    space: P,
    dims: Vec<usize>,
    offsets: Vec<usize>,
    coupling: Vec<C>,
    capacity: usize,
    projection: ComplexMatrix,
    coupled: ComplexMatrix,
    back: ComplexMatrix,
    band_p: Vec<C>,
    band_q: Vec<C>,
}
impl<P: ProjectorSpace> HubbardOperator<P> {
    /// `dims`: site dimensions in column order (their sum is the column count).
    pub fn new(space: P, dims: &[usize], capacity: usize) -> Result<Self, HubbardError> {
        let count: usize = dims.iter().sum();
        if count != space.count() || capacity == 0 {
            return Err(invalid("operator: site dims, columns or capacity"));
        }
        let mut offsets = Vec::with_capacity(dims.len());
        let mut total = 0;
        for &d in dims {
            offsets.push(total);
            total += d;
        }
        let rows = space.rows();
        let mut s = Self {
            space,
            dims: dims.to_vec(),
            offsets,
            coupling: vec![C::default(); dims.iter().map(|d| d * d).sum()],
            capacity: 0,
            projection: ComplexMatrix::zeros(count, 0).map_err(numerical)?,
            coupled: ComplexMatrix::zeros(count, 0).map_err(numerical)?,
            back: ComplexMatrix::zeros(rows, 0).map_err(numerical)?,
            band_p: vec![C::default(); count],
            band_q: vec![C::default(); count],
        };
        s.ensure_capacity(capacity)?;
        Ok(s)
    }
    pub fn space(&self) -> &P {
        &self.space
    }
    pub fn count(&self) -> usize {
        self.space.count()
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    /// Grow the band scratch (never inside an apply).
    pub fn ensure_capacity(&mut self, capacity: usize) -> Result<(), HubbardError> {
        if capacity <= self.capacity {
            return Ok(());
        }
        for m in [&mut self.projection, &mut self.coupled, &mut self.back] {
            m.reserve_columns(capacity).map_err(numerical)?;
        }
        self.capacity = capacity;
        Ok(())
    }
    /// Set the coupling of spin `spin` from the potential `v` (blocks
    /// `V^{Is}`, row-major), in the same site order as the columns.
    pub fn set_coupling(&mut self, v: &Occupations, spin: usize) -> Result<(), HubbardError> {
        if v.dims() != self.dims.as_slice() || spin >= v.spins() {
            return Err(invalid("operator: coupling shape"));
        }
        let mut at = 0;
        for site in 0..self.dims.len() {
            let b = v.block(spin, site);
            self.coupling[at..at + b.len()].copy_from_slice(b);
            at += b.len();
        }
        Ok(())
    }
    /// The packed coupling (row-major blocks in site order).
    pub fn coupling(&self) -> &[C] {
        &self.coupling
    }
    fn couple_column(dims: &[usize], offsets: &[usize], coupling: &[C], p: &[C], q: &mut [C]) {
        let mut at = 0;
        for (&d, &o) in dims.iter().zip(offsets) {
            let v = &coupling[at..at + d * d];
            for m in 0..d {
                let mut sum = C::default();
                for mp in 0..d {
                    sum += v[m * d + mp] * p[o + mp];
                }
                q[o + m] = sum;
            }
            at += d * d;
        }
    }
    /// `coupled[:, b] = V projection[:, b]` (block diagonal per site).
    pub fn couple(
        &self,
        projection: &ComplexMatrix,
        coupled: &mut ComplexMatrix,
    ) -> Result<(), HubbardError> {
        if projection.rows() != self.count()
            || coupled.rows() != self.count()
            || coupled.cols() != projection.cols()
        {
            return Err(invalid("operator: couple shape"));
        }
        for b in 0..projection.cols() {
            Self::couple_column(
                &self.dims,
                &self.offsets,
                &self.coupling,
                projection.column(b),
                coupled.column_mut(b),
            );
        }
        Ok(())
    }
    /// Block path: `y += V_U x` (two GEMMs, construction-time scratch).
    pub fn apply_into(
        &mut self,
        x: &ComplexMatrix,
        y: &mut ComplexMatrix,
    ) -> Result<(), HubbardError> {
        if x.rows() != self.space.rows() || y.rows() != x.rows() || y.cols() != x.cols() {
            return Err(invalid("operator: apply shape"));
        }
        if x.cols() > self.capacity {
            return Err(invalid("operator: apply exceeds the band capacity"));
        }
        let n = x.cols();
        self.projection.resize_columns(n).map_err(numerical)?;
        self.coupled.resize_columns(n).map_err(numerical)?;
        self.back.resize_columns(n).map_err(numerical)?;
        if n == 0 || self.count() == 0 {
            return Ok(());
        }
        self.space.project_into(x, &mut self.projection)?;
        for b in 0..n {
            Self::couple_column(
                &self.dims,
                &self.offsets,
                &self.coupling,
                self.projection.column(b),
                self.coupled.column_mut(b),
            );
        }
        self.space.expand_add(&self.coupled, y, &mut self.back)
    }
    /// Distributed block path: `y += V_U x` where the rows of `x` are one
    /// rank's share. `reduce` turns the local partial projections into the
    /// global ones (a sum over the row owners, the same on every rank) before
    /// the coupling; scratch as [`Self::apply_into`].
    pub fn apply_reduced_into<F>(
        &mut self,
        x: &ComplexMatrix,
        y: &mut ComplexMatrix,
        reduce: F,
    ) -> Result<(), HubbardError>
    where
        F: FnOnce(&mut ComplexMatrix) -> Result<(), HubbardError>,
    {
        if x.rows() != self.space.rows() || y.rows() != x.rows() || y.cols() != x.cols() {
            return Err(invalid("operator: apply shape"));
        }
        if x.cols() > self.capacity {
            return Err(invalid("operator: apply exceeds the band capacity"));
        }
        let n = x.cols();
        self.projection.resize_columns(n).map_err(numerical)?;
        self.coupled.resize_columns(n).map_err(numerical)?;
        self.back.resize_columns(n).map_err(numerical)?;
        if n == 0 || self.count() == 0 {
            return reduce(&mut self.projection);
        }
        if self.space.rows() == 0 {
            self.projection.as_mut_slice().fill(C::default());
        } else {
            self.space.project_into(x, &mut self.projection)?;
        }
        reduce(&mut self.projection)?;
        for b in 0..n {
            Self::couple_column(
                &self.dims,
                &self.offsets,
                &self.coupling,
                self.projection.column(b),
                self.coupled.column_mut(b),
            );
        }
        if self.space.rows() == 0 {
            return Ok(());
        }
        self.space.expand_add(&self.coupled, y, &mut self.back)
    }
    /// Fixed-order projections of every column of `x` into `out`
    /// (`count x x.cols()`): the occupation route (row order per column).
    pub fn project_fixed(
        &self,
        x: &ComplexMatrix,
        out: &mut ComplexMatrix,
    ) -> Result<(), HubbardError> {
        if x.rows() != self.space.rows() || out.rows() != self.count() || out.cols() != x.cols() {
            return Err(invalid("operator: projection shape"));
        }
        for b in 0..x.cols() {
            self.space.project_column(x.column(b), out.column_mut(b));
        }
        Ok(())
    }
    /// `sum_b conj(p_b)^T V p_b`-style band energies from already reduced
    /// projections (`count x bands`), into `out`.
    pub fn energies_from_projections(
        &self,
        p: &ComplexMatrix,
        out: &mut [f64],
    ) -> Result<(), HubbardError> {
        if p.rows() != self.count() || out.len() != p.cols() {
            return Err(invalid("operator: energies shape"));
        }
        let mut q = vec![C::default(); self.count()];
        for (b, e) in out.iter_mut().enumerate() {
            Self::couple_column(
                &self.dims,
                &self.offsets,
                &self.coupling,
                p.column(b),
                &mut q,
            );
            *e = p
                .column(b)
                .iter()
                .zip(&q)
                .map(|(a, c)| (a.conj() * c).re)
                .sum();
        }
        Ok(())
    }
    /// Per-band path: `y += V_U x` for one vector (fixed row order).
    pub fn apply_band_into(&mut self, x: &[C], y: &mut [C]) -> Result<(), HubbardError> {
        if x.len() != self.space.rows() || y.len() != x.len() {
            return Err(invalid("operator: band apply shape"));
        }
        self.space.project_column(x, &mut self.band_p);
        Self::couple_column(
            &self.dims,
            &self.offsets,
            &self.coupling,
            &self.band_p,
            &mut self.band_q,
        );
        self.space.expand_column(&self.band_q, y);
        Ok(())
    }
    /// `<x_b| V_U |x_b>` per band (Ha), fixed-order projections.
    pub fn expectation_values(
        &mut self,
        x: &ComplexMatrix,
        out: &mut [f64],
    ) -> Result<(), HubbardError> {
        if x.rows() != self.space.rows() || out.len() != x.cols() {
            return Err(invalid("operator: expectation shape"));
        }
        for (b, e) in out.iter_mut().enumerate() {
            self.space.project_column(x.column(b), &mut self.band_p);
            Self::couple_column(
                &self.dims,
                &self.offsets,
                &self.coupling,
                &self.band_p,
                &mut self.band_q,
            );
            *e = self
                .band_p
                .iter()
                .zip(&self.band_q)
                .map(|(p, q)| (p.conj() * q).re)
                .sum();
        }
        Ok(())
    }
}
