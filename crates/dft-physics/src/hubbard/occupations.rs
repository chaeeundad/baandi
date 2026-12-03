//! On-site occupation matrices (design 4.1-4.3).
//!
//! `n^{Is}_{mm'} = sum_k w_k sum_n f_nks p_{m,nks} conj(p_{m',nks})` with
//! `p = <phi^I_m | psi_nks>`, normalized k weights and `f` per spin channel
//! without capacity. Blocks are stored row-major (`m` row, `m'` column) per
//! spin and site, spin major. Accumulation is band by band in the caller's
//! order; nothing here reorders or threads a sum.
use super::{HubbardError, Site, invalid, numerical};
use dft_numerics::linalg::{ComplexMatrix, hermitian_eigh};
use num_complex::Complex64 as C;

#[derive(Clone, Debug, PartialEq)]
pub struct Occupations {
    spins: usize,
    dims: Vec<usize>,
    offsets: Vec<usize>,
    per_spin: usize,
    data: Vec<C>,
}
impl Occupations {
    /// Zero matrices for `spins` (1: unpolarized per-spin storage, 2:
    /// collinear up/down) and site dimensions `dims`.
    pub fn zeros(spins: usize, dims: &[usize]) -> Result<Self, HubbardError> {
        if !(1..=2).contains(&spins) || dims.iter().any(|&d| d == 0 || d > 7) {
            return Err(invalid(
                "occupations: spins must be 1 or 2, site dims 1..=7",
            ));
        }
        let mut offsets = Vec::with_capacity(dims.len());
        let mut per_spin = 0;
        for &d in dims {
            offsets.push(per_spin);
            per_spin += d * d;
        }
        Ok(Self {
            spins,
            dims: dims.to_vec(),
            offsets,
            per_spin,
            data: vec![C::default(); spins * per_spin],
        })
    }
    pub fn for_sites(spins: usize, sites: &[Site]) -> Result<Self, HubbardError> {
        Self::zeros(spins, &sites.iter().map(Site::dim).collect::<Vec<_>>())
    }
    /// Isotropic matrices `(values[s * sites + i] / dim_i) I`.
    pub fn isotropic(spins: usize, dims: &[usize], traces: &[f64]) -> Result<Self, HubbardError> {
        let mut n = Self::zeros(spins, dims)?;
        if traces.len() != spins * dims.len() || traces.iter().any(|v| !v.is_finite()) {
            return Err(invalid("occupations: isotropic traces shape"));
        }
        for s in 0..spins {
            for (i, &d) in dims.iter().enumerate() {
                let value = traces[s * dims.len() + i] / d as f64;
                let block = n.block_mut(s, i);
                for m in 0..d {
                    block[m * d + m] = C::new(value, 0.);
                }
            }
        }
        Ok(n)
    }
    pub fn spins(&self) -> usize {
        self.spins
    }
    pub fn sites(&self) -> usize {
        self.dims.len()
    }
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }
    pub fn dim(&self, site: usize) -> usize {
        self.dims[site]
    }
    /// Spin count each stored block stands for in energies and traces.
    pub fn multiplicity(&self) -> f64 {
        if self.spins == 1 { 2. } else { 1. }
    }
    /// Total columns of the packed Hubbard set (sum of site dims).
    pub fn columns(&self) -> usize {
        self.dims.iter().sum()
    }
    pub fn same_shape(&self, other: &Self) -> bool {
        self.spins == other.spins && self.dims == other.dims
    }
    pub fn block(&self, spin: usize, site: usize) -> &[C] {
        let start = spin * self.per_spin + self.offsets[site];
        &self.data[start..start + self.dims[site] * self.dims[site]]
    }
    pub fn block_mut(&mut self, spin: usize, site: usize) -> &mut [C] {
        let start = spin * self.per_spin + self.offsets[site];
        let d = self.dims[site];
        &mut self.data[start..start + d * d]
    }
    pub fn as_slice(&self) -> &[C] {
        &self.data
    }
    pub fn as_mut_slice(&mut self) -> &mut [C] {
        &mut self.data
    }
    pub fn fill_zero(&mut self) {
        self.data.fill(C::default());
    }
    /// Add one band: `n^s_{mm'} += weight p_m conj(p_m')` for every site,
    /// `projections` packed in site order (length [`Self::columns`]).
    pub fn add_band(&mut self, spin: usize, projections: &[C], weight: f64) {
        debug_assert_eq!(projections.len(), self.columns());
        let mut column = 0;
        for site in 0..self.dims.len() {
            let d = self.dims[site];
            let p = &projections[column..column + d];
            let block = self.block_mut(spin, site);
            for (m, &pm) in p.iter().enumerate() {
                let a = weight * pm;
                for (mp, &pmp) in p.iter().enumerate() {
                    block[m * d + mp] += a * pmp.conj();
                }
            }
            column += d;
        }
    }
    /// `self += other` element by element (k-order replay by the caller).
    pub fn add_assign(&mut self, other: &Self) -> Result<(), HubbardError> {
        if !self.same_shape(other) {
            return Err(invalid("occupations: add shape"));
        }
        for (a, b) in self.data.iter_mut().zip(&other.data) {
            *a += b;
        }
        Ok(())
    }
    /// Replace every block by `(n + n^H) / 2`; returns the largest
    /// pre-Hermitization defect `|n_mm' - conj(n_m'm)|` (design 4.3).
    pub fn hermitize(&mut self) -> f64 {
        let mut defect = 0_f64;
        for spin in 0..self.spins {
            for site in 0..self.dims.len() {
                let d = self.dims[site];
                let block = self.block_mut(spin, site);
                for m in 0..d {
                    let diag = block[m * d + m];
                    defect = defect.max(2. * diag.im.abs());
                    block[m * d + m] = C::new(diag.re, 0.);
                    for mp in m + 1..d {
                        let (a, b) = (block[m * d + mp], block[mp * d + m]);
                        defect = defect.max((a - b.conj()).norm());
                        let average = (a + b.conj()) * 0.5;
                        block[m * d + mp] = average;
                        block[mp * d + m] = average.conj();
                    }
                }
            }
        }
        defect
    }
    /// Largest imaginary part of any entry.
    pub fn max_imag(&self) -> f64 {
        self.data.iter().map(|z| z.im.abs()).fold(0., f64::max)
    }
    /// Time-reversal symmetrization of a collinear occupation: `n <- Re n`.
    pub fn take_real(&mut self) {
        for z in &mut self.data {
            z.im = 0.;
        }
    }
    /// `Tr n^{s,I}` per (spin, site), spin major.
    pub fn traces(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.spins * self.dims.len());
        for spin in 0..self.spins {
            for site in 0..self.dims.len() {
                let d = self.dims[site];
                let b = self.block(spin, site);
                out.push((0..d).map(|m| b[m * d + m].re).sum());
            }
        }
        out
    }
    /// Squared Frobenius distance per (spin, site) block, spin major.
    pub fn frobenius_distance2(&self, other: &Self) -> Result<Vec<f64>, HubbardError> {
        if !self.same_shape(other) {
            return Err(invalid("occupations: distance shape"));
        }
        let mut out = Vec::with_capacity(self.spins * self.dims.len());
        for spin in 0..self.spins {
            for site in 0..self.dims.len() {
                out.push(
                    self.block(spin, site)
                        .iter()
                        .zip(other.block(spin, site))
                        .map(|(a, b)| (a - b).norm_sqr())
                        .sum(),
                );
            }
        }
        Ok(out)
    }
    /// Largest absolute entry difference.
    pub fn max_abs_difference(&self, other: &Self) -> Result<f64, HubbardError> {
        if !self.same_shape(other) {
            return Err(invalid("occupations: difference shape"));
        }
        Ok(self
            .data
            .iter()
            .zip(&other.data)
            .map(|(a, b)| (a - b).norm())
            .fold(0., f64::max))
    }
    /// Ascending eigenvalues and eigenvectors (columns, real-harmonic basis
    /// `m = -l..l`) of one block.
    pub fn eigen(
        &self,
        spin: usize,
        site: usize,
    ) -> Result<(Vec<f64>, ComplexMatrix), HubbardError> {
        let d = self.dims[site];
        let b = self.block(spin, site);
        let mut m = ComplexMatrix::zeros(d, d).map_err(numerical)?;
        for i in 0..d {
            for j in 0..d {
                m[(i, j)] = b[i * d + j];
            }
        }
        hermitian_eigh(&m).map_err(numerical)
    }
    /// Number of independent real parameters of the Hermitian blocks, packed
    /// as complex entries: per block the diagonal (`re`, `im = 0`) and the
    /// strict upper triangle (`re`, `im`), so `d (d + 1) / 2` entries.
    pub fn parameter_count(&self) -> usize {
        self.spins * self.dims.iter().map(|d| d * (d + 1) / 2).sum::<usize>()
    }
    /// Pack the Hermitian parameters (see [`Self::parameter_count`]).
    pub fn pack(&self, out: &mut [C]) -> Result<(), HubbardError> {
        if out.len() != self.parameter_count() {
            return Err(invalid("occupations: pack length"));
        }
        let mut i = 0;
        for spin in 0..self.spins {
            for site in 0..self.dims.len() {
                let d = self.dims[site];
                let b = self.block(spin, site);
                for m in 0..d {
                    out[i] = C::new(b[m * d + m].re, 0.);
                    i += 1;
                    for mp in m + 1..d {
                        out[i] = b[m * d + mp];
                        i += 1;
                    }
                }
            }
        }
        Ok(())
    }
    /// Inverse of [`Self::pack`]; the lower triangle is the conjugate and the
    /// diagonal is real (its packed imaginary part is ignored).
    pub fn unpack(&mut self, values: &[C]) -> Result<(), HubbardError> {
        if values.len() != self.parameter_count()
            || values
                .iter()
                .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(invalid("occupations: unpack length or nonfinite values"));
        }
        let mut i = 0;
        for spin in 0..self.spins {
            for site in 0..self.dims.len() {
                let d = self.dims[site];
                let b = self.block_mut(spin, site);
                for m in 0..d {
                    b[m * d + m] = C::new(values[i].re, 0.);
                    i += 1;
                    for mp in m + 1..d {
                        b[m * d + mp] = values[i];
                        b[mp * d + m] = values[i].conj();
                        i += 1;
                    }
                }
            }
        }
        Ok(())
    }
    /// Metric weights of the packed parameters such that
    /// `sum_j w_j |x_j|^2 = sum_{s,I} scale multiplicity U_eff,I ||n^{sI}||_F^2`
    /// (diagonal weight `scale mult U`, off-diagonal `2 scale mult U`, since
    /// each upper entry stands for itself and its conjugate).
    pub fn parameter_weights(&self, sites: &[Site], scale: f64) -> Result<Vec<f64>, HubbardError> {
        if sites.len() != self.dims.len() {
            return Err(invalid("occupations: weight sites"));
        }
        let mut out = Vec::with_capacity(self.parameter_count());
        for _ in 0..self.spins {
            for (site, &d) in sites.iter().zip(&self.dims) {
                let w = scale * self.multiplicity() * site.u_eff_ha;
                for m in 0..d {
                    out.push(w);
                    for _ in m + 1..d {
                        out.push(2. * w);
                    }
                }
            }
        }
        Ok(out)
    }
}
